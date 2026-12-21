//! The request lifecycle: authorize, record the decision, stream, record the outcome.
//!
//! Order matters and is the core guarantee of this slice:
//! 1. The policy decides. Nothing has touched the network yet.
//! 2. The decision is written to the audit log and synced. If that fails, stop here.
//! 3. Only an allowed request connects, and only to the address the policy approved.
//! 4. The stream runs until it finishes, fails, or `cancel` fires; in every case the
//!    connection is closed before the outcome is recorded.
//! 5. The outcome is written to the audit log. If that fails, the run is an error even
//!    if the model answered, so nothing is reported as a success without a record.

use crate::audit::{AuditError, AuditLog};
use crate::config::Config;
use crate::id::{IdError, new_id};
use crate::model_client::{ChatStream, StreamError, Timeouts};
use crate::policy::{Decision, authorize};
use crate::sanitize::sanitize;
use std::fmt;
use std::future::Future;
use std::io;
use tokio::io::{AsyncWrite, AsyncWriteExt};

/// How a request ended. `output_bytes` counts the answer bytes the model sent and Assay
/// received (before control characters are made visible), whether or not they reached the
/// screen: if the run is cancelled or the output breaks, some may never have been shown.
#[derive(Debug, PartialEq)]
pub enum Outcome {
    Completed { output_bytes: u64 },
    Denied { reason: &'static str },
    Cancelled { output_bytes: u64 },
    Failed { reason: String, output_bytes: u64 },
}

#[derive(Debug)]
pub enum RunError {
    /// No request id could be made, so nothing was recorded or connected.
    IdUnavailable(IdError),
    /// The decision could not be recorded, so the request was refused before connecting.
    DecisionNotRecorded(AuditError),
    /// The request ended (as `outcome`) but that could not be recorded.
    OutcomeNotRecorded { outcome: Outcome, error: AuditError },
}

impl fmt::Display for RunError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::IdUnavailable(error) => {
                write!(f, "refused: {error}; nothing was recorded or connected")
            }
            Self::DecisionNotRecorded(error) => {
                write!(f, "refused: the decision could not be recorded ({error})")
            }
            Self::OutcomeNotRecorded { outcome, error } => {
                write!(
                    f,
                    "request ended ({outcome:?}) but the outcome could not be recorded ({error})"
                )
            }
        }
    }
}

pub async fn run(
    config: &Config,
    audit: &mut AuditLog,
    model: &str,
    prompt: &str,
    timeouts: &Timeouts,
    out: &mut (dyn AsyncWrite + Unpin),
    cancel: impl Future<Output = ()>,
) -> Result<Outcome, RunError> {
    run_identified(new_id, config, audit, model, prompt, timeouts, out, cancel).await
}

/// `run` with its source of request ids passed in. The program always passes `new_id`; the
/// unit tests pass a failing one, to show that a refusal comes before any record.
#[allow(clippy::too_many_arguments)]
async fn run_identified(
    make_id: fn() -> Result<String, IdError>,
    config: &Config,
    audit: &mut AuditLog,
    model: &str,
    prompt: &str,
    timeouts: &Timeouts,
    out: &mut (dyn AsyncWrite + Unpin),
    cancel: impl Future<Output = ()>,
) -> Result<Outcome, RunError> {
    // First, before any audit record or connection: without an id nothing may happen.
    let request_id = make_id().map_err(RunError::IdUnavailable)?;
    // Pinned so the same Ctrl-C future can be raced in each wait below. Once it has fired
    // it is never polled again.
    tokio::pin!(cancel);

    let (target, entry) = match authorize(config, model) {
        Decision::Deny { target, reason } => {
            audit
                .record_decision(&request_id, model, &target, false, reason, cancel.as_mut())
                .await
                .map_err(RunError::DecisionNotRecorded)?;
            return Ok(Outcome::Denied { reason });
        }
        Decision::Allow { target, entry } => (target, entry),
    };
    // The connection below is only made once this `allow` is confirmed on disk. If the
    // write fails, is cancelled or times out, `?` returns here and nothing connects.
    audit
        .record_decision(
            &request_id,
            model,
            &target.to_string(),
            true,
            "loopback address",
            cancel.as_mut(),
        )
        .await
        .map_err(RunError::DecisionNotRecorded)?;

    let mut output_bytes: u64 = 0;
    let result = {
        // Everything that touches the network or the output happens inside `session`.
        // The ChatStream (and with it the socket) lives only inside this future.
        let session = async {
            let mut stream = ChatStream::connect(target, entry, prompt, timeouts).await?;
            loop {
                let next = stream.next_text().await;
                // `output_bytes` counts what the model sent. The stream counts every piece
                // it has decoded, including ones still queued behind this one, and it is
                // copied here before any write, even if `next_text` failed: Ctrl-C or a
                // broken output can't make it smaller. What is written is the sanitized
                // text (`sanitize.rs`): control characters shown as readable escapes.
                output_bytes = stream.decoded_bytes();
                let Some(text) = next? else { break };
                hand_over(out, sanitize(&text).as_bytes()).await?;
                out.flush().await.map_err(StreamError::Output)?;
            }
            Ok::<(), StreamError>(())
        };
        // `biased` checks cancellation first on every wake-up. Whichever side wins,
        // the select drops `session` when it ends, and dropping the ChatStream closes
        // the socket right there, synchronously, before the outcome is recorded below.
        tokio::select! {
            biased;
            () = &mut cancel => None,
            result = session => Some(result),
        }
    };

    let (outcome, label, reason) = match result {
        None => (
            Outcome::Cancelled { output_bytes },
            "cancelled",
            String::new(),
        ),
        Some(Ok(())) => (
            Outcome::Completed { output_bytes },
            "completed",
            String::new(),
        ),
        Some(Err(error)) => {
            let reason = error.to_string();
            (
                Outcome::Failed {
                    reason: reason.clone(),
                    output_bytes,
                },
                "failed",
                reason,
            )
        }
    };
    // If Ctrl-C already fired it can't be heard again, so this write is bounded by the
    // time limit only. A write given up on is reported, never counted as recorded.
    let recorded = if matches!(outcome, Outcome::Cancelled { .. }) {
        audit
            .record_outcome(
                &request_id,
                label,
                &reason,
                output_bytes,
                std::future::pending(),
            )
            .await
    } else {
        audit
            .record_outcome(&request_id, label, &reason, output_bytes, cancel.as_mut())
            .await
    };
    match recorded {
        Ok(()) => Ok(outcome),
        Err(error) => Err(RunError::OutcomeNotRecorded { outcome, error }),
    }
}

/// Writes all of `bytes` to `out`. Async writes: if the output is blocked (a pipe nobody
/// reads), Ctrl-C can still win the select in `run`.
pub(crate) async fn hand_over(
    out: &mut (dyn AsyncWrite + Unpin),
    bytes: &[u8],
) -> Result<(), StreamError> {
    let mut rest = bytes;
    while !rest.is_empty() {
        let written = out.write(rest).await.map_err(StreamError::Output)?;
        if written == 0 {
            return Err(StreamError::Output(io::ErrorKind::WriteZero.into()));
        }
        rest = &rest[written..];
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An audit sink that only counts what it is given.
    struct CountingSink(std::sync::Arc<std::sync::atomic::AtomicUsize>);

    impl crate::audit::AuditSink for CountingSink {
        fn append(&mut self, _: &[u8]) -> std::io::Result<()> {
            self.0.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            Ok(())
        }
        fn sync(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    /// An audit log that counts appends, and a config with two allowed loopback models
    /// (`local`, `other`), so that without the refusal each decision would be `allow`.
    fn counted_log_and_config() -> (
        AuditLog,
        std::sync::Arc<std::sync::atomic::AtomicUsize>,
        Config,
    ) {
        let appends = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let audit = AuditLog::from_sink(Box::new(CountingSink(appends.clone())));
        let entry = |port: u16| crate::config::ModelEntry {
            address: format!("127.0.0.1:{port}"),
            path: "/v1/chat/completions".to_owned(),
            model: "m".to_owned(),
        };
        let config = Config {
            audit_log: std::path::PathBuf::from("unused.jsonl"),
            models: [
                ("local".to_owned(), entry(9)),
                ("other".to_owned(), entry(10)),
            ]
            .into_iter()
            .collect(),
            source: None,
        };
        (audit, appends, config)
    }

    fn exhausted() -> Result<String, IdError> {
        Err(IdError::Exhausted)
    }

    fn unreadable() -> Result<String, IdError> {
        Err(IdError::Entropy(
            "Permission denied (os error 13)".to_owned(),
        ))
    }

    #[tokio::test]
    async fn no_request_id_refuses_before_any_record() {
        for make_id in [exhausted as fn() -> Result<String, IdError>, unreadable] {
            let (mut audit, appends, config) = counted_log_and_config();
            let result = run_identified(
                make_id,
                &config,
                &mut audit,
                "local",
                "hello",
                &Timeouts::DEFAULT,
                &mut tokio::io::sink(),
                std::future::pending(),
            )
            .await;
            assert!(
                matches!(result, Err(RunError::IdUnavailable(_))),
                "{result:?}"
            );
            // No decision record: and a connection is only ever made after a recorded allow.
            assert_eq!(appends.load(std::sync::atomic::Ordering::Relaxed), 0);
        }
    }
}
