//! `assay compare`: send one prompt to several models at the same time.
//!
//! Order matters, as in `run.rs`:
//! 1. Every model is authorized and its decision recorded (appended and synced), one
//!    after another, before anything connects. If any decision can't be recorded the
//!    whole compare is refused: no connection is made, and each model whose `allow` was
//!    already recorded gets the outcome `refused: audit unavailable` if that can be
//!    written. So does the model whose own decision failed, but only when its `allow`
//!    was appended and only the sync failed (and the log is still usable). Only that
//!    outcome records "never connected". An `allow` with no outcome at all means nothing
//!    is known about what happened next (the model may have been contacted and sent the
//!    prompt). After a failed append the decision may be on record, whole or in part, and
//!    no refusal is attempted for it: that ambiguity remains.
//! 2. The allowed models run together inside this one task (`JoinAll`, no spawning),
//!    raced against Ctrl-C. A model that finishes is dropped at once, closing its socket.
//! 3. When the race ends, every still-running model is dropped (sockets closed), and only
//!    then is each outcome recorded: `completed`, `failed` or `cancelled`.

use crate::audit::{AuditError, AuditLog};
use crate::config::{Config, ModelEntry};
use crate::id::{IdError, new_id};
use crate::join_all::JoinAll;
use crate::model_client::{ChatStream, Timeouts};
use crate::policy::{Decision, authorize};
use crate::sanitize::sanitize;
use std::cell::Cell;
use std::fmt;
use std::future::Future;
use std::net::SocketAddr;
use std::time::Duration;
use tokio::io::{AsyncWrite, AsyncWriteExt};
use tokio::time::Instant;

/// Fewest and most models one compare accepts.
pub const MIN_MODELS: usize = 2;
pub const MAX_MODELS: usize = 4;
/// Longest answer kept per model. Answers are held in memory until the end, so a model
/// that never stops talking would otherwise grow memory without limit.
pub const MAX_ANSWER_BYTES: usize = 1024 * 1024;
/// How often the progress future looks for something new to report.
pub const PROGRESS_TICK: Duration = Duration::from_millis(100);
/// Longest the final progress catch-up (after every model has ended) may take in total, as
/// one overall deadline. A blocked stderr can delay the table by this much and no more.
pub const PROGRESS_FINAL_TIMEOUT: Duration = Duration::from_secs(1);

/// How one model's part of a compare ended.
#[derive(Debug, PartialEq)]
pub enum Status {
    Denied { reason: &'static str },
    Completed,
    Failed { reason: String },
    Cancelled,
}

#[derive(Debug)]
pub struct ModelReport {
    pub model: String,
    pub status: Status,
    /// The full answer; empty unless the model completed.
    pub answer: String,
    pub first_text: Option<Duration>,
    pub total: Option<Duration>,
    /// Answer bytes received and kept.
    pub bytes: u64,
    /// The outcome record was written and synced. `false` means the table must not present
    /// this row as settled: the log may lack the record (or hold it unconfirmed). A denied
    /// model has no outcome record, so it counts as `true`.
    pub outcome_recorded: bool,
}

#[derive(Debug)]
pub struct CompareReport {
    pub compare_id: String,
    /// One entry per requested model, in the order requested.
    pub models: Vec<ModelReport>,
    /// Ctrl-C was heard before every model had finished.
    pub cancelled: bool,
    /// How many outcome records could not be confirmed (written and synced).
    pub unrecorded_outcomes: usize,
    /// Why the first of them failed (append or sync failure, cancelled or timed out).
    pub first_outcome_error: Option<String>,
}

#[derive(Debug)]
pub enum CompareError {
    /// No compare id could be made, so nothing was recorded or connected.
    IdUnavailable(IdError),
    /// A decision could not be recorded, so nothing was connected.
    DecisionNotRecorded {
        model: String,
        error: AuditError,
        /// What became of the refusal record of `model` itself.
        own_refusal: OwnRefusal,
        /// Earlier models' refusal records that were attempted but are not confirmed
        /// (the append or sync failed, or Ctrl-C or the time limit ended the wait: such a
        /// record may or may not be in the log).
        unconfirmed_refusals: usize,
        /// Earlier models' refusal records that were never attempted, because an earlier
        /// write was given up on and the log accepts nothing more.
        unattempted_refusals: usize,
        /// Why the first unconfirmed one failed.
        first_refusal_error: Option<String>,
    },
}

/// What became of the `refused: audit unavailable` record of the model whose own decision
/// could not be confirmed. Only `Recorded` means the log says "never connected".
#[derive(Debug, Clone, PartialEq)]
pub enum OwnRefusal {
    /// Its decision was a denial: there is no `allow` to refuse.
    NotAllowed,
    /// Written and synced.
    Recorded,
    /// Never attempted: the append of its decision failed (the decision may be on record,
    /// whole or in part), or the wait for it ended (it may still arrive), or an earlier
    /// write was given up on, so the log accepts nothing more.
    NotAttempted,
    /// Attempted, but not confirmed (append or sync failed, Ctrl-C or the time limit): it
    /// may or may not be in the log.
    Unconfirmed(String),
}

/// How one refusal write ended. `Abandoned` means no file call was made at all.
fn judge(result: Result<(), AuditError>) -> OwnRefusal {
    match result {
        Ok(()) => OwnRefusal::Recorded,
        Err(AuditError::Abandoned) => OwnRefusal::NotAttempted,
        Err(error) => OwnRefusal::Unconfirmed(error.to_string()),
    }
}

impl fmt::Display for CompareError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (
            model,
            error,
            own_refusal,
            unconfirmed_refusals,
            unattempted_refusals,
            first_refusal_error,
        ) = match self {
            Self::IdUnavailable(error) => {
                return write!(
                    f,
                    "refused: {error}; nothing was recorded and no model was contacted"
                );
            }
            Self::DecisionNotRecorded {
                model,
                error,
                own_refusal,
                unconfirmed_refusals,
                unattempted_refusals,
                first_refusal_error,
            } => (
                model,
                error,
                own_refusal,
                unconfirmed_refusals,
                unattempted_refusals,
                first_refusal_error,
            ),
        };
        write!(
            f,
            "refused: the decision for model {model:?} could not be recorded ({error}); no model was contacted"
        )?;
        match own_refusal {
            OwnRefusal::NotAllowed => {}
            OwnRefusal::Recorded => write!(
                f,
                "; its allow may be in the log, and its refusal record is confirmed"
            )?,
            OwnRefusal::NotAttempted => write!(
                f,
                "; its allow may be in the log, and no refusal record was attempted for it"
            )?,
            OwnRefusal::Unconfirmed(problem) => write!(
                f,
                "; its allow may be in the log, and its refusal record is unconfirmed ({problem})"
            )?,
        }
        if *unattempted_refusals > 0 {
            write!(
                f,
                "; {unattempted_refusals} earlier refusal record(s) were not attempted (the audit log was abandoned)"
            )?;
        }
        if *unconfirmed_refusals > 0 {
            write!(
                f,
                "; {unconfirmed_refusals} earlier refusal record(s) are unconfirmed"
            )?;
            if let Some(problem) = first_refusal_error {
                write!(f, " (first problem: {problem})")?;
            }
        }
        Ok(())
    }
}

/// What the policy said about one requested model.
enum Kind<'a> {
    Denied(&'static str),
    Allowed {
        target: SocketAddr,
        entry: &'a ModelEntry,
    },
}

struct Slot<'a> {
    name: &'a str,
    request_id: String,
    kind: Kind<'a>,
}

/// What one running model reports about itself. `Cell` is a value that can be changed
/// through a shared reference; it is for single-thread use and can never panic. The
/// model's future writes it, the progress future and the final report read it.
#[derive(Default)]
struct ModelProgress {
    first_text: Cell<Option<Duration>>,
    /// When the model ended, and whether it succeeded.
    ended: Cell<Option<(Duration, bool)>>,
    bytes: Cell<u64>,
}

pub async fn compare(
    config: &Config,
    audit: &mut AuditLog,
    models: &[String],
    prompt: &str,
    timeouts: &Timeouts,
    progress_out: &mut (dyn AsyncWrite + Unpin),
    cancel: impl Future<Output = ()>,
) -> Result<CompareReport, CompareError> {
    compare_with_progress_tick(
        config,
        audit,
        models,
        prompt,
        timeouts,
        progress_out,
        cancel,
        PROGRESS_TICK,
    )
    .await
}

/// `compare` with the progress check interval chosen by the caller. Only tests use it, to
/// make "the models finish before the next progress tick" certain (a tick of an hour
/// never comes) instead of depending on fast responses.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub async fn compare_with_progress_tick(
    config: &Config,
    audit: &mut AuditLog,
    models: &[String],
    prompt: &str,
    timeouts: &Timeouts,
    progress_out: &mut (dyn AsyncWrite + Unpin),
    cancel: impl Future<Output = ()>,
    progress_tick: Duration,
) -> Result<CompareReport, CompareError> {
    compare_identified(
        new_id,
        config,
        audit,
        models,
        prompt,
        timeouts,
        progress_out,
        cancel,
        progress_tick,
    )
    .await
}

/// `compare_with_progress_tick` with its source of compare ids passed in. The program always
/// passes `new_id`; the unit tests pass a failing one, to show that a refusal comes before
/// any record.
#[allow(clippy::too_many_arguments)]
async fn compare_identified(
    make_id: fn() -> Result<String, IdError>,
    config: &Config,
    audit: &mut AuditLog,
    models: &[String],
    prompt: &str,
    timeouts: &Timeouts,
    progress_out: &mut (dyn AsyncWrite + Unpin),
    cancel: impl Future<Output = ()>,
    progress_tick: Duration,
) -> Result<CompareReport, CompareError> {
    // First, before any audit record or connection: without an id nothing may happen.
    let compare_id = make_id().map_err(CompareError::IdUnavailable)?;
    // Pinned so the same Ctrl-C future can be raced in each wait below. Once it has fired
    // it is never polled again.
    tokio::pin!(cancel);

    // 1. Decide and record every decision before any connection.
    let mut slots: Vec<Slot<'_>> = Vec::new();
    for (index, name) in models.iter().enumerate() {
        let request_id = format!("{compare_id}-{}", index + 1);
        let (kind, target_text, allowed, reason) = match authorize(config, name) {
            Decision::Deny { target, reason } => (Kind::Denied(reason), target, false, reason),
            Decision::Allow { target, entry } => (
                Kind::Allowed { target, entry },
                target.to_string(),
                true,
                "loopback address",
            ),
        };
        if let Err(error) = audit
            .record_compare_decision(
                &compare_id,
                &request_id,
                name,
                &target_text,
                allowed,
                reason,
                cancel.as_mut(),
            )
            .await
        {
            // The log is broken, which affects every model: refuse them all. Models
            // whose `allow` is already on record get a refusal outcome, if possible,
            // in request order. A refusal write that was given up on (Ctrl-C or the
            // time limit) leaves the log abandoned: every later one is then not attempted
            // (no file call, no poll of the used-up Ctrl-C future).
            let mut unconfirmed_refusals = 0;
            let mut unattempted_refusals = 0;
            let mut first_refusal_error: Option<String> = None;
            for earlier in &slots {
                if !matches!(earlier.kind, Kind::Allowed { .. }) {
                    continue;
                }
                match judge(
                    audit
                        .record_compare_outcome(
                            &compare_id,
                            &earlier.request_id,
                            "refused: audit unavailable",
                            "a decision in this compare could not be recorded",
                            0,
                            cancel.as_mut(),
                        )
                        .await,
                ) {
                    OwnRefusal::NotAttempted => unattempted_refusals += 1,
                    OwnRefusal::Unconfirmed(problem) => {
                        unconfirmed_refusals += 1;
                        first_refusal_error.get_or_insert(problem);
                    }
                    OwnRefusal::Recorded | OwnRefusal::NotAllowed => {}
                }
            }
            // The model whose own decision failed. Only if its `allow` was appended and
            // just the sync failed is a refusal worth writing, and only while the log is
            // still usable (judged by the write itself: `Abandoned` means no file call).
            // After a failed append the decision may be in the log whole or in part, and
            // after Ctrl-C or the time limit it may still arrive; neither gets a refusal.
            let own_refusal = if !allowed {
                OwnRefusal::NotAllowed
            } else if matches!(error, AuditError::SyncFailed(_)) {
                judge(
                    audit
                        .record_compare_outcome(
                            &compare_id,
                            &request_id,
                            "refused: audit unavailable",
                            "its own authorization decision was not confirmed durable; no connection was attempted",
                            0,
                            cancel.as_mut(),
                        )
                        .await,
                )
            } else {
                OwnRefusal::NotAttempted
            };
            return Err(CompareError::DecisionNotRecorded {
                model: name.clone(),
                error,
                own_refusal,
                unconfirmed_refusals,
                unattempted_refusals,
                first_refusal_error,
            });
        }
        slots.push(Slot {
            name,
            request_id,
            kind,
        });
    }

    // 2. Run every allowed model together, raced against Ctrl-C.
    let progress: Vec<ModelProgress> = slots.iter().map(|_| ModelProgress::default()).collect();
    let start = Instant::now();
    let mut futures = Vec::new();
    let mut watched = Vec::new();
    for (slot, state) in slots.iter().zip(&progress) {
        if let Kind::Allowed { target, entry } = slot.kind {
            futures.push(run_model(target, entry, prompt, timeouts, start, state));
            watched.push((slot.name, state));
        }
    }
    let mut join = JoinAll::new(futures);
    let mut reporter = Reporter::new(&watched);
    let mut cancelled = tokio::select! {
        biased;
        () = &mut cancel => true,
        () = join.wait() => false,
        // Never completes. It is polled in this same select, so a blocked stderr leaves
        // only this branch waiting: the models and Ctrl-C are unaffected.
        () = reporter.run(progress_out, progress_tick) => false,
    };
    if !cancelled {
        // Every model has ended, but the ticking reporter may not have seen the last
        // changes yet (it only looks every tick, and was dropped with the race). The same
        // reporter makes one last pass, bounded as a whole by PROGRESS_FINAL_TIMEOUT and
        // raced against Ctrl-C, so a blocked stderr can hold up the table by that long
        // and no more. After Ctrl-C there is no such pass.
        tokio::select! {
            biased;
            () = &mut cancel => cancelled = true,
            () = tokio::time::sleep(PROGRESS_FINAL_TIMEOUT) => {}
            () = reporter.announce_new(progress_out) => {}
        }
    }
    // Read the clock now, before any audit write below (a slow disk would otherwise
    // inflate the "total" of every model that was cancelled).
    let stopped_at = start.elapsed();
    // Drops every model still running, which closes its socket, before any record below.
    let mut results = join.finish().into_iter();

    // 3. Record every outcome. One failing record doesn't stop the others.
    let mut unrecorded_outcomes = 0;
    let mut first_outcome_error: Option<String> = None;
    let mut heard_in_audit = false;
    let mut reports = Vec::new();
    for (slot, state) in slots.iter().zip(&progress) {
        let name = slot.name.to_owned();
        if let Kind::Denied(reason) = slot.kind {
            reports.push(ModelReport {
                model: name,
                status: Status::Denied { reason },
                answer: String::new(),
                first_text: None,
                total: None,
                bytes: 0,
                outcome_recorded: true,
            });
            continue;
        }
        let (status, answer, label, reason) = match results.next().flatten() {
            None => {
                // This model was still running when the race ended: it ended now.
                state.ended.set(Some((stopped_at, false)));
                (Status::Cancelled, String::new(), "cancelled", String::new())
            }
            Some(Ok(answer)) => (Status::Completed, answer, "completed", String::new()),
            Some(Err(reason)) => (
                Status::Failed {
                    reason: reason.clone(),
                },
                String::new(),
                "failed",
                reason,
            ),
        };
        let bytes = state.bytes.get();
        // If Ctrl-C already fired it can't be heard again, so these writes are bounded by
        // the time limit only. After a write is given up on, later ones are refused without
        // any file call and are counted as unrecorded.
        let recorded = if cancelled {
            audit
                .record_compare_outcome(
                    &compare_id,
                    &slot.request_id,
                    label,
                    &reason,
                    bytes,
                    std::future::pending(),
                )
                .await
        } else {
            audit
                .record_compare_outcome(
                    &compare_id,
                    &slot.request_id,
                    label,
                    &reason,
                    bytes,
                    cancel.as_mut(),
                )
                .await
        };
        let outcome_recorded = recorded.is_ok();
        if let Err(error) = recorded {
            // Ctrl-C heard during the write counts as cancelled: the future is used up, so
            // the caller must not wait on it again (it prints nothing after a cancel).
            heard_in_audit |= matches!(error, AuditError::Cancelled);
            unrecorded_outcomes += 1;
            first_outcome_error.get_or_insert(error.to_string());
        }
        reports.push(ModelReport {
            model: name,
            status,
            answer,
            first_text: state.first_text.get(),
            total: state.ended.get().map(|(elapsed, _)| elapsed),
            bytes,
            outcome_recorded,
        });
    }
    Ok(CompareReport {
        compare_id,
        models: reports,
        cancelled: cancelled || heard_in_audit,
        unrecorded_outcomes,
        first_outcome_error,
    })
}

/// One model: connect, then read the whole answer into memory. The `ChatStream` (and the
/// socket) lives only inside the inner block, so it is closed before this returns, and
/// also if this future is dropped while running. Errors are kept as text, because that
/// is all the report and the audit log need.
async fn run_model(
    target: SocketAddr,
    entry: &ModelEntry,
    prompt: &str,
    timeouts: &Timeouts,
    start: Instant,
    progress: &ModelProgress,
) -> Result<String, String> {
    let result: Result<String, String> = async {
        let mut stream = ChatStream::connect(target, entry, prompt, timeouts)
            .await
            .map_err(|error| error.to_string())?;
        let mut answer = String::new();
        while let Some(piece) = stream
            .next_text()
            .await
            .map_err(|error| error.to_string())?
        {
            if progress.first_text.get().is_none() {
                progress.first_text.set(Some(start.elapsed()));
            }
            // Counted as text arrives, before it is kept, so memory stays bounded.
            if answer.len() + piece.len() > MAX_ANSWER_BYTES {
                return Err(format!("answer too long (limit {MAX_ANSWER_BYTES} bytes)"));
            }
            answer.push_str(&piece);
            progress.bytes.set(answer.len() as u64);
        }
        Ok(answer)
    }
    .await;
    progress.ended.set(Some((start.elapsed(), result.is_ok())));
    result
}

/// What has already been announced for one model.
#[derive(Default, Clone, Copy)]
struct Announced {
    first_text: bool,
    ended: bool,
}

/// Announces what each model has newly done (first text, ended), once each. It is kept
/// outside the `select!` that runs the models, so that after the race ends and the future
/// borrowing it is dropped, the same reporter (and so the same record of what was already
/// said) can make one last pass. There is only ever one writer to `out`.
struct Reporter<'a> {
    models: &'a [(&'a str, &'a ModelProgress)],
    announced: Vec<Announced>,
}

impl<'a> Reporter<'a> {
    fn new(models: &'a [(&'a str, &'a ModelProgress)]) -> Self {
        Self {
            announced: vec![Announced::default(); models.len()],
            models,
        }
    }

    /// Looks at every model once and writes a line for anything not yet announced. A line
    /// counts as announced as soon as it is started, so a write cut off by the end of the
    /// race is never repeated. Write errors are ignored; a write that never completes only
    /// holds up this future.
    async fn announce_new(&mut self, out: &mut (dyn AsyncWrite + Unpin)) {
        for ((name, state), told) in self.models.iter().zip(self.announced.iter_mut()) {
            if !told.first_text
                && let Some(elapsed) = state.first_text.get()
            {
                told.first_text = true;
                say(
                    out,
                    &format!("{name}: first text after {}", seconds(elapsed)),
                )
                .await;
            }
            if !told.ended
                && let Some((elapsed, succeeded)) = state.ended.get()
            {
                told.ended = true;
                let word = if succeeded { "completed" } else { "failed" };
                say(out, &format!("{name}: {word} ({})", seconds(elapsed))).await;
            }
        }
    }

    /// Announces every `tick` while the models run. Never returns.
    async fn run(&mut self, out: &mut (dyn AsyncWrite + Unpin), tick: Duration) {
        loop {
            tokio::time::sleep(tick).await;
            self.announce_new(out).await;
        }
    }
}

async fn say(out: &mut (dyn AsyncWrite + Unpin), text: &str) {
    // The text can contain a model name, which comes from the config or command line.
    let line = format!("assay: {}\n", sanitize(text));
    let _ = out.write_all(line.as_bytes()).await;
    let _ = out.flush().await;
}

fn seconds(duration: Duration) -> String {
    format!("{:.1} s", duration.as_secs_f64())
}

/// The text printed to stdout at the end: each answer under a heading, in the order
/// requested, then a summary table.
pub fn format_report(report: &CompareReport) -> String {
    let mut text = String::new();
    for model in &report.models {
        text.push_str(&format!("== {} ==\n", sanitize(&model.model)));
        match &model.status {
            Status::Completed => {
                // Shown safely; `model.answer` itself stays exactly as received.
                text.push_str(&sanitize(&model.answer));
                if !model.answer.ends_with('\n') {
                    text.push('\n');
                }
            }
            Status::Denied { reason } => text.push_str(&format!("(denied: {reason})\n")),
            Status::Failed { reason } => {
                // The reason can contain words chosen by the server.
                text.push_str(&format!("(failed: {})\n", sanitize(reason)));
            }
            Status::Cancelled => text.push_str("(cancelled)\n"),
        }
        text.push('\n');
    }

    let optional = |value: Option<Duration>| value.map_or_else(|| "-".to_owned(), seconds);
    let mut rows = vec![[
        "model".to_owned(),
        "outcome".to_owned(),
        "first text".to_owned(),
        "total".to_owned(),
        "bytes".to_owned(),
    ]];
    for model in &report.models {
        let outcome = match model.status {
            Status::Denied { .. } => "denied",
            Status::Completed => "completed",
            Status::Failed { .. } => "failed",
            Status::Cancelled => "cancelled",
        };
        // A row whose outcome record is not confirmed is never shown as plainly settled.
        let outcome = if model.outcome_recorded {
            outcome.to_owned()
        } else {
            format!("{outcome} (outcome not recorded)")
        };
        rows.push([
            sanitize(&model.model),
            outcome,
            optional(model.first_text),
            optional(model.total),
            model.bytes.to_string(),
        ]);
    }
    let mut widths = [0_usize; 5];
    for row in &rows {
        for (width, cell) in widths.iter_mut().zip(row) {
            *width = (*width).max(cell.chars().count());
        }
    }
    for row in &rows {
        let cells: Vec<String> = row
            .iter()
            .zip(widths)
            .map(|(cell, width)| format!("{cell:<width$}"))
            .collect();
        text.push_str(cells.join("  ").trim_end());
        text.push('\n');
    }
    text
}

#[cfg(test)]
mod tests {
    use super::*;

    fn model(name: &str, status: Status, answer: &str, bytes: u64) -> ModelReport {
        ModelReport {
            model: name.to_owned(),
            status,
            answer: answer.to_owned(),
            first_text: Some(Duration::from_millis(400)),
            total: Some(Duration::from_millis(2100)),
            bytes,
            outcome_recorded: true,
        }
    }

    #[test]
    fn report_follows_requested_order_and_has_a_table() {
        let report = CompareReport {
            compare_id: "c".to_owned(),
            models: vec![
                model("slow", Status::Completed, "Hello there", 11),
                model(
                    "other",
                    Status::Failed {
                        reason: "timed out waiting for the first response".to_owned(),
                    },
                    "",
                    0,
                ),
                ModelReport {
                    model: "ghost".to_owned(),
                    status: Status::Denied {
                        reason: "unknown model",
                    },
                    answer: String::new(),
                    first_text: None,
                    total: None,
                    bytes: 0,
                    outcome_recorded: true,
                },
            ],
            cancelled: false,
            unrecorded_outcomes: 0,
            first_outcome_error: None,
        };
        let text = format_report(&report);
        assert_eq!(
            text,
            "== slow ==\nHello there\n\n\
             == other ==\n(failed: timed out waiting for the first response)\n\n\
             == ghost ==\n(denied: unknown model)\n\n\
             model  outcome    first text  total  bytes\n\
             slow   completed  0.4 s       2.1 s  11\n\
             other  failed     0.4 s       2.1 s  0\n\
             ghost  denied     -           -      0\n"
        );
    }

    #[test]
    fn an_answer_ending_in_a_newline_is_not_given_a_second_one() {
        let report = CompareReport {
            compare_id: "c".to_owned(),
            models: vec![model("a", Status::Completed, "one\n", 4)],
            cancelled: false,
            unrecorded_outcomes: 0,
            first_outcome_error: None,
        };
        assert!(format_report(&report).starts_with("== a ==\none\n\nmodel"));
    }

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
    async fn no_compare_id_refuses_before_any_record() {
        for make_id in [exhausted as fn() -> Result<String, IdError>, unreadable] {
            let (mut audit, appends, config) = counted_log_and_config();
            let result = compare_identified(
                make_id,
                &config,
                &mut audit,
                &["local".to_owned(), "other".to_owned()],
                "hello",
                &Timeouts::DEFAULT,
                &mut tokio::io::sink(),
                std::future::pending(),
                PROGRESS_TICK,
            )
            .await;
            let Err(error) = result else {
                panic!("expected a refusal, got {result:?}");
            };
            assert!(matches!(error, CompareError::IdUnavailable(_)), "{error:?}");
            assert!(
                error
                    .to_string()
                    .ends_with("; nothing was recorded and no model was contacted"),
                "{error}"
            );
            assert_eq!(appends.load(std::sync::atomic::Ordering::Relaxed), 0);
        }
    }
}
