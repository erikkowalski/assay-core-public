//! End-to-end tests of the request lifecycle against a fake model server.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;

use assay_core::audit::{AuditLog, AuditSink};
use assay_core::config::Config;
use assay_core::model_client::Timeouts;
use assay_core::run::{Outcome, RunError, run};
use common::*;
use std::io;
use std::path::PathBuf;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll};
use std::time::{Duration, Instant};
use tokio::sync::oneshot;

const LIMIT: Duration = Duration::from_secs(10);

/// Output that the test can read while the run is still writing to it.
#[derive(Clone, Default)]
struct SharedOut(Arc<Mutex<Vec<u8>>>);

impl SharedOut {
    fn text(&self) -> String {
        String::from_utf8_lossy(&self.0.lock().unwrap()).to_string()
    }
}

impl tokio::io::AsyncWrite for SharedOut {
    fn poll_write(
        self: Pin<&mut Self>,
        _: &mut Context<'_>,
        bytes: &[u8],
    ) -> Poll<io::Result<usize>> {
        self.0.lock().unwrap().extend_from_slice(bytes);
        Poll::Ready(Ok(bytes.len()))
    }
    fn poll_flush(self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<io::Result<()>> {
        Poll::Ready(Ok(()))
    }
    fn poll_shutdown(self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<io::Result<()>> {
        Poll::Ready(Ok(()))
    }
}

/// An audit sink that accepts `ok_writes` appends and then fails; `sync_fails` makes
/// every sync fail instead.
struct FailingSink {
    ok_writes: usize,
    sync_fails: bool,
}

impl AuditSink for FailingSink {
    fn append(&mut self, _line: &[u8]) -> io::Result<()> {
        if self.ok_writes == 0 {
            return Err(io::Error::other("disk full (simulated)"));
        }
        self.ok_writes -= 1;
        Ok(())
    }
    fn sync(&mut self) -> io::Result<()> {
        if self.sync_fails {
            return Err(io::Error::other("sync failed (simulated)"));
        }
        Ok(())
    }
}

/// An audit sink that records each call. Before recording a sync it waits 200 ms and
/// then reads how many connections the fake server has accepted. The server runs on its
/// own threads, so if the client had already connected, the server would have accepted
/// it by then and the count would not be 0.
struct RecordingSink {
    events: Arc<Mutex<Vec<String>>>,
    connections: Arc<AtomicUsize>,
}

impl AuditSink for RecordingSink {
    fn append(&mut self, _line: &[u8]) -> io::Result<()> {
        self.events.lock().unwrap().push("append".to_owned());
        Ok(())
    }
    fn sync(&mut self) -> io::Result<()> {
        std::thread::sleep(Duration::from_millis(200));
        let count = self.connections.load(Ordering::SeqCst);
        self.events
            .lock()
            .unwrap()
            .push(format!("sync ({count} connections)"));
        Ok(())
    }
}

/// Output that accepts the first `capacity` bytes and then blocks forever, like a pipe
/// that fills up and is never read.
#[derive(Clone)]
struct FillingOut {
    accepted: Arc<Mutex<Vec<u8>>>,
    capacity: usize,
}

impl tokio::io::AsyncWrite for FillingOut {
    fn poll_write(
        self: Pin<&mut Self>,
        _: &mut Context<'_>,
        bytes: &[u8],
    ) -> Poll<io::Result<usize>> {
        let mut accepted = self.accepted.lock().unwrap();
        let room = self.capacity - accepted.len();
        if room == 0 {
            return Poll::Pending;
        }
        let take = room.min(bytes.len());
        accepted.extend_from_slice(&bytes[..take]);
        Poll::Ready(Ok(take))
    }
    fn poll_flush(self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<io::Result<()>> {
        Poll::Ready(Ok(()))
    }
    fn poll_shutdown(self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<io::Result<()>> {
        Poll::Ready(Ok(()))
    }
}

struct Setup {
    config: Config,
    audit_path: PathBuf,
    /// Keeps the test directory alive (removed when the test ends).
    _dir: TempDir,
}

fn setup(name: &str, models: &[(&str, String)]) -> Setup {
    let dir = temp_dir(name);
    let audit_path = dir.join("audit.jsonl");
    let config_path = dir.join("assay.json");
    std::fs::write(&config_path, config_json(&audit_path, models)).unwrap();
    Setup {
        config: Config::load(&config_path).unwrap(),
        audit_path,
        _dir: dir,
    }
}

const FAST: Timeouts = Timeouts {
    connect: Duration::from_secs(2),
    first_text: Duration::from_millis(400),
    idle: Duration::from_millis(400),
};

fn never() -> std::future::Pending<()> {
    std::future::pending()
}

fn sink() -> tokio::io::Sink {
    tokio::io::sink()
}

#[tokio::test]
async fn streams_incrementally_and_records_decision_and_outcome() {
    let (request_tx, request_rx) = oneshot::channel();
    let (release_tx, release_rx) = oneshot::channel::<()>();
    let server = serve(|mut stream| async move {
        request_tx.send(read_request(&mut stream).await).unwrap();
        send(&mut stream, STREAM_HEADERS).await;
        send(&mut stream, &chunk(&token("Hello"))).await;
        // Hold the rest back until the test has seen "Hello" printed. If the client
        // only printed at the end, this would never be released and the test would fail.
        release_rx.await.unwrap();
        send(&mut stream, &chunk(&token(" world"))).await;
        send(&mut stream, &chunk(DONE)).await;
        send(&mut stream, LAST_CHUNK).await;
    })
    .await;
    let setup = setup("stream", &[("local", server.addr.to_string())]);
    let mut audit = AuditLog::open(&setup.audit_path).unwrap();
    let out = SharedOut::default();
    let mut writer = out.clone();

    let watcher = async {
        let deadline = Instant::now() + Duration::from_secs(5);
        while !out.text().contains("Hello") {
            assert!(
                Instant::now() < deadline,
                "first token was not printed before the stream ended"
            );
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert!(
            !out.text().contains("world"),
            "rest of stream arrived early"
        );
        release_tx.send(()).unwrap();
    };
    let (outcome, ()) = within(LIMIT, async {
        tokio::join!(
            run(
                &setup.config,
                &mut audit,
                "local",
                "Say hello",
                &Timeouts::DEFAULT,
                &mut writer,
                never()
            ),
            watcher
        )
    })
    .await;

    assert_eq!(outcome.unwrap(), Outcome::Completed { output_bytes: 11 });
    assert_eq!(out.text(), "Hello world");

    let request = request_rx.await.unwrap();
    assert!(
        request.starts_with("POST /v1/chat/completions HTTP/1.1\r\n"),
        "{request}"
    );
    assert!(
        request
            .to_lowercase()
            .contains(&format!("host: {}\r\n", server.addr)),
        "{request}"
    );
    assert!(request.contains("\"model\":\"test-model\""), "{request}");
    assert!(request.contains("\"stream\":true"), "{request}");

    let records = audit_records(&setup.audit_path);
    assert_eq!(records.len(), 2);
    assert_eq!(records[0]["event"], "decision");
    assert_eq!(records[0]["decision"], "allow");
    assert_eq!(records[0]["target"], server.addr.to_string());
    assert_eq!(records[1]["event"], "outcome");
    assert_eq!(records[1]["outcome"], "completed");
    assert_eq!(records[1]["output_bytes"], 11);
    assert_eq!(records[0]["request_id"], records[1]["request_id"]);
}

#[tokio::test]
async fn denied_requests_never_connect() {
    let server = serve(|_stream| async {}).await;
    let port = server.addr.port();
    let setup = setup(
        "deny",
        &[
            // A hostname that would reach the fake server if it were resolved.
            ("by-name", format!("localhost:{port}")),
            ("mapped", format!("[::ffff:127.0.0.1]:{port}")),
        ],
    );
    // This test does not use the dial recorder: both fixtures above are refused by policy
    // before any connection (`localhost` is not an IP:port literal; the IPv4-mapped form is not
    // treated as loopback). For `run`, an address that is not loopback is covered only by the
    // pure policy unit test in `src/policy.rs`, so no test that can open a real socket names one.
    let mut audit = AuditLog::open(&setup.audit_path).unwrap();
    // The last model name tries to smuggle a fake "allow" record into the log.
    let injected = "evil\n{\"event\":\"decision\",\"decision\":\"allow\"}";
    let cases = [
        ("by-name", "address is not an IP:port literal"),
        ("mapped", "address is not loopback"),
        ("missing", "unknown model"),
        (injected, "unknown model"),
    ];
    for (model, expected) in cases {
        let outcome = within(
            LIMIT,
            run(
                &setup.config,
                &mut audit,
                model,
                "hi",
                &FAST,
                &mut sink(),
                never(),
            ),
        )
        .await;
        assert_eq!(outcome.unwrap(), Outcome::Denied { reason: expected });
    }
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert_eq!(server.connections(), 0);

    let text = std::fs::read_to_string(&setup.audit_path).unwrap();
    assert_eq!(
        text.lines().count(),
        4,
        "one line per decision, nothing injected"
    );
    let records = audit_records(&setup.audit_path);
    for (record, (model, expected)) in records.iter().zip(cases) {
        assert_eq!(record["event"], "decision");
        assert_eq!(record["decision"], "deny");
        assert_eq!(record["model"], model);
        assert_eq!(record["reason"], expected);
    }
}

#[test]
fn decision_is_appended_and_synced_before_connecting() {
    // The fake server runs on its own runtime and threads; the request runs on a
    // single-threaded runtime like the real program's.
    let server_runtime = tokio::runtime::Runtime::new().unwrap();
    let server = server_runtime.block_on(serve(|mut stream| async move {
        read_request(&mut stream).await;
        send(&mut stream, STREAM_HEADERS).await;
        send(&mut stream, &chunk(&token("Hi"))).await;
        send(&mut stream, &chunk(DONE)).await;
        send(&mut stream, LAST_CHUNK).await;
    }));
    let setup = setup("sync-order", &[("local", server.addr.to_string())]);
    let events = Arc::new(Mutex::new(Vec::new()));
    let mut audit = AuditLog::from_sink(Box::new(RecordingSink {
        events: Arc::clone(&events),
        connections: server.counter(),
    }));
    let client_runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let outcome = client_runtime.block_on(within(
        LIMIT,
        run(
            &setup.config,
            &mut audit,
            "local",
            "hi",
            &FAST,
            &mut sink(),
            never(),
        ),
    ));
    assert_eq!(outcome.unwrap(), Outcome::Completed { output_bytes: 2 });
    assert_eq!(
        *events.lock().unwrap(),
        [
            "append",
            "sync (0 connections)",
            "append",
            "sync (1 connections)"
        ]
    );
}

#[tokio::test]
async fn unrecordable_decision_refuses_before_connecting() {
    let server = serve(|_stream| async {}).await;
    let setup = setup("audit-decision", &[("local", server.addr.to_string())]);
    for sink_kind in [
        FailingSink {
            ok_writes: 0,
            sync_fails: false,
        }, // the append fails
        FailingSink {
            ok_writes: 9,
            sync_fails: true,
        }, // the append works, the sync fails
    ] {
        let mut audit = AuditLog::from_sink(Box::new(sink_kind));
        let result = within(
            LIMIT,
            run(
                &setup.config,
                &mut audit,
                "local",
                "hi",
                &FAST,
                &mut sink(),
                never(),
            ),
        )
        .await;
        assert!(matches!(result, Err(RunError::DecisionNotRecorded(_))));
    }
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert_eq!(server.connections(), 0);
}

#[tokio::test]
async fn unrecordable_outcome_is_an_error_not_a_success() {
    let server = serve(|mut stream| async move {
        read_request(&mut stream).await;
        send(&mut stream, STREAM_HEADERS).await;
        send(&mut stream, &chunk(&token("Hi"))).await;
        send(&mut stream, &chunk(DONE)).await;
        send(&mut stream, LAST_CHUNK).await;
    })
    .await;
    let setup = setup("audit-outcome", &[("local", server.addr.to_string())]);
    let mut audit = AuditLog::from_sink(Box::new(FailingSink {
        ok_writes: 1,
        sync_fails: false,
    }));
    let result = within(
        LIMIT,
        run(
            &setup.config,
            &mut audit,
            "local",
            "hi",
            &FAST,
            &mut sink(),
            never(),
        ),
    )
    .await;
    match result {
        Err(RunError::OutcomeNotRecorded { outcome, .. }) => {
            assert_eq!(outcome, Outcome::Completed { output_bytes: 2 });
        }
        other => panic!("expected OutcomeNotRecorded, got {other:?}"),
    }
}

#[tokio::test]
async fn cancelling_mid_stream_closes_the_connection_and_is_recorded() {
    let (closed_tx, closed_rx) = oneshot::channel();
    let server = serve(|mut stream| async move {
        read_request(&mut stream).await;
        send(&mut stream, STREAM_HEADERS).await;
        send(&mut stream, &chunk(&token("Hello"))).await;
        wait_for_close(&mut stream).await;
        closed_tx.send(Instant::now()).unwrap();
    })
    .await;
    let setup = setup("cancel", &[("local", server.addr.to_string())]);
    let mut audit = AuditLog::open(&setup.audit_path).unwrap();
    let out = SharedOut::default();
    let mut writer = out.clone();
    let (cancel_tx, cancel_rx) = oneshot::channel::<()>();
    let cancel = async {
        let _ = cancel_rx.await;
    };
    let trigger = async {
        while !out.text().contains("Hello") {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        let cancelled_at = Instant::now();
        cancel_tx.send(()).unwrap();
        cancelled_at
    };
    let (outcome, cancelled_at) = within(LIMIT, async {
        tokio::join!(
            run(
                &setup.config,
                &mut audit,
                "local",
                "hi",
                &Timeouts::DEFAULT,
                &mut writer,
                cancel
            ),
            trigger
        )
    })
    .await;
    assert_eq!(outcome.unwrap(), Outcome::Cancelled { output_bytes: 5 });
    let closed_at = within(Duration::from_secs(1), closed_rx).await.unwrap();
    assert!(closed_at.duration_since(cancelled_at) < Duration::from_secs(1));
    let records = audit_records(&setup.audit_path);
    assert_eq!(records[1]["outcome"], "cancelled");
}

#[tokio::test]
async fn cancelling_before_the_first_text_is_recorded() {
    let (requested_tx, requested_rx) = oneshot::channel::<()>();
    let server = serve(|mut stream| async move {
        read_request(&mut stream).await;
        send(&mut stream, STREAM_HEADERS).await;
        // No text at all, as when a local model is still loading.
        requested_tx.send(()).unwrap();
        wait_for_close(&mut stream).await;
    })
    .await;
    let setup = setup("cancel-early", &[("local", server.addr.to_string())]);
    let mut audit = AuditLog::open(&setup.audit_path).unwrap();
    let cancel = async {
        let _ = requested_rx.await;
    };
    let outcome = within(
        LIMIT,
        run(
            &setup.config,
            &mut audit,
            "local",
            "hi",
            &Timeouts::DEFAULT,
            &mut sink(),
            cancel,
        ),
    )
    .await;
    assert_eq!(outcome.unwrap(), Outcome::Cancelled { output_bytes: 0 });
    assert_eq!(audit_records(&setup.audit_path)[1]["outcome"], "cancelled");
}

#[tokio::test]
async fn cancelling_while_output_is_blocked_still_counts_every_byte_received() {
    let server = serve(|mut stream| async move {
        read_request(&mut stream).await;
        send(&mut stream, STREAM_HEADERS).await;
        send(&mut stream, &chunk(&token("Hello"))).await;
        wait_for_close(&mut stream).await;
    })
    .await;
    let setup = setup(
        "cancel-blocked-output",
        &[("local", server.addr.to_string())],
    );
    let mut audit = AuditLog::open(&setup.audit_path).unwrap();
    // Takes "Hel" and then blocks, so the run is stuck partway through "Hello".
    let mut out = FillingOut {
        accepted: Arc::new(Mutex::new(Vec::new())),
        capacity: 3,
    };
    let cancel = tokio::time::sleep(Duration::from_millis(300));
    let outcome = within(
        LIMIT,
        run(
            &setup.config,
            &mut audit,
            "local",
            "hi",
            &Timeouts::DEFAULT,
            &mut out,
            cancel,
        ),
    )
    .await;
    // All five bytes of "Hello" arrived, although only "Hel" reached the output.
    assert_eq!(outcome.unwrap(), Outcome::Cancelled { output_bytes: 5 });
    assert_eq!(audit_records(&setup.audit_path)[1]["output_bytes"], 5);
}

/// An audit sink for the ordering tests. When the outcome record (the second append)
/// arrives, it waits up to 2 s for the fake server to report that the connection has
/// closed, and remembers whether that happened.
struct OrderingSink {
    appends: usize,
    server_saw_close: Arc<AtomicBool>,
    closed_before_outcome: Arc<Mutex<Option<bool>>>,
}

impl AuditSink for OrderingSink {
    fn append(&mut self, _line: &[u8]) -> io::Result<()> {
        self.appends += 1;
        if self.appends == 2 {
            let deadline = Instant::now() + Duration::from_secs(2);
            while !self.server_saw_close.load(Ordering::SeqCst) && Instant::now() < deadline {
                std::thread::sleep(Duration::from_millis(5));
            }
            *self.closed_before_outcome.lock().unwrap() =
                Some(self.server_saw_close.load(Ordering::SeqCst));
        }
        Ok(())
    }
    fn sync(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// Runs one request with the fake server on its own runtime and threads, and the
/// request on a single-threaded runtime like the real program's. While the outcome is
/// being written, the request's runtime is busy, so if the socket were still open at
/// that moment, nothing could close it, and the server would never see a close.
fn closed_before_outcome(finish: bool) -> (Outcome, bool) {
    let server_runtime = tokio::runtime::Runtime::new().unwrap();
    let saw_close = Arc::new(AtomicBool::new(false));
    let server_flag = Arc::clone(&saw_close);
    let (requested_tx, requested_rx) = oneshot::channel::<()>();
    let server = server_runtime.block_on(serve(move |mut stream| async move {
        read_request(&mut stream).await;
        send(&mut stream, STREAM_HEADERS).await;
        if finish {
            send(&mut stream, &chunk(&token("Hi"))).await;
            send(&mut stream, &chunk(DONE)).await;
            send(&mut stream, LAST_CHUNK).await;
        }
        let _ = requested_tx.send(());
        wait_for_close(&mut stream).await;
        server_flag.store(true, Ordering::SeqCst);
    }));

    let setup = setup("ordering", &[("local", server.addr.to_string())]);
    let result = Arc::new(Mutex::new(None));
    let mut audit = AuditLog::from_sink(Box::new(OrderingSink {
        appends: 0,
        server_saw_close: saw_close,
        closed_before_outcome: Arc::clone(&result),
    }));
    let client_runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let outcome = client_runtime.block_on(async {
        let cancel = async {
            if finish {
                std::future::pending::<()>().await;
            }
            let _ = requested_rx.await;
        };
        within(
            LIMIT,
            run(
                &setup.config,
                &mut audit,
                "local",
                "hi",
                &Timeouts::DEFAULT,
                &mut sink(),
                cancel,
            ),
        )
        .await
        .unwrap()
    });
    let closed_first = result.lock().unwrap().unwrap();
    (outcome, closed_first)
}

#[test]
fn connection_is_closed_before_a_cancelled_outcome_is_recorded() {
    let (outcome, closed_first) = closed_before_outcome(false);
    assert_eq!(outcome, Outcome::Cancelled { output_bytes: 0 });
    assert!(
        closed_first,
        "the cancelled outcome was recorded while the connection was open"
    );
}

#[test]
fn connection_is_closed_before_a_completed_outcome_is_recorded() {
    let (outcome, closed_first) = closed_before_outcome(true);
    assert_eq!(outcome, Outcome::Completed { output_bytes: 2 });
    assert!(
        closed_first,
        "the completed outcome was recorded while the connection was open"
    );
}

/// Runs one request against a server that misbehaves in a given way and returns the
/// failure reason, after checking the outcome record says `failed`.
async fn failure_reason<F, Fut>(name: &str, handler: F) -> String
where
    F: FnOnce(tokio::net::TcpStream) -> Fut + Send + 'static,
    Fut: std::future::Future<Output = ()> + Send + 'static,
{
    let server = serve(handler).await;
    let setup = setup(name, &[("local", server.addr.to_string())]);
    let mut audit = AuditLog::open(&setup.audit_path).unwrap();
    let outcome = within(
        LIMIT,
        run(
            &setup.config,
            &mut audit,
            "local",
            "hi",
            &FAST,
            &mut sink(),
            never(),
        ),
    )
    .await;
    let Outcome::Failed { reason, .. } = outcome.unwrap() else {
        panic!("{name}: expected a failure");
    };
    let records = audit_records(&setup.audit_path);
    assert_eq!(records[1]["outcome"], "failed", "{name}");
    assert_eq!(records[1]["reason"], reason.as_str(), "{name}");
    assert_eq!(server.connections(), 1, "{name}: exactly one connection");
    reason
}

#[tokio::test]
async fn server_errors_are_reported_as_failures() {
    let reason = failure_reason("status", |mut stream| async move {
        read_request(&mut stream).await;
        send(
            &mut stream,
            "HTTP/1.1 500 Internal Server Error\r\nContent-Length: 0\r\n\r\n",
        )
        .await;
    })
    .await;
    assert_eq!(reason, "server returned status 500");
}

#[tokio::test]
async fn redirects_are_not_followed() {
    // The redirect points at a second loopback server, so following it would be seen there
    // (and could reach nothing else).
    let trap = serve(|_stream| async {}).await;
    let redirect = format!(
        "HTTP/1.1 302 Found\r\nLocation: http://{}/steal\r\nContent-Length: 0\r\n\r\n",
        trap.addr
    );
    let reason = failure_reason("redirect", move |mut stream| async move {
        read_request(&mut stream).await;
        send(&mut stream, &redirect).await;
    })
    .await;
    assert_eq!(reason, "server returned status 302");
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert_eq!(trap.connections(), 0);
}

#[tokio::test]
async fn a_server_that_never_answers_times_out() {
    let reason = failure_reason("no-headers", |mut stream| async move {
        read_request(&mut stream).await;
        wait_for_close(&mut stream).await;
    })
    .await;
    assert_eq!(reason, "timed out waiting for the first response");
}

#[tokio::test]
async fn a_silent_server_times_out_before_the_first_text() {
    let reason = failure_reason("silent", |mut stream| async move {
        read_request(&mut stream).await;
        send(&mut stream, STREAM_HEADERS).await;
        wait_for_close(&mut stream).await;
    })
    .await;
    assert_eq!(reason, "timed out waiting for the first text");
}

#[tokio::test]
async fn a_stalled_stream_times_out() {
    let reason = failure_reason("stall", |mut stream| async move {
        read_request(&mut stream).await;
        send(&mut stream, STREAM_HEADERS).await;
        send(&mut stream, &chunk(&token("Hel"))).await;
        wait_for_close(&mut stream).await;
    })
    .await;
    assert_eq!(reason, "timed out waiting for more of the stream");
}

#[tokio::test]
async fn a_malformed_stream_fails_without_panicking() {
    let reason = failure_reason("malformed", |mut stream| async move {
        read_request(&mut stream).await;
        send(&mut stream, STREAM_HEADERS).await;
        send(&mut stream, &chunk("data: {not json\n\n")).await;
        wait_for_close(&mut stream).await;
    })
    .await;
    assert_eq!(reason, "malformed stream: data line is not valid JSON");
}

#[tokio::test]
async fn an_oversized_line_is_rejected() {
    let reason = failure_reason("oversized", |mut stream| async move {
        read_request(&mut stream).await;
        send(&mut stream, STREAM_HEADERS).await;
        let line = format!("data: {}\n", "x".repeat(1024 * 1024 + 10));
        send(&mut stream, &chunk(&line)).await;
        wait_for_close(&mut stream).await;
    })
    .await;
    assert_eq!(reason, "malformed stream: line too long");
}

#[tokio::test]
async fn a_stream_that_stops_before_done_fails() {
    let reason = failure_reason("early-end", |mut stream| async move {
        read_request(&mut stream).await;
        // No length and no chunking: the body ends when the server closes.
        send(&mut stream, "HTTP/1.1 200 OK\r\nConnection: close\r\n\r\n").await;
        send(&mut stream, &token("Hel")).await;
    })
    .await;
    assert_eq!(reason, "stream ended before [DONE]");
}

#[tokio::test]
async fn an_unreachable_server_fails() {
    let addr = closed_port().await;
    let setup = setup("down", &[("local", addr.to_string())]);
    let mut audit = AuditLog::open(&setup.audit_path).unwrap();
    let outcome = within(
        LIMIT,
        run(
            &setup.config,
            &mut audit,
            "local",
            "hi",
            &FAST,
            &mut sink(),
            never(),
        ),
    )
    .await;
    let Outcome::Failed { reason, .. } = outcome.unwrap() else {
        panic!("expected a failure");
    };
    assert!(reason.starts_with("cannot connect"), "{reason}");
    assert_eq!(audit_records(&setup.audit_path)[1]["outcome"], "failed");
}

/// ESC colour codes, DEL, a C1 control (U+009B, a one-character escape introducer for
/// some terminals) and a carriage return. 18 bytes as received.
const HOSTILE: &str = "A\u{1b}[31mred\u{1b}[0m\u{7f}\u{9b}z\r";
const HOSTILE_SHOWN: &str = "A\\x1b[31mred\\x1b[0m\\x7f\\u{9b}z\\x0d";

fn has_control_bytes(bytes: &[u8]) -> bool {
    String::from_utf8_lossy(bytes)
        .chars()
        .any(|c| c.is_control() && c != '\n' && c != '\t')
}

#[tokio::test]
async fn control_characters_are_shown_as_text_but_counted_as_received() {
    let server = serve(|mut stream| async move {
        read_request(&mut stream).await;
        send(&mut stream, STREAM_HEADERS).await;
        send(&mut stream, &chunk(&token(HOSTILE))).await;
        send(&mut stream, &chunk(DONE)).await;
        send(&mut stream, LAST_CHUNK).await;
    })
    .await;
    let setup = setup("sanitize-run", &[("local", server.addr.to_string())]);
    let mut audit = AuditLog::open(&setup.audit_path).unwrap();
    let out = SharedOut::default();
    let mut writer = out.clone();
    let outcome = within(
        LIMIT,
        run(
            &setup.config,
            &mut audit,
            "local",
            "hi",
            &Timeouts::DEFAULT,
            &mut writer,
            never(),
        ),
    )
    .await;
    let written = out.0.lock().unwrap().clone();
    assert!(!has_control_bytes(&written), "{written:?}");
    assert_eq!(String::from_utf8(written).unwrap(), HOSTILE_SHOWN);
    // The evidence stays faithful: the bytes the model sent, not the bytes shown.
    assert_eq!(outcome.unwrap(), Outcome::Completed { output_bytes: 18 });
    assert_eq!(audit_records(&setup.audit_path)[1]["output_bytes"], 18);
}

#[tokio::test]
async fn an_escape_sequence_split_across_chunks_is_still_shown_as_text() {
    let server = serve(|mut stream| async move {
        read_request(&mut stream).await;
        send(&mut stream, STREAM_HEADERS).await;
        send(&mut stream, &chunk(&token("start \u{1b}"))).await;
        send(&mut stream, &chunk(&token("[31mred"))).await;
        send(&mut stream, &chunk(DONE)).await;
        send(&mut stream, LAST_CHUNK).await;
    })
    .await;
    let setup = setup("sanitize-split", &[("local", server.addr.to_string())]);
    let mut audit = AuditLog::open(&setup.audit_path).unwrap();
    let out = SharedOut::default();
    let mut writer = out.clone();
    let outcome = within(
        LIMIT,
        run(
            &setup.config,
            &mut audit,
            "local",
            "hi",
            &Timeouts::DEFAULT,
            &mut writer,
            never(),
        ),
    )
    .await;
    let written = out.0.lock().unwrap().clone();
    assert!(!has_control_bytes(&written), "{written:?}");
    assert_eq!(String::from_utf8(written).unwrap(), "start \\x1b[31mred");
    assert_eq!(outcome.unwrap(), Outcome::Completed { output_bytes: 14 });
}

#[tokio::test]
async fn cancelling_while_an_escape_is_half_written_still_counts_what_was_received() {
    let server = serve(|mut stream| async move {
        read_request(&mut stream).await;
        send(&mut stream, STREAM_HEADERS).await;
        send(&mut stream, &chunk(&token("A\u{1b}B"))).await;
        wait_for_close(&mut stream).await;
    })
    .await;
    let setup = setup("sanitize-half", &[("local", server.addr.to_string())]);
    let mut audit = AuditLog::open(&setup.audit_path).unwrap();
    // Takes "A" and the first two bytes of the four-byte replacement `\x1b`, then blocks.
    let accepted = Arc::new(Mutex::new(Vec::new()));
    let mut out = FillingOut {
        accepted: Arc::clone(&accepted),
        capacity: 3,
    };
    let cancel = tokio::time::sleep(Duration::from_millis(300));
    let outcome = within(
        LIMIT,
        run(
            &setup.config,
            &mut audit,
            "local",
            "hi",
            &Timeouts::DEFAULT,
            &mut out,
            cancel,
        ),
    )
    .await;
    assert_eq!(accepted.lock().unwrap().as_slice(), b"A\\x");
    // The three bytes the model sent ("A", ESC, "B") are all counted, although the output
    // only took part of the replacement for ESC.
    assert_eq!(outcome.unwrap(), Outcome::Cancelled { output_bytes: 3 });
    assert_eq!(audit_records(&setup.audit_path)[1]["output_bytes"], 3);
}

/// Output that accepts the first `capacity` bytes and then fails, like a closed pipe.
struct BreakingOut {
    accepted: Arc<Mutex<Vec<u8>>>,
    capacity: usize,
}

impl tokio::io::AsyncWrite for BreakingOut {
    fn poll_write(
        self: Pin<&mut Self>,
        _: &mut Context<'_>,
        bytes: &[u8],
    ) -> Poll<io::Result<usize>> {
        let mut accepted = self.accepted.lock().unwrap();
        let room = self.capacity - accepted.len();
        if room == 0 {
            return Poll::Ready(Err(io::ErrorKind::BrokenPipe.into()));
        }
        let take = room.min(bytes.len());
        accepted.extend_from_slice(&bytes[..take]);
        Poll::Ready(Ok(take))
    }
    fn poll_flush(self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<io::Result<()>> {
        Poll::Ready(Ok(()))
    }
    fn poll_shutdown(self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<io::Result<()>> {
        Poll::Ready(Ok(()))
    }
}

#[tokio::test]
async fn an_output_error_in_the_middle_of_an_escape_still_counts_what_was_received() {
    let server = serve(|mut stream| async move {
        read_request(&mut stream).await;
        send(&mut stream, STREAM_HEADERS).await;
        send(&mut stream, &chunk(&token("A\u{1b}B"))).await;
        wait_for_close(&mut stream).await;
    })
    .await;
    let setup = setup("sanitize-broken", &[("local", server.addr.to_string())]);
    let mut audit = AuditLog::open(&setup.audit_path).unwrap();
    // Takes "A" and the first two bytes of the replacement `\x1b`, then the pipe breaks.
    let accepted = Arc::new(Mutex::new(Vec::new()));
    let mut out = BreakingOut {
        accepted: Arc::clone(&accepted),
        capacity: 3,
    };
    let outcome = within(
        LIMIT,
        run(
            &setup.config,
            &mut audit,
            "local",
            "hi",
            &Timeouts::DEFAULT,
            &mut out,
            never(),
        ),
    )
    .await;
    assert_eq!(accepted.lock().unwrap().as_slice(), b"A\\x");
    match outcome.unwrap() {
        Outcome::Failed { output_bytes, .. } => assert_eq!(output_bytes, 3),
        other => panic!("expected a failure, got {other:?}"),
    }
    let records = audit_records(&setup.audit_path);
    assert_eq!(records[1]["outcome"], "failed");
    assert_eq!(records[1]["output_bytes"], 3);
}

/// Like `chunk`, but for bytes that may not be a whole number of characters.
fn byte_chunk(data: &[u8]) -> Vec<u8> {
    let mut chunk = format!("{:x}\r\n", data.len()).into_bytes();
    chunk.extend_from_slice(data);
    chunk.extend_from_slice(b"\r\n");
    chunk
}

#[tokio::test]
async fn a_two_byte_control_character_split_across_http_chunks_is_still_shown_as_text() {
    let server = serve(|mut stream| async move {
        use tokio::io::AsyncWriteExt;
        read_request(&mut stream).await;
        send(&mut stream, STREAM_HEADERS).await;
        // U+009B is the two bytes C2 9B. The first HTTP chunk ends between them.
        let event = token("a\u{9b}b").into_bytes();
        let cut = event.iter().position(|byte| *byte == 0xc2).unwrap() + 1;
        for part in [&event[..cut], &event[cut..]] {
            stream.write_all(&byte_chunk(part)).await.unwrap();
            stream.flush().await.unwrap();
            within(LIMIT, tokio::time::sleep(Duration::from_millis(50))).await;
        }
        send(&mut stream, &chunk(DONE)).await;
        send(&mut stream, LAST_CHUNK).await;
    })
    .await;
    let setup = setup("sanitize-c1-split", &[("local", server.addr.to_string())]);
    let mut audit = AuditLog::open(&setup.audit_path).unwrap();
    let out = SharedOut::default();
    let mut writer = out.clone();
    let outcome = within(
        LIMIT,
        run(
            &setup.config,
            &mut audit,
            "local",
            "hi",
            &Timeouts::DEFAULT,
            &mut writer,
            never(),
        ),
    )
    .await;
    let written = out.0.lock().unwrap().clone();
    assert_eq!(String::from_utf8(written).unwrap(), "a\\u{9b}b");
    assert_eq!(outcome.unwrap(), Outcome::Completed { output_bytes: 4 });
}

/// One HTTP chunk holding two pieces of text: the stream decodes both at once and hands
/// them out one at a time.
async fn two_pieces_in_one_chunk_server() -> FakeServer {
    serve(|mut stream| async move {
        read_request(&mut stream).await;
        send(&mut stream, STREAM_HEADERS).await;
        let both = format!("{}{}", token("Hello"), token("World"));
        send(&mut stream, &chunk(&both)).await;
        wait_for_close(&mut stream).await;
    })
    .await
}

#[tokio::test]
async fn text_decoded_but_not_yet_handed_over_is_counted_when_the_output_breaks() {
    let server = two_pieces_in_one_chunk_server().await;
    let setup = setup("count-queued-broken", &[("local", server.addr.to_string())]);
    let mut audit = AuditLog::open(&setup.audit_path).unwrap();
    // The output breaks while "Hello" is being written; "World" is still queued.
    let mut out = BreakingOut {
        accepted: Arc::new(Mutex::new(Vec::new())),
        capacity: 2,
    };
    let outcome = within(
        LIMIT,
        run(
            &setup.config,
            &mut audit,
            "local",
            "hi",
            &Timeouts::DEFAULT,
            &mut out,
            never(),
        ),
    )
    .await;
    match outcome.unwrap() {
        Outcome::Failed { output_bytes, .. } => assert_eq!(output_bytes, 10),
        other => panic!("expected a failure, got {other:?}"),
    }
    assert_eq!(audit_records(&setup.audit_path)[1]["output_bytes"], 10);
}

#[tokio::test]
async fn text_decoded_but_not_yet_handed_over_is_counted_when_cancelled() {
    let server = two_pieces_in_one_chunk_server().await;
    let setup = setup(
        "count-queued-cancelled",
        &[("local", server.addr.to_string())],
    );
    let mut audit = AuditLog::open(&setup.audit_path).unwrap();
    // The output blocks while "Hello" is being written; "World" is still queued.
    let mut out = FillingOut {
        accepted: Arc::new(Mutex::new(Vec::new())),
        capacity: 2,
    };
    let cancel = tokio::time::sleep(Duration::from_millis(300));
    let outcome = within(
        LIMIT,
        run(
            &setup.config,
            &mut audit,
            "local",
            "hi",
            &Timeouts::DEFAULT,
            &mut out,
            cancel,
        ),
    )
    .await;
    assert_eq!(outcome.unwrap(), Outcome::Cancelled { output_bytes: 10 });
    assert_eq!(audit_records(&setup.audit_path)[1]["output_bytes"], 10);
}

#[tokio::test]
async fn bidi_zero_width_and_tag_characters_are_shown_as_text_and_counted_as_received() {
    // U+202E (3 bytes), U+200B (3), a tag character U+E0041 (4), and text around them.
    let hostile = "gnp\u{202e}exe\u{200b}.png\u{e0041}";
    let server = serve(move |mut stream| async move {
        read_request(&mut stream).await;
        send(&mut stream, STREAM_HEADERS).await;
        send(&mut stream, &chunk(&token(hostile))).await;
        send(&mut stream, &chunk(DONE)).await;
        send(&mut stream, LAST_CHUNK).await;
    })
    .await;
    let setup = setup("sanitize-unicode", &[("local", server.addr.to_string())]);
    let mut audit = AuditLog::open(&setup.audit_path).unwrap();
    let out = SharedOut::default();
    let mut writer = out.clone();
    let outcome = within(
        LIMIT,
        run(
            &setup.config,
            &mut audit,
            "local",
            "hi",
            &Timeouts::DEFAULT,
            &mut writer,
            never(),
        ),
    )
    .await;
    let written = String::from_utf8(out.0.lock().unwrap().clone()).unwrap();
    assert_eq!(
        written, "gnp\\u{202e}exe\\u{200b}.png\\u{e0041}",
        "nothing that reorders or hides text may reach the output"
    );
    // "gnp" 3 + U+202E 3 + "exe" 3 + U+200B 3 + ".png" 4 + U+E0041 4 = 20 bytes as sent.
    let raw = hostile.len() as u64;
    assert_eq!(raw, 20);
    assert_eq!(outcome.unwrap(), Outcome::Completed { output_bytes: raw });
    assert_eq!(audit_records(&setup.audit_path)[1]["output_bytes"], raw);
}

#[tokio::test]
async fn a_three_byte_bidi_character_split_across_http_chunks_is_still_shown_as_text() {
    let server = serve(|mut stream| async move {
        use tokio::io::AsyncWriteExt;
        read_request(&mut stream).await;
        send(&mut stream, STREAM_HEADERS).await;
        // U+202E is the three bytes E2 80 AE. The first HTTP chunk ends after E2 80.
        let event = token("a\u{202e}b").into_bytes();
        let cut = event.iter().position(|byte| *byte == 0xe2).unwrap() + 2;
        for part in [&event[..cut], &event[cut..]] {
            stream.write_all(&byte_chunk(part)).await.unwrap();
            stream.flush().await.unwrap();
            within(LIMIT, tokio::time::sleep(Duration::from_millis(50))).await;
        }
        send(&mut stream, &chunk(DONE)).await;
        send(&mut stream, LAST_CHUNK).await;
    })
    .await;
    let setup = setup("sanitize-bidi-split", &[("local", server.addr.to_string())]);
    let mut audit = AuditLog::open(&setup.audit_path).unwrap();
    let out = SharedOut::default();
    let mut writer = out.clone();
    let outcome = within(
        LIMIT,
        run(
            &setup.config,
            &mut audit,
            "local",
            "hi",
            &Timeouts::DEFAULT,
            &mut writer,
            never(),
        ),
    )
    .await;
    let written = out.0.lock().unwrap().clone();
    assert_eq!(String::from_utf8(written).unwrap(), "a\\u{202e}b");
    assert_eq!(outcome.unwrap(), Outcome::Completed { output_bytes: 5 });
}

/// The text after the blank line that ends the HTTP headers.
fn request_body(request: &str) -> &str {
    request
        .split_once("\r\n\r\n")
        .map(|(_, body)| body)
        .unwrap()
}

const SINGLE_PROMPT_BODY: &str =
    r#"{"model":"test-model","messages":[{"role":"user","content":"Say hello"}],"stream":true}"#;

#[tokio::test]
async fn the_run_request_body_is_exactly_one_user_message() {
    // Regression guard (Task 9, slice 2): conversations were added to the client, and the
    // request `run` sends must stay byte-for-byte what it always was.
    let seen = Arc::new(Mutex::new(String::new()));
    let keep = Arc::clone(&seen);
    let server = serve(move |mut stream| async move {
        *keep.lock().unwrap() = read_request(&mut stream).await;
        send(&mut stream, STREAM_HEADERS).await;
        send(&mut stream, &chunk(&token("ok"))).await;
        send(&mut stream, &chunk(DONE)).await;
        send(&mut stream, LAST_CHUNK).await;
    })
    .await;
    let setup = setup("body-run", &[("m", server.addr.to_string())]);
    let mut audit = AuditLog::open(&setup.audit_path).unwrap();
    let outcome = within(
        LIMIT,
        run(
            &setup.config,
            &mut audit,
            "m",
            "Say hello",
            &Timeouts::DEFAULT,
            &mut SharedOut::default(),
            std::future::pending::<()>(),
        ),
    )
    .await
    .unwrap();
    assert!(matches!(outcome, Outcome::Completed { .. }));
    let request = seen.lock().unwrap().clone();
    assert_eq!(request_body(&request), SINGLE_PROMPT_BODY);
    assert!(request.starts_with("POST /v1/chat/completions HTTP/1.1\r\n"));
    assert!(
        request.contains(&format!("content-length: {}", SINGLE_PROMPT_BODY.len()))
            || request.contains(&format!("Content-Length: {}", SINGLE_PROMPT_BODY.len())),
        "{request}"
    );
}

// ---------------------------------------------------------------------------------------
// The test-directory guard itself (`common::TempDir`)
// ---------------------------------------------------------------------------------------

/// Unlinks a symbolic link that a test made, after looking again, right now, that the path is
/// still a link (never a directory, never followed): the one hand removal in these tests, so it
/// has its own fresh check instead of relying on what was true earlier.
#[cfg(unix)]
fn remove_link(path: &std::path::Path) {
    let meta = std::fs::symlink_metadata(path).unwrap();
    assert!(meta.file_type().is_symlink(), "{path:?} is not a link");
    std::fs::remove_file(path).unwrap();
}

// These tests need the Unix identity check and `symlink`; elsewhere the guard never removes.
#[cfg(unix)]
#[test]
fn a_test_directory_goes_with_its_test_and_only_if_it_is_still_the_same_directory() {
    // Removed when the guard ends, with what is in it.
    let guard = temp_dir("guard-removed");
    let path = guard.to_path_buf();
    std::fs::write(path.join("f"), b"x").unwrap();
    drop(guard);
    assert!(!path.exists(), "the directory goes with its guard");

    // Replaced by another directory (the real one moved away): left alone. The replacement is
    // made through `TempDir::create` (exclusive `create_dir`, then its own guard), like every
    // other guarded directory. This sequence has no step that removes or remakes the
    // replacement: its device and inode are recorded, the original guard is dropped, and the
    // identity and the file are checked straight away. Keeping the replacement's guard alive only
    // delays the replacement's own cleanup until after that check; it does not stop anything
    // else from removing the directory. Then its own guard removes it.
    let outer = temp_dir("guard-outer");
    let guard = temp_dir("guard-replaced");
    let path = guard.to_path_buf();
    std::fs::rename(&path, outer.join("moved")).unwrap();
    let replacement = TempDir::create(path.clone()).unwrap();
    std::fs::write(path.join("not-ours"), b"keep").unwrap();
    let replacement_id = entry_identity(&path);
    drop(guard);
    assert_eq!(
        entry_identity(&path),
        replacement_id,
        "the original guard left the replacement directory in place"
    );
    assert_eq!(std::fs::read(path.join("not-ours")).unwrap(), b"keep");
    drop(replacement);
    assert!(!path.exists(), "the replacement's own guard removes it");

    // Replaced by a link to a directory with a file in it: the link is not followed.
    let guard = temp_dir("guard-link");
    let path = guard.to_path_buf();
    let victim = temp_dir("guard-victim");
    std::fs::write(victim.join("precious"), b"keep").unwrap();
    std::fs::rename(&path, outer.join("moved-again")).unwrap();
    std::os::unix::fs::symlink(&*victim, &path).unwrap();
    drop(guard);
    assert_eq!(std::fs::read(victim.join("precious")).unwrap(), b"keep");
    remove_link(&path);
}

#[cfg(unix)]
#[test]
fn a_test_directory_is_kept_when_its_test_is_failing() {
    let guard = temp_dir("guard-kept");
    let path = guard.to_path_buf();
    std::fs::write(path.join("evidence"), b"x").unwrap();
    // The guard is dropped while this closure unwinds, as it is when a test fails.
    let outcome = std::panic::catch_unwind(move || {
        let _guard = guard;
        panic!("a failing test");
    });
    assert!(outcome.is_err());
    assert_eq!(std::fs::read(path.join("evidence")).unwrap(), b"x");
    // The kept directory is adopted anew (identity read now) and removed by that guard.
    drop(TempDir::adopt(path.clone()));
    assert!(!path.exists());
}

#[test]
fn two_test_directories_with_the_same_name_and_clock_reading_are_two_directories() {
    // One real clock reading, used twice. Before the per-process count, the second call built
    // the same name and failed with `File exists` (seen on 2026-12-03 with the two tests that
    // share `setup("ordering")`). With the count, the names differ whatever the clock says.
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let first = temp_dir_at("same-clock", nanos);
    let second = temp_dir_at("same-clock", nanos);
    assert_ne!(first.to_path_buf(), second.to_path_buf());
    assert!(std::fs::symlink_metadata(&*first).unwrap().is_dir());
    assert!(std::fs::symlink_metadata(&*second).unwrap().is_dir());
}

/// Device and inode of whatever is at `path`, without following a link.
#[cfg(unix)]
fn entry_identity(path: &std::path::Path) -> (u64, u64) {
    use std::os::unix::fs::MetadataExt;
    let meta = std::fs::symlink_metadata(path).unwrap();
    (meta.dev(), meta.ino())
}

#[cfg(unix)]
#[test]
fn an_entry_already_at_the_path_is_never_adopted_and_is_left_exactly_as_it_was() {
    // Each squatter sits where `TempDir::create` is asked to make its directory. The call must
    // fail with `AlreadyExists` and return no guard, so nothing can later remove the squatter.
    fn refused(path: &std::path::Path) -> io::Error {
        match TempDir::create(path.to_path_buf()) {
            // The guard is dropped while this panic unwinds, and a guard never removes
            // anything then, so even a wrong adoption cannot delete the squatter here.
            Ok(_guard) => panic!("{path:?} was adopted although something was already there"),
            Err(error) => error,
        }
    }
    let outer = temp_dir("squat-outer");

    // A directory with a file in it.
    let directory = outer.join("directory");
    std::fs::create_dir(&directory).unwrap();
    std::fs::write(directory.join("marker"), b"keep").unwrap();
    let before = entry_identity(&directory);
    assert_eq!(refused(&directory).kind(), io::ErrorKind::AlreadyExists);
    assert_eq!(entry_identity(&directory), before, "the same directory");
    assert_eq!(std::fs::read(directory.join("marker")).unwrap(), b"keep");

    // A plain file.
    let file = outer.join("file");
    std::fs::write(&file, b"keep").unwrap();
    let before = entry_identity(&file);
    assert_eq!(refused(&file).kind(), io::ErrorKind::AlreadyExists);
    assert_eq!(entry_identity(&file), before);
    assert_eq!(std::fs::read(&file).unwrap(), b"keep");

    // A link to another directory: refused, not followed, and the link itself is untouched.
    let victim = temp_dir("squat-victim");
    std::fs::write(victim.join("precious"), b"keep").unwrap();
    let link = outer.join("link");
    std::os::unix::fs::symlink(&*victim, &link).unwrap();
    let before = entry_identity(&link);
    assert_eq!(refused(&link).kind(), io::ErrorKind::AlreadyExists);
    assert_eq!(entry_identity(&link), before);
    assert!(
        std::fs::symlink_metadata(&link)
            .unwrap()
            .file_type()
            .is_symlink()
    );
    assert_eq!(std::fs::read(victim.join("precious")).unwrap(), b"keep");
    assert_eq!(
        std::fs::read_dir(&*victim).unwrap().count(),
        1,
        "nothing was made inside the link's target"
    );
    // `outer` and `victim` are removed by their own guards; the link is removed with `outer`
    // and, as the guard test above shows, is not followed.
}
