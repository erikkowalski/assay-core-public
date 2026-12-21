//! Tests of `compare` against fake model servers.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;

use assay_core::audit::{AuditError, AuditLog, AuditSink};
use assay_core::compare::{
    CompareError, CompareReport, MAX_ANSWER_BYTES, OwnRefusal, PROGRESS_FINAL_TIMEOUT, Status,
    compare, compare_with_progress_tick, format_report,
};
use assay_core::config::Config;
use assay_core::model_client::Timeouts;
use common::*;
use std::future::Future;
use std::io;
use std::path::PathBuf;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll};
use std::time::{Duration, Instant};
use tokio::io::AsyncWrite;
use tokio::sync::{Barrier, oneshot};

const LIMIT: Duration = Duration::from_secs(10);

const FAST: Timeouts = Timeouts {
    connect: Duration::from_secs(2),
    first_text: Duration::from_millis(400),
    idle: Duration::from_millis(400),
};

/// Progress output the test can read while the compare is still running.
#[derive(Clone, Default)]
struct SharedOut(Arc<Mutex<Vec<u8>>>);

impl SharedOut {
    fn text(&self) -> String {
        String::from_utf8_lossy(&self.0.lock().unwrap()).to_string()
    }
}

impl AsyncWrite for SharedOut {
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

/// Output that never accepts anything, like a stderr that is blocked. It counts how
/// often it was asked to write (each answer was `Pending`), so a test can prove the
/// progress future really tried to write and got stuck.
struct BlockedOut {
    polls: Arc<AtomicUsize>,
}

impl AsyncWrite for BlockedOut {
    fn poll_write(self: Pin<&mut Self>, _: &mut Context<'_>, _: &[u8]) -> Poll<io::Result<usize>> {
        self.polls.fetch_add(1, Ordering::SeqCst);
        Poll::Pending
    }
    fn poll_flush(self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<io::Result<()>> {
        self.polls.fetch_add(1, Ordering::SeqCst);
        Poll::Pending
    }
    fn poll_shutdown(self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<io::Result<()>> {
        self.polls.fetch_add(1, Ordering::SeqCst);
        Poll::Pending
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

fn names(list: &[&str]) -> Vec<String> {
    list.iter().map(|name| (*name).to_owned()).collect()
}

fn never() -> std::future::Pending<()> {
    std::future::pending()
}

/// Reads the request, then answers `text` in full.
async fn answer(stream: &mut tokio::net::TcpStream, text: &str) {
    read_request(stream).await;
    send(stream, STREAM_HEADERS).await;
    send(stream, &chunk(&token(text))).await;
    send(stream, &chunk(DONE)).await;
    send(stream, LAST_CHUNK).await;
}

fn entry<'a>(report: &'a CompareReport, model: &str) -> &'a assay_core::compare::ModelReport {
    report.models.iter().find(|m| m.model == model).unwrap()
}

/// An audit sink that keeps every line it accepts and fails the appends listed in
/// `fail_on` (counting every append from 1, including failed ones).
struct ScriptedSink {
    fail_on: Vec<usize>,
    /// Syncs (counted from 1) that fail even though their append worked.
    fail_sync_on: Vec<usize>,
    appends: usize,
    syncs: usize,
    lines: Arc<Mutex<Vec<serde_json::Value>>>,
    /// The exact bytes of every accepted append (the parsed `lines` hide whitespace).
    raw: Arc<Mutex<Vec<Vec<u8>>>>,
    /// How many times `sync` was called, failed ones included.
    sync_calls: Arc<AtomicUsize>,
}

impl ScriptedSink {
    fn new(fail_on: &[usize]) -> (Self, Arc<Mutex<Vec<serde_json::Value>>>) {
        Self::failing(fail_on, &[])
    }

    fn failing(
        fail_on: &[usize],
        fail_sync_on: &[usize],
    ) -> (Self, Arc<Mutex<Vec<serde_json::Value>>>) {
        let lines = Arc::new(Mutex::new(Vec::new()));
        let sink = Self {
            fail_on: fail_on.to_vec(),
            fail_sync_on: fail_sync_on.to_vec(),
            appends: 0,
            syncs: 0,
            lines: Arc::clone(&lines),
            raw: Arc::default(),
            sync_calls: Arc::default(),
        };
        (sink, lines)
    }
}

impl AuditSink for ScriptedSink {
    fn append(&mut self, line: &[u8]) -> io::Result<()> {
        self.appends += 1;
        if self.fail_on.contains(&self.appends) {
            return Err(io::Error::other("disk full (simulated)"));
        }
        self.raw.lock().unwrap().push(line.to_vec());
        self.lines
            .lock()
            .unwrap()
            .push(serde_json::from_slice(line).unwrap());
        Ok(())
    }
    fn sync(&mut self) -> io::Result<()> {
        self.syncs += 1;
        self.sync_calls.fetch_add(1, Ordering::SeqCst);
        if self.fail_sync_on.contains(&self.syncs) {
            return Err(io::Error::other("sync failed (simulated)"));
        }
        Ok(())
    }
}

#[tokio::test]
async fn models_really_run_at_the_same_time() {
    // Each server waits until all three requests have arrived. If the models were run
    // one after another, the first server would wait forever for the others.
    let barrier = Arc::new(Barrier::new(3));
    let mut servers = Vec::new();
    for index in 0..3 {
        let barrier = Arc::clone(&barrier);
        servers.push(
            serve(move |mut stream| async move {
                read_request(&mut stream).await;
                barrier.wait().await;
                send(&mut stream, STREAM_HEADERS).await;
                send(&mut stream, &chunk(&token(&format!("answer {index}")))).await;
                send(&mut stream, &chunk(DONE)).await;
                send(&mut stream, LAST_CHUNK).await;
            })
            .await,
        );
    }
    let models: Vec<(&str, String)> = ["m0", "m1", "m2"]
        .into_iter()
        .zip(&servers)
        .map(|(name, server)| (name, server.addr.to_string()))
        .collect();
    let setup = setup("compare-concurrent", &models);
    let mut audit = AuditLog::open(&setup.audit_path).unwrap();
    let report = within(
        LIMIT,
        compare(
            &setup.config,
            &mut audit,
            &names(&["m0", "m1", "m2"]),
            "hi",
            &Timeouts::DEFAULT,
            &mut SharedOut::default(),
            never(),
        ),
    )
    .await
    .unwrap();
    assert!(!report.cancelled);
    for (index, model) in report.models.iter().enumerate() {
        assert_eq!(model.model, format!("m{index}"));
        assert_eq!(model.status, Status::Completed);
        assert_eq!(model.answer, format!("answer {index}"));
    }
}

/// Records each append and sync, and at each sync first waits 200 ms and then reads how
/// many connections all the fake servers have accepted.
struct RecordingSink {
    events: Arc<Mutex<Vec<String>>>,
    connections: Vec<Arc<AtomicUsize>>,
}

impl AuditSink for RecordingSink {
    fn append(&mut self, _line: &[u8]) -> io::Result<()> {
        self.events.lock().unwrap().push("append".to_owned());
        Ok(())
    }
    fn sync(&mut self) -> io::Result<()> {
        std::thread::sleep(Duration::from_millis(200));
        let count: usize = self
            .connections
            .iter()
            .map(|c| c.load(Ordering::SeqCst))
            .sum();
        self.events
            .lock()
            .unwrap()
            .push(format!("sync ({count} connections)"));
        Ok(())
    }
}

#[test]
fn every_decision_is_recorded_and_synced_before_any_connection() {
    // The fake servers run on their own runtime and threads, so a connection made early
    // would already be counted while the sink waits.
    let server_runtime = tokio::runtime::Runtime::new().unwrap();
    let servers: Vec<FakeServer> = (0..3)
        .map(|_| {
            server_runtime.block_on(serve(|mut stream| async move {
                answer(&mut stream, "Hi").await;
            }))
        })
        .collect();
    let models: Vec<(&str, String)> = ["m0", "m1", "m2"]
        .into_iter()
        .zip(&servers)
        .map(|(name, server)| (name, server.addr.to_string()))
        .collect();
    let setup = setup("compare-sync-order", &models);
    let events = Arc::new(Mutex::new(Vec::new()));
    let mut audit = AuditLog::from_sink(Box::new(RecordingSink {
        events: Arc::clone(&events),
        connections: servers.iter().map(FakeServer::counter).collect(),
    }));
    let client_runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let report = client_runtime
        .block_on(within(
            LIMIT,
            compare(
                &setup.config,
                &mut audit,
                &names(&["m0", "m1", "m2"]),
                "hi",
                &Timeouts::DEFAULT,
                &mut SharedOut::default(),
                never(),
            ),
        ))
        .unwrap();
    assert!(report.models.iter().all(|m| m.status == Status::Completed));
    let events = events.lock().unwrap();
    // The first three appends are the three decisions, each synced with nothing
    // connected yet.
    assert_eq!(
        events[..6],
        [
            "append",
            "sync (0 connections)",
            "append",
            "sync (0 connections)",
            "append",
            "sync (0 connections)"
        ]
    );
}

#[tokio::test]
async fn records_share_one_compare_id_and_each_model_has_its_own_request_id() {
    let one = serve(|mut stream| async move { answer(&mut stream, "A").await }).await;
    let two = serve(|mut stream| async move { answer(&mut stream, "B").await }).await;
    let setup = setup(
        "compare-ids",
        &[("a", one.addr.to_string()), ("b", two.addr.to_string())],
    );
    let mut audit = AuditLog::open(&setup.audit_path).unwrap();
    let report = within(
        LIMIT,
        compare(
            &setup.config,
            &mut audit,
            &names(&["a", "b"]),
            "hi",
            &Timeouts::DEFAULT,
            &mut SharedOut::default(),
            never(),
        ),
    )
    .await
    .unwrap();
    let records = audit_records(&setup.audit_path);
    assert_eq!(records.len(), 4, "two decisions and two outcomes");
    for record in &records {
        assert_eq!(record["compare_id"], report.compare_id.as_str());
    }
    let id = |n: usize| format!("{}-{n}", report.compare_id);
    assert_eq!(records[0]["request_id"], id(1).as_str());
    assert_eq!(records[1]["request_id"], id(2).as_str());
    assert_eq!(records[0]["model"], "a");
    assert_eq!(records[1]["model"], "b");
    // Each request id has exactly one decision and one outcome.
    for n in 1..=2 {
        let for_id: Vec<_> = records
            .iter()
            .filter(|r| r["request_id"] == id(n).as_str())
            .collect();
        assert_eq!(for_id.len(), 2);
        assert_eq!(for_id[0]["event"], "decision");
        assert_eq!(for_id[1]["event"], "outcome");
    }
}

#[tokio::test]
async fn a_denied_model_does_not_stop_an_allowed_one() {
    let server = serve(|mut stream| async move { answer(&mut stream, "Hello").await }).await;
    let setup = setup("compare-denied", &[("local", server.addr.to_string())]);
    let mut audit = AuditLog::open(&setup.audit_path).unwrap();
    let report = within(
        LIMIT,
        compare(
            &setup.config,
            &mut audit,
            &names(&["ghost", "local"]),
            "hi",
            &Timeouts::DEFAULT,
            &mut SharedOut::default(),
            never(),
        ),
    )
    .await
    .unwrap();
    assert_eq!(
        report.models[0].status,
        Status::Denied {
            reason: "unknown model"
        }
    );
    assert_eq!(report.models[1].status, Status::Completed);
    assert_eq!(report.models[1].answer, "Hello");
    let records = audit_records(&setup.audit_path);
    assert_eq!(records.len(), 3, "deny, allow and one outcome");
    assert_eq!(records[0]["decision"], "deny");
    assert_eq!(records[0]["compare_id"], report.compare_id.as_str());
    assert_eq!(records[1]["decision"], "allow");
    assert_eq!(records[2]["outcome"], "completed");
    assert_eq!(server.connections(), 1);
}

#[tokio::test]
async fn a_failing_and_a_timing_out_model_do_not_affect_a_third() {
    let broken = serve(|mut stream| async move {
        read_request(&mut stream).await;
        send(
            &mut stream,
            "HTTP/1.1 500 Internal Server Error\r\nContent-Length: 0\r\n\r\n",
        )
        .await;
    })
    .await;
    let silent = serve(|mut stream| async move {
        read_request(&mut stream).await;
        wait_for_close(&mut stream).await;
    })
    .await;
    let good = serve(|mut stream| async move { answer(&mut stream, "All good").await }).await;
    let setup = setup(
        "compare-mixed",
        &[
            ("broken", broken.addr.to_string()),
            ("silent", silent.addr.to_string()),
            ("good", good.addr.to_string()),
        ],
    );
    let mut audit = AuditLog::open(&setup.audit_path).unwrap();
    let report = within(
        LIMIT,
        compare(
            &setup.config,
            &mut audit,
            &names(&["broken", "silent", "good"]),
            "hi",
            &FAST,
            &mut SharedOut::default(),
            never(),
        ),
    )
    .await
    .unwrap();
    assert!(
        matches!(&entry(&report, "broken").status, Status::Failed { reason } if reason.contains("500"))
    );
    assert!(
        matches!(&entry(&report, "silent").status, Status::Failed { reason } if reason.contains("timed out"))
    );
    let good_report = entry(&report, "good");
    assert_eq!(good_report.status, Status::Completed);
    assert_eq!(good_report.answer, "All good");
    // The good model's own times are not stretched by the slow one's timeout.
    let good_total = good_report.total.unwrap();
    let silent_total = entry(&report, "silent").total.unwrap();
    assert!(
        good_total < Duration::from_millis(300),
        "good took {good_total:?}"
    );
    assert!(silent_total >= Duration::from_millis(400));
    let outcomes: Vec<String> = audit_records(&setup.audit_path)
        .iter()
        .filter(|r| r["event"] == "outcome")
        .map(|r| r["outcome"].as_str().unwrap().to_owned())
        .collect();
    assert_eq!(outcomes.len(), 3);
    assert_eq!(outcomes.iter().filter(|o| *o == "failed").count(), 2);
    assert_eq!(outcomes.iter().filter(|o| *o == "completed").count(), 1);
}

#[tokio::test]
async fn cancelling_closes_every_running_model_and_keeps_finished_ones() {
    let finished = serve(|mut stream| async move { answer(&mut stream, "Done early").await }).await;
    let mut stalled = Vec::new();
    let mut closed = Vec::new();
    for _ in 0..2 {
        let (closed_tx, closed_rx) = oneshot::channel();
        closed.push(closed_rx);
        stalled.push(
            serve(|mut stream| async move {
                read_request(&mut stream).await;
                send(&mut stream, STREAM_HEADERS).await;
                send(&mut stream, &chunk(&token("Hello"))).await;
                wait_for_close(&mut stream).await;
                closed_tx.send(Instant::now()).unwrap();
            })
            .await,
        );
    }
    let setup = setup(
        "compare-cancel",
        &[
            ("done", finished.addr.to_string()),
            ("s1", stalled[0].addr.to_string()),
            ("s2", stalled[1].addr.to_string()),
        ],
    );
    let mut audit = AuditLog::open(&setup.audit_path).unwrap();
    let progress = SharedOut::default();
    let mut writer = progress.clone();
    // Cancel once the progress lines show one model finished and both others streaming.
    let cancel = async {
        loop {
            let text = progress.text();
            if text.contains("done: completed")
                && text.contains("s1: first text")
                && text.contains("s2: first text")
            {
                return;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    };
    let report = within(
        LIMIT,
        compare(
            &setup.config,
            &mut audit,
            &names(&["done", "s1", "s2"]),
            "hi",
            &Timeouts::DEFAULT,
            &mut writer,
            cancel,
        ),
    )
    .await
    .unwrap();
    let cancelled_at = Instant::now();
    assert!(report.cancelled);
    assert_eq!(report.models[0].status, Status::Completed);
    assert_eq!(report.models[0].answer, "Done early");
    assert_eq!(report.models[1].status, Status::Cancelled);
    assert_eq!(report.models[2].status, Status::Cancelled);
    for rx in closed {
        let closed_at = within(Duration::from_secs(1), rx).await.unwrap();
        assert!(closed_at.duration_since(cancelled_at) < Duration::from_secs(1));
    }
    let outcomes: Vec<_> = audit_records(&setup.audit_path)
        .into_iter()
        .filter(|r| r["event"] == "outcome")
        .collect();
    assert_eq!(outcomes.len(), 3);
    assert_eq!(outcomes[0]["outcome"], "completed");
    assert_eq!(outcomes[1]["outcome"], "cancelled");
    assert_eq!(outcomes[2]["outcome"], "cancelled");
    assert_eq!(outcomes[1]["output_bytes"], 5);
    for outcome in &outcomes {
        assert_eq!(outcome["compare_id"], report.compare_id.as_str());
    }
}

/// An audit sink that, when the first outcome record arrives (after `decisions`
/// decision appends), waits up to 2 s for every fake server to report that its
/// connection closed, and remembers whether they all did.
struct OrderingSink {
    decisions: usize,
    appends: usize,
    closed_flags: Vec<Arc<AtomicBool>>,
    all_closed_before_outcome: Arc<Mutex<Option<bool>>>,
}

impl AuditSink for OrderingSink {
    fn append(&mut self, _line: &[u8]) -> io::Result<()> {
        self.appends += 1;
        if self.appends == self.decisions + 1 {
            let deadline = Instant::now() + Duration::from_secs(2);
            let all = |flags: &[Arc<AtomicBool>]| flags.iter().all(|f| f.load(Ordering::SeqCst));
            while !all(&self.closed_flags) && Instant::now() < deadline {
                std::thread::sleep(Duration::from_millis(5));
            }
            *self.all_closed_before_outcome.lock().unwrap() = Some(all(&self.closed_flags));
        }
        Ok(())
    }
    fn sync(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[test]
fn every_connection_is_closed_before_any_cancelled_outcome_is_recorded() {
    let server_runtime = tokio::runtime::Runtime::new().unwrap();
    let mut flags = Vec::new();
    let mut requested = Vec::new();
    let mut servers = Vec::new();
    for _ in 0..2 {
        let flag = Arc::new(AtomicBool::new(false));
        let server_flag = Arc::clone(&flag);
        let (requested_tx, requested_rx) = oneshot::channel::<()>();
        flags.push(flag);
        requested.push(requested_rx);
        servers.push(server_runtime.block_on(serve(move |mut stream| async move {
            read_request(&mut stream).await;
            send(&mut stream, STREAM_HEADERS).await;
            let _ = requested_tx.send(());
            wait_for_close(&mut stream).await;
            server_flag.store(true, Ordering::SeqCst);
        })));
    }
    let setup = setup(
        "compare-ordering",
        &[
            ("a", servers[0].addr.to_string()),
            ("b", servers[1].addr.to_string()),
        ],
    );
    let result = Arc::new(Mutex::new(None));
    let mut audit = AuditLog::from_sink(Box::new(OrderingSink {
        decisions: 2,
        appends: 0,
        closed_flags: flags,
        all_closed_before_outcome: Arc::clone(&result),
    }));
    let client_runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let report = client_runtime
        .block_on(async {
            let cancel = async {
                for rx in requested {
                    let _ = rx.await;
                }
            };
            within(
                LIMIT,
                compare(
                    &setup.config,
                    &mut audit,
                    &names(&["a", "b"]),
                    "hi",
                    &Timeouts::DEFAULT,
                    &mut SharedOut::default(),
                    cancel,
                ),
            )
            .await
        })
        .unwrap();
    assert!(report.models.iter().all(|m| m.status == Status::Cancelled));
    assert_eq!(
        *result.lock().unwrap(),
        Some(true),
        "an outcome was recorded while a connection was still open"
    );
}

#[tokio::test]
async fn an_answer_over_the_limit_fails_only_that_model() {
    let endless = serve(|mut stream| async move {
        read_request(&mut stream).await;
        send(&mut stream, STREAM_HEADERS).await;
        let piece = chunk(&token(&"x".repeat(1000)));
        for _ in 0..1100 {
            if tokio::io::AsyncWriteExt::write_all(&mut stream, piece.as_bytes())
                .await
                .is_err()
            {
                return;
            }
        }
        wait_for_close(&mut stream).await;
    })
    .await;
    let good = serve(|mut stream| async move { answer(&mut stream, "Short").await }).await;
    let setup = setup(
        "compare-too-long",
        &[
            ("endless", endless.addr.to_string()),
            ("good", good.addr.to_string()),
        ],
    );
    let mut audit = AuditLog::open(&setup.audit_path).unwrap();
    let report = within(
        LIMIT,
        compare(
            &setup.config,
            &mut audit,
            &names(&["endless", "good"]),
            "hi",
            &Timeouts::DEFAULT,
            &mut SharedOut::default(),
            never(),
        ),
    )
    .await
    .unwrap();
    let long = entry(&report, "endless");
    assert!(
        matches!(&long.status, Status::Failed { reason } if reason.contains("answer too long"))
    );
    assert!(long.bytes > 0 && long.bytes <= MAX_ANSWER_BYTES as u64);
    assert!(long.answer.is_empty(), "a failed model has no answer text");
    assert_eq!(entry(&report, "good").status, Status::Completed);
    assert_eq!(entry(&report, "good").answer, "Short");
}

#[tokio::test]
async fn the_report_follows_the_requested_order_not_the_finishing_order() {
    let slow = serve(|mut stream| async move {
        read_request(&mut stream).await;
        tokio::time::sleep(Duration::from_millis(300)).await;
        send(&mut stream, STREAM_HEADERS).await;
        send(&mut stream, &chunk(&token("slow"))).await;
        send(&mut stream, &chunk(DONE)).await;
        send(&mut stream, LAST_CHUNK).await;
    })
    .await;
    let quick = serve(|mut stream| async move { answer(&mut stream, "quick").await }).await;
    let setup = setup(
        "compare-order",
        &[
            ("slow", slow.addr.to_string()),
            ("quick", quick.addr.to_string()),
        ],
    );
    let mut audit = AuditLog::open(&setup.audit_path).unwrap();
    let report = within(
        LIMIT,
        compare(
            &setup.config,
            &mut audit,
            &names(&["slow", "quick"]),
            "hi",
            &Timeouts::DEFAULT,
            &mut SharedOut::default(),
            never(),
        ),
    )
    .await
    .unwrap();
    assert_eq!(report.models[0].model, "slow");
    assert_eq!(report.models[1].model, "quick");
    assert!(report.models[0].total.unwrap() > report.models[1].total.unwrap());
    // The audit log has outcomes in the same (requested) order.
    let records = audit_records(&setup.audit_path);
    assert_eq!(records[2]["request_id"], records[0]["request_id"]);
}

async fn refused_compare(
    name: &str,
    fail_on: &[usize],
    fail_sync_on: &[usize],
) -> (
    Result<CompareReport, CompareError>,
    Vec<serde_json::Value>,
    usize,
) {
    let mut servers = Vec::new();
    for _ in 0..3 {
        servers.push(serve(|mut stream| async move { answer(&mut stream, "x").await }).await);
    }
    let models: Vec<(&str, String)> = ["m0", "m1", "m2"]
        .into_iter()
        .zip(&servers)
        .map(|(n, s)| (n, s.addr.to_string()))
        .collect();
    let setup = setup(name, &models);
    let (sink, lines) = ScriptedSink::failing(fail_on, fail_sync_on);
    let mut audit = AuditLog::from_sink(Box::new(sink));
    let result = within(
        LIMIT,
        compare(
            &setup.config,
            &mut audit,
            &names(&["m0", "m1", "m2"]),
            "hi",
            &Timeouts::DEFAULT,
            &mut SharedOut::default(),
            never(),
        ),
    )
    .await;
    let mut connections = 0;
    for server in &servers {
        connections += server.stray_connections().await;
    }
    let lines = lines.lock().unwrap().clone();
    (result, lines, connections)
}

#[tokio::test]
async fn one_unrecordable_decision_refuses_the_whole_compare() {
    // Append 2 (the decision for m1) fails; everything else works.
    let (result, lines, connections) = refused_compare("compare-refuse", &[2], &[]).await;
    assert_eq!(
        connections, 0,
        "nothing may connect after a refused decision"
    );
    match result {
        Err(CompareError::DecisionNotRecorded {
            model,
            error: AuditError::Failed(_),
            own_refusal,
            unconfirmed_refusals,
            unattempted_refusals,
            ..
        }) => {
            assert_eq!(model, "m1");
            // The append failed, so m1's decision may be on record (nothing was written
            // by this sink, but a real disk can keep part or all of a line): no refusal
            // is attempted for it, and the error says so instead of claiming "no record".
            assert_eq!(own_refusal, OwnRefusal::NotAttempted);
            assert_eq!((unconfirmed_refusals, unattempted_refusals), (0, 0));
        }
        other => panic!("expected a refusal after an append failure, got {other:?}"),
    }
    // m0's allow is on record, so it gets the refusal outcome; m1 and m2 have nothing.
    assert_eq!(lines.len(), 2, "{lines:?}");
    assert_eq!(lines[0]["decision"], "allow");
    assert_eq!(lines[0]["model"], "m0");
    assert_eq!(lines[1]["outcome"], "refused: audit unavailable");
    assert_eq!(lines[1]["request_id"], lines[0]["request_id"]);
    assert_eq!(lines[1]["compare_id"], lines[0]["compare_id"]);
}

#[tokio::test]
async fn a_refusal_that_cannot_be_recorded_is_counted() {
    // The log breaks at the m1 decision and stays broken, so m0's refusal fails too.
    let (result, lines, connections) = refused_compare("compare-refuse-broken", &[2, 3], &[]).await;
    assert_eq!(connections, 0);
    let Err(error) = result else {
        panic!("expected a refusal");
    };
    assert!(matches!(
        error,
        CompareError::DecisionNotRecorded {
            unconfirmed_refusals: 1,
            unattempted_refusals: 0,
            ..
        }
    ));
    assert!(
        error
            .to_string()
            .contains("1 earlier refusal record(s) are unconfirmed (first problem:"),
        "{error}"
    );
    assert_eq!(lines.len(), 1, "only m0's allow was ever written");
}

#[tokio::test]
async fn an_unrecordable_outcome_is_counted_and_the_others_are_still_recorded() {
    let one = serve(|mut stream| async move { answer(&mut stream, "A").await }).await;
    let two = serve(|mut stream| async move { answer(&mut stream, "B").await }).await;
    let setup = setup(
        "compare-outcome-fails",
        &[("a", one.addr.to_string()), ("b", two.addr.to_string())],
    );
    // Appends 1 and 2 are the decisions; append 3 (a's outcome) fails.
    let (sink, lines) = ScriptedSink::new(&[3]);
    let mut audit = AuditLog::from_sink(Box::new(sink));
    let report = within(
        LIMIT,
        compare(
            &setup.config,
            &mut audit,
            &names(&["a", "b"]),
            "hi",
            &Timeouts::DEFAULT,
            &mut SharedOut::default(),
            never(),
        ),
    )
    .await
    .unwrap();
    assert_eq!(report.unrecorded_outcomes, 1);
    assert_eq!(report.models[0].answer, "A");
    let lines = lines.lock().unwrap();
    assert_eq!(lines.len(), 3, "two decisions and b's outcome");
    assert_eq!(lines[2]["outcome"], "completed");
}

#[tokio::test]
async fn progress_lines_appear_while_other_models_are_still_running() {
    let early = serve(|mut stream| async move { answer(&mut stream, "Early").await }).await;
    let (release_tx, release_rx) = oneshot::channel::<()>();
    let held = serve(|mut stream| async move {
        read_request(&mut stream).await;
        // Hold the answer back until the test has seen a progress line for `early`.
        release_rx.await.unwrap();
        send(&mut stream, STREAM_HEADERS).await;
        send(&mut stream, &chunk(&token("Late"))).await;
        send(&mut stream, &chunk(DONE)).await;
        send(&mut stream, LAST_CHUNK).await;
    })
    .await;
    let setup = setup(
        "compare-progress",
        &[
            ("early", early.addr.to_string()),
            ("held", held.addr.to_string()),
        ],
    );
    let mut audit = AuditLog::open(&setup.audit_path).unwrap();
    let progress = SharedOut::default();
    let mut writer = progress.clone();
    let watcher = async {
        while !progress.text().contains("assay: early: completed (") {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert!(progress.text().contains("assay: early: first text after "));
        assert!(
            !progress.text().contains("held"),
            "held has not answered yet"
        );
        release_tx.send(()).unwrap();
    };
    let requested = names(&["early", "held"]);
    let (report, ()) = within(LIMIT, async {
        tokio::join!(
            compare(
                &setup.config,
                &mut audit,
                &requested,
                "hi",
                &Timeouts::DEFAULT,
                &mut writer,
                never(),
            ),
            watcher
        )
    })
    .await;
    let report = report.unwrap();
    assert!(report.models.iter().all(|m| m.status == Status::Completed));
}

#[tokio::test]
async fn a_blocked_progress_output_cannot_stall_the_models() {
    // Each model sends its first text, then waits 400 ms before finishing, so the
    // progress future has something to write (and gets stuck writing it) while the
    // models are still running.
    let polls = Arc::new(AtomicUsize::new(0));
    let mut seen_polls = Vec::new();
    let mut servers = Vec::new();
    for _ in 0..2 {
        let seen = Arc::new(AtomicUsize::new(0));
        seen_polls.push(Arc::clone(&seen));
        let polls = Arc::clone(&polls);
        servers.push(
            serve(move |mut stream| async move {
                read_request(&mut stream).await;
                send(&mut stream, STREAM_HEADERS).await;
                send(&mut stream, &chunk(&token("Hi"))).await;
                tokio::time::sleep(Duration::from_millis(400)).await;
                // Still blocked, and already polled, at the moment the model finishes.
                seen.store(polls.load(Ordering::SeqCst), Ordering::SeqCst);
                send(&mut stream, &chunk(&token(" there"))).await;
                send(&mut stream, &chunk(DONE)).await;
                send(&mut stream, LAST_CHUNK).await;
            })
            .await,
        );
    }
    let setup = setup(
        "compare-blocked-progress",
        &[
            ("a", servers[0].addr.to_string()),
            ("b", servers[1].addr.to_string()),
        ],
    );
    let mut audit = AuditLog::open(&setup.audit_path).unwrap();
    let mut blocked = BlockedOut {
        polls: Arc::clone(&polls),
    };
    let report = within(
        LIMIT,
        compare(
            &setup.config,
            &mut audit,
            &names(&["a", "b"]),
            "hi",
            &Timeouts::DEFAULT,
            &mut blocked,
            never(),
        ),
    )
    .await
    .unwrap();
    assert!(report.models.iter().all(|m| m.status == Status::Completed));
    assert_eq!(report.models[0].answer, "Hi there");
    // Proof that the output really was tried and stayed blocked while the models were
    // still running: each server read the poll count just before it finished.
    for seen in &seen_polls {
        assert!(
            seen.load(Ordering::SeqCst) >= 1,
            "the progress writer was never polled before the model finished"
        );
    }
}

/// Output where every write takes `SLOW_WRITE` to complete (a slow terminal or pipe). It
/// remembers when it was first asked to write and what it accepted.
const SLOW_WRITE: Duration = Duration::from_millis(600);

#[derive(Default)]
struct SlowState {
    first_poll: Option<Instant>,
    /// The last time the output was asked to write (a write that is never started after
    /// the deadline leaves this early).
    last_poll: Option<Instant>,
    text: Vec<u8>,
}

struct SlowOut {
    sleep: Option<Pin<Box<tokio::time::Sleep>>>,
    state: Arc<Mutex<SlowState>>,
}

impl AsyncWrite for SlowOut {
    fn poll_write(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        bytes: &[u8],
    ) -> Poll<io::Result<usize>> {
        {
            let mut state = self.state.lock().unwrap();
            let now = Instant::now();
            state.first_poll.get_or_insert(now);
            state.last_poll = Some(now);
        }
        let sleep = self
            .sleep
            .get_or_insert_with(|| Box::pin(tokio::time::sleep(SLOW_WRITE)));
        if sleep.as_mut().poll(cx).is_pending() {
            return Poll::Pending;
        }
        self.sleep = None;
        self.state.lock().unwrap().text.extend_from_slice(bytes);
        Poll::Ready(Ok(bytes.len()))
    }
    fn poll_flush(self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<io::Result<()>> {
        Poll::Ready(Ok(()))
    }
    fn poll_shutdown(self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<io::Result<()>> {
        Poll::Ready(Ok(()))
    }
}

/// Output that accepts only the first five bytes of the first line and then refuses
/// everything, until a *new* line is started (a write beginning with "assay"), which it
/// accepts from then on. It models a write that is cut off half way.
#[derive(Default)]
struct CutState {
    taken: bool,
    open: bool,
    text: Vec<u8>,
}

struct CutOut(Arc<Mutex<CutState>>);

impl AsyncWrite for CutOut {
    fn poll_write(
        self: Pin<&mut Self>,
        _: &mut Context<'_>,
        bytes: &[u8],
    ) -> Poll<io::Result<usize>> {
        let mut state = self.0.lock().unwrap();
        if !state.taken {
            state.taken = true;
            let count = bytes.len().min(5);
            state.text.extend_from_slice(&bytes[..count]);
            return Poll::Ready(Ok(count));
        }
        if state.open || bytes.starts_with(b"assay") {
            state.open = true;
            state.text.extend_from_slice(bytes);
            return Poll::Ready(Ok(bytes.len()));
        }
        Poll::Pending
    }
    fn poll_flush(self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<io::Result<()>> {
        Poll::Ready(Ok(()))
    }
    fn poll_shutdown(self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<io::Result<()>> {
        Poll::Ready(Ok(()))
    }
}

/// A tick that never comes during a test: the models always end before it.
const NO_TICK: Duration = Duration::from_secs(3600);

#[tokio::test]
async fn every_progress_line_is_written_even_when_the_models_end_before_the_first_tick() {
    let a = serve(|mut stream| async move { answer(&mut stream, "One").await }).await;
    let b = serve(|mut stream| async move { answer(&mut stream, "Two").await }).await;
    let setup = setup(
        "compare-final-progress",
        &[("a", a.addr.to_string()), ("b", b.addr.to_string())],
    );
    let mut audit = AuditLog::open(&setup.audit_path).unwrap();
    let progress = SharedOut::default();
    let mut writer = progress.clone();
    let report = within(
        LIMIT,
        compare_with_progress_tick(
            &setup.config,
            &mut audit,
            &names(&["a", "b"]),
            "hi",
            &Timeouts::DEFAULT,
            &mut writer,
            never(),
            NO_TICK,
        ),
    )
    .await
    .unwrap();
    assert!(report.models.iter().all(|m| m.status == Status::Completed));
    let text = progress.text();
    for name in ["a", "b"] {
        for line in [
            format!("assay: {name}: first text after "),
            format!("assay: {name}: completed ("),
        ] {
            assert_eq!(text.matches(&line).count(), 1, "{line:?} in {text:?}");
        }
    }
    // Per model, first text comes before completion.
    for name in ["a", "b"] {
        let first = text.find(&format!("assay: {name}: first text")).unwrap();
        let done = text.find(&format!("assay: {name}: completed")).unwrap();
        assert!(first < done, "{text:?}");
    }
}

#[tokio::test]
async fn the_final_pass_does_not_repeat_lines_already_written_by_a_tick() {
    let early = serve(|mut stream| async move { answer(&mut stream, "Early").await }).await;
    let (release_tx, release_rx) = oneshot::channel::<()>();
    let held = serve(|mut stream| async move {
        read_request(&mut stream).await;
        release_rx.await.unwrap();
        send(&mut stream, STREAM_HEADERS).await;
        send(&mut stream, &chunk(&token("Late"))).await;
        send(&mut stream, &chunk(DONE)).await;
        send(&mut stream, LAST_CHUNK).await;
    })
    .await;
    let setup = setup(
        "compare-final-progress-no-repeat",
        &[
            ("early", early.addr.to_string()),
            ("held", held.addr.to_string()),
        ],
    );
    let mut audit = AuditLog::open(&setup.audit_path).unwrap();
    let progress = SharedOut::default();
    let mut writer = progress.clone();
    // `early`'s lines come from an ordinary tick; `held` is released only after that.
    let watcher = async {
        while !progress.text().contains("assay: early: completed (") {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        release_tx.send(()).unwrap();
    };
    let requested = names(&["early", "held"]);
    let (report, ()) = within(LIMIT, async {
        tokio::join!(
            compare_with_progress_tick(
                &setup.config,
                &mut audit,
                &requested,
                "hi",
                &Timeouts::DEFAULT,
                &mut writer,
                never(),
                Duration::from_millis(10),
            ),
            watcher
        )
    })
    .await;
    report.unwrap();
    let text = progress.text();
    for name in ["early", "held"] {
        for what in ["first text after ", "completed ("] {
            let line = format!("assay: {name}: {what}");
            assert_eq!(text.matches(&line).count(), 1, "{line:?} in {text:?}");
        }
    }
}

#[tokio::test]
async fn a_failed_model_still_gets_its_final_progress_line() {
    let bad = serve(|mut stream| async move {
        read_request(&mut stream).await;
        send(
            &mut stream,
            "HTTP/1.1 500 Oops\r\nContent-Length: 0\r\n\r\n",
        )
        .await;
    })
    .await;
    let good = serve(|mut stream| async move { answer(&mut stream, "Fine").await }).await;
    let setup = setup(
        "compare-final-progress-failed",
        &[
            ("bad", bad.addr.to_string()),
            ("good", good.addr.to_string()),
        ],
    );
    let mut audit = AuditLog::open(&setup.audit_path).unwrap();
    let progress = SharedOut::default();
    let mut writer = progress.clone();
    let report = within(
        LIMIT,
        compare_with_progress_tick(
            &setup.config,
            &mut audit,
            &names(&["bad", "good"]),
            "hi",
            &Timeouts::DEFAULT,
            &mut writer,
            never(),
            NO_TICK,
        ),
    )
    .await
    .unwrap();
    assert!(matches!(report.models[0].status, Status::Failed { .. }));
    let text = progress.text();
    assert!(text.contains("assay: bad: failed ("), "{text:?}");
    assert!(text.contains("assay: good: completed ("), "{text:?}");
}

#[tokio::test]
async fn a_blocked_progress_output_delays_the_end_by_at_most_the_final_timeout() {
    let a = serve(|mut stream| async move { answer(&mut stream, "One").await }).await;
    let b = serve(|mut stream| async move { answer(&mut stream, "Two").await }).await;
    let setup = setup(
        "compare-final-progress-blocked",
        &[("a", a.addr.to_string()), ("b", b.addr.to_string())],
    );
    let mut audit = AuditLog::open(&setup.audit_path).unwrap();
    let polls = Arc::new(AtomicUsize::new(0));
    let mut blocked = BlockedOut {
        polls: Arc::clone(&polls),
    };
    let started = Instant::now();
    let report = within(
        LIMIT,
        compare_with_progress_tick(
            &setup.config,
            &mut audit,
            &names(&["a", "b"]),
            "hi",
            &Timeouts::DEFAULT,
            &mut blocked,
            never(),
            NO_TICK,
        ),
    )
    .await
    .unwrap();
    let took = started.elapsed();
    assert!(report.models.iter().all(|m| m.status == Status::Completed));
    assert!(!report.cancelled);
    assert_eq!(report.unrecorded_outcomes, 0);
    assert!(
        polls.load(Ordering::SeqCst) >= 1,
        "the final pass really tried to write"
    );
    assert!(
        took >= PROGRESS_FINAL_TIMEOUT,
        "the final pass waited out its deadline, not less: {took:?}"
    );
}

#[tokio::test]
async fn the_final_pass_is_one_overall_deadline_measured_from_its_first_write() {
    // Every write takes 0.6 s and there are four lines to write (2.4 s). One overall
    // deadline of 1 s lets one line through; a deadline restarted for each line, or a
    // longer deadline, would let (nearly) all of them through and keep writing later.
    let a = serve(|mut stream| async move { answer(&mut stream, "One").await }).await;
    let b = serve(|mut stream| async move { answer(&mut stream, "Two").await }).await;
    let setup = setup(
        "compare-final-progress-deadline",
        &[("a", a.addr.to_string()), ("b", b.addr.to_string())],
    );
    let mut audit = AuditLog::open(&setup.audit_path).unwrap();
    let state = Arc::new(Mutex::new(SlowState::default()));
    let mut slow = SlowOut {
        sleep: None,
        state: Arc::clone(&state),
    };
    let report = within(
        LIMIT,
        compare_with_progress_tick(
            &setup.config,
            &mut audit,
            &names(&["a", "b"]),
            "hi",
            &Timeouts::DEFAULT,
            &mut slow,
            never(),
            NO_TICK,
        ),
    )
    .await
    .unwrap();
    let finished = Instant::now();
    assert!(report.models.iter().all(|m| m.status == Status::Completed));
    let state = state.lock().unwrap();
    // With no tick, the final pass makes the first write there is, so this is its start.
    let since_first_write = finished.duration_since(state.first_poll.unwrap());
    assert!(
        since_first_write >= PROGRESS_FINAL_TIMEOUT,
        "ended before the deadline: {since_first_write:?}"
    );
    // The end of `compare` also includes the two audit writes (slow on a slow disk), so
    // the upper bound is measured on the progress output itself: no write may be started
    // after the one overall deadline (plus a small allowance for scheduling). A doubled
    // deadline starts a third write at 1.2 s, a per-line deadline a third and fourth.
    let last_started = state
        .last_poll
        .unwrap()
        .duration_since(state.first_poll.unwrap());
    assert!(
        last_started < PROGRESS_FINAL_TIMEOUT + Duration::from_millis(100),
        "a progress write was started after the overall deadline: {last_started:?}"
    );
    let written = String::from_utf8_lossy(&state.text)
        .matches("assay: ")
        .count();
    assert!((1..=2).contains(&written), "{written} lines were written");
}

#[tokio::test]
async fn a_line_cut_off_by_the_end_of_the_race_is_not_written_again() {
    // `a` answers at once; `b` is held. A 10 ms tick starts a's "first text" line and the
    // output accepts only its first five bytes. Only then is `b` released, so the models
    // end while that line is half written, and the final pass runs.
    let a = serve(|mut stream| async move { answer(&mut stream, "One").await }).await;
    let (release_tx, release_rx) = oneshot::channel::<()>();
    let b = serve(|mut stream| async move {
        read_request(&mut stream).await;
        release_rx.await.unwrap();
        send(&mut stream, STREAM_HEADERS).await;
        send(&mut stream, &chunk(&token("Two"))).await;
        send(&mut stream, &chunk(DONE)).await;
        send(&mut stream, LAST_CHUNK).await;
    })
    .await;
    let setup = setup(
        "compare-final-progress-cut-line",
        &[("a", a.addr.to_string()), ("b", b.addr.to_string())],
    );
    let mut audit = AuditLog::open(&setup.audit_path).unwrap();
    let state = Arc::new(Mutex::new(CutState::default()));
    let mut cut = CutOut(Arc::clone(&state));
    let watcher = async {
        while !state.lock().unwrap().taken {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        release_tx.send(()).unwrap();
    };
    let requested = names(&["a", "b"]);
    let (report, ()) = within(LIMIT, async {
        tokio::join!(
            compare_with_progress_tick(
                &setup.config,
                &mut audit,
                &requested,
                "hi",
                &Timeouts::DEFAULT,
                &mut cut,
                never(),
                Duration::from_millis(10),
            ),
            watcher
        )
    })
    .await;
    assert!(
        report
            .unwrap()
            .models
            .iter()
            .all(|m| m.status == Status::Completed)
    );
    let text = String::from_utf8_lossy(&state.lock().unwrap().text).to_string();
    // The cut line stays cut (a line may be lost, never doubled) and the rest follows.
    assert!(text.starts_with("assayassay: a: completed ("), "{text:?}");
    assert_eq!(text.matches("a: first text after").count(), 0, "{text:?}");
    for line in ["assay: b: first text after ", "assay: b: completed ("] {
        assert_eq!(text.matches(line).count(), 1, "{line:?} in {text:?}");
    }
}

#[tokio::test]
async fn ctrl_c_during_the_final_progress_pass_ends_it_at_once() {
    let a = serve(|mut stream| async move { answer(&mut stream, "One").await }).await;
    let b = serve(|mut stream| async move { answer(&mut stream, "Two").await }).await;
    let setup = setup(
        "compare-final-progress-ctrl-c",
        &[("a", a.addr.to_string()), ("b", b.addr.to_string())],
    );
    let mut audit = AuditLog::open(&setup.audit_path).unwrap();
    let polls = Arc::new(AtomicUsize::new(0));
    let mut blocked = BlockedOut {
        polls: Arc::clone(&polls),
    };
    // Ctrl-C arrives once the final pass is stuck writing.
    let watched = Arc::clone(&polls);
    let cancel = async move {
        while watched.load(Ordering::SeqCst) == 0 {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    };
    let report = within(
        LIMIT,
        compare_with_progress_tick(
            &setup.config,
            &mut audit,
            &names(&["a", "b"]),
            "hi",
            &Timeouts::DEFAULT,
            &mut blocked,
            cancel,
            NO_TICK,
        ),
    )
    .await
    .unwrap();
    // Ctrl-C won the race against the 1 s deadline: it is reported as heard, nothing is
    // printed after it, and the finished models' outcomes are still recorded.
    assert!(report.cancelled);
    assert!(report.models.iter().all(|m| m.status == Status::Completed));
    assert_eq!(report.unrecorded_outcomes, 0);
    let log = std::fs::read_to_string(&setup.audit_path).unwrap();
    assert_eq!(log.matches("\"outcome\":\"completed\"").count(), 2, "{log}");
}

#[tokio::test]
async fn after_ctrl_c_there_is_no_final_progress_pass() {
    // `b` sends text and finishes; `c` sends text and then never finishes, which keeps the
    // compare running. Ctrl-C fires only after the server of `b` saw its connection
    // close. The client closes it when `b`'s model future ends, in the same step in which
    // it records that `b` ended, so from then on there is certainly something new to
    // announce (`b`'s text and end): with the progress output blocked (and no tick) none of
    // it has been written. A wrongly added final pass would try to write it and hang on
    // the blocked output, which `within` turns into a failure.
    let (b_closed_tx, b_closed_rx) = oneshot::channel::<()>();
    let b = serve(move |mut stream| async move {
        read_request(&mut stream).await;
        send(&mut stream, STREAM_HEADERS).await;
        send(&mut stream, &chunk(&token("Hi"))).await;
        send(&mut stream, &chunk(DONE)).await;
        send(&mut stream, LAST_CHUNK).await;
        wait_for_close(&mut stream).await;
        let _ = b_closed_tx.send(());
    })
    .await;
    let c = serve(|mut stream| async move {
        read_request(&mut stream).await;
        send(&mut stream, STREAM_HEADERS).await;
        send(&mut stream, &chunk(&token("Hi"))).await;
        wait_for_close(&mut stream).await;
    })
    .await;
    let setup = setup(
        "compare-no-final-progress-after-ctrl-c",
        &[("b", b.addr.to_string()), ("c", c.addr.to_string())],
    );
    let mut audit = AuditLog::open(&setup.audit_path).unwrap();
    let polls = Arc::new(AtomicUsize::new(0));
    let mut blocked = BlockedOut {
        polls: Arc::clone(&polls),
    };
    let cancel = async move {
        b_closed_rx.await.unwrap();
    };
    let report = within(
        LIMIT,
        compare_with_progress_tick(
            &setup.config,
            &mut audit,
            &names(&["b", "c"]),
            "hi",
            &Timeouts::DEFAULT,
            &mut blocked,
            cancel,
            NO_TICK,
        ),
    )
    .await
    .unwrap();
    assert!(report.cancelled);
    // The precondition held: `b` had really ended, and `c` was still running.
    assert_eq!(report.models[0].status, Status::Completed);
    assert_eq!(report.models[1].status, Status::Cancelled);
    assert_eq!(
        polls.load(Ordering::SeqCst),
        0,
        "nothing was written to the progress output after Ctrl-C"
    );
}

#[tokio::test]
async fn a_decision_that_cannot_be_synced_refuses_the_whole_compare() {
    // Every append works, but the sync after m1's decision (sync 2) fails.
    let (result, lines, connections) = refused_compare("compare-sync-decision", &[], &[2]).await;
    assert_eq!(
        connections, 0,
        "nothing may connect after a refused decision"
    );
    match result {
        Err(CompareError::DecisionNotRecorded {
            model,
            error: AuditError::SyncFailed(_),
            own_refusal: OwnRefusal::Recorded,
            unconfirmed_refusals: 0,
            unattempted_refusals: 0,
            ..
        }) => assert_eq!(model, "m1"),
        other => panic!("expected m1 refused with its own refusal recorded, got {other:?}"),
    }
    // m0's allow, m1's allow (appended, never confirmed durable), then the refusal for
    // m0 and the refusal for m1 itself: its own allow may be in the log, and nothing
    // must claim it connected.
    assert_eq!(lines.len(), 4, "{lines:?}");
    assert_eq!(lines[0]["model"], "m0");
    assert_eq!(lines[1]["model"], "m1");
    assert_eq!(lines[2]["outcome"], "refused: audit unavailable");
    assert_eq!(lines[2]["request_id"], lines[0]["request_id"]);
    assert_eq!(lines[3]["outcome"], "refused: audit unavailable");
    assert_eq!(lines[3]["request_id"], lines[1]["request_id"]);
}

/// Runs a compare of `requested` through `sink`. A name that is not a real model here
/// (`"ghost"`) is unknown to the config, so its decision is a denial. Returns the result
/// and how many connections any of the fake servers saw.
async fn compare_through(
    name: &str,
    requested: &[&str],
    sink: impl AuditSink + 'static,
) -> (Result<CompareReport, CompareError>, usize) {
    let mut servers = Vec::new();
    let mut models: Vec<(&str, String)> = Vec::new();
    for model in requested.iter().filter(|model| **model != "ghost") {
        let server = serve(|mut stream| async move { answer(&mut stream, "x").await }).await;
        models.push((model, server.addr.to_string()));
        servers.push(server);
    }
    let setup = setup(name, &models);
    let mut audit = AuditLog::from_sink(Box::new(sink));
    let result = within(
        LIMIT,
        compare(
            &setup.config,
            &mut audit,
            &names(requested),
            "hi",
            &Timeouts::DEFAULT,
            &mut SharedOut::default(),
            never(),
        ),
    )
    .await;
    // Under a bounded wait, also sees connections that succeeded but were not accepted yet.
    let mut connections = 0;
    for server in &servers {
        connections += server.stray_connections().await;
    }
    (result, connections)
}

/// How much of a line a failing append leaves in the log before it returns its error.
#[derive(Clone, Copy)]
enum Kept {
    /// The whole JSON object, but not its trailing newline.
    AllButNewline,
    /// Half of the line.
    Half,
}

/// A sink whose `fail_on`th append (1-based) writes part of its line and then fails, like
/// a disk that fills up half way. It keeps the exact bytes of the log, as a file would.
struct PartialSink {
    fail_on: usize,
    kept: Kept,
    appends: usize,
    log: Arc<Mutex<Vec<u8>>>,
}

impl AuditSink for PartialSink {
    fn append(&mut self, line: &[u8]) -> io::Result<()> {
        self.appends += 1;
        let mut log = self.log.lock().unwrap();
        if self.appends == self.fail_on {
            let count = match self.kept {
                Kept::AllButNewline => line.len() - 1,
                Kept::Half => line.len() / 2,
            };
            log.extend_from_slice(&line[..count]);
            return Err(io::Error::other("disk full half way (simulated)"));
        }
        log.extend_from_slice(line);
        Ok(())
    }
    fn sync(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// The log as a reader sees it: one line at a time, lines that are not JSON skipped.
fn readable_records(log: &Mutex<Vec<u8>>) -> Vec<serde_json::Value> {
    String::from_utf8_lossy(&log.lock().unwrap())
        .lines()
        .filter_map(|line| serde_json::from_str(line).ok())
        .collect()
}

#[tokio::test]
async fn the_own_refusal_is_written_and_synced_after_a_failed_sync_of_its_decision() {
    // Syncs: 1 = m0's allow, 2 = m1's allow (fails), 3 = m0's refusal, 4 = m1's refusal.
    let (sink, lines) = ScriptedSink::failing(&[], &[2]);
    let sync_calls = Arc::clone(&sink.sync_calls);
    let (result, connections) =
        compare_through("compare-own-refusal", &["m0", "m1", "m2"], sink).await;
    assert_eq!(connections, 0, "nothing may connect");
    let Err(error) = result else {
        panic!("expected a refusal");
    };
    assert!(matches!(
        error,
        CompareError::DecisionNotRecorded {
            own_refusal: OwnRefusal::Recorded,
            ..
        }
    ));
    let text = error.to_string();
    assert!(
        text.contains("its allow may be in the log, and its refusal record is confirmed"),
        "{text}"
    );
    let lines = lines.lock().unwrap();
    assert_eq!(lines.len(), 4, "{lines:?}");
    let own = &lines[3];
    assert_eq!(own["event"], "outcome");
    assert_eq!(own["outcome"], "refused: audit unavailable");
    assert_eq!(own["request_id"], lines[1]["request_id"]);
    assert_eq!(own["compare_id"], lines[1]["compare_id"]);
    assert_eq!(own["output_bytes"], 0);
    let reason = own["reason"].as_str().unwrap();
    assert!(
        reason.contains("its own authorization decision was not confirmed durable")
            && reason.contains("no connection was attempted"),
        "{reason}"
    );
    // Every record, the two refusals included, was synced and not merely appended.
    assert_eq!(sync_calls.load(Ordering::SeqCst), 4);
}

#[tokio::test]
async fn an_own_refusal_that_cannot_be_appended_or_synced_is_unconfirmed() {
    for (label, fail_on, fail_sync_on, expected) in [
        ("append", vec![4], vec![2], "disk full (simulated)"),
        ("sync", vec![], vec![2, 4], "sync failed (simulated)"),
    ] {
        let (sink, lines) = ScriptedSink::failing(&fail_on, &fail_sync_on);
        let (result, connections) = compare_through(
            &format!("compare-own-refusal-{label}"),
            &["m0", "m1", "m2"],
            sink,
        )
        .await;
        assert_eq!(connections, 0, "{label}: nothing may connect");
        let Err(CompareError::DecisionNotRecorded {
            own_refusal: OwnRefusal::Unconfirmed(ref problem),
            unconfirmed_refusals: 0,
            unattempted_refusals: 0,
            ..
        }) = result
        else {
            panic!("{label}: expected an unconfirmed own refusal, got {result:?}");
        };
        assert!(problem.contains(expected), "{label}: {problem}");
        let text = result.unwrap_err().to_string();
        assert!(
            text.contains("its refusal record is unconfirmed ("),
            "{label}: {text}"
        );
        // A failed sync still appended the line; a failed append did not (in this sink).
        let expected_lines = if label == "sync" { 4 } else { 3 };
        assert_eq!(lines.lock().unwrap().len(), expected_lines, "{label}");
    }
}

#[tokio::test]
async fn a_failed_append_of_the_decision_may_leave_it_in_the_log_and_no_refusal_is_attempted() {
    // The append of m1's decision writes the whole JSON object but not its newline, then
    // fails. The record is complete and a reader will see it, although the append
    // reported a failure. This is the ambiguity Option A does not resolve.
    let log = Arc::new(Mutex::new(Vec::new()));
    let sink = PartialSink {
        fail_on: 2,
        kept: Kept::AllButNewline,
        appends: 0,
        log: Arc::clone(&log),
    };
    let (result, connections) =
        compare_through("compare-partial-whole", &["m0", "m1", "m2"], sink).await;
    assert_eq!(connections, 0);
    let Err(error) = result else {
        panic!("expected a refusal");
    };
    assert!(matches!(
        error,
        CompareError::DecisionNotRecorded {
            error: AuditError::Failed(_),
            own_refusal: OwnRefusal::NotAttempted,
            ..
        }
    ));
    assert!(
        error
            .to_string()
            .contains("its allow may be in the log, and no refusal record was attempted for it"),
        "{error}"
    );
    let records = readable_records(&log);
    // m0's allow, m1's allow (on record in spite of the error), then m0's refusal, which
    // starts on a line of its own because the log may have ended mid-line.
    assert_eq!(records.len(), 3, "{records:?}");
    assert_eq!(records[1]["model"], "m1");
    assert_eq!(records[1]["decision"], "allow");
    assert_eq!(records[2]["outcome"], "refused: audit unavailable");
    assert_eq!(records[2]["request_id"], records[0]["request_id"]);
    assert!(
        records
            .iter()
            .all(|r| r["request_id"] != records[1]["request_id"] || r["event"] == "decision"),
        "m1 has no outcome: no refusal was attempted for it"
    );
}

#[tokio::test]
async fn a_half_written_decision_leaves_an_unreadable_line_and_later_records_still_parse() {
    let log = Arc::new(Mutex::new(Vec::new()));
    let sink = PartialSink {
        fail_on: 2,
        kept: Kept::Half,
        appends: 0,
        log: Arc::clone(&log),
    };
    let (result, connections) =
        compare_through("compare-partial-half", &["m0", "m1", "m2"], sink).await;
    assert_eq!(connections, 0);
    assert!(matches!(
        result,
        Err(CompareError::DecisionNotRecorded {
            own_refusal: OwnRefusal::NotAttempted,
            ..
        })
    ));
    let records = readable_records(&log);
    assert_eq!(
        records.len(),
        2,
        "m1's half line is unreadable: {records:?}"
    );
    assert_eq!(records[0]["decision"], "allow");
    assert_eq!(records[1]["outcome"], "refused: audit unavailable");
    let text = String::from_utf8_lossy(&log.lock().unwrap()).to_string();
    assert_eq!(
        text.lines().count(),
        3,
        "the half line is on a line of its own: {text:?}"
    );
}

#[tokio::test]
async fn no_refusal_is_written_for_a_denied_models_own_failed_decision() {
    // m0 is allowed, ghost is denied (unknown model). The sync of ghost's decision
    // (sync 2) fails: a denial has no `allow` to refuse.
    let (sink, lines) = ScriptedSink::failing(&[], &[2]);
    let (result, connections) =
        compare_through("compare-denied-own", &["m0", "ghost", "m2"], sink).await;
    assert_eq!(connections, 0);
    let Err(error) = result else {
        panic!("expected a refusal");
    };
    assert!(matches!(
        error,
        CompareError::DecisionNotRecorded {
            own_refusal: OwnRefusal::NotAllowed,
            unconfirmed_refusals: 0,
            unattempted_refusals: 0,
            ..
        }
    ));
    assert!(!error.to_string().contains("its allow"), "{error}");
    let lines = lines.lock().unwrap();
    assert_eq!(lines.len(), 3, "{lines:?}");
    assert_eq!(lines[0]["decision"], "allow");
    assert_eq!(lines[1]["model"], "ghost");
    assert_eq!(lines[1]["decision"], "deny");
    assert_eq!(lines[2]["outcome"], "refused: audit unavailable");
    assert_eq!(lines[2]["request_id"], lines[0]["request_id"]);
}

#[tokio::test]
async fn a_mixed_compare_refuses_the_allowed_models_and_never_the_denied_one() {
    // m0 allowed, ghost denied, m2 allowed. The sync of m2's decision (sync 3) fails.
    let (sink, lines) = ScriptedSink::failing(&[], &[3]);
    let sync_calls = Arc::clone(&sink.sync_calls);
    let (result, connections) =
        compare_through("compare-mixed", &["m0", "ghost", "m2"], sink).await;
    assert_eq!(connections, 0);
    assert!(matches!(
        result,
        Err(CompareError::DecisionNotRecorded {
            own_refusal: OwnRefusal::Recorded,
            unconfirmed_refusals: 0,
            unattempted_refusals: 0,
            ..
        })
    ));
    let lines = lines.lock().unwrap();
    // allow m0, deny ghost, allow m2, then refusals for m0 and m2 in request order.
    assert_eq!(lines.len(), 5, "{lines:?}");
    assert_eq!(lines[3]["request_id"], lines[0]["request_id"]);
    assert_eq!(lines[4]["request_id"], lines[2]["request_id"]);
    assert!(
        lines
            .iter()
            .filter(|l| l["event"] == "outcome")
            .all(|l| l["request_id"] != lines[1]["request_id"]),
        "the denied model gets no outcome"
    );
    assert_eq!(sync_calls.load(Ordering::SeqCst), 5);
}

#[tokio::test]
async fn an_outcome_that_cannot_be_synced_is_counted_and_the_others_are_still_recorded() {
    let one = serve(|mut stream| async move { answer(&mut stream, "A").await }).await;
    let two = serve(|mut stream| async move { answer(&mut stream, "B").await }).await;
    let setup = setup(
        "compare-outcome-sync-fails",
        &[("a", one.addr.to_string()), ("b", two.addr.to_string())],
    );
    // Syncs 1 and 2 are the decisions; sync 3 (after a's outcome) fails.
    let (sink, lines) = ScriptedSink::failing(&[], &[3]);
    let raw = Arc::clone(&sink.raw);
    let sync_calls = Arc::clone(&sink.sync_calls);
    let mut audit = AuditLog::from_sink(Box::new(sink));
    let report = within(
        LIMIT,
        compare(
            &setup.config,
            &mut audit,
            &names(&["a", "b"]),
            "hi",
            &Timeouts::DEFAULT,
            &mut SharedOut::default(),
            never(),
        ),
    )
    .await
    .unwrap();
    assert_eq!(report.unrecorded_outcomes, 1);
    assert_eq!(report.models[0].answer, "A");
    assert_eq!(report.models[1].answer, "B");
    let lines = lines.lock().unwrap();
    assert_eq!(
        lines.len(),
        4,
        "b's outcome is still written after a's sync failed"
    );
    assert_eq!(lines[3]["request_id"], lines[1]["request_id"]);
    assert_eq!(lines[3]["outcome"], "completed");
    // b's outcome was synced too: 2 decisions + 2 outcomes = 4 sync calls.
    assert_eq!(sync_calls.load(Ordering::SeqCst), 4);
    // A failed sync leaves the line whole, so no record starts with a recovery newline.
    for line in raw.lock().unwrap().iter() {
        assert!(
            line.starts_with(b"{"),
            "{:?}",
            String::from_utf8_lossy(line)
        );
    }
}

/// Like a slow disk: every append after the first `decisions` takes 400 ms.
struct SlowOutcomeSink {
    decisions: usize,
    appends: usize,
}

impl AuditSink for SlowOutcomeSink {
    fn append(&mut self, _line: &[u8]) -> io::Result<()> {
        self.appends += 1;
        if self.appends > self.decisions {
            std::thread::sleep(Duration::from_millis(400));
        }
        Ok(())
    }
    fn sync(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[tokio::test]
async fn a_cancelled_model_gets_a_total_measured_at_the_cancellation_not_after_the_audit_writes() {
    let mut stalled = Vec::new();
    for _ in 0..2 {
        stalled.push(
            serve(|mut stream| async move {
                read_request(&mut stream).await;
                send(&mut stream, STREAM_HEADERS).await;
                send(&mut stream, &chunk(&token("Hello"))).await;
                wait_for_close(&mut stream).await;
            })
            .await,
        );
    }
    let setup = setup(
        "compare-cancel-total",
        &[
            ("s1", stalled[0].addr.to_string()),
            ("s2", stalled[1].addr.to_string()),
        ],
    );
    let mut audit = AuditLog::from_sink(Box::new(SlowOutcomeSink {
        decisions: 2,
        appends: 0,
    }));
    let progress = SharedOut::default();
    let mut writer = progress.clone();
    let cancel_seen = Arc::new(Mutex::new(None));
    let cancel = async {
        loop {
            let text = progress.text();
            if text.contains("s1: first text") && text.contains("s2: first text") {
                *cancel_seen.lock().unwrap() = Some(Instant::now());
                return;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    };
    let started = Instant::now();
    let report = within(
        LIMIT,
        compare(
            &setup.config,
            &mut audit,
            &names(&["s1", "s2"]),
            "hi",
            &Timeouts::DEFAULT,
            &mut writer,
            cancel,
        ),
    )
    .await
    .unwrap();
    // The cutoff is relative to when the test's own cancel really fired, so a slow
    // machine can't fail it; only audit time (400 ms per write) could push a total past.
    let until_cancel = cancel_seen.lock().unwrap().unwrap().duration_since(started);
    for model in &report.models {
        assert_eq!(model.status, Status::Cancelled);
        let total = model.total.expect("a cancelled model has a total");
        assert!(total >= model.first_text.unwrap(), "{total:?}");
        assert!(
            total < until_cancel + Duration::from_millis(200),
            "{}: total {total:?} includes audit time (cancel fired at {until_cancel:?})",
            model.model
        );
    }
}

#[test]
fn every_connection_is_closed_before_completed_and_failed_outcomes_are_recorded() {
    let server_runtime = tokio::runtime::Runtime::new().unwrap();
    let completes_flag = Arc::new(AtomicBool::new(false));
    let fails_flag = Arc::new(AtomicBool::new(false));
    let flag = Arc::clone(&completes_flag);
    let completes = server_runtime.block_on(serve(move |mut stream| async move {
        answer(&mut stream, "Done").await;
        wait_for_close(&mut stream).await;
        flag.store(true, Ordering::SeqCst);
    }));
    let flag = Arc::clone(&fails_flag);
    // Sends some text and then goes quiet: the client gives up after its idle timeout.
    let fails = server_runtime.block_on(serve(move |mut stream| async move {
        read_request(&mut stream).await;
        send(&mut stream, STREAM_HEADERS).await;
        send(&mut stream, &chunk(&token("Hi"))).await;
        wait_for_close(&mut stream).await;
        flag.store(true, Ordering::SeqCst);
    }));
    let setup = setup(
        "compare-ordering-finished",
        &[
            ("completes", completes.addr.to_string()),
            ("fails", fails.addr.to_string()),
        ],
    );
    let result = Arc::new(Mutex::new(None));
    let mut audit = AuditLog::from_sink(Box::new(OrderingSink {
        decisions: 2,
        appends: 0,
        closed_flags: vec![completes_flag, fails_flag],
        all_closed_before_outcome: Arc::clone(&result),
    }));
    let client_runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let report = client_runtime
        .block_on(within(
            LIMIT,
            compare(
                &setup.config,
                &mut audit,
                &names(&["completes", "fails"]),
                "hi",
                &FAST,
                &mut SharedOut::default(),
                never(),
            ),
        ))
        .unwrap();
    assert_eq!(report.models[0].status, Status::Completed);
    assert!(matches!(report.models[1].status, Status::Failed { .. }));
    assert_eq!(
        *result.lock().unwrap(),
        Some(true),
        "an outcome was recorded while a connection was still open"
    );
}

#[tokio::test]
async fn a_failure_after_some_text_records_the_exact_bytes_received() {
    // "héllo" is 5 characters but 6 bytes; the count must be bytes, and must survive
    // the failure (an idle timeout, because the server then goes quiet).
    let partial = serve(|mut stream| async move {
        read_request(&mut stream).await;
        send(&mut stream, STREAM_HEADERS).await;
        send(&mut stream, &chunk(&token("héllo"))).await;
        wait_for_close(&mut stream).await;
    })
    .await;
    let good = serve(|mut stream| async move { answer(&mut stream, "ok").await }).await;
    let setup = setup(
        "compare-partial-bytes",
        &[
            ("partial", partial.addr.to_string()),
            ("good", good.addr.to_string()),
        ],
    );
    let mut audit = AuditLog::open(&setup.audit_path).unwrap();
    let report = within(
        LIMIT,
        compare(
            &setup.config,
            &mut audit,
            &names(&["partial", "good"]),
            "hi",
            &FAST,
            &mut SharedOut::default(),
            never(),
        ),
    )
    .await
    .unwrap();
    let failed = entry(&report, "partial");
    assert!(matches!(&failed.status, Status::Failed { reason } if reason.contains("timed out")));
    assert_eq!(failed.bytes, 6);
    assert!(failed.answer.is_empty());
    let outcome = audit_records(&setup.audit_path)
        .into_iter()
        .find(|r| r["event"] == "outcome" && r["outcome"] == "failed")
        .unwrap();
    assert_eq!(outcome["output_bytes"], 6);
}

#[tokio::test]
async fn control_characters_in_answers_and_failure_reasons_are_shown_safely_but_kept_raw() {
    let hostile = "A\u{1b}[31mred\u{7f}\u{9b}z\r";
    let evil = serve(move |mut stream| async move { answer(&mut stream, hostile).await }).await;
    // A server error message with DEL and a C1 control in it. (JSON escapes ESC itself,
    // but not these two, so they reach the failure reason as real characters.)
    let broken = serve(|mut stream| async move {
        read_request(&mut stream).await;
        send(&mut stream, STREAM_HEADERS).await;
        send(
            &mut stream,
            &chunk("data: {\"error\":{\"message\":\"bad\\u009b31m\\u007fend\"}}\n\n"),
        )
        .await;
    })
    .await;
    let setup = setup(
        "compare-sanitize",
        &[
            ("evil", evil.addr.to_string()),
            ("broken", broken.addr.to_string()),
        ],
    );
    let mut audit = AuditLog::open(&setup.audit_path).unwrap();
    let report = within(
        LIMIT,
        compare(
            &setup.config,
            &mut audit,
            &names(&["evil", "broken"]),
            "hi",
            &Timeouts::DEFAULT,
            &mut SharedOut::default(),
            never(),
        ),
    )
    .await
    .unwrap();
    // The report keeps what the model sent, and the byte count is of the raw bytes.
    let evil_report = entry(&report, "evil");
    assert_eq!(evil_report.answer, hostile);
    assert_eq!(evil_report.bytes, hostile.len() as u64);
    assert!(
        matches!(&entry(&report, "broken").status, Status::Failed { reason } if reason.contains('\u{9b}'))
    );
    // What is printed has no control character other than newline and tab.
    let printed = format_report(&report);
    assert!(
        !printed
            .chars()
            .any(|c| c.is_control() && c != '\n' && c != '\t'),
        "{printed:?}"
    );
    assert!(
        printed.contains("A\\x1b[31mred\\x7f\\u{9b}z\\x0d\n"),
        "{printed}"
    );
    assert!(
        printed.contains("(failed: server reported an error: "),
        "{printed}"
    );
    assert!(printed.contains("\\u{9b}31m\\x7fend"), "{printed}");
    // The audit log keeps the raw byte count too.
    let outcome = audit_records(&setup.audit_path)
        .into_iter()
        .find(|r| r["event"] == "outcome" && r["outcome"] == "completed")
        .unwrap();
    assert_eq!(outcome["output_bytes"], hostile.len());
}

/// A server that sends `total` DEL characters (one byte each, shown as four) in pieces of
/// up to 1024 bytes, then finishes.
async fn del_server(total: usize) -> FakeServer {
    serve(move |mut stream| async move {
        read_request(&mut stream).await;
        send(&mut stream, STREAM_HEADERS).await;
        let mut left = total;
        while left > 0 {
            let size = left.min(1024);
            let piece = chunk(&token(&"\u{7f}".repeat(size)));
            if tokio::io::AsyncWriteExt::write_all(&mut stream, piece.as_bytes())
                .await
                .is_err()
            {
                return;
            }
            left -= size;
        }
        send(&mut stream, &chunk(DONE)).await;
        send(&mut stream, LAST_CHUNK).await;
    })
    .await
}

#[tokio::test]
async fn the_answer_limit_counts_original_bytes_even_when_escaping_makes_the_display_longer() {
    let exact = del_server(MAX_ANSWER_BYTES).await;
    let over = del_server(MAX_ANSWER_BYTES + 1).await;
    let setup = setup(
        "compare-limit-controls",
        &[
            ("exact", exact.addr.to_string()),
            ("over", over.addr.to_string()),
        ],
    );
    let mut audit = AuditLog::open(&setup.audit_path).unwrap();
    let report = within(
        LIMIT,
        compare(
            &setup.config,
            &mut audit,
            &names(&["exact", "over"]),
            "hi",
            &Timeouts::DEFAULT,
            &mut SharedOut::default(),
            never(),
        ),
    )
    .await
    .unwrap();
    // Exactly the limit is accepted, although it prints as four times as many characters.
    let exact = entry(&report, "exact");
    assert_eq!(exact.status, Status::Completed);
    assert_eq!(exact.bytes, MAX_ANSWER_BYTES as u64);
    assert!(format_report(&report).len() > 4 * MAX_ANSWER_BYTES);
    // One byte more fails that model only.
    assert!(
        matches!(&entry(&report, "over").status, Status::Failed { reason } if reason.contains("answer too long"))
    );
}

/// Text that the display must escape but that is NOT a control character: a right-to-left
/// override, a zero-width space, a line separator and a tag character.
const UNICODE_HAZARDS: &str = "gnp\u{202e}exe\u{200b}.png\u{2028}\u{e0041}";
const UNICODE_HAZARDS_SHOWN: &str = "gnp\\u{202e}exe\\u{200b}.png\\u{2028}\\u{e0041}";

#[tokio::test]
async fn bidi_zero_width_and_tag_characters_are_shown_safely_in_compare_but_kept_raw() {
    let evil = serve(|mut stream| async move { answer(&mut stream, UNICODE_HAZARDS).await }).await;
    // The server's error message carries U+202E and a tag character (JSON-escaped on the wire).
    let broken = serve(|mut stream| async move {
        read_request(&mut stream).await;
        send(&mut stream, STREAM_HEADERS).await;
        send(
            &mut stream,
            &chunk("data: {\"error\":{\"message\":\"bad\\u202eend\\udb40\\udc41\"}}\n\n"),
        )
        .await;
    })
    .await;
    let setup = setup(
        "compare-unicode",
        &[
            ("evil", evil.addr.to_string()),
            ("broken", broken.addr.to_string()),
        ],
    );
    let mut audit = AuditLog::open(&setup.audit_path).unwrap();
    let report = within(
        LIMIT,
        compare(
            &setup.config,
            &mut audit,
            &names(&["evil", "broken"]),
            "hi",
            &Timeouts::DEFAULT,
            &mut SharedOut::default(),
            never(),
        ),
    )
    .await
    .unwrap();
    // Raw evidence: the stored answer and the byte count are what the model sent.
    let evil_report = entry(&report, "evil");
    assert_eq!(evil_report.answer, UNICODE_HAZARDS);
    assert_eq!(evil_report.bytes, UNICODE_HAZARDS.len() as u64);
    assert!(
        matches!(&entry(&report, "broken").status, Status::Failed { reason } if reason.contains('\u{202e}') && reason.contains('\u{e0041}'))
    );
    // Display: both the answer and the failure reason show escapes.
    let printed = format_report(&report);
    assert!(
        printed.contains(&format!("{UNICODE_HAZARDS_SHOWN}\n")),
        "{printed}"
    );
    assert!(printed.contains("bad\\u{202e}end\\u{e0041}"), "{printed}");
    for hazard in ['\u{202e}', '\u{200b}', '\u{2028}', '\u{e0041}'] {
        assert!(
            !printed.contains(hazard),
            "U+{:04X} reached the report",
            hazard as u32
        );
    }
    let outcome = audit_records(&setup.audit_path)
        .into_iter()
        .find(|r| r["event"] == "outcome" && r["outcome"] == "completed")
        .unwrap();
    assert_eq!(outcome["output_bytes"], UNICODE_HAZARDS.len());
}

/// A server sending `"\u{202e}"` repeated, then `tail_bytes` ASCII letters, in pieces that
/// end on character boundaries. Each U+202E is 3 bytes as sent and 8 characters when shown.
async fn bidi_server(repeats: usize, tail_bytes: usize) -> FakeServer {
    serve(move |mut stream| async move {
        read_request(&mut stream).await;
        send(&mut stream, STREAM_HEADERS).await;
        let mut pieces: Vec<String> = Vec::new();
        let mut left = repeats;
        while left > 0 {
            let count = left.min(300);
            pieces.push("\u{202e}".repeat(count));
            left -= count;
        }
        pieces.push("a".repeat(tail_bytes));
        for piece in pieces {
            if tokio::io::AsyncWriteExt::write_all(&mut stream, chunk(&token(&piece)).as_bytes())
                .await
                .is_err()
            {
                return;
            }
        }
        send(&mut stream, &chunk(DONE)).await;
        send(&mut stream, LAST_CHUNK).await;
    })
    .await
}

#[tokio::test]
async fn the_answer_limit_counts_original_bytes_for_bidi_characters_too() {
    // 349,525 x 3 bytes + 1 = exactly 1 MiB as sent (displayed, about 2.8 million characters).
    let exact = bidi_server(349_525, 1).await;
    let over = bidi_server(349_525, 2).await;
    let setup = setup(
        "compare-limit-bidi",
        &[
            ("exact", exact.addr.to_string()),
            ("over", over.addr.to_string()),
        ],
    );
    let mut audit = AuditLog::open(&setup.audit_path).unwrap();
    let report = within(
        LIMIT,
        compare(
            &setup.config,
            &mut audit,
            &names(&["exact", "over"]),
            "hi",
            &Timeouts::DEFAULT,
            &mut SharedOut::default(),
            never(),
        ),
    )
    .await
    .unwrap();
    let exact = entry(&report, "exact");
    assert_eq!(exact.status, Status::Completed);
    assert_eq!(exact.bytes, MAX_ANSWER_BYTES as u64);
    assert!(format_report(&report).len() > 2 * MAX_ANSWER_BYTES);
    assert!(
        matches!(&entry(&report, "over").status, Status::Failed { reason } if reason.contains("answer too long"))
    );
}

#[tokio::test]
async fn model_names_with_hidden_characters_are_shown_safely_in_progress_headings_and_table() {
    // Names come from the config or the command line, but can still hold such characters.
    let early_name = "ea\u{202e}rly";
    let held_name = "he\u{200b}ld\u{e0041}";
    let early = serve(|mut stream| async move { answer(&mut stream, "Early").await }).await;
    let (release_tx, release_rx) = oneshot::channel::<()>();
    let held = serve(|mut stream| async move {
        read_request(&mut stream).await;
        within(LIMIT, release_rx).await.unwrap();
        send(&mut stream, STREAM_HEADERS).await;
        send(&mut stream, &chunk(&token("Late"))).await;
        send(&mut stream, &chunk(DONE)).await;
        send(&mut stream, LAST_CHUNK).await;
    })
    .await;
    let dir = temp_dir("compare-hidden-names");
    let audit_path = dir.join("audit.jsonl");
    let config_path = dir.join("assay.json");
    let entry_json = |address: String| serde_json::json!({"address": address, "path": "/v1/chat/completions", "model": "m"});
    let config_text = serde_json::json!({
        "audit_log": audit_path.display().to_string(),
        "models": {
            early_name: entry_json(early.addr.to_string()),
            held_name: entry_json(held.addr.to_string()),
        }
    });
    std::fs::write(&config_path, config_text.to_string()).unwrap();
    let config = Config::load(&config_path).unwrap();
    let mut audit = AuditLog::open(&audit_path).unwrap();
    let progress = SharedOut::default();
    let mut writer = progress.clone();
    let watcher = async {
        while !progress.text().contains("completed (") {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        release_tx.send(()).unwrap();
    };
    let requested = names(&[early_name, held_name]);
    let (report, ()) = within(LIMIT, async {
        tokio::join!(
            compare(
                &config,
                &mut audit,
                &requested,
                "hi",
                &Timeouts::DEFAULT,
                &mut writer,
                never(),
            ),
            watcher
        )
    })
    .await;
    let report = report.unwrap();
    let hidden = |text: &str| {
        text.chars()
            .any(|c| matches!(c, '\u{202E}' | '\u{200B}' | '\u{E0041}'))
    };
    let progress_text = progress.text();
    assert!(progress_text.contains("ea\\u{202e}rly"), "{progress_text}");
    assert!(!hidden(&progress_text), "{progress_text:?}");
    let printed = format_report(&report);
    assert!(printed.contains("== ea\\u{202e}rly ==\n"), "{printed}");
    assert!(
        printed.contains("== he\\u{200b}ld\\u{e0041} ==\n"),
        "{printed}"
    );
    assert!(!hidden(&printed), "{printed:?}");
    // The stored names and the audit log keep the raw values.
    assert_eq!(report.models[0].model, early_name);
    assert!(
        audit_records(&audit_path)
            .iter()
            .any(|r| r["model"] == early_name)
    );
}

#[tokio::test]
async fn every_compare_request_body_is_exactly_one_user_message() {
    // Regression guard (Task 9, slice 2): see the same test for `run` in lifecycle.rs.
    let bodies = Arc::new(Mutex::new(Vec::<String>::new()));
    let mut servers = Vec::new();
    let mut models: Vec<(&str, String)> = Vec::new();
    for name in ["a", "b"] {
        let keep = Arc::clone(&bodies);
        let server = serve(move |mut stream| async move {
            let request = read_request(&mut stream).await;
            keep.lock().unwrap().push(request);
            send(&mut stream, STREAM_HEADERS).await;
            send(&mut stream, &chunk(&token("ok"))).await;
            send(&mut stream, &chunk(DONE)).await;
            send(&mut stream, LAST_CHUNK).await;
        })
        .await;
        models.push((name, server.addr.to_string()));
        servers.push(server);
    }
    let setup = setup("body-compare", &models);
    let mut audit = AuditLog::open(&setup.audit_path).unwrap();
    within(
        LIMIT,
        compare(
            &setup.config,
            &mut audit,
            &names(&["a", "b"]),
            "Say hello",
            &Timeouts::DEFAULT,
            &mut SharedOut::default(),
            never(),
        ),
    )
    .await
    .unwrap();
    let bodies = bodies.lock().unwrap().clone();
    assert_eq!(bodies.len(), 2);
    for request in bodies {
        assert_eq!(
            request
                .split_once("\r\n\r\n")
                .map(|(_, body)| body)
                .unwrap(),
            r#"{"model":"test-model","messages":[{"role":"user","content":"Say hello"}],"stream":true}"#
        );
    }
}
