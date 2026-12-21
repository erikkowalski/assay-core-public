//! Tests of a stalled audit write: Ctrl-C and the time limit must end the wait, nothing may
//! connect or be written afterwards, and nothing is reported as recorded without
//! confirmation. A gated sink (tests/common) stands in for a disk that stops answering.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;

use assay_core::audit::{AUDIT_WRITE_TIMEOUT, AuditError, AuditLog};
use assay_core::compare::{CompareError, OwnRefusal, compare};
use assay_core::config::Config;
use assay_core::model_client::Timeouts;
use assay_core::run::{Outcome, RunError, run};
use common::*;
use std::future::Future;
use std::time::Duration;
use tokio::sync::oneshot;

const LIMIT: Duration = Duration::from_secs(10);
/// A short time limit for the timeout tests, so they don't wait `AUDIT_WRITE_TIMEOUT`.
const SHORT: Duration = Duration::from_millis(100);

const FAST: Timeouts = Timeouts {
    connect: Duration::from_secs(2),
    first_text: Duration::from_secs(5),
    idle: Duration::from_secs(5),
};

/// The directory guard comes back with the config: dropping it removes the directory, so the
/// caller keeps it (`_dir`) for as long as the test uses the config and the audit log.
fn config_for(name: &str, models: &[(&str, String)]) -> (Config, TempDir) {
    let dir = temp_dir(name);
    let audit_path = dir.join("audit.jsonl");
    let config_path = dir.join("assay.json");
    std::fs::write(&config_path, config_json(&audit_path, models)).unwrap();
    (Config::load(&config_path).unwrap(), dir)
}

/// A Ctrl-C the test fires by hand. The future is an `async` block, which panics if it is
/// polled again after it has completed, so these tests also prove it is never polled twice.
fn ctrl_c() -> (oneshot::Sender<()>, impl Future<Output = ()>) {
    let (tx, rx) = oneshot::channel::<()>();
    (tx, async move {
        let _ = rx.await;
    })
}

/// A server that answers "Hi" and finishes, then reports when the client has closed.
async fn finishing_server(closed: oneshot::Sender<()>) -> FakeServer {
    serve(|mut stream| async move {
        read_request(&mut stream).await;
        send(&mut stream, STREAM_HEADERS).await;
        send(&mut stream, &chunk(&token("Hi"))).await;
        send(&mut stream, &chunk(DONE)).await;
        send(&mut stream, LAST_CHUNK).await;
        wait_for_close(&mut stream).await;
        let _ = closed.send(());
    })
    .await
}

/// A server that accepts the request, tells the test, and then never answers.
async fn silent_server(connected: oneshot::Sender<()>) -> FakeServer {
    serve(|mut stream| async move {
        read_request(&mut stream).await;
        let _ = connected.send(());
        wait_for_close(&mut stream).await;
    })
    .await
}

fn names(list: &[&str]) -> Vec<String> {
    list.iter().map(|name| (*name).to_owned()).collect()
}

fn text_of(error: &AuditError) -> String {
    error.to_string()
}

// ---- run: the decision ----

#[tokio::test]
async fn run_ctrl_c_during_a_stalled_decision_write_ends_it_without_connecting() {
    let (closed_tx, _closed_rx) = oneshot::channel();
    let server = finishing_server(closed_tx).await;
    let (config, _dir) = config_for("stall-run-decision", &[("local", server.addr.to_string())]);
    let (sink, mut gate) = gated_sink(Stall::Append, 1);
    let mut audit = AuditLog::from_sink(Box::new(sink));
    let (fire, cancel) = ctrl_c();

    let mut out = tokio::io::sink();
    let work = run(&config, &mut audit, "local", "hi", &FAST, &mut out, cancel);
    let driver = async {
        assert_eq!(gate.stalled().await, 1);
        fire.send(()).unwrap();
    };
    let (result, ()) = within(LIMIT, async { tokio::join!(work, driver) }).await;

    match result {
        Err(RunError::DecisionNotRecorded(AuditError::Cancelled)) => {}
        other => panic!("expected an unconfirmed decision, got {other:?}"),
    }
    assert_eq!(
        server.connections(),
        0,
        "must not connect before the allow is confirmed"
    );
    // The abandoned write was not cancelled: it still finishes when the disk answers, and
    // nothing else was written in the meantime.
    gate.release();
    assert_eq!(gate.finished().await, 1);
    assert_eq!(gate.append_calls(), 1);
    let records = gate.records();
    assert_eq!(records.len(), 1);
    assert_eq!(records[0]["event"], "decision");
    assert_eq!(server.connections(), 0);
}

#[tokio::test]
async fn run_a_stalled_decision_write_times_out_without_connecting() {
    let (closed_tx, _closed_rx) = oneshot::channel();
    let server = finishing_server(closed_tx).await;
    let (config, _dir) = config_for("stall-run-timeout", &[("local", server.addr.to_string())]);
    let (sink, mut gate) = gated_sink(Stall::Append, 1);
    let mut audit = AuditLog::from_sink(Box::new(sink)).with_write_timeout(SHORT);

    let mut out = tokio::io::sink();
    let result = within(
        LIMIT,
        run(
            &config,
            &mut audit,
            "local",
            "hi",
            &FAST,
            &mut out,
            std::future::pending(),
        ),
    )
    .await;

    match result {
        Err(RunError::DecisionNotRecorded(AuditError::TimedOut)) => {}
        other => panic!("expected a timed-out decision, got {other:?}"),
    }
    assert_eq!(server.connections(), 0);
    assert_eq!(gate.append_calls(), 1);
    assert_eq!(gate.stalled().await, 1, "the write really was stuck");
    // The log refuses every further write once one was given up on, without any file call.
    assert!(matches!(
        audit
            .record_outcome("x", "completed", "", 0, std::future::pending())
            .await,
        Err(AuditError::Abandoned)
    ));
    assert_eq!(gate.append_calls(), 1);
    gate.release();
    assert_eq!(gate.finished().await, 1);
}

#[tokio::test]
async fn run_ctrl_c_during_a_stalled_sync_of_the_decision_is_unconfirmed_too() {
    let (closed_tx, _closed_rx) = oneshot::channel();
    let server = finishing_server(closed_tx).await;
    let (config, _dir) = config_for("stall-run-sync", &[("local", server.addr.to_string())]);
    let (sink, mut gate) = gated_sink(Stall::Sync, 1);
    let mut audit = AuditLog::from_sink(Box::new(sink));
    let (fire, cancel) = ctrl_c();

    let mut out = tokio::io::sink();
    let work = run(&config, &mut audit, "local", "hi", &FAST, &mut out, cancel);
    let driver = async {
        gate.stalled().await;
        fire.send(()).unwrap();
    };
    let (result, ()) = within(LIMIT, async { tokio::join!(work, driver) }).await;

    // The line was appended, but its sync never confirmed: still not a confirmed decision.
    assert!(matches!(
        result,
        Err(RunError::DecisionNotRecorded(AuditError::Cancelled))
    ));
    assert_eq!(server.connections(), 0);
    gate.release();
    gate.finished().await;
}

#[tokio::test]
async fn run_ctrl_c_during_a_stalled_deny_decision_write_is_unconfirmed() {
    let (config, _dir) = config_for(
        "stall-run-deny",
        &[("bad", "localhost:1".to_owned())], // not an IP:port literal: denied
    );
    let (sink, mut gate) = gated_sink(Stall::Append, 1);
    let mut audit = AuditLog::from_sink(Box::new(sink));
    let (fire, cancel) = ctrl_c();

    let mut out = tokio::io::sink();
    let work = run(&config, &mut audit, "bad", "hi", &FAST, &mut out, cancel);
    let driver = async {
        gate.stalled().await;
        fire.send(()).unwrap();
    };
    let (result, ()) = within(LIMIT, async { tokio::join!(work, driver) }).await;

    assert!(matches!(
        result,
        Err(RunError::DecisionNotRecorded(AuditError::Cancelled))
    ));
    gate.release();
    gate.finished().await;
}

// ---- run: the outcome ----

#[tokio::test]
async fn run_ctrl_c_during_a_stalled_outcome_write_is_unconfirmed_not_a_success() {
    let (closed_tx, closed_rx) = oneshot::channel();
    let server = finishing_server(closed_tx).await;
    let (config, _dir) = config_for("stall-run-outcome", &[("local", server.addr.to_string())]);
    let (sink, mut gate) = gated_sink(Stall::Append, 2);
    let mut audit = AuditLog::from_sink(Box::new(sink));
    let (fire, cancel) = ctrl_c();

    let mut out = tokio::io::sink();
    let work = run(&config, &mut audit, "local", "hi", &FAST, &mut out, cancel);
    let driver = async {
        assert_eq!(gate.stalled().await, 2);
        // The connection is closed before the outcome is recorded.
        within(LIMIT, closed_rx).await.unwrap();
        fire.send(()).unwrap();
    };
    let (result, ()) = within(LIMIT, async { tokio::join!(work, driver) }).await;

    match result {
        Err(RunError::OutcomeNotRecorded {
            outcome: Outcome::Completed { output_bytes: 2 },
            error: AuditError::Cancelled,
        }) => {}
        other => panic!("expected an unconfirmed outcome, got {other:?}"),
    }
    gate.release();
    assert_eq!(gate.finished().await, 2);
    assert_eq!(gate.append_calls(), 2, "nothing is written after giving up");
    assert_eq!(gate.records().len(), 2);
}

#[tokio::test]
async fn run_after_ctrl_c_a_stalled_cancelled_outcome_write_times_out() {
    let (connected_tx, connected_rx) = oneshot::channel();
    let server = silent_server(connected_tx).await;
    let (config, _dir) = config_for("stall-run-cancelled", &[("local", server.addr.to_string())]);
    let (sink, mut gate) = gated_sink(Stall::Append, 2);
    let mut audit = AuditLog::from_sink(Box::new(sink)).with_write_timeout(SHORT);
    let (fire, cancel) = ctrl_c();

    let mut out = tokio::io::sink();
    let work = run(&config, &mut audit, "local", "hi", &FAST, &mut out, cancel);
    let driver = async {
        within(LIMIT, connected_rx).await.unwrap();
        fire.send(()).unwrap();
    };
    let (result, ()) = within(LIMIT, async { tokio::join!(work, driver) }).await;

    // Ctrl-C was used up by the run itself; the stalled "cancelled" record is bounded by
    // the time limit (and the used-up Ctrl-C future was not polled again, or it would panic).
    match result {
        Err(RunError::OutcomeNotRecorded {
            outcome: Outcome::Cancelled { .. },
            error: AuditError::TimedOut,
        }) => {}
        other => panic!("expected a timed-out cancelled outcome, got {other:?}"),
    }
    assert_eq!(gate.append_calls(), 2);
    assert_eq!(gate.stalled().await, 2, "the write really was stuck");
    gate.release();
    gate.finished().await;
}

#[test]
fn a_stalled_audit_worker_does_not_hold_up_runtime_shutdown() {
    let server_runtime = tokio::runtime::Runtime::new().unwrap();
    let server = server_runtime.block_on(serve(|_stream| async {}));
    let (config, _dir) = config_for("stall-shutdown", &[("local", server.addr.to_string())]);
    // The runtime is made before the gate on purpose: locals drop in reverse order, so a
    // failing test releases the gate first, and only then waits for the runtime's workers.
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let (sink, mut gate) = gated_sink(Stall::Append, 1);
    let mut audit = AuditLog::from_sink(Box::new(sink)).with_write_timeout(SHORT);
    let mut out = tokio::io::sink();
    let result = runtime.block_on(within(
        LIMIT,
        run(
            &config,
            &mut audit,
            "local",
            "hi",
            &FAST,
            &mut out,
            std::future::pending(),
        ),
    ));
    assert!(matches!(
        result,
        Err(RunError::DecisionNotRecorded(AuditError::TimedOut))
    ));
    // What `main` does. Dropping the runtime instead would wait for the stuck worker.
    runtime.shutdown_background();
    // The worker is still stuck in the sink: shutting down did not cancel the write, and did
    // not wait for it either.
    assert_eq!(gate.try_event(), Some(GateEvent::Entered(1)));
    assert_eq!(gate.try_event(), None);
    gate.release();
    let deadline = std::time::Instant::now() + LIMIT;
    loop {
        match gate.try_event() {
            Some(GateEvent::Finished(1)) => break,
            Some(other) => panic!("unexpected event {other:?}"),
            None => {
                assert!(
                    std::time::Instant::now() < deadline,
                    "worker never finished"
                );
                std::thread::yield_now();
            }
        }
    }
    drop(server_runtime);
}

// ---- compare ----

#[tokio::test]
async fn compare_ctrl_c_during_a_stalled_decision_stops_without_more_writes_or_connections() {
    let (connected_a, _a) = oneshot::channel();
    let (connected_b, _b) = oneshot::channel();
    let a = silent_server(connected_a).await;
    let b = silent_server(connected_b).await;
    let (config, _dir) = config_for(
        "stall-compare-decision",
        &[("a", a.addr.to_string()), ("b", b.addr.to_string())],
    );
    // Decision 1 is fine; decision 2 stalls.
    let (sink, mut gate) = gated_sink(Stall::Append, 2);
    let mut audit = AuditLog::from_sink(Box::new(sink));
    let (fire, cancel) = ctrl_c();

    let requested = names(&["a", "b"]);
    let mut out = tokio::io::sink();
    let work = compare(
        &config, &mut audit, &requested, "hi", &FAST, &mut out, cancel,
    );
    let driver = async {
        assert_eq!(gate.stalled().await, 2);
        fire.send(()).unwrap();
    };
    let (result, ()) = within(LIMIT, async { tokio::join!(work, driver) }).await;

    match result {
        Err(CompareError::DecisionNotRecorded {
            error: AuditError::Cancelled,
            // b's decision was given up on: its allow may still arrive, and nothing was
            // attempted for it. a's refusal was never attempted either (abandoned log).
            own_refusal: OwnRefusal::NotAttempted,
            unconfirmed_refusals: 0,
            unattempted_refusals: 1,
            ..
        }) => {}
        other => panic!("expected an unconfirmed decision, got {other:?}"),
    }
    assert_eq!(a.connections() + b.connections(), 0);
    gate.release();
    assert_eq!(gate.finished().await, 2);
    // Two decisions only: no refusal record was attempted after giving up.
    assert_eq!(gate.append_calls(), 2);
    assert!(gate.records().iter().all(|r| r["event"] == "decision"));
}

#[tokio::test]
async fn compare_a_stalled_refusal_write_ends_with_no_further_writes() {
    let (c1, _x1) = oneshot::channel();
    let (c2, _x2) = oneshot::channel();
    let (c3, _x3) = oneshot::channel();
    let a = silent_server(c1).await;
    let b = silent_server(c2).await;
    let c = silent_server(c3).await;
    let (config, _dir) = config_for(
        "stall-compare-refusal",
        &[
            ("a", a.addr.to_string()),
            ("b", b.addr.to_string()),
            ("c", c.addr.to_string()),
        ],
    );
    // Decisions 1 and 2 are fine, decision 3 fails, then the refusal record for model a
    // (append 4) stalls.
    // A long time limit, so only Ctrl-C can end the stalled refusal write in time: if
    // cancellation were not heard, this test would fail on the `within` below.
    let (sink, mut gate) = gated_sink(Stall::Append, 4);
    let mut audit = AuditLog::from_sink(Box::new(sink.failing_append(3)))
        .with_write_timeout(Duration::from_secs(600));
    let (fire, cancel) = ctrl_c();

    let requested = names(&["a", "b", "c"]);
    let mut out = tokio::io::sink();
    let work = compare(
        &config, &mut audit, &requested, "hi", &FAST, &mut out, cancel,
    );
    let driver = async {
        assert_eq!(gate.stalled().await, 4);
        fire.send(()).unwrap();
    };
    let (result, ()) = within(LIMIT, async { tokio::join!(work, driver) }).await;

    match result {
        Err(CompareError::DecisionNotRecorded {
            error: AuditError::Failed(_),
            own_refusal: OwnRefusal::NotAttempted,
            // a's refusal was attempted and given up on; b's was then never attempted.
            unconfirmed_refusals: 1,
            unattempted_refusals: 1,
            first_refusal_error: Some(ref why),
            ..
        }) => {
            // The abandoned refusal record may still arrive, and the message says so.
            assert!(why.contains("cancelled while waiting"), "{why}");
            assert!(why.contains("may or may not be in the log"), "{why}");
        }
        other => panic!("expected a refused compare, got {other:?}"),
    }
    let shown = result.unwrap_err().to_string();
    assert!(
        shown.contains("first problem: audit write unconfirmed"),
        "{shown}"
    );
    assert_eq!(a.connections() + b.connections() + c.connections(), 0);
    gate.release();
    assert_eq!(gate.finished().await, 4);
    assert_eq!(
        gate.append_calls(),
        4,
        "no refusal record for model b was attempted"
    );
}

#[tokio::test]
async fn compare_ctrl_c_during_a_stalled_outcome_write_leaves_the_rest_unrecorded() {
    let (closed_a, _ra) = oneshot::channel();
    let (closed_b, _rb) = oneshot::channel();
    let a = finishing_server(closed_a).await;
    let b = finishing_server(closed_b).await;
    let (config, _dir) = config_for(
        "stall-compare-outcome",
        &[("a", a.addr.to_string()), ("b", b.addr.to_string())],
    );
    // Two decisions, then the first outcome (append 3) stalls.
    let (sink, mut gate) = gated_sink(Stall::Append, 3);
    let mut audit = AuditLog::from_sink(Box::new(sink));
    let (fire, cancel) = ctrl_c();

    let requested = names(&["a", "b"]);
    let mut out = tokio::io::sink();
    let work = compare(
        &config, &mut audit, &requested, "hi", &FAST, &mut out, cancel,
    );
    let driver = async {
        assert_eq!(gate.stalled().await, 3);
        fire.send(()).unwrap();
    };
    let (result, ()) = within(LIMIT, async { tokio::join!(work, driver) }).await;

    let report = result.unwrap();
    assert_eq!(
        report.unrecorded_outcomes, 2,
        "both outcomes are unconfirmed"
    );
    assert!(
        report.cancelled,
        "Ctrl-C was heard, so nothing more is printed"
    );
    let why = report.first_outcome_error.unwrap();
    assert!(why.contains("cancelled while waiting"), "{why}");
    gate.release();
    assert_eq!(gate.finished().await, 3);
    assert_eq!(
        gate.append_calls(),
        3,
        "the second outcome was never attempted"
    );
}

#[tokio::test]
async fn compare_after_ctrl_c_a_stalled_outcome_write_times_out() {
    let (ca, conn_a) = oneshot::channel();
    let (cb, conn_b) = oneshot::channel();
    let a = silent_server(ca).await;
    let b = silent_server(cb).await;
    let (config, _dir) = config_for(
        "stall-compare-cancelled",
        &[("a", a.addr.to_string()), ("b", b.addr.to_string())],
    );
    let (sink, mut gate) = gated_sink(Stall::Append, 3);
    let mut audit = AuditLog::from_sink(Box::new(sink)).with_write_timeout(SHORT);
    let (fire, cancel) = ctrl_c();

    let requested = names(&["a", "b"]);
    let mut out = tokio::io::sink();
    let work = compare(
        &config, &mut audit, &requested, "hi", &FAST, &mut out, cancel,
    );
    let driver = async {
        within(LIMIT, conn_a).await.unwrap();
        within(LIMIT, conn_b).await.unwrap();
        fire.send(()).unwrap();
    };
    let (result, ()) = within(LIMIT, async { tokio::join!(work, driver) }).await;

    let report = result.unwrap();
    assert!(report.cancelled);
    assert_eq!(report.unrecorded_outcomes, 2);
    let why = report.first_outcome_error.unwrap();
    assert!(why.contains("did not answer"), "{why}");
    assert_eq!(gate.append_calls(), 3);
    assert_eq!(gate.stalled().await, 3, "the write really was stuck");
    gate.release();
    gate.finished().await;
}

#[tokio::test]
async fn compare_a_timed_out_outcome_is_marked_in_the_report_not_shown_as_settled() {
    let (ca, _ra) = oneshot::channel();
    let (cb, _rb) = oneshot::channel();
    let a = finishing_server(ca).await;
    let b = finishing_server(cb).await;
    let (config, _dir) = config_for(
        "stall-compare-marked",
        &[("a", a.addr.to_string()), ("b", b.addr.to_string())],
    );
    // Two decisions, then the first outcome (append 3) stalls and times out. No Ctrl-C.
    let (sink, mut gate) = gated_sink(Stall::Append, 3);
    let mut audit = AuditLog::from_sink(Box::new(sink)).with_write_timeout(SHORT);
    let (_fire, cancel) = ctrl_c();

    let requested = names(&["a", "b"]);
    let mut out = tokio::io::sink();
    let report = within(
        LIMIT,
        compare(
            &config, &mut audit, &requested, "hi", &FAST, &mut out, cancel,
        ),
    )
    .await
    .unwrap();

    assert!(!report.cancelled, "nobody pressed Ctrl-C");
    assert_eq!(report.unrecorded_outcomes, 2);
    assert!(report.models.iter().all(|m| !m.outcome_recorded));
    let text = assay_core::compare::format_report(&report);
    assert_eq!(
        text.matches("(outcome not recorded)").count(),
        2,
        "every unconfirmed row is marked: {text}"
    );
    assert_eq!(gate.append_calls(), 3, "nothing more was written");
    assert_eq!(gate.stalled().await, 3);
    gate.release();
    gate.finished().await;
}

// ---- compare: refusal records after a decision whose sync failed ----

/// The write time limit of the refusal tests that end by timeout.
const REFUSAL_LIMIT: Duration = Duration::from_millis(500);

/// How a stalled refusal write is ended.
#[derive(Clone, Copy)]
enum EndedBy {
    CtrlC,
    TimeLimit,
}

/// A compare of `count` models where the sync of the last decision fails, so every allowed
/// model is refused in request order: refusal for model 1 is append `count + 1`, and the
/// last model's own refusal is append `2 * count`. Append `stall_on` stalls. Returns the
/// result, the gate and the number of connections seen.
async fn refusal_stall(
    name: &str,
    count: usize,
    stall_on: usize,
    ended_by: EndedBy,
) -> (
    Result<assay_core::compare::CompareReport, CompareError>,
    Gate,
    usize,
) {
    let mut servers = Vec::new();
    let mut receivers = Vec::new();
    let mut models: Vec<(String, String)> = Vec::new();
    for index in 0..count {
        let (connected, receiver) = oneshot::channel();
        let server = silent_server(connected).await;
        models.push((format!("m{index}"), server.addr.to_string()));
        servers.push(server);
        receivers.push(receiver);
    }
    let listed: Vec<(&str, String)> = models
        .iter()
        .map(|(n, a)| (n.as_str(), a.clone()))
        .collect();
    // A different name per test: tests run in parallel and a shared name could share a directory.
    let (config, _dir) = config_for(name, &listed);
    let (sink, mut gate) = gated_sink(Stall::Append, stall_on);
    let mut audit = AuditLog::from_sink(Box::new(sink.failing_sync(count)));
    if matches!(ended_by, EndedBy::TimeLimit) {
        // Generous enough that the writes that are not stalled never hit it, even on a
        // busy machine (one baseline run once failed for no known reason; see the notes).
        audit = audit.with_write_timeout(REFUSAL_LIMIT);
    }
    let (fire, cancel) = ctrl_c();
    let requested: Vec<String> = models.iter().map(|(n, _)| n.clone()).collect();
    let mut out = tokio::io::sink();
    let work = compare(
        &config, &mut audit, &requested, "hi", &FAST, &mut out, cancel,
    );
    let driver = async {
        assert_eq!(gate.stalled().await, stall_on);
        match ended_by {
            EndedBy::CtrlC => {
                fire.send(()).unwrap();
                None
            }
            // With a time limit Ctrl-C never comes; the sender is only kept alive (a
            // dropped sender would complete the Ctrl-C future) until the work is over.
            EndedBy::TimeLimit => Some(fire),
        }
    };
    let (result, _kept_alive) = within(LIMIT, async { tokio::join!(work, driver) }).await;
    // Observes connections that succeeded but were not yet accepted, under a bounded wait.
    let mut connections = 0;
    for server in &servers {
        connections += server.stray_connections().await;
    }
    drop(receivers);
    (result, gate, connections)
}

#[tokio::test]
async fn compare_ctrl_c_during_the_own_refusal_write_is_unconfirmed_and_nothing_follows() {
    // Two models: appends 1-2 decisions (sync of 2 fails), 3 = m0's refusal, 4 = m1's own.
    let (result, mut gate, connections) =
        refusal_stall("stall-own-refusal-ctrl-c", 2, 4, EndedBy::CtrlC).await;
    assert_eq!(connections, 0);
    let Err(CompareError::DecisionNotRecorded {
        error: AuditError::SyncFailed(_),
        own_refusal: OwnRefusal::Unconfirmed(ref why),
        unconfirmed_refusals: 0,
        unattempted_refusals: 0,
        ..
    }) = result
    else {
        panic!("expected an unconfirmed own refusal, got {result:?}");
    };
    assert!(why.contains("cancelled while waiting"), "{why}");
    assert!(why.contains("may or may not be in the log"), "{why}");
    assert_eq!(gate.append_calls(), 4, "no write after the one given up on");
    gate.release();
    assert_eq!(gate.finished().await, 4);
    // The abandoned write still finished (it is not cancelled), and nothing else began.
    assert_eq!(gate.append_calls(), 4);
}

#[tokio::test]
async fn compare_a_timed_out_own_refusal_write_is_unconfirmed_and_nothing_follows() {
    let (result, mut gate, connections) =
        refusal_stall("stall-own-refusal-timeout", 2, 4, EndedBy::TimeLimit).await;
    assert_eq!(connections, 0);
    let Err(CompareError::DecisionNotRecorded {
        own_refusal: OwnRefusal::Unconfirmed(ref why),
        ..
    }) = result
    else {
        panic!("expected an unconfirmed own refusal, got {result:?}");
    };
    assert!(why.contains("did not answer"), "{why}");
    assert_eq!(gate.append_calls(), 4);
    gate.release();
    assert_eq!(gate.finished().await, 4);
    assert_eq!(gate.append_calls(), 4);
}

#[tokio::test]
async fn compare_ctrl_c_during_an_earlier_refusal_leaves_the_rest_not_attempted() {
    // Three models: 1-3 decisions (sync of 3 fails), 4 = m0's refusal (stalls), then m1's
    // would be 5 and m2's own 6. Neither may be attempted.
    let (result, mut gate, connections) =
        refusal_stall("stall-earlier-refusal-ctrl-c", 3, 4, EndedBy::CtrlC).await;
    assert_eq!(connections, 0);
    let Err(CompareError::DecisionNotRecorded {
        error: AuditError::SyncFailed(_),
        own_refusal: OwnRefusal::NotAttempted,
        unconfirmed_refusals: 1,
        unattempted_refusals: 1,
        first_refusal_error: Some(ref why),
        ..
    }) = result
    else {
        panic!("expected the later refusals to stay not attempted, got {result:?}");
    };
    assert!(why.contains("cancelled while waiting"), "{why}");
    assert_eq!(
        gate.append_calls(),
        4,
        "no write after the refusal that was given up on"
    );
    gate.release();
    assert_eq!(gate.finished().await, 4);
    assert_eq!(gate.append_calls(), 4);
}

#[tokio::test]
async fn compare_a_timed_out_earlier_refusal_leaves_the_rest_not_attempted() {
    let (result, mut gate, connections) =
        refusal_stall("stall-earlier-refusal-timeout", 3, 4, EndedBy::TimeLimit).await;
    assert_eq!(connections, 0);
    let Err(CompareError::DecisionNotRecorded {
        own_refusal: OwnRefusal::NotAttempted,
        unconfirmed_refusals: 1,
        unattempted_refusals: 1,
        first_refusal_error: Some(ref why),
        ..
    }) = result
    else {
        panic!("expected the later refusals to stay not attempted, got {result:?}");
    };
    assert!(why.contains("did not answer"), "{why}");
    assert_eq!(gate.append_calls(), 4);
    gate.release();
    assert_eq!(gate.finished().await, 4);
    assert_eq!(gate.append_calls(), 4);
}

// ---- the diagnostics ----

#[test]
fn each_kind_of_unconfirmed_write_has_its_own_message() {
    let messages = [
        text_of(&AuditError::Failed("disk full".to_owned())),
        text_of(&AuditError::SyncFailed("io".to_owned())),
        text_of(&AuditError::Cancelled),
        text_of(&AuditError::TimedOut),
        text_of(&AuditError::Abandoned),
    ];
    assert!(messages[0].contains("unavailable") && messages[0].contains("disk full"));
    assert!(messages[1].contains("sync failed"));
    assert!(messages[2].contains("cancelled while waiting"));
    assert!(
        messages[3].contains("did not answer")
            && messages[3].contains(&format!("{AUDIT_WRITE_TIMEOUT:?}"))
    );
    assert!(messages[4].contains("earlier write was abandoned"));
    for (i, a) in messages.iter().enumerate() {
        for b in &messages[i + 1..] {
            assert_ne!(a, b);
        }
    }
}
