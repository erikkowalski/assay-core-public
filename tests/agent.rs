//! Tests of the dry-run agent loop (Task 9, slice 2) against a scripted multi-turn fake
//! model server. Nothing here may touch the file system or start a program on the model's
//! behalf: several tests ask for exactly that and prove it did not happen.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;

use assay_core::agent::{
    AgentEnd, AgentError, AgentLimits, AgentReport, LateStop, SYSTEM_PROMPT, correction_message,
    describe_report, end_token, run_agent, simulated_response,
};
use assay_core::audit::{AuditError, AuditLog, EndToken};
use assay_core::config::Config;
use assay_core::model_client::{Dial, Timeouts};
use assay_core::protocol::ParseError;
use common::*;
use std::io;
use std::path::PathBuf;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll};
use std::time::{Duration, Instant};

const LIMIT: Duration = Duration::from_secs(20);
const TASK: &str = "fix the bug in calc.py";
const FAST: Timeouts = Timeouts {
    connect: Duration::from_secs(2),
    first_text: Duration::from_secs(5),
    idle: Duration::from_secs(5),
};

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

/// An output that never accepts a byte, and says when it was first asked to.
struct BlockedOut {
    polled: Arc<AtomicBool>,
}

impl tokio::io::AsyncWrite for BlockedOut {
    fn poll_write(self: Pin<&mut Self>, _: &mut Context<'_>, _: &[u8]) -> Poll<io::Result<usize>> {
        self.polled.store(true, Ordering::SeqCst);
        Poll::Pending
    }
    fn poll_flush(self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<io::Result<()>> {
        Poll::Pending
    }
    fn poll_shutdown(self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<io::Result<()>> {
        Poll::Pending
    }
}

struct Rig {
    config: Config,
    audit_path: PathBuf,
    dir: TempDir,
}

fn rig(name: &str, address: &str) -> Rig {
    let dir = temp_dir(name);
    let audit_path = dir.join("audit.jsonl");
    let config_path = dir.join("assay.json");
    std::fs::write(
        &config_path,
        config_json(&audit_path, &[("m", address.to_owned())]),
    )
    .unwrap();
    Rig {
        config: Config::load(&config_path).unwrap(),
        audit_path,
        dir,
    }
}

fn limits() -> AgentLimits {
    AgentLimits::DEFAULT
}

fn read_file(path: &str) -> String {
    serde_json::json!({"action": "read_file", "path": path}).to_string()
}

fn finish(summary: &str) -> String {
    serde_json::json!({"action": "finish", "summary": summary}).to_string()
}

fn reply(text: String) -> Scripted {
    Scripted::Reply(text)
}

/// Runs a whole session with a file-backed audit log and no Ctrl-C.
async fn session(rig: &Rig, limits: AgentLimits) -> (Result<AgentReport, AgentError>, String) {
    session_as(rig, "m", limits).await
}

/// Like `session`, asking for the model named `model`.
async fn session_as(
    rig: &Rig,
    model: &str,
    limits: AgentLimits,
) -> (Result<AgentReport, AgentError>, String) {
    session_via(rig, model, limits, &Dial::Network).await
}

/// Like `session_as`, opening connections through `dial` (a recorder in the dial tests).
async fn session_via(
    rig: &Rig,
    model: &str,
    limits: AgentLimits,
    dial: &Dial,
) -> (Result<AgentReport, AgentError>, String) {
    let mut audit = AuditLog::open(&rig.audit_path).unwrap();
    let mut out = SharedOut::default();
    let result = within(
        LIMIT,
        run_agent(
            &rig.config,
            &mut audit,
            model,
            TASK,
            &FAST,
            dial,
            &limits,
            &mut out,
            std::future::pending::<()>(),
        ),
    )
    .await;
    (result, out.text())
}

/// The agent-relevant records of a log as short strings: `decision:allow`, `outcome:completed`,
/// `agent_action:read_file`, `agent_end:finished`. A **forward-compatible reader**, like
/// `agent_sessions`: a record whose `event` it does not know is skipped, whatever other fields it
/// carries (the compatibility design), so it is never mistaken for an action. A known record
/// without its detail field fails the test, and so does a line with no string `event`.
fn events(records: &[serde_json::Value]) -> Vec<String> {
    records
        .iter()
        .filter_map(|record| {
            let kind = event_kind(record);
            let field = match kind {
                "decision" => "decision",
                "outcome" => "outcome",
                "agent_action" => "action",
                "agent_end" => "end",
                _ => return None,
            };
            let detail = record[field]
                .as_str()
                .unwrap_or_else(|| panic!("a malformed {kind} record: {record}"));
            Some(format!("{kind}:{detail}"))
        })
        .collect()
}

/// `events`, for what **today's writer** produced: first checks that every record is of a kind
/// this version writes. Not a reader rule (a reader must skip unknown kinds); it catches the
/// writer emitting something the tests do not expect.
fn writer_events(records: &[serde_json::Value]) -> Vec<String> {
    for record in records {
        let kind = event_kind(record);
        assert!(
            KNOWN_EVENTS.contains(&kind),
            "today's writer wrote an event kind the tests do not know: {kind}"
        );
    }
    events(records)
}

/// The fields of an `agent_end` record, after checking it has exactly the fixed set of keys.
fn end_fields(record: &serde_json::Value) -> (String, String, u64, u64, u64) {
    let mut keys: Vec<&str> = record
        .as_object()
        .unwrap()
        .keys()
        .map(String::as_str)
        .collect();
    keys.sort_unstable();
    assert_eq!(
        keys,
        [
            "actions",
            "agent_id",
            "end",
            "event",
            "rejections",
            "requests",
            "ts"
        ]
    );
    assert_eq!(record["event"], "agent_end");
    (
        record["agent_id"].as_str().unwrap().to_owned(),
        record["end"].as_str().unwrap().to_owned(),
        record["requests"].as_u64().unwrap(),
        record["actions"].as_u64().unwrap(),
        record["rejections"].as_u64().unwrap(),
    )
}

/// The session's records end with exactly one `agent_end`, carrying `token` and the report's
/// own counts, and a reader that checks the counts against the records agrees.
fn assert_one_end(records: &[serde_json::Value], report: &AgentReport, token: &str) {
    let last = records.last().expect("the session wrote records");
    assert_eq!(
        end_fields(last),
        (
            report.agent_id.clone(),
            token.to_owned(),
            u64::from(report.requests),
            u64::from(report.actions),
            u64::from(report.rejections)
        )
    );
    let sessions = agent_sessions(records).expect("a readable log");
    assert_eq!(
        sessions.get(&report.agent_id),
        Some(&SessionEnd::Ended {
            end: token.to_owned(),
            requests: u64::from(report.requests),
            actions: u64::from(report.actions),
            rejections: u64::from(report.rejections),
        })
    );
}

fn report(result: Result<AgentReport, AgentError>) -> AgentReport {
    result.unwrap_or_else(|error| panic!("the session failed: {error}"))
}

// ---------------------------------------------------------------------------------------
// The conversation and the protocol
// ---------------------------------------------------------------------------------------

#[tokio::test]
async fn valid_actions_are_recorded_and_answered_but_never_executed() {
    let dir = temp_dir("agent-noexec");
    let existing = dir.join("existing.txt");
    std::fs::write(&existing, "original").unwrap();
    let written = dir.join("written-by-model.txt");
    let marker = dir.join("marker-from-command");
    let secret_content = "CONTENT-THE-MODEL-WANTS-WRITTEN";
    let script = vec![
        reply(serde_json::json!({"action":"list_files","path":dir.to_str().unwrap()}).to_string()),
        reply(read_file(existing.to_str().unwrap())),
        reply(serde_json::json!({"action":"write_file","path":written.to_str().unwrap(),"content":secret_content}).to_string()),
        reply(serde_json::json!({"action":"run_command","argv":["/usr/bin/touch", marker.to_str().unwrap()]}).to_string()),
        reply(finish("all done")),
    ];
    let server = serve_script(script).await;
    let rig = rig("agent-noexec-rig", &server.addr.to_string());
    let (result, output) = session(&rig, limits()).await;
    let report = report(result);

    assert_eq!(
        report.end,
        AgentEnd::Finished {
            summary: "all done".into()
        }
    );
    assert_eq!(
        (report.requests, report.actions, report.rejections),
        (5, 5, 0)
    );
    // Nothing happened.
    assert_eq!(std::fs::read_to_string(&existing).unwrap(), "original");
    assert!(!written.exists(), "write_file must not write");
    assert!(!marker.exists(), "run_command must not start a program");
    assert_eq!(
        std::fs::read_dir(&dir).unwrap().count(),
        1,
        "the directory is unchanged"
    );
    // Each request has its own decision and outcome, then one agent_action, in that order.
    let records = audit_records(&rig.audit_path);
    let mut expected = Vec::new();
    for kind in [
        "list_files",
        "read_file",
        "write_file",
        "run_command",
        "finish",
    ] {
        expected.extend([
            "decision:allow".to_owned(),
            "outcome:completed".to_owned(),
            format!("agent_action:{kind}"),
        ]);
    }
    expected.push("agent_end:finished".to_owned());
    assert_eq!(writer_events(&records), expected);
    assert_one_end(&records, &report, "finished");
    assert_eq!(
        report.late_stop, None,
        "nothing stopped it after the end record"
    );
    // The records carry the session and the turn, and the action record says only "parsed".
    let agent_id = records[0]["agent_id"].as_str().unwrap();
    let (end, records) = records.split_last().unwrap();
    for (index, record) in records.iter().enumerate() {
        assert_eq!(record["agent_id"], agent_id);
        assert_eq!(record["turn"], (index / 3 + 1) as u64);
        assert_eq!(
            record["request_id"],
            format!("{agent_id}-{}", index / 3 + 1)
        );
    }
    // The one end record: same session, no turn or request id, Assay's own counts.
    assert_eq!(
        end_fields(end),
        (agent_id.to_owned(), "finished".to_owned(), 5, 5, 0)
    );
    let action = &records[8];
    assert_eq!(action["status"], "parsed_only");
    assert_eq!(
        action["note"],
        "a valid request was parsed; it was not authorized and not executed"
    );
    // No content from the model's requests is in the audit log.
    let log = std::fs::read_to_string(&rig.audit_path).unwrap();
    assert!(!log.contains(secret_content) && !log.contains("marker-from-command"));
    // What the person sees says "NOT executed" for each.
    assert_eq!(output.matches("NOT executed").count(), 4, "{output}");
    assert!(output.contains("step 5: finish: \"all done\""), "{output}");
}

#[tokio::test]
async fn every_request_carries_the_whole_conversation_in_order() {
    let script = vec![
        reply(read_file("a.py")),
        reply(read_file("b.py")),
        reply(finish("ok")),
    ];
    let server = serve_script(script).await;
    let rig = rig("agent-history", &server.addr.to_string());
    let (result, _) = session(&rig, limits()).await;
    report(result);
    let bodies = server.bodies();
    assert_eq!(bodies.len(), 3);
    for body in &bodies {
        assert_eq!(body["model"], "test-model");
        assert_eq!(body["stream"], true);
    }
    let messages = |n: usize| bodies[n]["messages"].as_array().unwrap().clone();
    let m1 = messages(0);
    assert_eq!(m1.len(), 2);
    assert_eq!(
        (m1[0]["role"].as_str(), m1[0]["content"].as_str()),
        (Some("system"), Some(SYSTEM_PROMPT))
    );
    assert_eq!(
        (m1[1]["role"].as_str(), m1[1]["content"].as_str()),
        (Some("user"), Some(TASK))
    );
    let m3 = messages(2);
    let roles: Vec<&str> = m3.iter().map(|m| m["role"].as_str().unwrap()).collect();
    assert_eq!(
        roles,
        ["system", "user", "assistant", "user", "assistant", "user"]
    );
    assert_eq!(
        m3[2]["content"],
        read_file("a.py"),
        "the model's own reply, unchanged"
    );
    assert_eq!(m3[3]["content"], simulated_response("read_file"));
    assert_eq!(m3[4]["content"], read_file("b.py"));
    assert_eq!(m3[5]["content"], simulated_response("read_file"));
    // The first two messages never change.
    assert_eq!(&m3[..2], &m1[..]);
}

#[tokio::test]
async fn a_reply_in_one_code_fence_is_accepted() {
    let fenced = format!("```json\n{}\n```", finish("fenced"));
    let server = serve_script(vec![reply(fenced)]).await;
    let rig = rig("agent-fence", &server.addr.to_string());
    let (result, _) = session(&rig, limits()).await;
    assert_eq!(
        report(result).end,
        AgentEnd::Finished {
            summary: "fenced".into()
        }
    );
}

#[tokio::test]
async fn a_rejected_reply_gets_a_correction_and_costs_a_request() {
    let script = vec![
        reply("Sure! I will read the file.".to_owned()),
        reply(finish("ok")),
    ];
    let server = serve_script(script).await;
    let rig = rig("agent-correct", &server.addr.to_string());
    let (result, output) = session(&rig, limits()).await;
    let report = report(result);
    assert_eq!(
        report.end,
        AgentEnd::Finished {
            summary: "ok".into()
        }
    );
    assert_eq!(
        (report.requests, report.actions, report.rejections),
        (2, 1, 1)
    );
    // The second request shows the model its rejected reply and why.
    let second = server.bodies()[1]["messages"].as_array().unwrap().clone();
    assert_eq!(second[2]["role"], "assistant");
    assert_eq!(second[2]["content"], "Sure! I will read the file.");
    assert_eq!(second[3]["role"], "user");
    // (the exact JSON message is the parser's; the framing is ours)
    assert!(
        second[3]["content"]
            .as_str()
            .unwrap()
            .starts_with("[PROTOCOL ERROR] Your last reply was rejected:")
    );
    // The first request has an outcome but no agent_action; the second has one.
    assert_eq!(
        writer_events(&audit_records(&rig.audit_path)),
        [
            "decision:allow",
            "outcome:completed",
            "decision:allow",
            "outcome:completed",
            "agent_action:finish",
            "agent_end:finished"
        ]
    );
    // The rejected reply is counted (1), and the reader's bound agrees: one completed outcome
    // with no action record.
    assert_one_end(&audit_records(&rig.audit_path), &report, "finished");
    assert!(output.contains("step 1: reply rejected"), "{output}");
}

#[tokio::test]
async fn three_rejected_replies_in_a_row_stop_the_session() {
    let bad = || reply("not json".to_owned());
    let server = serve_script(vec![bad(), bad(), bad(), reply(finish("never asked for"))]).await;
    let rig = rig("agent-three-bad", &server.addr.to_string());
    let (result, _) = session(&rig, limits()).await;
    let report = report(result);
    assert!(
        matches!(report.end, AgentEnd::ProtocolViolation { .. }),
        "{:?}",
        report.end
    );
    assert_eq!(
        (report.requests, report.rejections, report.actions),
        (3, 3, 0)
    );
    // The final rejection, the one that reached the limit, is counted.
    assert_eq!(report.rejections, limits().max_corrections + 1);
    assert_one_end(&audit_records(&rig.audit_path), &report, "rejected");
    assert_eq!(server.settled_connections().await, 3, "no fourth request");
}

#[tokio::test]
async fn rejected_replies_count_toward_the_twelve_request_limit() {
    // Bad, valid, bad, valid...: the run of bad replies is reset by each valid action, so
    // only the request limit can end it. Twelve requests, six of them corrections.
    let mut script = Vec::new();
    for _ in 0..10 {
        script.push(reply("nope".to_owned()));
        script.push(reply(read_file("x")));
    }
    let server = serve_script(script).await;
    let rig = rig("agent-limit-mixed", &server.addr.to_string());
    let (result, _) = session(&rig, limits()).await;
    let report = report(result);
    assert_eq!(report.end, AgentEnd::RequestLimit);
    assert_eq!(
        (report.requests, report.actions, report.rejections),
        (12, 6, 6)
    );
    assert_one_end(&audit_records(&rig.audit_path), &report, "request_limit");
    assert_eq!(server.settled_connections().await, 12);
}

#[tokio::test]
async fn the_thirteenth_request_is_never_made() {
    let script = (0..20).map(|_| reply(read_file("x"))).collect();
    let server = serve_script(script).await;
    let rig = rig("agent-limit", &server.addr.to_string());
    let (result, _) = session(&rig, limits()).await;
    let report = report(result);
    assert_eq!(report.end, AgentEnd::RequestLimit);
    assert_eq!((report.requests, report.actions), (12, 12));
    assert_eq!(server.settled_connections().await, 12);
    let records = audit_records(&rig.audit_path);
    assert_eq!(
        records.iter().filter(|r| r["event"] == "decision").count(),
        12
    );
}

#[tokio::test]
async fn a_conversation_that_outgrows_its_limit_stops_before_the_next_request() {
    let script = (0..5).map(|_| reply(read_file("x"))).collect();
    let server = serve_script(script).await;
    let rig = rig("agent-history-limit", &server.addr.to_string());
    let mut small = limits();
    // Room for the opening messages and a little more: the first request fits, the
    // second (after one reply and one simulated response) does not.
    small.max_history_bytes = SYSTEM_PROMPT.len() + TASK.len() + 40;
    let (result, _) = session(&rig, small).await;
    let report = report(result);
    assert_eq!(report.end, AgentEnd::HistoryFull);
    assert_eq!(report.requests, 1);
    assert_one_end(&audit_records(&rig.audit_path), &report, "history_full");
    assert_eq!(server.settled_connections().await, 1);
}

#[tokio::test]
async fn a_reply_over_the_size_limit_fails_the_request_and_is_not_parsed() {
    let long = finish(&"x".repeat(300));
    let server = serve_script(vec![reply(long.clone()), reply(finish("never"))]).await;
    let rig = rig("agent-long", &server.addr.to_string());
    let mut small = limits();
    small.max_reply_bytes = 100;
    let (result, _) = session(&rig, small).await;
    let report = report(result);
    match &report.end {
        AgentEnd::TurnFailed { reason } => assert!(reason.contains("reply too long"), "{reason}"),
        other => panic!("{other:?}"),
    }
    let records = audit_records(&rig.audit_path);
    assert_eq!(
        writer_events(&records),
        [
            "decision:allow",
            "outcome:failed",
            "agent_end:request_failed"
        ]
    );
    // What arrived is counted, although none of it was kept (Codex Slice 2 Round 1).
    assert_eq!(records[1]["output_bytes"], long.len() as u64);
    assert_eq!(server.settled_connections().await, 1);
}

#[tokio::test]
async fn a_server_error_ends_the_session_and_is_recorded() {
    let server = serve_script(vec![Scripted::Status(500), reply(finish("never"))]).await;
    let rig = rig("agent-500", &server.addr.to_string());
    let (result, _) = session(&rig, limits()).await;
    match report(result).end {
        AgentEnd::TurnFailed { reason } => assert!(reason.contains("500"), "{reason}"),
        other => panic!("{other:?}"),
    }
    let records = audit_records(&rig.audit_path);
    assert_eq!(
        writer_events(&records),
        [
            "decision:allow",
            "outcome:failed",
            "agent_end:request_failed"
        ]
    );
    assert!(records[1]["reason"].as_str().unwrap().contains("500"));
}

#[tokio::test]
async fn an_unreachable_server_ends_the_session_and_is_recorded() {
    let address = closed_port().await;
    let rig = rig("agent-down", &address.to_string());
    let (result, _) = session(&rig, limits()).await;
    let report = report(result);
    assert!(matches!(report.end, AgentEnd::TurnFailed { .. }));
    let records = audit_records(&rig.audit_path);
    assert_eq!(
        writer_events(&records),
        [
            "decision:allow",
            "outcome:failed",
            "agent_end:request_failed"
        ]
    );
    // Row 9d: an allowed request that could not connect counts as attempted.
    assert_one_end(&records, &report, "request_failed");
    assert_eq!(report.requests, 1);
}

#[tokio::test]
async fn output_with_control_characters_is_shown_as_text() {
    let server = serve_script(vec![reply(finish("done\u{1b}[31m red \u{202e}"))]).await;
    let rig = rig("agent-sanitize", &server.addr.to_string());
    let (result, output) = session(&rig, limits()).await;
    report(result);
    assert!(
        !output.contains('\u{1b}') && !output.contains('\u{202e}'),
        "{output:?}"
    );
    assert!(
        output.contains("\\x1b") && output.contains("\\u{202e}"),
        "{output}"
    );
}

// ---------------------------------------------------------------------------------------
// Limits that end a session: the session deadline
// ---------------------------------------------------------------------------------------

#[tokio::test]
async fn the_session_deadline_ends_a_request_in_flight_and_closes_its_connection() {
    let server = serve_script(vec![Scripted::Stall, reply(finish("never"))]).await;
    let rig = rig("agent-deadline", &server.addr.to_string());
    let mut short = limits();
    short.session_timeout = Duration::from_millis(300);
    let started = Instant::now();
    let (result, _) = session(&rig, short).await;
    let report = report(result);
    assert_eq!(report.end, AgentEnd::SessionTimedOut);
    assert!(started.elapsed() < Duration::from_secs(10));
    server.wait_until_closed_by_client(1).await;
    let records = audit_records(&rig.audit_path);
    assert_eq!(
        writer_events(&records),
        ["decision:allow", "outcome:failed", "agent_end:timed_out"]
    );
    assert_one_end(&records, &report, "timed_out");
    assert_eq!(records[1]["reason"], "session time limit reached");
    assert_eq!(server.settled_connections().await, 1);
}

#[tokio::test]
async fn a_session_whose_time_is_up_makes_no_request_at_all() {
    let server = serve_script(vec![reply(finish("never"))]).await;
    let rig = rig("agent-deadline-zero", &server.addr.to_string());
    let mut none = limits();
    none.session_timeout = Duration::ZERO;
    let (result, _) = session(&rig, none).await;
    let report = report(result);
    assert_eq!(
        (&report.end, report.requests),
        (&AgentEnd::SessionTimedOut, 0)
    );
    assert_eq!(server.settled_connections().await, 0);
    // The end record is the session's only record (lifecycle row 9a).
    let records = audit_records(&rig.audit_path);
    assert_eq!(writer_events(&records), ["agent_end:timed_out"]);
    assert_one_end(&records, &report, "timed_out");
    assert_eq!(
        end_fields(&records[0]),
        (report.agent_id.clone(), "timed_out".to_owned(), 0, 0, 0)
    );
}

// ---------------------------------------------------------------------------------------
// Authorization and the audit rules (Task 6 semantics preserved)
// ---------------------------------------------------------------------------------------

#[tokio::test]
async fn a_denied_model_is_recorded_and_never_contacted() {
    // A real server waits on loopback, so a connection attempt would be seen (Codex Slice 2
    // Round 1): denied by name (`localhost` is never resolved) and as an unknown model, while
    // the server is right there. Only loopback addresses appear in this test, so even a
    // mutated build that did connect could reach nothing but this server. Addresses that are
    // not loopback are tested below behind the dial recorder, which counts dial attempts and
    // refuses each one before a socket exists.
    let server = serve_script(vec![reply(finish("never")), reply(finish("never"))]).await;
    let by_name = rig(
        "agent-denied-name",
        &format!("localhost:{}", server.addr.port()),
    );
    let unknown = rig("agent-denied-unknown", &server.addr.to_string());
    for (rig, model, reason) in [
        (&by_name, "m", "address is not an IP:port literal"),
        (&unknown, "not-configured", "unknown model"),
    ] {
        let (result, output) = session_as(rig, model, limits()).await;
        assert_denied_once(rig, result, &output, reason);
    }
    assert_eq!(server.settled_connections().await, 0);
    assert!(server.requests().is_empty());
}

#[tokio::test]
async fn a_denied_model_is_never_dialled_not_even_one_that_is_not_loopback() {
    // Zero dial attempts, not just zero accepted connections (Codex Slice 2 Round 2). Every
    // session dials through a recorder that refuses before a socket exists, so this test may
    // name an address that is not loopback: every dial this session makes goes through it.
    for (name, address, model, reason) in [
        (
            "agent-dial-remote",
            "10.0.0.5:11434",
            "m",
            "address is not loopback",
        ),
        (
            "agent-dial-name",
            "localhost:11434",
            "m",
            "address is not an IP:port literal",
        ),
        (
            "agent-dial-mapped",
            "[::ffff:127.0.0.1]:11434",
            "m",
            "address is not loopback",
        ),
        (
            "agent-dial-unknown",
            "127.0.0.1:9",
            "missing",
            "unknown model",
        ),
    ] {
        let rig = rig(name, address);
        let dial = Dial::recorder();
        let (result, output) = session_via(&rig, model, limits(), &dial).await;
        assert_eq!(
            dial.attempts(),
            [],
            "{address}: zero dial attempts after a denial"
        );
        assert_denied_once(&rig, result, &output, reason);
    }
}

#[tokio::test]
async fn the_dial_recorder_sees_an_allowed_dial_and_refuses_it() {
    // The control for the test above: an allowed request is dialled exactly once, at its
    // address, and refused by the recorder (a closed port would say "connection refused").
    let rig = rig("agent-dial-allowed", "127.0.0.1:9");
    let dial = Dial::recorder();
    let (result, _) = session_via(&rig, "m", limits(), &dial).await;
    assert_eq!(
        report(result).end,
        AgentEnd::TurnFailed {
            reason: "cannot connect (permission denied)".to_owned()
        }
    );
    let expected: std::net::SocketAddr = "127.0.0.1:9".parse().unwrap();
    assert_eq!(dial.attempts(), [expected]);
    assert_eq!(
        writer_events(&audit_records(&rig.audit_path)),
        [
            "decision:allow",
            "outcome:failed",
            "agent_end:request_failed"
        ]
    );
}

fn assert_denied_once(
    rig: &Rig,
    result: Result<AgentReport, AgentError>,
    output: &str,
    reason: &'static str,
) {
    let report = report(result);
    assert_eq!(report.end, AgentEnd::Denied { reason });
    assert_eq!(report.requests, 1);
    let records = audit_records(&rig.audit_path);
    assert_eq!(
        writer_events(&records),
        ["decision:deny", "agent_end:denied"]
    );
    // The denied turn counts as a request (1); nothing was parsed or rejected.
    assert_one_end(&records, &report, "denied");
    assert_eq!(records[0]["turn"], 1);
    assert_eq!(records[0]["reason"], reason);
    assert!(records[0]["agent_id"].is_string());
    assert!(output.is_empty(), "{output}");
}

async fn failing_session(
    name: &str,
    fail_append: Option<usize>,
    fail_sync: Option<usize>,
    script: Vec<Scripted>,
) -> (Result<AgentReport, AgentError>, ScriptServer, Gate, String) {
    let server = serve_script(script).await;
    let rig = rig(name, &server.addr.to_string());
    let (mut sink, gate) = {
        let (sink, gate) = gated_sink(Stall::Append, usize::MAX);
        (sink, gate)
    };
    if let Some(n) = fail_append {
        sink = sink.failing_append(n);
    }
    if let Some(n) = fail_sync {
        sink = sink.failing_sync(n);
    }
    let mut audit = AuditLog::from_sink(Box::new(sink));
    let mut out = SharedOut::default();
    let result = within(
        LIMIT,
        run_agent(
            &rig.config,
            &mut audit,
            "m",
            TASK,
            &FAST,
            &Dial::Network,
            &limits(),
            &mut out,
            std::future::pending::<()>(),
        ),
    )
    .await;
    let _ = &rig.dir;
    (result, server, gate, out.text())
}

#[tokio::test]
async fn an_unrecordable_decision_means_no_connection_at_all() {
    // A failed append and a failed sync of the first decision: both refuse before connecting.
    for (fail_append, fail_sync) in [(Some(1), None), (None, Some(1))] {
        let (result, server, gate, _) = failing_session(
            "agent-no-decision",
            fail_append,
            fail_sync,
            vec![reply(finish("never"))],
        )
        .await;
        assert!(
            matches!(result, Err(AgentError::DecisionNotRecorded(_))),
            "{result:?}"
        );
        assert_eq!(server.settled_connections().await, 0);
        assert!(
            gate.append_calls() <= 1,
            "no further append after the failure"
        );
    }
}

#[tokio::test]
async fn an_unrecordable_outcome_stops_the_session_even_though_the_model_answered() {
    for (fail_append, fail_sync) in [(Some(2), None), (None, Some(2))] {
        let (result, server, gate, output) = failing_session(
            "agent-no-outcome",
            fail_append,
            fail_sync,
            vec![reply(read_file("x")), reply(finish("never"))],
        )
        .await;
        assert!(
            matches!(result, Err(AgentError::OutcomeNotRecorded(_))),
            "{result:?}"
        );
        assert_eq!(server.settled_connections().await, 1, "no second request");
        assert!(
            output.is_empty(),
            "nothing is said about a reply whose outcome is unrecorded: {output}"
        );
        assert!(
            !writer_events(&gate.records())
                .iter()
                .any(|e| e.starts_with("agent_action"))
        );
    }
}

#[tokio::test]
async fn an_unrecordable_action_stops_the_session_before_anything_is_said_or_sent() {
    for (fail_append, fail_sync) in [(Some(3), None), (None, Some(3))] {
        let (result, server, _gate, output) = failing_session(
            "agent-no-action",
            fail_append,
            fail_sync,
            vec![reply(read_file("x")), reply(finish("never"))],
        )
        .await;
        assert!(
            matches!(result, Err(AgentError::ActionNotRecorded(_))),
            "{result:?}"
        );
        assert_eq!(server.settled_connections().await, 1, "no second request");
        assert!(
            output.is_empty(),
            "the step is not announced before it is recorded: {output}"
        );
    }
}

// ---------------------------------------------------------------------------------------
// Ctrl-C
// ---------------------------------------------------------------------------------------

#[tokio::test]
async fn ctrl_c_during_a_request_closes_it_records_cancelled_and_stops() {
    let server = serve_script(vec![Scripted::Stall, reply(finish("never"))]).await;
    let rig = rig("agent-ctrlc", &server.addr.to_string());
    let (fire, heard) = tokio::sync::oneshot::channel::<()>();
    let mut audit = AuditLog::open(&rig.audit_path).unwrap();
    let mut out = SharedOut::default();
    let normal = limits();
    let run = run_agent(
        &rig.config,
        &mut audit,
        "m",
        TASK,
        &FAST,
        &Dial::Network,
        &normal,
        &mut out,
        async {
            let _ = heard.await;
        },
    );
    let driver = async {
        // Wait (bounded) until the model has the request, then press Ctrl-C.
        while server.requests().is_empty() {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        fire.send(()).unwrap();
    };
    let (result, ()) = within(LIMIT, async { tokio::join!(run, driver) }).await;
    let report = report(result);
    assert_eq!(report.end, AgentEnd::Cancelled);
    server.wait_until_closed_by_client(1).await;
    let records = audit_records(&rig.audit_path);
    assert_eq!(
        writer_events(&records),
        ["decision:allow", "outcome:cancelled", "agent_end:cancelled"]
    );
    // Row 5: Ctrl-C was used, and the end record was still confirmed (bounded by the audit
    // time limit only).
    assert_one_end(&records, &report, "cancelled");
    assert_eq!(server.settled_connections().await, 1);
}

#[tokio::test]
async fn ctrl_c_while_the_display_is_blocked_still_ends_the_session() {
    let server = serve_script(vec![reply(read_file("x")), reply(finish("never"))]).await;
    let rig = rig("agent-ctrlc-blocked", &server.addr.to_string());
    let (fire, heard) = tokio::sync::oneshot::channel::<()>();
    let polled = Arc::new(AtomicBool::new(false));
    let mut out = BlockedOut {
        polled: Arc::clone(&polled),
    };
    let mut audit = AuditLog::open(&rig.audit_path).unwrap();
    let normal = limits();
    let run = run_agent(
        &rig.config,
        &mut audit,
        "m",
        TASK,
        &FAST,
        &Dial::Network,
        &normal,
        &mut out,
        async {
            let _ = heard.await;
        },
    );
    let driver = async {
        while !polled.load(Ordering::SeqCst) {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        fire.send(()).unwrap();
    };
    let (result, ()) = within(LIMIT, async { tokio::join!(run, driver) }).await;
    assert_eq!(report(result).end, AgentEnd::Cancelled);
    // The action was recorded before it was announced; nothing came after.
    assert_eq!(
        writer_events(&audit_records(&rig.audit_path)),
        [
            "decision:allow",
            "outcome:completed",
            "agent_action:read_file",
            "agent_end:cancelled"
        ]
    );
    assert_eq!(server.settled_connections().await, 1);
}

#[tokio::test]
async fn a_blocked_display_stops_showing_lines_but_not_the_session() {
    let server = serve_script(vec![reply(read_file("x")), reply(finish("done"))]).await;
    let rig = rig("agent-blocked-display", &server.addr.to_string());
    let polled = Arc::new(AtomicBool::new(false));
    let mut out = BlockedOut {
        polled: Arc::clone(&polled),
    };
    let mut audit = AuditLog::open(&rig.audit_path).unwrap();
    let mut quick = limits();
    quick.output_timeout = Duration::from_millis(150);
    let result = within(
        LIMIT,
        run_agent(
            &rig.config,
            &mut audit,
            "m",
            TASK,
            &FAST,
            &Dial::Network,
            &quick,
            &mut out,
            std::future::pending::<()>(),
        ),
    )
    .await;
    assert_eq!(
        report(result).end,
        AgentEnd::Finished {
            summary: "done".into()
        }
    );
    assert!(polled.load(Ordering::SeqCst));
}

#[test]
fn the_correction_text_is_ours_and_not_the_models() {
    // The reason sent back to the model is the parser's description of the problem; it is
    // not made of text the model chose.
    let text = correction_message(&ParseError::DuplicateKey);
    assert_eq!(
        text,
        "[PROTOCOL ERROR] Your last reply was rejected: a key appears twice in an object. Reply with exactly one JSON object and nothing else."
    );
}

// ---------------------------------------------------------------------------------------
// Codex Slice 2 Round 1: what may reach the audit log and the terminal
// ---------------------------------------------------------------------------------------

/// A sentinel that must never be copied anywhere by Assay.
const SENTINEL: &str = "SENTINEL-4f2a-server-error-body";

#[tokio::test]
async fn a_structured_server_error_is_recorded_as_a_category_without_its_text() {
    // An HTTP 200 stream: some text, then a structured error whose body echoes the task, a
    // path, an argument and a secret. None of it may reach the audit log or the terminal.
    let error = serde_json::json!({
        "error": {
            "message": SENTINEL,
            "echo": {"task": TASK, "path": "/home/someone/.ssh/id_ed25519", "argv": ["--token", "sk-SECRET-123"]}
        }
    });
    let events_text = format!("{}data: {error}\n\n", token("abc"));
    let server = serve_script(vec![Scripted::Event(events_text), reply(finish("never"))]).await;
    let rig = rig("agent-server-error", &server.addr.to_string());
    let (result, output) = session(&rig, limits()).await;
    let end = report(result).end;
    assert_eq!(
        end,
        AgentEnd::TurnFailed {
            reason: "the server reported an error (its text is not recorded)".into()
        }
    );
    let described = assay_core::agent::describe_end(&end);
    let log = std::fs::read_to_string(&rig.audit_path).unwrap();
    for text in [&log, &output, &described] {
        for forbidden in [SENTINEL, TASK, "id_ed25519", "sk-SECRET-123", "echo"] {
            assert!(!text.contains(forbidden), "{forbidden} in {text}");
        }
    }
    let records = audit_records(&rig.audit_path);
    assert_eq!(
        writer_events(&records),
        [
            "decision:allow",
            "outcome:failed",
            "agent_end:request_failed"
        ]
    );
    assert_eq!(
        records[1]["reason"],
        "the server reported an error (its text is not recorded)"
    );
    // The three bytes of text that did arrive before the error are counted.
    assert_eq!(records[1]["output_bytes"], 3);
    assert_eq!(server.settled_connections().await, 1);
}

#[tokio::test]
async fn read_and_list_requests_disclose_nothing_from_this_machine() {
    // A directory with a file whose name and content are sentinels. The model asks to list
    // the directory and read the file (by a path that does not contain either sentinel), and
    // every later request must carry only the model's own replies and Assay's fixed answers.
    let dir = temp_dir("agent-disclose");
    let secret_name = "NAME-SENTINEL-91b3.txt";
    let secret_content = "CONTENT-SENTINEL-6d0c";
    std::fs::write(dir.join(secret_name), "x").unwrap();
    let notes = dir.join("notes.txt");
    std::fs::write(&notes, secret_content).unwrap();
    let dir_text = dir.to_str().unwrap();
    let script = vec![
        reply(serde_json::json!({"action":"list_files","path":dir_text}).to_string()),
        reply(read_file(notes.to_str().unwrap())),
        reply(serde_json::json!({"action":"run_command","argv":["/bin/cat", notes.to_str().unwrap()]}).to_string()),
        reply(finish("done")),
    ];
    let server = serve_script(script).await;
    let rig = rig("agent-disclose-rig", &server.addr.to_string());
    let (result, output) = session(&rig, limits()).await;
    assert_eq!(
        report(result).end,
        AgentEnd::Finished {
            summary: "done".into()
        }
    );
    let requests = server.requests();
    assert_eq!(requests.len(), 4);
    let log = std::fs::read_to_string(&rig.audit_path).unwrap();
    for text in requests.iter().chain([&log, &output]) {
        assert!(!text.contains(secret_name), "{text}");
        assert!(!text.contains(secret_content), "{text}");
    }
    // Every message Assay added is one of its fixed texts, in order.
    let last = server.bodies()[3]["messages"].as_array().unwrap().clone();
    let users: Vec<&str> = last
        .iter()
        .filter(|message| message["role"] == "user")
        .map(|message| message["content"].as_str().unwrap())
        .collect();
    assert_eq!(
        users,
        [
            TASK.to_owned(),
            simulated_response("list_files"),
            simulated_response("read_file"),
            simulated_response("run_command"),
        ]
    );
}

#[tokio::test]
async fn a_finish_summary_is_shown_as_one_escaped_quoted_field() {
    let summary = "line one\nline \"two\"\t\\x1b";
    let server = serve_script(vec![reply(finish(summary))]).await;
    let rig = rig("agent-summary", &server.addr.to_string());
    let (result, output) = session(&rig, limits()).await;
    report(result);
    assert_eq!(
        output,
        "step 1: finish: \"line one\\nline \\\"two\\\"\\t\\\\x1b\"\n"
    );
}

// ---------------------------------------------------------------------------------------
// Codex Slice 2 Round 1: no "finished" after the deadline or Ctrl-C
// ---------------------------------------------------------------------------------------

/// A session whose `stall_on`th audit append is held until a whole `session_timeout` has passed
/// since it began (so the session deadline, set before that, has certainly passed), then
/// released and confirmed.
async fn late_session(
    rig: &Rig,
    stall_on: usize,
    out: &mut (dyn tokio::io::AsyncWrite + Unpin + Send),
) -> (Result<AgentReport, AgentError>, Gate) {
    let session_timeout = Duration::from_secs(2);
    let (sink, mut gate) = gated_sink(Stall::Append, stall_on);
    let mut audit = AuditLog::from_sink(Box::new(sink));
    let mut short = limits();
    short.session_timeout = session_timeout;
    let run = run_agent(
        &rig.config,
        &mut audit,
        "m",
        TASK,
        &FAST,
        &Dial::Network,
        &short,
        out,
        std::future::pending::<()>(),
    );
    let driver = async {
        assert_eq!(gate.stalled().await, stall_on);
        tokio::time::sleep(session_timeout).await;
        gate.release();
    };
    let (result, ()) = within(LIMIT, async { tokio::join!(run, driver) }).await;
    (result, gate)
}

#[tokio::test]
async fn a_deadline_that_passes_during_the_allow_write_is_never_dialled() {
    // The `allow` is confirmed only after the deadline: no connection is started, and the
    // outcome says so in Assay's own words.
    let server = serve_script(vec![reply(finish("never sent"))]).await;
    let rig = rig("agent-late-allow", &server.addr.to_string());
    let mut out = SharedOut::default();
    let (result, gate) = late_session(&rig, 1, &mut out).await;
    assert_eq!(report(result).end, AgentEnd::SessionTimedOut);
    let records = gate.records();
    assert_eq!(
        writer_events(&records),
        ["decision:allow", "outcome:failed", "agent_end:timed_out"]
    );
    assert_eq!(
        records[1]["reason"],
        "session time limit reached before connecting"
    );
    assert_eq!(records[1]["output_bytes"], 0);
    assert_eq!(out.text(), "");
    assert_eq!(server.settled_connections().await, 0);
    assert!(server.requests().is_empty());
}

/// A Ctrl-C stand-in that is ready once `pressed` is set, but never wakes the task. Pressing
/// it while an audit write waits therefore does not interrupt that write: it models a Ctrl-C
/// that arrives in the same instant the disk answers, so the write is confirmed and the press
/// is still waiting when Assay next looks. `seen` counts the polls that found it pressed (each
/// one is Assay noticing the press).
struct QuietPress {
    pressed: Arc<AtomicBool>,
    seen: Arc<AtomicUsize>,
}

impl QuietPress {
    fn new(pressed: &Arc<AtomicBool>) -> (Self, Arc<AtomicUsize>) {
        let seen = Arc::new(AtomicUsize::new(0));
        let press = Self {
            pressed: Arc::clone(pressed),
            seen: Arc::clone(&seen),
        };
        (press, seen)
    }
}

impl std::future::Future for QuietPress {
    type Output = ();
    fn poll(self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<()> {
        if self.pressed.load(Ordering::SeqCst) {
            self.seen.fetch_add(1, Ordering::SeqCst);
            Poll::Ready(())
        } else {
            Poll::Pending
        }
    }
}

/// A session against `127.0.0.1:9` that dials only through a recorder. Its first audit append
/// (the `allow`) is held until a whole `session_timeout` has passed, so the deadline has
/// certainly passed; if `press`, Ctrl-C is pressed (quietly) before the hold ends. Then the
/// `allow` is released and confirmed. `sink` may add failures to later appends.
async fn allow_held_past_the_deadline(
    name: &str,
    press: bool,
    sink: impl FnOnce(GatedSink) -> GatedSink,
) -> (Result<AgentReport, AgentError>, Gate, Dial) {
    let session_timeout = Duration::from_secs(2);
    let rig = rig(name, "127.0.0.1:9");
    let (gated, mut gate) = gated_sink(Stall::Append, 1);
    let mut audit = AuditLog::from_sink(Box::new(sink(gated)));
    let mut short = limits();
    short.session_timeout = session_timeout;
    let dial = Dial::recorder();
    let pressed = Arc::new(AtomicBool::new(false));
    let (press_future, _) = QuietPress::new(&pressed);
    let mut out = SharedOut::default();
    let run = run_agent(
        &rig.config,
        &mut audit,
        "m",
        TASK,
        &FAST,
        &dial,
        &short,
        &mut out,
        press_future,
    );
    // The driver runs as its own task, and is awaited only after the session has ended: if
    // anything else could wake the session's task while the `allow` write waits, that write
    // would be polled again, see the press and be given up. Only the write itself wakes it.
    let driver = tokio::spawn({
        let pressed = Arc::clone(&pressed);
        async move {
            assert_eq!(gate.stalled().await, 1);
            if press {
                pressed.store(true, Ordering::SeqCst);
            }
            tokio::time::sleep(session_timeout).await;
            gate.release();
            gate
        }
    });
    let result = within(LIMIT, run).await;
    let gate = within(LIMIT, driver)
        .await
        .expect("the driver task ended normally");
    assert_eq!(out.text(), "", "nothing is shown for a request never made");
    let _ = &rig.dir;
    (result, gate, dial)
}

/// The fields of an outcome record that the tests below pin exactly.
fn outcome_fields(record: &serde_json::Value) -> (String, String, u64, u64) {
    (
        record["outcome"].as_str().unwrap().to_owned(),
        record["reason"].as_str().unwrap().to_owned(),
        record["output_bytes"].as_u64().unwrap(),
        record["turn"].as_u64().unwrap(),
    )
}

#[tokio::test]
async fn ctrl_c_waiting_when_the_allow_is_confirmed_wins_over_the_deadline() {
    // Ctrl-C and the deadline are both ready when the `allow` is confirmed: cancellation is
    // what the person asked for, so it wins, and nothing is dialled.
    let (result, gate, dial) =
        allow_held_past_the_deadline("agent-predial-both", true, |s| s).await;
    assert_eq!(dial.attempts(), [], "nothing was dialled");
    let report = report(result);
    assert_eq!(report.end, AgentEnd::Cancelled);
    assert_eq!(
        report.late_stop, None,
        "only a `finished` end is looked at again"
    );
    let records = gate.records();
    assert_one_end(&records, &report, "cancelled");
    assert_eq!(
        writer_events(&records),
        ["decision:allow", "outcome:cancelled", "agent_end:cancelled"]
    );
    assert_eq!(
        outcome_fields(&records[1]),
        ("cancelled".to_owned(), String::new(), 0, 1)
    );
    assert_eq!(records[1]["request_id"], records[0]["request_id"]);
    assert_eq!(
        gate.append_calls(),
        3,
        "only the end record follows the outcome"
    );
}

#[tokio::test]
async fn a_deadline_alone_when_the_allow_is_confirmed_is_recorded_and_never_dialled() {
    let (result, gate, dial) =
        allow_held_past_the_deadline("agent-predial-deadline", false, |s| s).await;
    assert_eq!(dial.attempts(), [], "nothing was dialled");
    let report = report(result);
    assert_eq!(report.end, AgentEnd::SessionTimedOut);
    let records = gate.records();
    // Row 4 / 9c: the request was attempted (its `allow` is on record), never dialled.
    assert_one_end(&records, &report, "timed_out");
    assert_eq!(
        writer_events(&records),
        ["decision:allow", "outcome:failed", "agent_end:timed_out"]
    );
    assert_eq!(
        outcome_fields(&records[1]),
        (
            "failed".to_owned(),
            "session time limit reached before connecting".to_owned(),
            0,
            1
        )
    );
    assert_eq!(gate.append_calls(), 3);
}

#[tokio::test]
async fn an_unconfirmed_pre_dial_cancellation_is_an_error_and_nothing_follows() {
    // The `cancelled` outcome's append fails (nothing written), or its sync fails (written but
    // not confirmed): either way the session is an error (exit 1), not a cancellation, and no
    // further record is attempted.
    for (fail_append, written) in [
        (true, vec!["decision:allow"]),
        (false, vec!["decision:allow", "outcome:cancelled"]),
    ] {
        let (result, gate, dial) =
            allow_held_past_the_deadline("agent-predial-unconfirmed", true, |s| {
                if fail_append {
                    s.failing_append(2)
                } else {
                    s.failing_sync(2)
                }
            })
            .await;
        assert_eq!(dial.attempts(), [], "nothing was dialled");
        assert!(
            matches!(result, Err(AgentError::OutcomeNotRecorded(_))),
            "{result:?}"
        );
        assert_eq!(writer_events(&gate.records()), written);
        // No retry and no later record: no end record after an unconfirmed outcome (row 8).
        assert_eq!(gate.append_calls(), 2, "no retry and no later record");
    }
}

#[tokio::test]
async fn a_deadline_that_passes_during_the_outcome_write_ends_without_a_finish() {
    let server = serve_script(vec![reply(finish("too late"))]).await;
    let rig = rig("agent-late-outcome", &server.addr.to_string());
    let mut out = SharedOut::default();
    let (result, gate) = late_session(&rig, 2, &mut out).await;
    assert_eq!(report(result).end, AgentEnd::SessionTimedOut);
    // The outcome stays true (the request did complete); the reply is not used.
    assert_eq!(
        writer_events(&gate.records()),
        ["decision:allow", "outcome:completed", "agent_end:timed_out"]
    );
    assert_eq!(out.text(), "");
    assert_eq!(server.settled_connections().await, 1);
}

#[tokio::test]
async fn a_deadline_that_passes_during_the_action_write_ends_without_a_finish() {
    let server = serve_script(vec![reply(finish("too late"))]).await;
    let rig = rig("agent-late-action", &server.addr.to_string());
    let mut out = SharedOut::default();
    let (result, gate) = late_session(&rig, 3, &mut out).await;
    assert_eq!(report(result).end, AgentEnd::SessionTimedOut);
    // The action record stays true (the reply was parsed); nothing is announced after it.
    assert_eq!(
        writer_events(&gate.records()),
        [
            "decision:allow",
            "outcome:completed",
            "agent_action:finish",
            "agent_end:timed_out"
        ]
    );
    assert_eq!(out.text(), "");
}

/// An output that hands Ctrl-C over at its first write, then accepts (or refuses) the bytes.
struct FiringOut {
    fire: Option<tokio::sync::oneshot::Sender<()>>,
    fail: bool,
    text: SharedOut,
}

impl tokio::io::AsyncWrite for FiringOut {
    fn poll_write(
        self: Pin<&mut Self>,
        context: &mut Context<'_>,
        bytes: &[u8],
    ) -> Poll<io::Result<usize>> {
        let this = self.get_mut();
        if let Some(fire) = this.fire.take() {
            let _ = fire.send(());
        }
        if this.fail {
            return Poll::Ready(Err(io::Error::other("output closed (simulated)")));
        }
        Pin::new(&mut this.text).poll_write(context, bytes)
    }
    fn poll_flush(self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<io::Result<()>> {
        Poll::Ready(Ok(()))
    }
    fn poll_shutdown(self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<io::Result<()>> {
        Poll::Ready(Ok(()))
    }
}

#[tokio::test]
async fn a_deadline_that_passes_after_the_display_stopped_still_ends_without_a_finish() {
    // The first progress line fails, so the display stops and later shows nothing; the second
    // request's action write then outlasts the deadline.
    let server = serve_script(vec![reply(read_file("x")), reply(finish("too late"))]).await;
    let rig = rig("agent-late-stopped", &server.addr.to_string());
    let mut out = FiringOut {
        fire: None,
        fail: true,
        text: SharedOut::default(),
    };
    let (result, gate) = late_session(&rig, 6, &mut out).await;
    assert_eq!(report(result).end, AgentEnd::SessionTimedOut);
    assert_eq!(
        writer_events(&gate.records()),
        [
            "decision:allow",
            "outcome:completed",
            "agent_action:read_file",
            "decision:allow",
            "outcome:completed",
            "agent_action:finish",
            "agent_end:timed_out"
        ]
    );
}

#[tokio::test]
async fn a_blocked_display_is_cut_to_the_time_the_session_has_left() {
    let server = serve_script(vec![reply(finish("never shown"))]).await;
    let rig = rig("agent-late-display", &server.addr.to_string());
    let polled = Arc::new(AtomicBool::new(false));
    let mut out = BlockedOut {
        polled: Arc::clone(&polled),
    };
    let mut audit = AuditLog::open(&rig.audit_path).unwrap();
    let mut limits = limits();
    limits.session_timeout = Duration::from_secs(2);
    limits.output_timeout = Duration::from_secs(15);
    let started = Instant::now();
    let result = within(
        LIMIT,
        run_agent(
            &rig.config,
            &mut audit,
            "m",
            TASK,
            &FAST,
            &Dial::Network,
            &limits,
            &mut out,
            std::future::pending::<()>(),
        ),
    )
    .await;
    assert_eq!(report(result).end, AgentEnd::SessionTimedOut);
    assert!(polled.load(Ordering::SeqCst), "the display was reached");
    // Well before the 15 s display limit: the session's own deadline cut the wait.
    assert!(
        started.elapsed() < Duration::from_secs(8),
        "{:?}",
        started.elapsed()
    );
    assert_eq!(
        writer_events(&audit_records(&rig.audit_path)),
        [
            "decision:allow",
            "outcome:completed",
            "agent_action:finish",
            "agent_end:timed_out"
        ]
    );
}

/// A session whose Ctrl-C is pressed by the first progress line, which then succeeds or fails.
async fn cancelled_by_the_display(name: &str, fail: bool) -> (AgentReport, String, Rig) {
    let server = serve_script(vec![reply(finish("pressed"))]).await;
    let rig = rig(name, &server.addr.to_string());
    let (fire, heard) = tokio::sync::oneshot::channel::<()>();
    let text = SharedOut::default();
    let mut out = FiringOut {
        fire: Some(fire),
        fail,
        text: text.clone(),
    };
    let mut audit = AuditLog::open(&rig.audit_path).unwrap();
    let normal = limits();
    let result = within(
        LIMIT,
        run_agent(
            &rig.config,
            &mut audit,
            "m",
            TASK,
            &FAST,
            &Dial::Network,
            &normal,
            &mut out,
            async {
                let _ = heard.await;
            },
        ),
    )
    .await;
    assert_eq!(server.settled_connections().await, 1);
    (report(result), text.text(), rig)
}

#[tokio::test]
async fn ctrl_c_after_the_finish_was_parsed_is_a_cancel_not_a_finish() {
    let (report, output, rig) = cancelled_by_the_display("agent-ctrlc-finish", false).await;
    assert_eq!(report.end, AgentEnd::Cancelled);
    assert_eq!(output, "step 1: finish: \"pressed\"\n");
    assert_eq!(
        writer_events(&audit_records(&rig.audit_path)),
        [
            "decision:allow",
            "outcome:completed",
            "agent_action:finish",
            "agent_end:cancelled"
        ]
    );
}

#[tokio::test]
async fn ctrl_c_is_still_seen_when_the_display_has_stopped() {
    let (report, output, rig) = cancelled_by_the_display("agent-ctrlc-stopped", true).await;
    assert_eq!(report.end, AgentEnd::Cancelled);
    assert_eq!(output, "");
    assert_eq!(
        writer_events(&audit_records(&rig.audit_path)),
        [
            "decision:allow",
            "outcome:completed",
            "agent_action:finish",
            "agent_end:cancelled"
        ]
    );
}

#[test]
fn the_audit_reader_treats_only_a_missing_log_as_empty() {
    // Codex Slice 2 Round 1: an unreadable log must fail the test, not pass for "no records".
    let dir = temp_dir("agent-audit-reader");
    assert!(audit_records(&dir.join("never-written.jsonl")).is_empty());
    let unreadable = std::panic::catch_unwind(|| audit_records(&dir));
    assert!(unreadable.is_err(), "a directory is not an empty audit log");
}

// ---------------------------------------------------------------------------------------
// The `agent_end` record (Task 9, slice 2): one confirmed end record per session
// ---------------------------------------------------------------------------------------

#[test]
fn every_end_has_its_fixed_token_and_no_text_from_the_session() {
    let cases = [
        (
            AgentEnd::Finished {
                summary: "model text".into(),
            },
            "finished",
        ),
        (
            AgentEnd::Denied {
                reason: "address is not loopback",
            },
            "denied",
        ),
        (
            AgentEnd::TurnFailed {
                reason: "cannot connect (connection refused)".into(),
            },
            "request_failed",
        ),
        (
            AgentEnd::ProtocolViolation {
                error: ParseError::Json("model text".into()),
            },
            "rejected",
        ),
        (AgentEnd::RequestLimit, "request_limit"),
        (AgentEnd::HistoryFull, "history_full"),
        (AgentEnd::SessionTimedOut, "timed_out"),
        (AgentEnd::Cancelled, "cancelled"),
    ];
    let tokens: Vec<&str> = cases
        .iter()
        .map(|(end, _)| end_token(end).as_str())
        .collect();
    let expected: Vec<&str> = cases.iter().map(|(_, token)| *token).collect();
    assert_eq!(tokens, expected);
    assert_eq!(tokens, END_TOKENS, "the reader's list is the same eight");
}

/// A session against a loopback fake server that sends `finish` at once. Its `agent_end`
/// append (the 4th: allow, outcome, action, end) is held until 2 s after the stall began,
/// when the 2 s session deadline has elapsed (by an unmeasured margin); if `press`, Ctrl-C is
/// pressed (quietly, see `QuietPress`) during the hold. Then the write is released and confirmed.
/// Returns how many polls found the press (see `QuietPress`).
///
/// What this arrangement relies on (a scheduling assumption, not something the test measures):
/// `#[tokio::test]` runs everything on one thread, so the driver cannot press while the session
/// is being polled, and while the end write waits nothing wakes the session's task except the
/// write finishing. The press itself wakes nothing, and the write's own time limit is raised
/// here to 15 s, far from the 2 s hold, for the only other timer the write registers. That
/// reduces the scheduling risk but does not remove it: a machine stalled for long enough could
/// still let that timer fire first. If the assumption broke, the session would notice the press, or time
/// out, during the write: the result would be `EndNotRecorded` and the test would **fail**, not
/// pass wrongly. With `press`, a pass also shows the press was noticed exactly once.
async fn end_held_past_the_deadline(
    name: &str,
    press: bool,
) -> (Result<AgentReport, AgentError>, Gate, ScriptServer, usize) {
    let session_timeout = Duration::from_secs(2);
    let server = serve_script(vec![reply(finish("done"))]).await;
    let rig = rig(name, &server.addr.to_string());
    let (gated, mut gate) = gated_sink(Stall::Append, 4);
    let mut audit =
        AuditLog::from_sink(Box::new(gated)).with_write_timeout(Duration::from_secs(15));
    let mut short = limits();
    short.session_timeout = session_timeout;
    let pressed = Arc::new(AtomicBool::new(false));
    let (press_future, seen) = QuietPress::new(&pressed);
    let mut out = SharedOut::default();
    let run = run_agent(
        &rig.config,
        &mut audit,
        "m",
        TASK,
        &FAST,
        &Dial::Network,
        &short,
        &mut out,
        press_future,
    );
    // As in `allow_held_past_the_deadline`: the driver is its own task, awaited afterwards.
    let driver = tokio::spawn({
        let pressed = Arc::clone(&pressed);
        async move {
            assert_eq!(gate.stalled().await, 4);
            if press {
                pressed.store(true, Ordering::SeqCst);
            }
            tokio::time::sleep(session_timeout).await;
            gate.release();
            gate
        }
    });
    let result = within(LIMIT, run).await;
    let gate = within(LIMIT, driver)
        .await
        .expect("the driver task ended normally");
    // The finish was shown before the end record was written.
    assert_eq!(out.text(), "step 1: finish: \"done\"\n");
    let _ = &rig.dir;
    (result, gate, server, seen.load(Ordering::SeqCst))
}

#[tokio::test]
async fn a_finished_record_confirmed_after_the_deadline_stays_finished_but_is_not_a_success() {
    // Lifecycle row 7. The record says what was selected; the look after it decides the exit.
    for (name, press, late) in [
        ("agent-end-late-deadline", false, LateStop::TimedOut),
        ("agent-end-late-ctrlc", true, LateStop::Cancelled),
    ] {
        let (result, gate, server, seen) = end_held_past_the_deadline(name, press).await;
        // Only the one look after the confirmed record noticed the press (none without one).
        assert_eq!(seen, usize::from(press), "{name}");
        let report = report(result);
        assert_eq!(
            report.end,
            AgentEnd::Finished {
                summary: "done".into()
            }
        );
        assert_eq!(report.late_stop, Some(late), "{name}");
        let records = gate.records();
        assert_eq!(
            writer_events(&records),
            [
                "decision:allow",
                "outcome:completed",
                "agent_action:finish",
                "agent_end:finished"
            ]
        );
        assert_one_end(&records, &report, "finished");
        assert_eq!(gate.append_calls(), 4, "nothing after the end record");
        assert_eq!(server.settled_connections().await, 1);
        assert!(
            !describe_report(&report).starts_with("the model finished"),
            "{}",
            describe_report(&report)
        );
    }
}

#[tokio::test]
async fn an_end_record_that_cannot_be_appended_or_synced_is_an_error_whatever_the_end() {
    // Lifecycle row 6. Finished: the 4th append is the end record.
    for (fail_append, fail_sync, written) in [
        (Some(4), None, 3), // append failed: nothing of the end record was written
        (None, Some(4), 4), // sync failed: the line is there, but not confirmed
    ] {
        let (result, server, gate, output) = failing_session(
            "agent-end-fail",
            fail_append,
            fail_sync,
            vec![reply(finish("done"))],
        )
        .await;
        match result {
            Err(AgentError::EndNotRecorded { end, .. }) => {
                assert_eq!(end, EndToken::Finished)
            }
            other => panic!("{other:?}"),
        }
        assert_eq!(gate.records().len(), written);
        assert_eq!(gate.append_calls(), 4, "no retry and no replacement");
        assert_eq!(server.settled_connections().await, 1);
        assert_eq!(output, "step 1: finish: \"done\"\n");
    }

    // Denied: the 2nd append is the end record.
    let rig = rig("agent-end-fail-denied", "localhost:11434");
    let (gated, gate) = gated_sink(Stall::Append, usize::MAX);
    let mut audit = AuditLog::from_sink(Box::new(gated.failing_append(2)));
    let mut out = SharedOut::default();
    let dial = Dial::recorder();
    let result = within(
        LIMIT,
        run_agent(
            &rig.config,
            &mut audit,
            "m",
            TASK,
            &FAST,
            &dial,
            &limits(),
            &mut out,
            std::future::pending::<()>(),
        ),
    )
    .await;
    match result {
        Err(AgentError::EndNotRecorded { end, .. }) => {
            assert_eq!(end, EndToken::Denied)
        }
        other => panic!("{other:?}"),
    }
    assert_eq!(writer_events(&gate.records()), ["decision:deny"]);
    assert_eq!(gate.append_calls(), 2);
    assert_eq!(dial.attempts(), []);

    // Cancelled (Ctrl-C waiting when the `allow` was confirmed): the 3rd append is the end.
    let (result, gate, dial) =
        allow_held_past_the_deadline("agent-end-fail-cancelled", true, |s| s.failing_append(3))
            .await;
    match result {
        Err(AgentError::EndNotRecorded { end, .. }) => {
            assert_eq!(end, EndToken::Cancelled)
        }
        other => panic!("{other:?}"),
    }
    assert_eq!(
        writer_events(&gate.records()),
        ["decision:allow", "outcome:cancelled"]
    );
    assert_eq!(gate.append_calls(), 3);
    assert_eq!(dial.attempts(), []);
}

#[tokio::test]
async fn an_end_write_given_up_on_is_unconfirmed_and_nothing_follows_it() {
    // Lifecycle row 6, abandoned: the end write times out, or Ctrl-C arrives while it waits.
    for ctrl_c in [false, true] {
        let server = serve_script(vec![reply(finish("done"))]).await;
        let rig = rig("agent-end-abandoned", &server.addr.to_string());
        let (gated, mut gate) = gated_sink(Stall::Append, 4);
        let mut audit = AuditLog::from_sink(Box::new(gated)).with_write_timeout(if ctrl_c {
            Duration::from_secs(15)
        } else {
            Duration::from_millis(300)
        });
        // Kept alive until the end of this iteration in the timeout case: a dropped sender
        // would end `heard`, which would look like Ctrl-C.
        let (fire, heard) = tokio::sync::oneshot::channel::<()>();
        let mut fire = Some(fire);
        let mut out = SharedOut::default();
        let normal = limits();
        let run = run_agent(
            &rig.config,
            &mut audit,
            "m",
            TASK,
            &FAST,
            &Dial::Network,
            &normal,
            &mut out,
            async {
                let _ = heard.await;
            },
        );
        let driver = async {
            assert_eq!(gate.stalled().await, 4);
            if ctrl_c {
                fire.take().unwrap().send(()).unwrap();
            }
        };
        let (result, ()) = within(LIMIT, async { tokio::join!(run, driver) }).await;
        let expected_error = |error: &AuditError| {
            if ctrl_c {
                matches!(error, AuditError::Cancelled)
            } else {
                matches!(error, AuditError::TimedOut)
            }
        };
        match &result {
            Err(AgentError::EndNotRecorded { end, error }) => {
                assert_eq!(*end, EndToken::Finished);
                assert!(expected_error(error), "{error:?}");
            }
            other => panic!("{other:?}"),
        }
        // Nothing more is written: the log is abandoned and refuses even a direct attempt.
        assert!(matches!(
            within(
                LIMIT,
                audit.record_agent_end("x", EndToken::Finished, 0, 0, 0, std::future::pending())
            )
            .await,
            Err(AuditError::Abandoned)
        ));
        gate.release();
        assert_eq!(gate.finished().await, 4);
        assert_eq!(gate.append_calls(), 4, "no retry and no replacement");
        drop(fire);
        let _ = &rig.dir;
    }
}

/// How the end write fails in `after_an_unconfirmed_end_write_the_audit_log_refuses_every_later_write`.
#[derive(Clone, Copy, Debug)]
enum EndFailure {
    Append,
    Sync,
    TimedOut,
    CtrlC,
}

#[tokio::test]
async fn after_an_unconfirmed_end_write_the_audit_log_refuses_every_later_write() {
    // Lifecycle row 6 at the audit handle: the caller keeps its `AuditLog`, and after an end
    // write that was not confirmed (for each of the four reasons) a later direct write is
    // refused without the sink being called again. Script: finish at once, so the end record
    // is the 4th append.
    for failure in [
        EndFailure::Append,
        EndFailure::Sync,
        EndFailure::TimedOut,
        EndFailure::CtrlC,
    ] {
        let stalls = matches!(failure, EndFailure::TimedOut | EndFailure::CtrlC);
        let server = serve_script(vec![reply(finish("done"))]).await;
        let rig = rig("agent-end-closed", &server.addr.to_string());
        let (gated, mut gate) = gated_sink(Stall::Append, if stalls { 4 } else { usize::MAX });
        let gated = match failure {
            EndFailure::Append => gated.failing_append(4),
            EndFailure::Sync => gated.failing_sync(4),
            EndFailure::TimedOut | EndFailure::CtrlC => gated,
        };
        let mut audit = AuditLog::from_sink(Box::new(gated)).with_write_timeout(
            if matches!(failure, EndFailure::TimedOut) {
                Duration::from_millis(300)
            } else {
                Duration::from_secs(15)
            },
        );
        // Kept alive for the whole iteration: a dropped sender would end `heard`, which
        // would look like Ctrl-C.
        let (fire, heard) = tokio::sync::oneshot::channel::<()>();
        let mut fire = Some(fire);
        let mut out = SharedOut::default();
        let normal = limits();
        let run = run_agent(
            &rig.config,
            &mut audit,
            "m",
            TASK,
            &FAST,
            &Dial::Network,
            &normal,
            &mut out,
            async {
                let _ = heard.await;
            },
        );
        let driver = async {
            if stalls {
                assert_eq!(gate.stalled().await, 4);
            }
            if matches!(failure, EndFailure::CtrlC) {
                fire.take().unwrap().send(()).unwrap();
            }
        };
        let (result, ()) = within(LIMIT, async { tokio::join!(run, driver) }).await;
        match &result {
            Err(AgentError::EndNotRecorded { end, error }) => {
                assert_eq!(*end, EndToken::Finished);
                let expected = match failure {
                    EndFailure::Append => matches!(error, AuditError::Failed(_)),
                    EndFailure::Sync => matches!(error, AuditError::SyncFailed(_)),
                    EndFailure::TimedOut => matches!(error, AuditError::TimedOut),
                    EndFailure::CtrlC => matches!(error, AuditError::Cancelled),
                };
                assert!(expected, "{failure:?}: {error:?}");
            }
            other => panic!("{failure:?}: {other:?}"),
        }
        let calls = (gate.append_calls(), gate.sync_calls());
        // A later direct write of another kind (the one that gates a connection) is refused.
        let later = within(
            LIMIT,
            audit.record_decision(
                "later-1",
                "m",
                "127.0.0.1:9",
                true,
                "loopback address",
                std::future::pending(),
            ),
        )
        .await;
        assert!(
            matches!(later, Err(AuditError::Abandoned)),
            "{failure:?}: {later:?}"
        );
        assert_eq!(
            (gate.append_calls(), gate.sync_calls()),
            calls,
            "{failure:?}: the sink was not called again"
        );
        if stalls {
            // The stuck write was not cancelled: released now, it still finishes.
            gate.release();
            assert_eq!(gate.finished().await, 4);
        }
        assert_eq!(
            gate.append_calls(),
            4,
            "{failure:?}: no retry, no replacement"
        );
        drop(fire);
        let _ = &rig.dir;
    }
}

#[tokio::test]
async fn no_end_record_is_attempted_after_an_earlier_audit_write_failed_or_was_abandoned() {
    // Lifecycle row 8. Script: finish at once (allow 1, outcome 2, action 3, end would be 4).
    for (fail_append, fail_sync, calls) in [
        (Some(1), None, 1), // the `allow` append fails
        (None, Some(2), 2), // the outcome's sync fails
        (Some(3), None, 3), // the action append fails
    ] {
        let (result, _server, gate, _) = failing_session(
            "agent-end-none",
            fail_append,
            fail_sync,
            vec![reply(finish("never confirmed"))],
        )
        .await;
        assert!(
            !matches!(result, Ok(_) | Err(AgentError::EndNotRecorded { .. })),
            "{result:?}"
        );
        assert_eq!(gate.append_calls(), calls, "no end record was attempted");
        assert!(
            !writer_events(&gate.records())
                .iter()
                .any(|e| e.starts_with("agent_end")),
            "{:?}",
            writer_events(&gate.records())
        );
    }

    // Abandoned: the outcome write times out (the helper thread is stuck in it).
    let server = serve_script(vec![reply(finish("never confirmed"))]).await;
    let rig = rig("agent-end-none-abandoned", &server.addr.to_string());
    let (gated, mut gate) = gated_sink(Stall::Append, 2);
    let mut audit =
        AuditLog::from_sink(Box::new(gated)).with_write_timeout(Duration::from_millis(300));
    let mut out = SharedOut::default();
    let result = within(
        LIMIT,
        run_agent(
            &rig.config,
            &mut audit,
            "m",
            TASK,
            &FAST,
            &Dial::Network,
            &limits(),
            &mut out,
            std::future::pending::<()>(),
        ),
    )
    .await;
    assert!(
        matches!(
            result,
            Err(AgentError::OutcomeNotRecorded(AuditError::TimedOut))
        ),
        "{result:?}"
    );
    assert_eq!(gate.stalled().await, 2);
    gate.release();
    assert_eq!(gate.finished().await, 2);
    assert_eq!(gate.append_calls(), 2, "no end record was attempted");
    assert_eq!(
        writer_events(&gate.records()),
        ["decision:allow", "outcome:completed"]
    );
}

// ---------------------------------------------------------------------------------------
// Compatibility: old and new records in one log
// ---------------------------------------------------------------------------------------

#[tokio::test]
async fn a_mixed_log_classifies_legacy_new_and_unknown_records() {
    let server = serve_script(vec![reply(finish("done"))]).await;
    let rig = rig("agent-mixed-log", &server.addr.to_string());
    // 1. A legacy agent session, as written before `agent_end` existed (hand-written lines in
    //    the exact shape the earlier version wrote).
    let legacy = [
        r#"{"ts":"2026-11-20T10:00:00Z","request_id":"old-1","agent_id":"old","turn":1,"event":"decision","model":"m","target":"127.0.0.1:1","decision":"allow","reason":"loopback address"}"#,
        r#"{"ts":"2026-11-20T10:00:01Z","request_id":"old-1","agent_id":"old","turn":1,"event":"outcome","outcome":"completed","reason":"","output_bytes":40}"#,
        r#"{"ts":"2026-11-20T10:00:01Z","agent_id":"old","turn":1,"request_id":"old-1","event":"agent_action","action":"finish","status":"parsed_only","note":"a valid request was parsed; it was not authorized and not executed","reply_bytes":40}"#,
    ];
    std::fs::write(&rig.audit_path, legacy.join("\n") + "\n").unwrap();
    let mut audit = AuditLog::open(&rig.audit_path).unwrap();
    let never = || std::future::pending::<()>();
    // 2. A `run` request. Each fixture write has the test's own bound.
    within(
        LIMIT,
        audit.record_decision("r1", "m", "127.0.0.1:1", true, "loopback address", never()),
    )
    .await
    .unwrap();
    within(
        LIMIT,
        audit.record_outcome("r1", "completed", "", 3, never()),
    )
    .await
    .unwrap();
    drop(audit);
    // 3. A new agent session, written by the real code.
    let (result, _) = session(&rig, limits()).await;
    let new = report(result);
    // 4. A record of a kind these readers do not know, carrying every field a known record
    //    has (a trap: it must not be read as a decision, an outcome, an action or an end), and
    //    5. a `compare` group.
    {
        use std::io::Write;
        let mut file = std::fs::OpenOptions::new()
            .append(true)
            .open(&rig.audit_path)
            .unwrap();
        writeln!(
            file,
            r#"{{"ts":"2026-12-04T00:00:00Z","agent_id":"{id}","request_id":"{id}-2","turn":2,"event":"future_kind","decision":"allow","outcome":"completed","action":"finish","end":"finished","anything":1}}"#,
            id = new.agent_id
        )
        .unwrap();
    }
    let mut audit = AuditLog::open(&rig.audit_path).unwrap();
    within(
        LIMIT,
        audit.record_compare_decision("c1", "c1-1", "m", "127.0.0.1:1", true, "ok", never()),
    )
    .await
    .unwrap();
    within(
        LIMIT,
        audit.record_compare_outcome("c1", "c1-1", "completed", "", 3, never()),
    )
    .await
    .unwrap();

    // The file reader parses every line, the unknown record included.
    let records = audit_records(&rig.audit_path);
    // The same records through both forward-compatible readers. `events` skips the unknown
    // record; the strict writer check (not a reader rule) refuses it.
    assert_eq!(
        events(&records),
        [
            "decision:allow",
            "outcome:completed",
            "agent_action:finish",
            "decision:allow",
            "outcome:completed",
            "decision:allow",
            "outcome:completed",
            "agent_action:finish",
            "agent_end:finished",
            "decision:allow",
            "outcome:completed",
        ]
    );
    let strict = std::panic::catch_unwind(|| writer_events(&records));
    assert!(strict.is_err(), "the writer check refuses an unknown kind");
    assert_eq!(records.len(), 3 + 2 + 4 + 1 + 2);
    let sessions = agent_sessions(&records).expect("a readable log");
    assert_eq!(
        sessions.keys().cloned().collect::<Vec<_>>(),
        {
            let mut ids = vec!["old".to_owned(), new.agent_id.clone()];
            ids.sort();
            ids
        },
        "`run` and `compare` records are not sessions"
    );
    assert_eq!(
        sessions["old"],
        SessionEnd::Indeterminate("no end record"),
        "a legacy session is never read as a success"
    );
    // The unknown record after the end record is ignored, so the new session still reads as
    // ended (it is not "a record after the end record", nor a second action or end).
    assert_eq!(
        sessions[&new.agent_id],
        SessionEnd::Ended {
            end: "finished".into(),
            requests: 1,
            actions: 1,
            rejections: 0
        }
    );
    // The `run` and `compare` lines carry no agent fields.
    for record in [&records[3], &records[4], &records[10], &records[11]] {
        assert!(record.get("agent_id").is_none(), "{record}");
    }
}

/// The in-memory classifier tests (`tests/agent_log.rs`) build their logs from the
/// `fixture_*` helpers. This checks those helpers against the real writer: a real two-turn
/// session (one rejected reply, then `finish`) and its fixture copy have the same records, field
/// for field, apart from the timestamp, the server's port and the byte counts.
#[tokio::test]
async fn the_classifier_fixtures_have_the_writers_shape() {
    let server = serve_script(vec![reply("no".to_owned()), reply(finish("done"))]).await;
    let rig = rig("agent-fixture-shape", &server.addr.to_string());
    let (result, _) = session(&rig, limits()).await;
    let report = report(result);
    let id = report.agent_id.as_str();
    let real = audit_records(&rig.audit_path);
    let fixture = [
        fixture_decision(id, 1, true),
        fixture_outcome(id, 1, "completed", ""),
        fixture_decision(id, 2, true),
        fixture_outcome(id, 2, "completed", ""),
        fixture_action(id, 2, "finish"),
        fixture_end(id, "finished", 2, 1, 1),
    ];
    assert_eq!(real.len(), fixture.len());
    let varying = ["ts", "target", "output_bytes", "reply_bytes"];
    for (real, fixture) in real.iter().zip(&fixture) {
        let (real, fixture) = (real.as_object().unwrap(), fixture.as_object().unwrap());
        let keys = |record: &serde_json::Map<String, serde_json::Value>| {
            let mut keys: Vec<String> = record.keys().cloned().collect();
            keys.sort();
            keys
        };
        assert_eq!(keys(real), keys(fixture));
        for (key, value) in real {
            if !varying.contains(&key.as_str()) {
                assert_eq!(value, &fixture[key], "{key}");
            }
        }
    }
    assert_eq!(
        agent_sessions(&fixture).unwrap()[id],
        agent_sessions(&real).unwrap()[id]
    );
}

#[tokio::test]
async fn a_partial_last_line_in_the_file_is_a_read_error_never_a_classification() {
    // Through the file-backed reading path: the real session's end record cut off halfway, as
    // an append that failed midway can leave it (no newline after it).
    let server = serve_script(vec![reply("no".to_owned()), reply(finish("done"))]).await;
    let rig = rig("agent-partial-line", &server.addr.to_string());
    let (result, _) = session(&rig, limits()).await;
    report(result);
    let text = std::fs::read_to_string(&rig.audit_path).unwrap();
    let body = text.strip_suffix('\n').unwrap();
    let last = body.rfind('\n').unwrap() + 1;
    assert!(body[last..].contains("\"agent_end\""));
    let cut = &body[..last + (body.len() - last) / 2];
    std::fs::write(&rig.audit_path, cut).unwrap();
    match try_audit_records(&rig.audit_path) {
        Err(error) => assert!(error.starts_with("line 6:"), "{error}"),
        Ok(records) => panic!("a damaged log was read as {} records", records.len()),
    }
    let path = rig.audit_path.clone();
    assert!(
        std::panic::catch_unwind(move || audit_records(&path)).is_err(),
        "the failing reader fails the test"
    );
}
