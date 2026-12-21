//! Tests of Slice 3C-1 (Task 9): the write grant is admitted and recorded, and **nothing more**.
//! `assay agent --workspace DIR --allow-read FILE --disclose-read-to MODEL --allow-write FILE`.
//! Writing is not available: every write proposal is denied exactly as before.
//!
//! Every folder is a disposable fixture under the system's temporary folder, every model a
//! scripted fake server on a loopback port the operating system chose. In every session test
//! the target file, the config, the audit log, stdout and stderr are kept apart (C8): stdout is
//! captured in memory or through a pipe, never into the target. The one exception is the
//! limitation fixture at the end, which redirects stdout into the target on purpose to show what
//! Assay does **not** prevent.
//!
//! **Evidence categories (Addendum D2.5).** P: observed from outside (records, bytes, exit
//! codes). S: from the source. U: a unit test inside the crate. Each test says which it gives.
//! Grant append, sync and abandonment failures are unit tests in `src/agent.rs` (category U): an
//! in-memory audit sink cannot carry the audit file identity that a file admission is bound to.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;

use assay_core::agent::{
    AgentEnd, AgentError, AgentLimits, AgentReport, WriteGrantRecording, run_agent_with_disclosure,
    run_agent_with_write_grant,
};
use assay_core::audit::{AuditLog, FsOutcomeKind};
use assay_core::config::Config;
use assay_core::disclosure::DisclosureGrant;
use assay_core::model_client::{Dial, Timeouts};
use assay_core::workspace::{
    AdmittedFile, FileAdmitError, GrantedPath, ProtectedResources, Workspace, WritableFile,
    WriteAdmitError, admit_with_home,
};
use common::*;
use std::io::{self, Read};
use std::os::unix::fs::PermissionsExt;
use std::path::PathBuf;
use std::pin::Pin;
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll};
use std::time::{Duration, Instant, SystemTime};

const LIMIT: Duration = Duration::from_secs(20);
const TASK: &str = "look at the project";
const FAST: Timeouts = Timeouts {
    connect: Duration::from_secs(2),
    first_text: Duration::from_secs(5),
    idle: Duration::from_secs(5),
};
/// The denial every write proposal gets (unchanged since Slice 3A).
const DENY_WRITE: &str = "writing files is not available";

/// A random marker from the operating system.
fn canary(label: &str) -> String {
    let mut bytes = [0_u8; 8];
    std::fs::File::open("/dev/urandom")
        .unwrap()
        .read_exact(&mut bytes)
        .unwrap();
    let hex: String = bytes.iter().map(|b| format!("{b:02x}")).collect();
    format!("{label}-CANARY-{hex}")
}

#[derive(Clone, Default)]
struct SharedOut(Arc<Mutex<Vec<u8>>>);

impl SharedOut {
    fn text(&self) -> String {
        String::from_utf8(self.0.lock().unwrap().clone()).unwrap()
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

/// A fixture: `dir/` holds `home/`, `ws/` (the workspace), `assay.json` and `audit.jsonl`, each
/// apart from the others and from the target file in `ws/`.
struct Rig {
    dir: TempDir,
    config: Config,
    config_path: PathBuf,
    audit_path: PathBuf,
    home: PathBuf,
    ws: PathBuf,
}

fn rig(name: &str, address: &str) -> Rig {
    let dir = temp_dir(name);
    let home = dir.join("home");
    let ws = dir.join("ws");
    std::fs::create_dir(&home).unwrap();
    std::fs::create_dir(&ws).unwrap();
    let audit_path = dir.join("audit.jsonl");
    std::fs::write(&audit_path, b"").unwrap();
    let config_path = dir.join("assay.json");
    std::fs::write(
        &config_path,
        config_json(&audit_path, &[("m", address.to_owned())]),
    )
    .unwrap();
    Rig {
        config: Config::load(&config_path).unwrap(),
        config_path,
        audit_path,
        home,
        ws,
        dir,
    }
}

impl Rig {
    fn workspace(&self) -> Workspace {
        admit_with_home(&self.ws, &self.home, &self.config_path, &self.audit_path).unwrap()
    }

    fn write(&self, rel: &str, bytes: &[u8]) {
        let path = self.ws.join(rel);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, bytes).unwrap();
    }

    fn admit_file(&self, workspace: &Workspace, rel: &str) -> AdmittedFile {
        let audit = AuditLog::open(&self.audit_path).unwrap();
        let protected = ProtectedResources::of(&self.config, &audit).unwrap();
        workspace
            .admit_file(&GrantedPath::parse(rel).unwrap(), &protected)
            .unwrap()
    }

    fn grant(&self) -> DisclosureGrant {
        DisclosureGrant::for_session(&self.config, "m", "m").unwrap()
    }

    fn log(&self) -> String {
        std::fs::read_to_string(&self.audit_path).unwrap()
    }

    fn records(&self) -> Vec<serde_json::Value> {
        audit_records(&self.audit_path)
    }

    fn chmod(&self, rel: &str, mode: u32) {
        let path = self.ws.join(rel);
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(mode)).unwrap();
        // The fixture is what it says: the bits really are set (a system may clear some).
        assert_eq!(
            std::fs::metadata(&path).unwrap().permissions().mode() & 0o7777,
            mode,
            "the fixture's mode"
        );
    }
}

/// What is compared to say the target was not changed: its bytes, length, modification time
/// and permission bits.
#[derive(Debug, PartialEq)]
struct Snapshot {
    bytes: Vec<u8>,
    len: u64,
    modified: SystemTime,
    mode: u32,
}

fn snapshot(path: &std::path::Path) -> Snapshot {
    let metadata = std::fs::metadata(path).unwrap();
    Snapshot {
        bytes: std::fs::read(path).unwrap(),
        len: metadata.len(),
        modified: metadata.modified().unwrap(),
        mode: metadata.permissions().mode(),
    }
}

fn reply(value: serde_json::Value) -> Scripted {
    Scripted::Reply(value.to_string())
}

fn read(path: &str) -> Scripted {
    reply(serde_json::json!({"action": "read_file", "path": path}))
}

fn write(path: &str) -> Scripted {
    reply(
        serde_json::json!({"action": "write_file", "path": path, "content": "REPLACED BY THE MODEL"}),
    )
}

fn finish() -> Scripted {
    reply(serde_json::json!({"action": "finish", "summary": "done"}))
}

fn events(records: &[serde_json::Value]) -> Vec<&str> {
    records.iter().map(event_kind).collect()
}

fn of_kind<'a>(records: &'a [serde_json::Value], event: &str) -> Vec<&'a serde_json::Value> {
    records.iter().filter(|r| r["event"] == event).collect()
}

fn agent_id(records: &[serde_json::Value]) -> String {
    records[0]["agent_id"].as_str().unwrap().to_owned()
}

/// Every `write_file` decision in `records` is the unchanged denial, and there is no write allow
/// and no write outcome anywhere. Returns how many write proposals were denied.
fn every_write_denied(records: &[serde_json::Value]) -> usize {
    let decisions = of_kind(records, "fs_decision");
    let writes: Vec<_> = decisions
        .iter()
        .filter(|record| record["action"] == "write_file")
        .collect();
    for record in &writes {
        assert_eq!(record["decision"], "deny", "{record}");
        assert_eq!(record["operation"], "none", "{record}");
        assert_eq!(record["reason"], DENY_WRITE, "{record}");
    }
    assert!(
        decisions
            .iter()
            .all(|record| record["operation"] != "write_file"),
        "a write allow"
    );
    for outcome in of_kind(records, "fs_outcome") {
        assert_ne!(outcome["operation"], "write_file", "{outcome}");
        assert_ne!(outcome["operation"], "none", "{outcome}");
    }
    writes.len()
}

/// Runs one whole session with the write grant and a file-backed audit log. Returns its result
/// and what the session said became of the write grant's record (Round 2, P2-R2-3).
#[allow(clippy::too_many_arguments)]
async fn with_write_grant(
    rig: &Rig,
    workspace: &Workspace,
    list_root: bool,
    file: &AdmittedFile,
    writable: &WritableFile,
    out: &mut (dyn tokio::io::AsyncWrite + Unpin + Send),
    cancel: impl std::future::Future<Output = ()>,
) -> (Result<AgentReport, AgentError>, WriteGrantRecording) {
    let mut audit = AuditLog::open(&rig.audit_path).unwrap();
    let grant = rig.grant();
    let mut recording = WriteGrantRecording::NotAttempted;
    let result = within(
        LIMIT,
        run_agent_with_write_grant(
            &rig.config,
            &mut audit,
            "m",
            TASK,
            &FAST,
            &Dial::Network,
            &AgentLimits::DEFAULT,
            workspace,
            list_root,
            file,
            writable,
            &grant,
            &mut recording,
            out,
            cancel,
        ),
    )
    .await;
    (result, recording)
}

// ---- The grant, recorded in its place ----

#[tokio::test]
async fn the_write_grant_is_recorded_between_the_read_and_disclosure_grants() {
    // Category P (the records), with the checker's own tests below.
    let server = serve_script(vec![finish()]).await;
    let rig = rig("write-grant-order", &server.addr.to_string());
    rig.write("notes.txt", canary("order").as_bytes());
    let workspace = rig.workspace();
    let file = rig.admit_file(&workspace, "notes.txt");
    let writable = workspace.admit_write_file(&file).unwrap();
    assert_eq!(writable.id(), file.id());
    let mut out = SharedOut::default();
    let (result, recording) = with_write_grant(
        &rig,
        &workspace,
        true,
        &file,
        &writable,
        &mut out,
        std::future::pending::<()>(),
    )
    .await;
    let report = result.unwrap();
    assert_eq!(recording, WriteGrantRecording::Confirmed);
    assert!(matches!(report.end, AgentEnd::Finished { .. }));
    let records = rig.records();
    assert_eq!(
        events(&records)[..5],
        [
            "fs_grant",
            "fs_grant",
            "fs_grant",
            "disclosure_grant",
            "decision"
        ]
    );
    let capabilities: Vec<&str> = of_kind(&records, "fs_grant")
        .iter()
        .map(|grant| grant["capability"].as_str().unwrap())
        .collect();
    assert_eq!(capabilities, ["list_root", "read_file", "write_file"]);
    let (read_grant, write_grant) = (&records[1], &records[2]);
    for field in ["resource_dev", "resource_ino", "file_dev", "file_ino"] {
        assert_eq!(read_grant[field], write_grant[field], "{field}");
    }
    assert_eq!(write_grant["file_ino"], file.id().ino());
    assert_eq!(write_grant["resource_ino"], workspace.id().ino());
    // The write grant is present (checked here, never required by the checker), and the chain
    // is valid.
    assert_eq!(
        startup_chain(&rig.log(), &agent_id(&records)),
        Ok(StartupChain::Valid {
            listing: true,
            read: true,
            write: true,
            disclosure: true
        })
    );
    // The grant's record carries no path.
    assert!(!rig.log().contains("notes.txt"));
    assert_eq!(every_write_denied(&records), 0);
}

// ---- Disabled execution (D2.2) ----

#[tokio::test]
async fn every_write_proposal_is_denied_before_and_after_a_disclosed_read() {
    // Category P: repeated valid write proposals, for exactly the granted path, before and
    // after a successful disclosed read: each denied with the unchanged record, no write allow
    // or outcome, the read's allowance still there for the read, and the target unchanged
    // (stdout captured in memory, apart from it).
    let server = serve_script(vec![
        write("notes.txt"),
        write("notes.txt"),
        read("notes.txt"),
        write("notes.txt"),
        write("notes.txt"),
        finish(),
    ])
    .await;
    let rig = rig("write-denied", &server.addr.to_string());
    let secret = canary("denied");
    rig.write("notes.txt", secret.as_bytes());
    let target = rig.ws.join("notes.txt");
    let before = snapshot(&target);
    let workspace = rig.workspace();
    let file = rig.admit_file(&workspace, "notes.txt");
    let writable = workspace.admit_write_file(&file).unwrap();
    let mut out = SharedOut::default();
    let (result, recording) = with_write_grant(
        &rig,
        &workspace,
        false,
        &file,
        &writable,
        &mut out,
        std::future::pending::<()>(),
    )
    .await;
    let report = result.unwrap();
    assert_eq!(recording, WriteGrantRecording::Confirmed);
    assert!(matches!(report.end, AgentEnd::Finished { .. }));
    assert_eq!(report.read_outcome, Some(FsOutcomeKind::Succeeded));
    let records = rig.records();
    assert_eq!(every_write_denied(&records), 4);
    // The only allow is the read's, and the only outcome is the read's.
    let allows: Vec<_> = of_kind(&records, "fs_decision")
        .into_iter()
        .filter(|record| record["decision"] == "allow")
        .collect();
    assert_eq!(allows.len(), 1);
    assert_eq!(allows[0]["operation"], "read_file");
    let outcomes = of_kind(&records, "fs_outcome");
    assert_eq!(outcomes.len(), 1);
    assert_eq!(outcomes[0]["operation"], "read_file");
    assert_eq!(outcomes[0]["outcome"], "succeeded");
    // The read was disclosed in the requests after it, as in Slice 3B-2.
    let lifecycle = disclosure_lifecycle(&records, &agent_id(&records)).unwrap();
    assert!(lifecycle.granted);
    assert_eq!(lifecycle.completed, 3);
    assert!(server.requests()[3].contains(&secret));
    assert!(matches!(
        startup_chain(&rig.log(), &agent_id(&records)),
        Ok(StartupChain::Valid { write: true, .. })
    ));
    drop(writable);
    drop(file);
    assert_eq!(snapshot(&target), before);
    assert!(
        !std::fs::read_to_string(&target)
            .unwrap()
            .contains("REPLACED")
    );
}

#[tokio::test]
async fn the_requests_are_byte_identical_with_or_without_the_write_grant() {
    // Category P: the same script, one session with the write grant and one with only the read
    // and disclosure grants. Every request body the server received is the same, byte for byte,
    // up to the read (after it, the framing boundary is random per session), and every system
    // prompt is the same in all of them.
    let script = || vec![write("notes.txt"), read("notes.txt"), finish()];
    let with = serve_script(script()).await;
    let without = serve_script(script()).await;
    let text = canary("same");
    let mut seen = Vec::new();
    for (server, granted) in [(&with, true), (&without, false)] {
        let rig = rig("write-same", &server.addr.to_string());
        rig.write("notes.txt", text.as_bytes());
        let workspace = rig.workspace();
        let file = rig.admit_file(&workspace, "notes.txt");
        let mut out = SharedOut::default();
        let (result, recording) = if granted {
            let writable = workspace.admit_write_file(&file).unwrap();
            with_write_grant(
                &rig,
                &workspace,
                false,
                &file,
                &writable,
                &mut out,
                std::future::pending::<()>(),
            )
            .await
        } else {
            let mut audit = AuditLog::open(&rig.audit_path).unwrap();
            let grant = rig.grant();
            let result = within(
                LIMIT,
                run_agent_with_disclosure(
                    &rig.config,
                    &mut audit,
                    "m",
                    TASK,
                    &FAST,
                    &Dial::Network,
                    &AgentLimits::DEFAULT,
                    &workspace,
                    false,
                    &file,
                    &grant,
                    &mut out,
                    std::future::pending::<()>(),
                ),
            )
            .await;
            (result, WriteGrantRecording::NotAttempted)
        };
        let report = result.unwrap();
        assert!(matches!(report.end, AgentEnd::Finished { .. }));
        // Round 1, P2-3: the comparison means something only if the one session really had
        // its write grant recorded, and the other had none.
        assert_eq!(recording == WriteGrantRecording::Confirmed, granted);
        let records = rig.records();
        assert_eq!(
            startup_chain(&rig.log(), &agent_id(&records)),
            Ok(StartupChain::Valid {
                listing: false,
                read: true,
                write: granted,
                disclosure: true
            })
        );
        let bodies: Vec<String> = server
            .requests()
            .iter()
            .map(|request| request.split_once("\r\n\r\n").unwrap().1.to_owned())
            .collect();
        assert_eq!(bodies.len(), 3);
        seen.push((bodies, server.bodies()));
    }
    let (with_raw, with_json) = &seen[0];
    let (without_raw, without_json) = &seen[1];
    assert_eq!(with_raw[..2], without_raw[..2]);
    for (a, b) in with_json.iter().zip(without_json) {
        assert_eq!(a["messages"][0], b["messages"][0]);
        assert_eq!(a["messages"][0]["role"], "system");
    }
}

#[tokio::test]
async fn ctrl_c_after_a_write_proposal_is_parsed_stops_before_any_decision() {
    // Category P: the stop check between parsing and policy is kept. Ctrl-C is "pressed" exactly
    // when the step line for the write proposal has been shown (the cancel future looks at the
    // captured stdout each time it is polled). That line is shown only after the proposal's
    // `agent_action` record is confirmed, and is followed by the last stop check before policy:
    // the session ends cancelled with no decision on that action. (Arming on the record's line
    // in the log instead is too early: a visible line is not a confirmed one, and Ctrl-C then
    // abandons the record's own write, `ActionNotRecorded(Cancelled)`.)
    let server = serve_script(vec![write("notes.txt"), finish()]).await;
    let rig = rig("write-cancel", &server.addr.to_string());
    rig.write("notes.txt", b"kept");
    let target = rig.ws.join("notes.txt");
    let before = snapshot(&target);
    let workspace = rig.workspace();
    let file = rig.admit_file(&workspace, "notes.txt");
    let writable = workspace.admit_write_file(&file).unwrap();
    let mut out = SharedOut::default();
    let shown = out.clone();
    let cancel = std::future::poll_fn(move |_| {
        if shown.text().contains("step 1: write_file requested") {
            Poll::Ready(())
        } else {
            Poll::Pending
        }
    });
    let (result, recording) =
        with_write_grant(&rig, &workspace, false, &file, &writable, &mut out, cancel).await;
    let report = result.unwrap();
    assert_eq!(report.end, AgentEnd::Cancelled);
    assert_eq!(recording, WriteGrantRecording::Confirmed);
    let records = rig.records();
    assert!(matches!(
        startup_chain(&rig.log(), &agent_id(&records)),
        Ok(StartupChain::Valid { write: true, .. })
    ));
    assert_eq!(of_kind(&records, "agent_action").len(), 1);
    assert!(of_kind(&records, "fs_decision").is_empty());
    assert_eq!(server.requests().len(), 1);
    // Round 3, P2-R3-1: the same production log with, after its end, a denial that is otherwise
    // correctly tied to the parsed proposal (its session, turn, request, action id and
    // workspace) is contradictory (U on a P log): an ended session's proposal gets no decision.
    let action = of_kind(&records, "agent_action")[0];
    let read_grant = of_kind(&records, "fs_grant")[0];
    let late = serde_json::json!({"ts": action["ts"], "agent_id": action["agent_id"],
        "turn": action["turn"], "request_id": action["request_id"],
        "action_id": format!("{}:1", action["request_id"].as_str().unwrap()),
        "event": "fs_decision", "action": "write_file", "operation": "none",
        "resource_dev": read_grant["resource_dev"], "resource_ino": read_grant["resource_ino"],
        "decision": "deny", "reason": DENY_WRITE});
    let log = rig.log();
    let id = agent_id(&records);
    // Round 4, P2-R4-1: the end is final. After it, neither a replay of the same request,
    // outcome and parsed proposal, nor another turn's request, outcome and parsed write
    // proposal, makes a write denial eligible again under this session id (U on a P log).
    let turn_lines: Vec<String> = lines_of(&log)
        .into_iter()
        .filter(|line| {
            let record: serde_json::Value = serde_json::from_str(line).unwrap();
            matches!(
                record["event"].as_str(),
                Some("decision" | "outcome" | "agent_action")
            )
        })
        .collect();
    assert_eq!(turn_lines.len(), 3);
    let late = late.to_string();
    let replayed = [turn_lines.clone(), vec![late.clone()]].concat();
    let next_turn: Vec<String> = replayed
        .iter()
        .map(|line| moved_to_turn(line, &id, 2))
        .collect();
    let after_end: Vec<(&str, String)> = vec![
        (
            "a write denial after the end",
            format!("{log}{}", joined(&[late])),
        ),
        (
            "the same request, outcome, parsed proposal and denial after the end",
            format!("{log}{}", joined(&replayed)),
        ),
        (
            "another turn's request, outcome, parsed write proposal and denial after the end",
            format!("{log}{}", joined(&next_turn)),
        ),
    ];
    let accepted: Vec<String> = after_end
        .iter()
        .filter_map(|(what, altered)| {
            let seen = startup_chain(altered, &id);
            (!matches!(seen, Err(ChainError::Contradictory(_))))
                .then(|| format!("{what}: {seen:?}"))
        })
        .collect();
    assert!(accepted.is_empty(), "not contradictory: {accepted:#?}");
    drop(writable);
    assert_eq!(snapshot(&target), before);
}

/// The session deadline for the deadline-before-policy control: long enough for the grants and
/// the one request on loopback, short enough that the slow flush below outlasts it.
const SHORT_SESSION: Duration = Duration::from_millis(1500);
/// How long the step line's flush takes once the write proposal's step line is in the output.
/// Longer than `SHORT_SESSION`, shorter than the output limit given to the session.
const SLOW_FLUSH: Duration = Duration::from_secs(3);

/// An in-memory output whose flush, once the step line for the write proposal has been
/// written, takes `SLOW_FLUSH` (a Tokio timer, nothing spinning). Every other flush is
/// immediate.
#[derive(Default)]
struct SlowFlush {
    shown: SharedOut,
    delay: Option<Pin<Box<tokio::time::Sleep>>>,
}

impl tokio::io::AsyncWrite for SlowFlush {
    fn poll_write(
        mut self: Pin<&mut Self>,
        context: &mut Context<'_>,
        bytes: &[u8],
    ) -> Poll<io::Result<usize>> {
        Pin::new(&mut self.shown).poll_write(context, bytes)
    }
    fn poll_flush(mut self: Pin<&mut Self>, context: &mut Context<'_>) -> Poll<io::Result<()>> {
        if !self.shown.text().contains("step 1: write_file requested") {
            return Poll::Ready(Ok(()));
        }
        let delay = self
            .delay
            .get_or_insert_with(|| Box::pin(tokio::time::sleep(SLOW_FLUSH)));
        delay.as_mut().poll(context).map(Ok)
    }
    fn poll_shutdown(self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<io::Result<()>> {
        Poll::Ready(Ok(()))
    }
}

#[tokio::test]
async fn the_deadline_after_a_write_proposal_is_parsed_stops_before_any_decision() {
    // Category P (Round 1 remediation, section 7; the reviewer's independent observation, kept
    // as a regression control). The write proposal is parsed and its `agent_action` confirmed;
    // its step line is written, and that line's flush outlasts the session deadline, so the
    // display gives up at the deadline (`display_limit`). The last stop check before policy
    // then finds the deadline passed: the session ends timed out, with no filesystem decision
    // or outcome, one request, and the target unchanged. No Ctrl-C.
    let server = serve_script(vec![write("notes.txt"), finish()]).await;
    let rig = rig("write-deadline", &server.addr.to_string());
    rig.write("notes.txt", b"kept");
    let target = rig.ws.join("notes.txt");
    let before = snapshot(&target);
    let workspace = rig.workspace();
    let file = rig.admit_file(&workspace, "notes.txt");
    let writable = workspace.admit_write_file(&file).unwrap();
    let mut out = SlowFlush::default();
    let shown = out.shown.clone();
    let limits = AgentLimits {
        session_timeout: SHORT_SESSION,
        output_timeout: SLOW_FLUSH * 2,
        ..AgentLimits::DEFAULT
    };
    let mut audit = AuditLog::open(&rig.audit_path).unwrap();
    let grant = rig.grant();
    let mut recording = WriteGrantRecording::NotAttempted;
    let report = within(
        LIMIT,
        run_agent_with_write_grant(
            &rig.config,
            &mut audit,
            "m",
            TASK,
            &FAST,
            &Dial::Network,
            &limits,
            &workspace,
            false,
            &file,
            &writable,
            &grant,
            &mut recording,
            &mut out,
            std::future::pending::<()>(),
        ),
    )
    .await
    .unwrap();
    assert_eq!(report.end, AgentEnd::SessionTimedOut);
    assert_eq!(recording, WriteGrantRecording::Confirmed);
    assert!(shown.text().contains("step 1: write_file requested"));
    let records = rig.records();
    assert_eq!(
        events(&records),
        [
            "fs_grant",
            "fs_grant",
            "disclosure_grant",
            "decision",
            "outcome",
            "agent_action",
            "agent_end"
        ]
    );
    assert_eq!(of_kind(&records, "agent_action")[0]["action"], "write_file");
    assert_eq!(of_kind(&records, "agent_end")[0]["end"], "timed_out");
    assert!(of_kind(&records, "fs_decision").is_empty());
    assert!(of_kind(&records, "fs_outcome").is_empty());
    assert_eq!(server.requests().len(), 1);
    assert!(matches!(
        startup_chain(&rig.log(), &agent_id(&records)),
        Ok(StartupChain::Valid { write: true, .. })
    ));
    drop(writable);
    assert_eq!(snapshot(&target), before);
}

// ---- Write admission (C11, D10) ----

#[tokio::test]
async fn write_admission_refuses_what_the_write_rule_refuses_and_changes_nothing() {
    // Category P at the library boundary. Each refusal leaves the file's bytes, length,
    // modification time and permission bits unchanged; the same file is still admitted for
    // reading alone (the write rule applies only to write sessions). An owner other than the
    // user cannot be made without root: that case is a unit test (`write_access_of`, U).
    let rig = rig("write-admit", "127.0.0.1:9");
    let cases: [(&str, u32, WriteAdmitError); 7] = [
        (
            "group-writable.txt",
            0o664,
            WriteAdmitError::WritableByOthers,
        ),
        (
            "other-writable.txt",
            0o646,
            WriteAdmitError::WritableByOthers,
        ),
        ("setuid.txt", 0o4644, WriteAdmitError::SetId),
        ("setgid.txt", 0o2644, WriteAdmitError::SetId),
        ("read-only.txt", 0o444, WriteAdmitError::NotWritable),
        ("owner-read-only.txt", 0o400, WriteAdmitError::NotWritable),
        (
            "no-write-bit-for-anyone.txt",
            0o404,
            WriteAdmitError::NotWritable,
        ),
    ];
    for (name, mode, _) in &cases {
        rig.write(name, b"original");
        rig.chmod(name, *mode);
    }
    rig.write(".git/config", b"[core]");
    rig.write(".GIT-like/.Git/HEAD", b"ref");
    rig.write("ok.txt", b"original");
    let workspace = rig.workspace();
    for (name, _, expected) in cases {
        let target = rig.ws.join(name);
        let before = snapshot(&target);
        let file = rig.admit_file(&workspace, name);
        assert_eq!(
            workspace.admit_write_file(&file).err(),
            Some(expected),
            "{name}"
        );
        drop(file);
        assert_eq!(snapshot(&target), before, "{name}");
    }
    for git in [".git/config", ".GIT-like/.Git/HEAD"] {
        let file = rig.admit_file(&workspace, git);
        assert_eq!(
            workspace.admit_write_file(&file).err(),
            Some(WriteAdmitError::GitPath),
            "{git}"
        );
    }
    // The control: an ordinary file is admitted for writing, and stays unchanged.
    let target = rig.ws.join("ok.txt");
    let before = snapshot(&target);
    let file = rig.admit_file(&workspace, "ok.txt");
    let writable = workspace.admit_write_file(&file).unwrap();
    drop(writable);
    drop(file);
    assert_eq!(snapshot(&target), before);
    // A file admitted in another workspace is refused.
    let other_ws = rig.dir.join("ws2");
    std::fs::create_dir(&other_ws).unwrap();
    std::fs::write(other_ws.join("ok.txt"), b"other").unwrap();
    let other = admit_with_home(&other_ws, &rig.home, &rig.config_path, &rig.audit_path).unwrap();
    let elsewhere = rig.admit_file(&other, "ok.txt");
    assert_eq!(
        workspace.admit_write_file(&elsewhere).err(),
        Some(WriteAdmitError::NotInWorkspace)
    );
    // Admission wrote no record.
    assert_eq!(rig.log(), "");
}

#[tokio::test]
async fn write_admission_refuses_a_file_replaced_after_the_read_admission() {
    // Category P: the same name, but a new file since it was admitted for reading. Round 1,
    // P2-5 (deferred proof 6): an ordinary replacement alone cannot show that the check *before*
    // the open is there (the check after the open would refuse it too). The two replacements
    // below can: one the write rule refuses (group-writable) and one the write-only open
    // refuses (read-only). The identity check runs before both, so each is refused as
    // `Changed`; without it the first would be `WritableByOthers` and the second `NotWritable`
    // (an inference from the order of the checks: no mutation was run).
    let rig = rig("write-replaced", "127.0.0.1:9");
    let target = rig.ws.join("notes.txt");
    let workspace = rig.workspace();
    for (mode, without_the_early_check) in [
        (0o644, "Changed (the later check)"),
        (0o664, "WritableByOthers"),
        (0o444, "NotWritable"),
    ] {
        rig.write("notes.txt", b"first");
        let file = rig.admit_file(&workspace, "notes.txt");
        std::fs::rename(&target, rig.ws.join("old.txt")).unwrap();
        std::fs::write(&target, b"second").unwrap();
        rig.chmod("notes.txt", mode);
        assert_eq!(
            workspace.admit_write_file(&file).err(),
            Some(WriteAdmitError::Changed),
            "replacement {mode:o} (would otherwise be {without_the_early_check})"
        );
        assert_eq!(std::fs::read(&target).unwrap(), b"second");
        std::fs::remove_file(&target).unwrap();
        std::fs::remove_file(rig.ws.join("old.txt")).unwrap();
    }
}

#[tokio::test]
async fn write_admission_refuses_when_a_protected_path_is_moved_or_removed_after_the_read_admission()
 {
    // Category P at the library boundary (Round 1, P2-5; C13). Between the read admission and
    // the write admission, each protected lookup path is (a) removed and (b) made to lead to the
    // target (a symbolic link at that path, which the current-path check follows). Removal is
    // refused as unverifiable; the link is refused as protected. Each change is undone before
    // the next, and the target never changes.
    let rig = rig("write-protected-paths", "127.0.0.1:9");
    rig.write("notes.txt", b"guarded");
    let target = rig.ws.join("notes.txt");
    let before = snapshot(&target);
    let workspace = rig.workspace();
    for (what, path) in [
        ("the config file", rig.config_path.clone()),
        ("the audit log", rig.audit_path.clone()),
    ] {
        let aside = rig.dir.join("aside");
        // (a) Removed (moved aside).
        let file = rig.admit_file(&workspace, "notes.txt");
        std::fs::rename(&path, &aside).unwrap();
        let removed = workspace.admit_write_file(&file).err();
        std::fs::rename(&aside, &path).unwrap();
        assert!(
            matches!(
                removed,
                Some(WriteAdmitError::Unverifiable(
                    "look at the config file and audit log",
                    _
                ))
            ),
            "{what} removed: {removed:?}"
        );
        // (b) Its path made to lead to the target.
        let file = rig.admit_file(&workspace, "notes.txt");
        std::fs::rename(&path, &aside).unwrap();
        std::os::unix::fs::symlink(&target, &path).unwrap();
        let redirected = workspace.admit_write_file(&file).err();
        std::fs::remove_file(&path).unwrap();
        std::fs::rename(&aside, &path).unwrap();
        assert_eq!(
            redirected,
            Some(WriteAdmitError::Protected),
            "{what} leading to the target"
        );
    }
    // The control: with both paths back, the same file is admitted for writing.
    let file = rig.admit_file(&workspace, "notes.txt");
    assert!(workspace.admit_write_file(&file).is_ok());
    drop(file);
    assert_eq!(snapshot(&target), before);
}

/// How long one `/usr/bin/chflags` may take before it is killed (Round 2, P2-R2-4). It is
/// followed, if it runs out, by `BoundedChild::clean_up` (at most `CLEANUP_LIMIT`), so a
/// stalled child can delay the test by at most both limits, never indefinitely.
#[cfg(target_os = "macos")]
const CHFLAGS_LIMIT: Duration = Duration::from_secs(5);

/// Runs `/usr/bin/chflags <flag> <path>` with no terminal input or output, and waits for it
/// under `CHFLAGS_LIMIT`; if it is still running then, it is killed and reaped under
/// `CLEANUP_LIMIT` (`BoundedChild`). Synchronous (short sleeps between polls), so the drop guard
/// can use it while a failing test unwinds. `Ok` only if it exited successfully.
#[cfg(target_os = "macos")]
fn chflags(flag: &str, path: &std::path::Path) -> Result<(), String> {
    let started = Command::new("/usr/bin/chflags")
        .arg(flag)
        .arg(path)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|error| format!("chflags {flag} could not start: {:?}", error.kind()))?;
    let mut child = BoundedChild(Some(started));
    let deadline = Instant::now() + CHFLAGS_LIMIT;
    loop {
        let Some(running) = child.0.as_mut() else {
            return Err(format!("chflags {flag}: no child to wait for"));
        };
        match running.try_wait() {
            Ok(Some(status)) => {
                child.0 = None;
                return if status.success() {
                    Ok(())
                } else {
                    Err(format!("chflags {flag} failed ({status})"))
                };
            }
            Ok(None) if Instant::now() < deadline => {
                std::thread::sleep(Duration::from_millis(5));
            }
            Ok(None) => {
                return Err(format!(
                    "chflags {flag} did not finish within {CHFLAGS_LIMIT:?}; its cleanup: {}",
                    child.clean_up()
                ));
            }
            Err(error) => {
                return Err(format!(
                    "chflags {flag}: its status was unreadable ({:?}); its cleanup: {}",
                    error.kind(),
                    child.clean_up()
                ));
            }
        }
    }
}

/// Whether `path` has the user-immutable flag (`UF_IMMUTABLE`, `0x2` in macOS's
/// `<sys/stat.h>`), read from its own metadata (`st_flags`), not from a program's output.
#[cfg(target_os = "macos")]
fn user_immutable(path: &std::path::Path) -> Result<bool, String> {
    use std::os::macos::fs::MetadataExt;
    const UF_IMMUTABLE: u32 = 0x2;
    std::fs::symlink_metadata(path)
        .map(|metadata| metadata.st_flags() & UF_IMMUTABLE != 0)
        .map_err(|error| format!("its flags could not be read: {:?}", error.kind()))
}

/// The user-immutable flag on one synthetic file (Round 2, P2-R2-4). `clear` is the ordinary
/// path: a bounded `chflags nouchg`, then a check of the file's own flags that it is gone. If a
/// failing test unwinds before that, the drop makes one bounded attempt; if that fails too,
/// nothing more is done (no broader cleanup, no privilege): the file and its folder are kept,
/// and the test's output names the file.
#[cfg(target_os = "macos")]
struct Immutable {
    path: PathBuf,
    cleared: bool,
}

#[cfg(target_os = "macos")]
impl Immutable {
    fn clear(&mut self) -> Result<(), String> {
        chflags("nouchg", &self.path)?;
        if user_immutable(&self.path)? {
            return Err("the flag is still set after chflags nouchg".to_owned());
        }
        self.cleared = true;
        Ok(())
    }
}

#[cfg(target_os = "macos")]
impl Drop for Immutable {
    fn drop(&mut self) {
        if self.cleared {
            return;
        }
        if let Err(problem) = self.clear() {
            println!(
                "FIXTURE KEPT: {} may still have the user-immutable flag ({problem}); it and its folder were left in place",
                self.path.display()
            );
        }
    }
}

#[cfg(target_os = "macos")]
#[tokio::test]
async fn write_admission_refuses_a_user_immutable_file() {
    // Category P at the library boundary (Round 1, P2-5; C13), on macOS: a disposable file
    // with the user-immutable flag (`chflags uchg`, which the file's owner may set and clear; no
    // privilege is used). Its mode bits pass the write rule, but the write-only open itself is
    // refused, so admission says it cannot be opened for writing. The file stays as it was.
    // Round 2, P2-R2-4: both `chflags` runs are bounded (`chflags`), the flag is read back from
    // the file's own metadata when set and when cleared, and the test passes only if the
    // ordinary cleanup succeeded. Without `/usr/bin/chflags` this says so and checks nothing.
    let rig = rig("write-immutable", "127.0.0.1:9");
    rig.write("locked.txt", b"locked");
    let target = rig.ws.join("locked.txt");
    if !std::path::Path::new("/usr/bin/chflags").exists() {
        println!("no /usr/bin/chflags: the user-immutable case is not supported here");
        return;
    }
    let before = snapshot(&target);
    assert_eq!(user_immutable(&target), Ok(false));
    // The guard first, so even a run that set the flag and then failed is cleaned up.
    let mut guard = Immutable {
        path: target.clone(),
        cleared: false,
    };
    chflags("uchg", &target).unwrap();
    assert_eq!(user_immutable(&target), Ok(true), "the flag was set");
    let workspace = rig.workspace();
    let file = rig.admit_file(&workspace, "locked.txt");
    assert_eq!(
        workspace.admit_write_file(&file).err(),
        Some(WriteAdmitError::NotWritable)
    );
    drop(file);
    // The ordinary cleanup must succeed for the test to pass.
    guard.clear().unwrap();
    assert_eq!(user_immutable(&target), Ok(false), "the flag was cleared");
    assert_eq!(snapshot(&target), before);
}

// ---- Which read admission a write handle came from (Round 1, P2-1) ----

/// One session through the public write-grant entry point, with a dial recorder (no socket is
/// ever opened). Returns the error, if any, the dial attempts and what was shown.
async fn paired(
    rig: &Rig,
    workspace: &Workspace,
    file: &AdmittedFile,
    writable: &WritableFile,
) -> (Option<AgentError>, usize, String) {
    let mut audit = AuditLog::open(&rig.audit_path).unwrap();
    let grant = rig.grant();
    let dial = Dial::recorder();
    let out = SharedOut::default();
    let mut sink = out.clone();
    let mut recording = WriteGrantRecording::NotAttempted;
    let result = within(
        LIMIT,
        run_agent_with_write_grant(
            &rig.config,
            &mut audit,
            "m",
            TASK,
            &FAST,
            &dial,
            &AgentLimits::DEFAULT,
            workspace,
            false,
            file,
            writable,
            &grant,
            &mut recording,
            &mut sink,
            std::future::pending::<()>(),
        ),
    )
    .await;
    // A refused pairing never reaches the write grant's record (Round 2, P2-R2-3); a valid one
    // confirms it.
    let expected = if result.is_err() {
        WriteGrantRecording::NotAttempted
    } else {
        WriteGrantRecording::Confirmed
    };
    assert_eq!(recording, expected);
    (result.err(), dial.attempts().len(), out.text())
}

/// `path` with a redundant `./` before its last part: the same directory entry, spelled
/// differently.
fn dotted(path: &std::path::Path) -> PathBuf {
    path.parent()
        .unwrap()
        .join(".")
        .join(path.file_name().unwrap())
}

#[tokio::test]
async fn a_write_handle_is_accepted_only_with_the_read_admission_it_came_from() {
    // Category P at the public library boundary (the program itself always pairs them
    // correctly). Each write handle below names the same inode in the same workspace as the
    // read admission it is offered with; only the handle made from that very read admission is
    // accepted. Every refused pairing records nothing, attempts no dial and shows nothing. The
    // failures are collected, so a run against a weaker binding reports every case at once.
    let rig = rig("write-provenance", "127.0.0.1:9");
    rig.write("notes.txt", b"provenance");
    std::fs::create_dir(rig.ws.join(".git")).unwrap();
    let workspace = rig.workspace();
    let original = rig.admit_file(&workspace, "notes.txt");
    let original_writable = workspace.admit_write_file(&original).unwrap();
    let mut failures: Vec<String> = Vec::new();

    // The control: the handle made from this read admission is accepted, the write grant is
    // recorded, and the session goes on to its one (recorded and refused) dial.
    let (error, dials, _) = paired(&rig, &workspace, &original, &original_writable).await;
    let capabilities: Vec<String> = of_kind(&rig.records(), "fs_grant")
        .iter()
        .map(|grant| grant["capability"].as_str().unwrap().to_owned())
        .collect();
    assert!(error.is_none(), "the originating pairing: {error:?}");
    assert_eq!(dials, 1, "the originating pairing dials once");
    assert_eq!(capabilities, ["read_file", "write_file"]);

    let refused = |what: &str, result: (Option<AgentError>, usize, String), log: &str| {
        let (error, dials, out) = result;
        let mut found = Vec::new();
        if !matches!(error, Some(AgentError::WriteGrantNotBound)) {
            found.push(format!(
                "{what}: expected WriteGrantNotBound, got {error:?}"
            ));
        }
        if dials != 0 {
            found.push(format!("{what}: {dials} dial attempt(s)"));
        }
        if !out.is_empty() {
            found.push(format!("{what}: something was shown"));
        }
        if rig.log() != log {
            found.push(format!("{what}: something was recorded"));
        }
        found
    };

    // 1. The same path, admitted twice: two read admissions of the same inode, each with its
    //    own write handle. Neither handle goes with the other admission.
    let second = rig.admit_file(&workspace, "notes.txt");
    let second_writable = workspace.admit_write_file(&second).unwrap();
    assert_eq!(second.id(), original.id());
    assert_eq!(second_writable.id(), original_writable.id());
    let log = rig.log();
    let result = paired(&rig, &workspace, &original, &second_writable).await;
    failures.extend(refused("a second admission's handle", result, &log));
    let result = paired(&rig, &workspace, &second, &original_writable).await;
    failures.extend(refused(
        "the first handle with a second admission",
        result,
        &log,
    ));

    // 2. Another spelling of the path. On a case-insensitive volume (the macOS default)
    //    `NOTES.TXT` names the same inode; on a case-sensitive one it does not exist, and this
    //    case does not arise (said, not skipped silently).
    match workspace.admit_file(
        &GrantedPath::parse("NOTES.TXT").unwrap(),
        &ProtectedResources::of(&rig.config, &AuditLog::open(&rig.audit_path).unwrap()).unwrap(),
    ) {
        Ok(upper) => {
            assert_eq!(
                upper.id(),
                original.id(),
                "the same inode under another case"
            );
            let upper_writable = workspace.admit_write_file(&upper).unwrap();
            let result = paired(&rig, &workspace, &original, &upper_writable).await;
            failures.extend(refused("the NOTES.TXT handle with notes.txt", result, &log));
            let result = paired(&rig, &workspace, &upper, &original_writable).await;
            failures.extend(refused("the notes.txt handle with NOTES.TXT", result, &log));
        }
        Err(FileAdmitError::Missing) => {
            println!("case-sensitive volume: NOTES.TXT is another (missing) name; case 2 n/a");
        }
        Err(other) => panic!("NOTES.TXT: {other:?}"),
    }

    // 3. Other spellings of the protected resources' lookup paths (a redundant `./`): a read
    //    admission made with them is refused on its own (ProtectionNotBound), and its write
    //    handle is not accepted with the original admission either.
    let dotted_config = Config::load(&dotted(&rig.config_path)).unwrap();
    let dotted_audit = AuditLog::open(&dotted(&rig.audit_path)).unwrap();
    for (what, binding) in [
        (
            "the config spelled with ./",
            ProtectedResources::of(&dotted_config, &AuditLog::open(&rig.audit_path).unwrap())
                .unwrap(),
        ),
        (
            "the audit log spelled with ./",
            ProtectedResources::of(&rig.config, &dotted_audit).unwrap(),
        ),
    ] {
        let other = workspace
            .admit_file(&GrantedPath::parse("notes.txt").unwrap(), &binding)
            .unwrap();
        let other_writable = workspace.admit_write_file(&other).unwrap();
        let (error, dials, out) = paired(&rig, &workspace, &other, &other_writable).await;
        assert!(
            matches!(error, Some(AgentError::ProtectionNotBound)),
            "{what}, paired with its own admission: {error:?}"
        );
        assert_eq!((dials, out.as_str()), (0, ""), "{what}");
        let result = paired(&rig, &workspace, &original, &other_writable).await;
        failures.extend(refused(&format!("{what}: its handle"), result, &log));
    }
    drop(dotted_audit);

    // 4. The file moved into `.git` after its handle was admitted (a controlled rename, nothing
    //    running alongside). A fresh write admission there is refused (GitPath); the handle
    //    admitted before the move is not accepted with the new read admission either.
    std::fs::rename(rig.ws.join("notes.txt"), rig.ws.join(".git/notes.txt")).unwrap();
    let moved = rig.admit_file(&workspace, ".git/notes.txt");
    assert_eq!(moved.id(), original.id());
    assert_eq!(
        workspace.admit_write_file(&moved).err(),
        Some(WriteAdmitError::GitPath)
    );
    let result = paired(&rig, &workspace, &moved, &original_writable).await;
    failures.extend(refused(
        "an earlier handle with a .git admission",
        result,
        &log,
    ));

    assert!(failures.is_empty(), "{}", failures.join("\n"));
    assert_eq!(
        std::fs::read(rig.ws.join(".git/notes.txt")).unwrap(),
        b"provenance"
    );
}

#[tokio::test]
async fn the_recording_state_describes_only_this_call_whatever_was_passed_in() {
    // Round 3, P2-R3-2. Category P at the public library boundary: each call below starts with
    // a recording state left over from an earlier call (`Confirmed` or `Unconfirmed`), and
    // ends before its own write grant is attempted. The state it returns must say
    // `NotAttempted`, whatever was passed in. A refused pairing records nothing; a stop before
    // the grants records only its end; neither attempts a dial.
    let rig = rig("write-stale-state", "127.0.0.1:9");
    rig.write("notes.txt", b"stale");
    let workspace = rig.workspace();
    let file = rig.admit_file(&workspace, "notes.txt");
    let writable = workspace.admit_write_file(&file).unwrap();
    // A second read admission of the same file: the handle above was not made from it.
    let other = rig.admit_file(&workspace, "notes.txt");
    let grant = rig.grant();
    let no_time = AgentLimits {
        session_timeout: Duration::ZERO,
        ..AgentLimits::DEFAULT
    };
    for incoming in [
        WriteGrantRecording::Confirmed,
        WriteGrantRecording::Unconfirmed,
    ] {
        for (what, refused) in [("an incompatible pairing", true), ("no time left", false)] {
            let before = rig.log();
            let mut audit = AuditLog::open(&rig.audit_path).unwrap();
            let dial = Dial::recorder();
            let mut out = SharedOut::default();
            let mut recording = incoming;
            let result = within(
                LIMIT,
                run_agent_with_write_grant(
                    &rig.config,
                    &mut audit,
                    "m",
                    TASK,
                    &FAST,
                    &dial,
                    if refused {
                        &AgentLimits::DEFAULT
                    } else {
                        &no_time
                    },
                    &workspace,
                    false,
                    if refused { &other } else { &file },
                    &writable,
                    &grant,
                    &mut recording,
                    &mut out,
                    std::future::pending::<()>(),
                ),
            )
            .await;
            let label = format!("{what}, passed in as {incoming:?}");
            assert_eq!(recording, WriteGrantRecording::NotAttempted, "{label}");
            assert_eq!(dial.attempts().len(), 0, "{label}");
            let added: Vec<serde_json::Value> = rig.log()[before.len()..]
                .lines()
                .map(|line| serde_json::from_str(line).unwrap())
                .collect();
            if refused {
                assert!(
                    matches!(result, Err(AgentError::WriteGrantNotBound)),
                    "{label}: {result:?}"
                );
                assert!(added.is_empty(), "{label}: {added:?}");
            } else {
                assert!(
                    matches!(&result, Ok(report) if report.end == AgentEnd::SessionTimedOut),
                    "{label}: {result:?}"
                );
                assert_eq!(events(&added), ["agent_end"], "{label}");
            }
        }
    }
}

// ---- The startup grant-chain checker (D2.1) ----

/// The audit log text of a real session with all four grants: listing, read, write, disclosure.
async fn real_chain_log() -> (String, String) {
    let server = serve_script(vec![finish()]).await;
    let rig = rig("write-chain", &server.addr.to_string());
    rig.write("notes.txt", b"chain");
    let workspace = rig.workspace();
    let file = rig.admit_file(&workspace, "notes.txt");
    let writable = workspace.admit_write_file(&file).unwrap();
    let mut out = SharedOut::default();
    let (result, recording) = with_write_grant(
        &rig,
        &workspace,
        true,
        &file,
        &writable,
        &mut out,
        std::future::pending::<()>(),
    )
    .await;
    result.unwrap();
    // Round 2: the shared four-grant fixture establishes its own grants, so no test built on it
    // depends on an assumption: the write grant was recorded and confirmed, and the grants are
    // the listing, read and write grants, in that order.
    assert_eq!(recording, WriteGrantRecording::Confirmed);
    let records = rig.records();
    let capabilities: Vec<&str> = of_kind(&records, "fs_grant")
        .iter()
        .map(|grant| grant["capability"].as_str().unwrap())
        .collect();
    assert_eq!(capabilities, ["list_root", "read_file", "write_file"]);
    let log = rig.log();
    let id = agent_id(&records);
    (log, id)
}

/// A real session with a write grant whose first action is a write proposal and whose second is
/// `finish` (Round 2, P2-R2-1): the production denial of a genuine write proposal. Lines 0-3
/// are the grants; 4-6 the first request's decision, outcome and parsed `write_file` action;
/// 7 the write denial; 8-10 the second request's decision, outcome and parsed `finish`; 11 the
/// end.
async fn real_write_log() -> (String, String) {
    let server = serve_script(vec![write("notes.txt"), finish()]).await;
    let rig = rig("write-denial-chain", &server.addr.to_string());
    rig.write("notes.txt", b"chain");
    let workspace = rig.workspace();
    let file = rig.admit_file(&workspace, "notes.txt");
    let writable = workspace.admit_write_file(&file).unwrap();
    let mut out = SharedOut::default();
    let (result, recording) = with_write_grant(
        &rig,
        &workspace,
        true,
        &file,
        &writable,
        &mut out,
        std::future::pending::<()>(),
    )
    .await;
    result.unwrap();
    assert_eq!(recording, WriteGrantRecording::Confirmed);
    assert_eq!(every_write_denied(&rig.records()), 1);
    let log = rig.log();
    let id = agent_id(&rig.records());
    (log, id)
}

fn lines_of(log: &str) -> Vec<String> {
    log.lines().map(str::to_owned).collect()
}

fn joined(lines: &[String]) -> String {
    lines.iter().map(|line| format!("{line}\n")).collect()
}

#[tokio::test]
async fn the_startup_checker_classifies_prefixes_as_the_addendum_says() {
    // Category U for the classifications (the checker only, Round 2, P3-R2-1): the log is a
    // production log (P), but the prefixes are cut from it. Lines 0-3 of the real log are the
    // listing, read, write and disclosure grants; line 4 is the first request's decision.
    let (log, id) = real_chain_log().await;
    let lines = lines_of(&log);
    let event_at = |at: usize| -> String {
        serde_json::from_str::<serde_json::Value>(&lines[at]).unwrap()["event"]
            .as_str()
            .unwrap()
            .to_owned()
    };
    assert_eq!(
        (0..5).map(event_at).collect::<Vec<_>>(),
        [
            "fs_grant",
            "fs_grant",
            "fs_grant",
            "disclosure_grant",
            "decision"
        ]
    );
    let end = lines
        .iter()
        .find(|line| line.contains("\"event\":\"agent_end\""))
        .unwrap()
        .clone();
    let chain = |picked: &[String]| startup_chain(&joined(picked), &id);
    // The complete, correlated chain: valid.
    assert_eq!(
        chain(&lines),
        Ok(StartupChain::Valid {
            listing: true,
            read: true,
            write: true,
            disclosure: true
        })
    );
    // Read grant -> write grant -> end of records: consistent, incomplete (the write grant still
    // awaits its disclosure grant), with the grants seen kept.
    assert_eq!(
        chain(&lines[1..3]),
        Ok(StartupChain::Incomplete {
            listing: false,
            read: true,
            write: true,
            disclosure: false
        })
    );
    assert_eq!(
        chain(&lines[..3]),
        Ok(StartupChain::Incomplete {
            listing: true,
            read: true,
            write: true,
            disclosure: false
        })
    );
    // Round 1, P2-3: the complete, correlated chain, then end of records: valid evidence of the
    // grants, an incomplete session, and not the same answer as the unfinished prefix above.
    assert_eq!(
        chain(&lines[..4]),
        Ok(StartupChain::GrantsComplete {
            listing: true,
            read: true,
            write: true,
            disclosure: true
        })
    );
    assert_eq!(
        chain(&lines[1..4]),
        Ok(StartupChain::GrantsComplete {
            listing: false,
            read: true,
            write: true,
            disclosure: true
        })
    );
    // Read grant -> write grant -> request: contradictory.
    assert!(matches!(
        chain(&[lines[1].clone(), lines[2].clone(), lines[4].clone()]),
        Err(ChainError::Contradictory(_))
    ));
    // Read grant -> write grant -> ordinary agent_end: contradictory.
    assert!(matches!(
        chain(&[lines[1].clone(), lines[2].clone(), end.clone()]),
        Err(ChainError::Contradictory(_))
    ));
    // A write grant without a read grant before it: contradictory (even at the end of records).
    assert!(matches!(
        chain(&[lines[2].clone()]),
        Err(ChainError::Contradictory(_))
    ));
    assert!(matches!(
        chain(&[lines[0].clone(), lines[2].clone()]),
        Err(ChainError::Contradictory(_))
    ));
    // Read grant -> write grant -> an incomplete JSON line: malformed.
    let partial = format!(
        "{}\n{}\n{}",
        lines[1],
        lines[2],
        &lines[3][..lines[3].len() / 2]
    );
    assert!(matches!(
        startup_chain(&partial, &id),
        Err(ChainError::Malformed(_))
    ));
    // A complete last line without its newline is not yet a complete record either.
    let unterminated = format!("{}\n{}", lines[1], lines[2]);
    assert!(matches!(
        startup_chain(&unterminated, &id),
        Err(ChainError::Malformed(_))
    ));
}

#[tokio::test]
async fn the_startup_checker_refuses_what_the_writer_never_writes() {
    // Category U (the checker only, Round 2, P3-R2-1): the records are altered copies of a
    // production log. Duplicate, reordered, mismatched, orphaned and premature grants, and
    // invented write allows or outcomes, are each contradictory.
    let (log, id) = real_chain_log().await;
    let lines = lines_of(&log);
    let chain = |picked: Vec<String>| startup_chain(&joined(&picked), &id);
    let contradictory = |picked: Vec<String>, what: &str| {
        assert!(
            matches!(chain(picked), Err(ChainError::Contradictory(_))),
            "{what}"
        );
    };
    let with = |at: usize, line: String| {
        let mut changed = lines.clone();
        changed.insert(at, line);
        changed
    };
    let swapped = |a: usize, b: usize| {
        let mut changed = lines.clone();
        changed.swap(a, b);
        changed
    };
    let edited = |at: usize, edit: &dyn Fn(&mut serde_json::Value)| {
        let mut changed = lines.clone();
        let mut record: serde_json::Value = serde_json::from_str(&changed[at]).unwrap();
        edit(&mut record);
        changed[at] = record.to_string();
        changed
    };
    contradictory(with(3, lines[2].clone()), "a duplicate write grant");
    contradictory(with(2, lines[1].clone()), "a duplicate read grant");
    contradictory(with(4, lines[3].clone()), "a duplicate disclosure grant");
    contradictory(swapped(1, 2), "the write grant before the read grant");
    contradictory(swapped(2, 3), "the disclosure grant before the write grant");
    contradictory(swapped(0, 1), "the listing grant after the read grant");
    contradictory(
        swapped(3, 4),
        "a request before the disclosure grant (premature)",
    );
    contradictory(
        [&lines[..3], &lines[4..]].concat(),
        "a write grant orphaned by a missing disclosure grant",
    );
    contradictory(with(5, lines[2].clone()), "a grant after the first request");
    contradictory(
        edited(2, &|record| record["file_ino"] = serde_json::json!(1)),
        "a write grant for another file",
    );
    contradictory(
        edited(2, &|record| record["resource_ino"] = serde_json::json!(1)),
        "a write grant in another workspace",
    );
    contradictory(
        edited(3, &|record| record["file_ino"] = serde_json::json!(1)),
        "a disclosure grant for another file",
    );
    let base: serde_json::Value = serde_json::from_str(&lines[4]).unwrap();
    let granted: serde_json::Value = serde_json::from_str(&lines[1]).unwrap();
    let invented = |fields: serde_json::Value| {
        let mut record = serde_json::json!({
            "ts": base["ts"], "agent_id": id, "turn": 1, "request_id": format!("{id}-1"),
            "action_id": format!("{id}-1:1"), "resource_dev": granted["resource_dev"],
            "resource_ino": granted["resource_ino"],
        });
        for (key, value) in fields.as_object().unwrap() {
            record[key] = value.clone();
        }
        record.to_string()
    };
    contradictory(
        with(
            5,
            invented(
                serde_json::json!({"event": "fs_decision", "action": "write_file",
                "operation": "write_file", "decision": "allow", "reason": ""}),
            ),
        ),
        "an invented write allow",
    );
    contradictory(
        with(
            5,
            invented(
                serde_json::json!({"event": "fs_decision", "action": "write_file",
                "operation": "none", "decision": "allow", "reason": DENY_WRITE}),
            ),
        ),
        "a write decision that is not a denial",
    );
    contradictory(
        with(
            5,
            invented(
                serde_json::json!({"event": "fs_outcome", "operation": "write_file",
                "outcome": "modified", "reason": "", "entries": 0, "name_bytes": 0}),
            ),
        ),
        "an invented write outcome",
    );
    // Round 2, P2-R2-1: a denial invented after a `finish` request, with no write proposal
    // parsed before it, is not a denial the writer could make (it was this test's positive
    // control before). The production denial of a real write proposal is the positive control
    // in `the_startup_checker_ties_each_write_denial_to_its_parsed_write_proposal`.
    contradictory(
        with(
            5,
            invented(
                serde_json::json!({"event": "fs_decision", "action": "write_file",
                "operation": "none", "decision": "deny", "reason": DENY_WRITE}),
            ),
        ),
        "a denial with no parsed write proposal before it",
    );
    // The unchanged log, with exactly its grants.
    assert_eq!(
        chain(lines.clone()),
        Ok(StartupChain::Valid {
            listing: true,
            read: true,
            write: true,
            disclosure: true
        })
    );
    // A grant with a field beyond its fixed set is malformed.
    assert!(matches!(
        chain(edited(2, &|record| record["path"] = serde_json::json!("notes.txt"))),
        Err(ChainError::Malformed(_))
    ));
}

/// The real log's lines with line `at` edited.
fn edit_line(lines: &[String], at: usize, edit: &dyn Fn(&mut serde_json::Value)) -> Vec<String> {
    let mut changed = lines.to_vec();
    let mut record: serde_json::Value = serde_json::from_str(&changed[at]).unwrap();
    edit(&mut record);
    changed[at] = record.to_string();
    changed
}

/// The real log's lines with `line` put in at `at`.
fn insert_line(lines: &[String], at: usize, line: String) -> Vec<String> {
    let mut changed = lines.to_vec();
    changed.insert(at, line);
    changed
}

/// One of session `id`'s records moved to turn `turn` (Round 4, P2-R4-1): its `turn`,
/// `request_id` and `action_id`, each only where the record has it, so a request's decision or
/// outcome keeps exactly its fields.
fn moved_to_turn(line: &str, id: &str, turn: u64) -> String {
    let mut record: serde_json::Value = serde_json::from_str(line).unwrap();
    let fields = record.as_object_mut().unwrap();
    if fields.contains_key("turn") {
        fields.insert("turn".into(), serde_json::json!(turn));
    }
    if fields.contains_key("request_id") {
        fields.insert(
            "request_id".into(),
            serde_json::json!(format!("{id}-{turn}")),
        );
    }
    if fields.contains_key("action_id") {
        fields.insert(
            "action_id".into(),
            serde_json::json!(format!("{id}-{turn}:1")),
        );
    }
    record.to_string()
}

#[tokio::test]
async fn the_startup_checker_refuses_grants_of_the_wrong_shape_or_workspace() {
    // Category U (the checker only; Round 1, P2-2). Each input is the real four-grant log with
    // one grant changed. Missing or extra fields and wrong types are malformed; a grant naming
    // another workspace or file is contradictory. A disclosure grant is read by the same
    // function as `disclosure_lifecycle` reads it, so the two refuse the same records.
    let (log, id) = real_chain_log().await;
    let lines = lines_of(&log);
    let chain = |picked: &[String]| startup_chain(&joined(picked), &id);
    let null = serde_json::Value::Null;
    let malformed: Vec<(&str, Vec<String>)> = vec![
        (
            "a null listing device",
            edit_line(&lines, 0, &|r| r["resource_dev"] = null.clone()),
        ),
        (
            "a listing inode as text",
            edit_line(&lines, 0, &|r| r["resource_ino"] = serde_json::json!("1")),
        ),
        (
            "a listing grant without its timestamp",
            edit_line(&lines, 0, &|r| {
                r.as_object_mut().unwrap().remove("ts");
            }),
        ),
        (
            "a write grant with a null timestamp",
            edit_line(&lines, 2, &|r| r["ts"] = null.clone()),
        ),
        (
            "a write grant with a timestamp the writer never makes",
            edit_line(&lines, 2, &|r| r["ts"] = serde_json::json!("yesterday")),
        ),
        (
            "a read grant with a null file inode",
            edit_line(&lines, 1, &|r| r["file_ino"] = null.clone()),
        ),
        (
            "a disclosure grant with a raw path",
            edit_line(&lines, 3, &|r| r["path"] = serde_json::json!("notes.txt")),
        ),
        (
            "a disclosure grant whose source is the listing",
            edit_line(&lines, 3, &|r| r["source"] = serde_json::json!("list_root")),
        ),
        (
            "a disclosure grant without its recipient",
            edit_line(&lines, 3, &|r| {
                r.as_object_mut().unwrap().remove("recipient");
            }),
        ),
        (
            "a disclosure grant with a null model",
            edit_line(&lines, 3, &|r| r["model"] = null.clone()),
        ),
        (
            "a disclosure grant with a byte limit as text",
            edit_line(&lines, 3, &|r| {
                r["max_content_bytes"] = serde_json::json!("32768");
            }),
        ),
    ];
    for (what, picked) in &malformed {
        assert!(
            matches!(chain(picked), Err(ChainError::Malformed(_))),
            "{what}: {:?}",
            chain(picked)
        );
        if what.starts_with("a disclosure grant") {
            let records: Vec<serde_json::Value> = picked
                .iter()
                .map(|line| serde_json::from_str(line).unwrap())
                .collect();
            assert_eq!(
                disclosure_lifecycle(&records, &id).err(),
                Some("a malformed disclosure grant"),
                "{what}: the lifecycle reader agrees"
            );
        }
    }
    let contradictory: Vec<(&str, Vec<String>)> = vec![
        (
            "a listing grant for another workspace inode",
            edit_line(&lines, 0, &|r| r["resource_ino"] = serde_json::json!(1)),
        ),
        (
            "a listing grant for another workspace device",
            edit_line(&lines, 0, &|r| r["resource_dev"] = serde_json::json!(1)),
        ),
        (
            "a write grant for another file device",
            edit_line(&lines, 2, &|r| r["file_dev"] = serde_json::json!(1)),
        ),
        (
            "a disclosure grant for another file device",
            edit_line(&lines, 3, &|r| r["file_dev"] = serde_json::json!(1)),
        ),
    ];
    for (what, picked) in &contradictory {
        assert!(
            matches!(chain(picked), Err(ChainError::Contradictory(_))),
            "{what}: {:?}",
            chain(picked)
        );
    }
    // The control: the unchanged log is valid.
    assert!(matches!(
        chain(&lines),
        Ok(StartupChain::Valid { write: true, .. })
    ));
}

#[tokio::test]
async fn the_startup_checker_places_every_agent_record_and_reads_the_first_request() {
    // Category U (the checker only; Round 1, P2-3). Lines 0-3 of the real log are the grants,
    // line 4 the first request's decision, then its outcome, its action and the end.
    let (log, id) = real_chain_log().await;
    let lines = lines_of(&log);
    let chain = |picked: &[String]| startup_chain(&joined(picked), &id);
    let kinds: Vec<String> = lines
        .iter()
        .map(|line| {
            serde_json::from_str::<serde_json::Value>(line).unwrap()["event"]
                .as_str()
                .unwrap()
                .to_owned()
        })
        .collect();
    assert_eq!(
        kinds[4..8],
        ["decision", "outcome", "agent_action", "agent_end"]
    );
    let decision: serde_json::Value = serde_json::from_str(&lines[4]).unwrap();
    // The write-denial cases that were here (Round 1) now start from a real denial of a real
    // write proposal: `the_startup_checker_ties_each_write_denial_to_its_parsed_write_proposal`.
    let malformed: Vec<(&str, Vec<String>)> = vec![
        (
            "a write grant without agent_id",
            edit_line(&lines, 2, &|r| {
                r.as_object_mut().unwrap().remove("agent_id");
            }),
        ),
        (
            "a bare first decision (event and agent identity only)",
            [
                lines[..4].to_vec(),
                vec![serde_json::json!({"event": "decision", "agent_id": id}).to_string()],
            ]
            .concat(),
        ),
        (
            "a first decision without its model",
            edit_line(&lines, 4, &|r| {
                r.as_object_mut().unwrap().remove("model");
            }),
        ),
        (
            "a decision with a turn but no agent_id",
            edit_line(&lines, 4, &|r| {
                r.as_object_mut().unwrap().remove("agent_id");
            }),
        ),
    ];
    for (what, picked) in &malformed {
        assert!(
            matches!(chain(picked), Err(ChainError::Malformed(_))),
            "{what}: {:?}",
            chain(picked)
        );
    }
    let contradictory: Vec<(&str, Vec<String>)> = vec![
        (
            "a first request under a foreign request id",
            edit_line(&lines, 4, &|r| {
                r["request_id"] = serde_json::json!("ffffffffffffffffffffffffffffffff-1");
            }),
        ),
        (
            "a first request at turn 2",
            edit_line(&lines, 4, &|r| {
                r["turn"] = serde_json::json!(2);
                r["request_id"] = serde_json::json!(format!("{id}-2"));
            }),
        ),
        (
            "a first request to another recipient than the disclosure grant's",
            edit_line(&lines, 4, &|r| r["model"] = serde_json::json!("other")),
        ),
        (
            "an action as the first record after the grants",
            insert_line(&lines, 4, lines[6].clone()),
        ),
        (
            "a finished end with no request",
            [
                lines[..4].to_vec(),
                vec![
                    serde_json::json!({"ts": decision["ts"], "agent_id": id,
                    "event": "agent_end", "end": "finished", "requests": 0, "actions": 0,
                    "rejections": 0})
                    .to_string(),
                ],
            ]
            .concat(),
        ),
    ];
    for (what, picked) in &contradictory {
        assert!(
            matches!(chain(picked), Err(ChainError::Contradictory(_))),
            "{what}: {:?}",
            chain(picked)
        );
    }
    let valid = |picked: &[String], what: &str| {
        assert_eq!(
            chain(picked),
            Ok(StartupChain::Valid {
                listing: true,
                read: true,
                write: true,
                disclosure: true
            }),
            "{what}"
        );
    };
    // Positive controls. The unchanged log.
    valid(&lines, "the unchanged log");
    // A properly identified record of another session, among the grants: not this session's.
    let other = serde_json::json!({
        "ts": decision["ts"], "agent_id": "ffffffffffffffffffffffffffffffff", "turn": 1,
        "request_id": "ffffffffffffffffffffffffffffffff-1", "event": "decision",
        "model": "m", "target": decision["target"], "decision": "allow", "reason": "ok",
    });
    valid(
        &insert_line(&lines, 2, other.to_string()),
        "another session's record among the grants",
    );
    // A `run` record (no agent_id, no turn) among the grants: not an agent record at all.
    let run = serde_json::json!({
        "ts": decision["ts"], "request_id": "r1", "event": "decision", "model": "m",
        "target": decision["target"], "decision": "allow", "reason": "ok",
    });
    valid(
        &insert_line(&lines, 3, run.to_string()),
        "a run record among the grants",
    );
    // An end before any request (the check before the first request), right after the grants.
    let cancelled = serde_json::json!({
        "ts": decision["ts"], "agent_id": id, "event": "agent_end", "end": "cancelled",
        "requests": 0, "actions": 0, "rejections": 0,
    });
    valid(
        &[lines[..4].to_vec(), vec![cancelled.to_string()]].concat(),
        "an end before any request",
    );
    // The complete chain at the end of the records: the grants, not a valid session.
    assert_eq!(
        chain(&lines[..4]),
        Ok(StartupChain::GrantsComplete {
            listing: true,
            read: true,
            write: true,
            disclosure: true
        })
    );
}

#[tokio::test]
async fn the_startup_checker_ties_each_write_denial_to_its_parsed_write_proposal() {
    // Round 2, P2-R2-1. The unchanged log is a production log (P): a real write proposal and its
    // real denial. Every other input is an altered copy of it, so its classification is the
    // checker's (U). A malformed field (missing, null or of the wrong type) is malformed even
    // where its value would also be wrong; a well-formed denial that does not follow its own
    // parsed write proposal is contradictory.
    let (log, id) = real_write_log().await;
    let lines = lines_of(&log);
    let chain = |picked: &[String]| startup_chain(&joined(picked), &id);
    let record_at = |at: usize| serde_json::from_str::<serde_json::Value>(&lines[at]).unwrap();
    let kinds: Vec<String> = (0..lines.len())
        .map(|at| record_at(at)["event"].as_str().unwrap().to_owned())
        .collect();
    assert_eq!(
        kinds,
        [
            "fs_grant",
            "fs_grant",
            "fs_grant",
            "disclosure_grant",
            "decision",
            "outcome",
            "agent_action",
            "fs_decision",
            "decision",
            "outcome",
            "agent_action",
            "agent_end"
        ]
    );
    assert_eq!(record_at(6)["action"], "write_file");
    assert_eq!(record_at(10)["action"], "finish");
    let denial = record_at(7);
    assert_eq!(
        (
            denial["action"].as_str(),
            denial["operation"].as_str(),
            denial["decision"].as_str(),
            denial["reason"].as_str()
        ),
        (
            Some("write_file"),
            Some("none"),
            Some("deny"),
            Some(DENY_WRITE)
        )
    );
    let all = || StartupChain::Valid {
        listing: true,
        read: true,
        write: true,
        disclosure: true,
    };
    // Positive controls: the real session; and a parsed write proposal interrupted before policy
    // (no filesystem decision; the end follows, as Ctrl-C or the deadline leaves it).
    assert_eq!(chain(&lines), Ok(all()), "the real session");
    let interrupted = serde_json::json!({"ts": denial["ts"], "agent_id": id,
        "event": "agent_end", "end": "cancelled", "requests": 1, "actions": 1, "rejections": 0});
    assert_eq!(
        chain(&[lines[..7].to_vec(), vec![interrupted.to_string()]].concat()),
        Ok(all()),
        "a parsed write proposal stopped before policy"
    );
    let remove = |field: &'static str| {
        edit_line(&lines, 7, &move |r| {
            r.as_object_mut().unwrap().remove(field);
        })
    };
    let set = |field: &'static str, value: serde_json::Value| {
        edit_line(&lines, 7, &move |r| r[field] = value.clone())
    };
    let null = serde_json::Value::Null;
    let malformed: Vec<(&str, Vec<String>)> = vec![
        ("a write denial without its action", remove("action")),
        (
            "a write denial with a null action",
            set("action", null.clone()),
        ),
        (
            "a write denial with an action as a number",
            set("action", serde_json::json!(3)),
        ),
        ("a write denial without its reason", remove("reason")),
        (
            "a write denial with a reason as a number",
            set("reason", serde_json::json!(0)),
        ),
        ("a write denial without its operation", remove("operation")),
        (
            "a write denial with a null operation",
            set("operation", null.clone()),
        ),
        ("a write denial without its decision", remove("decision")),
        (
            "a write denial with a decision as true",
            set("decision", serde_json::json!(true)),
        ),
        (
            "a write denial with a turn as text",
            set("turn", serde_json::json!("1")),
        ),
        (
            "a write denial with a path",
            set("path", serde_json::json!("notes.txt")),
        ),
        ("a write denial without action_id", remove("action_id")),
        (
            "a write denial with a file identity",
            set("file_ino", record_at(1)["file_ino"].clone()),
        ),
        ("a write denial without agent_id", remove("agent_id")),
        (
            "a write denial with an empty agent_id",
            set("agent_id", serde_json::json!("")),
        ),
        (
            "a write allow without agent_id",
            edit_line(&lines, 7, &|r| {
                r.as_object_mut().unwrap().remove("agent_id");
                r["operation"] = serde_json::json!("write_file");
                r["decision"] = serde_json::json!("allow");
            }),
        ),
        (
            "a parsed write proposal without its request id",
            edit_line(&lines, 6, &|r| {
                r.as_object_mut().unwrap().remove("request_id");
            }),
        ),
    ];
    for (what, picked) in &malformed {
        assert!(
            matches!(chain(picked), Err(ChainError::Malformed(_))),
            "{what}: {:?}",
            chain(picked)
        );
    }
    let at_turn = |turn: u64| {
        let id = id.clone();
        move |r: &mut serde_json::Value| {
            r["turn"] = serde_json::json!(turn);
            r["request_id"] = serde_json::json!(format!("{id}-{turn}"));
            r["action_id"] = serde_json::json!(format!("{id}-{turn}:1"));
        }
    };
    let finish_denial = edit_line(&lines, 7, &at_turn(2))[7].clone();
    let after_finish = {
        let mut moved = lines.clone();
        moved.remove(7);
        moved.insert(10, finish_denial.clone());
        moved
    };
    let foreign_request = insert_line(
        &edit_line(&lines, 8, &|r| {
            r["request_id"] = serde_json::json!("ffffffffffffffffffffffffffffffff-2");
        }),
        11,
        finish_denial.clone(),
    );
    let mut before_action = lines.clone();
    before_action.swap(6, 7);
    // Round 3, P2-R3-1: another filesystem decision for the same action (same session, turn,
    // request, action id and workspace as the real denial), shaped as a listing's allow.
    let other_decision = edit_line(&lines, 7, &|r| {
        r["action"] = serde_json::json!("list_root");
        r["operation"] = serde_json::json!("list_root");
        r["decision"] = serde_json::json!("allow");
        r["reason"] = serde_json::json!("");
    })[7]
        .clone();
    let contradictory: Vec<(&str, Vec<String>)> = vec![
        (
            "a write denial after the session's end (Round 3, P2-R3-1)",
            [
                lines[..7].to_vec(),
                vec![interrupted.to_string(), lines[7].clone()],
            ]
            .concat(),
        ),
        (
            "another filesystem decision for the write proposal before its denial (Round 3)",
            insert_line(&lines, 7, other_decision.clone()),
        ),
        (
            "another filesystem decision for the write proposal after its denial (Round 3)",
            insert_line(&lines, 8, other_decision.clone()),
        ),
        (
            "another filesystem decision naming the write proposal by its request id only (Round 3)",
            insert_line(
                &lines,
                8,
                edit_line(std::slice::from_ref(&other_decision), 0, &|r| {
                    r["turn"] = serde_json::json!(9);
                    r["action_id"] = serde_json::json!("x");
                })[0]
                    .clone(),
            ),
        ),
        (
            "another filesystem decision naming the write proposal by its action id only (Round 3)",
            insert_line(
                &lines,
                8,
                edit_line(std::slice::from_ref(&other_decision), 0, &|r| {
                    r["turn"] = serde_json::json!(9);
                    r["request_id"] = serde_json::json!("x");
                })[0]
                    .clone(),
            ),
        ),
        (
            "another filesystem decision instead of the write proposal's denial (Round 3)",
            [
                lines[..7].to_vec(),
                vec![other_decision.clone(), interrupted.to_string()],
            ]
            .concat(),
        ),
        ("a write denial before its parsed action", before_action),
        (
            "a write denial attributed to the finish turn, in place",
            edit_line(&lines, 7, &at_turn(2)),
        ),
        (
            "a write denial attributed to the finish turn, after the finish action",
            after_finish,
        ),
        (
            "a write denial for a later request whose decision has a foreign id",
            foreign_request,
        ),
        (
            "a second denial of the same write proposal",
            insert_line(&lines, 8, lines[7].clone()),
        ),
        (
            "a write denial for a request the session did not make",
            edit_line(&lines, 7, &at_turn(3)),
        ),
        (
            "a write denial under another action id",
            set("action_id", serde_json::json!(format!("{id}-1:2"))),
        ),
        (
            "a write denial in another workspace",
            set("resource_ino", serde_json::json!(1)),
        ),
        (
            "a write allow",
            edit_line(&lines, 7, &|r| {
                r["operation"] = serde_json::json!("write_file");
                r["decision"] = serde_json::json!("allow");
                r["reason"] = serde_json::json!("");
            }),
        ),
        (
            "a write decision that is not a denial",
            set("decision", serde_json::json!("allow")),
        ),
        (
            "a write denial with another reason",
            set("reason", serde_json::json!("no")),
        ),
        (
            "a parsed write proposal under another request's id",
            edit_line(&lines, 6, &|r| {
                r["request_id"] = serde_json::json!(format!("{id}-2"));
            }),
        ),
    ];
    for (what, picked) in &contradictory {
        assert!(
            matches!(chain(picked), Err(ChainError::Contradictory(_))),
            "{what}: {:?}",
            chain(picked)
        );
    }
}

#[tokio::test]
async fn the_startup_checker_gives_a_write_proposal_one_decision_wherever_the_others_stand() {
    // Round 4, P2-R4-1. Category U on a P log: altered copies of the real write log (lines as
    // `real_write_log` lists them: a parsed write proposal at turn 1 and its denial, a finish at
    // turn 2, the end). A parsed write proposal gets one filesystem decision, its denial,
    // wherever another decision naming it stands in the session; a decided proposal does not
    // become eligible again; and after the end no proposal does. Every case is classified and
    // every wrong classification is listed together, so one run shows them all.
    let (log, id) = real_write_log().await;
    let lines = lines_of(&log);
    let chain = |picked: &[String]| startup_chain(&joined(picked), &id);
    let events: Vec<String> = lines[4..]
        .iter()
        .map(|line| {
            let record: serde_json::Value = serde_json::from_str(line).unwrap();
            format!("{} {}", record["event"], record["action"])
        })
        .collect();
    assert_eq!(
        events,
        [
            "\"decision\" null",
            "\"outcome\" null",
            "\"agent_action\" \"write_file\"",
            "\"fs_decision\" \"write_file\"",
            "\"decision\" null",
            "\"outcome\" null",
            "\"agent_action\" \"finish\"",
            "\"agent_end\" null"
        ]
    );
    let all = Ok(StartupChain::Valid {
        listing: true,
        read: true,
        write: true,
        disclosure: true,
    });
    // Another filesystem decision, shaped as a listing's allow, built from the real denial and
    // then given the identifiers each case needs.
    let other = |edit: &dyn Fn(&mut serde_json::Value)| {
        edit_line(&lines, 7, &|r| {
            r["action"] = serde_json::json!("list_root");
            r["operation"] = serde_json::json!("list_root");
            r["decision"] = serde_json::json!("allow");
            r["reason"] = serde_json::json!("");
            edit(r);
        })[7]
            .clone()
    };
    let naming: Vec<(&str, String)> = vec![
        ("by turn, request id and action id", other(&|_| {})),
        (
            "by its turn only",
            other(&|r| {
                r["request_id"] = serde_json::json!("x");
                r["action_id"] = serde_json::json!("x");
            }),
        ),
        (
            "by its request id only",
            other(&|r| {
                r["turn"] = serde_json::json!(9);
                r["action_id"] = serde_json::json!("x");
            }),
        ),
        (
            "by its action id only",
            other(&|r| {
                r["turn"] = serde_json::json!(9);
                r["request_id"] = serde_json::json!("x");
            }),
        ),
    ];
    let mut cases: Vec<(String, Vec<String>, bool)> = Vec::new();
    // Every place after the first request's decision (4: the first record after the grants
    // must be a request or an end, so a decision there is refused for another reason): before
    // the proposal's outcome (5), between the outcome and the parsed proposal (6, the Round 4
    // counterexample), between the proposal and its denial (7), right after the denial (8), in
    // the finish turn (9-11), and after the end (12).
    for at in 5..=lines.len() {
        for (how, decision) in &naming {
            cases.push((
                format!("another decision naming the write proposal {how}, at {at}"),
                insert_line(&lines, at, decision.clone()),
                false,
            ));
        }
    }
    let replay = |at: usize, picked: &[usize]| {
        let mut changed = lines[..at].to_vec();
        changed.extend(picked.iter().map(|&line| lines[line].clone()));
        changed.extend_from_slice(&lines[at..]);
        changed
    };
    cases.push((
        "the same parsed proposal and denial repeated".into(),
        replay(8, &[6, 7]),
        false,
    ));
    cases.push((
        "the same request, outcome, parsed proposal and denial repeated".into(),
        replay(8, &[4, 5, 6, 7]),
        false,
    ));
    cases.push((
        "the same parsed proposal repeated before its denial".into(),
        replay(7, &[6]),
        false,
    ));
    let next_turn: Vec<String> = [4, 5, 6, 7]
        .iter()
        .map(|&line| moved_to_turn(&lines[line], &id, 3))
        .collect();
    cases.push((
        "another turn's request, outcome, parsed write proposal and denial after the end".into(),
        [lines.clone(), next_turn].concat(),
        false,
    ));
    // Positive controls: these stay valid.
    for at in 5..lines.len() {
        cases.push((
            format!("an unrelated decision (the finish turn's identifiers), at {at}"),
            insert_line(
                &lines,
                at,
                other(&|r| {
                    r["turn"] = serde_json::json!(2);
                    r["request_id"] = serde_json::json!(format!("{id}-2"));
                    r["action_id"] = serde_json::json!(format!("{id}-2:1"));
                }),
            ),
            true,
        ));
        cases.push((
            format!("another session's decision with this proposal's turn, at {at}"),
            insert_line(
                &lines,
                at,
                other(&|r| r["agent_id"] = serde_json::json!("ffffffffffffffffffffffffffffffff")),
            ),
            true,
        ));
    }
    for at in 5..=lines.len() {
        cases.push((
            format!("the real records up to {at}"),
            lines[..at].to_vec(),
            true,
        ));
    }
    let denial: serde_json::Value = serde_json::from_str(&lines[7]).unwrap();
    let interrupted = serde_json::json!({"ts": denial["ts"], "agent_id": id,
        "event": "agent_end", "end": "cancelled", "requests": 1, "actions": 1, "rejections": 0});
    cases.push((
        "a parsed write proposal stopped before policy".into(),
        [lines[..7].to_vec(), vec![interrupted.to_string()]].concat(),
        true,
    ));
    let wrong: Vec<String> = cases
        .iter()
        .filter_map(|(what, picked, valid)| {
            let seen = chain(picked);
            let right = if *valid {
                seen == all
            } else {
                matches!(seen, Err(ChainError::Contradictory(_)))
            };
            (!right).then(|| format!("{what}: {seen:?}"))
        })
        .collect();
    assert!(wrong.is_empty(), "wrongly classified: {wrong:#?}");
}

#[tokio::test]
async fn the_startup_checker_holds_the_first_record_after_the_grants_to_its_exact_fields() {
    // Round 2, P2-R2-2. Category U (the checker only): altered copies of the real four-grant
    // log. The first request's decision and an end before any request have exactly the fields
    // the writer gives an agent's records (`audit.rs`), with their types; a compare's or a run's
    // record, or another session's, among the grants is left alone.
    let (log, id) = real_chain_log().await;
    let lines = lines_of(&log);
    let chain = |picked: &[String]| startup_chain(&joined(picked), &id);
    let decision: serde_json::Value = serde_json::from_str(&lines[4]).unwrap();
    let cancelled = serde_json::json!({
        "ts": decision["ts"], "agent_id": id, "event": "agent_end", "end": "cancelled",
        "requests": 0, "actions": 0, "rejections": 0,
    });
    let end_with = |edit: &dyn Fn(&mut serde_json::Value)| {
        let mut record = cancelled.clone();
        edit(&mut record);
        [lines[..4].to_vec(), vec![record.to_string()]].concat()
    };
    let malformed: Vec<(&str, Vec<String>)> = vec![
        (
            "a first decision with a raw path",
            edit_line(&lines, 4, &|r| r["path"] = serde_json::json!("notes.txt")),
        ),
        (
            "a first decision also carrying compare_id",
            edit_line(&lines, 4, &|r| r["compare_id"] = serde_json::json!("c1")),
        ),
        (
            "a first decision with a turn as text",
            edit_line(&lines, 4, &|r| r["turn"] = serde_json::json!("1")),
        ),
        (
            "a first decision with a decision as a number",
            edit_line(&lines, 4, &|r| r["decision"] = serde_json::json!(1)),
        ),
        (
            "an end before any request with a raw path",
            end_with(&|r| r["path"] = serde_json::json!("notes.txt")),
        ),
        (
            "an end before any request with a count as text",
            end_with(&|r| r["requests"] = serde_json::json!("0")),
        ),
        (
            "an end before any request with a null end",
            end_with(&|r| r["end"] = serde_json::Value::Null),
        ),
    ];
    for (what, picked) in &malformed {
        assert!(
            matches!(chain(picked), Err(ChainError::Malformed(_))),
            "{what}: {:?}",
            chain(picked)
        );
    }
    let all = || StartupChain::Valid {
        listing: true,
        read: true,
        write: true,
        disclosure: true,
    };
    assert_eq!(chain(&lines), Ok(all()), "the unchanged log");
    assert_eq!(
        chain(&end_with(&|_| {})),
        Ok(all()),
        "an end before any request"
    );
    // A compare's decision and outcome (compare_id, no agent_id, no turn) among the grants.
    let compare_decision = serde_json::json!({
        "ts": decision["ts"], "request_id": "c1-m", "compare_id": "c1", "event": "decision",
        "model": "m", "target": decision["target"], "decision": "allow", "reason": "ok",
    });
    let compare_outcome = serde_json::json!({
        "ts": decision["ts"], "request_id": "c1-m", "compare_id": "c1", "event": "outcome",
        "outcome": "completed", "reason": "", "output_bytes": 1,
    });
    assert_eq!(
        chain(&insert_line(
            &insert_line(&lines, 2, compare_decision.to_string()),
            3,
            compare_outcome.to_string()
        )),
        Ok(all()),
        "a compare's records among the grants"
    );
    // A run's decision right before the first request, and another session's whole first
    // request right after it.
    let run = serde_json::json!({
        "ts": decision["ts"], "request_id": "r1", "event": "decision", "model": "m",
        "target": decision["target"], "decision": "allow", "reason": "ok",
    });
    let other = edit_line(&lines, 4, &|r| {
        r["agent_id"] = serde_json::json!("ffffffffffffffffffffffffffffffff-0");
        r["request_id"] = serde_json::json!("ffffffffffffffffffffffffffffffff-0-1");
        r["path"] = serde_json::json!("not this session's to check");
    })[4]
        .clone();
    assert_eq!(
        chain(&insert_line(
            &insert_line(&lines, 4, run.to_string()),
            6,
            other
        )),
        Ok(all()),
        "a run's record and another session's record around the first request"
    );
}

#[tokio::test]
async fn ordinary_sessions_without_a_write_grant_stay_valid() {
    // A read-and-disclose session (Slice 3B-2) and its prefixes. The unchanged session is a
    // production log (P); the classifications of its prefixes are the checker's (U, Round 2,
    // P3-R2-1).
    let server = serve_script(vec![read("notes.txt"), finish()]).await;
    let rig = rig("write-chain-none", &server.addr.to_string());
    rig.write("notes.txt", b"plain");
    let workspace = rig.workspace();
    let file = rig.admit_file(&workspace, "notes.txt");
    let mut audit = AuditLog::open(&rig.audit_path).unwrap();
    let grant = rig.grant();
    let mut out = SharedOut::default();
    within(
        LIMIT,
        run_agent_with_disclosure(
            &rig.config,
            &mut audit,
            "m",
            TASK,
            &FAST,
            &Dial::Network,
            &AgentLimits::DEFAULT,
            &workspace,
            false,
            &file,
            &grant,
            &mut out,
            std::future::pending::<()>(),
        ),
    )
    .await
    .unwrap();
    let log = rig.log();
    let id = agent_id(&rig.records());
    assert_eq!(
        startup_chain(&log, &id),
        Ok(StartupChain::Valid {
            listing: false,
            read: true,
            write: false,
            disclosure: true
        })
    );
    let lines = lines_of(&log);
    // A read grant alone: a prefix (a disclosure grant could follow), with the grant kept.
    assert_eq!(
        startup_chain(&joined(&lines[..1]), &id),
        Ok(StartupChain::Incomplete {
            listing: false,
            read: true,
            write: false,
            disclosure: false
        })
    );
    // Read and disclosure grants, then end of records: a complete chain without a write grant.
    assert_eq!(
        startup_chain(&joined(&lines[..2]), &id),
        Ok(StartupChain::GrantsComplete {
            listing: false,
            read: true,
            write: false,
            disclosure: true
        })
    );
    // Read grant -> request, with no disclosure grant: a read-only session's shape, valid.
    assert!(matches!(
        startup_chain(&joined(&[lines[0].clone(), lines[2].clone()]), &id),
        Ok(StartupChain::Valid {
            write: false,
            disclosure: false,
            ..
        })
    ));
}

// ---- The `assay` program ----

/// How long cleaning up an overdue `assay` child may take: kill, then poll for its exit.
const CLEANUP_LIMIT: Duration = Duration::from_secs(2);
/// How long the output readers may take to finish once the child has exited.
const OUTPUT_LIMIT: Duration = Duration::from_secs(5);

/// The `assay` child, until it has been reaped. Copied from `tests/fs_disclose.rs` (itself
/// copied from `tests/fs_read.rs`), so that those files do not change.
struct BoundedChild(Option<std::process::Child>);

impl BoundedChild {
    /// Polls until the child exits (it is then reaped) or `deadline` passes (`None`).
    async fn wait_until(&mut self, deadline: Instant) -> Option<std::process::ExitStatus> {
        loop {
            let child = self.0.as_mut()?;
            if let Some(status) = child.try_wait().unwrap() {
                self.0 = None;
                return Some(status);
            }
            if Instant::now() > deadline {
                return None;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    }

    /// Kills the child and polls for its exit, at most `CLEANUP_LIMIT`. Never waits without a
    /// deadline; says whether the reap was observed.
    fn clean_up(&mut self) -> String {
        let Some(mut child) = self.0.take() else {
            return "not needed (already reaped)".to_owned();
        };
        let kill = child.kill().map_err(|error| error.kind());
        let deadline = Instant::now() + CLEANUP_LIMIT;
        loop {
            match child.try_wait() {
                Ok(Some(status)) => {
                    return format!("terminated and reaped ({status}; kill: {kill:?})");
                }
                Ok(None) if Instant::now() < deadline => {
                    std::thread::sleep(Duration::from_millis(5));
                }
                Ok(None) => {
                    return format!(
                        "NOT confirmed (still running after {CLEANUP_LIMIT:?}; kill: {kill:?}); the process may still exist"
                    );
                }
                Err(error) => {
                    return format!(
                        "NOT confirmed (status unreadable: {:?}; kill: {kill:?})",
                        error.kind()
                    );
                }
            }
        }
    }
}

impl Drop for BoundedChild {
    fn drop(&mut self) {
        let _ = self.clean_up();
    }
}

/// Reads `pipe` to its end on a helper thread, into a shared buffer.
fn capture(
    mut pipe: impl Read + Send + 'static,
) -> (Arc<Mutex<Vec<u8>>>, std::thread::JoinHandle<()>) {
    let buffer = Arc::new(Mutex::new(Vec::new()));
    let sink = Arc::clone(&buffer);
    let reader = std::thread::spawn(move || {
        let mut chunk = [0_u8; 1024];
        while let Ok(count) = pipe.read(&mut chunk) {
            if count == 0 {
                break;
            }
            sink.lock().unwrap().extend_from_slice(&chunk[..count]);
        }
    });
    (buffer, reader)
}

struct Done {
    code: Option<i32>,
    stdout: String,
    stderr: String,
}

/// One captured output stream: its bytes so far, and the thread reading it.
type Captured = (Arc<Mutex<Vec<u8>>>, std::thread::JoinHandle<()>);

/// Runs `assay agent --config <rig's> --model m --task TASK ARGS...`, at most `LIMIT`. Stdout is
/// captured through a pipe unless `stdout` is given (the limitation fixture); stderr always is.
async fn assay(rig: &Rig, rest: &[&str], stdout: Option<Stdio>) -> Done {
    assay_with(rig, rest, stdout, None).await
}

/// `assay`, with stderr also given instead of piped if `stderr` is set (the limitation fixture
/// only; `Done::stderr` is then empty). Every wait is bounded as in `tests/fs_disclose.rs`.
async fn assay_with(
    rig: &Rig,
    rest: &[&str],
    stdout: Option<Stdio>,
    stderr: Option<Stdio>,
) -> Done {
    let piped_stdout = stdout.is_none();
    let piped_stderr = stderr.is_none();
    let mut child = BoundedChild(Some(
        Command::new(env!("CARGO_BIN_EXE_assay"))
            .arg("agent")
            .arg("--config")
            .arg(&rig.config_path)
            .args(["--model", "m", "--task", TASK])
            .args(rest)
            .env("HOME", &rig.home)
            .stdin(Stdio::null())
            .stdout(stdout.unwrap_or_else(Stdio::piped))
            .stderr(stderr.unwrap_or_else(Stdio::piped))
            .spawn()
            .unwrap(),
    ));
    let running = child.0.as_mut().unwrap();
    let err = if piped_stderr {
        Some(capture(running.stderr.take().unwrap()))
    } else {
        None
    };
    let out = if piped_stdout {
        Some(capture(running.stdout.take().unwrap()))
    } else {
        None
    };
    let text = |buffer: &Arc<Mutex<Vec<u8>>>| {
        String::from_utf8_lossy(&buffer.lock().unwrap()).into_owned()
    };
    let deadline = Instant::now() + LIMIT;
    let code = match within(LIMIT + Duration::from_secs(1), child.wait_until(deadline)).await {
        Some(status) => status.code(),
        None => {
            let cleanup = child.clean_up();
            let so_far = err.as_ref().map(|(buffer, _)| text(buffer));
            panic!(
                "assay did not exit within {LIMIT:?}; cleanup: {cleanup}\nstderr so far:\n{so_far:?}"
            );
        }
    };
    let deadline = Instant::now() + OUTPUT_LIMIT;
    let unfinished =
        |reader: &Option<Captured>| reader.as_ref().is_some_and(|(_, r)| !r.is_finished());
    while unfinished(&err) || unfinished(&out) {
        assert!(
            Instant::now() < deadline,
            "the output readers did not finish within {OUTPUT_LIMIT:?} (exit code {code:?})"
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    let finished = |reader: Option<Captured>| match reader {
        Some((buffer, reader)) => {
            reader.join().unwrap();
            text(&buffer)
        }
        None => String::new(),
    };
    let stderr = finished(err);
    let stdout = finished(out);
    Done {
        code,
        stdout,
        stderr,
    }
}

/// The full write-grant arguments for `notes.txt` in the rig's workspace.
fn full_args(ws: &str) -> Vec<&str> {
    vec![
        "--workspace",
        ws,
        "--allow-read",
        "notes.txt",
        "--disclose-read-to",
        "m",
        "--allow-write",
        "notes.txt",
    ]
}

/// Words no Assay message may use about the target in this checkpoint. Round 1, P2-4 added
/// "nothing has been written", the unconditional claim the first admission line made.
const UNCHANGED_CLAIMS: [&str; 7] = [
    "Nothing is written",
    "nothing is written",
    "nothing has been written",
    "unchanged",
    "not modified",
    "made no write",
    "no write was made",
];

/// Round 1, P2-4: the first version's wording, which claimed admission or recording before
/// either had happened. No message uses it now.
const PREMATURE_CLAIMS: [&str; 3] = [
    "admitted and recorded",
    "grant recorded only",
    "file admitted for writing",
];

/// What is said before admission, after a successful admission, and after the grant's
/// confirmed record (Round 1, P2-4).
const REQUESTED: &str = "Write grant requested: Assay will now check whether the file named by --allow-write can be admitted for writing";
const ADMITTED: &str = "write-only descriptor admitted: \"notes.txt\"";
const NOT_RECORDED_YET: &str = "the write grant is not recorded yet";
const CONFIRMED: &str = "write grant recorded and confirmed in the audit log. File replacement remains unavailable: no write proposal was carried out by Assay";

/// Where `words` first appears in `text`, failing the test if it does not.
fn position(text: &str, words: &str) -> usize {
    text.find(words)
        .unwrap_or_else(|| panic!("{words}\n{text}"))
}

#[tokio::test]
async fn the_program_admits_the_write_grant_and_refuses_every_write() {
    // Category P, the supported arrangement (C8): target, config, audit log, stdout and stderr
    // all kept apart. The notice tells admission and recording apart from any authority to
    // write; every write proposal is denied; the target stays byte-identical.
    let server = serve_script(vec![
        write("notes.txt"),
        read("notes.txt"),
        write("notes.txt"),
        finish(),
    ])
    .await;
    let rig = rig("write-cli", &server.addr.to_string());
    let secret = canary("cli");
    rig.write("notes.txt", secret.as_bytes());
    let target = rig.ws.join("notes.txt");
    let before = snapshot(&target);
    let ws = rig.ws.to_str().unwrap().to_owned();
    let done = assay(&rig, &full_args(&ws), None).await;
    assert_eq!(done.code, Some(0), "{}", done.stderr);
    for words in [
        "Experimental model disclosure is enabled for the specified file.",
        "agent --workspace --allow-read --disclose-read-to --allow-write is EXPERIMENTAL",
        "Writing files is not available in this build: every write proposal will be refused.",
        "File replacement remains unavailable: Assay never writes through this descriptor",
    ] {
        assert!(done.stderr.contains(words), "{words}\n{}", done.stderr);
    }
    // Round 1, P2-4: each claim at its own point. The request comes first, then the admission
    // (which says the grant is not recorded yet), and the confirmation only after the session,
    // whose grants were recorded before its first request.
    let requested = position(&done.stderr, REQUESTED);
    let admitted = position(&done.stderr, ADMITTED);
    let not_yet = position(&done.stderr, NOT_RECORDED_YET);
    let confirmed = position(&done.stderr, CONFIRMED);
    let summary = position(&done.stderr, "requests: 4, valid actions parsed: 4");
    assert!(requested < admitted && admitted < not_yet && not_yet < confirmed);
    assert!(summary < confirmed, "the confirmation follows the session");
    for claim in UNCHANGED_CLAIMS.iter().chain(&PREMATURE_CLAIMS) {
        assert!(!done.stderr.contains(claim), "{claim}\n{}", done.stderr);
        assert!(!done.stdout.contains(claim), "{claim}\n{}", done.stdout);
    }
    assert!(
        done.stdout.contains("step 1: write_file requested"),
        "{}",
        done.stdout
    );
    let records = rig.records();
    assert_eq!(every_write_denied(&records), 2);
    assert!(matches!(
        startup_chain(&rig.log(), &agent_id(&records)),
        Ok(StartupChain::Valid { write: true, .. })
    ));
    assert_eq!(snapshot(&target), before);
    assert!(!rig.log().contains("notes.txt"));
}

#[tokio::test]
async fn the_program_refuses_a_write_grant_it_cannot_admit_before_any_record() {
    // Category P: a file the write rule refuses ends the program with exit 1, before any
    // session record and with no connection. Round 1, P2-4: the refusal follows only the
    // request; no admission or recording is claimed. Round 1, P3-1: the same file is then read
    // (and its text sent, as granted) in a session without the write grant: the rule applies
    // only to write sessions. The refused runs never connect, so the script is the control's.
    let server = serve_script(vec![read("notes.txt"), finish()]).await;
    let rig = rig("write-cli-refused", &server.addr.to_string());
    rig.write("notes.txt", b"shared");
    let ws = rig.ws.to_str().unwrap().to_owned();
    for (mode, words) in [
        (0o664, "can be written by its group or by others"),
        (0o4644, "set-user-id or set-group-id"),
        (0o444, "cannot be opened for writing"),
    ] {
        rig.chmod("notes.txt", mode);
        let before = snapshot(&rig.ws.join("notes.txt"));
        let done = assay(&rig, &full_args(&ws), None).await;
        assert_eq!(done.code, Some(1), "{mode:o}: {}", done.stderr);
        assert!(done.stderr.contains(words), "{mode:o}: {}", done.stderr);
        assert!(
            done.stderr
                .contains("refused: the file named by --allow-write"),
            "{}",
            done.stderr
        );
        assert!(
            done.stderr
                .contains("no session record was written and nothing was connected"),
            "{}",
            done.stderr
        );
        assert!(done.stderr.contains(REQUESTED), "{}", done.stderr);
        assert!(
            position(&done.stderr, REQUESTED)
                < position(&done.stderr, "refused: the file named by --allow-write")
        );
        for claim in [
            ADMITTED,
            NOT_RECORDED_YET,
            "write grant recorded",
            "confirmed",
        ]
        .iter()
        .chain(&PREMATURE_CLAIMS)
        .chain(&UNCHANGED_CLAIMS)
        {
            assert!(!done.stderr.contains(claim), "{mode:o}: {claim}");
        }
        assert_eq!(rig.log(), "", "{mode:o}");
        assert_eq!(snapshot(&rig.ws.join("notes.txt")), before, "{mode:o}");
    }
    assert_eq!(server.settled_connections().await, 0);
    // The control: without --allow-write, the group-writable file is read, as before: the read
    // succeeds, its text is shown and is in the request after it, and nothing about writing is
    // recorded.
    rig.chmod("notes.txt", 0o664);
    let done = assay(&rig, &full_args(&ws)[..6], None).await;
    assert_eq!(done.code, Some(0), "{}", done.stderr);
    assert!(
        done.stderr.contains("file read: succeeded"),
        "{}",
        done.stderr
    );
    assert!(done.stdout.contains("shared"), "{}", done.stdout);
    let records = rig.records();
    let reads: Vec<_> = of_kind(&records, "fs_outcome")
        .into_iter()
        .filter(|outcome| outcome["operation"] == "read_file")
        .collect();
    assert_eq!(reads.len(), 1);
    assert_eq!(reads[0]["outcome"], "succeeded");
    assert_eq!(server.requests().len(), 2);
    assert!(server.requests()[1].contains("shared"));
    assert!(!rig.log().contains("write_file"));
    assert!(!done.stderr.contains("Write grant requested"));
}

#[tokio::test]
async fn the_program_refuses_unsupported_write_combinations_before_anything() {
    // Category P: the command-line matrix's refusals end with exit 2, before the config or audit
    // log is used and with no connection (the parser's own unit test covers every case).
    let server = serve_script(vec![]).await;
    let rig = rig("write-cli-usage", &server.addr.to_string());
    rig.write("notes.txt", b"x");
    let ws = rig.ws.to_str().unwrap().to_owned();
    let full = full_args(&ws);
    for (args, words) in [
        (
            full[..4]
                .iter()
                .chain(&full[6..])
                .copied()
                .collect::<Vec<_>>(),
            "--allow-write needs --disclose-read-to",
        ),
        (
            [&full[..2], &full[4..]].concat(),
            "--allow-write needs --allow-read naming the same file",
        ),
        (
            [&full[..7], &["./notes.txt"]].concat(),
            "--allow-write must name exactly the same path",
        ),
        (
            [&full[..], &["--dry-run"]].concat(),
            "--dry-run cannot be combined with --allow-write",
        ),
        (
            [&full[..], &["--allow-write", "notes.txt"]].concat(),
            "--allow-write given twice",
        ),
        (
            vec![
                "--workspace",
                &ws,
                "--allow-read",
                ".git/x",
                "--disclose-read-to",
                "m",
                "--allow-write",
                ".git/x",
            ],
            "--allow-write refuses a path with a .git part",
        ),
        (
            vec!["--workspace", "--allow-write", "notes.txt"],
            "--workspace needs a value, but the next argument is the option --allow-write",
        ),
    ] {
        let done = assay(&rig, &args, None).await;
        assert_eq!(done.code, Some(2), "{args:?}: {}", done.stderr);
        assert!(done.stderr.contains(words), "{words}\n{}", done.stderr);
        assert!(
            done.stderr.contains("--allow-write FILE"),
            "the usage names it"
        );
        assert_eq!(rig.log(), "");
    }
    assert_eq!(server.settled_connections().await, 0);
}

#[tokio::test]
async fn the_program_refuses_every_case_of_a_git_part_and_every_other_spelling() {
    // Category P (Round 1, P2-5; C13), the program itself. Every ASCII letter case of ".git",
    // as a middle part and as the last part (16 paths), is refused with the write grant, with
    // exit 2 before anything is recorded; the same 16 paths given for reading alone get past
    // the command line to admission (they do not exist, so admission refuses them, exit 1).
    // Other spellings of the read path, Unicode ones included, in both orderings, are refused
    // with exit 2. No connection is made.
    let server = serve_script(vec![]).await;
    let rig = rig("write-cli-spellings", &server.addr.to_string());
    rig.write("caf\u{e9}.txt", b"x");
    let ws = rig.ws.to_str().unwrap().to_owned();
    let mut checked = 0;
    for case in 0..8_u8 {
        let git: String = ".git"
            .chars()
            .enumerate()
            .map(|(at, letter)| {
                if at > 0 && case & (1 << (at - 1)) != 0 {
                    letter.to_ascii_uppercase()
                } else {
                    letter
                }
            })
            .collect();
        for path in [format!("x/{git}/HEAD"), format!("x/{git}")] {
            let mut args = full_args(&ws);
            args[3] = &path;
            args[7] = &path;
            let done = assay(&rig, &args, None).await;
            assert_eq!(done.code, Some(2), "{path}: {}", done.stderr);
            assert!(
                done.stderr
                    .contains("--allow-write refuses a path with a .git part"),
                "{path}: {}",
                done.stderr
            );
            let read_only = assay(&rig, &["--workspace", &ws, "--allow-read", &path], None).await;
            assert_eq!(read_only.code, Some(1), "{path}: {}", read_only.stderr);
            assert!(
                read_only
                    .stderr
                    .contains("the file named by --allow-read does not exist"),
                "{path}: {}",
                read_only.stderr
            );
            checked += 1;
        }
    }
    assert_eq!(checked, 16);
    for (read, write) in [
        ("caf\u{e9}.txt", "cafe\u{301}.txt"),
        ("caf\u{e9}.txt", "CAF\u{c9}.txt"),
        ("caf\u{e9}.txt", "caf\u{e9}.txt\u{200b}"),
    ] {
        for (first, second) in [(read, write), (write, read)] {
            let mut args = full_args(&ws);
            args[3] = first;
            args[7] = second;
            let done = assay(&rig, &args, None).await;
            assert_eq!(done.code, Some(2), "{first:?} {second:?}: {}", done.stderr);
            assert!(
                done.stderr
                    .contains("--allow-write must name exactly the same path as --allow-read"),
                "{}",
                done.stderr
            );
        }
    }
    assert_eq!(rig.log(), "");
    assert_eq!(server.settled_connections().await, 0);
}

#[tokio::test]
async fn redirecting_stdout_into_the_target_changes_it_which_assay_does_not_prevent() {
    // C8 limitation characterization (category P). A DEMONSTRATION OF A LIMITATION, NOT OF A
    // PROTECTION: the operator's own shell-style append redirection of Assay's stdout, or (Round
    // 1, P2-4) of its stderr, into the granted file changes that file, from the first notice on
    // for stderr, before admission. The audit log still has no write allow and no write outcome,
    // and no Assay message claims the file was unchanged or that anything was admitted or
    // recorded before it was. Assay does not detect this arrangement (alias detection is
    // deferred; nothing monitors the file).
    for stream in ["stdout", "stderr"] {
        let server = serve_script(vec![write("notes.txt"), finish()]).await;
        let rig = rig("write-limitation", &server.addr.to_string());
        let original = canary("limit");
        rig.write("notes.txt", original.as_bytes());
        let target = rig.ws.join("notes.txt");
        let appended = || {
            Some(Stdio::from(
                std::fs::OpenOptions::new()
                    .append(true)
                    .open(&target)
                    .unwrap(),
            ))
        };
        let ws = rig.ws.to_str().unwrap().to_owned();
        let done = if stream == "stdout" {
            assay_with(&rig, &full_args(&ws), appended(), None).await
        } else {
            assay_with(&rig, &full_args(&ws), None, appended()).await
        };
        assert_eq!(done.code, Some(0), "{stream}: {}", done.stderr);
        let after = std::fs::read_to_string(&target).unwrap();
        // The target changed: Assay's own output was appended to it.
        assert!(after.starts_with(&original), "{stream}");
        assert!(after.len() > original.len(), "{stream}");
        assert!(!after.contains("REPLACED BY THE MODEL"), "{stream}");
        let messages = if stream == "stdout" {
            assert!(after.contains("step 1: write_file requested"), "{after}");
            done.stderr.clone()
        } else {
            // Everything Assay said on stderr is now in the file, the request notice first,
            // written there before the file was admitted at all.
            assert!(done.stderr.is_empty());
            assert!(done.stdout.contains("step 1: write_file requested"));
            let requested = position(&after, REQUESTED);
            assert!(requested < position(&after, ADMITTED));
            assert!(position(&after, ADMITTED) < position(&after, CONFIRMED));
            after.clone()
        };
        for claim in UNCHANGED_CLAIMS.iter().chain(&PREMATURE_CLAIMS) {
            assert!(!messages.contains(claim), "{stream}: {claim}\n{messages}");
            assert!(!after.contains(claim), "{stream}: {claim}\n{after}");
        }
        let records = rig.records();
        assert_eq!(every_write_denied(&records), 1, "{stream}");
        assert!(
            matches!(
                startup_chain(&rig.log(), &agent_id(&records)),
                Ok(StartupChain::Valid { write: true, .. })
            ),
            "{stream}"
        );
    }
}
