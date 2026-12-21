//! Tests of the real `assay agent --dry-run` program (Task 9, slice 2, experimental).
//! It must simulate every answer and execute nothing, whatever the model asks for.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;

use common::*;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

fn write_config(dir: &Path, audit_log: &Path, address: &str) -> PathBuf {
    let path = dir.join("assay.json");
    std::fs::write(
        &path,
        config_json(audit_log, &[("local", address.to_owned())]),
    )
    .unwrap();
    path
}

fn agent(config: &Path, rest: &[&str]) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_assay"));
    command
        .arg("agent")
        .arg("--config")
        .arg(config)
        .args(["--model", "local", "--task", "Fix the bug"])
        .args(rest)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    command
}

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

async fn wait_exit(child: &mut Child, limit: Duration) -> Option<i32> {
    let deadline = Instant::now() + limit;
    loop {
        if let Some(status) = child.try_wait().unwrap() {
            return status.code();
        }
        if Instant::now() > deadline {
            let _ = child.kill();
            panic!("assay did not exit within {limit:?}");
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

async fn finished(reader: std::thread::JoinHandle<()>) {
    let deadline = Instant::now() + Duration::from_secs(5);
    while !reader.is_finished() {
        assert!(
            Instant::now() < deadline,
            "the output reader did not finish"
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    reader.join().unwrap();
}

struct Done {
    code: Option<i32>,
    stdout: String,
    stderr: String,
}

async fn run_to_end(mut command: Command) -> Done {
    let mut child = command.spawn().unwrap();
    let (stdout, out_reader) = capture(child.stdout.take().unwrap());
    let (stderr, err_reader) = capture(child.stderr.take().unwrap());
    let code = wait_exit(&mut child, Duration::from_secs(20)).await;
    finished(out_reader).await;
    finished(err_reader).await;
    let text =
        |buffer: &Arc<Mutex<Vec<u8>>>| String::from_utf8(buffer.lock().unwrap().clone()).unwrap();
    Done {
        code,
        stdout: text(&stdout),
        stderr: text(&stderr),
    }
}

fn action(value: serde_json::Value) -> Scripted {
    Scripted::Reply(value.to_string())
}

#[tokio::test]
async fn the_dry_run_simulates_every_answer_and_executes_nothing() {
    let dir = temp_dir("agent-cli-ok");
    let existing = dir.join("existing.txt");
    std::fs::write(&existing, "original").unwrap();
    let written = dir.join("written-by-model.txt");
    let marker = dir.join("marker-from-command");
    let server = serve_script(vec![
        action(serde_json::json!({"action":"read_file","path":existing.to_str().unwrap()})),
        action(serde_json::json!({"action":"write_file","path":written.to_str().unwrap(),"content":"x"})),
        action(serde_json::json!({"action":"run_command","argv":["/usr/bin/touch", marker.to_str().unwrap()]})),
        action(serde_json::json!({"action":"finish","summary":"nothing really happened"})),
    ])
    .await;
    let audit = dir.join("audit.jsonl");
    let config = write_config(&dir, &audit, &server.addr.to_string());
    let done = run_to_end(agent(&config, &["--dry-run"])).await;

    assert_eq!(done.code, Some(0), "stderr: {}", done.stderr);
    assert_eq!(
        done.stdout.matches("NOT executed").count(),
        3,
        "{}",
        done.stdout
    );
    assert!(
        done.stdout
            .contains("step 4: finish: \"nothing really happened\""),
        "{}",
        done.stdout
    );
    // Said plainly and early, and again at the end.
    assert!(done.stderr.contains("EXPERIMENTAL"), "{}", done.stderr);
    assert!(
        done.stderr
            .contains("does not mean Offline Mode's security boundary is complete or approved")
    );
    assert!(
        done.stderr.contains("dry run: nothing was executed"),
        "{}",
        done.stderr
    );
    assert!(
        done.stderr
            .contains("valid actions parsed: 4 (none executed)"),
        "{}",
        done.stderr
    );
    // Nothing happened on disk.
    assert_eq!(std::fs::read_to_string(&existing).unwrap(), "original");
    assert!(!written.exists() && !marker.exists());
    // The audit log has the session's records, and every action record says "parsed only".
    let records = audit_records(&audit);
    assert_eq!(records.len(), 13);
    // The last is the session's one end record, written before the program said it finished.
    assert_eq!(records[12]["event"], "agent_end");
    assert_eq!(records[12]["end"], "finished");
    let actions: Vec<_> = records
        .iter()
        .filter(|r| r["event"] == "agent_action")
        .collect();
    assert_eq!(actions.len(), 4);
    assert!(actions.iter().all(|r| r["status"] == "parsed_only"));
}

#[tokio::test]
async fn agent_needs_dry_run_and_refuses_without_connecting_or_recording() {
    let server = serve_script(vec![action(
        serde_json::json!({"action":"finish","summary":"x"}),
    )])
    .await;
    let dir = temp_dir("agent-cli-nodry");
    let audit = dir.join("audit.jsonl");
    let config = write_config(&dir, &audit, &server.addr.to_string());
    let done = run_to_end(agent(&config, &[])).await;
    assert_eq!(done.code, Some(2));
    assert!(done.stderr.contains("--dry-run"), "{}", done.stderr);
    assert_eq!(server.settled_connections().await, 0);
    assert!(audit_records(&audit).is_empty());
}

#[tokio::test]
async fn bad_agent_arguments_exit_two_without_connecting() {
    let server = serve_script(vec![]).await;
    let dir = temp_dir("agent-cli-args");
    let audit = dir.join("audit.jsonl");
    let config = write_config(&dir, &audit, &server.addr.to_string());
    for args in [
        vec!["agent", "--dry-run", "--task", "t"],
        vec!["agent", "--dry-run", "--model", "local"],
        vec![
            "agent",
            "--dry-run",
            "--model",
            "local",
            "--task",
            "t",
            "--yes",
        ],
        vec![
            "agent",
            "--dry-run",
            "--dry-run",
            "--model",
            "local",
            "--task",
            "t",
        ],
    ] {
        let mut command = Command::new(env!("CARGO_BIN_EXE_assay"));
        command
            .args(&args)
            .arg("--config")
            .arg(&config)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        let done = run_to_end(command).await;
        assert_eq!(done.code, Some(2), "{args:?}: {}", done.stderr);
    }
    assert_eq!(server.settled_connections().await, 0);
    assert!(audit_records(&audit).is_empty());
}

#[tokio::test]
async fn a_denied_model_exits_one_without_connecting() {
    // The model's address names a real loopback server by hostname: `localhost` is never
    // resolved, so the denial is recorded and the server sees no connection at all.
    let server = serve_script(vec![action(
        serde_json::json!({"action":"finish","summary":"never"}),
    )])
    .await;
    let dir = temp_dir("agent-cli-denied");
    let audit = dir.join("audit.jsonl");
    let config = write_config(&dir, &audit, &format!("localhost:{}", server.addr.port()));
    let done = run_to_end(agent(&config, &["--dry-run"])).await;
    assert_eq!(done.code, Some(1), "{}", done.stderr);
    assert!(done.stderr.contains("denied"), "{}", done.stderr);
    let records = audit_records(&audit);
    assert_eq!(records.len(), 2);
    assert_eq!(records[0]["decision"], "deny");
    assert_eq!(records[0]["reason"], "address is not an IP:port literal");
    assert_eq!(records[1]["event"], "agent_end");
    assert_eq!(records[1]["end"], "denied");
    assert_eq!(records[1]["requests"], 1);
    assert_eq!(server.settled_connections().await, 0);
}

#[tokio::test]
async fn a_structured_server_error_never_reaches_the_terminal_or_the_audit_log() {
    let sentinel = "SENTINEL-b83d-cli-server-error";
    let error = serde_json::json!({
        "error": {"message": sentinel, "echo": {"task": "Fix the bug", "key": "sk-SECRET-456"}}
    });
    let server = serve_script(vec![Scripted::Event(format!("data: {error}\n\n"))]).await;
    let dir = temp_dir("agent-cli-server-error");
    let audit = dir.join("audit.jsonl");
    let config = write_config(&dir, &audit, &server.addr.to_string());
    let done = run_to_end(agent(&config, &["--dry-run"])).await;
    assert_eq!(done.code, Some(1), "{}", done.stderr);
    assert!(
        done.stderr
            .contains("the server reported an error (its text is not recorded)"),
        "{}",
        done.stderr
    );
    let log = std::fs::read_to_string(&audit).unwrap();
    for text in [&done.stdout, &done.stderr, &log] {
        for forbidden in [sentinel, "Fix the bug", "sk-SECRET-456"] {
            assert!(!text.contains(forbidden), "{forbidden} in {text}");
        }
    }
    let records = audit_records(&audit);
    assert_eq!(records.len(), 3);
    assert_eq!(records[1]["outcome"], "failed");
    assert_eq!(records[2]["end"], "request_failed");
}

#[tokio::test]
async fn hitting_the_request_limit_exits_one_not_zero() {
    let script = (0..20)
        .map(|_| action(serde_json::json!({"action":"list_files","path":"."})))
        .collect();
    let server = serve_script(script).await;
    let dir = temp_dir("agent-cli-limit");
    let audit = dir.join("audit.jsonl");
    let config = write_config(&dir, &audit, &server.addr.to_string());
    let done = run_to_end(agent(&config, &["--dry-run"])).await;
    assert_eq!(done.code, Some(1), "{}", done.stderr);
    assert!(done.stderr.contains("12 requests"), "{}", done.stderr);
    assert_eq!(server.settled_connections().await, 12);
}

#[tokio::test]
async fn an_unwritable_audit_log_refuses_to_start() {
    let server = serve_script(vec![]).await;
    let dir = temp_dir("agent-cli-audit");
    let config = write_config(
        &dir,
        &dir.join("no-such-dir/audit.jsonl"),
        &server.addr.to_string(),
    );
    let done = run_to_end(agent(&config, &["--dry-run"])).await;
    assert_eq!(done.code, Some(1), "{}", done.stderr);
    assert_eq!(server.settled_connections().await, 0);
}

#[tokio::test]
async fn model_text_with_control_characters_never_reaches_the_terminal_raw() {
    let server = serve_script(vec![action(
        serde_json::json!({"action":"finish","summary":"hi\u{1b}]0;pwned\u{7}\u{202e}"}),
    )])
    .await;
    let dir = temp_dir("agent-cli-ctrl");
    let audit = dir.join("audit.jsonl");
    let config = write_config(&dir, &audit, &server.addr.to_string());
    let done = run_to_end(agent(&config, &["--dry-run"])).await;
    assert_eq!(done.code, Some(0), "{}", done.stderr);
    for text in [&done.stdout, &done.stderr] {
        assert!(
            !text
                .chars()
                .any(|c| (c.is_control() && c != '\n' && c != '\t') || c == '\u{202e}'),
            "{text:?}"
        );
    }
    assert!(done.stdout.contains("\\x1b"), "{}", done.stdout);
}

#[cfg(unix)]
#[tokio::test]
async fn ctrl_c_during_a_request_exits_130_and_records_cancelled() {
    let server = serve_script(vec![Scripted::Stall]).await;
    let dir = temp_dir("agent-cli-ctrlc");
    let audit = dir.join("audit.jsonl");
    let config = write_config(&dir, &audit, &server.addr.to_string());
    let mut child = agent(&config, &["--dry-run"]).spawn().unwrap();
    let (_out, out_reader) = capture(child.stdout.take().unwrap());
    let (_err, err_reader) = capture(child.stderr.take().unwrap());
    within(Duration::from_secs(10), async {
        while server.requests().is_empty() {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await;
    let status = Command::new("kill")
        .args(["-INT", &child.id().to_string()])
        .status()
        .unwrap();
    assert!(status.success());
    assert_eq!(
        wait_exit(&mut child, Duration::from_secs(2)).await,
        Some(130)
    );
    finished(out_reader).await;
    finished(err_reader).await;
    server.wait_until_closed_by_client(1).await;
    let records = audit_records(&audit);
    assert_eq!(records.len(), 3);
    assert_eq!(records[0]["decision"], "allow");
    assert_eq!(records[1]["outcome"], "cancelled");
    assert_eq!(records[2]["end"], "cancelled");
}
