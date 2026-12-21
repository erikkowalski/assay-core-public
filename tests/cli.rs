//! Tests of the real `assay` program, run as a separate process.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;

use common::*;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::sync::oneshot;

fn write_config(dir: &Path, audit_log: &Path, models: &[(&str, String)]) -> PathBuf {
    let path = dir.join("assay.json");
    std::fs::write(&path, config_json(audit_log, models)).unwrap();
    path
}

fn assay_command(config: &Path, model: &str) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_assay"));
    command
        .args(["run", "--config"])
        .arg(config)
        .args(["--model", model, "--prompt", "Say hello"])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    command
}

fn spawn_assay(config: &Path, model: &str) -> Child {
    assay_command(config, model).spawn().unwrap()
}

/// Collects a child's stdout on a background thread so the test can watch it live.
fn capture_stdout(child: &mut Child) -> Arc<Mutex<Vec<u8>>> {
    capture_stdout_joined(child).0
}

/// Like `capture_stdout`, but also returns the reader thread. Once the process has exited
/// its end of the pipe is closed, so the thread ends; `reader_finished` waits for that.
fn capture_stdout_joined(child: &mut Child) -> (Arc<Mutex<Vec<u8>>>, std::thread::JoinHandle<()>) {
    capture_pipe_joined(child.stdout.take().unwrap())
}

/// The same for a child's stderr.
fn capture_stderr_joined(child: &mut Child) -> (Arc<Mutex<Vec<u8>>>, std::thread::JoinHandle<()>) {
    capture_pipe_joined(child.stderr.take().unwrap())
}

fn capture_pipe_joined(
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

/// Overall deadline for the reader thread to see the end of the output.
const READER_LIMIT: Duration = Duration::from_secs(5);

/// Waits until the reader thread has seen the end of the output, so the captured bytes are
/// complete. It polls `is_finished` instead of blocking in `join`, so a stuck reader fails
/// the test at `READER_LIMIT` and is simply left behind (a plain thread, not a Tokio blocking
/// task, so it cannot delay the end of the test run). A reader that panicked fails the test too.
async fn reader_finished(reader: std::thread::JoinHandle<()>) {
    let deadline = Instant::now() + READER_LIMIT;
    while !reader.is_finished() {
        assert!(
            Instant::now() < deadline,
            "the output reader did not finish within {READER_LIMIT:?}"
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert!(reader.join().is_ok(), "the output reader thread panicked");
}

/// Waits for the child to exit without blocking the async runtime.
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

/// Sends SIGINT, which is what Ctrl-C in a terminal does.
#[cfg(unix)]
fn interrupt(child: &Child) -> Instant {
    let at = Instant::now();
    let status = Command::new("kill")
        .args(["-INT", &child.id().to_string()])
        .status()
        .unwrap();
    assert!(status.success());
    at
}

#[cfg(unix)]
#[tokio::test]
async fn ctrl_c_mid_stream_stops_the_program_promptly_and_is_recorded() {
    let (closed_tx, closed_rx) = oneshot::channel();
    let server = serve(|mut stream| async move {
        read_request(&mut stream).await;
        send(&mut stream, STREAM_HEADERS).await;
        send(&mut stream, &chunk(&token("Hello"))).await;
        // Never finish: only Ctrl-C can end this request.
        wait_for_close(&mut stream).await;
        closed_tx.send(Instant::now()).unwrap();
    })
    .await;
    let dir = temp_dir("cli-cancel");
    let audit = dir.join("audit.jsonl");
    let config = write_config(&dir, &audit, &[("local", server.addr.to_string())]);
    let mut child = spawn_assay(&config, "local");
    let stdout = capture_stdout(&mut child);

    let deadline = Instant::now() + Duration::from_secs(10);
    while !String::from_utf8_lossy(&stdout.lock().unwrap()).contains("Hello") {
        assert!(Instant::now() < deadline, "no streamed text from assay");
        tokio::time::sleep(Duration::from_millis(10)).await;
    }

    let interrupted_at = interrupt(&child);
    let code = wait_exit(&mut child, Duration::from_secs(1)).await;
    assert_eq!(code, Some(130), "cancelled runs exit with 130");

    let closed_at = within(Duration::from_secs(1), closed_rx).await.unwrap();
    assert!(closed_at.duration_since(interrupted_at) < Duration::from_secs(1));

    let records = audit_records(&audit);
    assert_eq!(records.len(), 2);
    assert_eq!(records[0]["decision"], "allow");
    assert_eq!(records[1]["outcome"], "cancelled");
}

#[cfg(unix)]
#[tokio::test]
async fn ctrl_c_before_the_first_text_is_recorded() {
    let (requested_tx, requested_rx) = oneshot::channel();
    let server = serve(|mut stream| async move {
        read_request(&mut stream).await;
        send(&mut stream, STREAM_HEADERS).await;
        // No text, as when the model is still loading.
        requested_tx.send(()).unwrap();
        wait_for_close(&mut stream).await;
    })
    .await;
    let dir = temp_dir("cli-cancel-early");
    let audit = dir.join("audit.jsonl");
    let config = write_config(&dir, &audit, &[("local", server.addr.to_string())]);
    let mut child = spawn_assay(&config, "local");
    within(Duration::from_secs(10), requested_rx).await.unwrap();

    interrupt(&child);
    assert_eq!(
        wait_exit(&mut child, Duration::from_secs(1)).await,
        Some(130)
    );
    let records = audit_records(&audit);
    assert_eq!(records[1]["outcome"], "cancelled");
    assert_eq!(records[1]["output_bytes"], 0);
}

#[cfg(unix)]
#[tokio::test]
async fn ctrl_c_works_even_when_nobody_reads_the_output() {
    let (requested_tx, requested_rx) = oneshot::channel();
    let server = serve(|mut stream| async move {
        read_request(&mut stream).await;
        send(&mut stream, STREAM_HEADERS).await;
        requested_tx.send(()).unwrap();
        // About 1 MB of text: far more than an unread pipe can hold (64 KB), so the
        // program's writes to stdout get stuck. This loop stops when assay stops
        // reading from the socket or closes it.
        let piece = chunk(&token(&"x".repeat(1000)));
        for _ in 0..1000 {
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
    let dir = temp_dir("cli-blocked-stdout");
    let audit = dir.join("audit.jsonl");
    let config = write_config(&dir, &audit, &[("local", server.addr.to_string())]);
    // stdout is a pipe that this test never reads.
    let mut child = spawn_assay(&config, "local");
    within(Duration::from_secs(10), requested_rx).await.unwrap();
    tokio::time::sleep(Duration::from_millis(500)).await; // let the pipe fill up

    interrupt(&child);
    assert_eq!(
        wait_exit(&mut child, Duration::from_secs(1)).await,
        Some(130)
    );
    assert_eq!(audit_records(&audit)[1]["outcome"], "cancelled");
}

#[tokio::test]
async fn completed_run_prints_the_answer_exits_zero_and_ignores_proxy_settings() {
    let server = serve(|mut stream| async move {
        read_request(&mut stream).await;
        send(&mut stream, STREAM_HEADERS).await;
        send(&mut stream, &chunk(&token("Hello world"))).await;
        send(&mut stream, &chunk(DONE)).await;
        send(&mut stream, LAST_CHUNK).await;
    })
    .await;
    // A second fake server posing as a proxy. If assay honoured proxy settings, it
    // would connect here instead.
    let proxy = serve(|_stream| async {}).await;
    let proxy_url = format!("http://{}", proxy.addr);

    let dir = temp_dir("cli-ok");
    let audit = dir.join("audit.jsonl");
    let config = write_config(&dir, &audit, &[("local", server.addr.to_string())]);
    let mut command = assay_command(&config, "local");
    for name in [
        "HTTP_PROXY",
        "http_proxy",
        "HTTPS_PROXY",
        "https_proxy",
        "ALL_PROXY",
        "all_proxy",
    ] {
        command.env(name, &proxy_url);
    }
    command.env_remove("NO_PROXY").env_remove("no_proxy");
    let mut child = command.spawn().unwrap();
    let (stdout, reader) = capture_stdout_joined(&mut child);
    assert_eq!(
        wait_exit(&mut child, Duration::from_secs(10)).await,
        Some(0)
    );
    reader_finished(reader).await;
    assert_eq!(
        String::from_utf8_lossy(&stdout.lock().unwrap()),
        "Hello world\n"
    );
    assert_eq!(audit_records(&audit)[1]["outcome"], "completed");
    assert_eq!(server.connections(), 1);
    assert_eq!(proxy.connections(), 0);
}

#[tokio::test]
async fn denied_run_exits_one_without_connecting() {
    let server = serve(|_stream| async {}).await;
    let dir = temp_dir("cli-deny");
    let audit = dir.join("audit.jsonl");
    let config = write_config(
        &dir,
        &audit,
        &[("local", format!("localhost:{}", server.addr.port()))],
    );
    let mut child = spawn_assay(&config, "local");
    assert_eq!(
        wait_exit(&mut child, Duration::from_secs(10)).await,
        Some(1)
    );
    assert_eq!(server.connections(), 0);
    assert_eq!(audit_records(&audit)[0]["decision"], "deny");
}

#[tokio::test]
async fn separate_processes_get_distinct_root_ids() {
    // Infrastructure C: each process reads its own 128-bit prefix and starts its counter at 0.
    let dir = temp_dir("cli-ids");
    let mut ids = Vec::new();
    for run in ["first", "second"] {
        let audit = dir.join(format!("{run}.jsonl"));
        // A host name is never resolved: the model is denied and nothing connects.
        let config = write_config(&dir, &audit, &[("local", "localhost:1".to_owned())]);
        let mut child = spawn_assay(&config, "local");
        assert_eq!(
            wait_exit(&mut child, Duration::from_secs(10)).await,
            Some(1)
        );
        let records = audit_records(&audit);
        assert_eq!(records[0]["decision"], "deny");
        ids.push(records[0]["request_id"].as_str().unwrap().to_owned());
    }
    let parts: Vec<(&str, &str)> = ids.iter().filter_map(|id| id.split_once('-')).collect();
    assert_eq!(parts.len(), 2, "{ids:?}");
    for (prefix, counter) in &parts {
        assert_eq!(prefix.len(), 32, "{ids:?}");
        assert!(
            prefix
                .bytes()
                .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
        );
        assert_eq!(*counter, "0", "{ids:?}");
    }
    assert_ne!(
        parts[0].0, parts[1].0,
        "two processes drew the same prefix: {ids:?}"
    );
}

#[tokio::test]
async fn unwritable_audit_log_refuses_without_connecting() {
    let server = serve(|_stream| async {}).await;
    let dir = temp_dir("cli-audit");
    // The audit path is a directory, so it cannot be opened as a file.
    let config = write_config(&dir, &dir, &[("local", server.addr.to_string())]);
    let mut child = spawn_assay(&config, "local");
    assert_eq!(
        wait_exit(&mut child, Duration::from_secs(10)).await,
        Some(1)
    );
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert_eq!(server.connections(), 0);
}

#[tokio::test]
async fn bad_arguments_and_missing_config_exit_two() {
    let mut child = Command::new(env!("CARGO_BIN_EXE_assay"))
        .args(["run", "--model", "local"])
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    assert_eq!(
        wait_exit(&mut child, Duration::from_secs(10)).await,
        Some(2)
    );

    let dir = temp_dir("cli-noconfig");
    let mut child = spawn_assay(&dir.join("missing.json"), "local");
    assert_eq!(
        wait_exit(&mut child, Duration::from_secs(10)).await,
        Some(2)
    );
}

// ---- assay compare ----

fn compare_command(config: &Path, models: &str) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_assay"));
    command
        .args(["compare", "--config"])
        .arg(config)
        .args(["--models", models, "--prompt", "Say hello"])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    command
}

/// A server that sends `text` in pieces of `piece_len` bytes and then finishes.
fn answering_server_text(
    text: String,
    piece_len: usize,
) -> impl std::future::Future<Output = FakeServer> {
    serve(move |mut stream| async move {
        read_request(&mut stream).await;
        send(&mut stream, STREAM_HEADERS).await;
        let mut rest = text.as_str();
        while !rest.is_empty() {
            // Pieces end on a character boundary (a piece may be a little longer than asked).
            let mut cut = piece_len.min(rest.len());
            while !rest.is_char_boundary(cut) {
                cut += 1;
            }
            let (piece, tail) = rest.split_at(cut);
            if tokio::io::AsyncWriteExt::write_all(&mut stream, chunk(&token(piece)).as_bytes())
                .await
                .is_err()
            {
                return;
            }
            rest = tail;
        }
        send(&mut stream, &chunk(DONE)).await;
        send(&mut stream, LAST_CHUNK).await;
    })
}

#[cfg(unix)]
#[tokio::test]
async fn compare_ctrl_c_with_two_models_running_exits_130_and_closes_both() {
    let mut closed = Vec::new();
    let mut servers = Vec::new();
    for _ in 0..2 {
        let (closed_tx, closed_rx) = oneshot::channel();
        closed.push(closed_rx);
        servers.push(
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
    let dir = temp_dir("cli-compare-cancel");
    let audit = dir.join("audit.jsonl");
    let config = write_config(
        &dir,
        &audit,
        &[
            ("a", servers[0].addr.to_string()),
            ("b", servers[1].addr.to_string()),
        ],
    );
    let mut child = compare_command(&config, "a,b").spawn().unwrap();
    // Wait until both servers have the request, then a little for text to arrive.
    let deadline = Instant::now() + Duration::from_secs(10);
    while servers.iter().any(|s| s.connections() == 0) {
        assert!(
            Instant::now() < deadline,
            "assay did not connect to both models"
        );
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    tokio::time::sleep(Duration::from_millis(300)).await;

    let interrupted_at = interrupt(&child);
    assert_eq!(
        wait_exit(&mut child, Duration::from_secs(1)).await,
        Some(130)
    );
    for rx in closed {
        let closed_at = within(Duration::from_secs(1), rx).await.unwrap();
        assert!(closed_at.duration_since(interrupted_at) < Duration::from_secs(1));
    }
    let records = audit_records(&audit);
    assert_eq!(records.len(), 4);
    let outcomes: Vec<_> = records.iter().filter(|r| r["event"] == "outcome").collect();
    assert_eq!(outcomes.len(), 2);
    for outcome in &outcomes {
        assert_eq!(outcome["outcome"], "cancelled");
        assert_eq!(outcome["compare_id"], records[0]["compare_id"]);
    }
}

#[cfg(unix)]
#[tokio::test]
async fn compare_ctrl_c_works_while_the_final_printing_is_blocked() {
    // About 400 KB of answers, far more than an unread pipe holds (64 KB), so printing
    // gets stuck. Piece size is large to keep the fake servers quick.
    let one = answering_server_text("a".repeat(200_000), 10_000).await;
    let two = answering_server_text("b".repeat(200_000), 10_000).await;
    let dir = temp_dir("cli-compare-blocked-print");
    let audit = dir.join("audit.jsonl");
    let config = write_config(
        &dir,
        &audit,
        &[("a", one.addr.to_string()), ("b", two.addr.to_string())],
    );
    // stdout is a pipe this test never reads.
    let mut child = compare_command(&config, "a,b").spawn().unwrap();
    // Both models are recorded as completed before anything is printed.
    let deadline = Instant::now() + Duration::from_secs(10);
    while audit_records(&audit)
        .iter()
        .filter(|r| r["event"] == "outcome")
        .count()
        < 2
    {
        assert!(Instant::now() < deadline, "models did not finish");
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    tokio::time::sleep(Duration::from_millis(500)).await; // let the pipe fill up

    interrupt(&child);
    assert_eq!(
        wait_exit(&mut child, Duration::from_secs(1)).await,
        Some(130),
        "Ctrl-C while answers are being printed exits 130"
    );
    for record in audit_records(&audit)
        .iter()
        .filter(|r| r["event"] == "outcome")
    {
        assert_eq!(record["outcome"], "completed");
    }
}

#[tokio::test]
async fn compare_prints_sections_and_a_table_and_exits_zero() {
    let one = answering_server_text("First answer".to_owned(), 5).await;
    let two = answering_server_text("Second answer".to_owned(), 5).await;
    let dir = temp_dir("cli-compare-ok");
    let audit = dir.join("audit.jsonl");
    let config = write_config(
        &dir,
        &audit,
        &[("one", one.addr.to_string()), ("two", two.addr.to_string())],
    );
    // Requested in the opposite order to the config's alphabetical order.
    let mut child = compare_command(&config, "two,one").spawn().unwrap();
    let (stdout, reader) = capture_stdout_joined(&mut child);
    assert_eq!(
        wait_exit(&mut child, Duration::from_secs(10)).await,
        Some(0)
    );
    reader_finished(reader).await;
    let text = String::from_utf8_lossy(&stdout.lock().unwrap()).to_string();
    let two_at = text.find("== two ==\nSecond answer\n").unwrap();
    let one_at = text.find("== one ==\nFirst answer\n").unwrap();
    assert!(two_at < one_at, "sections follow --models order:\n{text}");
    let table_at = text.find("model  outcome").unwrap();
    assert!(table_at > one_at);
    assert!(text[table_at..].contains("two    completed"));
    assert!(text[table_at..].contains("one    completed"));
    assert_eq!(one.connections() + two.connections(), 2);
}

#[tokio::test]
async fn compare_progress_lines_for_fast_models_reach_stderr() {
    // Both servers answer at once, so the whole compare ends within the first 100 ms
    // progress tick: before the final catch-up this printed no progress lines at all.
    let one = answering_server_text("First".to_owned(), 5).await;
    let two = answering_server_text("Second".to_owned(), 5).await;
    let dir = temp_dir("cli-compare-progress");
    let audit = dir.join("audit.jsonl");
    let config = write_config(
        &dir,
        &audit,
        &[("one", one.addr.to_string()), ("two", two.addr.to_string())],
    );
    let mut child = compare_command(&config, "one,two").spawn().unwrap();
    let (stderr, reader) = capture_stderr_joined(&mut child);
    assert_eq!(
        wait_exit(&mut child, Duration::from_secs(10)).await,
        Some(0)
    );
    // A plain reader thread, waited for with a bounded poll (as for stdout): a pipe that
    // stayed open fails the test at `READER_LIMIT` and cannot hold up the end of the run.
    reader_finished(reader).await;
    let text = String::from_utf8_lossy(&stderr.lock().unwrap()).to_string();
    for name in ["one", "two"] {
        assert_eq!(
            text.matches(&format!("assay: {name}: first text after "))
                .count(),
            1,
            "{text:?}"
        );
        assert_eq!(
            text.matches(&format!("assay: {name}: completed (")).count(),
            1,
            "{text:?}"
        );
    }
}

#[tokio::test]
async fn compare_with_a_denied_model_exits_one_but_still_runs_the_other() {
    let good = answering_server_text("Fine".to_owned(), 4).await;
    let dir = temp_dir("cli-compare-denied");
    let audit = dir.join("audit.jsonl");
    let config = write_config(
        &dir,
        &audit,
        &[
            ("good", good.addr.to_string()),
            ("bad", format!("localhost:{}", good.addr.port())),
        ],
    );
    let mut child = compare_command(&config, "good,bad").spawn().unwrap();
    let (stdout, reader) = capture_stdout_joined(&mut child);
    assert_eq!(
        wait_exit(&mut child, Duration::from_secs(10)).await,
        Some(1)
    );
    reader_finished(reader).await;
    let text = String::from_utf8_lossy(&stdout.lock().unwrap()).to_string();
    assert!(text.contains("== good ==\nFine\n"), "{text}");
    assert!(
        text.contains("== bad ==\n(denied: address is not an IP:port literal)\n"),
        "{text}"
    );
    assert_eq!(good.connections(), 1);
}

#[tokio::test]
async fn compare_bad_arguments_exit_two_without_connecting() {
    let server = serve(|_stream| async {}).await;
    let dir = temp_dir("cli-compare-args");
    let audit = dir.join("audit.jsonl");
    let config = write_config(
        &dir,
        &audit,
        &[
            ("a", server.addr.to_string()),
            ("b", server.addr.to_string()),
            ("c", server.addr.to_string()),
            ("d", server.addr.to_string()),
            ("e", server.addr.to_string()),
        ],
    );
    let cases: [(&str, Option<&str>); 6] = [
        ("one model", Some("a")),
        ("five models", Some("a,b,c,d,e")),
        ("repeated name", Some("a,a")),
        ("empty name", Some("a,,b")),
        ("trailing comma", Some("a,b,")),
        ("missing --models", None),
    ];
    for (label, models) in cases {
        let mut command = Command::new(env!("CARGO_BIN_EXE_assay"));
        command.args(["compare", "--config"]).arg(&config);
        if let Some(models) = models {
            command.args(["--models", models]);
        }
        command
            .args(["--prompt", "hi"])
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        let mut child = command.spawn().unwrap();
        assert_eq!(
            wait_exit(&mut child, Duration::from_secs(10)).await,
            Some(2),
            "{label}"
        );
    }
    // Missing --prompt.
    let mut child = Command::new(env!("CARGO_BIN_EXE_assay"))
        .args(["compare", "--config"])
        .arg(&config)
        .args(["--models", "a,b"])
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    assert_eq!(
        wait_exit(&mut child, Duration::from_secs(10)).await,
        Some(2),
        "missing --prompt"
    );
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert_eq!(server.connections(), 0);
    assert!(
        audit_records(&audit).is_empty(),
        "bad arguments record nothing"
    );
}

#[cfg(unix)]
#[tokio::test]
async fn compare_ctrl_c_works_when_nobody_reads_stderr() {
    // Progress lines include the model name. With 40 KB names, the two "first text"
    // lines (about 80 KB) are more than an unread pipe holds (64 KB), so stderr really
    // does block while both models are still running.
    let name_a = format!("a{}", "x".repeat(40_000));
    let name_b = format!("b{}", "x".repeat(40_000));
    let mut closed = Vec::new();
    let mut servers = Vec::new();
    for _ in 0..2 {
        let (closed_tx, closed_rx) = oneshot::channel();
        closed.push(closed_rx);
        servers.push(
            serve(|mut stream| async move {
                read_request(&mut stream).await;
                send(&mut stream, STREAM_HEADERS).await;
                send(&mut stream, &chunk(&token("Hello"))).await;
                wait_for_close(&mut stream).await;
                closed_tx.send(()).unwrap();
            })
            .await,
        );
    }
    let dir = temp_dir("cli-compare-blocked-stderr");
    let audit = dir.join("audit.jsonl");
    let config = write_config(
        &dir,
        &audit,
        &[
            (&name_a, servers[0].addr.to_string()),
            (&name_b, servers[1].addr.to_string()),
        ],
    );
    // stdout and stderr are pipes this test never reads.
    let mut child = compare_command(&config, &format!("{name_a},{name_b}"))
        .spawn()
        .unwrap();
    let deadline = Instant::now() + Duration::from_secs(10);
    while servers.iter().any(|s| s.connections() == 0) {
        assert!(
            Instant::now() < deadline,
            "assay did not connect to both models"
        );
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    tokio::time::sleep(Duration::from_millis(700)).await; // progress ticks; stderr fills

    interrupt(&child);
    assert_eq!(
        wait_exit(&mut child, Duration::from_secs(1)).await,
        Some(130),
        "Ctrl-C with stderr blocked exits 130"
    );
    for rx in closed {
        within(Duration::from_secs(1), rx).await.unwrap();
    }
    let outcomes: Vec<_> = audit_records(&audit)
        .into_iter()
        .filter(|r| r["event"] == "outcome")
        .collect();
    assert_eq!(outcomes.len(), 2);
    assert!(outcomes.iter().all(|o| o["outcome"] == "cancelled"));
}

/// The real programs, with a model that sends ESC, DEL, a C1 control and CR: nothing a
/// terminal would obey may reach stdout, for `run` and for `compare`.
#[tokio::test]
async fn run_and_compare_never_print_control_characters() {
    let hostile = "hello \u{1b}[2J\u{1b}]0;pwned\u{7}\u{9b}31m\r bye";
    // Piece lengths 4, 5 and 6 never cut the two-byte U+009B (bytes 20..22) in half, but do cut
    // the escape sequences in the middle.
    let one = answering_server_text(hostile.to_owned(), 4).await;
    let two = answering_server_text(hostile.to_owned(), 5).await;
    let solo = answering_server_text(hostile.to_owned(), 6).await;
    let dir = temp_dir("cli-sanitize");
    let audit = dir.join("audit.jsonl");
    let config = write_config(
        &dir,
        &audit,
        &[
            ("one", one.addr.to_string()),
            ("two", two.addr.to_string()),
            ("solo", solo.addr.to_string()),
        ],
    );
    let check = |label: &str, bytes: &[u8]| {
        // Strict: invalid UTF-8 (for example a raw 0x9b byte) fails here rather than being
        // quietly replaced.
        let text = String::from_utf8(bytes.to_vec())
            .unwrap_or_else(|_| panic!("{label} printed invalid UTF-8: {bytes:?}"));
        assert!(
            !text
                .chars()
                .any(|c| c.is_control() && c != '\n' && c != '\t'),
            "{label} printed a control character: {text:?}"
        );
        assert!(
            text.contains("\\x1b[2J\\x1b]0;pwned\\x07\\u{9b}31m\\x0d bye"),
            "{label}: {text}"
        );
    };
    let mut run_child = assay_command(&config, "solo").spawn().unwrap();
    let (run_out, run_reader) = capture_stdout_joined(&mut run_child);
    assert_eq!(
        wait_exit(&mut run_child, Duration::from_secs(10)).await,
        Some(0)
    );
    let mut compare_child = compare_command(&config, "one,two").spawn().unwrap();
    let (compare_out, compare_reader) = capture_stdout_joined(&mut compare_child);
    assert_eq!(
        wait_exit(&mut compare_child, Duration::from_secs(10)).await,
        Some(0)
    );
    reader_finished(run_reader).await;
    reader_finished(compare_reader).await;
    check("run", &run_out.lock().unwrap());
    check("compare", &compare_out.lock().unwrap());
}

/// A failure reason chosen by the server (with DEL and a C1 control in it) must reach the
/// real stderr as visible text, while the audit log keeps the reason as decoded.
#[tokio::test]
async fn failure_messages_on_stderr_never_contain_control_characters() {
    let server = serve(|mut stream| async move {
        read_request(&mut stream).await;
        send(&mut stream, STREAM_HEADERS).await;
        send(
            &mut stream,
            &chunk("data: {\"error\":{\"message\":\"bad\\u009b31m\\u007fend\"}}\n\n"),
        )
        .await;
        wait_for_close(&mut stream).await;
    })
    .await;
    let dir = temp_dir("cli-stderr");
    let audit = dir.join("audit.jsonl");
    let config = write_config(&dir, &audit, &[("local", server.addr.to_string())]);
    let mut child = spawn_assay(&config, "local");
    assert_eq!(
        within(
            Duration::from_secs(15),
            wait_exit(&mut child, Duration::from_secs(10))
        )
        .await,
        Some(1)
    );
    // The process has exited, so its end of the pipe is closed and the read ends at once;
    // it still runs on a blocking thread under a time limit, so a mistake fails, not hangs.
    let mut pipe = child.stderr.take().unwrap();
    let stderr = within(
        Duration::from_secs(5),
        tokio::task::spawn_blocking(move || {
            let mut bytes = Vec::new();
            let _ = pipe.read_to_end(&mut bytes);
            bytes
        }),
    )
    .await
    .unwrap();
    let text = String::from_utf8(stderr.clone())
        .unwrap_or_else(|_| panic!("stderr was not valid UTF-8: {stderr:?}"));
    assert!(
        !text
            .chars()
            .any(|c| c.is_control() && c != '\n' && c != '\t'),
        "{text:?}"
    );
    assert!(text.contains("\\u{9b}31m\\x7fend"), "{text}");
    let outcome = audit_records(&audit)
        .into_iter()
        .find(|r| r["event"] == "outcome")
        .unwrap();
    assert_eq!(outcome["outcome"], "failed");
    assert!(
        outcome["reason"]
            .as_str()
            .unwrap()
            .contains("bad\u{9b}31m\u{7f}end"),
        "{outcome}"
    );
}

/// Characters that are not control characters but must still be shown as text.
const HAZARDS_SENT: &str = "pay\u{202e}gpj.exe\u{200b}\u{2028}\u{e0041} bye";
const HAZARDS_SHOWN: &str = "pay\\u{202e}gpj.exe\\u{200b}\\u{2028}\\u{e0041} bye";

/// True if `text` has a character the display must have escaped.
fn has_hidden_character(text: &str) -> bool {
    text.chars().any(|c| {
        (c.is_control() && c != '\n' && c != '\t')
            || matches!(c, '\u{202A}'..='\u{202E}' | '\u{2066}'..='\u{2069}' | '\u{200B}' | '\u{2028}' | '\u{2029}' | '\u{E0000}'..='\u{E007F}')
    })
}

#[cfg(unix)]
#[tokio::test]
async fn run_and_compare_never_print_bidi_zero_width_or_tag_characters() {
    let one = answering_server_text(HAZARDS_SENT.to_owned(), 4).await;
    let two = answering_server_text(HAZARDS_SENT.to_owned(), 5).await;
    let solo = answering_server_text(HAZARDS_SENT.to_owned(), 6).await;
    let dir = temp_dir("cli-unicode");
    let audit = dir.join("audit.jsonl");
    let config = write_config(
        &dir,
        &audit,
        &[
            ("one", one.addr.to_string()),
            ("two", two.addr.to_string()),
            ("solo", solo.addr.to_string()),
        ],
    );
    let check = |label: &str, bytes: &[u8]| {
        let text = String::from_utf8(bytes.to_vec())
            .unwrap_or_else(|_| panic!("{label} printed invalid UTF-8: {bytes:?}"));
        assert!(
            !has_hidden_character(&text),
            "{label} printed a hidden character: {text:?}"
        );
        assert!(text.contains(HAZARDS_SHOWN), "{label}: {text}");
    };
    let mut run_child = assay_command(&config, "solo").spawn().unwrap();
    let (run_out, run_reader) = capture_stdout_joined(&mut run_child);
    assert_eq!(
        within(
            Duration::from_secs(15),
            wait_exit(&mut run_child, Duration::from_secs(10))
        )
        .await,
        Some(0)
    );
    let mut compare_child = compare_command(&config, "one,two").spawn().unwrap();
    let (compare_out, compare_reader) = capture_stdout_joined(&mut compare_child);
    assert_eq!(
        within(
            Duration::from_secs(15),
            wait_exit(&mut compare_child, Duration::from_secs(10))
        )
        .await,
        Some(0)
    );
    reader_finished(run_reader).await;
    reader_finished(compare_reader).await;
    check("run", &run_out.lock().unwrap());
    check("compare", &compare_out.lock().unwrap());
    // The audit log keeps the raw byte count (the bytes sent, not the longer text shown).
    let sent = HAZARDS_SENT.len();
    assert!(
        audit_records(&audit)
            .iter()
            .filter(|r| r["event"] == "outcome" && r["outcome"] == "completed")
            .all(|r| r["output_bytes"] == sent)
    );
}

#[cfg(unix)]
#[tokio::test]
async fn a_failure_message_with_bidi_and_tag_characters_reaches_stderr_as_text() {
    let server = serve(|mut stream| async move {
        read_request(&mut stream).await;
        send(&mut stream, STREAM_HEADERS).await;
        // On the wire the JSON writes U+202E as \u202e and U+E0041 as a surrogate pair.
        send(
            &mut stream,
            &chunk("data: {\"error\":{\"message\":\"bad\\u202eend\\udb40\\udc41\"}}\n\n"),
        )
        .await;
        wait_for_close(&mut stream).await;
    })
    .await;
    let dir = temp_dir("cli-stderr-unicode");
    let audit = dir.join("audit.jsonl");
    let config = write_config(&dir, &audit, &[("local", server.addr.to_string())]);
    let mut child = spawn_assay(&config, "local");
    assert_eq!(
        within(
            Duration::from_secs(15),
            wait_exit(&mut child, Duration::from_secs(10))
        )
        .await,
        Some(1)
    );
    let mut pipe = child.stderr.take().unwrap();
    let stderr = within(
        Duration::from_secs(5),
        tokio::task::spawn_blocking(move || {
            let mut bytes = Vec::new();
            let _ = pipe.read_to_end(&mut bytes);
            bytes
        }),
    )
    .await
    .unwrap();
    let text = String::from_utf8(stderr.clone())
        .unwrap_or_else(|_| panic!("stderr was not valid UTF-8: {stderr:?}"));
    assert!(!has_hidden_character(&text), "{text:?}");
    assert!(text.contains("bad\\u{202e}end\\u{e0041}"), "{text}");
    let outcome = audit_records(&audit)
        .into_iter()
        .find(|r| r["event"] == "outcome")
        .unwrap();
    assert!(
        outcome["reason"]
            .as_str()
            .unwrap()
            .contains("bad\u{202e}end\u{e0041}"),
        "{outcome}"
    );
}
