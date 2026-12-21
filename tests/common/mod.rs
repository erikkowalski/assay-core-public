//! Test helpers: a fake OpenAI-compatible model server on 127.0.0.1, plus small
//! utilities for temporary directories and reading the audit log.
#![allow(dead_code, clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use assay_core::audit::AuditSink;
use std::future::Future;
use std::io;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};

pub struct FakeServer {
    pub addr: SocketAddr,
    connections: Arc<AtomicUsize>,
    /// Set if the handler ran past `HANDLER_LIMIT` and was cut off.
    handler_timed_out: Arc<AtomicBool>,
}

impl Drop for FakeServer {
    /// A handler that hit `HANDLER_LIMIT` means the test did not do what it set out to do,
    /// even if its own assertions passed, so dropping the server at the end of the test
    /// fails the test. (Skipped while already panicking, so the first failure stays visible.)
    fn drop(&mut self) {
        if self.handler_timed_out.load(Ordering::SeqCst) && !std::thread::panicking() {
            panic!("the fake server's handler ran past HANDLER_LIMIT and was cut off");
        }
    }
}

impl FakeServer {
    /// How many connections other than the test's own two probes this server accepted, after
    /// every connection already waiting to be accepted has been seen. A connection can
    /// succeed at the TCP level before the server's accept task has run, so the plain count
    /// can miss it. The server accepts in order and closes every connection after the first
    /// (which goes to the handler): the first probe sends a request, so the handler can
    /// finish whichever connection it got; the second probe is closed by the server, and
    /// seeing that close (under `HANDLER_LIMIT`) proves everything before it was counted.
    pub async fn stray_connections(&self) -> usize {
        // The whole probe sequence (both connects, the write and the wait for the close)
        // is one bounded wait, so a stuck connect or write fails the test instead of
        // hanging it.
        within(HANDLER_LIMIT, async {
            let mut first = TcpStream::connect(self.addr).await.unwrap();
            first
                .write_all(b"POST / HTTP/1.1\r\nContent-Length: 0\r\n\r\n")
                .await
                .unwrap();
            let mut second = TcpStream::connect(self.addr).await.unwrap();
            let mut buffer = [0_u8; 16];
            let read = second.read(&mut buffer).await;
            assert_eq!(read.unwrap_or(1), 0, "the server closes the second probe");
            drop(first);
        })
        .await;
        self.connections().saturating_sub(2)
    }

    /// How many TCP connections the server has accepted so far.
    pub fn connections(&self) -> usize {
        self.connections.load(Ordering::SeqCst)
    }

    /// A shared handle to the connection count, for checks made from other code.
    pub fn counter(&self) -> Arc<AtomicUsize> {
        Arc::clone(&self.connections)
    }
}

/// One overall deadline for everything a fake-server handler does (every write and every
/// wait for the client to close). A handler that is still going after this is dropped, so a
/// mistake in a test can never leave a server task running or waiting for ever.
pub const HANDLER_LIMIT: std::time::Duration = std::time::Duration::from_secs(30);

/// Runs `work` but fails the test instead of hanging if it takes longer than `limit`.
pub async fn within<F: Future>(limit: std::time::Duration, work: F) -> F::Output {
    match tokio::time::timeout(limit, work).await {
        Ok(output) => output,
        Err(_) => panic!("test step took longer than {limit:?}"),
    }
}

/// Starts a server on a free loopback port. The first connection is handed to
/// `handler` (under `HANDLER_LIMIT`); later connections are counted and closed.
pub async fn serve<F, Fut>(handler: F) -> FakeServer
where
    F: FnOnce(TcpStream) -> Fut + Send + 'static,
    Fut: Future<Output = ()> + Send + 'static,
{
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let connections = Arc::new(AtomicUsize::new(0));
    let counter = Arc::clone(&connections);
    let handler_timed_out = Arc::new(AtomicBool::new(false));
    let timed_out = Arc::clone(&handler_timed_out);
    tokio::spawn(async move {
        let mut handler = Some(handler);
        while let Ok((stream, _)) = listener.accept().await {
            counter.fetch_add(1, Ordering::SeqCst);
            if let Some(handler) = handler.take() {
                let timed_out = Arc::clone(&timed_out);
                tokio::spawn(async move {
                    if tokio::time::timeout(HANDLER_LIMIT, handler(stream))
                        .await
                        .is_err()
                    {
                        timed_out.store(true, Ordering::SeqCst);
                    }
                });
            }
        }
    });
    FakeServer {
        addr,
        connections,
        handler_timed_out,
    }
}

/// A port that is free right now but has no listener, for "server down" tests.
pub async fn closed_port() -> SocketAddr {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    listener.local_addr().unwrap()
}

/// Reads one HTTP request (headers plus a Content-Length body) and returns it as text.
pub async fn read_request(stream: &mut TcpStream) -> String {
    let mut bytes = Vec::new();
    let mut chunk = [0_u8; 4096];
    loop {
        let count = stream.read(&mut chunk).await.unwrap();
        assert!(count > 0, "client closed before sending a request");
        bytes.extend_from_slice(&chunk[..count]);
        let text = String::from_utf8_lossy(&bytes).to_string();
        if let Some(head_end) = text.find("\r\n\r\n") {
            let length = text[..head_end]
                .lines()
                .find_map(|line| {
                    let (name, value) = line.split_once(':')?;
                    name.eq_ignore_ascii_case("content-length")
                        .then(|| value.trim().parse::<usize>().ok())?
                })
                .unwrap_or(0);
            if bytes.len() >= head_end + 4 + length {
                return text;
            }
        }
    }
}

pub const STREAM_HEADERS: &str =
    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n";

/// One chunk of a chunked HTTP body.
pub fn chunk(data: &str) -> String {
    format!("{:x}\r\n{data}\r\n", data.len())
}

pub const LAST_CHUNK: &str = "0\r\n\r\n";

/// A server-sent-events line carrying `text` in the OpenAI streaming format.
pub fn token(text: &str) -> String {
    let content = serde_json::to_string(text).unwrap();
    format!("data: {{\"choices\":[{{\"delta\":{{\"content\":{content}}}}}]}}\n\n")
}

pub const DONE: &str = "data: [DONE]\n\n";

pub async fn send(stream: &mut TcpStream, text: &str) {
    stream.write_all(text.as_bytes()).await.unwrap();
    stream.flush().await.unwrap();
}

/// Waits until the client closes its side of the connection.
pub async fn wait_for_close(stream: &mut TcpStream) {
    let mut chunk = [0_u8; 1024];
    while let Ok(count) = stream.read(&mut chunk).await {
        if count == 0 {
            return;
        }
    }
}

/// A fresh, empty directory for one test, removed again when the test ends.
///
/// Before this guard existed, every test that called `temp_dir` left its directory behind
/// (the `assay-test-*` accumulation, including `assay-test-agent-*`). Test-only and
/// conservative: it records the directory's device, inode and owner when it makes it, and on
/// drop removes the tree only if the path is still that same directory (not a link, not
/// replaced); the standard library's `remove_dir_all` does not follow links. It is kept when
/// the test is failing (`thread::panicking`), so a failing test leaves its evidence, and a
/// removal error is ignored. Same-user races between the check and the removal are not
/// defended here. It dereferences to `Path`, so `dir.join(..)` and `&dir` work as before.
///
/// The identity (device, inode, owner) is read through a Unix-only API. On other systems it is
/// unavailable, so the guard has nothing to compare and **never removes anything** (the directory
/// is left, like before the guard existed); this keeps the shared helpers compiling everywhere
/// without ever deleting on weaker evidence.
pub struct TempDir {
    path: PathBuf,
    id: Option<(u64, u64, u32)>,
}

impl TempDir {
    #[cfg(unix)]
    fn identity(path: &Path) -> Option<(u64, u64, u32)> {
        use std::os::unix::fs::MetadataExt;
        let meta = std::fs::symlink_metadata(path).ok()?;
        meta.file_type()
            .is_dir()
            .then(|| (meta.dev(), meta.ino(), meta.uid()))
    }

    #[cfg(not(unix))]
    fn identity(_path: &Path) -> Option<(u64, u64, u32)> {
        None
    }

    /// Takes over a directory that the test itself has just made (for example a replacement it
    /// put in a guarded directory's place), recording its identity **now**, so it is removed
    /// only if it is still that directory when the test ends.
    pub fn adopt(path: PathBuf) -> Self {
        let id = Self::identity(&path);
        Self { path, id }
    }

    /// Makes the directory `path` and guards it. `create_dir` (not `create_dir_all`) fails with
    /// `AlreadyExists` if anything is already at `path` when it runs (a directory, a file or a
    /// link, which is not followed), and then no guard is returned. Nothing is retried: a taken
    /// name is an error for the caller to see. This does not stop a same-user swap of the path
    /// after `create_dir` succeeds (before `adopt` reads the identity, or later); the identity
    /// check in `Drop` reduces that risk but is not race-proof.
    pub fn create(path: PathBuf) -> io::Result<Self> {
        std::fs::create_dir(&path)?;
        Ok(Self::adopt(path))
    }
}

impl std::ops::Deref for TempDir {
    type Target = Path;
    fn deref(&self) -> &Path {
        &self.path
    }
}

impl AsRef<Path> for TempDir {
    fn as_ref(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        if std::thread::panicking() {
            return;
        }
        if self.id.is_some() && TempDir::identity(&self.path) == self.id {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }
}

/// How many `temp_dir` names this test process has built. Each call takes the next number, so
/// two calls in one process build different names even with the same `name` in the same clock
/// tick (the macOS clock here ticks in microseconds; parallel tests sharing a name used to
/// collide with `File exists`), until the count wraps after 2⁶⁴ calls. Different processes are
/// told apart by the process id.
static TEMP_DIR_COUNT: AtomicU64 = AtomicU64::new(0);

/// A fresh, empty directory for one test (see `TempDir`), named
/// `assay-test-<name>-<process id>-<count>-<clock in nanoseconds>`. It is made by
/// `TempDir::create`, so an entry already at the path when `create_dir` runs is refused and fails
/// the test instead of being adopted.
pub fn temp_dir(name: &str) -> TempDir {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    temp_dir_at(name, nanos)
}

/// `temp_dir` with the clock reading passed in, so a test can make two calls with the very same
/// reading and show that the count alone keeps the names apart.
pub fn temp_dir_at(name: &str, nanos: u128) -> TempDir {
    let count = TEMP_DIR_COUNT.fetch_add(1, Ordering::SeqCst);
    let path = std::env::temp_dir().join(format!(
        "assay-test-{name}-{}-{count}-{nanos}",
        std::process::id()
    ));
    match TempDir::create(path.clone()) {
        Ok(dir) => dir,
        Err(error) => panic!("cannot make the test directory {}: {error}", path.display()),
    }
}

/// How a test-side reader classifies one `assay agent` session found in an audit log. This
/// is not production code: Assay has no log reader. It is a small consistency check of the
/// **current experimental dry-run schema**, not a definition of any future execution schema.
///
/// `Ended` means only that the session's records are consistent with each other and with the
/// lifecycle `agent.rs` follows (see `classify_session`). It does **not** establish that the
/// records are authentic, that they survived a crash, that the caller received confirmation of
/// any write, what the command line's exit status was (a confirmed `finished` can still go with
/// exit 1 or 130), or that the session id was unique.
#[derive(Debug, PartialEq)]
pub enum SessionEnd {
    /// Exactly one `agent_end`, the session's last known record, after a consistent set of
    /// request records, with a token they can lead to and counts that agree with them.
    Ended {
        end: String,
        requests: u64,
        actions: u64,
        rejections: u64,
    },
    /// Anything else. Never read as success. (A session written before `agent_end` existed
    /// lands here too: the log cannot tell it from a lost end record.)
    Indeterminate(&'static str),
}

/// The eight end tokens an `agent_end` record may carry.
pub const END_TOKENS: [&str; 8] = [
    "finished",
    "denied",
    "request_failed",
    "rejected",
    "request_limit",
    "history_full",
    "timed_out",
    "cancelled",
];

/// The event kinds the agent readers know. Any other kind is ignored, not an error (the
/// compatibility design: a reader must ignore an event kind it does not know).
pub const KNOWN_EVENTS: [&str; 4] = ["decision", "outcome", "agent_action", "agent_end"];

/// The protocol's action names (`protocol.rs`, `Action::kind`).
pub const ACTION_NAMES: [&str; 5] = [
    "list_files",
    "read_file",
    "write_file",
    "run_command",
    "finish",
];

/// The fixed `note` of every `agent_action` record in this version.
pub const ACTION_NOTE_TEXT: &str =
    "a valid request was parsed; it was not authorized and not executed";

/// The two outcome reasons `agent.rs` writes when the session deadline ended a request (the
/// session then ends `timed_out`). Every other `failed` outcome ends it `request_failed`.
pub const DEADLINE_REASONS: [&str; 2] = [
    "session time limit reached",
    "session time limit reached before connecting",
];

/// The `event` of one parsed audit line, if it is an object with a string `event`.
pub fn kind_of(record: &serde_json::Value) -> Option<&str> {
    if !record.is_object() {
        return None;
    }
    record.get("event").and_then(serde_json::Value::as_str)
}

/// `kind_of`, failing the test for a line that is not a well-formed record of any kind.
pub fn event_kind(record: &serde_json::Value) -> &str {
    kind_of(record)
        .unwrap_or_else(|| panic!("not a well-formed audit record (no string `event`): {record}"))
}

/// Groups agent records by `agent_id` and classifies each session.
///
/// `Err` (a malformed log, with a fixed reason) when a record cannot be safely placed: a line
/// that is not an object with a string `event`, or a known record that carries agent fields but
/// no usable `agent_id`. Such a record is never guessed into a session or dropped.
/// - A usable `agent_id` is a non-empty string (the writer never writes an empty one). Nothing
///   more is checked: not its format, and not that it is unique to one session.
/// - `agent_action` and `agent_end` exist only for agent sessions, so they need a usable
///   `agent_id`.
/// - `decision` and `outcome` are shared with `run` and `compare`, whose records carry neither
///   `agent_id` nor `turn` (the writer leaves both out). Such a record is not a session record
///   and is skipped. One that has either field needs a usable `agent_id`.
///
/// Well-formed records of an unknown kind are skipped, whatever fields they carry.
pub fn agent_sessions(
    records: &[serde_json::Value],
) -> Result<std::collections::BTreeMap<String, SessionEnd>, &'static str> {
    let mut sessions: std::collections::BTreeMap<String, Vec<&serde_json::Value>> =
        std::collections::BTreeMap::new();
    for record in records {
        let Some(event) = kind_of(record) else {
            return Err("a line that is not a record with an event kind");
        };
        if !KNOWN_EVENTS.contains(&event) {
            continue;
        }
        let agent_only = matches!(event, "agent_action" | "agent_end");
        let has_agent_fields = record.get("agent_id").is_some() || record.get("turn").is_some();
        if !agent_only && !has_agent_fields {
            continue;
        }
        match record.get("agent_id").and_then(serde_json::Value::as_str) {
            Some(id) if !id.is_empty() => sessions.entry(id.to_owned()).or_default().push(record),
            _ => return Err("an agent record with no usable agent_id"),
        }
    }
    Ok(sessions
        .into_iter()
        .map(|(id, session)| {
            let classified = classify_session(&id, &session);
            (id, classified)
        })
        .collect())
}

/// One request of a session, as its records describe it.
struct Request<'a> {
    turn: u64,
    allowed: bool,
    /// The outcome label and reason, once its record has been seen.
    outcome: Option<(&'a str, &'a str)>,
    /// The action name, if an `agent_action` was recorded.
    action: Option<&'a str>,
}

/// The ends the session's last state can lead to, read from `agent.rs` (`converse`,
/// `one_request`, `record_end`). The lifecycle-transition table in the Task 9 notes lists the
/// same rows with the code paths behind them.
fn possible_ends(last: Option<&Request>) -> &'static [&'static str] {
    let Some(last) = last else {
        // Stopped by the check before the first request.
        return &["timed_out", "cancelled", "request_limit", "history_full"];
    };
    if !last.allowed {
        return &["denied"];
    }
    match (last.outcome, last.action) {
        (Some(("failed", reason)), _) if DEADLINE_REASONS.contains(&reason) => &["timed_out"],
        (Some(("failed", _)), _) => &["request_failed"],
        (Some(("cancelled", _)), _) => &["cancelled"],
        // A completed reply with no action: rejected (then the rejection limit, a check before
        // the next request, Ctrl-C or the deadline), or never parsed (Ctrl-C or the deadline
        // right after the outcome).
        (Some(("completed", _)), None) => &[
            "rejected",
            "request_limit",
            "history_full",
            "timed_out",
            "cancelled",
        ],
        (Some(("completed", _)), Some("finish")) => &["finished", "timed_out", "cancelled"],
        (Some(("completed", _)), Some(_)) => {
            &["request_limit", "history_full", "timed_out", "cancelled"]
        }
        // An allowed request with no outcome is refused before this is asked.
        _ => &[],
    }
}

/// Checks one session's known records in log order, then its end.
///
/// **Records** (each a fixed reason when broken):
/// - the fields this version writes, with their types and values: `ts`, `request_id` equal to
///   `<agent_id>-<turn>`, `turn` from 1; a decision's `model`, `target`, `reason` and
///   `allow`/`deny`; an outcome's label (`completed`, `failed`, `cancelled`), `reason` and
///   `output_bytes`; an action's name (one of `ACTION_NAMES`), `status` `parsed_only`, the fixed
///   `note` and `reply_bytes`; the end's token and three counts. Extra fields are not refused.
/// - one request at a time, turns counting from 1, one decision each; a denied request has
///   nothing after it; an allowed one has exactly one outcome; only a completed one may have
///   (at most) one action, after its outcome; a new request only after a completed one whose
///   action, if any, was not `finish`; one end, last.
///
/// **The end:**
/// - `requests` = requests, `actions` = action records;
/// - the token must be one the last request's state can lead to (`possible_ends`);
/// - `rejections` must lie in the range the records allow. A completed request with no action
///   that is followed by another request was a rejected reply. A last one is a rejected reply if
///   the end is `rejected`, `request_limit` or `history_full`, and may or may not be one if the
///   end is `timed_out` or `cancelled`.
/// - for `rejected`, one fixed correction limit must explain the whole session. A *streak* is a
///   run of rejected replies in a row; a recorded action ends it (the writer resets its count).
///   The session ends `rejected` on the reply that takes the streak past the limit, so the final
///   streak is the limit plus one, and every earlier streak the agent continued past was at most
///   the limit: each must be strictly shorter than the final one.
///
/// **Not checkable from this schema** (no evidence is invented for it): the limits a session
/// ran with (so `request_limit`, `history_full` and `rejected` are not checked against a
/// particular value; the streak rule above only compares the session with itself), whether a
/// last completed reply with no action was rejected when the end is `timed_out` or
/// `cancelled` (hence a range), and how the byte fields relate to each other (each is only
/// checked to be a whole number).
fn classify_session(id: &str, session: &[&serde_json::Value]) -> SessionEnd {
    use SessionEnd::Indeterminate;
    let mut requests: Vec<Request> = Vec::new();
    let mut end: Option<&serde_json::Value> = None;
    for &record in session {
        let event = event_kind(record);
        if end.is_some() {
            return if event == "agent_end" {
                Indeterminate("more than one end record")
            } else {
                Indeterminate("a record after the end record")
            };
        }
        let str_field = |field: &str| record.get(field).and_then(serde_json::Value::as_str);
        let u64_field = |field: &str| record.get(field).and_then(serde_json::Value::as_u64);
        if str_field("ts").is_none() {
            return Indeterminate("a malformed record");
        }
        if event == "agent_end" {
            end = Some(record);
            continue;
        }
        let (Some(request_id), Some(turn)) = (str_field("request_id"), u64_field("turn")) else {
            return Indeterminate("a malformed record");
        };
        if request_id != format!("{id}-{turn}") {
            return Indeterminate("a request_id that does not match agent_id and turn");
        }
        match event {
            "decision" => {
                let allowed = match str_field("decision") {
                    Some("allow") => true,
                    Some("deny") => false,
                    _ => return Indeterminate("a malformed record"),
                };
                if ["model", "target", "reason"]
                    .iter()
                    .any(|field| str_field(field).is_none())
                {
                    return Indeterminate("a malformed record");
                }
                if requests.iter().any(|request| request.turn == turn) {
                    return Indeterminate("more than one decision for a request");
                }
                if let Some(last) = requests.last() {
                    if !last.allowed {
                        return Indeterminate("a request after a denied request");
                    }
                    match (last.outcome, last.action) {
                        (None, _) => {
                            return Indeterminate("a request before the previous one's outcome");
                        }
                        (Some(("completed", _)), Some("finish")) => {
                            return Indeterminate("a request after a finish action");
                        }
                        (Some(("completed", _)), _) => {}
                        (Some(_), _) => {
                            return Indeterminate("a request after one that did not complete");
                        }
                    }
                }
                if turn != requests.len() as u64 + 1 {
                    return Indeterminate("turns out of order");
                }
                requests.push(Request {
                    turn,
                    allowed,
                    outcome: None,
                    action: None,
                });
            }
            "outcome" | "agent_action" => {
                let Some(index) = requests.iter().position(|request| request.turn == turn) else {
                    return Indeterminate("a record with no decision");
                };
                if index + 1 != requests.len() {
                    return Indeterminate("a record for an earlier request");
                }
                let current = &mut requests[index];
                if event == "outcome" {
                    let label = match str_field("outcome") {
                        Some(label @ ("completed" | "failed" | "cancelled")) => label,
                        _ => return Indeterminate("a malformed record"),
                    };
                    let (Some(reason), Some(_)) = (str_field("reason"), u64_field("output_bytes"))
                    else {
                        return Indeterminate("a malformed record");
                    };
                    if !current.allowed {
                        return Indeterminate("an outcome for a denied request");
                    }
                    if current.outcome.is_some() {
                        return Indeterminate("more than one outcome for a request");
                    }
                    current.outcome = Some((label, reason));
                } else {
                    let Some(name) = str_field("action") else {
                        return Indeterminate("a malformed record");
                    };
                    if !ACTION_NAMES.contains(&name) {
                        return Indeterminate("an unknown action name");
                    }
                    if str_field("status") != Some("parsed_only") {
                        return Indeterminate("an action status other than parsed_only");
                    }
                    if str_field("note") != Some(ACTION_NOTE_TEXT)
                        || u64_field("reply_bytes").is_none()
                    {
                        return Indeterminate("a malformed record");
                    }
                    if current.action.is_some() {
                        return Indeterminate("more than one action for a request");
                    }
                    if !matches!(current.outcome, Some(("completed", _))) {
                        return Indeterminate("an action without a completed outcome");
                    }
                    current.action = Some(name);
                }
            }
            _ => unreachable!("only known events reach here"),
        }
    }
    let Some(end) = end else {
        return Indeterminate("no end record");
    };
    if requests
        .iter()
        .any(|request| request.allowed && request.outcome.is_none())
    {
        return Indeterminate("an allowed request with no outcome");
    }
    let Some(token) = end
        .get("end")
        .and_then(serde_json::Value::as_str)
        .filter(|token| END_TOKENS.contains(token))
    else {
        return Indeterminate("unknown end token");
    };
    let count = |name: &str| end.get(name).and_then(serde_json::Value::as_u64);
    let (Some(requests_count), Some(actions), Some(rejections)) =
        (count("requests"), count("actions"), count("rejections"))
    else {
        return Indeterminate("a count is missing");
    };
    if requests_count != requests.len() as u64 {
        return Indeterminate("requests does not match the decision records");
    }
    if actions != requests.iter().filter(|r| r.action.is_some()).count() as u64 {
        return Indeterminate("actions does not match the action records");
    }
    if !possible_ends(requests.last()).contains(&token) {
        return Indeterminate("an end the records before it cannot lead to");
    }
    let actionless = |request: &Request| {
        matches!(request.outcome, Some(("completed", _))) && request.action.is_none()
    };
    let (earlier, last) = match requests.split_last() {
        Some((last, earlier)) => (earlier, Some(last)),
        None => (&requests[..], None),
    };
    let established = earlier.iter().filter(|r| actionless(r)).count() as u64;
    let (least, most) = match last {
        Some(last) if actionless(last) => match token {
            "rejected" | "request_limit" | "history_full" => (established + 1, established + 1),
            _ => (established, established + 1),
        },
        _ => (established, established),
    };
    if rejections < least || rejections > most {
        return Indeterminate("rejections outside what the records allow");
    }
    if token == "rejected" {
        // Here every request completed and the last one has no action (`possible_ends`), so
        // the requests between recorded actions are rejected replies in a row. The last group
        // is the final streak; the groups before it are the streaks the agent continued past
        // (an empty group, between two actions in a row, is a streak of zero).
        let streaks: Vec<usize> = requests
            .split(|request| request.action.is_some())
            .map(<[Request]>::len)
            .collect();
        if let Some((last_streak, earlier_streaks)) = streaks.split_last()
            && earlier_streaks.iter().any(|streak| streak >= last_streak)
        {
            return Indeterminate("a rejected end that no single correction limit allows");
        }
    }
    SessionEnd::Ended {
        end: token.to_owned(),
        requests: requests_count,
        actions,
        rejections,
    }
}

// ---------------------------------------------------------------------------------------
// Audit-record fixtures in the exact shape `audit.rs` writes for an agent session, for the
// in-memory classifier tests (`tests/agent_log.rs`). `tests/agent.rs` checks them against
// what the real writer produces (`the_classifier_fixtures_have_the_writers_shape`).
// ---------------------------------------------------------------------------------------

const FIXTURE_TS: &str = "2026-12-05T00:00:00Z";

pub fn fixture_decision(id: &str, turn: u64, allowed: bool) -> serde_json::Value {
    serde_json::json!({
        "ts": FIXTURE_TS,
        "request_id": format!("{id}-{turn}"),
        "agent_id": id,
        "turn": turn,
        "event": "decision",
        "model": "m",
        "target": if allowed { "127.0.0.1:9" } else { "localhost:11434" },
        "decision": if allowed { "allow" } else { "deny" },
        "reason": if allowed { "loopback address" } else { "address is not an IP:port literal" },
    })
}

pub fn fixture_outcome(id: &str, turn: u64, outcome: &str, reason: &str) -> serde_json::Value {
    serde_json::json!({
        "ts": FIXTURE_TS,
        "request_id": format!("{id}-{turn}"),
        "agent_id": id,
        "turn": turn,
        "event": "outcome",
        "outcome": outcome,
        "reason": reason,
        "output_bytes": if outcome == "completed" { 40 } else { 0 },
    })
}

pub fn fixture_action(id: &str, turn: u64, action: &str) -> serde_json::Value {
    serde_json::json!({
        "ts": FIXTURE_TS,
        "agent_id": id,
        "turn": turn,
        "request_id": format!("{id}-{turn}"),
        "event": "agent_action",
        "action": action,
        "status": "parsed_only",
        "note": ACTION_NOTE_TEXT,
        "reply_bytes": 40,
    })
}

pub fn fixture_end(
    id: &str,
    end: &str,
    requests: u64,
    actions: u64,
    rejections: u64,
) -> serde_json::Value {
    serde_json::json!({
        "ts": FIXTURE_TS,
        "agent_id": id,
        "event": "agent_end",
        "end": end,
        "requests": requests,
        "actions": actions,
        "rejections": rejections,
    })
}

/// Every record in the audit log, parsed, or the first line that is not JSON (by its 1-based
/// number). Blank lines are skipped: after a failed append the audit log may add one (see
/// `AuditLog::write`). A log that does not exist is empty; any other read error is an error
/// (an unreadable log must not pass for an empty one). A partial last line (an append cut off
/// midway) is not JSON, so the whole read is an error: the reader never returns the lines
/// before it as if the log were whole.
pub fn try_audit_records(path: &Path) -> Result<Vec<serde_json::Value>, String> {
    let text = match std::fs::read_to_string(path) {
        Ok(text) => text,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => String::new(),
        Err(error) => return Err(format!("cannot read {}: {error}", path.display())),
    };
    text.lines()
        .enumerate()
        .filter(|(_, line)| !line.is_empty())
        .map(|(number, line)| {
            serde_json::from_str(line).map_err(|error| format!("line {}: {error}", number + 1))
        })
        .collect()
}

/// `try_audit_records`, failing the test on any error.
pub fn audit_records(path: &Path) -> Vec<serde_json::Value> {
    try_audit_records(path)
        .unwrap_or_else(|error| panic!("cannot read the audit log {}: {error}", path.display()))
}

/// A config file text with one model per `(name, address)` pair.
pub fn config_json(audit_log: &Path, models: &[(&str, String)]) -> String {
    let entries: Vec<String> = models
        .iter()
        .map(|(name, address)| {
            format!(
                "{name:?}: {{\"address\": {address:?}, \"path\": \"/v1/chat/completions\", \"model\": \"test-model\"}}"
            )
        })
        .collect();
    format!(
        "{{\"audit_log\": {:?}, \"models\": {{{}}}}}",
        audit_log.display().to_string(),
        entries.join(", ")
    )
}

/// The longest a stalled audit-sink call waits to be released. The `Gate` releases it when
/// it is dropped, so this only matters if the test leaks the gate; it means no worker
/// thread can ever be stuck for ever.
pub const GATE_LIMIT: std::time::Duration = std::time::Duration::from_secs(30);

/// Which sink call stalls.
#[derive(Clone, Copy)]
pub enum Stall {
    Append,
    Sync,
}

/// What the gated sink reports to the test, in order.
#[derive(Debug, PartialEq)]
pub enum GateEvent {
    /// The stalled call (of append number n) has started and is now waiting.
    Entered(usize),
    /// The stalled call was released and has finished (the worker is free again).
    Finished(usize),
}

/// An audit sink that blocks inside the `stall_on`th append (or its sync) until the test
/// releases it, like a disk that stops answering. Deterministic: no sleeps; the test learns
/// the call is stuck from `GateEvent::Entered`, and decides when it ends.
pub struct GatedSink {
    stall: Stall,
    stall_on: usize,
    fail_append_on: Option<usize>,
    fail_sync_on: Option<usize>,
    appends: usize,
    written: Arc<std::sync::Mutex<Vec<u8>>>,
    append_calls: Arc<AtomicUsize>,
    sync_calls: Arc<AtomicUsize>,
    events: tokio::sync::mpsc::UnboundedSender<GateEvent>,
    release: std::sync::mpsc::Receiver<()>,
}

/// The test's side of a `GatedSink`. Dropping it releases a stalled call, so a failing
/// test can't leave a worker thread stuck.
pub struct Gate {
    release: Option<std::sync::mpsc::Sender<()>>,
    events: tokio::sync::mpsc::UnboundedReceiver<GateEvent>,
    written: Arc<std::sync::Mutex<Vec<u8>>>,
    append_calls: Arc<AtomicUsize>,
    sync_calls: Arc<AtomicUsize>,
}

/// A sink whose `stall_on`th append (1-based) stalls in `stall`.
pub fn gated_sink(stall: Stall, stall_on: usize) -> (GatedSink, Gate) {
    let (release_tx, release_rx) = std::sync::mpsc::channel();
    let (events_tx, events_rx) = tokio::sync::mpsc::unbounded_channel();
    let written = Arc::new(std::sync::Mutex::new(Vec::new()));
    let append_calls = Arc::new(AtomicUsize::new(0));
    let sync_calls = Arc::new(AtomicUsize::new(0));
    let sink = GatedSink {
        stall,
        stall_on,
        fail_append_on: None,
        fail_sync_on: None,
        appends: 0,
        written: Arc::clone(&written),
        append_calls: Arc::clone(&append_calls),
        sync_calls: Arc::clone(&sync_calls),
        events: events_tx,
        release: release_rx,
    };
    let gate = Gate {
        release: Some(release_tx),
        events: events_rx,
        written,
        append_calls,
        sync_calls,
    };
    (sink, gate)
}

impl GatedSink {
    /// Also makes the `n`th append (1-based) fail, writing nothing.
    pub fn failing_append(mut self, n: usize) -> Self {
        self.fail_append_on = Some(n);
        self
    }

    /// Also makes the sync of the `n`th append (1-based) fail: the line is written, but
    /// not confirmed durable.
    pub fn failing_sync(mut self, n: usize) -> Self {
        self.fail_sync_on = Some(n);
        self
    }

    fn stall_now(&mut self) {
        let _ = self.events.send(GateEvent::Entered(self.appends));
        // Returns when the test releases (or drops) the gate, or after `GATE_LIMIT`.
        let _ = self.release.recv_timeout(GATE_LIMIT);
    }
}

impl AuditSink for GatedSink {
    fn append(&mut self, line: &[u8]) -> io::Result<()> {
        self.appends += 1;
        self.append_calls.fetch_add(1, Ordering::SeqCst);
        if self.fail_append_on == Some(self.appends) {
            return Err(io::Error::other("append failed (simulated)"));
        }
        if matches!(self.stall, Stall::Append) && self.appends == self.stall_on {
            self.stall_now();
            self.written.lock().unwrap().extend_from_slice(line);
            let _ = self.events.send(GateEvent::Finished(self.appends));
            return Ok(());
        }
        self.written.lock().unwrap().extend_from_slice(line);
        Ok(())
    }

    fn sync(&mut self) -> io::Result<()> {
        self.sync_calls.fetch_add(1, Ordering::SeqCst);
        if matches!(self.stall, Stall::Sync) && self.appends == self.stall_on {
            self.stall_now();
            let _ = self.events.send(GateEvent::Finished(self.appends));
        }
        if self.fail_sync_on == Some(self.appends) {
            return Err(io::Error::other("sync failed (simulated)"));
        }
        Ok(())
    }
}

impl Gate {
    /// Waits (bounded) for the sink to report that a call is stalled.
    pub async fn stalled(&mut self) -> usize {
        match within(HANDLER_LIMIT, self.events.recv()).await {
            Some(GateEvent::Entered(n)) => n,
            other => panic!("expected the sink to stall, got {other:?}"),
        }
    }

    /// Lets the stalled call go on, as if the disk answered at last.
    pub fn release(&mut self) {
        self.release.take();
    }

    /// Waits (bounded) until the released call has finished.
    pub async fn finished(&mut self) -> usize {
        match within(HANDLER_LIMIT, self.events.recv()).await {
            Some(GateEvent::Finished(n)) => n,
            other => panic!("expected the stalled call to finish, got {other:?}"),
        }
    }

    /// Non-waiting check for an event that has not been consumed yet.
    pub fn try_event(&mut self) -> Option<GateEvent> {
        self.events.try_recv().ok()
    }

    /// How many appends were started (including a stalled or failed one).
    pub fn append_calls(&self) -> usize {
        self.append_calls.load(Ordering::SeqCst)
    }

    /// How many syncs were started.
    pub fn sync_calls(&self) -> usize {
        self.sync_calls.load(Ordering::SeqCst)
    }

    /// Every record that reached the sink, parsed.
    pub fn records(&self) -> Vec<serde_json::Value> {
        String::from_utf8_lossy(&self.written.lock().unwrap())
            .lines()
            .filter(|line| !line.is_empty())
            .map(|line| serde_json::from_str(line).unwrap())
            .collect()
    }
}

impl Drop for Gate {
    fn drop(&mut self) {
        self.release.take();
    }
}

// ---------------------------------------------------------------------------------------
// A scripted multi-turn model server (Task 9, slice 2)
// ---------------------------------------------------------------------------------------

/// What the scripted server does with one request. Requests are answered in order, one script
/// entry each; a request past the end of the script is read and then dropped.
pub enum Scripted {
    /// A complete streamed answer with this text.
    Reply(String),
    /// Starts an answer and then goes quiet until the client closes the connection.
    Stall,
    /// A non-200 status and nothing else.
    Status(u16),
    /// A 200 stream whose body is exactly this server-sent-events text, then the end of the body
    /// (for structured server errors and other raw events).
    Event(String),
}

pub struct ScriptServer {
    pub addr: SocketAddr,
    connections: Arc<AtomicUsize>,
    requests: Arc<std::sync::Mutex<Vec<String>>>,
    closed_by_client: Arc<AtomicUsize>,
    handler_timed_out: Arc<AtomicBool>,
}

impl Drop for ScriptServer {
    fn drop(&mut self) {
        if self.handler_timed_out.load(Ordering::SeqCst) && !std::thread::panicking() {
            panic!("the scripted server's handler ran past HANDLER_LIMIT and was cut off");
        }
    }
}

/// Starts a scripted server on a free loopback port.
pub async fn serve_script(script: Vec<Scripted>) -> ScriptServer {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let connections = Arc::new(AtomicUsize::new(0));
    let requests = Arc::new(std::sync::Mutex::new(Vec::new()));
    let closed_by_client = Arc::new(AtomicUsize::new(0));
    let handler_timed_out = Arc::new(AtomicBool::new(false));
    let script = Arc::new(std::sync::Mutex::new(std::collections::VecDeque::from(
        script,
    )));
    let (c, r, k, t) = (
        Arc::clone(&connections),
        Arc::clone(&requests),
        Arc::clone(&closed_by_client),
        Arc::clone(&handler_timed_out),
    );
    tokio::spawn(async move {
        while let Ok((mut stream, _)) = listener.accept().await {
            c.fetch_add(1, Ordering::SeqCst);
            let (r, k, t, script) = (
                Arc::clone(&r),
                Arc::clone(&k),
                Arc::clone(&t),
                Arc::clone(&script),
            );
            tokio::spawn(async move {
                let handled = tokio::time::timeout(HANDLER_LIMIT, async {
                    let request = read_request(&mut stream).await;
                    // The test's own probe (see `settled_connections`): answered by closing.
                    if request.to_ascii_lowercase().contains("x-assay-probe") {
                        return;
                    }
                    r.lock().unwrap().push(request);
                    let step = script.lock().unwrap().pop_front();
                    match step {
                        Some(Scripted::Reply(text)) => {
                            send(&mut stream, STREAM_HEADERS).await;
                            send(&mut stream, &chunk(&token(&text))).await;
                            send(&mut stream, &chunk(DONE)).await;
                            send(&mut stream, LAST_CHUNK).await;
                        }
                        Some(Scripted::Stall) => {
                            send(&mut stream, STREAM_HEADERS).await;
                            wait_for_close(&mut stream).await;
                            k.fetch_add(1, Ordering::SeqCst);
                        }
                        Some(Scripted::Event(text)) => {
                            send(&mut stream, STREAM_HEADERS).await;
                            send(&mut stream, &chunk(&text)).await;
                            send(&mut stream, LAST_CHUNK).await;
                        }
                        Some(Scripted::Status(code)) => {
                            let head = format!("HTTP/1.1 {code} Test\r\nContent-Length: 0\r\n\r\n");
                            send(&mut stream, &head).await;
                        }
                        None => {}
                    }
                })
                .await;
                if handled.is_err() {
                    t.store(true, Ordering::SeqCst);
                }
            });
        }
    });
    ScriptServer {
        addr,
        connections,
        requests,
        closed_by_client,
        handler_timed_out,
    }
}

impl ScriptServer {
    /// Every request received so far (headers and body as text), in order.
    pub fn requests(&self) -> Vec<String> {
        self.requests.lock().unwrap().clone()
    }

    /// The shared list `requests` reads, for a test future that waits on it (Slice 3B-2).
    pub fn request_log(&self) -> Arc<std::sync::Mutex<Vec<String>>> {
        Arc::clone(&self.requests)
    }

    /// The JSON body of every request received so far.
    pub fn bodies(&self) -> Vec<serde_json::Value> {
        self.requests()
            .iter()
            .map(|request| {
                let (_, body) = request.split_once("\r\n\r\n").unwrap();
                serde_json::from_str(body).unwrap()
            })
            .collect()
    }

    /// How many connections the server has accepted, *after* every connection already
    /// waiting to be accepted has been seen (a connection can succeed at the TCP level
    /// before the accept task has run, so the plain count can miss it). The server accepts in
    /// order, so one probe connection, answered by closing, proves that everything before it
    /// was counted; the probe itself is not counted. The wait is bounded by `HANDLER_LIMIT`.
    pub async fn settled_connections(&self) -> usize {
        within(HANDLER_LIMIT, async {
            let mut probe = TcpStream::connect(self.addr).await.unwrap();
            probe
                .write_all(b"POST / HTTP/1.1\r\nX-Assay-Probe: 1\r\nContent-Length: 0\r\n\r\n")
                .await
                .unwrap();
            let mut buffer = [0_u8; 16];
            assert_eq!(probe.read(&mut buffer).await.unwrap_or(1), 0);
        })
        .await;
        self.connections.load(Ordering::SeqCst).saturating_sub(1)
    }

    /// Waits (bounded) until `count` stalled connections have been closed by the client.
    pub async fn wait_until_closed_by_client(&self, count: usize) {
        within(HANDLER_LIMIT, async {
            while self.closed_by_client.load(Ordering::SeqCst) < count {
                tokio::time::sleep(std::time::Duration::from_millis(5)).await;
            }
        })
        .await;
    }
}

// ---------------------------------------------------------------------------------------
// The disclosure lifecycle (Task 9, Slice 3B-2): a test-side reader of the three disclosure
// records, kept apart from `agent_sessions` (which reads the dry-run schema and skips these
// event kinds, as it skips every kind it does not know, so no older record changes class).
// ---------------------------------------------------------------------------------------

/// The fixed reason of a `disclosure_decision` allow.
pub const DISCLOSURE_ALLOW_REASON: &str =
    "operator grant: disclose the read result to this recipient";

/// The fixed reasons of a `disclosure_decision` deny.
pub const DISCLOSURE_DENY_REASONS: [&str; 8] = [
    "recipient_not_allowed",
    "recipient_name_changed",
    "recipient_model_changed",
    "recipient_address_changed",
    "recipient_endpoint_changed",
    "request_too_large",
    "request_not_encoded",
    "framing_collision",
];

/// The fixed reasons of a `disclosure_outcome` ("" for a completed exchange).
pub const DISCLOSURE_OUTCOME_REASONS: [&str; 6] = [
    "",
    "request_failed",
    "cancelled",
    "session_timed_out",
    "audit_record_failed",
    "binding_mismatch",
];

/// What one session's disclosure records say, once they are found consistent.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct DisclosureLifecycle {
    pub granted: bool,
    /// Confirmed-looking allows (an allow that is in the log).
    pub authorized: u64,
    pub not_transmitted: u64,
    pub possibly_transmitted: u64,
    pub completed: u64,
    /// An allow with no outcome after it (the log ends first): unknown, possibly transmitted.
    pub indeterminate: u64,
    /// The reason of a deny, if one was recorded.
    pub denied: Option<String>,
}

fn exact_keys(record: &serde_json::Value, required: &[&str], optional: &[&str]) -> bool {
    let Some(object) = record.as_object() else {
        return false;
    };
    required.iter().all(|key| object.contains_key(*key))
        && object
            .keys()
            .all(|key| required.contains(&key.as_str()) || optional.contains(&key.as_str()))
}

struct Pending {
    turn: u64,
    transmission: u64,
    allowed: bool,
    network_decided: bool,
    network_outcome: Option<String>,
    resolved: bool,
}

/// The granted file and recipient, from the `disclosure_grant`.
struct GrantSeen {
    recipient: String,
    target: String,
    file_dev: u64,
    file_ino: u64,
}

/// Whether a `disclosure_outcome` (its `outcome` and `reason`) can follow the network records of
/// its own request, `network_decided` (an `allow` decision was recorded) and `network_outcome`
/// (the `outcome` record's label, if one was recorded). Only what the writer can produce:
///
/// - `exchange_completed` (reason "") needs a recorded `completed` network outcome;
/// - `possibly_transmitted` and `not_transmitted` with reason `request_failed` or
///   `session_timed_out` need a recorded `failed`, and with reason `cancelled` a `cancelled`;
/// - `not_transmitted / audit_record_failed` needs a network record that could not be
///   confirmed: either one is missing, or it is there but not `completed` (a failed sync leaves
///   the line in the log);
/// - `not_transmitted / binding_mismatch` comes before any network record.
///
/// So a `completed` network exchange can only be `exchange_completed` (Round 1 finding).
fn outcome_fits(
    outcome: &str,
    reason: &str,
    network_decided: bool,
    network_outcome: Option<&str>,
) -> bool {
    let label_for_reason = match reason {
        "" => Some("completed"),
        "cancelled" => Some("cancelled"),
        "request_failed" | "session_timed_out" => Some("failed"),
        _ => None,
    };
    match (outcome, reason) {
        ("exchange_completed", "") => network_decided && network_outcome == Some("completed"),
        (
            "possibly_transmitted" | "not_transmitted",
            "cancelled" | "request_failed" | "session_timed_out",
        ) => network_decided && network_outcome.is_some() && network_outcome == label_for_reason,
        ("not_transmitted", "audit_record_failed") => network_outcome != Some("completed"),
        ("not_transmitted", "binding_mismatch") => !network_decided && network_outcome.is_none(),
        _ => false,
    }
}

/// Whether a network record (`decision` or `outcome`) names one of the carrying requests seen so
/// far, by its `turn` or by its `request_id` (Round 2 of Slice 3B-2).
fn names_carrying(
    id: &str,
    carrying_turns: &[u64],
    turn: Option<u64>,
    request_id: Option<&str>,
) -> bool {
    carrying_turns.iter().any(|&carrying| {
        turn == Some(carrying) || request_id == Some(format!("{id}-{carrying}").as_str())
    })
}

/// Checks session `id`'s disclosure records against the approved order, in log order, and
/// correlates them (Round 1 of Slice 3B-2: every link below is checked, not assumed):
///
/// - the grant (at most one, before the session's first request, with exactly its fields)
///   names the granted file (`file_dev`, `file_ino`) and the recipient;
/// - the **source read** is an `fs_decision` allow of `read_file` for exactly that file, and
///   its `fs_outcome` `succeeded`, under the same `action_id` (at most one);
/// - from that successful read on, a `disclosure_decision` for **every** later request, before
///   that request's network decision; each decision names that read as `source_action_id`, has
///   `request_id` `<id>-<turn>`, transmissions numbered 1, 2, 3..., and the grant's recipient
///   and target; a decision without such a read is refused;
/// - after an allow, the network decision (allow) and outcome of **that request** (same turn
///   and `request_id`), then exactly one `disclosure_outcome` with the same turn, `request_id`,
///   transmission and source, whose outcome and reason the network records can lead to
///   (`outcome_fits`): a `completed` network exchange is never `not_transmitted`;
/// - a deny has no allow after it, and only `recipient_not_allowed` may be followed by a network
///   deny;
/// - (Round 2) each carrying request has its own identity: its turn was not used by any earlier
///   request, carrying or not, so one `request_id` and turn never stand for two transmissions;
/// - (Round 2) a network record that names a carrying request, by its turn **or** by its
///   `request_id`, names it by both, consistently; it is never skipped;
/// - (Round 2) once a carrying request is resolved (its `disclosure_outcome`, or a deny), no
///   network record of it follows, so the resolution is never changed afterwards. The one
///   exception is the rule above: a `recipient_not_allowed` deny is followed by its matching
///   network deny (and nothing after that, not even a network outcome);
/// - no disclosure record carries a field beyond its fixed set (so none carries text, a path, a
///   hash or a body).
///
/// A confirmed allow whose outcome is missing when the log ends stays `indeterminate`: it is
/// counted neither as completed nor as not transmitted.
///
/// Like `agent_sessions`, consistency is all it establishes: not that a record is authentic or
/// complete, nor what reached the recipient.
pub fn disclosure_lifecycle(
    records: &[serde_json::Value],
    id: &str,
) -> Result<DisclosureLifecycle, &'static str> {
    let mut found = DisclosureLifecycle::default();
    let mut grant: Option<GrantSeen> = None;
    let mut requested = false;
    // The action id of the allowed read of the granted file, then of its successful outcome:
    // from then on, any request may carry its text.
    let mut read_allowed: Option<String> = None;
    let mut source: Option<String> = None;
    let mut pending: Option<Pending> = None;
    let mut transmissions = 0_u64;
    // Round 2: every turn a request has used (network or disclosure decision), and the turns of
    // the carrying requests among them.
    let mut request_turns: Vec<u64> = Vec::new();
    let mut carrying_turns: Vec<u64> = Vec::new();
    let request_of = |turn: u64| format!("{id}-{turn}");
    let session = records
        .iter()
        .filter(|record| record.get("agent_id").and_then(serde_json::Value::as_str) == Some(id));
    for record in session {
        let str_field = |field: &str| record.get(field).and_then(serde_json::Value::as_str);
        let u64_field = |field: &str| record.get(field).and_then(serde_json::Value::as_u64);
        match kind_of(record).ok_or("a malformed record")? {
            "disclosure_grant" => {
                if grant.is_some() {
                    return Err("more than one disclosure grant");
                }
                if requested {
                    return Err("a disclosure grant after the first request");
                }
                let Some(seen) = disclosure_grant_of(record) else {
                    return Err("a malformed disclosure grant");
                };
                grant = Some(seen);
                found.granted = true;
            }
            "fs_decision" => {
                if let Some(seen) = &grant
                    && str_field("operation") == Some("read_file")
                    && str_field("decision") == Some("allow")
                    && u64_field("file_dev") == Some(seen.file_dev)
                    && u64_field("file_ino") == Some(seen.file_ino)
                {
                    read_allowed = str_field("action_id").map(str::to_owned);
                }
            }
            "fs_outcome" => {
                if grant.is_some()
                    && str_field("operation") == Some("read_file")
                    && str_field("outcome") == Some("succeeded")
                {
                    let action = str_field("action_id");
                    if action.is_none() || action != read_allowed.as_deref() {
                        return Err(
                            "a successful read without an allowed read of the granted file",
                        );
                    }
                    if source.is_some() {
                        return Err("more than one successful read");
                    }
                    source = action.map(str::to_owned);
                }
            }
            "disclosure_decision" => {
                let Some(seen) = &grant else {
                    return Err("a disclosure decision without a grant");
                };
                let fields = [
                    "ts",
                    "agent_id",
                    "turn",
                    "request_id",
                    "event",
                    "transmission",
                    "source_action_id",
                    "recipient",
                    "target",
                    "decision",
                    "reason",
                    "content_bytes",
                ];
                if !exact_keys(record, &fields, &["body_bytes"]) {
                    return Err("a malformed disclosure decision");
                }
                let (Some(turn), Some(transmission)) =
                    (u64_field("turn"), u64_field("transmission"))
                else {
                    return Err("a malformed disclosure decision");
                };
                if str_field("request_id") != Some(request_of(turn).as_str()) {
                    return Err("a request_id that does not match agent_id and turn");
                }
                if request_turns.contains(&turn) {
                    return Err("a disclosure decision that reuses an earlier request's turn");
                }
                request_turns.push(turn);
                carrying_turns.push(turn);
                if transmission != transmissions + 1 {
                    return Err("transmissions out of order");
                }
                transmissions = transmission;
                if str_field("recipient") != Some(seen.recipient.as_str())
                    || str_field("target") != Some(seen.target.as_str())
                {
                    return Err("a decision for another recipient than the grant's");
                }
                let from =
                    str_field("source_action_id").ok_or("a malformed disclosure decision")?;
                if source.as_deref() != Some(from) {
                    return Err(
                        "a disclosure decision without a successful read of the granted file",
                    );
                }
                if let Some(previous) = &pending
                    && (!previous.allowed || !previous.resolved)
                {
                    return Err("a disclosure decision after an unresolved or denied one");
                }
                let allowed = match (str_field("decision"), str_field("reason")) {
                    (Some("allow"), Some(DISCLOSURE_ALLOW_REASON)) => {
                        if u64_field("body_bytes").is_none() {
                            return Err("an allow without the length of its body");
                        }
                        found.authorized += 1;
                        true
                    }
                    (Some("deny"), Some(reason)) if DISCLOSURE_DENY_REASONS.contains(&reason) => {
                        found.denied = Some(reason.to_owned());
                        false
                    }
                    _ => return Err("a malformed disclosure decision"),
                };
                pending = Some(Pending {
                    turn,
                    transmission,
                    allowed,
                    network_decided: false,
                    network_outcome: None,
                    resolved: !allowed,
                });
            }
            "decision" => {
                requested = true;
                let (turn, request_id) = (u64_field("turn"), str_field("request_id"));
                if names_carrying(id, &carrying_turns, turn, request_id)
                    && request_id != turn.map(request_of).as_deref()
                {
                    return Err(
                        "a network record for another request than the disclosure decision's",
                    );
                }
                let Some(turn) = turn else {
                    if source.is_some() {
                        return Err(
                            "a request that may carry the text without its own disclosure decision",
                        );
                    }
                    continue;
                };
                if !request_turns.contains(&turn) {
                    request_turns.push(turn);
                }
                let Some(current) = pending.as_mut() else {
                    if source.is_some() {
                        return Err(
                            "a request that may carry the text without its own disclosure decision",
                        );
                    }
                    continue;
                };
                if current.turn == turn && current.allowed && current.resolved {
                    return Err("a network record after its disclosure request was resolved");
                }
                if current.turn != turn || current.network_decided {
                    return Err(
                        "a request that may carry the text without its own disclosure decision",
                    );
                }
                if str_field("request_id") != Some(request_of(turn).as_str()) {
                    return Err(
                        "a network record for another request than the disclosure decision's",
                    );
                }
                current.network_decided = true;
                match (current.allowed, str_field("decision")) {
                    (true, Some("allow")) => {}
                    (false, Some("deny"))
                        if found.denied.as_deref() == Some("recipient_not_allowed") => {}
                    _ => {
                        return Err(
                            "a network decision that does not follow the disclosure decision",
                        );
                    }
                }
            }
            "outcome" => {
                // Round 2: an outcome that names a carrying request is never skipped. It must name
                // it consistently, and only while that request is still the unresolved one.
                let (turn, request_id) = (u64_field("turn"), str_field("request_id"));
                if !names_carrying(id, &carrying_turns, turn, request_id) {
                    continue;
                }
                let (Some(turn), Some(current)) = (
                    turn.filter(|turn| request_id == Some(request_of(*turn).as_str())),
                    pending.as_mut(),
                ) else {
                    return Err(
                        "a network record for another request than the disclosure decision's",
                    );
                };
                if current.turn != turn || current.resolved {
                    return Err("a network record after its disclosure request was resolved");
                }
                if current.network_outcome.is_some() {
                    return Err("more than one network outcome for one request");
                }
                current.network_outcome = str_field("outcome").map(str::to_owned);
            }
            "disclosure_outcome" => {
                let fields = [
                    "ts",
                    "agent_id",
                    "turn",
                    "request_id",
                    "event",
                    "transmission",
                    "source_action_id",
                    "outcome",
                    "reason",
                ];
                if !exact_keys(record, &fields, &[]) {
                    return Err("a malformed disclosure outcome");
                }
                let Some(current) = pending.as_mut() else {
                    return Err("a disclosure outcome without an allow");
                };
                if !current.allowed
                    || current.resolved
                    || u64_field("turn") != Some(current.turn)
                    || u64_field("transmission") != Some(current.transmission)
                    || str_field("source_action_id") != source.as_deref()
                {
                    return Err("a disclosure outcome without an allow");
                }
                if str_field("request_id") != Some(request_of(current.turn).as_str()) {
                    return Err("a disclosure outcome for another request than its decision's");
                }
                let (Some(outcome), Some(reason)) = (str_field("outcome"), str_field("reason"))
                else {
                    return Err("a malformed disclosure outcome");
                };
                if !DISCLOSURE_OUTCOME_REASONS.contains(&reason) {
                    return Err("a malformed disclosure outcome");
                }
                if !outcome_fits(
                    outcome,
                    reason,
                    current.network_decided,
                    current.network_outcome.as_deref(),
                ) {
                    return Err("a disclosure outcome the network records cannot lead to");
                }
                match outcome {
                    "not_transmitted" => found.not_transmitted += 1,
                    "possibly_transmitted" => found.possibly_transmitted += 1,
                    _ => found.completed += 1,
                }
                current.resolved = true;
            }
            "agent_end"
                if pending
                    .as_ref()
                    .is_some_and(|current| current.allowed && !current.resolved) =>
            {
                return Err("an end after an allow with no disclosure outcome");
            }
            _ => {}
        }
    }
    if pending
        .as_ref()
        .is_some_and(|current| current.allowed && !current.resolved)
    {
        found.indeterminate += 1;
    }
    Ok(found)
}

// ---- Slice 3C-1: the session's startup grant chain ----

/// How a session's startup grants read, once they are found consistent (Slice 3C-1, Addendum
/// D2.1; Round 1, P2-3). Only what the records say: a visible record never shows that its sync
/// was confirmed. Every variant keeps which grants were seen: a test that expects a write grant
/// checks `write` itself (the checker is never asked to require one).
#[derive(Debug, PartialEq, Eq)]
pub enum StartupChain {
    /// The grants, in order and correlated, followed by a legitimate first record of the
    /// session: its first request's decision (turn 1, under its own request id, to the
    /// disclosure grant's recipient if there is one), or an end that a session with no request
    /// can have.
    Valid {
        listing: bool,
        read: bool,
        write: bool,
        disclosure: bool,
    },
    /// The records end right after a **complete** chain: one that ends with the disclosure
    /// grant, after which no grant can follow. That is valid evidence of the startup grants; the
    /// session itself is incomplete (no request or end is recorded).
    GrantsComplete {
        listing: bool,
        read: bool,
        write: bool,
        disclosure: bool,
    },
    /// The records end after a consistent prefix to which another grant could still be added
    /// (a write grant still awaiting the disclosure grant, or a read grant alone, say): the
    /// startup did not complete, which is not a contradiction. A read-only session cut off
    /// after its read grant looks the same: the records cannot show that no grant was due.
    Incomplete {
        listing: bool,
        read: bool,
        write: bool,
        disclosure: bool,
    },
}

/// Why a startup chain was refused.
#[derive(Debug, PartialEq, Eq)]
pub enum ChainError {
    /// A line of the log is not a complete JSON object (for example a partial last line), a
    /// record cannot be placed in a session, or a record does not have exactly its fixed fields
    /// with their types.
    Malformed(&'static str),
    /// The records contradict the approved order or correlation.
    Contradictory(&'static str),
}

/// The event kinds `audit.rs` writes only for agent sessions. Each needs a usable `agent_id`
/// before anything else is looked at (Round 1, P2-3), so none is ever silently dropped from a
/// session by the filter on `agent_id`. `decision` and `outcome` are shared with `run` and
/// `compare` (whose records carry neither `agent_id` nor `turn`): one of those needs a usable
/// `agent_id` only if it carries either field, the rule `agent_sessions` uses.
const AGENT_ONLY_EVENTS: [&str; 8] = [
    "fs_grant",
    "disclosure_grant",
    "fs_decision",
    "fs_outcome",
    "disclosure_decision",
    "disclosure_outcome",
    "agent_action",
    "agent_end",
];

/// Whether `text` has the **textual format** of the writer's timestamps (`now_rfc3339`):
/// `YYYY-MM-DDTHH:MM:SSZ`, digits where digits go (Round 2, P3-R2-2). It is a format check
/// only: it does not check calendar or clock ranges, so `2026-99-99T99:99:99Z` passes, and a
/// timestamp that passes is not thereby one the writer could have made.
fn is_timestamp(text: &str) -> bool {
    let bytes = text.as_bytes();
    bytes.len() == 20
        && bytes.iter().enumerate().all(|(at, byte)| match at {
            4 | 7 => *byte == b'-',
            10 => *byte == b'T',
            13 | 16 => *byte == b':',
            19 => *byte == b'Z',
            _ => byte.is_ascii_digit(),
        })
}

/// The one reading of a `disclosure_grant` record's schema (Round 1, P2-2), shared by
/// `disclosure_lifecycle` and `startup_chain` so the two can never read it differently: exactly
/// its fixed fields, a writer's timestamp, `source` `read_file`, the recipient, model, target
/// and endpoint path as strings, and the file identity and both byte limits as whole numbers.
fn disclosure_grant_of(record: &serde_json::Value) -> Option<GrantSeen> {
    const FIELDS: [&str; 12] = [
        "ts",
        "agent_id",
        "event",
        "source",
        "file_dev",
        "file_ino",
        "recipient",
        "model",
        "target",
        "endpoint_path",
        "max_content_bytes",
        "max_request_bytes",
    ];
    let str_field = |field: &str| record.get(field).and_then(serde_json::Value::as_str);
    let u64_field = |field: &str| record.get(field).and_then(serde_json::Value::as_u64);
    let well_formed = exact_keys(record, &FIELDS, &[])
        && str_field("ts").is_some_and(is_timestamp)
        && str_field("agent_id").is_some_and(|id| !id.is_empty())
        && str_field("source") == Some("read_file")
        && str_field("model").is_some()
        && str_field("endpoint_path").is_some()
        && u64_field("max_content_bytes").is_some()
        && u64_field("max_request_bytes").is_some();
    if !well_formed {
        return None;
    }
    Some(GrantSeen {
        recipient: str_field("recipient")?.to_owned(),
        target: str_field("target")?.to_owned(),
        file_dev: u64_field("file_dev")?,
        file_ino: u64_field("file_ino")?,
    })
}

/// The fields `audit.rs` gives an agent's request decision (`DecisionRecord` with `agent_id` and
/// `turn`, and without `compare_id`).
const AGENT_DECISION_FIELDS: [&str; 9] = [
    "ts",
    "request_id",
    "agent_id",
    "turn",
    "event",
    "model",
    "target",
    "decision",
    "reason",
];

/// An agent request's decision in the session (Round 2, P2-R2-2): exactly its fields with their
/// types (malformed otherwise), and then its own request id, `<agent_id>-<turn>` (contradictory
/// otherwise). Returns its turn, model and target.
fn agent_decision<'a>(
    record: &'a serde_json::Value,
    id: &str,
) -> Result<(u64, &'a str, &'a str), ChainError> {
    let str_field = |field: &str| record.get(field).and_then(serde_json::Value::as_str);
    let shape = (
        exact_keys(record, &AGENT_DECISION_FIELDS, &[]),
        record.get("turn").and_then(serde_json::Value::as_u64),
        str_field("request_id"),
        str_field("model"),
        str_field("target"),
        str_field("reason"),
        str_field("decision"),
    );
    let (true, Some(turn), Some(request_id), Some(model), Some(target), Some(_), Some(decision)) =
        shape
    else {
        return Err(ChainError::Malformed(
            "a request decision without exactly its fields",
        ));
    };
    if decision != "allow" && decision != "deny" {
        return Err(ChainError::Malformed(
            "a request decision without exactly its fields",
        ));
    }
    if request_id != format!("{id}-{turn}") {
        return Err(ChainError::Contradictory(
            "a request decision under another request's identity",
        ));
    }
    Ok((turn, model, target))
}

/// The fields `audit.rs` gives an `agent_end` record (`AgentEndRecord`).
const AGENT_END_FIELDS: [&str; 7] = [
    "ts",
    "agent_id",
    "event",
    "end",
    "requests",
    "actions",
    "rejections",
];

/// The fields `audit.rs` gives an `agent_action` record (`ActionRecord`).
const AGENT_ACTION_FIELDS: [&str; 9] = [
    "ts",
    "agent_id",
    "turn",
    "request_id",
    "event",
    "action",
    "status",
    "note",
    "reply_bytes",
];

/// A parsed action in the session (Round 2, P2-R2-1), read only so a write denial can be tied to
/// it: exactly its fields with their types (malformed otherwise), and its own request id
/// (contradictory otherwise). Returns its turn and action name.
fn parsed_action<'a>(
    record: &'a serde_json::Value,
    id: &str,
) -> Result<(u64, &'a str), ChainError> {
    let str_field = |field: &str| record.get(field).and_then(serde_json::Value::as_str);
    let u64_field = |field: &str| record.get(field).and_then(serde_json::Value::as_u64);
    let shape = (
        exact_keys(record, &AGENT_ACTION_FIELDS, &[]),
        u64_field("turn"),
        str_field("request_id"),
        str_field("action"),
        str_field("status"),
        str_field("note"),
        u64_field("reply_bytes"),
    );
    let (true, Some(turn), Some(request_id), Some(action), Some(_), Some(_), Some(_)) = shape
    else {
        return Err(ChainError::Malformed(
            "a parsed action without exactly its fields",
        ));
    };
    if request_id != format!("{id}-{turn}") {
        return Err(ChainError::Contradictory(
            "a parsed action under another request's identity",
        ));
    }
    Ok((turn, action))
}

/// A `write_file` decision anywhere in the session (Round 1, P2-3; Round 2, P2-R2-1). It must be
/// exactly the unchanged denial record (`agent.rs` writes it through `write_fs_decision`).
/// **Shape first:** exactly its fields, each with its type, or it is malformed, whatever its
/// values. **Then values:** a write operation, or anything but the denial's decision, operation
/// and reason, is contradictory; so are the identifiers of another request or action
/// (`<agent_id>-<turn>`, `<agent_id>-<turn>:1`) and another workspace than the grants'. Returns
/// its turn, which the caller ties to the session's own parsed write proposal.
fn write_denial(
    record: &serde_json::Value,
    id: &str,
    workspace: Option<(u64, u64)>,
) -> Result<u64, ChainError> {
    const FIELDS: [&str; 12] = [
        "ts",
        "agent_id",
        "turn",
        "request_id",
        "action_id",
        "event",
        "action",
        "operation",
        "resource_dev",
        "resource_ino",
        "decision",
        "reason",
    ];
    let str_field = |field: &str| record.get(field).and_then(serde_json::Value::as_str);
    let u64_field = |field: &str| record.get(field).and_then(serde_json::Value::as_u64);
    let shape = (
        exact_keys(record, &FIELDS, &[]),
        u64_field("turn"),
        str_field("request_id"),
        str_field("action_id"),
        (str_field("action"), str_field("operation")),
        (str_field("decision"), str_field("reason")),
        (u64_field("resource_dev"), u64_field("resource_ino")),
    );
    let (
        true,
        Some(turn),
        Some(request_id),
        Some(action_id),
        (Some(_), Some(operation)),
        (Some(decision), Some(reason)),
        (Some(dev), Some(ino)),
    ) = shape
    else {
        return Err(ChainError::Malformed(
            "a write decision without exactly its fields",
        ));
    };
    if operation == "write_file" {
        return Err(ChainError::Contradictory(
            "a write allow or a write outcome",
        ));
    }
    if (decision, operation, reason) != ("deny", "none", "writing files is not available") {
        return Err(ChainError::Contradictory(
            "a write decision other than the denial",
        ));
    }
    let request = format!("{id}-{turn}");
    if request_id != request || action_id != format!("{request}:1") {
        return Err(ChainError::Contradictory(
            "a write denial under another request's or action's identity",
        ));
    }
    if workspace.is_some_and(|granted| granted != (dev, ino)) {
        return Err(ChainError::Contradictory(
            "a write denial in another workspace than the grants'",
        ));
    }
    Ok(turn)
}

/// A session record after the grants, once its shape is known to be right.
enum AfterGrants<'a> {
    /// A request's decision: its turn, model and target.
    Request(u64, &'a str, &'a str),
    /// An `agent_end`: its end and its three counts.
    End(&'a str, (u64, u64, u64)),
    /// A parsed action: its turn and action name.
    Action(u64, &'a str),
    /// The write denial of the given turn.
    WriteDenial(u64),
    /// Any other filesystem decision (a listing's or a read's): only its identifiers are read,
    /// to tie it to a parsed write proposal (Round 3, P2-R3-1).
    OtherDecision(&'a serde_json::Value),
    /// Any other record (an outcome, a listing's or read's outcome, a disclosure record): not
    /// this checker's to read.
    Other,
}

/// Whether a filesystem decision names the action of the session's turn `turn`: its `turn`, its
/// `request_id` (`<agent_id>-<turn>`) or its `action_id` (`<agent_id>-<turn>:1`), whatever else
/// it says (Round 3, P2-R3-1). Each turn has one action, so such a decision is for that action.
fn names_action(record: &serde_json::Value, id: &str, turn: u64) -> bool {
    let str_field = |field: &str| record.get(field).and_then(serde_json::Value::as_str);
    let request = format!("{id}-{turn}");
    record.get("turn").and_then(serde_json::Value::as_u64) == Some(turn)
        || str_field("request_id") == Some(request.as_str())
        || str_field("action_id") == Some(format!("{request}:1").as_str())
}

/// Reads one of the session's records after the grants, shape first (Round 2): request
/// decisions, ends, parsed actions and write decisions must have exactly their fields with their
/// types. Every `fs_decision` needs its `action` as a string, so a decision that loses its
/// `action` can no longer slip past the write-denial check (Round 2, P2-R2-1).
fn after_grants<'a>(
    event: &str,
    record: &'a serde_json::Value,
    id: &str,
    workspace: Option<(u64, u64)>,
) -> Result<AfterGrants<'a>, ChainError> {
    let str_field = |field: &str| record.get(field).and_then(serde_json::Value::as_str);
    let u64_field = |field: &str| record.get(field).and_then(serde_json::Value::as_u64);
    match event {
        "decision" => {
            let (turn, model, target) = agent_decision(record, id)?;
            Ok(AfterGrants::Request(turn, model, target))
        }
        "agent_end" => {
            let shape = (
                exact_keys(record, &AGENT_END_FIELDS, &[]),
                str_field("end"),
                u64_field("requests"),
                u64_field("actions"),
                u64_field("rejections"),
            );
            let (true, Some(end), Some(requests), Some(actions), Some(rejections)) = shape else {
                return Err(ChainError::Malformed("an end without exactly its fields"));
            };
            Ok(AfterGrants::End(end, (requests, actions, rejections)))
        }
        "agent_action" => {
            let (turn, action) = parsed_action(record, id)?;
            Ok(AfterGrants::Action(turn, action))
        }
        "fs_decision" => match str_field("action") {
            None => Err(ChainError::Malformed(
                "a filesystem decision without its action",
            )),
            Some("write_file") => Ok(AfterGrants::WriteDenial(write_denial(
                record, id, workspace,
            )?)),
            Some(_) if str_field("operation") == Some("write_file") => Ok(
                AfterGrants::WriteDenial(write_denial(record, id, workspace)?),
            ),
            Some(_) => Ok(AfterGrants::OtherDecision(record)),
        },
        "fs_outcome"
            if str_field("operation") != Some("list_root")
                && str_field("operation") != Some("read_file") =>
        {
            Err(ChainError::Contradictory(
                "a write allow or a write outcome",
            ))
        }
        _ => Ok(AfterGrants::Other),
    }
}

/// The session's first record after its grants (Round 1, P2-3), which is what shows that the
/// startup went on: either its first request's decision (already read with exactly its fields
/// by `agent_decision`, Round 2, P2-R2-2), at turn 1 and, after a disclosure grant, to that
/// grant's recipient and target; or an end (already read with exactly its fields) that the
/// check before the first request can give (`possible_ends` with no request), with no request,
/// action or rejection counted. Anything else is contradictory.
fn first_record(seen: &AfterGrants, disclosure: Option<&GrantSeen>) -> Result<(), ChainError> {
    match seen {
        AfterGrants::Request(turn, model, target) => {
            if *turn != 1 {
                return Err(ChainError::Contradictory(
                    "a first request under another request's identity",
                ));
            }
            if disclosure.is_some_and(|grant| grant.recipient != *model || grant.target != *target)
            {
                return Err(ChainError::Contradictory(
                    "a first request to another recipient than the disclosure grant's",
                ));
            }
            Ok(())
        }
        AfterGrants::End(end, counts) => {
            if !possible_ends(None).contains(end) || *counts != (0, 0, 0) {
                return Err(ChainError::Contradictory(
                    "an end right after the grants that a session with no request cannot have",
                ));
            }
            Ok(())
        }
        _ => Err(ChainError::Contradictory(
            "a first record after the grants that is neither the first request nor an end before it",
        )),
    }
}

/// Checks session `id`'s startup grants, in log order, in `log` (the whole audit log text):
///
/// - **placing records** (Round 1, P2-3): every record of a kind written only for agent
///   sessions (`AGENT_ONLY_EVENTS`), and every `decision` or `outcome` carrying `agent_id` or
///   `turn`, needs a usable (non-empty string) `agent_id`, or the log is malformed; only then are
///   the session's records picked out. `run` and `compare` records, other sessions' records and
///   records of kinds unknown here are left alone. Each of the session's records needs a
///   timestamp in the writer's textual format (`is_timestamp`, a format check only);
/// - the order is: an optional listing grant (`list_root`), an optional read grant
///   (`read_file`), a write grant (`write_file`) only after a read grant, an optional disclosure
///   grant, and then the session's first other record (`first_record`);
/// - each grant has exactly its fixed fields with their types (the disclosure grant through
///   `disclosure_grant_of`, as `disclosure_lifecycle` reads it); the read and write grants name
///   the listing grant's workspace (Round 1, P2-2) and the same workspace and file as each
///   other, and the disclosure grant names that file;
/// - no grant appears twice, out of order, or after the first other record;
/// - a write grant needs the disclosure grant before the first other record (a request, an
///   `agent_end`, anything): otherwise that record is contradictory;
/// - **the valid-prefix rule** (D2.1): when the records end after a consistent prefix, the
///   result is `Incomplete`, and only then is an absent disclosure grant not a contradiction;
///   when they end right after the disclosure grant, it is `GrantsComplete`;
/// - after the grants, request decisions, ends, parsed actions and write decisions are read
///   shape first (`after_grants`, Round 2): exactly their fields with their types, or the log is
///   malformed, before any value is compared; every `fs_decision` needs its `action`;
/// - anywhere in the session, a write decision must be exactly the unchanged denial
///   (`write_denial`), for the session's latest request, right after that request's own parsed
///   `write_file` action and before any other decision for it (Round 2, P2-R2-1); any write
///   allow or outcome other than a listing's or a read's is contradictory (none can exist in
///   this checkpoint);
/// - a parsed write proposal gets at most one filesystem decision, the denial, and none once
///   the session has ended (Round 3, P2-R3-1; completed in Round 4, P2-R4-1):
///   - only a turn's first parsed `write_file` action, before the session's `agent_end`, can
///     await a denial. A denial after the end, a second denial, and a denial after the same
///     proposal is parsed again (alone, or with its request and outcome again) are
///     contradictory. The end is final: no later record under the session id, a replayed turn
///     or a new one, makes a denial eligible again;
///   - any other filesystem decision naming a parsed write proposal's action (by its turn,
///     request id or action id) is contradictory wherever it stands in the session: before the
///     proposal, between it and its denial, after the denial, or after the end. These are
///     compared once all the session's records are read, so any other error later in the
///     session is reported first;
///   - a proposal stopped before policy, with no decision, stays valid; a decision naming none
///     of the session's write proposals, and other sessions' records, are left alone. Nothing
///     else about listing or read decisions is checked;
/// - a line that is not a complete JSON object is malformed.
///
/// Consistency is all it establishes, as with `agent_sessions`: not that a record is authentic
/// or that its sync was confirmed. Ordinary read-and-disclose sessions with no write grant are
/// valid; the checker is never asked to require a write grant.
pub fn startup_chain(log: &str, id: &str) -> Result<StartupChain, ChainError> {
    #[derive(PartialEq, PartialOrd)]
    enum Stage {
        Start,
        Listing,
        Read,
        Write,
        Disclosure,
    }
    let mut records = Vec::new();
    let mut lines = log.split('\n').peekable();
    while let Some(line) = lines.next() {
        if line.is_empty() && lines.peek().is_none() {
            break;
        }
        match serde_json::from_str::<serde_json::Value>(line) {
            Ok(record) if record.is_object() && lines.peek().is_some() => records.push(record),
            _ => {
                return Err(ChainError::Malformed(
                    "a line that is not a complete JSON object",
                ));
            }
        }
    }
    let mut session = Vec::new();
    for record in &records {
        let event = kind_of(record).ok_or(ChainError::Malformed("a record without an event"))?;
        let agent_only = AGENT_ONLY_EVENTS.contains(&event);
        let shared_with_agent_fields = matches!(event, "decision" | "outcome")
            && (record.get("agent_id").is_some() || record.get("turn").is_some());
        if !agent_only && !shared_with_agent_fields {
            continue;
        }
        match record.get("agent_id").and_then(serde_json::Value::as_str) {
            Some(owner) if !owner.is_empty() => {
                if owner == id {
                    session.push((event, record));
                }
            }
            _ => {
                return Err(ChainError::Malformed(
                    "an agent record with no usable agent_id",
                ));
            }
        }
    }
    let mut stage = Stage::Start;
    let (mut listing, mut read, mut write, mut disclosure) = (false, false, false, false);
    let mut workspace: Option<(u64, u64)> = None;
    let mut file: Option<(u64, u64, u64, u64)> = None;
    let mut recipient: Option<GrantSeen> = None;
    // The turn of the session's latest request, and of a parsed write proposal awaiting its
    // decision (Round 2, P2-R2-1); the turn of every parsed write proposal in the session,
    // decided or not, and every other filesystem decision, compared once all the session's
    // records are read (Round 3, P2-R3-1; Round 4, P2-R4-1); and whether the session has
    // ended, which is final (Round 4).
    let mut request: Option<u64> = None;
    let mut proposal: Option<u64> = None;
    let mut writes: Vec<u64> = Vec::new();
    let mut others: Vec<&serde_json::Value> = Vec::new();
    let mut ended = false;
    let mut started = false;
    for (event, record) in session {
        let str_field = |field: &str| record.get(field).and_then(serde_json::Value::as_str);
        let u64_field = |field: &str| record.get(field).and_then(serde_json::Value::as_u64);
        if !str_field("ts").is_some_and(is_timestamp) {
            return Err(ChainError::Malformed(
                "a session record without a timestamp in the writer's format",
            ));
        }
        let grant_stage = match (event, str_field("capability")) {
            ("fs_grant", Some("list_root")) => Stage::Listing,
            ("fs_grant", Some("read_file")) => Stage::Read,
            ("fs_grant", Some("write_file")) => Stage::Write,
            ("fs_grant", _) => return Err(ChainError::Malformed("a grant of no known capability")),
            ("disclosure_grant", _) => Stage::Disclosure,
            _ => {
                let seen = after_grants(event, record, id, workspace)?;
                if !started {
                    if stage == Stage::Write {
                        return Err(ChainError::Contradictory(
                            "a write grant without the disclosure grant before the first other record",
                        ));
                    }
                    first_record(&seen, recipient.as_ref())?;
                    started = true;
                }
                // Round 2, P2-R2-1: a write denial must follow, in this session, the request it
                // names and then that request's parsed `write_file` action, with no other
                // decision for that action before it. A parsed write proposal stopped before
                // policy (Ctrl-C, the deadline) simply has no denial. Round 3, P2-R3-1: the end
                // closes a pending proposal, and no other decision may name a write proposal.
                // Round 4, P2-R4-1: only a turn's first parsed write proposal, before the end, can
                // await a denial, so neither a repeated proposal nor any record after the end
                // makes a denial eligible again; the other decisions are compared after the loop.
                match seen {
                    AfterGrants::Request(turn, ..) => {
                        request = Some(turn);
                        proposal = None;
                    }
                    AfterGrants::Action(turn, action) => {
                        let write = action == "write_file";
                        let first = write && !writes.contains(&turn);
                        proposal = (first && !ended && request == Some(turn)).then_some(turn);
                        if write {
                            writes.push(turn);
                        }
                    }
                    AfterGrants::WriteDenial(turn) => {
                        if proposal != Some(turn) {
                            return Err(ChainError::Contradictory(
                                "a write denial that does not follow its own parsed write proposal",
                            ));
                        }
                        proposal = None;
                    }
                    AfterGrants::OtherDecision(decision) => others.push(decision),
                    AfterGrants::End(..) => {
                        ended = true;
                        request = None;
                        proposal = None;
                    }
                    AfterGrants::Other => {}
                }
                continue;
            }
        };
        if started {
            return Err(ChainError::Contradictory(
                "a grant after the session's first other record",
            ));
        }
        if grant_stage <= stage {
            return Err(ChainError::Contradictory(
                "a grant repeated or out of order",
            ));
        }
        match grant_stage {
            Stage::Listing => {
                let fields = [
                    "ts",
                    "agent_id",
                    "event",
                    "capability",
                    "resource_dev",
                    "resource_ino",
                ];
                let ids = (u64_field("resource_dev"), u64_field("resource_ino"));
                let (true, (Some(dev), Some(ino))) = (exact_keys(record, &fields, &[]), ids) else {
                    return Err(ChainError::Malformed(
                        "a listing grant without exactly its fields",
                    ));
                };
                workspace = Some((dev, ino));
                listing = true;
            }
            Stage::Read | Stage::Write => {
                let fields = [
                    "ts",
                    "agent_id",
                    "event",
                    "capability",
                    "resource_dev",
                    "resource_ino",
                    "file_dev",
                    "file_ino",
                ];
                let ids = (
                    u64_field("resource_dev"),
                    u64_field("resource_ino"),
                    u64_field("file_dev"),
                    u64_field("file_ino"),
                );
                let (true, (Some(a), Some(b), Some(c), Some(d))) =
                    (exact_keys(record, &fields, &[]), ids)
                else {
                    return Err(ChainError::Malformed(
                        "a file grant without exactly its fields",
                    ));
                };
                if workspace.is_some_and(|granted| granted != (a, b)) {
                    return Err(ChainError::Contradictory(
                        "a file grant in another workspace than the listing grant",
                    ));
                }
                if grant_stage == Stage::Read {
                    workspace = Some((a, b));
                    file = Some((a, b, c, d));
                    read = true;
                } else {
                    if !read {
                        return Err(ChainError::Contradictory(
                            "a write grant without a read grant",
                        ));
                    }
                    if file != Some((a, b, c, d)) {
                        return Err(ChainError::Contradictory(
                            "a write grant for another file or workspace than the read grant",
                        ));
                    }
                    write = true;
                }
            }
            Stage::Disclosure => {
                let Some(seen) = disclosure_grant_of(record) else {
                    return Err(ChainError::Malformed(
                        "a disclosure grant without exactly its fields and types",
                    ));
                };
                let Some((_, _, file_dev, file_ino)) = file else {
                    return Err(ChainError::Contradictory(
                        "a disclosure grant without a read grant",
                    ));
                };
                if (seen.file_dev, seen.file_ino) != (file_dev, file_ino) {
                    return Err(ChainError::Contradictory(
                        "a disclosure grant for another file than the read grant",
                    ));
                }
                recipient = Some(seen);
                disclosure = true;
            }
            Stage::Start => {}
        }
        stage = grant_stage;
    }
    // Round 4, P2-R4-1: no filesystem decision other than its denial may name a parsed write
    // proposal, wherever it stands in the session: before the proposal, between it and its
    // denial, after the denial, or after the end.
    if others
        .iter()
        .any(|decision| writes.iter().any(|&turn| names_action(decision, id, turn)))
    {
        return Err(ChainError::Contradictory(
            "another filesystem decision for a parsed write proposal",
        ));
    }
    Ok(if started {
        StartupChain::Valid {
            listing,
            read,
            write,
            disclosure,
        }
    } else if stage == Stage::Disclosure {
        StartupChain::GrantsComplete {
            listing,
            read,
            write,
            disclosure,
        }
    } else {
        StartupChain::Incomplete {
            listing,
            read,
            write,
            disclosure,
        }
    })
}
