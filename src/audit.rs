//! The audit log: one JSON object per line, appended and synced to disk before the
//! program moves on. Every request gets a `decision` record before any connection is
//! made, and (if allowed) an `outcome` record when it ends.
//!
//! The file calls (`append`, `sync`) are ordinary blocking calls, so each write runs on a
//! helper thread (`tokio::task::spawn_blocking`) while the caller waits for it, racing the
//! wait against Ctrl-C and `AUDIT_WRITE_TIMEOUT`. A stalled disk therefore can't keep Ctrl-C
//! from working. Dropping the wait does NOT cancel the write: the helper thread stays stuck
//! in the file call until the operating system returns, and the line may still reach the
//! disk later. That is why a write that was given up on is reported as *unconfirmed* (it may
//! or may not be in the log), and why the log then refuses every further write: nothing
//! more is recorded or connected to after an abandoned write.

use crate::disclosure::{Carrying, PreparedRequest, RecipientBinding};
use crate::fs_policy::{ActionRef, ListRootPermit, ReadFilePermit};
use crate::workspace::{ResourceId, stable_lookup_path};
use serde::Serialize;
use std::fmt;
use std::fs::{File, OpenOptions};
use std::future::Future;
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

/// How long one audit write (append plus sync) may take, as one overall deadline.
pub const AUDIT_WRITE_TIMEOUT: Duration = Duration::from_secs(5);

/// Where audit lines go. A real file in normal use; tests can supply a sink that fails.
pub trait AuditSink: Send {
    fn append(&mut self, line: &[u8]) -> io::Result<()>;
    /// Make the appended bytes durable (for a file: flushed to the disk).
    fn sync(&mut self) -> io::Result<()>;
}

impl AuditSink for File {
    fn append(&mut self, line: &[u8]) -> io::Result<()> {
        self.write_all(line)
    }
    fn sync(&mut self) -> io::Result<()> {
        self.sync_data()
    }
}

pub struct AuditLog {
    /// `None` after a write was given up on: the sink is still in use by the stuck helper
    /// thread, so no further write is possible (see the module comment).
    sink: Option<Box<dyn AuditSink>>,
    /// True after a failed append: the log may now end partway through a line.
    may_end_mid_line: bool,
    write_timeout: Duration,
    /// The file `open` opened (Task 9, Slice 3B-1 Round 1): the stable lookup path it was opened
    /// by (Round 2) and the identity of the descriptor it holds (`fstat`), so a file read can
    /// protect this very file even if its path is later renamed or replaced. `None` for
    /// `from_sink` logs, and when the working directory could not be read for a relative path.
    origin: Option<(PathBuf, ResourceId)>,
}

/// Why a record is not confirmed on disk. Only `Ok(())` means confirmed.
#[derive(Debug)]
pub enum AuditError {
    /// The log could not be opened, or the append failed. A failed append can leave any
    /// part of the line behind (nothing, half, or the whole object without its newline),
    /// so the record may or may not be in the log.
    Failed(String),
    /// The line was appended but the sync failed: it may not have reached the disk.
    SyncFailed(String),
    /// Ctrl-C arrived while waiting for the write. The write may still finish later.
    Cancelled,
    /// The write took longer than the time limit. It may still finish later.
    TimedOut,
    /// An earlier write was given up on, so nothing more is written.
    Abandoned,
}

impl fmt::Display for AuditError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Failed(message) => write!(f, "audit log unavailable: {message}"),
            Self::SyncFailed(message) => write!(
                f,
                "audit record written but not confirmed on disk (sync failed): {message}"
            ),
            Self::Cancelled => write!(
                f,
                "audit write unconfirmed: cancelled while waiting for the disk; the record may or may not be in the log"
            ),
            Self::TimedOut => write!(
                f,
                "audit write unconfirmed: the disk did not answer within {AUDIT_WRITE_TIMEOUT:?}; the record may or may not be in the log"
            ),
            Self::Abandoned => write!(
                f,
                "audit log not written: an earlier write was abandoned and nothing more is recorded"
            ),
        }
    }
}

/// How a write on the helper thread ended.
enum WriteFailure {
    Append(io::Error),
    Sync(io::Error),
}

#[derive(Serialize)]
struct DecisionRecord<'a> {
    ts: String,
    request_id: &'a str,
    /// Only present for models run by `assay compare`; left out of `assay run` records.
    #[serde(skip_serializing_if = "Option::is_none")]
    compare_id: Option<&'a str>,
    /// Only present for requests made by `assay agent`; left out of other records.
    #[serde(skip_serializing_if = "Option::is_none")]
    agent_id: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    turn: Option<u32>,
    event: &'static str,
    model: &'a str,
    target: &'a str,
    decision: &'static str,
    reason: &'a str,
}

#[derive(Serialize)]
struct OutcomeRecord<'a> {
    ts: String,
    request_id: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    compare_id: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    agent_id: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    turn: Option<u32>,
    event: &'static str,
    outcome: &'static str,
    reason: &'a str,
    output_bytes: u64,
}

/// What an `agent_action` record says about the model's request. A constant, so no record can
/// ever claim more: the request was understood, nothing was decided about it, nothing ran.
pub const ACTION_STATUS: &str = "parsed_only";
pub const ACTION_NOTE: &str = "a valid request was parsed; it was not authorized and not executed";

/// Written when a model's reply was parsed as a valid action. It means *only* that: the
/// request was well formed. It is not an authorization decision (those are `decision`
/// records) and it is not a sign that anything was executed. It is written when the reply is
/// parsed, before anything is decided: in a dry run nothing is ever executed; in a workspace
/// session (Slice 3A) the one listing has its own `fs_decision` and `fs_outcome` records, and
/// this record's `status` and `note` keep their point-in-time meaning.
/// It carries the action's protocol name and the reply's size, never its content.
#[derive(Serialize)]
struct ActionRecord<'a> {
    ts: String,
    agent_id: &'a str,
    turn: u32,
    request_id: &'a str,
    event: &'static str,
    action: &'static str,
    status: &'static str,
    note: &'static str,
    reply_bytes: u64,
}

/// The eight ways an `assay agent` session can end, as written in the `end` field of its
/// `agent_end` record. A closed list (a Rust `enum`): the record can carry only one of these
/// words, never text from the model, the task or a server. `serde` writes each variant in
/// `snake_case`, so `RequestFailed` becomes `"request_failed"`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum EndToken {
    Finished,
    Denied,
    RequestFailed,
    Rejected,
    RequestLimit,
    HistoryFull,
    TimedOut,
    Cancelled,
}

impl EndToken {
    /// The word written in the record (the same text `serde` writes).
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Finished => "finished",
            Self::Denied => "denied",
            Self::RequestFailed => "request_failed",
            Self::Rejected => "rejected",
            Self::RequestLimit => "request_limit",
            Self::HistoryFull => "history_full",
            Self::TimedOut => "timed_out",
            Self::Cancelled => "cancelled",
        }
    }
}

/// Written once at the end of an `assay agent` session: the outcome Assay selected and three
/// counts. Every field is Assay's own: the session id, an `EndToken` and numbers. It is **not**
/// proof of the exit status: the command line decides that after this record is confirmed.
#[derive(Serialize)]
struct AgentEndRecord<'a> {
    ts: String,
    agent_id: &'a str,
    event: &'static str,
    end: EndToken,
    requests: u32,
    actions: u32,
    rejections: u32,
}

/// The four ways a model-requested filesystem operation can end, as written in the `outcome`
/// field of an `fs_outcome` record (Task 9, Slice 3A). A closed list, like `EndToken`.
///
/// - `Succeeded`: the operation ran to completion and its result was checked.
/// - `Failed`: it ran, or began, and reported a failure (or its result broke a limit).
/// - `NotAttempted`: it was authorized but never handed to the worker (Ctrl-C, the session
///   deadline, or a receipt that did not match).
/// - `Abandoned`: it was handed to the worker and the wait for it was given up (Ctrl-C, the
///   session deadline, or the execution time limit). Whether the worker's file call started,
///   finished or is still waiting is not known.
///
/// An `fs_decision` allow with no `fs_outcome` after it is a third state a reader must treat as
/// unknown: the operation may or may not have run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum FsOutcomeKind {
    Succeeded,
    Failed,
    NotAttempted,
    Abandoned,
}

impl FsOutcomeKind {
    /// The word written in the record (the same text `serde` writes).
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Succeeded => "succeeded",
            Self::Failed => "failed",
            Self::NotAttempted => "not_attempted",
            Self::Abandoned => "abandoned",
        }
    }
}

/// Written once at the start of an `assay agent` session with a workspace, before its first
/// request: the capability the operator granted and the identity of the admitted directory.
/// **Not its path**: the operator's path is shown on the terminal only.
///
/// Slice 3B-1: a `read_file` grant also carries `file_dev` and `file_ino`, the identity of the
/// file admitted for reading (never its path). A listing grant has neither field, so its record
/// is exactly as before.
#[derive(Serialize)]
struct FsGrantRecord<'a> {
    ts: String,
    agent_id: &'a str,
    event: &'static str,
    capability: &'static str,
    resource_dev: u64,
    resource_ino: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    file_dev: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    file_ino: Option<u64>,
}

/// The filesystem policy's decision on one parsed action. Every field is Assay's own: the ids,
/// the protocol name of the action, the operation word, the workspace's identity, `allow` or
/// `deny` and a fixed reason. **Never** the path the model proposed, a file name or task text.
/// Slice 3B-1: the allow of a read also carries `file_dev` and `file_ino` (the admitted file);
/// every other decision record has neither field and is exactly as before.
#[derive(Serialize)]
struct FsDecisionRecord<'a> {
    ts: String,
    agent_id: &'a str,
    turn: u32,
    request_id: &'a str,
    action_id: &'a str,
    event: &'static str,
    action: &'static str,
    operation: &'static str,
    resource_dev: u64,
    resource_ino: u64,
    decision: &'static str,
    reason: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    file_dev: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    file_ino: Option<u64>,
}

/// How an allowed filesystem operation ended: a fixed category, a fixed reason and two counts
/// (entries and name bytes, both 0 unless it succeeded). **Never** a file name, a path or the
/// text of a system error.
#[derive(Serialize)]
struct FsOutcomeRecord<'a> {
    ts: String,
    agent_id: &'a str,
    turn: u32,
    request_id: &'a str,
    action_id: &'a str,
    event: &'static str,
    operation: &'static str,
    outcome: FsOutcomeKind,
    reason: &'static str,
    entries: u64,
    name_bytes: u64,
}

/// How an allowed read ended (Slice 3B-1): the same `fs_outcome` event as a listing's, with
/// `operation: "read_file"` and one count, `content_bytes` (the bytes read, 0 unless it
/// succeeded), in place of a listing's two. **Never** the contents, a hash of them, the path or
/// the text of a system error. A listing's outcome record is unchanged.
#[derive(Serialize)]
struct FsReadOutcomeRecord<'a> {
    ts: String,
    agent_id: &'a str,
    turn: u32,
    request_id: &'a str,
    action_id: &'a str,
    event: &'static str,
    operation: &'static str,
    outcome: FsOutcomeKind,
    reason: &'static str,
    content_bytes: u64,
}

/// Proof, inside the program, that the `fs_decision` **allow** record for one permit was
/// appended and synced: it carries that permit's action ids, operation and resource. Only
/// `AuditLog::record_fs_allow` makes one, and only after a confirmed write; its fields are
/// private and it is neither `Clone` nor `Copy`. A denial makes no receipt. It is not a
/// credential outside the program and is never written anywhere.
#[derive(Debug)]
pub(crate) struct AllowReceipt {
    at: ActionRef,
    /// The action's protocol name, copied from the permit (never supplied by a caller).
    kind: &'static str,
    operation: &'static str,
    resource: ResourceId,
}

impl AllowReceipt {
    pub(crate) fn action(&self) -> &ActionRef {
        &self.at
    }

    pub(crate) fn kind(&self) -> &'static str {
        self.kind
    }

    pub(crate) fn operation(&self) -> &'static str {
        self.operation
    }

    pub(crate) fn resource(&self) -> ResourceId {
        self.resource
    }
}

/// Proof, inside the program, that the `fs_decision` **allow** record for one read permit was
/// appended and synced (Slice 3B-1): that permit's action ids and name, the read operation, the
/// workspace and the admitted file. Only `AuditLog::record_fs_allow_read` makes one, only after
/// a confirmed write. A separate type from `AllowReceipt`, so a listing receipt can never
/// confirm a read permit, or the other way round. Not `Clone` or `Copy`; never written anywhere.
#[derive(Debug)]
pub(crate) struct ReadAllowReceipt {
    at: ActionRef,
    kind: &'static str,
    operation: &'static str,
    workspace: ResourceId,
    file: ResourceId,
}

impl ReadAllowReceipt {
    pub(crate) fn action(&self) -> &ActionRef {
        &self.at
    }

    pub(crate) fn kind(&self) -> &'static str {
        self.kind
    }

    pub(crate) fn operation(&self) -> &'static str {
        self.operation
    }

    pub(crate) fn workspace(&self) -> ResourceId {
        self.workspace
    }

    pub(crate) fn file(&self) -> ResourceId {
        self.file
    }
}

/// The three ways a request that may carry the file text can end, as far as the client can
/// establish it (Task 9, Slice 3B-2), written in the `outcome` of a `disclosure_outcome` record.
///
/// - `NotTransmitted`: the request was never submitted (Ctrl-C or the deadline before dialling,
///   a refused or timed-out connection, a failed handshake, or a missing network allow): no
///   byte of it was written.
/// - `PossiblyTransmitted`: it was submitted and then did not complete (any error, timeout,
///   status, Ctrl-C or deadline): some, all or none of it may have reached the recipient.
/// - `ExchangeCompleted`: a 200 stream ended with `[DONE]` and the connection was closed. It
///   says nothing about processing, use, retention or deletion by the service.
///
/// An allowed `disclosure_decision` with no `disclosure_outcome` after it is a fourth state a
/// reader must treat as unknown (possibly transmitted).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum DisclosureOutcomeKind {
    NotTransmitted,
    PossiblyTransmitted,
    ExchangeCompleted,
}

impl DisclosureOutcomeKind {
    /// The word written in the record (the same text `serde` writes).
    pub fn as_str(self) -> &'static str {
        match self {
            Self::NotTransmitted => "not_transmitted",
            Self::PossiblyTransmitted => "possibly_transmitted",
            Self::ExchangeCompleted => "exchange_completed",
        }
    }
}

/// Written once at the start of a session with a disclosure grant (Slice 3B-2), after its
/// `fs_grant` records and before its first request: the file whose read result may be sent
/// (by identity, never its path), the recipient (configuration metadata: its name, model
/// identifier, address and endpoint path) and the two limits.
#[derive(Serialize)]
struct DisclosureGrantRecord<'a> {
    ts: String,
    agent_id: &'a str,
    event: &'static str,
    source: &'static str,
    file_dev: u64,
    file_ino: u64,
    recipient: &'a str,
    model: &'a str,
    target: String,
    endpoint_path: &'a str,
    max_content_bytes: u64,
    max_request_bytes: u64,
}

/// The decision on one request that may carry the file text (Slice 3B-2): which request and
/// transmission, which read it comes from (`source_action_id`), the recipient, `allow` or
/// `deny`, a fixed reason, the read's `content_bytes` and, **only when a complete body was
/// prepared**, `body_bytes` (its exact serialized length: descriptive, not proof of content).
/// Never the text, the path, a hash, the body, model text or server text.
#[derive(Serialize)]
struct DisclosureDecisionRecord<'a> {
    ts: String,
    agent_id: &'a str,
    turn: u32,
    request_id: &'a str,
    event: &'static str,
    transmission: u32,
    source_action_id: &'a str,
    recipient: &'a str,
    target: String,
    decision: &'static str,
    reason: &'static str,
    content_bytes: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    body_bytes: Option<u64>,
}

/// How an allowed disclosure-bearing request ended (`DisclosureOutcomeKind`), with a fixed
/// reason. Written after the connection is closed and after the network `outcome` record.
#[derive(Serialize)]
struct DisclosureOutcomeRecord<'a> {
    ts: String,
    agent_id: &'a str,
    turn: u32,
    request_id: &'a str,
    event: &'static str,
    transmission: u32,
    source_action_id: &'a str,
    outcome: DisclosureOutcomeKind,
    reason: &'static str,
}

/// Proof, inside the program, that the `disclosure_decision` **allow** for one prepared request
/// was appended and synced (Slice 3B-2): that request's serial, its `Carrying` and its body
/// length. Only `AuditLog::record_disclosure_allow` makes one, after a confirmed write; it is
/// neither `Clone` nor `Copy`, and is used up by `PreparedRequest::authorize`.
#[derive(Debug)]
pub(crate) struct DisclosureReceipt {
    serial: u64,
    carrying: Carrying,
    body_bytes: u64,
}

impl DisclosureReceipt {
    pub(crate) fn serial(&self) -> u64 {
        self.serial
    }

    pub(crate) fn carrying(&self) -> &Carrying {
        &self.carrying
    }

    pub(crate) fn body_bytes(&self) -> u64 {
        self.body_bytes
    }
}

/// Which compare or agent session a record belongs to. Empty for plain `run` records.
#[derive(Clone, Copy, Default)]
struct Tag<'a> {
    compare_id: Option<&'a str>,
    agent_id: Option<&'a str>,
    turn: Option<u32>,
}

impl AuditLog {
    /// Opens (or creates) the log for appending. If an earlier run stopped partway
    /// through a line, a newline is added first so the next record starts cleanly.
    ///
    /// It is opened by its stable lookup path (Slice 3B-1 Round 2: a relative path is made
    /// absolute against the working directory now; see `workspace::stable_lookup_path`), and
    /// that path is what `origin` keeps. If the working directory cannot be read, the log is
    /// opened by `path` as given and has no `origin` (a file read then refuses). Messages name
    /// `path` as it was given.
    pub fn open(path: &Path) -> Result<Self, AuditError> {
        let lookup = stable_lookup_path(path);
        let mut file = OpenOptions::new()
            .read(true)
            .append(true)
            .create(true)
            .open(lookup.as_deref().unwrap_or(path))
            .map_err(|error| AuditError::Failed(format!("{}: {error}", path.display())))?;
        let metadata = file
            .metadata()
            .map_err(|error| AuditError::Failed(error.to_string()))?;
        let origin = lookup.map(|lookup| (lookup, ResourceId::of_open_file(&metadata)));
        let length = metadata.len();
        if length > 0 {
            let mut last = [0_u8; 1];
            file.seek(SeekFrom::End(-1))
                .and_then(|_| file.read_exact(&mut last))
                .map_err(|error| AuditError::Failed(error.to_string()))?;
            if last[0] != b'\n' {
                file.append(b"\n")
                    .map_err(|error| AuditError::Failed(error.to_string()))?;
            }
        }
        let mut log = Self::from_sink(Box::new(file));
        log.origin = origin;
        Ok(log)
    }

    /// The file this log writes to, if `open` opened it: its stable lookup path (the absolute
    /// path it was opened by) and the identity of the held descriptor, taken when it was opened. `None` for a `from_sink` log, which then cannot be
    /// used for a file read (its sink is not a file Assay can identify).
    pub fn origin(&self) -> Option<(&Path, ResourceId)> {
        self.origin.as_ref().map(|(path, id)| (path.as_path(), *id))
    }

    pub fn from_sink(sink: Box<dyn AuditSink>) -> Self {
        Self {
            sink: Some(sink),
            may_end_mid_line: false,
            write_timeout: AUDIT_WRITE_TIMEOUT,
            origin: None,
        }
    }

    /// Replaces the write time limit. Only tests need this, to see a timeout without
    /// waiting `AUDIT_WRITE_TIMEOUT`.
    pub fn with_write_timeout(mut self, limit: Duration) -> Self {
        self.write_timeout = limit;
        self
    }

    /// Records an authorization decision and waits until it is confirmed on disk, `cancel`
    /// fires or the time limit passes. Every `record_*` method works this way; `cancel`
    /// must not have completed already (a future must not be polled after it completes).
    pub async fn record_decision(
        &mut self,
        request_id: &str,
        model: &str,
        target: &str,
        allowed: bool,
        reason: &str,
        cancel: impl Future<Output = ()>,
    ) -> Result<(), AuditError> {
        self.write_decision(
            Tag::default(),
            request_id,
            model,
            target,
            allowed,
            reason,
            cancel,
        )
        .await
    }

    /// Like `record_decision`, for one model of an `assay compare`. All models of one
    /// compare share `compare_id`; each still has its own `request_id`.
    #[allow(clippy::too_many_arguments)]
    pub async fn record_compare_decision(
        &mut self,
        compare_id: &str,
        request_id: &str,
        model: &str,
        target: &str,
        allowed: bool,
        reason: &str,
        cancel: impl Future<Output = ()>,
    ) -> Result<(), AuditError> {
        let tag = Tag {
            compare_id: Some(compare_id),
            ..Tag::default()
        };
        self.write_decision(tag, request_id, model, target, allowed, reason, cancel)
            .await
    }

    /// Like `record_decision`, for one request of an `assay agent` session. All requests of
    /// one session share `agent_id`; `turn` counts them from 1.
    #[allow(clippy::too_many_arguments)]
    pub async fn record_agent_decision(
        &mut self,
        agent_id: &str,
        turn: u32,
        request_id: &str,
        model: &str,
        target: &str,
        allowed: bool,
        reason: &str,
        cancel: impl Future<Output = ()>,
    ) -> Result<(), AuditError> {
        let tag = Tag {
            agent_id: Some(agent_id),
            turn: Some(turn),
            ..Tag::default()
        };
        self.write_decision(tag, request_id, model, target, allowed, reason, cancel)
            .await
    }

    #[allow(clippy::too_many_arguments)]
    async fn write_decision(
        &mut self,
        tag: Tag<'_>,
        request_id: &str,
        model: &str,
        target: &str,
        allowed: bool,
        reason: &str,
        cancel: impl Future<Output = ()>,
    ) -> Result<(), AuditError> {
        self.write(
            &DecisionRecord {
                ts: now_rfc3339(),
                request_id,
                compare_id: tag.compare_id,
                agent_id: tag.agent_id,
                turn: tag.turn,
                event: "decision",
                model,
                target,
                decision: if allowed { "allow" } else { "deny" },
                reason,
            },
            cancel,
        )
        .await
    }

    pub async fn record_outcome(
        &mut self,
        request_id: &str,
        outcome: &'static str,
        reason: &str,
        output_bytes: u64,
        cancel: impl Future<Output = ()>,
    ) -> Result<(), AuditError> {
        self.write_outcome(
            Tag::default(),
            request_id,
            outcome,
            reason,
            output_bytes,
            cancel,
        )
        .await
    }

    /// Like `record_outcome`, for one model of an `assay compare`.
    pub async fn record_compare_outcome(
        &mut self,
        compare_id: &str,
        request_id: &str,
        outcome: &'static str,
        reason: &str,
        output_bytes: u64,
        cancel: impl Future<Output = ()>,
    ) -> Result<(), AuditError> {
        let tag = Tag {
            compare_id: Some(compare_id),
            ..Tag::default()
        };
        self.write_outcome(tag, request_id, outcome, reason, output_bytes, cancel)
            .await
    }

    /// Like `record_outcome`, for one request of an `assay agent` session.
    #[allow(clippy::too_many_arguments)]
    pub async fn record_agent_outcome(
        &mut self,
        agent_id: &str,
        turn: u32,
        request_id: &str,
        outcome: &'static str,
        reason: &str,
        output_bytes: u64,
        cancel: impl Future<Output = ()>,
    ) -> Result<(), AuditError> {
        let tag = Tag {
            agent_id: Some(agent_id),
            turn: Some(turn),
            ..Tag::default()
        };
        self.write_outcome(tag, request_id, outcome, reason, output_bytes, cancel)
            .await
    }

    /// Records that a reply was parsed as a valid action (see `ActionRecord`: this is not an
    /// authorization and not an execution). Same confirmation rules as every record.
    pub async fn record_agent_action(
        &mut self,
        agent_id: &str,
        turn: u32,
        request_id: &str,
        action: &'static str,
        reply_bytes: u64,
        cancel: impl Future<Output = ()>,
    ) -> Result<(), AuditError> {
        self.write(
            &ActionRecord {
                ts: now_rfc3339(),
                agent_id,
                turn,
                request_id,
                event: "agent_action",
                action,
                status: ACTION_STATUS,
                note: ACTION_NOTE,
                reply_bytes,
            },
            cancel,
        )
        .await
    }

    /// Records the operator's workspace grant for an agent session (see `FsGrantRecord`). Same
    /// confirmation rules as every record.
    pub(crate) async fn record_fs_grant(
        &mut self,
        agent_id: &str,
        capability: &'static str,
        resource: ResourceId,
        cancel: impl Future<Output = ()>,
    ) -> Result<(), AuditError> {
        self.write_fs_grant(agent_id, capability, resource, None, cancel)
            .await
    }

    /// Records the operator's grant to read one admitted file (Slice 3B-1): the workspace's
    /// identity and the file's, never its path. Same confirmation rules as every record.
    pub(crate) async fn record_fs_read_grant(
        &mut self,
        agent_id: &str,
        workspace: ResourceId,
        file: ResourceId,
        cancel: impl Future<Output = ()>,
    ) -> Result<(), AuditError> {
        self.write_fs_grant(
            agent_id,
            crate::fs_policy::READ_FILE,
            workspace,
            Some(file),
            cancel,
        )
        .await
    }

    /// Records the operator's grant to write one admitted file (Slice 3C-1): the workspace's
    /// identity and the file's, never its path, with capability `write_file`. It records the
    /// grant, not that writing is available: in this checkpoint no write is ever allowed. Same
    /// confirmation rules as every record.
    pub(crate) async fn record_fs_write_grant(
        &mut self,
        agent_id: &str,
        workspace: ResourceId,
        file: ResourceId,
        cancel: impl Future<Output = ()>,
    ) -> Result<(), AuditError> {
        self.write_fs_grant(
            agent_id,
            crate::fs_policy::WRITE_FILE,
            workspace,
            Some(file),
            cancel,
        )
        .await
    }

    async fn write_fs_grant(
        &mut self,
        agent_id: &str,
        capability: &'static str,
        resource: ResourceId,
        file: Option<ResourceId>,
        cancel: impl Future<Output = ()>,
    ) -> Result<(), AuditError> {
        self.write(
            &FsGrantRecord {
                ts: now_rfc3339(),
                agent_id,
                event: "fs_grant",
                capability,
                resource_dev: resource.dev(),
                resource_ino: resource.ino(),
                file_dev: file.map(ResourceId::dev),
                file_ino: file.map(ResourceId::ino),
            },
            cancel,
        )
        .await
    }

    /// Records a filesystem denial (see `FsDecisionRecord`). It makes no receipt.
    pub(crate) async fn record_fs_deny(
        &mut self,
        at: &ActionRef,
        action: &'static str,
        operation: &'static str,
        resource: ResourceId,
        reason: &'static str,
        cancel: impl Future<Output = ()>,
    ) -> Result<(), AuditError> {
        self.write_fs_decision(at, action, operation, resource, None, false, reason, cancel)
            .await
    }

    /// Records the allow for `permit` and, **only if the write is confirmed**, returns the
    /// receipt for exactly that permit's action, operation and resource. Any failure, including
    /// an unconfirmed write, returns no receipt, so nothing can be executed for it. The action
    /// name written is the permit's own (Slice 3A Round 1, P2-3): no caller can label a
    /// list-root allow as anything else.
    pub(crate) async fn record_fs_allow(
        &mut self,
        permit: &ListRootPermit,
        cancel: impl Future<Output = ()>,
    ) -> Result<AllowReceipt, AuditError> {
        let at = permit.action();
        self.write_fs_decision(
            at,
            permit.kind(),
            permit.operation(),
            permit.resource(),
            None,
            true,
            "operator grant: list the workspace once",
            cancel,
        )
        .await?;
        Ok(AllowReceipt {
            at: at.clone(),
            kind: permit.kind(),
            operation: permit.operation(),
            resource: permit.resource(),
        })
    }

    /// Records the allow for a read `permit` (Slice 3B-1) and, **only if the write is
    /// confirmed**, returns the receipt for exactly that permit's action, operation, workspace
    /// and file. The action name, operation and identities written are the permit's own.
    pub(crate) async fn record_fs_allow_read(
        &mut self,
        permit: &ReadFilePermit,
        cancel: impl Future<Output = ()>,
    ) -> Result<ReadAllowReceipt, AuditError> {
        let at = permit.action();
        self.write_fs_decision(
            at,
            permit.kind(),
            permit.operation(),
            permit.workspace(),
            Some(permit.file()),
            true,
            "operator grant: read the named file once",
            cancel,
        )
        .await?;
        Ok(ReadAllowReceipt {
            at: at.clone(),
            kind: permit.kind(),
            operation: permit.operation(),
            workspace: permit.workspace(),
            file: permit.file(),
        })
    }

    /// Records how an allowed read ended (see `FsReadOutcomeRecord`).
    pub(crate) async fn record_fs_read_outcome(
        &mut self,
        at: &ActionRef,
        outcome: FsOutcomeKind,
        reason: &'static str,
        content_bytes: u64,
        cancel: impl Future<Output = ()>,
    ) -> Result<(), AuditError> {
        self.write(
            &FsReadOutcomeRecord {
                ts: now_rfc3339(),
                agent_id: at.agent_id(),
                turn: at.turn(),
                request_id: at.request_id(),
                action_id: at.action_id(),
                event: "fs_outcome",
                operation: crate::fs_policy::READ_FILE,
                outcome,
                reason,
                content_bytes,
            },
            cancel,
        )
        .await
    }

    /// Records how an allowed filesystem operation ended (see `FsOutcomeRecord`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) async fn record_fs_outcome(
        &mut self,
        at: &ActionRef,
        operation: &'static str,
        outcome: FsOutcomeKind,
        reason: &'static str,
        entries: u64,
        name_bytes: u64,
        cancel: impl Future<Output = ()>,
    ) -> Result<(), AuditError> {
        self.write(
            &FsOutcomeRecord {
                ts: now_rfc3339(),
                agent_id: at.agent_id(),
                turn: at.turn(),
                request_id: at.request_id(),
                action_id: at.action_id(),
                event: "fs_outcome",
                operation,
                outcome,
                reason,
                entries,
                name_bytes,
            },
            cancel,
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    async fn write_fs_decision(
        &mut self,
        at: &ActionRef,
        action: &'static str,
        operation: &'static str,
        resource: ResourceId,
        file: Option<ResourceId>,
        allowed: bool,
        reason: &'static str,
        cancel: impl Future<Output = ()>,
    ) -> Result<(), AuditError> {
        self.write(
            &FsDecisionRecord {
                ts: now_rfc3339(),
                agent_id: at.agent_id(),
                turn: at.turn(),
                request_id: at.request_id(),
                action_id: at.action_id(),
                event: "fs_decision",
                action,
                operation,
                resource_dev: resource.dev(),
                resource_ino: resource.ino(),
                decision: if allowed { "allow" } else { "deny" },
                reason,
                file_dev: file.map(ResourceId::dev),
                file_ino: file.map(ResourceId::ino),
            },
            cancel,
        )
        .await
    }

    /// Records the operator's disclosure grant (see `DisclosureGrantRecord`). Same confirmation
    /// rules as every record.
    pub(crate) async fn record_disclosure_grant(
        &mut self,
        agent_id: &str,
        file: ResourceId,
        recipient: &RecipientBinding,
        max_content_bytes: u64,
        max_request_bytes: u64,
        cancel: impl Future<Output = ()>,
    ) -> Result<(), AuditError> {
        self.write(
            &DisclosureGrantRecord {
                ts: now_rfc3339(),
                agent_id,
                event: "disclosure_grant",
                source: crate::fs_policy::READ_FILE,
                file_dev: file.dev(),
                file_ino: file.ino(),
                recipient: recipient.name(),
                model: recipient.model(),
                target: recipient.target().to_string(),
                endpoint_path: recipient.endpoint_path(),
                max_content_bytes,
                max_request_bytes,
            },
            cancel,
        )
        .await
    }

    /// Records the allow for `prepared` and, **only if the write is confirmed**, returns the
    /// receipt for exactly that prepared request. Every field written is the prepared request's
    /// own. Any failure returns no receipt, so the request cannot be sent.
    pub(crate) async fn record_disclosure_allow(
        &mut self,
        prepared: &PreparedRequest,
        cancel: impl Future<Output = ()>,
    ) -> Result<DisclosureReceipt, AuditError> {
        let carrying = prepared.carrying();
        self.write_disclosure_decision(
            carrying,
            true,
            "operator grant: disclose the read result to this recipient",
            Some(prepared.body_bytes()),
            cancel,
        )
        .await?;
        Ok(DisclosureReceipt {
            serial: prepared.serial(),
            carrying: carrying.clone(),
            body_bytes: prepared.body_bytes(),
        })
    }

    /// Records a disclosure denial. `body_bytes` only if a complete body was prepared. It makes
    /// no receipt.
    pub(crate) async fn record_disclosure_deny(
        &mut self,
        carrying: &Carrying,
        reason: &'static str,
        body_bytes: Option<u64>,
        cancel: impl Future<Output = ()>,
    ) -> Result<(), AuditError> {
        self.write_disclosure_decision(carrying, false, reason, body_bytes, cancel)
            .await
    }

    async fn write_disclosure_decision(
        &mut self,
        carrying: &Carrying,
        allowed: bool,
        reason: &'static str,
        body_bytes: Option<u64>,
        cancel: impl Future<Output = ()>,
    ) -> Result<(), AuditError> {
        self.write(
            &DisclosureDecisionRecord {
                ts: now_rfc3339(),
                agent_id: carrying.agent_id(),
                turn: carrying.turn(),
                request_id: carrying.request_id(),
                event: "disclosure_decision",
                transmission: carrying.transmission(),
                source_action_id: carrying.source_action_id(),
                recipient: carrying.recipient().name(),
                target: carrying.recipient().target().to_string(),
                decision: if allowed { "allow" } else { "deny" },
                reason,
                content_bytes: carrying.content_bytes(),
                body_bytes,
            },
            cancel,
        )
        .await
    }

    /// Records how an allowed disclosure-bearing request ended (see `DisclosureOutcomeRecord`).
    pub(crate) async fn record_disclosure_outcome(
        &mut self,
        carrying: &Carrying,
        outcome: DisclosureOutcomeKind,
        reason: &'static str,
        cancel: impl Future<Output = ()>,
    ) -> Result<(), AuditError> {
        self.write(
            &DisclosureOutcomeRecord {
                ts: now_rfc3339(),
                agent_id: carrying.agent_id(),
                turn: carrying.turn(),
                request_id: carrying.request_id(),
                event: "disclosure_outcome",
                transmission: carrying.transmission(),
                source_action_id: carrying.source_action_id(),
                outcome,
                reason,
            },
            cancel,
        )
        .await
    }

    /// Records how an agent session ended (see `AgentEndRecord`). Same confirmation rules as
    /// every record: appended, synced, raced against `cancel` and `AUDIT_WRITE_TIMEOUT`.
    ///
    /// **If this write is not confirmed, for any reason (append failed, sync failed, time limit,
    /// Ctrl-C), the log refuses every later write** (`AuditError::Abandoned`), so no replacement
    /// end record can follow an unconfirmed one (lifecycle row 6). After a failed append or
    /// sync the sink is dropped here (for a file: closed). After a time limit or Ctrl-C the
    /// sink is already with the stuck helper thread; refusing later writes does **not** stop
    /// that thread, and its line may still reach the disk. Other record kinds keep their usual
    /// behaviour (a failed append or sync leaves the log usable).
    ///
    /// The end can only be an `EndToken`; a string does not compile:
    ///
    /// ```compile_fail,E0308
    /// # async fn f(log: &mut assay_core::audit::AuditLog) {
    /// let _ = log.record_agent_end("a1", "finished", 0, 0, 0, std::future::pending()).await;
    /// # }
    /// ```
    ///
    /// The same call with an `EndToken` compiles (so the only error above is the string):
    ///
    /// ```
    /// # async fn f(log: &mut assay_core::audit::AuditLog) {
    /// use assay_core::audit::EndToken;
    /// let _ = log.record_agent_end("a1", EndToken::Finished, 0, 0, 0, std::future::pending()).await;
    /// # }
    /// ```
    pub async fn record_agent_end(
        &mut self,
        agent_id: &str,
        end: EndToken,
        requests: u32,
        actions: u32,
        rejections: u32,
        cancel: impl Future<Output = ()>,
    ) -> Result<(), AuditError> {
        let written = self
            .write(
                &AgentEndRecord {
                    ts: now_rfc3339(),
                    agent_id,
                    event: "agent_end",
                    end,
                    requests,
                    actions,
                    rejections,
                },
                cancel,
            )
            .await;
        if written.is_err() {
            self.sink = None;
        }
        written
    }

    async fn write_outcome(
        &mut self,
        tag: Tag<'_>,
        request_id: &str,
        outcome: &'static str,
        reason: &str,
        output_bytes: u64,
        cancel: impl Future<Output = ()>,
    ) -> Result<(), AuditError> {
        self.write(
            &OutcomeRecord {
                ts: now_rfc3339(),
                request_id,
                compare_id: tag.compare_id,
                agent_id: tag.agent_id,
                turn: tag.turn,
                event: "outcome",
                outcome,
                reason,
                output_bytes,
            },
            cancel,
        )
        .await
    }

    async fn write<T: Serialize>(
        &mut self,
        record: &T,
        cancel: impl Future<Output = ()>,
    ) -> Result<(), AuditError> {
        // After a write was given up on, the sink belongs to the stuck helper thread.
        // Checked first, so no further file call (and no poll of `cancel`) happens.
        let Some(mut sink) = self.sink.take() else {
            return Err(AuditError::Abandoned);
        };
        // serde_json escapes every string, so a model name or reason can never break
        // the one-object-per-line format.
        let mut line = match serde_json::to_vec(record) {
            Ok(line) => line,
            Err(error) => {
                self.sink = Some(sink);
                return Err(AuditError::Failed(error.to_string()));
            }
        };
        line.push(b'\n');
        // If the last append failed, part of a line may already be in the log. Starting
        // this record with a newline keeps it on a line of its own, so it still parses.
        if self.may_end_mid_line {
            line.insert(0, b'\n');
        }
        // The sink moves to the helper thread and comes back with the result.
        let worker = tokio::task::spawn_blocking(move || {
            let result = match sink.append(&line) {
                Err(error) => Err(WriteFailure::Append(error)),
                // A failed sync does not mean a partial line: the append finished.
                Ok(()) => sink.sync().map_err(WriteFailure::Sync),
            };
            (sink, result)
        });
        tokio::pin!(cancel);
        // `biased` looks at the finished write first: if it is already done, that result is
        // used, even when Ctrl-C or the timer is ready too. Giving up drops `worker`, which
        // does not stop the thread.
        tokio::select! {
            biased;
            joined = worker => match joined {
                Ok((sink, result)) => {
                    self.sink = Some(sink);
                    match result {
                        Ok(()) => {
                            self.may_end_mid_line = false;
                            Ok(())
                        }
                        Err(WriteFailure::Append(error)) => {
                            self.may_end_mid_line = true;
                            Err(AuditError::Failed(error.to_string()))
                        }
                        Err(WriteFailure::Sync(error)) => {
                            self.may_end_mid_line = false;
                            Err(AuditError::SyncFailed(error.to_string()))
                        }
                    }
                }
                // The helper thread panicked: the sink is gone and the result unknown.
                Err(error) => Err(AuditError::Failed(format!("the audit writer failed: {error}"))),
            },
            () = &mut cancel => Err(AuditError::Cancelled),
            () = tokio::time::sleep(self.write_timeout) => Err(AuditError::TimedOut),
        }
    }
}

/// UTC time as `2026-11-02T14:05:09Z`. Before 1970 (a badly set clock) it falls back
/// to the epoch rather than failing, because the record matters more than the time.
fn now_rfc3339() -> String {
    let seconds = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_secs())
        .unwrap_or(0);
    format_rfc3339(seconds)
}

fn format_rfc3339(seconds_since_epoch: u64) -> String {
    let days = i64::try_from(seconds_since_epoch / 86_400).unwrap_or(0);
    let seconds_of_day = seconds_since_epoch % 86_400;
    let (year, month, day) = civil_date_from_days(days);
    format!(
        "{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}Z",
        seconds_of_day / 3_600,
        (seconds_of_day % 3_600) / 60,
        seconds_of_day % 60
    )
}

/// Howard Hinnant's days-to-civil-date algorithm, reused from the Task 0 Rust broker.
fn civil_date_from_days(days_since_epoch: i64) -> (i64, i64, i64) {
    let shifted = days_since_epoch + 719_468;
    let era = if shifted >= 0 {
        shifted
    } else {
        shifted - 146_096
    } / 146_097;
    let day_of_era = shifted - era * 146_097;
    let year_of_era =
        (day_of_era - day_of_era / 1_460 + day_of_era / 36_524 - day_of_era / 146_096) / 365;
    let mut year = year_of_era + era * 400;
    let day_of_year = day_of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
    let month_prime = (5 * day_of_year + 2) / 153;
    let day = day_of_year - (153 * month_prime + 2) / 5 + 1;
    let month = month_prime + if month_prime < 10 { 3 } else { -9 };
    if month <= 2 {
        year += 1;
    }
    (year, month, day)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formats_known_timestamps() {
        assert_eq!(format_rfc3339(0), "1970-01-01T00:00:00Z");
        assert_eq!(format_rfc3339(951_782_400), "2000-02-29T00:00:00Z");
        assert_eq!(format_rfc3339(1_793_628_309), "2026-11-02T14:05:09Z");
    }

    /// A sink that keeps every appended line, so a test can read exactly what was written.
    struct Capture(std::sync::Arc<std::sync::Mutex<Vec<u8>>>);

    impl AuditSink for Capture {
        fn append(&mut self, line: &[u8]) -> io::Result<()> {
            self.0.lock().unwrap().extend_from_slice(line);
            Ok(())
        }
        fn sync(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    #[tokio::test]
    async fn compare_id_appears_only_on_compare_records() {
        let bytes = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let mut log = AuditLog::from_sink(Box::new(Capture(std::sync::Arc::clone(&bytes))));
        let never = || std::future::pending::<()>();
        log.record_decision("r1", "m", "127.0.0.1:1", true, "ok", never())
            .await
            .unwrap();
        log.record_outcome("r1", "completed", "", 3, never())
            .await
            .unwrap();
        log.record_compare_decision("c1", "c1-1", "m", "127.0.0.1:1", true, "ok", never())
            .await
            .unwrap();
        log.record_compare_outcome("c1", "c1-1", "completed", "", 3, never())
            .await
            .unwrap();
        let text = String::from_utf8(bytes.lock().unwrap().clone()).unwrap();
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines.len(), 4);
        assert!(
            !lines[0].contains("compare_id"),
            "run decision changed shape"
        );
        assert!(
            !lines[1].contains("compare_id"),
            "run outcome changed shape"
        );
        assert!(lines[2].contains("\"compare_id\":\"c1\""));
        assert!(lines[3].contains("\"compare_id\":\"c1\""));
    }

    #[tokio::test]
    async fn run_and_compare_records_keep_their_exact_shape_and_agent_fields_appear_only_on_agent_records()
     {
        // Regression guard (Task 9, slice 2): the agent fields were added to the shared
        // record types; records of `run` and `compare` must be byte-identical to before
        // apart from the timestamp.
        let bytes = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let mut log = AuditLog::from_sink(Box::new(Capture(std::sync::Arc::clone(&bytes))));
        let never = || std::future::pending::<()>();
        log.record_decision("r1", "m", "127.0.0.1:1", true, "ok", never())
            .await
            .unwrap();
        log.record_outcome("r1", "completed", "", 3, never())
            .await
            .unwrap();
        log.record_compare_decision("c1", "c1-1", "m", "127.0.0.1:1", true, "ok", never())
            .await
            .unwrap();
        log.record_compare_outcome("c1", "c1-1", "completed", "", 3, never())
            .await
            .unwrap();
        log.record_agent_decision("a1", 2, "a1-2", "m", "127.0.0.1:1", true, "ok", never())
            .await
            .unwrap();
        log.record_agent_outcome("a1", 2, "a1-2", "completed", "", 3, never())
            .await
            .unwrap();
        log.record_agent_action("a1", 2, "a1-2", "read_file", 41, never())
            .await
            .unwrap();
        let text = String::from_utf8(bytes.lock().unwrap().clone()).unwrap();
        // Drop the timestamp so the rest can be compared exactly.
        let lines: Vec<String> = text
            .lines()
            .map(|line| {
                let (_, rest) = line.split_once("\",\"").unwrap();
                rest.to_owned()
            })
            .collect();
        assert_eq!(lines.len(), 7);
        assert_eq!(
            lines[0],
            r#"request_id":"r1","event":"decision","model":"m","target":"127.0.0.1:1","decision":"allow","reason":"ok"}"#
        );
        assert_eq!(
            lines[1],
            r#"request_id":"r1","event":"outcome","outcome":"completed","reason":"","output_bytes":3}"#
        );
        assert_eq!(
            lines[2],
            r#"request_id":"c1-1","compare_id":"c1","event":"decision","model":"m","target":"127.0.0.1:1","decision":"allow","reason":"ok"}"#
        );
        assert_eq!(
            lines[3],
            r#"request_id":"c1-1","compare_id":"c1","event":"outcome","outcome":"completed","reason":"","output_bytes":3}"#
        );
        assert_eq!(
            lines[4],
            r#"request_id":"a1-2","agent_id":"a1","turn":2,"event":"decision","model":"m","target":"127.0.0.1:1","decision":"allow","reason":"ok"}"#
        );
        assert_eq!(
            lines[5],
            r#"request_id":"a1-2","agent_id":"a1","turn":2,"event":"outcome","outcome":"completed","reason":"","output_bytes":3}"#
        );
    }

    /// The tests' own limit on one audit write, independent of the production
    /// `AUDIT_WRITE_TIMEOUT` (which the write under test already has): a mistake in a test
    /// then fails it instead of hanging it.
    const TEST_LIMIT: Duration = Duration::from_secs(10);

    async fn bounded<F: Future>(work: F) -> F::Output {
        tokio::time::timeout(TEST_LIMIT, work)
            .await
            .expect("test step took longer than TEST_LIMIT")
    }

    #[tokio::test]
    async fn an_agent_end_record_has_exactly_its_fixed_fields() {
        let bytes = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let mut log = AuditLog::from_sink(Box::new(Capture(std::sync::Arc::clone(&bytes))));
        bounded(log.record_agent_end("a1", EndToken::TimedOut, 3, 2, 1, std::future::pending()))
            .await
            .unwrap();
        let text = String::from_utf8(bytes.lock().unwrap().clone()).unwrap();
        let (_, rest) = text.trim_end().split_once("\",\"").unwrap();
        assert_eq!(
            rest,
            r#"agent_id":"a1","event":"agent_end","end":"timed_out","requests":3,"actions":2,"rejections":1}"#
        );
        assert!(text.starts_with("{\"ts\":\""), "{text}");
        assert_eq!(text.lines().count(), 1);
    }

    #[tokio::test]
    async fn each_end_token_is_written_as_its_fixed_word() {
        let all = [
            (EndToken::Finished, "finished"),
            (EndToken::Denied, "denied"),
            (EndToken::RequestFailed, "request_failed"),
            (EndToken::Rejected, "rejected"),
            (EndToken::RequestLimit, "request_limit"),
            (EndToken::HistoryFull, "history_full"),
            (EndToken::TimedOut, "timed_out"),
            (EndToken::Cancelled, "cancelled"),
        ];
        for (token, word) in all {
            let bytes = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
            let mut log = AuditLog::from_sink(Box::new(Capture(std::sync::Arc::clone(&bytes))));
            bounded(log.record_agent_end("a1", token, 0, 0, 0, std::future::pending()))
                .await
                .unwrap();
            let text = String::from_utf8(bytes.lock().unwrap().clone()).unwrap();
            let record: serde_json::Value = serde_json::from_str(text.trim()).unwrap();
            assert_eq!(record["end"], word);
            assert_eq!(token.as_str(), word, "as_str matches what serde writes");
        }
    }

    #[tokio::test]
    async fn an_agent_action_record_says_only_that_a_valid_request_was_parsed() {
        let bytes = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let mut log = AuditLog::from_sink(Box::new(Capture(std::sync::Arc::clone(&bytes))));
        log.record_agent_action("a1", 3, "a1-3", "write_file", 99, std::future::pending())
            .await
            .unwrap();
        let text = String::from_utf8(bytes.lock().unwrap().clone()).unwrap();
        let record: serde_json::Value = serde_json::from_str(text.trim()).unwrap();
        assert_eq!(record["event"], "agent_action");
        assert_eq!(record["action"], "write_file");
        assert_eq!(record["status"], "parsed_only");
        assert_eq!(
            record["note"],
            "a valid request was parsed; it was not authorized and not executed"
        );
        assert_eq!(record["reply_bytes"], 99);
        // Nothing that could mean "allowed" or "done" is in the record, and no content is.
        for word in [
            "decision",
            "allow",
            "executed\":true",
            "result",
            "content",
            "path",
        ] {
            assert!(!text.contains(&format!("\"{word}\":")), "{word}: {text}");
        }
        let keys: Vec<&str> = record
            .as_object()
            .unwrap()
            .keys()
            .map(String::as_str)
            .collect();
        for key in [
            "ts",
            "agent_id",
            "turn",
            "request_id",
            "event",
            "action",
            "status",
            "note",
            "reply_bytes",
        ] {
            assert!(keys.contains(&key), "{key}");
        }
        assert_eq!(keys.len(), 9);
    }

    /// Its first append writes half the line and then fails (a disk filling up midway).
    struct HalfThenFail {
        bytes: std::sync::Arc<std::sync::Mutex<Vec<u8>>>,
        failed_once: bool,
    }

    impl AuditSink for HalfThenFail {
        fn append(&mut self, line: &[u8]) -> io::Result<()> {
            if !self.failed_once {
                self.failed_once = true;
                self.bytes
                    .lock()
                    .unwrap()
                    .extend_from_slice(&line[..line.len() / 2]);
                return Err(io::Error::other("disk full (simulated)"));
            }
            self.bytes.lock().unwrap().extend_from_slice(line);
            Ok(())
        }
        fn sync(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    #[tokio::test]
    async fn a_record_after_a_failed_append_starts_on_a_fresh_line() {
        let bytes = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let mut log = AuditLog::from_sink(Box::new(HalfThenFail {
            bytes: std::sync::Arc::clone(&bytes),
            failed_once: false,
        }));
        let never = || std::future::pending::<()>();
        assert!(matches!(
            log.record_outcome("r1", "completed", "", 3, never()).await,
            Err(AuditError::Failed(_))
        ));
        log.record_outcome("r2", "completed", "", 4, never())
            .await
            .unwrap();
        log.record_outcome("r3", "completed", "", 5, never())
            .await
            .unwrap();
        let text = String::from_utf8(bytes.lock().unwrap().clone()).unwrap();
        let lines: Vec<&str> = text.lines().filter(|line| !line.is_empty()).collect();
        // The half line is junk, but both later records parse as their own lines.
        assert_eq!(lines.len(), 3, "{text:?}");
        assert!(serde_json::from_str::<serde_json::Value>(lines[0]).is_err());
        let second: serde_json::Value = serde_json::from_str(lines[1]).unwrap();
        assert_eq!(second["request_id"], "r2");
        let third: serde_json::Value = serde_json::from_str(lines[2]).unwrap();
        assert_eq!(third["request_id"], "r3");
        // The fresh-line newline is added once, not on every later record.
        assert!(!text.ends_with("\n\n"), "{text:?}");
        assert_eq!(text.matches("\n\n").count(), 0, "{text:?}");
    }

    /// Its first sync fails after the append went through.
    struct SyncFailsOnce {
        bytes: std::sync::Arc<std::sync::Mutex<Vec<u8>>>,
        failed_once: bool,
    }

    impl AuditSink for SyncFailsOnce {
        fn append(&mut self, line: &[u8]) -> io::Result<()> {
            self.bytes.lock().unwrap().extend_from_slice(line);
            Ok(())
        }
        fn sync(&mut self) -> io::Result<()> {
            if !self.failed_once {
                self.failed_once = true;
                return Err(io::Error::other("sync failed (simulated)"));
            }
            Ok(())
        }
    }

    #[tokio::test]
    async fn a_failed_sync_is_reported_as_such_and_adds_no_stray_newline() {
        let bytes = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let mut log = AuditLog::from_sink(Box::new(SyncFailsOnce {
            bytes: std::sync::Arc::clone(&bytes),
            failed_once: false,
        }));
        let never = || std::future::pending::<()>();
        match log.record_outcome("r1", "completed", "", 3, never()).await {
            Err(AuditError::SyncFailed(message)) => assert!(message.contains("sync failed")),
            other => panic!("expected a sync failure, got {other:?}"),
        }
        log.record_outcome("r2", "completed", "", 4, never())
            .await
            .unwrap();
        let text = String::from_utf8(bytes.lock().unwrap().clone()).unwrap();
        // The first line is whole (the append finished), so the next one needs no fresh line.
        assert_eq!(text.lines().count(), 2, "{text:?}");
        assert!(!text.contains("\n\n"), "{text:?}");
    }

    #[tokio::test]
    async fn reopening_after_a_partial_line_starts_a_fresh_line() {
        let dir = fixture_dir("reopen");
        let path = dir.join("audit.jsonl");
        write_new(&path, b"{\"partial").unwrap();
        let mut log = AuditLog::open(&path).unwrap();
        log.record_outcome("r1", "completed", "", 3, std::future::pending())
            .await
            .unwrap();
        let text = std::fs::read_to_string(&path).unwrap();
        let last = text.lines().last().unwrap();
        let value: serde_json::Value = serde_json::from_str(last).unwrap();
        assert_eq!(value["outcome"], "completed");
        // Only what this test made, by name: the file, then the (then empty) directory.
        std::fs::remove_file(&path).unwrap();
        std::fs::remove_dir(&dir).unwrap();
    }

    /// How many fixture names this test process has built: each call takes the next number, so
    /// two calls in one process build different names even in the same clock tick, until the
    /// count wraps after 2⁶⁴ calls.
    static FIXTURE_COUNT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

    /// A directory for one test, named from the process id, a per-process count and a clock
    /// reading. Within one process the count keeps same-named calls apart, until it wraps after
    /// 2⁶⁴ calls; a later process can reuse the same process id, count and clock reading. It is
    /// made with `create_dir` (fails if the path exists when it runs, so a leftover at that path
    /// fails the test instead of being adopted) and, on Unix, private (mode 0700, whatever the
    /// umask). The test removes only the files it made, by name, then the empty directory; a
    /// failing run leaves it. This protects against a leftover or a guess at the name, **not**
    /// against a hostile owner of the temporary directory's ancestry (a test fixture, not a
    /// boundary).
    fn fixture_dir(name: &str) -> std::path::PathBuf {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        fixture_dir_at(name, nanos)
    }

    /// `fixture_dir` with the clock reading passed in, so a test can use the same reading twice.
    fn fixture_dir_at(name: &str, nanos: u128) -> std::path::PathBuf {
        let count = FIXTURE_COUNT.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let dir = std::env::temp_dir().join(format!(
            "assay-audit-test-{name}-{}-{count}-{nanos}",
            std::process::id()
        ));
        let mut builder = std::fs::DirBuilder::new();
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            builder.mode(0o700);
        }
        builder.create(&dir).unwrap();
        dir
    }

    /// Writes a file that must not exist yet: `create_new` refuses any existing entry, a link
    /// included, so nothing is followed or truncated.
    fn write_new(path: &std::path::Path, bytes: &[u8]) -> std::io::Result<()> {
        use std::io::Write as _;
        std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(path)?
            .write_all(bytes)
    }

    #[cfg(unix)]
    #[test]
    fn the_fixture_is_private_and_never_follows_or_truncates_an_existing_entry() {
        use std::os::unix::fs::PermissionsExt;
        let dir = fixture_dir("fixture");
        let mode = std::fs::symlink_metadata(&dir)
            .unwrap()
            .permissions()
            .mode();
        // The requested 0700 is masked by the process umask. Under a umask that removes the
        // owner's own bits this exact check fails loudly (never a false pass). Under umask 077
        // a mistaken request for 0755 is also masked to 0700, so the U4 mutation in the Task 9
        // notes is only detectable under a umask such as 022 (this machine's).
        assert_eq!(mode & 0o777, 0o700, "{mode:o}");
        // An entry already at the name (here a link to another file): refused, not followed.
        let target = dir.join("target");
        write_new(&target, b"keep").unwrap();
        let link = dir.join("audit.jsonl");
        std::os::unix::fs::symlink(&target, &link).unwrap();
        let error = write_new(&link, b"{\"partial").unwrap_err();
        assert_eq!(error.kind(), std::io::ErrorKind::AlreadyExists);
        assert_eq!(std::fs::read(&target).unwrap(), b"keep");
        // Only what this test made, by name.
        std::fs::remove_file(&link).unwrap();
        std::fs::remove_file(&target).unwrap();
        std::fs::remove_dir(&dir).unwrap();
    }

    #[test]
    fn two_fixtures_with_the_same_name_and_clock_reading_are_two_directories() {
        // One real clock reading, used twice: before the count existed the second call built
        // the same name and `create_dir` failed with `File exists`.
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let first = fixture_dir_at("same-clock", nanos);
        let second = fixture_dir_at("same-clock", nanos);
        assert_ne!(first, second);
        assert!(std::fs::symlink_metadata(&first).unwrap().is_dir());
        assert!(std::fs::symlink_metadata(&second).unwrap().is_dir());
        // Only what this test made, by name (both are still empty).
        std::fs::remove_dir(&first).unwrap();
        std::fs::remove_dir(&second).unwrap();
    }
}
