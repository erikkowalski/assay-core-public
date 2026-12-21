//! The agent loop (Task 9; experimental), in two modes.
//!
//! A conversation with one local model in which the model asks for actions in the strict
//! format of `protocol.rs`.
//!
//! - **Dry run** (`run_agent`, Slice 2). **Nothing is executed.** No file is read or written,
//!   no command is started, no tool result is invented: every valid request is answered with a
//!   fixed message that says, in so many words, that it was *not* executed.
//! - **Workspace** (`run_agent_in_workspace`, Slice 3A). One real operation exists: the model's
//!   `list_files` of `"."` may list the top level of the operator's admitted workspace, once
//!   per session, after an independent policy decision and a confirmed `fs_decision` record.
//!   The listing is shown locally and never sent to the model (see `fs_step`). Every other
//!   request is denied and recorded; nothing is read, written or run.
//!
//! - **Disclosure** (`run_agent_with_disclosure`, Slice 3B-2): like the read session, except
//!   that the operator's `--disclose-read-to` grant lets the one read result go to the
//!   session's own model, framed, as the answer to its `read_file`. From then on the history is
//!   disclosure-bearing for good (`disclosure.rs`), and every request needs its own confirmed
//!   `disclosure_decision` before its network decision and connection, and a
//!   `disclosure_outcome` after it is closed (`disclosure_gate`, `one_request`).
//!
//! None of these modes establishes that Offline Mode's security boundary is complete or approved
//! (see the README).
//!
//! **Every request to the model is a full request lifecycle**, exactly like `run`: the model
//! is authorized by `policy.rs`; the decision is recorded and confirmed on disk before any
//! connection; the connection is closed before the outcome is recorded; an unrecorded
//! decision, outcome or action is an error that stops the session. The audit log's Task 6
//! rules apply unchanged (a write given up on is unconfirmed and nothing more is written).
//!
//! **Order within one request:** decision (confirmed) -> connect, stream the reply (capped)
//! -> close -> outcome -> parse the reply -> if it is a valid action, an `agent_action`
//! record (confirmed) -> only then the next request. That record means *only* that a valid
//! request was understood (see `audit.rs`): not authorized, not executed.
//!
//! **Limits (all fail closed, none silently trimmed):** at most `max_requests` requests per
//! session, **corrective retries included** (a bad reply costs a request); at most
//! `max_corrections` bad replies in a row; the conversation may not outgrow
//! `max_history_bytes`; one reply at most `max_reply_bytes`; and one overall
//! `session_timeout` deadline for the whole session, on top of the per-request timeouts.
//!
//! **Deadline and Ctrl-C are checked again after every step, not only before a request**
//! (Slice 2, Codex Round 1): after the outcome is recorded, after an action is recorded and
//! after the progress line (whose wait is itself cut to the time the session has left). A
//! session whose deadline has passed, or in which Ctrl-C is already waiting, never ends as
//! "finished". Records already confirmed stay as they are: they describe what happened (the
//! request completed, the reply was parsed), and the session's result says why it stopped.
//!
//! **Every session that is not stopped by an audit failure ends with one `agent_end` record**
//! (fixed end token and three counts, nothing from the model, the task or a server), appended
//! and synced like every record, as the session's last audit write. Only after it is confirmed
//! does the command line hear how the session ended. If it cannot be confirmed the session is
//! an error (exit 1), whatever end was selected, and nothing is retried. If an earlier audit
//! write failed or was given up on, no end record is attempted at all. A confirmed `finished`
//! record is followed by one more look at Ctrl-C and the deadline, which can still make the
//! exit status 130 or 1 (`LateStop`): the record says what was selected, not how the program
//! exited.
//!
//! **A failed request is described in Assay's own words.** The audit log and the terminal get a
//! fixed category (`failure_reason`), never text from the model server: an error body can
//! echo the request, the task or anything else the server chooses.

use crate::audit::{AuditError, AuditLog, DisclosureOutcomeKind, EndToken, FsOutcomeKind};
use crate::config::Config;
use crate::disclosure::{
    AuthorizedRequest, Carrying, Conversation, DisclosureGrant, MAX_DISCLOSURE_REQUEST_BYTES,
    PrepareRefusal, effective_request_limit,
};
use crate::fs_exec::{
    Executor, FS_EXEC_TIMEOUT, FS_READ_TIMEOUT, FileText, MAX_READ_DISPLAY_BYTES, ReadExecutor,
    ReadFailure, list_root, read_file, render, render_text,
};
use crate::fs_policy::{ActionRef, FsDecision, FsSession, LIST_ROOT, ReadFilePermit, decide};
use crate::id::{IdError, new_id};
use crate::model_client::{ChatMessage, ChatStream, Dial, StreamError, Timeouts};
use crate::policy::{Decision, authorize};
use crate::protocol::{self, Action, ParseError, parse_action};
use crate::run::hand_over;
use crate::sanitize::sanitize;
use crate::workspace::{
    AdmittedFile, MAX_READ_BYTES, ProtectedResources, ResourceId, Workspace, WritableFile,
};
use std::fmt;
use std::future::Future;
use std::pin::Pin;
use std::task::{Context, Waker};
use std::time::Duration;
use tokio::io::{AsyncWrite, AsyncWriteExt};
use tokio::time::{Instant, sleep, sleep_until, timeout};

/// Most requests to the model in one session, corrective retries included.
pub const MAX_REQUESTS: u32 = 12;
/// Most replies in a row that may be rejected before the session stops.
pub const MAX_CORRECTIONS: u32 = 2;
/// Most bytes of conversation (all message contents) that may be sent to the model.
pub const MAX_HISTORY_BYTES: usize = 256 * 1024;
/// One overall deadline for a whole session.
pub const SESSION_TIMEOUT: Duration = Duration::from_secs(600);
/// Longest one progress line may take to be written before display stops for the session.
pub const OUTPUT_WRITE_TIMEOUT: Duration = Duration::from_secs(5);

/// The limits of a session. `DEFAULT` is what the command line uses; tests use smaller ones.
#[derive(Debug, Clone, Copy)]
pub struct AgentLimits {
    pub max_requests: u32,
    pub max_corrections: u32,
    pub max_history_bytes: usize,
    pub max_reply_bytes: usize,
    pub session_timeout: Duration,
    /// Longest one progress line may take to be written before display stops.
    pub output_timeout: Duration,
    /// Most bytes of the serialized body of one request that may carry file text (Slice 3B-2).
    /// A smaller value is used as it is; a larger one is capped at
    /// `MAX_DISCLOSURE_REQUEST_BYTES` (see `effective_request_limit`), in the grant record and
    /// in the request alike.
    pub max_disclosure_request_bytes: usize,
}

impl AgentLimits {
    pub const DEFAULT: AgentLimits = AgentLimits {
        max_requests: MAX_REQUESTS,
        max_corrections: MAX_CORRECTIONS,
        max_history_bytes: MAX_HISTORY_BYTES,
        max_reply_bytes: protocol::MAX_REPLY_BYTES,
        session_timeout: SESSION_TIMEOUT,
        output_timeout: OUTPUT_WRITE_TIMEOUT,
        max_disclosure_request_bytes: MAX_DISCLOSURE_REQUEST_BYTES,
    };
}

/// The fixed first message of every session.
pub const SYSTEM_PROMPT: &str = "\
You are a coding agent in a DRY RUN. You act by replying with exactly one JSON object per \
message and nothing else: no explanation, no text before or after it (one optional ```json \
code fence around it is allowed). The actions are:
{\"action\":\"list_files\",\"path\":\".\"}
{\"action\":\"read_file\",\"path\":\"src/example.py\"}
{\"action\":\"write_file\",\"path\":\"src/example.py\",\"content\":\"...\"}
{\"action\":\"run_command\",\"argv\":[\"python3\",\"-m\",\"unittest\"]}
{\"action\":\"finish\",\"summary\":\"...\"}
In this dry run NO action is executed: after each one you are told so, and there is no \
result. Reply with {\"action\":\"finish\",\"summary\":\"...\"} when you are done.";

/// The answer to every valid request. `kind` is always one of the protocol's own names,
/// never text taken from the model. It says plainly that nothing happened.
pub fn simulated_response(kind: &str) -> String {
    format!(
        "[SIMULATION] Your \"{kind}\" request was valid but was NOT executed. Nothing was read, \
written or run, and there is no result to report. This is a dry run. Send your next action as \
one JSON object, or {{\"action\":\"finish\",\"summary\":\"...\"}} to end."
    )
}

/// The message that follows a rejected reply.
pub fn correction_message(error: &ParseError) -> String {
    format!(
        "[PROTOCOL ERROR] Your last reply was rejected: {error}. Reply with exactly one JSON \
object and nothing else."
    )
}

/// The fixed first message of a session with a workspace (Task 9, Slice 3A). It says what can
/// happen and that the listing is not sent to the model; it names no file and no path.
pub const WORKSPACE_SYSTEM_PROMPT: &str = "\
You are a coding agent. You act by replying with exactly one JSON object per message and \
nothing else: no explanation, no text before or after it (one optional ```json code fence \
around it is allowed). The actions are:
{\"action\":\"list_files\",\"path\":\".\"}
{\"action\":\"read_file\",\"path\":\"src/example.py\"}
{\"action\":\"write_file\",\"path\":\"src/example.py\",\"content\":\"...\"}
{\"action\":\"run_command\",\"argv\":[\"python3\",\"-m\",\"unittest\"]}
{\"action\":\"finish\",\"summary\":\"...\"}
In this session only one action can be carried out, and only once: \
{\"action\":\"list_files\",\"path\":\".\"}. Its result is shown to the person running Assay \
and is NOT sent to you. Every other action is refused. Reply with \
{\"action\":\"finish\",\"summary\":\"...\"} when you are done.";

/// The answer to a listing that ran to completion. Fixed: no name, path, type or count.
pub const LISTED_RESPONSE: &str = "[EXECUTED, NOT DISCLOSED] Your \"list_files\" request was \
carried out. Its result is for the person running Assay only and was not sent to you. Send your \
next action as one JSON object, or {\"action\":\"finish\",\"summary\":\"...\"} to end.";

/// The answer to a listing that failed or was not attempted. Fixed: it does not say why (a
/// reason could describe the workspace).
pub const NOT_COMPLETED_RESPONSE: &str = "[NOT COMPLETED] Your \"list_files\" request did not \
complete, and no result is available. Send your next action as one JSON object, or \
{\"action\":\"finish\",\"summary\":\"...\"} to end.";

/// The answer to a listing whose wait ran out (`FS_EXEC_TIMEOUT`; recorded as `abandoned`,
/// `execution_timed_out`). Assay stopped waiting; whether the listing ran, is still running or
/// finished unseen is unknown (Slice 3A Round 1, P2-2). Fixed, like the others.
pub const NO_CONFIRMED_RESULT_RESPONSE: &str = "[NO CONFIRMED RESULT] Assay stopped waiting for \
your \"list_files\" request. Whether it finished is unknown; no result is available and none will \
be sent to you. Send your next action as one JSON object, or \
{\"action\":\"finish\",\"summary\":\"...\"} to end.";

/// The first message of a session whose operator granted only the read of one file (Task 9,
/// Slice 3B-1). It names no file and no path: the operator may name the file in the task.
pub const READ_SYSTEM_PROMPT: &str = "\
You are a coding agent. You act by replying with exactly one JSON object per message and \
nothing else: no explanation, no text before or after it (one optional ```json code fence \
around it is allowed). The actions are:
{\"action\":\"list_files\",\"path\":\".\"}
{\"action\":\"read_file\",\"path\":\"src/example.py\"}
{\"action\":\"write_file\",\"path\":\"src/example.py\",\"content\":\"...\"}
{\"action\":\"run_command\",\"argv\":[\"python3\",\"-m\",\"unittest\"]}
{\"action\":\"finish\",\"summary\":\"...\"}
In this session only one action can be carried out, and only once: read_file of the one file \
the person running Assay chose, given by exactly the path that person gave (the task may say \
which file it is). Its text is shown to the person running Assay and is NOT sent to you. Every \
other action is refused. Reply with {\"action\":\"finish\",\"summary\":\"...\"} when you \
are done.";

/// The first message of a session whose operator granted both the listing and the read of one
/// file (Task 9, Slice 3B-1). Names no file and no path.
pub const LIST_AND_READ_SYSTEM_PROMPT: &str = "\
You are a coding agent. You act by replying with exactly one JSON object per message and \
nothing else: no explanation, no text before or after it (one optional ```json code fence \
around it is allowed). The actions are:
{\"action\":\"list_files\",\"path\":\".\"}
{\"action\":\"read_file\",\"path\":\"src/example.py\"}
{\"action\":\"write_file\",\"path\":\"src/example.py\",\"content\":\"...\"}
{\"action\":\"run_command\",\"argv\":[\"python3\",\"-m\",\"unittest\"]}
{\"action\":\"finish\",\"summary\":\"...\"}
In this session two actions can be carried out, each only once: \
{\"action\":\"list_files\",\"path\":\".\"}, and read_file of the one file the person running \
Assay chose, given by exactly the path that person gave (the task may say which file it is). \
Their results are shown to the person running Assay and are NOT sent to you. Every other \
action is refused. Reply with {\"action\":\"finish\",\"summary\":\"...\"} when you are done.";

/// The first message of a session whose operator granted the read of one file **and** its
/// disclosure to this model (Task 9, Slice 3B-2). Names no file and no path.
pub const READ_DISCLOSE_SYSTEM_PROMPT: &str = "\
You are a coding agent. You act by replying with exactly one JSON object per message and \
nothing else: no explanation, no text before or after it (one optional ```json code fence \
around it is allowed). The actions are:
{\"action\":\"list_files\",\"path\":\".\"}
{\"action\":\"read_file\",\"path\":\"src/example.py\"}
{\"action\":\"write_file\",\"path\":\"src/example.py\",\"content\":\"...\"}
{\"action\":\"run_command\",\"argv\":[\"python3\",\"-m\",\"unittest\"]}
{\"action\":\"finish\",\"summary\":\"...\"}
In this session only one action can be carried out, and only once: read_file of the one file \
the person running Assay chose, given by exactly the path that person gave (the task may say \
which file it is). Its text is shown to the person running Assay and, because that person \
allowed it, is also sent to you in the answer to that request. Every other action is refused. \
Reply with {\"action\":\"finish\",\"summary\":\"...\"} when you are done.";

/// The first message of a session whose operator granted the listing, the read of one file and
/// the read's disclosure to this model (Task 9, Slice 3B-2). Names no file and no path.
pub const LIST_AND_READ_DISCLOSE_SYSTEM_PROMPT: &str = "\
You are a coding agent. You act by replying with exactly one JSON object per message and \
nothing else: no explanation, no text before or after it (one optional ```json code fence \
around it is allowed). The actions are:
{\"action\":\"list_files\",\"path\":\".\"}
{\"action\":\"read_file\",\"path\":\"src/example.py\"}
{\"action\":\"write_file\",\"path\":\"src/example.py\",\"content\":\"...\"}
{\"action\":\"run_command\",\"argv\":[\"python3\",\"-m\",\"unittest\"]}
{\"action\":\"finish\",\"summary\":\"...\"}
In this session two actions can be carried out, each only once: \
{\"action\":\"list_files\",\"path\":\".\"}, and read_file of the one file the person running \
Assay chose, given by exactly the path that person gave (the task may say which file it is). \
Their results are shown to the person running Assay. The listing is NOT sent to you; the \
file's text is sent to you in the answer to that request, because that person allowed it. \
Every other action is refused. Reply with {\"action\":\"finish\",\"summary\":\"...\"} when \
you are done.";

/// The answer to a read that ran to completion (Slice 3B-1). Fixed: no text, path or size.
pub const READ_RESPONSE: &str = "[EXECUTED, NOT DISCLOSED] Your \"read_file\" request was \
carried out. Its result is for the person running Assay only and was not sent to you. Send your \
next action as one JSON object, or {\"action\":\"finish\",\"summary\":\"...\"} to end.";

/// The answer to a read that failed or was not attempted. Fixed: it does not say why.
pub const READ_NOT_COMPLETED_RESPONSE: &str = "[NOT COMPLETED] Your \"read_file\" request did \
not complete, and no result is available. Send your next action as one JSON object, or \
{\"action\":\"finish\",\"summary\":\"...\"} to end.";

/// The answer to a read whose wait ran out (`FS_READ_TIMEOUT`; recorded as `abandoned`,
/// `execution_timed_out`): whether it finished is unknown.
pub const READ_NO_CONFIRMED_RESULT_RESPONSE: &str = "[NO CONFIRMED RESULT] Assay stopped waiting \
for your \"read_file\" request. Whether it finished is unknown; no result is available and none \
will be sent to you. Send your next action as one JSON object, or \
{\"action\":\"finish\",\"summary\":\"...\"} to end.";

/// The first message of a session with a workspace, by what the operator granted.
fn workspace_prompt(lists: bool, reads: bool, discloses: bool) -> &'static str {
    match (lists, reads, discloses) {
        (true, true, true) => LIST_AND_READ_DISCLOSE_SYSTEM_PROMPT,
        (false, true, true) => READ_DISCLOSE_SYSTEM_PROMPT,
        (true, true, false) => LIST_AND_READ_SYSTEM_PROMPT,
        (false, true, false) => READ_SYSTEM_PROMPT,
        _ => WORKSPACE_SYSTEM_PROMPT,
    }
}

/// The answer to a denied request in a session with a workspace. `kind` is always one of the
/// protocol's own names. The reason is not given (it is recorded and shown locally).
pub fn denied_response(kind: &str) -> String {
    format!(
        "[DENIED] Your \"{kind}\" request is not permitted in this session and was not executed. \
There is no result. Send your next action as one JSON object, or \
{{\"action\":\"finish\",\"summary\":\"...\"}} to end."
    )
}

/// How a session ended.
#[derive(Debug, PartialEq)]
pub enum AgentEnd {
    /// The model sent `finish`.
    Finished { summary: String },
    /// `policy.rs` denied the model (the denial was recorded).
    Denied { reason: &'static str },
    /// A request to the model failed (could not connect, bad stream, reply too long...).
    TurnFailed { reason: String },
    /// More than `max_corrections` rejected replies in a row.
    ProtocolViolation { error: ParseError },
    /// `max_requests` requests were made.
    RequestLimit,
    /// The next request would carry more than `max_history_bytes`.
    HistoryFull,
    /// `session_timeout` passed.
    SessionTimedOut,
    /// Ctrl-C.
    Cancelled,
}

/// What the one look after a confirmed `finished` record found (lifecycle row 7). The record
/// stays `finished`, because that is what was selected; the exit status follows this instead.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum LateStop {
    /// The session deadline had passed by the time the end record was confirmed: exit 1.
    TimedOut,
    /// Ctrl-C was waiting when the end record was confirmed: exit 130.
    Cancelled,
}

/// A session whose `agent_end` record was confirmed. (Every other ending is an `AgentError`.)
#[derive(Debug)]
pub struct AgentReport {
    pub agent_id: String,
    /// The outcome Assay selected, as written in the `agent_end` record.
    pub end: AgentEnd,
    /// Requests attempted (agent turns), denied ones included.
    pub requests: u32,
    /// Valid actions whose `agent_action` record was confirmed, `finish` included. The count
    /// says only that they were understood, not that any was executed: in a dry run none was;
    /// in a workspace session, `fs_outcome` says how the one listing ended.
    pub actions: u32,
    /// Rejected replies, the one that reached the limit included.
    pub rejections: u32,
    /// Only for `finished`: set if the look after the confirmed end record found the deadline
    /// passed or Ctrl-C waiting.
    pub late_stop: Option<LateStop>,
    /// Only in a session with a workspace: how its one listing ended, as recorded in its
    /// confirmed `fs_outcome` record (`None` if no listing was allowed).
    pub fs_outcome: Option<FsOutcomeKind>,
    /// Only in a session with a read grant (Slice 3B-1): how its one read ended, as recorded in
    /// its confirmed `fs_outcome` record (`None` if no read was allowed).
    pub read_outcome: Option<FsOutcomeKind>,
    /// The fixed reason recorded with `read_outcome`, if it was not a success.
    pub read_reason: Option<&'static str>,
    /// Slice 3B-1 Round 1, P2: the listing's outcome was confirmed, but the session had stopped
    /// (Ctrl-C or the session deadline) before anything about it was shown, so nothing was. The
    /// recorded outcome stands (a succeeded listing stays succeeded).
    pub listing_withheld: bool,
    /// The same for the read: its outcome was confirmed and nothing about it, its text
    /// included, was shown, because the session had stopped first.
    pub read_withheld: bool,
    /// Only in a session with a disclosure grant (Slice 3B-2): what happened to the requests
    /// that could carry the file text.
    pub disclosure: Option<DisclosureReport>,
}

/// What a session's disclosure records say (Slice 3B-2), counted only once each record was
/// confirmed. Four different facts: whether the text entered the history at all (`bearing`),
/// how many requests were authorized to carry it, how each authorized one ended, and a denial
/// that ended the session. A request whose outcome could not be recorded ends the session with
/// an error instead, so it is never counted here.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DisclosureReport {
    /// The recipient's configured model name.
    pub recipient: String,
    /// The framed file text was put in the model-bound history.
    pub bearing: bool,
    /// Confirmed `disclosure_decision` allows.
    pub authorized: u32,
    pub not_transmitted: u32,
    pub possibly_transmitted: u32,
    pub completed: u32,
    /// The fixed reason of a confirmed `disclosure_decision` deny.
    pub denied: Option<&'static str>,
}

impl AgentReport {
    fn new(agent_id: &str, end: AgentEnd) -> Self {
        Self {
            agent_id: agent_id.to_owned(),
            end,
            requests: 0,
            actions: 0,
            rejections: 0,
            late_stop: None,
            fs_outcome: None,
            read_outcome: None,
            read_reason: None,
            listing_withheld: false,
            read_withheld: false,
            disclosure: None,
        }
    }
}

/// What became of a session's write grant record (Slice 3C-1; Round 1, P2-4; Round 2,
/// P2-R2-3), for what the program tells the operator and nothing else: it is never given to the
/// policy and confers no authority to write. The session writes it through a `&mut` it is given
/// (`run_agent_with_write_grant`), outside its own result, so an error after the grant was
/// confirmed (the disclosure grant, a request, the end record) does not erase the confirmation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WriteGrantRecording {
    /// Recording was not attempted: the session was refused, failed or stopped before it
    /// (Ctrl-C already waiting, the deadline passed, an earlier grant not recorded).
    NotAttempted,
    /// The record was appended and its sync confirmed. Set only right after that confirmation.
    Confirmed,
    /// Recording was attempted, but its confirmation was not established: the append or the
    /// sync failed, or the wait was given up on (Ctrl-C, the audit write time limit). The record
    /// may or may not be in the log; this does not say it is absent.
    Unconfirmed,
}

/// A session that could not keep its audit promises, so it stopped.
#[derive(Debug)]
pub enum AgentError {
    /// No agent id could be made, so nothing was recorded or connected.
    IdUnavailable(IdError),
    /// The decision for a request could not be recorded, so nothing was connected.
    DecisionNotRecorded(AuditError),
    /// A request ended but its outcome could not be recorded.
    OutcomeNotRecorded(AuditError),
    /// A valid action was parsed but its `agent_action` record could not be written.
    ActionNotRecorded(AuditError),
    /// The session ended (`end` is the token that was selected) but its `agent_end` record
    /// could not be confirmed. Exit 1, whatever `end` says.
    EndNotRecorded { end: EndToken, error: AuditError },
    /// The operator's workspace grant could not be recorded: nothing was connected or listed.
    GrantNotRecorded(AuditError),
    /// A filesystem decision could not be recorded: nothing was listed for it.
    FsDecisionNotRecorded(AuditError),
    /// How the listing ended could not be recorded: its result is not shown.
    FsOutcomeNotRecorded(AuditError),
    /// How the read ended could not be recorded: its text is not shown (Slice 3B-1).
    ReadOutcomeNotRecorded(AuditError),
    /// The allow for the model's `read_file` could not be recorded, so the file was not read
    /// for it (Slice 3B-1 Round 1, P3).
    ReadDecisionNotRecorded(AuditError),
    /// The file was admitted for other protected resources than the config and audit log this
    /// session uses, or those could not be identified (Slice 3B-1 Round 1, P1).
    ProtectionNotBound,
    /// The admitted file was not admitted in this workspace: nothing was recorded or connected.
    FileNotInWorkspace,
    /// The disclosure grant is not for this session's model and configuration (Slice 3B-2):
    /// nothing was recorded or connected.
    DisclosureNotBound,
    /// Slice 3C-1: the write handle was not made from this read admission (Round 1, P2-1: the
    /// same file is not enough), in this workspace: nothing was recorded or connected.
    WriteGrantNotBound,
    /// The disclosure grant could not be recorded: nothing was connected.
    DisclosureGrantNotRecorded(AuditError),
    /// The decision on a request that may carry the file text could not be recorded, so that
    /// request was not sent.
    DisclosureDecisionNotRecorded(AuditError),
    /// A request that may have carried the file text ended, but how could not be recorded.
    DisclosureOutcomeNotRecorded(AuditError),
}

impl fmt::Display for AgentError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::IdUnavailable(error) => {
                write!(f, "refused: {error}; nothing was recorded or connected")
            }
            Self::DecisionNotRecorded(error) => {
                write!(f, "refused: the decision could not be recorded ({error})")
            }
            Self::OutcomeNotRecorded(error) => write!(
                f,
                "a request ended but its outcome could not be recorded ({error})"
            ),
            Self::ActionNotRecorded(error) => write!(
                f,
                "the model's request was parsed but could not be recorded, so the session stopped ({error})"
            ),
            Self::EndNotRecorded { end, error } => write!(
                f,
                "the session ended ({}) but its end could not be recorded ({error})",
                end.as_str()
            ),
            Self::GrantNotRecorded(error) => write!(
                f,
                "refused: the workspace grant could not be recorded, so nothing was connected or listed ({error})"
            ),
            Self::FsDecisionNotRecorded(error) => write!(
                f,
                "the decision on the model's request could not be recorded, so nothing was listed or read for it and the session stopped ({error})"
            ),
            Self::ReadDecisionNotRecorded(error) => write!(
                f,
                "the decision to allow the model's read_file request could not be recorded, so the file's contents were not read for it and the session stopped; the file was only opened and its metadata checked at admission, as your --allow-read grant permits ({error})"
            ),
            Self::FsOutcomeNotRecorded(error) => write!(
                f,
                "how the workspace listing ended could not be recorded, so no listing is shown and the session stopped ({error})"
            ),
            Self::ReadOutcomeNotRecorded(error) => write!(
                f,
                "how the file read ended could not be recorded, so none of its text is shown and the session stopped ({error})"
            ),
            Self::FileNotInWorkspace => f.write_str(
                "refused: the file was admitted in a different workspace; nothing was recorded or connected",
            ),
            Self::ProtectionNotBound => f.write_str(
                "refused: the file was admitted for a different config file or audit log than this session uses (or the same one under another path), or those could not be identified; nothing was recorded or connected",
            ),
            Self::WriteGrantNotBound => f.write_str(
                "refused: the file admitted for writing was not admitted from this session's read admission in this workspace (the same file under another admission is not enough); nothing was recorded or connected",
            ),
            Self::DisclosureNotBound => f.write_str(
                "refused: the disclosure grant is not for this session's model and configuration; nothing was recorded or connected",
            ),
            Self::DisclosureGrantNotRecorded(error) => write!(
                f,
                "refused: the disclosure grant could not be recorded, so nothing was connected ({error})"
            ),
            Self::DisclosureDecisionNotRecorded(error) => write!(
                f,
                "the decision to send a request that could carry the file text could not be recorded, so that request was not sent and the session stopped ({error})"
            ),
            Self::DisclosureOutcomeNotRecorded(error) => write!(
                f,
                "a request that could carry the file text ended, but how it ended could not be recorded: treat it as possibly sent; the session stopped ({error})"
            ),
        }
    }
}

/// Everything a request needs to know about its session.
struct Session<'a> {
    config: &'a Config,
    agent_id: &'a str,
    model: &'a str,
    timeouts: &'a Timeouts,
    /// How connections are opened: `Dial::Network` in the program, a recorder in tests.
    dial: &'a Dial,
    limits: &'a AgentLimits,
    deadline: Instant,
    /// The operator's disclosure grant, if any (Slice 3B-2).
    grant: Option<&'a DisclosureGrant>,
    /// This session's framing boundary (a fresh identifier; empty without a grant).
    boundary: &'a str,
}

enum Turn {
    Reply(String),
    Ended(AgentEnd),
}

/// A session's filesystem side: the grants, the executors (always `list_root` and `read_file` in
/// the program) and how long one listing or one read may be waited for.
///
/// Slice 3C-1: `write_grant` is the identity of the file the operator granted for writing, if
/// any, used **only** to record that grant, and where to say what became of that record
/// (Round 2, P2-R2-3). It is not part of `session`, so the policy never sees it and denies
/// every `write_file` exactly as before; and it is an identity, not the write descriptor, so
/// nothing here can reach that descriptor.
struct FsRun<'w> {
    session: FsSession<'w>,
    exec: Executor,
    exec_timeout: Duration,
    read_exec: ReadExecutor,
    read_timeout: Duration,
    write_grant: Option<WriteGrant<'w>>,
}

/// The write grant as a session holds it (Slice 3C-1): the identity of the granted file, only
/// to record it, and the operator-reporting state the session updates around that one record.
struct WriteGrant<'w> {
    id: ResourceId,
    recording: &'w mut WriteGrantRecording,
}

impl<'w> FsRun<'w> {
    /// The program's filesystem side: the real executors and time limits, chosen here only.
    fn real(session: FsSession<'w>) -> Self {
        Self {
            session,
            exec: list_root,
            exec_timeout: FS_EXEC_TIMEOUT,
            read_exec: read_file,
            read_timeout: FS_READ_TIMEOUT,
            write_grant: None,
        }
    }
}

/// What the filesystem step of one turn leads to.
enum FsStep {
    /// The session goes on; this fixed message is the model's answer.
    Continue(String),
    /// Slice 3B-2: the read succeeded, its outcome is confirmed and it passed the release
    /// boundary, in a session with a disclosure grant: its text, kept from the read itself (the
    /// file is not read again), and the read action it came from. The answer is the framed text.
    Disclose {
        text: FileText,
        source: ActionRef,
    },
    Ended(AgentEnd),
}

/// How the wait for a filesystem worker (the listing, or the read) ended.
enum Waited<T> {
    Done(Result<T, tokio::task::JoinError>),
    Cancelled,
    SessionDeadline,
    TimedOut,
}

/// Runs one dry-run session. See the module comment for the order of everything.
///
/// `cancel` must not have completed already; once it has fired it is never polled again.
#[allow(clippy::too_many_arguments)]
pub async fn run_agent(
    config: &Config,
    audit: &mut AuditLog,
    model: &str,
    task: &str,
    timeouts: &Timeouts,
    dial: &Dial,
    limits: &AgentLimits,
    out: &mut (dyn AsyncWrite + Unpin),
    cancel: impl Future<Output = ()>,
) -> Result<AgentReport, AgentError> {
    run_agent_identified(
        new_id, config, audit, model, task, timeouts, dial, limits, out, cancel,
    )
    .await
}

/// `run_agent` with its source of agent ids passed in. The program always passes `new_id`;
/// the unit tests pass a failing one, to show that a refusal comes before any record or dial.
#[allow(clippy::too_many_arguments)]
async fn run_agent_identified(
    make_id: fn() -> Result<String, IdError>,
    config: &Config,
    audit: &mut AuditLog,
    model: &str,
    task: &str,
    timeouts: &Timeouts,
    dial: &Dial,
    limits: &AgentLimits,
    out: &mut (dyn AsyncWrite + Unpin),
    cancel: impl Future<Output = ()>,
) -> Result<AgentReport, AgentError> {
    run_session(
        make_id, None, None, config, audit, model, task, timeouts, dial, limits, out, cancel,
    )
    .await
}

/// Runs one session with an admitted workspace (Task 9, Slice 3A): like `run_agent`, except that
/// `{"action":"list_files","path":"."}` is decided by `fs_policy`, recorded, and, if allowed and
/// confirmed, carried out once on the workspace by `fs_exec::list_root`. The listing is shown on
/// `out` and never sent to the model. Every other action is denied and recorded.
///
/// `cancel` must not have completed already; once it has fired it is never polled again.
#[allow(clippy::too_many_arguments)]
pub async fn run_agent_in_workspace(
    config: &Config,
    audit: &mut AuditLog,
    model: &str,
    task: &str,
    timeouts: &Timeouts,
    dial: &Dial,
    limits: &AgentLimits,
    workspace: &Workspace,
    out: &mut (dyn AsyncWrite + Unpin),
    cancel: impl Future<Output = ()>,
) -> Result<AgentReport, AgentError> {
    let fs = FsRun::real(FsSession::new(workspace));
    run_session(
        new_id,
        Some(fs),
        None,
        config,
        audit,
        model,
        task,
        timeouts,
        dial,
        limits,
        out,
        cancel,
    )
    .await
}

/// Runs one session with an admitted workspace and one admitted file (Task 9, Slice 3B-1): like
/// `run_agent_in_workspace`, except that the model's `read_file` of exactly the operator's path
/// is decided by `fs_policy`, recorded, and, if allowed and confirmed, carried out once by
/// `fs_exec::read_file` on the descriptor opened at admission. The text is shown on `out` and
/// never sent to the model. `list_root` says whether the operator also granted the listing
/// (each grant has its own one attempt). Every other action is denied and recorded.
///
/// `file` must have been admitted in `workspace`, against the config file and audit log this
/// session uses (`ProtectedResources::of(config, audit)`, Round 1 P1): `config` must come from
/// `Config::load` and `audit` from `AuditLog::open`, with the same original identities **and the
/// same lookup paths** the file was admitted with (Round 2 P1: another name for the same file
/// does not match). Otherwise nothing is recorded or connected.
/// `cancel` must not have completed already; once it has fired it is never polled again.
#[allow(clippy::too_many_arguments)]
pub async fn run_agent_with_read(
    config: &Config,
    audit: &mut AuditLog,
    model: &str,
    task: &str,
    timeouts: &Timeouts,
    dial: &Dial,
    limits: &AgentLimits,
    workspace: &Workspace,
    list_root_granted: bool,
    file: &AdmittedFile,
    out: &mut (dyn AsyncWrite + Unpin),
    cancel: impl Future<Output = ()>,
) -> Result<AgentReport, AgentError> {
    run_read_session(
        config,
        audit,
        model,
        task,
        timeouts,
        dial,
        limits,
        workspace,
        list_root_granted,
        file,
        None,
        None,
        out,
        cancel,
    )
    .await
}

/// Runs one session like `run_agent_with_read`, with the operator's disclosure grant (Task 9,
/// Slice 3B-2): if the model's `read_file` of the operator's file succeeds (outcome confirmed,
/// release boundary passed), its text, kept from that read, becomes the answer to it, framed
/// (`FileText::framed_for_model`), and from then on every request needs its own confirmed
/// `disclosure_decision` (`disclosure_gate`). `grant` must be for this session's `model` in this
/// `config`, field for field (`DisclosureGrant::for_session`); otherwise nothing is recorded or
/// connected. The listing is never disclosed.
#[allow(clippy::too_many_arguments)]
pub async fn run_agent_with_disclosure(
    config: &Config,
    audit: &mut AuditLog,
    model: &str,
    task: &str,
    timeouts: &Timeouts,
    dial: &Dial,
    limits: &AgentLimits,
    workspace: &Workspace,
    list_root_granted: bool,
    file: &AdmittedFile,
    grant: &DisclosureGrant,
    out: &mut (dyn AsyncWrite + Unpin),
    cancel: impl Future<Output = ()>,
) -> Result<AgentReport, AgentError> {
    run_read_session(
        config,
        audit,
        model,
        task,
        timeouts,
        dial,
        limits,
        workspace,
        list_root_granted,
        file,
        Some(grant),
        None,
        out,
        cancel,
    )
    .await
}

/// Runs one session like `run_agent_with_disclosure`, with the operator's write grant too (Task
/// 9, Slice 3C-1). **Writing is not available:** the grant is checked (`write` must be the file
/// admitted for reading, in this workspace) and recorded, as an `fs_grant` with capability
/// `write_file` between the read grant and the disclosure grant, and that is all. The policy and
/// the system prompt are exactly those of `run_agent_with_disclosure`, so every `write_file`
/// proposal is denied as before (operation `none`, "writing files is not available"): no write
/// allowance exists to use, and no write decision allows or outcome is ever recorded. Only the
/// identity of `write` is used; its descriptor is never reached.
///
/// `recording` (Round 2, P2-R2-3) says, once this returns, whether **this call's** write grant
/// record was confirmed, attempted without confirmation, or not attempted, **whatever the
/// result**: an error after a confirmed write grant leaves it `Confirmed`. It is for reporting
/// only. Whatever value is passed in (one left from an earlier call, say) is discarded: this
/// call sets it to `NotAttempted` before any check or refusal (Round 3, P2-R3-2), so a call that
/// ends before its write grant is attempted always returns `NotAttempted`.
#[allow(clippy::too_many_arguments)]
pub async fn run_agent_with_write_grant(
    config: &Config,
    audit: &mut AuditLog,
    model: &str,
    task: &str,
    timeouts: &Timeouts,
    dial: &Dial,
    limits: &AgentLimits,
    workspace: &Workspace,
    list_root_granted: bool,
    file: &AdmittedFile,
    write: &WritableFile,
    grant: &DisclosureGrant,
    recording: &mut WriteGrantRecording,
    out: &mut (dyn AsyncWrite + Unpin),
    cancel: impl Future<Output = ()>,
) -> Result<AgentReport, AgentError> {
    // Round 3, P2-R3-2: the state describes this call only, from its first line.
    *recording = WriteGrantRecording::NotAttempted;
    run_read_session(
        config,
        audit,
        model,
        task,
        timeouts,
        dial,
        limits,
        workspace,
        list_root_granted,
        file,
        Some(grant),
        Some((write, recording)),
        out,
        cancel,
    )
    .await
}

/// The checks shared by the read sessions, then the session itself. Nothing is recorded or
/// connected if one fails.
#[allow(clippy::too_many_arguments)]
async fn run_read_session(
    config: &Config,
    audit: &mut AuditLog,
    model: &str,
    task: &str,
    timeouts: &Timeouts,
    dial: &Dial,
    limits: &AgentLimits,
    workspace: &Workspace,
    list_root_granted: bool,
    file: &AdmittedFile,
    grant: Option<&DisclosureGrant>,
    write: Option<(&WritableFile, &mut WriteGrantRecording)>,
    out: &mut (dyn AsyncWrite + Unpin),
    cancel: impl Future<Output = ()>,
) -> Result<AgentReport, AgentError> {
    if file.workspace_id() != workspace.id() {
        return Err(AgentError::FileNotInWorkspace);
    }
    // Slice 3C-1: a write grant was made from exactly this read admission (Round 1, P2-1: not
    // just the same file: the same admission, so the same path and protected resources), in
    // this workspace, and only ever comes with a disclosure grant (`run_agent_with_write_grant`
    // takes both).
    if let Some((write, _)) = &write
        && (!write.admitted_from(file) || write.workspace_id() != workspace.id() || grant.is_none())
    {
        return Err(AgentError::WriteGrantNotBound);
    }
    let bound = ProtectedResources::of(config, audit)
        .is_ok_and(|resources| file.protected().protects(&resources));
    if !bound {
        return Err(AgentError::ProtectionNotBound);
    }
    if let Some(grant) = grant {
        let same = DisclosureGrant::for_session(config, model, grant.recipient().name())
            .is_ok_and(|now| now.recipient() == grant.recipient());
        if !same {
            return Err(AgentError::DisclosureNotBound);
        }
    }
    let mut fs = FsRun::real(FsSession::with_grants(
        workspace,
        list_root_granted,
        Some(file),
    ));
    fs.write_grant = write.map(|(write, recording)| WriteGrant {
        id: write.id(),
        recording,
    });
    run_session(
        new_id,
        Some(fs),
        grant,
        config,
        audit,
        model,
        task,
        timeouts,
        dial,
        limits,
        out,
        cancel,
    )
    .await
}

/// One session, dry run (`fs` is `None`) or with a workspace, and with a disclosure grant or not.
#[allow(clippy::too_many_arguments)]
async fn run_session(
    make_id: fn() -> Result<String, IdError>,
    mut fs: Option<FsRun<'_>>,
    grant: Option<&DisclosureGrant>,
    config: &Config,
    audit: &mut AuditLog,
    model: &str,
    task: &str,
    timeouts: &Timeouts,
    dial: &Dial,
    limits: &AgentLimits,
    out: &mut (dyn AsyncWrite + Unpin),
    cancel: impl Future<Output = ()>,
) -> Result<AgentReport, AgentError> {
    // First, before any audit record or connection: without an id nothing may happen.
    let agent_id = make_id().map_err(AgentError::IdUnavailable)?;
    // With a disclosure grant, a fresh boundary for the framing (Slice 3B-2), also before
    // anything is recorded.
    let boundary = match grant {
        Some(_) => make_id().map_err(AgentError::IdUnavailable)?,
        None => String::new(),
    };
    tokio::pin!(cancel);
    let session = Session {
        config,
        agent_id: &agent_id,
        model,
        timeouts,
        dial,
        limits,
        deadline: Instant::now() + limits.session_timeout,
        grant,
        boundary: &boundary,
    };
    // With a workspace, the grant is recorded (confirmed) before the first request. If Ctrl-C
    // is already waiting, or the deadline has passed, the session ends before it.
    let early = match &fs {
        Some(_) => stop_now(session.deadline, cancel.as_mut()),
        None => None,
    };
    // An `AgentError` here means an earlier audit write failed or was given up on: no end
    // record is attempted after it (the log may belong to a stuck helper thread).
    let mut report = match early {
        Some(end) => AgentReport::new(&agent_id, end),
        None => {
            if let Some(fs) = &mut fs {
                let workspace = fs.session.workspace().id();
                if fs.session.lists() {
                    audit
                        .record_fs_grant(&agent_id, LIST_ROOT, workspace, cancel.as_mut())
                        .await
                        .map_err(AgentError::GrantNotRecorded)?;
                }
                if let Some(file) = fs.session.read_grant() {
                    audit
                        .record_fs_read_grant(&agent_id, workspace, file.id(), cancel.as_mut())
                        .await
                        .map_err(AgentError::GrantNotRecorded)?;
                    // Slice 3C-1: the write grant (recorded only; writing is not available),
                    // after the read grant and before the disclosure grant. Round 2, P2-R2-3:
                    // from the attempt on, an error leaves it `Unconfirmed` (never "absent");
                    // once confirmed it stays `Confirmed`, whatever fails later.
                    if let Some(written) = &mut fs.write_grant {
                        *written.recording = WriteGrantRecording::Unconfirmed;
                        audit
                            .record_fs_write_grant(
                                &agent_id,
                                workspace,
                                written.id,
                                cancel.as_mut(),
                            )
                            .await
                            .map_err(AgentError::GrantNotRecorded)?;
                        *written.recording = WriteGrantRecording::Confirmed;
                    }
                    // Slice 3B-2: the disclosure grant, confirmed before the first connection.
                    if let Some(grant) = grant {
                        audit
                            .record_disclosure_grant(
                                &agent_id,
                                file.id(),
                                grant.recipient(),
                                count_bytes(MAX_READ_BYTES),
                                count_bytes(effective_request_limit(
                                    limits.max_disclosure_request_bytes,
                                )),
                                cancel.as_mut(),
                            )
                            .await
                            .map_err(AgentError::DisclosureGrantNotRecorded)?;
                    }
                }
            }
            converse(&session, audit, task, fs.as_mut(), out, cancel.as_mut()).await?
        }
    };
    if let Some(grant) = grant
        && report.disclosure.is_none()
    {
        report.disclosure = Some(DisclosureReport {
            recipient: grant.recipient().name().to_owned(),
            ..DisclosureReport::default()
        });
    }
    record_end(&session, audit, &mut report, cancel.as_mut()).await?;
    Ok(report)
}

/// The token written as `end` in the `agent_end` record. One of eight fixed values: the reason
/// text of a denial or failure, and a `finish` summary, are never part of it.
pub fn end_token(end: &AgentEnd) -> EndToken {
    match end {
        AgentEnd::Finished { .. } => EndToken::Finished,
        AgentEnd::Denied { .. } => EndToken::Denied,
        AgentEnd::TurnFailed { .. } => EndToken::RequestFailed,
        AgentEnd::ProtocolViolation { .. } => EndToken::Rejected,
        AgentEnd::RequestLimit => EndToken::RequestLimit,
        AgentEnd::HistoryFull => EndToken::HistoryFull,
        AgentEnd::SessionTimedOut => EndToken::TimedOut,
        AgentEnd::Cancelled => EndToken::Cancelled,
    }
}

/// Writes the session's one `agent_end` record (appended and synced, like every record) and,
/// for `finished` only, looks once more at Ctrl-C and the deadline after it is confirmed.
///
/// Ctrl-C has fired if and only if the selected end is `Cancelled` (every path that sees it
/// ends the session that way, and an audit write it interrupts is an `AgentError` instead).
/// So for `Cancelled` the write is bounded by `AUDIT_WRITE_TIMEOUT` only and Ctrl-C is not
/// polled again; for every other end the write is raced against Ctrl-C as usual. The session
/// deadline does not cut this write: the end is already chosen, and cutting it would turn a
/// slow but successful write into an audit failure.
async fn record_end(
    session: &Session<'_>,
    audit: &mut AuditLog,
    report: &mut AgentReport,
    mut cancel: Pin<&mut impl Future<Output = ()>>,
) -> Result<(), AgentError> {
    let end = end_token(&report.end);
    let (requests, actions, rejections) = (report.requests, report.actions, report.rejections);
    let written = if matches!(report.end, AgentEnd::Cancelled) {
        audit
            .record_agent_end(
                session.agent_id,
                end,
                requests,
                actions,
                rejections,
                std::future::pending(),
            )
            .await
    } else {
        audit
            .record_agent_end(
                session.agent_id,
                end,
                requests,
                actions,
                rejections,
                cancel.as_mut(),
            )
            .await
    };
    written.map_err(|error| AgentError::EndNotRecorded { end, error })?;
    // A success needs the deadline and Ctrl-C contract to hold after the record is on disk.
    if matches!(report.end, AgentEnd::Finished { .. }) {
        report.late_stop = match stop_now(session.deadline, cancel.as_mut()) {
            Some(AgentEnd::Cancelled) => Some(LateStop::Cancelled),
            Some(_) => Some(LateStop::TimedOut),
            None => None,
        };
    }
    Ok(())
}

/// The conversation itself, up to the selected end (before the `agent_end` record).
async fn converse(
    session: &Session<'_>,
    audit: &mut AuditLog,
    task: &str,
    mut fs: Option<&mut FsRun<'_>>,
    out: &mut (dyn AsyncWrite + Unpin),
    mut cancel: Pin<&mut impl Future<Output = ()>>,
) -> Result<AgentReport, AgentError> {
    let agent_id = session.agent_id;
    let limits = session.limits;
    let prompt = match fs.as_deref() {
        Some(fs) => workspace_prompt(
            fs.session.lists(),
            fs.session.read_grant().is_some(),
            session.grant.is_some(),
        ),
        None => SYSTEM_PROMPT,
    };
    let mut conversation = Conversation::new(prompt, task);
    let mut report = AgentReport::new(agent_id, AgentEnd::RequestLimit);
    report.disclosure = session.grant.map(|grant| DisclosureReport {
        recipient: grant.recipient().name().to_owned(),
        ..DisclosureReport::default()
    });
    let mut rejected_in_a_row = 0_u32;
    let mut display = Display::default();

    loop {
        // Checked before every request: nothing is connected to once a limit is reached.
        let end = if report.requests >= limits.max_requests {
            Some(AgentEnd::RequestLimit)
        } else if conversation.content_bytes() > limits.max_history_bytes {
            Some(AgentEnd::HistoryFull)
        } else {
            stop_now(session.deadline, cancel.as_mut())
        };
        if let Some(end) = end {
            report.end = end;
            return Ok(report);
        }

        report.requests += 1;
        let turn = report.requests;
        let reply = match one_request(
            session,
            audit,
            turn,
            &mut conversation,
            &mut report,
            cancel.as_mut(),
        )
        .await?
        {
            Turn::Reply(reply) => reply,
            Turn::Ended(end) => {
                report.end = end;
                return Ok(report);
            }
        };
        // The outcome write may have taken the session past its deadline, or Ctrl-C may be
        // waiting: the reply is then not used at all.
        if let Some(end) = stop_now(session.deadline, cancel.as_mut()) {
            report.end = end;
            return Ok(report);
        }

        match parse_action(&reply) {
            Ok(action) => {
                rejected_in_a_row = 0;
                // The record comes before anything is said about the action, and before the
                // next request: if it cannot be written, the session stops here.
                audit
                    .record_agent_action(
                        agent_id,
                        turn,
                        &request_id(agent_id, turn),
                        action.kind(),
                        reply.len() as u64,
                        cancel.as_mut(),
                    )
                    .await
                    .map_err(AgentError::ActionNotRecorded)?;
                // Counted only once its record is confirmed.
                report.actions += 1;
                // The record stays (the reply *was* parsed), but a session that ran out of
                // time, or was cancelled, while it was written does not go on.
                if let Some(end) = stop_now(session.deadline, cancel.as_mut()) {
                    report.end = end;
                    return Ok(report);
                }
                let line = match &action {
                    Action::Finish { summary } => {
                        format!("step {turn}: finish: {}\n", quoted_field(summary))
                    }
                    other if fs.is_some() => format!("step {turn}: {} requested\n", other.kind()),
                    other => format!("step {turn}: {} (requested; NOT executed)\n", other.kind()),
                };
                if display
                    .show(out, cancel.as_mut(), display_limit(session), &line)
                    .await
                    .is_err()
                {
                    report.end = AgentEnd::Cancelled;
                    return Ok(report);
                }
                // The last look before "finished" or the next request: also when the display
                // had stopped earlier and wrote nothing.
                if let Some(end) = stop_now(session.deadline, cancel.as_mut()) {
                    report.end = end;
                    return Ok(report);
                }
                if let Action::Finish { summary } = action {
                    report.end = AgentEnd::Finished { summary };
                    return Ok(report);
                }
                let kind = action.kind();
                let step = match fs.as_deref_mut() {
                    None => FsStep::Continue(simulated_response(kind)),
                    Some(fs) => {
                        fs_step(
                            session,
                            audit,
                            fs,
                            turn,
                            &action,
                            out,
                            &mut display,
                            &mut report,
                            cancel.as_mut(),
                        )
                        .await?
                    }
                };
                match step {
                    FsStep::Continue(answer) => conversation.push_exchange(reply, answer),
                    FsStep::Ended(end) => {
                        report.end = end;
                        return Ok(report);
                    }
                    FsStep::Disclose { text, source } => {
                        if let Some(end) = enter_bearing(
                            session,
                            audit,
                            turn,
                            &mut conversation,
                            reply,
                            &text,
                            &source,
                            &mut report,
                            cancel.as_mut(),
                        )
                        .await?
                        {
                            report.end = end;
                            return Ok(report);
                        }
                    }
                }
            }
            Err(error) => {
                report.rejections += 1;
                rejected_in_a_row += 1;
                let line = format!("step {turn}: reply rejected ({error})\n");
                if display
                    .show(out, cancel.as_mut(), display_limit(session), &line)
                    .await
                    .is_err()
                {
                    report.end = AgentEnd::Cancelled;
                    return Ok(report);
                }
                if let Some(end) = stop_now(session.deadline, cancel.as_mut()) {
                    report.end = end;
                    return Ok(report);
                }
                if rejected_in_a_row > limits.max_corrections {
                    report.end = AgentEnd::ProtocolViolation { error };
                    return Ok(report);
                }
                conversation.push_exchange(reply, correction_message(&error));
            }
        }
    }
}

fn request_id(agent_id: &str, turn: u32) -> String {
    format!("{agent_id}-{turn}")
}

fn count_bytes(n: usize) -> u64 {
    u64::try_from(n).unwrap_or(u64::MAX)
}

/// Slice 3B-2: puts the read's text, framed, into the history as the answer to the model's
/// `read_file` reply, which makes the history disclosure-bearing for the rest of the session.
/// Nothing is sent here: the next request is the first that may carry it, and it needs its own
/// confirmed decision. If the text contains the session's framing boundary, it is not framed or
/// sent: a `disclosure_decision` deny (`framing_collision`, no body, so no `body_bytes`) is
/// recorded for the request that would have carried it, and the session ends `Denied`.
#[allow(clippy::too_many_arguments)]
async fn enter_bearing(
    session: &Session<'_>,
    audit: &mut AuditLog,
    turn: u32,
    conversation: &mut Conversation,
    reply: String,
    text: &FileText,
    source: &ActionRef,
    report: &mut AgentReport,
    cancel: Pin<&mut impl Future<Output = ()>>,
) -> Result<Option<AgentEnd>, AgentError> {
    let Some(grant) = session.grant else {
        // Not reachable: `read_step` returns a text only with a grant. Fail closed.
        return Ok(Some(AgentEnd::Denied {
            reason: DISCLOSURE_NOT_GRANTED,
        }));
    };
    match conversation.enter_bearing(reply, text, source, session.boundary) {
        Ok(()) => {
            if let Some(disclosure) = report.disclosure.as_mut() {
                disclosure.bearing = true;
            }
            Ok(None)
        }
        Err(_) => {
            let carrying = Carrying::new(
                session.agent_id,
                turn + 1,
                1,
                source,
                grant.recipient(),
                count_bytes(text.len()),
            );
            audit
                .record_disclosure_deny(&carrying, FRAMING_COLLISION, None, cancel)
                .await
                .map_err(AgentError::DisclosureDecisionNotRecorded)?;
            if let Some(disclosure) = report.disclosure.as_mut() {
                disclosure.denied = Some(FRAMING_COLLISION);
            }
            Ok(Some(AgentEnd::Denied {
                reason: "the file text could not be framed for the model, so it was not sent",
            }))
        }
    }
}

/// Fixed reasons of the disclosure records (Slice 3B-2).
const FRAMING_COLLISION: &str = "framing_collision";
const DISCLOSURE_NOT_GRANTED: &str = "no disclosure grant";
const RECIPIENT_NOT_ALLOWED: &str = "recipient_not_allowed";

/// The statement before a read's text in a session without a disclosure grant.
const READ_LOCAL_ONLY_STATEMENT: &str =
    "file read: Local display only. Model disclosure is not authorized.\n";
/// The statement before a read's text in a session with a disclosure grant: this, the quoted
/// recipient name, then `READ_DISCLOSURE_TAIL`.
const READ_DISCLOSURE_HEAD: &str = "file read: Disclosure enabled. File text may be included in subsequent authorized requests to model ";
const READ_DISCLOSURE_TAIL: &str = ".\n";
/// Follows a recipient name that was shortened to fit the display.
const RECIPIENT_SHORTENED_NOTE: &str = " (name shortened for this display; the full name is on the \"disclosure recipient\" line at startup)";
/// The statement with a grant when not even `MIN_SHOWN_RECIPIENT_BYTES` of the name would fit.
const READ_DISCLOSURE_FALLBACK: &str = "file read: Disclosure enabled. File text may be included in subsequent authorized requests to the recipient named on the \"disclosure recipient\" line at startup.\n";
/// The least of a shortened recipient name (escaped, between the quotes) worth showing.
const MIN_SHOWN_RECIPIENT_BYTES: usize = 16;

/// The line shown before a successful read's text (post-3B-2 operator-transparency
/// correction): what the session's authority allows for the text, never what has happened to
/// it. Without a disclosure grant the text is for local display only. With one, it *may* be
/// included in later requests, each of which still needs its own recorded authorization; the
/// line does not say that any request carried it, or will.
///
/// At most `room` bytes (Round 1 P2): the space the rendered text leaves in
/// `MAX_READ_DISPLAY_BYTES`, never less than `READ_STATEMENT_RESERVE_BYTES`, which every fixed
/// form fits. The recipient's configured name is quoted and escaped for the terminal; if it
/// does not fit whole it is shortened, at a whole character and a whole escape, and marked as
/// shortened; if not even `MIN_SHOWN_RECIPIENT_BYTES` of it fit, the fallback names no name.
/// Only what is shown changes: the grant, its recipient and the request are untouched.
fn read_display_statement(grant: Option<&DisclosureGrant>, room: usize) -> String {
    let Some(grant) = grant else {
        return READ_LOCAL_ONLY_STATEMENT.to_owned();
    };
    let space = room.saturating_sub(READ_DISCLOSURE_HEAD.len() + READ_DISCLOSURE_TAIL.len());
    match quoted_recipient(grant.recipient().name(), space) {
        Some(name) => format!("{READ_DISCLOSURE_HEAD}{name}{READ_DISCLOSURE_TAIL}"),
        None => READ_DISCLOSURE_FALLBACK.to_owned(),
    }
}

/// `name` in double quotes, escaped one character at a time, in at most `space` bytes: whole if
/// it fits, else its longest prefix that fits with `RECIPIENT_SHORTENED_NOTE` (if that is at
/// least `MIN_SHOWN_RECIPIENT_BYTES`), else `None`. The escaped text is never built past
/// `space`, however long the name.
fn quoted_recipient(name: &str, space: usize) -> Option<String> {
    let whole_limit = space.checked_sub(2)?;
    let short_limit = whole_limit.saturating_sub(RECIPIENT_SHORTENED_NOTE.len());
    let mut escaped = String::new();
    // The longest prefix so far, at a character boundary, within `short_limit`.
    let mut cut = 0;
    for character in name.chars() {
        let piece = escaped_name_char(character);
        if escaped.len() + piece.len() > whole_limit {
            let shown = escaped.get(..cut)?;
            return (cut >= MIN_SHOWN_RECIPIENT_BYTES)
                .then(|| format!("\"{shown}\"{RECIPIENT_SHORTENED_NOTE}"));
        }
        escaped.push_str(&piece);
        if escaped.len() <= short_limit {
            cut = escaped.len();
        }
    }
    Some(format!("\"{escaped}\""))
}

/// One character of a recipient name as shown: as in Rust's quoted `Debug` form (quotes,
/// backslashes and non-printable characters escaped), then through `sanitize`, like every
/// other line Assay shows. A single quote needs no escape between double quotes.
fn escaped_name_char(character: char) -> String {
    if character == '\'' {
        return "'".to_owned();
    }
    sanitize(&character.escape_debug().to_string())
}

/// The filesystem side of one valid, non-`finish` action in a session with a workspace (Task 9,
/// Slice 3A). Its `agent_action` record is already confirmed.
///
/// **Order:** decide -> record the decision (confirmed) -> for an allow, one look at Ctrl-C and
/// the deadline -> bind the receipt to the permit -> **commitment point**: hand the listing to a
/// helper thread -> wait (raced against Ctrl-C, the session deadline and `exec_timeout`) ->
/// record the outcome (confirmed) -> only then show the listing -> the model's fixed answer.
///
/// - Before the commitment point, a stop is recorded as `not_attempted`: nothing was handed
///   over, so nothing was listed.
/// - After it, giving up the wait is recorded as `abandoned`: the listing was handed to the
///   worker, which may not have started, may have finished, or may still be waiting in a file
///   call. Giving up does not stop the thread, and a time limit on the wait is not a time limit
///   on the file call. The runtime is shut down without waiting for such a thread
///   (`shutdown_background` in `main.rs`), and the process exits.
/// - Any audit failure is an `AgentError`: nothing more is listed or written, and the listing
///   of an unrecorded outcome is never shown.
#[allow(clippy::too_many_arguments)]
async fn fs_step(
    session: &Session<'_>,
    audit: &mut AuditLog,
    fs: &mut FsRun<'_>,
    turn: u32,
    action: &Action,
    out: &mut (dyn AsyncWrite + Unpin),
    display: &mut Display,
    report: &mut AgentReport,
    mut cancel: Pin<&mut impl Future<Output = ()>>,
) -> Result<FsStep, AgentError> {
    let at = ActionRef::new(session.agent_id, turn);
    let kind = action.kind();
    let workspace = fs.session.workspace();
    let permit = match decide(&mut fs.session, action, at.clone()) {
        FsDecision::Deny { operation, reason } => {
            audit
                .record_fs_deny(
                    &at,
                    kind,
                    operation,
                    workspace.id(),
                    reason,
                    cancel.as_mut(),
                )
                .await
                .map_err(AgentError::FsDecisionNotRecorded)?;
            let line = format!("step {turn}: {kind} denied: {reason}\n");
            if display
                .show(out, cancel.as_mut(), display_limit(session), &line)
                .await
                .is_err()
            {
                return Ok(FsStep::Ended(AgentEnd::Cancelled));
            }
            return Ok(FsStep::Continue(denied_response(kind)));
        }
        FsDecision::AllowRead(permit) => {
            return read_step(
                session,
                audit,
                fs,
                turn,
                permit,
                out,
                display,
                report,
                cancel.as_mut(),
            )
            .await;
        }
        FsDecision::Allow(permit) => permit,
    };
    // Nothing is listed unless this allow is confirmed on disk: the receipt exists only then.
    let receipt = audit
        .record_fs_allow(&permit, cancel.as_mut())
        .await
        .map_err(AgentError::FsDecisionNotRecorded)?;
    // The last look before the commitment point.
    if let Some(end) = stop_now(session.deadline, cancel.as_mut()) {
        let (reason, used) = match end {
            AgentEnd::Cancelled => ("cancelled", true),
            _ => ("session_timed_out", false),
        };
        record_fs_end(
            audit,
            &at,
            FsOutcomeKind::NotAttempted,
            reason,
            (0, 0),
            used,
            cancel.as_mut(),
        )
        .await?;
        report.fs_outcome = Some(FsOutcomeKind::NotAttempted);
        return Ok(FsStep::Ended(end));
    }
    let authorized = match permit.confirm(receipt, workspace) {
        Ok(authorized) => authorized,
        Err(_) => {
            record_fs_end(
                audit,
                &at,
                FsOutcomeKind::NotAttempted,
                "binding_mismatch",
                (0, 0),
                false,
                cancel.as_mut(),
            )
            .await?;
            report.fs_outcome = Some(FsOutcomeKind::NotAttempted);
            let line = format!("step {turn}: {kind} was not attempted (binding_mismatch)\n");
            if display
                .show(out, cancel.as_mut(), display_limit(session), &line)
                .await
                .is_err()
            {
                return Ok(FsStep::Ended(AgentEnd::Cancelled));
            }
            return Ok(FsStep::Continue(NOT_COMPLETED_RESPONSE.to_owned()));
        }
    };

    // The commitment point. Handing the listing to the helper thread does not show that the
    // thread has started it, only that it may.
    let exec = fs.exec;
    let worker = tokio::task::spawn_blocking(move || exec(authorized));
    // `biased`: a listing that has already finished is used even if Ctrl-C or a timer is ready
    // too (as for audit writes); otherwise Ctrl-C comes first.
    let waited = tokio::select! {
        biased;
        joined = worker => Waited::Done(joined),
        () = cancel.as_mut() => Waited::Cancelled,
        () = sleep_until(session.deadline) => Waited::SessionDeadline,
        () = sleep(fs.exec_timeout) => Waited::TimedOut,
    };
    let count = |n: usize| u64::try_from(n).unwrap_or(u64::MAX);
    // Only the wait ended: the listing's own fate is unknown (P2-2).
    let wait_ran_out = matches!(waited, Waited::TimedOut);
    let (outcome, reason, counts, shown, end, used) = match waited {
        Waited::Done(Ok(Ok(listing))) => match render(&listing) {
            Ok(text) => (
                FsOutcomeKind::Succeeded,
                "",
                (count(listing.entries().len()), count(listing.name_bytes())),
                Some(text),
                None,
                false,
            ),
            Err(failure) => (
                FsOutcomeKind::Failed,
                failure.reason(),
                (0, 0),
                None,
                None,
                false,
            ),
        },
        Waited::Done(Ok(Err(failure))) => (
            FsOutcomeKind::Failed,
            failure.reason(),
            (0, 0),
            None,
            None,
            false,
        ),
        Waited::Done(Err(_)) => (
            FsOutcomeKind::Failed,
            "worker_failed",
            (0, 0),
            None,
            None,
            false,
        ),
        Waited::Cancelled => (
            FsOutcomeKind::Abandoned,
            "cancelled",
            (0, 0),
            None,
            Some(AgentEnd::Cancelled),
            true,
        ),
        Waited::SessionDeadline => (
            FsOutcomeKind::Abandoned,
            "session_timed_out",
            (0, 0),
            None,
            Some(AgentEnd::SessionTimedOut),
            false,
        ),
        Waited::TimedOut => (
            FsOutcomeKind::Abandoned,
            "execution_timed_out",
            (0, 0),
            None,
            None,
            false,
        ),
    };
    record_fs_end(audit, &at, outcome, reason, counts, used, cancel.as_mut()).await?;
    report.fs_outcome = Some(outcome);
    if let Some(end) = end {
        return Ok(FsStep::Ended(end));
    }
    // The release boundary (Slice 3B-1 Round 1, P2): the outcome is confirmed, but nothing
    // about it is shown if the session has stopped meanwhile (the outcome record stands).
    if let Some(stopped) = stop_now(session.deadline, cancel.as_mut()) {
        report.listing_withheld = true;
        return Ok(FsStep::Ended(stopped));
    }
    // Shown only now that the outcome is on disk. Display is best effort and not atomic: a
    // stuck or closed terminal can show part of it or none (the record still stands).
    let line = match shown {
        Some(text) => text,
        None if wait_ran_out => format!(
            "step {turn}: {kind}: Assay stopped waiting ({reason}); whether the listing finished is unknown, and no result is available or shown\n"
        ),
        None => format!("step {turn}: {kind} did not complete ({reason})\n"),
    };
    if display
        .show(out, cancel.as_mut(), display_limit(session), &line)
        .await
        .is_err()
    {
        return Ok(FsStep::Ended(AgentEnd::Cancelled));
    }
    let answer = if outcome == FsOutcomeKind::Succeeded {
        LISTED_RESPONSE
    } else if wait_ran_out {
        NO_CONFIRMED_RESULT_RESPONSE
    } else {
        NOT_COMPLETED_RESPONSE
    };
    Ok(FsStep::Continue(answer.to_owned()))
}

/// The rest of a `read_file` the policy allowed (Task 9, Slice 3B-1), in the same order as a
/// listing: record the allow (confirmed) -> one look at Ctrl-C and the deadline -> bind the
/// receipt to the permit and the admitted file -> **commitment point**: hand the read to a helper
/// thread -> wait (raced against Ctrl-C, the session deadline and `read_timeout`) -> record the
/// outcome (confirmed) -> only then show the text -> the model's fixed answer, which never
/// carries the text, the path or the size.
///
/// The same rules as the listing's: a stop before the commitment point is `not_attempted`; a
/// wait given up after it is `abandoned` (the worker may not have started, may have finished, or
/// may still be in a file call: giving up the wait does not stop it); any audit failure stops
/// the session, and the text of an unrecorded outcome is never shown.
#[allow(clippy::too_many_arguments)]
async fn read_step(
    session: &Session<'_>,
    audit: &mut AuditLog,
    fs: &mut FsRun<'_>,
    turn: u32,
    permit: ReadFilePermit,
    out: &mut (dyn AsyncWrite + Unpin),
    display: &mut Display,
    report: &mut AgentReport,
    mut cancel: Pin<&mut impl Future<Output = ()>>,
) -> Result<FsStep, AgentError> {
    let at = permit.action().clone();
    let kind = permit.kind();
    // Nothing is read unless this allow is confirmed on disk: the receipt exists only then.
    let receipt = audit
        .record_fs_allow_read(&permit, cancel.as_mut())
        .await
        .map_err(AgentError::ReadDecisionNotRecorded)?;
    // The last look before the commitment point.
    if let Some(end) = stop_now(session.deadline, cancel.as_mut()) {
        let (reason, used) = match end {
            AgentEnd::Cancelled => ("cancelled", true),
            _ => ("session_timed_out", false),
        };
        record_read_end(
            audit,
            &at,
            FsOutcomeKind::NotAttempted,
            reason,
            0,
            used,
            cancel.as_mut(),
        )
        .await?;
        report.read_outcome = Some(FsOutcomeKind::NotAttempted);
        report.read_reason = Some(reason);
        return Ok(FsStep::Ended(end));
    }
    let workspace = fs.session.workspace();
    let bound = match fs.session.read_grant() {
        Some(file) => permit.confirm(receipt, workspace, file).ok(),
        None => None,
    };
    let Some(authorized) = bound else {
        record_read_end(
            audit,
            &at,
            FsOutcomeKind::NotAttempted,
            "binding_mismatch",
            0,
            false,
            cancel.as_mut(),
        )
        .await?;
        report.read_outcome = Some(FsOutcomeKind::NotAttempted);
        report.read_reason = Some("binding_mismatch");
        let line = format!("step {turn}: {kind} was not attempted (binding_mismatch)\n");
        if display
            .show(out, cancel.as_mut(), display_limit(session), &line)
            .await
            .is_err()
        {
            return Ok(FsStep::Ended(AgentEnd::Cancelled));
        }
        return Ok(FsStep::Continue(READ_NOT_COMPLETED_RESPONSE.to_owned()));
    };

    // The commitment point.
    let exec = fs.read_exec;
    let worker = tokio::task::spawn_blocking(move || exec(authorized));
    let waited: Waited<Result<FileText, ReadFailure>> = tokio::select! {
        biased;
        joined = worker => Waited::Done(joined),
        () = cancel.as_mut() => Waited::Cancelled,
        () = sleep_until(session.deadline) => Waited::SessionDeadline,
        () = sleep(fs.read_timeout) => Waited::TimedOut,
    };
    let wait_ran_out = matches!(waited, Waited::TimedOut);
    let count = |n: usize| u64::try_from(n).unwrap_or(u64::MAX);
    // Slice 3B-2: a successful read's text is kept (in a session with a disclosure grant only)
    // and is what may later be framed for the model; the file is never read again for it.
    let mut kept: Option<FileText> = None;
    let (outcome, reason, bytes, shown, end, used) = match waited {
        Waited::Done(Ok(Ok(text))) => match render_text(&text) {
            Ok(rendered) => {
                let bytes = count(text.len());
                if session.grant.is_some() {
                    kept = Some(text);
                }
                // What the session's authority allows for this text, said before the text
                // itself (post-3B-2 operator-transparency correction). Shown in the same
                // write, at the same release boundary, as the text.
                // The whole display stays within `MAX_READ_DISPLAY_BYTES` (Round 1 P2).
                let room = MAX_READ_DISPLAY_BYTES.saturating_sub(rendered.len());
                let statement = read_display_statement(session.grant, room);
                let shown = format!("{statement}{rendered}");
                (
                    FsOutcomeKind::Succeeded,
                    "",
                    bytes,
                    Some(shown),
                    None,
                    false,
                )
            }
            Err(failure) => (
                FsOutcomeKind::Failed,
                failure.reason(),
                0,
                None,
                None,
                false,
            ),
        },
        Waited::Done(Ok(Err(failure))) => (
            FsOutcomeKind::Failed,
            failure.reason(),
            0,
            None,
            None,
            false,
        ),
        Waited::Done(Err(_)) => (FsOutcomeKind::Failed, "worker_failed", 0, None, None, false),
        Waited::Cancelled => (
            FsOutcomeKind::Abandoned,
            "cancelled",
            0,
            None,
            Some(AgentEnd::Cancelled),
            true,
        ),
        Waited::SessionDeadline => (
            FsOutcomeKind::Abandoned,
            "session_timed_out",
            0,
            None,
            Some(AgentEnd::SessionTimedOut),
            false,
        ),
        Waited::TimedOut => (
            FsOutcomeKind::Abandoned,
            "execution_timed_out",
            0,
            None,
            None,
            false,
        ),
    };
    record_read_end(audit, &at, outcome, reason, bytes, used, cancel.as_mut()).await?;
    report.read_outcome = Some(outcome);
    report.read_reason = (outcome != FsOutcomeKind::Succeeded).then_some(reason);
    if let Some(end) = end {
        return Ok(FsStep::Ended(end));
    }
    // The release boundary (Slice 3B-1 Round 1, P2). Four different facts: the read completed
    // (`waited`), its outcome is confirmed (just above), and only now is it decided whether the
    // result may be shown: not if Ctrl-C has come (polled once, here, for the first time since
    // the wait: `end` was `None`, so it was not used) or the session deadline has passed. A
    // withheld text is not a failed read; the record stays as written. Not relying on
    // `display_limit`: a zero time limit can still let a ready write through.
    if let Some(stopped) = stop_now(session.deadline, cancel.as_mut()) {
        report.read_withheld = true;
        return Ok(FsStep::Ended(stopped));
    }
    // Shown only now that the outcome is on disk. Best effort and not atomic, like every line.
    let line = match shown {
        Some(text) => text,
        None if wait_ran_out => format!(
            "step {turn}: {kind}: Assay stopped waiting ({reason}); whether the read finished is unknown, and no text is available or shown\n"
        ),
        None => format!("step {turn}: {kind} did not complete ({reason}); no text is shown\n"),
    };
    if display
        .show(out, cancel.as_mut(), display_limit(session), &line)
        .await
        .is_err()
    {
        return Ok(FsStep::Ended(AgentEnd::Cancelled));
    }
    // Slice 3B-2: only a read that succeeded, whose outcome is confirmed and which passed the
    // release boundary (above) gives a text to disclose. Whether stdout showed it does not
    // matter: the operator's grant is the consent, not the display.
    if outcome == FsOutcomeKind::Succeeded
        && let Some(text) = kept
    {
        return Ok(FsStep::Disclose { text, source: at });
    }
    let answer = if outcome == FsOutcomeKind::Succeeded {
        READ_RESPONSE
    } else if wait_ran_out {
        READ_NO_CONFIRMED_RESULT_RESPONSE
    } else {
        READ_NOT_COMPLETED_RESPONSE
    };
    Ok(FsStep::Continue(answer.to_owned()))
}

/// Writes a read's `fs_outcome` record; like `record_fs_end`.
async fn record_read_end(
    audit: &mut AuditLog,
    at: &ActionRef,
    outcome: FsOutcomeKind,
    reason: &'static str,
    content_bytes: u64,
    cancel_used: bool,
    cancel: Pin<&mut impl Future<Output = ()>>,
) -> Result<(), AgentError> {
    let written = if cancel_used {
        audit
            .record_fs_read_outcome(at, outcome, reason, content_bytes, std::future::pending())
            .await
    } else {
        audit
            .record_fs_read_outcome(at, outcome, reason, content_bytes, cancel)
            .await
    };
    written.map_err(AgentError::ReadOutcomeNotRecorded)
}

/// Writes the `fs_outcome` record. If Ctrl-C has already been used (`cancel_used`), the write is
/// bounded by the audit time limit only and Ctrl-C is not polled again.
async fn record_fs_end(
    audit: &mut AuditLog,
    at: &ActionRef,
    outcome: FsOutcomeKind,
    reason: &'static str,
    (entries, name_bytes): (u64, u64),
    cancel_used: bool,
    cancel: Pin<&mut impl Future<Output = ()>>,
) -> Result<(), AgentError> {
    let written = if cancel_used {
        audit
            .record_fs_outcome(
                at,
                LIST_ROOT,
                outcome,
                reason,
                entries,
                name_bytes,
                std::future::pending(),
            )
            .await
    } else {
        audit
            .record_fs_outcome(at, LIST_ROOT, outcome, reason, entries, name_bytes, cancel)
            .await
    };
    written.map_err(AgentError::FsOutcomeNotRecorded)
}

/// Whether the session must stop now, looked at without waiting: Ctrl-C has arrived (it wins,
/// because it is what the person asked for), or the session deadline has passed.
///
/// `cancel` is polled once with a waker that does nothing, the same way `main.rs` installs the
/// Ctrl-C handler. If it is ready the session ends at once, so a finished `cancel` is never
/// polled again.
fn stop_now(deadline: Instant, cancel: Pin<&mut impl Future<Output = ()>>) -> Option<AgentEnd> {
    let mut context = Context::from_waker(Waker::noop());
    if cancel.poll(&mut context).is_ready() {
        Some(AgentEnd::Cancelled)
    } else if Instant::now() >= deadline {
        Some(AgentEnd::SessionTimedOut)
    } else {
        None
    }
}

/// How long one progress line may take: `output_timeout`, but never past the session deadline.
fn display_limit(session: &Session<'_>) -> Duration {
    session
        .limits
        .output_timeout
        .min(session.deadline.saturating_duration_since(Instant::now()))
}

/// Model text shown as one quoted, single-line field. Backslashes and quotes are escaped
/// first, then newlines and tabs, and `sanitize` makes every other control or hiding
/// character a visible escape; because backslashes were already doubled, an escape the model
/// typed itself can't pass for one Assay added.
fn quoted_field(text: &str) -> String {
    let mut escaped = String::with_capacity(text.len() + 2);
    for character in text.chars() {
        match character {
            '\\' => escaped.push_str("\\\\"),
            '"' => escaped.push_str("\\\""),
            '\n' => escaped.push_str("\\n"),
            '\t' => escaped.push_str("\\t"),
            other => escaped.push(other),
        }
    }
    format!("\"{}\"", sanitize(&escaped))
}

/// What the audit log and the terminal say about a failed request: a fixed description chosen
/// by Assay. **Never text from the model server**: a structured error body (`StreamError::Server`)
/// can carry an echo of the request, the task, paths or anything else the server chooses, so
/// it is reduced to its category. The other kinds are already Assay's or the system's own
/// words (a stage name, a status number, an `io::ErrorKind`).
fn failure_reason(error: &StreamError) -> String {
    match error {
        StreamError::Connect(error) => format!("cannot connect ({})", error.kind()),
        StreamError::Timeout(stage) => format!("timed out waiting for {stage}"),
        StreamError::Http(_) => "HTTP protocol error".to_owned(),
        StreamError::Status(status) => format!("server returned status {}", status.as_u16()),
        StreamError::Malformed(what) => format!("malformed stream: {what}"),
        StreamError::Server(_) => {
            "the server reported an error (its text is not recorded)".to_owned()
        }
        StreamError::EndedEarly => "stream ended before [DONE]".to_owned(),
        StreamError::Output(_) => "cannot write output".to_owned(),
    }
}

/// How a request's wait ended.
enum Race {
    Done(Result<(), StreamError>),
    /// Ctrl-C arrived during the request, or was already waiting when the `allow` was
    /// confirmed (then nothing was dialled).
    Cancelled,
    SessionDeadline,
    /// The deadline had passed, and no Ctrl-C was waiting, when the `allow` was confirmed:
    /// nothing was dialled.
    DeadlineBeforeConnecting,
}

/// One request to the model: authorize, record the decision (confirmed), connect, read the
/// reply, close, record the outcome. Same order and rules as `run::run`.
///
/// **Slice 3B-2.** While the history cannot carry file text, exactly as before. Once it can
/// (`Conversation::plain` is then `None`), `disclosure_gate` first prepares the exact body,
/// checks the recipient and the body limit and records the `disclosure_decision`; only with a
/// confirmed allow is the network decision recorded and the authorized body sent, through
/// `ChatStream::connect_authorized`. After the connection is closed and the network outcome is
/// recorded, the `disclosure_outcome` says what the client can establish (`disclosure_result`).
/// If the network decision or outcome cannot be recorded for a request that was never
/// submitted, and the log is still usable, `not_transmitted` is recorded before the error.
async fn one_request(
    session: &Session<'_>,
    audit: &mut AuditLog,
    turn: u32,
    conversation: &mut Conversation,
    report: &mut AgentReport,
    mut cancel: Pin<&mut impl Future<Output = ()>>,
) -> Result<Turn, AgentError> {
    let request_id = request_id(session.agent_id, turn);
    let decision = authorize(session.config, session.model);
    // Slice 3B-2: a history that may carry the file text needs its own authorization first.
    let mut authorized: Option<(Carrying, AuthorizedRequest)> = None;
    if conversation.bearing().is_some() {
        match disclosure_gate(
            session,
            audit,
            turn,
            conversation,
            &decision,
            report,
            cancel.as_mut(),
        )
        .await?
        {
            Gate::Pass(passed) => authorized = Some(*passed),
            Gate::Stop(end) => return Ok(Turn::Ended(end)),
            // Denied (recorded); the network denial below is recorded as for any request.
            Gate::NetworkDenied => {}
        }
    }
    let (target, entry) = match decision {
        Decision::Deny { target, reason } => {
            audit
                .record_agent_decision(
                    session.agent_id,
                    turn,
                    &request_id,
                    session.model,
                    &target,
                    false,
                    reason,
                    cancel.as_mut(),
                )
                .await
                .map_err(AgentError::DecisionNotRecorded)?;
            return Ok(Turn::Ended(AgentEnd::Denied { reason }));
        }
        Decision::Allow { target, entry } => (target, entry),
    };
    // What is sent: the plain history, or the authorized body. A bearing history without an
    // authorization is never sent (not reachable: the gate either passes or stops).
    let (send, carrying) = match (conversation.plain(), authorized) {
        (Some(messages), None) => (Send::Plain(messages), None),
        (None, Some((carrying, request))) => (Send::Authorized(request), Some(carrying)),
        _ => {
            return Ok(Turn::Ended(AgentEnd::Denied {
                reason: DISCLOSURE_NOT_GRANTED,
            }));
        }
    };
    // Nothing connects until this `allow` is confirmed on disk.
    if let Err(error) = audit
        .record_agent_decision(
            session.agent_id,
            turn,
            &request_id,
            session.model,
            &target.to_string(),
            true,
            "loopback address",
            cancel.as_mut(),
        )
        .await
    {
        if let Some(carrying) = &carrying {
            not_transmitted_if_usable(audit, carrying, &error, cancel.as_mut()).await;
        }
        return Err(AgentError::DecisionNotRecorded(error));
    }

    let mut reply = String::new();
    // Text the model sent, counted as the stream decodes it (as in `run`): also on an error, a
    // cut-off or an oversize reply, so the record never says less arrived than did.
    let mut received: u64 = 0;
    // Slice 3B-2: set by the transport no later than the first moment a byte of the request
    // could be written. Only read for an authorized request.
    let mut submitted = false;
    // A look before dialling, without waiting: Ctrl-C first (as everywhere else), then the
    // deadline read directly from the monotonic clock with `Instant::now()`. The timer in the
    // race below is not enough on its own: a Tokio timer's readiness can be rounded up or
    // noticed late, so just after the deadline it may not be ready yet and the race would
    // start the connection. If Ctrl-C is ready here it is used up now and is not polled again.
    let race = match stop_now(session.deadline, cancel.as_mut()) {
        Some(AgentEnd::Cancelled) => Race::Cancelled,
        Some(_) => Race::DeadlineBeforeConnecting,
        None => {
            let read = async {
                let mut stream = match send {
                    Send::Plain(messages) => {
                        ChatStream::connect_messages(
                            session.dial,
                            target,
                            entry,
                            messages,
                            session.timeouts,
                        )
                        .await?
                    }
                    Send::Authorized(request) => {
                        ChatStream::connect_authorized(
                            session.dial,
                            request,
                            session.timeouts,
                            &mut submitted,
                        )
                        .await?
                    }
                };
                loop {
                    let next = stream.next_text().await;
                    received = stream.decoded_bytes();
                    let Some(piece) = next? else { break };
                    if reply.len() + piece.len() > session.limits.max_reply_bytes {
                        return Err(StreamError::Malformed("reply too long"));
                    }
                    reply.push_str(&piece);
                }
                Ok::<(), StreamError>(())
            };
            // Whichever side wins, the select drops `read`, which closes the socket before the
            // outcome is recorded below.
            tokio::select! {
                biased;
                () = cancel.as_mut() => Race::Cancelled,
                () = sleep_until(session.deadline) => Race::SessionDeadline,
                result = read => Race::Done(result),
            }
        }
    };

    let (label, reason) = match &race {
        Race::Done(Ok(())) => ("completed", String::new()),
        Race::Done(Err(error)) => ("failed", failure_reason(error)),
        Race::Cancelled => ("cancelled", String::new()),
        Race::SessionDeadline => ("failed", "session time limit reached".to_owned()),
        Race::DeadlineBeforeConnecting => (
            "failed",
            "session time limit reached before connecting".to_owned(),
        ),
    };
    let cancel_used = matches!(race, Race::Cancelled);
    let recorded = if cancel_used {
        // Ctrl-C has been used up and cannot be heard again: this write is bounded by the
        // audit time limit only, and nothing is polled twice.
        audit
            .record_agent_outcome(
                session.agent_id,
                turn,
                &request_id,
                label,
                &reason,
                received,
                std::future::pending(),
            )
            .await
    } else {
        audit
            .record_agent_outcome(
                session.agent_id,
                turn,
                &request_id,
                label,
                &reason,
                received,
                cancel.as_mut(),
            )
            .await
    };
    if let Err(error) = recorded {
        if let Some(carrying) = &carrying
            && !submitted
        {
            // Round 1 finding: a request stopped by Ctrl-C before it was submitted also gets
            // its `not_transmitted` when the log is still usable. Ctrl-C has been used up then,
            // so that one write is bounded by the audit time limit only.
            if cancel_used {
                not_transmitted_if_usable(audit, carrying, &error, std::future::pending()).await;
            } else {
                not_transmitted_if_usable(audit, carrying, &error, cancel.as_mut()).await;
            }
        }
        return Err(AgentError::OutcomeNotRecorded(error));
    }

    // Slice 3B-2: how the authorized request ended, as far as the client can tell.
    if let Some(carrying) = &carrying {
        let (outcome, why) = disclosure_result(&race, submitted);
        let written = if cancel_used {
            audit
                .record_disclosure_outcome(carrying, outcome, why, std::future::pending())
                .await
        } else {
            audit
                .record_disclosure_outcome(carrying, outcome, why, cancel.as_mut())
                .await
        };
        written.map_err(AgentError::DisclosureOutcomeNotRecorded)?;
        if let Some(disclosure) = report.disclosure.as_mut() {
            match outcome {
                DisclosureOutcomeKind::NotTransmitted => disclosure.not_transmitted += 1,
                DisclosureOutcomeKind::PossiblyTransmitted => disclosure.possibly_transmitted += 1,
                DisclosureOutcomeKind::ExchangeCompleted => disclosure.completed += 1,
            }
        }
    }

    Ok(match race {
        Race::Done(Ok(())) => Turn::Reply(reply),
        Race::Done(Err(_)) => Turn::Ended(AgentEnd::TurnFailed { reason }),
        Race::Cancelled => Turn::Ended(AgentEnd::Cancelled),
        Race::SessionDeadline | Race::DeadlineBeforeConnecting => {
            Turn::Ended(AgentEnd::SessionTimedOut)
        }
    })
}

/// What one request sends (Slice 3B-2): the plain history (only while it cannot carry file
/// text), or a body that was prepared and authorized.
enum Send<'c> {
    Plain(&'c [ChatMessage]),
    Authorized(AuthorizedRequest),
}

/// What the disclosure gate decided for one request.
enum Gate {
    /// Allowed and confirmed: the labels and the authorization to send that very body.
    Pass(Box<(Carrying, AuthorizedRequest)>),
    /// Denied and recorded, or the session must stop: nothing is sent.
    Stop(AgentEnd),
    /// `policy.rs` denied the model; the disclosure denial is recorded and the caller records
    /// the network denial as for any request.
    NetworkDenied,
}

/// The disclosure gate of one request whose history may carry the file text (Slice 3B-2), in
/// the approved order: the next transmission number; the network policy's answer (a denial is
/// recorded as `recipient_not_allowed`, without a body); the exact body, prepared once and at
/// most the effective limit, `max_disclosure_request_bytes` capped at the ceiling (over it:
/// `request_too_large`, no body kept, no `body_bytes`, the session ends `HistoryFull`; nothing
/// is cut); the recipient checked field by field against the grant (a difference ends the session `Denied`); and then the allow,
/// appended and synced. Only its receipt turns the prepared request into an `AuthorizedRequest`.
async fn disclosure_gate(
    session: &Session<'_>,
    audit: &mut AuditLog,
    turn: u32,
    conversation: &mut Conversation,
    decision: &Decision<'_>,
    report: &mut AgentReport,
    mut cancel: Pin<&mut impl Future<Output = ()>>,
) -> Result<Gate, AgentError> {
    let Some(grant) = session.grant else {
        return Ok(Gate::Stop(AgentEnd::Denied {
            reason: DISCLOSURE_NOT_GRANTED,
        }));
    };
    let recipient = grant.recipient();
    let Some(carrying) = conversation.next_transmission(session.agent_id, turn, recipient) else {
        return Ok(Gate::Stop(AgentEnd::Denied {
            reason: DISCLOSURE_NOT_GRANTED,
        }));
    };
    let deny = |reason: &'static str, report: &mut AgentReport| {
        if let Some(disclosure) = report.disclosure.as_mut() {
            disclosure.denied = Some(reason);
        }
    };
    let (target, entry) = match decision {
        Decision::Allow { target, entry } => (*target, *entry),
        Decision::Deny { .. } => {
            audit
                .record_disclosure_deny(&carrying, RECIPIENT_NOT_ALLOWED, None, cancel.as_mut())
                .await
                .map_err(AgentError::DisclosureDecisionNotRecorded)?;
            deny(RECIPIENT_NOT_ALLOWED, report);
            return Ok(Gate::NetworkDenied);
        }
    };
    let limit = effective_request_limit(session.limits.max_disclosure_request_bytes);
    let prepared = match conversation.prepare(carrying, entry, limit) {
        Ok(prepared) => prepared,
        Err(refused) => {
            let (carrying, refusal) = *refused;
            audit
                .record_disclosure_deny(&carrying, refusal.reason(), None, cancel.as_mut())
                .await
                .map_err(AgentError::DisclosureDecisionNotRecorded)?;
            deny(refusal.reason(), report);
            return Ok(Gate::Stop(match refusal {
                PrepareRefusal::TooLarge => AgentEnd::HistoryFull,
                PrepareRefusal::EncodeFailed => AgentEnd::TurnFailed {
                    reason: "the request could not be encoded".to_owned(),
                },
            }));
        }
    };
    if let Err(mismatch) = recipient.check(session.model, target, entry) {
        audit
            .record_disclosure_deny(
                prepared.carrying(),
                mismatch.reason(),
                Some(prepared.body_bytes()),
                cancel.as_mut(),
            )
            .await
            .map_err(AgentError::DisclosureDecisionNotRecorded)?;
        deny(mismatch.reason(), report);
        return Ok(Gate::Stop(AgentEnd::Denied {
            reason: "the model no longer matches the disclosure grant",
        }));
    }
    let receipt = audit
        .record_disclosure_allow(&prepared, cancel.as_mut())
        .await
        .map_err(AgentError::DisclosureDecisionNotRecorded)?;
    if let Some(disclosure) = report.disclosure.as_mut() {
        disclosure.authorized += 1;
    }
    let carrying = prepared.carrying().clone();
    match prepared.authorize(receipt) {
        Ok(request) => Ok(Gate::Pass(Box::new((carrying, request)))),
        // Not reachable (the receipt was made for this very request). Recorded as never sent.
        Err(_) => {
            audit
                .record_disclosure_outcome(
                    &carrying,
                    DisclosureOutcomeKind::NotTransmitted,
                    "binding_mismatch",
                    cancel.as_mut(),
                )
                .await
                .map_err(AgentError::DisclosureOutcomeNotRecorded)?;
            if let Some(disclosure) = report.disclosure.as_mut() {
                disclosure.not_transmitted += 1;
            }
            Ok(Gate::Stop(AgentEnd::Denied {
                reason: "the disclosure authorization did not match its request",
            }))
        }
    }
}

/// How an authorized request ended, as far as the client can establish (Slice 3B-2): never
/// submitted is `not_transmitted`; a completed 200 stream is `exchange_completed`; anything else
/// after submission is `possibly_transmitted`. The reason is a fixed word.
fn disclosure_result(race: &Race, submitted: bool) -> (DisclosureOutcomeKind, &'static str) {
    let why = match race {
        Race::Done(Ok(())) => "",
        Race::Done(Err(_)) => "request_failed",
        Race::Cancelled => "cancelled",
        Race::SessionDeadline | Race::DeadlineBeforeConnecting => "session_timed_out",
    };
    let outcome = match (race, submitted) {
        (_, false) => DisclosureOutcomeKind::NotTransmitted,
        (Race::Done(Ok(())), true) => DisclosureOutcomeKind::ExchangeCompleted,
        (_, true) => DisclosureOutcomeKind::PossiblyTransmitted,
    };
    (outcome, why)
}

/// After an audit error on an authorized request that was never submitted: if the log is still
/// usable (the append or sync failed and the log was handed back; not after a write given up
/// on, which leaves it refusing every write), records `not_transmitted` once. Its own result is
/// not used: the original error ends the session either way. Never a retry of the failed record.
/// `cancel` is Ctrl-C, or a future that never ends once Ctrl-C has been used up (the write is
/// then bounded by `AUDIT_WRITE_TIMEOUT` only).
async fn not_transmitted_if_usable(
    audit: &mut AuditLog,
    carrying: &Carrying,
    error: &AuditError,
    cancel: impl Future<Output = ()>,
) {
    if matches!(error, AuditError::Failed(_) | AuditError::SyncFailed(_)) {
        let _ = audit
            .record_disclosure_outcome(
                carrying,
                DisclosureOutcomeKind::NotTransmitted,
                "audit_record_failed",
                cancel,
            )
            .await;
    }
}

/// Progress lines for a person. Best effort: a closed or stuck output stops the display for
/// the rest of the session but never the session (the audit log is the record), and Ctrl-C
/// still wins over a blocked write.
#[derive(Default)]
struct Display {
    stopped: bool,
}

impl Display {
    /// `Err(())` only if Ctrl-C arrived while writing (it is then used up).
    async fn show(
        &mut self,
        out: &mut (dyn AsyncWrite + Unpin),
        mut cancel: Pin<&mut impl Future<Output = ()>>,
        limit: Duration,
        text: &str,
    ) -> Result<(), ()> {
        if self.stopped {
            return Ok(());
        }
        let write = async {
            hand_over(out, sanitize(text).as_bytes())
                .await
                .map_err(|_| ())?;
            out.flush().await.map_err(|_| ())
        };
        tokio::select! {
            biased;
            () = cancel.as_mut() => Err(()),
            result = timeout(limit, write) => {
                if !matches!(result, Ok(Ok(()))) {
                    self.stopped = true;
                }
                Ok(())
            }
        }
    }
}

/// A one-line description of a session whose end record was confirmed, for the command line.
pub fn describe_report(report: &AgentReport) -> String {
    match report.late_stop {
        Some(LateStop::TimedOut) => {
            "stopped: the session time limit was reached while its end was recorded (the model had finished)".to_owned()
        }
        Some(LateStop::Cancelled) => {
            "cancelled while its end was recorded (the model had finished)".to_owned()
        }
        None => describe_end(&report.end),
    }
}

/// A one-line description of how a session ended, for the command line.
pub fn describe_end(end: &AgentEnd) -> String {
    match end {
        // Mode-neutral (Slice 3A Round 1, P2-1): the dry run adds its own "nothing was
        // executed"; a workspace session reports its listing separately.
        AgentEnd::Finished { .. } => "the model finished".to_owned(),
        AgentEnd::Denied { reason } => format!("denied: {reason}"),
        AgentEnd::TurnFailed { reason } => format!("a request to the model failed: {reason}"),
        AgentEnd::ProtocolViolation { error } => {
            format!("stopped: too many rejected replies in a row (last: {error})")
        }
        AgentEnd::RequestLimit => {
            format!("stopped: the limit of {MAX_REQUESTS} requests was reached")
        }
        AgentEnd::HistoryFull => "stopped: the conversation grew past its size limit".to_owned(),
        AgentEnd::SessionTimedOut => "stopped: the session time limit was reached".to_owned(),
        AgentEnd::Cancelled => "cancelled".to_owned(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_simulated_response_says_plainly_that_nothing_was_executed() {
        for kind in ["list_files", "read_file", "write_file", "run_command"] {
            let text = simulated_response(kind);
            assert!(text.contains("NOT executed"), "{text}");
            assert!(text.contains("[SIMULATION]"));
            assert!(text.contains("Nothing was read, written or run"));
            assert!(text.contains("no result to report"));
            assert!(text.contains(&format!("\"{kind}\"")));
            // No wording that could be read as a result.
            for word in [
                "succeeded",
                "success",
                "exit code",
                "output:",
                "contents:",
                "created",
                "wrote",
            ] {
                assert!(!text.to_lowercase().contains(word), "{word} in {text}");
            }
        }
    }

    #[test]
    fn the_system_prompt_names_the_protocol_and_the_dry_run() {
        for needle in [
            "DRY RUN",
            "NO action is executed",
            "list_files",
            "read_file",
            "write_file",
            "run_command",
            "finish",
        ] {
            assert!(SYSTEM_PROMPT.contains(needle), "{needle}");
        }
        // It teaches only actions the parser accepts.
        for line in SYSTEM_PROMPT.lines().filter(|line| line.starts_with('{')) {
            assert!(parse_action(line).is_ok(), "{line}");
        }
    }

    #[test]
    fn a_correction_names_the_problem_and_repeats_the_rule() {
        let text = correction_message(&ParseError::UnknownField);
        assert!(text.starts_with("[PROTOCOL ERROR]"));
        assert!(text.contains("exactly one JSON object"));
    }

    #[test]
    fn the_default_limits_are_the_approved_ones() {
        let limits = AgentLimits::DEFAULT;
        assert_eq!(limits.max_requests, 12);
        assert_eq!(limits.max_corrections, 2);
        assert_eq!(limits.max_history_bytes, 256 * 1024);
        assert_eq!(limits.max_reply_bytes, 64 * 1024);
        assert_eq!(limits.session_timeout, Duration::from_secs(600));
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

    // ---- Slice 3A: the filesystem step, driven directly with executor seams ----

    use crate::fs_exec::{ListFailure, Listing};
    use crate::fs_policy::{AuthorizedListRoot, BindingError};
    use crate::workspace::admit_with_home;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Condvar, Mutex, OnceLock};

    /// How long a test seam or sink waits for the test before giving up (so nothing hangs).
    const SEAM_LIMIT: Duration = Duration::from_secs(10);

    /// A disposable fixture: `base/` with `home/`, `ws/` (the workspace), `assay.json` and
    /// `audit.jsonl`. On drop it removes exactly what it made, files first, then the empty
    /// folders (`remove_dir` refuses a folder that is not empty).
    struct Fixture {
        base: std::path::PathBuf,
        files: Vec<std::path::PathBuf>,
    }

    impl Fixture {
        fn new(name: &str, workspace_files: &[&str]) -> Self {
            static COUNT: AtomicUsize = AtomicUsize::new(0);
            let nanos = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos();
            let base = std::env::temp_dir().join(format!(
                "assay-unit-{name}-{}-{}-{nanos}",
                std::process::id(),
                COUNT.fetch_add(1, Ordering::SeqCst)
            ));
            std::fs::create_dir(&base).unwrap();
            std::fs::create_dir(base.join("home")).unwrap();
            std::fs::create_dir(base.join("ws")).unwrap();
            let mut files = vec![base.join("assay.json"), base.join("audit.jsonl")];
            files.extend(
                workspace_files
                    .iter()
                    .map(|file| base.join("ws").join(file)),
            );
            for file in &files {
                std::fs::write(file, b"").unwrap();
            }
            // A synthetic config naming the fixture's own audit log and no model, so that a
            // file admission can identify both (Round 1, P1).
            let config = serde_json::json!({
                "audit_log": base.join("audit.jsonl"),
                "models": {},
            });
            std::fs::write(base.join("assay.json"), config.to_string()).unwrap();
            Self { base, files }
        }

        /// The fixture's config file and audit log, loaded and opened as the program does.
        fn protected(&self) -> ProtectedResources {
            let config = Config::load(&self.base.join("assay.json")).unwrap();
            let audit = AuditLog::open(&self.base.join("audit.jsonl")).unwrap();
            ProtectedResources::of(&config, &audit).unwrap()
        }

        fn admit(&self, folder: &str) -> Workspace {
            admit_with_home(
                &self.base.join(folder),
                &self.base.join("home"),
                &self.base.join("assay.json"),
                &self.base.join("audit.jsonl"),
            )
            .unwrap()
        }

        fn extra_workspace(&self) -> Workspace {
            let other = self.base.join("ws2");
            std::fs::create_dir(&other).unwrap();
            self.admit("ws2")
        }
    }

    impl Drop for Fixture {
        fn drop(&mut self) {
            for file in &self.files {
                let _ = std::fs::remove_file(file);
            }
            for folder in ["ws2", "ws", "home", ""] {
                let _ = std::fs::remove_dir(self.base.join(folder));
            }
        }
    }

    /// An audit sink that keeps every line, fails the append numbered `fail_at` (from 0), and,
    /// if `hold_at` is set, holds that append until released (or `SEAM_LIMIT`). Round 1, P2:
    /// `stall_until` makes that append wait until a known moment (bounded by it), and
    /// `signal_at` sets `signal` once that append's line is kept. Slice 3B-2: `fail_once_at`
    /// fails only that append (by line count, as `fail_at`), once; a later append at the same
    /// count succeeds, as a disk that recovered would.
    #[derive(Clone, Default)]
    struct Kept {
        lines: Arc<Mutex<Vec<String>>>,
        fail_at: Option<usize>,
        fail_once_at: Option<usize>,
        failed_once: Arc<std::sync::atomic::AtomicBool>,
        hold_at: Option<usize>,
        held: Arc<(Mutex<bool>, Condvar)>,
        stall_until: Option<(usize, std::time::Instant)>,
        signal_at: Option<usize>,
        signal: Arc<std::sync::atomic::AtomicBool>,
        /// Slice 3C-1: fail the sync that follows the append numbered `fail_sync_at` (that line
        /// is then kept, as a real failed sync leaves it in the file).
        fail_sync_at: Option<usize>,
        /// Slice 3C-1: set once the append numbered `hold_at` has started to be held.
        holding: Arc<std::sync::atomic::AtomicBool>,
    }

    impl Kept {
        fn records(&self) -> Vec<serde_json::Value> {
            self.lines
                .lock()
                .unwrap()
                .iter()
                .map(|line| serde_json::from_str(line).unwrap())
                .collect()
        }

        fn events(&self) -> Vec<String> {
            self.records()
                .iter()
                .map(|record| record["event"].as_str().unwrap().to_owned())
                .collect()
        }

        fn release(&self) {
            let (released, signal) = &*self.held;
            *released.lock().unwrap() = true;
            signal.notify_all();
        }
    }

    impl crate::audit::AuditSink for Kept {
        fn append(&mut self, line: &[u8]) -> std::io::Result<()> {
            let index = self.lines.lock().unwrap().len();
            if self.hold_at == Some(index) {
                self.holding.store(true, Ordering::SeqCst);
                let (released, signal) = &*self.held;
                let guard = released.lock().unwrap();
                let _ = signal
                    .wait_timeout_while(guard, SEAM_LIMIT, |released| !*released)
                    .unwrap();
            }
            if let Some((at, until)) = self.stall_until
                && at == index
            {
                std::thread::sleep(until.saturating_duration_since(std::time::Instant::now()));
            }
            if self.fail_at == Some(index) {
                return Err(std::io::Error::other("disk full (simulated)"));
            }
            if self.fail_once_at == Some(index) && !self.failed_once.swap(true, Ordering::SeqCst) {
                return Err(std::io::Error::other("disk full (simulated, once)"));
            }
            let text = std::str::from_utf8(line).unwrap().trim().to_owned();
            self.lines.lock().unwrap().push(text);
            if self.signal_at == Some(index) {
                self.signal.store(true, Ordering::SeqCst);
            }
            Ok(())
        }
        fn sync(&mut self) -> std::io::Result<()> {
            let kept = self.lines.lock().unwrap().len();
            if self.fail_sync_at.is_some_and(|at| kept == at + 1) {
                return Err(std::io::Error::other("sync failed (simulated)"));
            }
            Ok(())
        }
    }

    fn unused_config() -> Config {
        Config {
            audit_log: std::path::PathBuf::from("unused.jsonl"),
            models: std::collections::BTreeMap::new(),
            source: None,
        }
    }

    fn session_for<'a>(
        config: &'a Config,
        limits: &'a AgentLimits,
        dial: &'a Dial,
        deadline: Instant,
    ) -> Session<'a> {
        Session {
            config,
            agent_id: "0123456789abcdef0123456789abcdef-0",
            model: "m",
            timeouts: &Timeouts::DEFAULT,
            dial,
            limits,
            deadline,
            grant: None,
            boundary: "",
        }
    }

    fn list_dot() -> Action {
        Action::ListFiles {
            path: ".".to_owned(),
        }
    }

    /// Runs `fs_step` once for `action` and returns its result, the output and the report.
    #[allow(clippy::too_many_arguments)]
    async fn step(
        audit: &mut AuditLog,
        fs: &mut FsRun<'_>,
        turn: u32,
        action: &Action,
        deadline: Instant,
        cancel: impl Future<Output = ()>,
    ) -> (Result<FsStep, AgentError>, String, AgentReport) {
        let (config, limits, dial) = (unused_config(), AgentLimits::DEFAULT, Dial::recorder());
        let session = session_for(&config, &limits, &dial, deadline);
        let mut out: Vec<u8> = Vec::new();
        let mut display = Display::default();
        let mut report = AgentReport::new(session.agent_id, AgentEnd::RequestLimit);
        tokio::pin!(cancel);
        let result = fs_step(
            &session,
            audit,
            fs,
            turn,
            action,
            &mut out,
            &mut display,
            &mut report,
            cancel.as_mut(),
        )
        .await;
        assert!(dial.attempts().is_empty());
        (result, String::from_utf8(out).unwrap(), report)
    }

    fn later() -> Instant {
        Instant::now() + Duration::from_secs(60)
    }

    fn log(kept: &Kept) -> AuditLog {
        AuditLog::from_sink(Box::new(kept.clone()))
    }

    fn fs_run<'w>(workspace: &'w Workspace, exec: Executor) -> FsRun<'w> {
        FsRun {
            session: FsSession::new(workspace),
            exec,
            exec_timeout: SEAM_LIMIT,
            read_exec: read_file,
            read_timeout: SEAM_LIMIT,
            write_grant: None,
        }
    }

    // Each seam has its own counter, so tests running at the same time do not share one.
    static DENY_CALLS: AtomicUsize = AtomicUsize::new(0);
    fn counted_for_denials(authorized: AuthorizedListRoot) -> Result<Listing, ListFailure> {
        DENY_CALLS.fetch_add(1, Ordering::SeqCst);
        list_root(authorized)
    }

    #[tokio::test]
    async fn a_denied_request_is_recorded_and_never_reaches_the_executor() {
        let fixture = Fixture::new("deny", &[]);
        let workspace = fixture.admit("ws");
        let kept = Kept::default();
        let mut audit = log(&kept);
        let mut fs = fs_run(&workspace, counted_for_denials);
        let actions = [
            Action::ListFiles {
                path: "./".to_owned(),
            },
            Action::ListFiles {
                path: "..".to_owned(),
            },
            Action::ListFiles {
                path: "/".to_owned(),
            },
            Action::ListFiles {
                path: "src".to_owned(),
            },
            Action::ReadFile {
                path: ".".to_owned(),
            },
            Action::WriteFile {
                path: "a".to_owned(),
                content: String::new(),
            },
            Action::RunCommand {
                argv: vec!["ls".to_owned()],
            },
        ];
        for (turn, action) in (1..).zip(&actions) {
            let (result, out, report) = step(
                &mut audit,
                &mut fs,
                turn,
                action,
                later(),
                std::future::pending(),
            )
            .await;
            let Ok(FsStep::Continue(answer)) = result else {
                panic!("{action:?}: expected a denial");
            };
            assert_eq!(answer, denied_response(action.kind()));
            assert!(out.contains("denied"), "{out}");
            assert_eq!(report.fs_outcome, None);
        }
        assert_eq!(DENY_CALLS.load(Ordering::SeqCst), 0);
        let records = kept.records();
        assert_eq!(records.len(), actions.len());
        for (record, action) in records.iter().zip(&actions) {
            assert_eq!(record["event"], "fs_decision");
            assert_eq!(record["decision"], "deny");
            assert_eq!(record["action"], action.kind());
            assert_eq!(record["resource_ino"], workspace.id().ino());
        }
        // The denials did not use the listing: "." is still allowed once.
        let (result, _, report) = step(
            &mut audit,
            &mut fs,
            8,
            &list_dot(),
            later(),
            std::future::pending(),
        )
        .await;
        assert!(matches!(result, Ok(FsStep::Continue(ref answer)) if answer == LISTED_RESPONSE));
        assert_eq!(report.fs_outcome, Some(FsOutcomeKind::Succeeded));
        assert_eq!(DENY_CALLS.load(Ordering::SeqCst), 1);
    }

    static UNCONFIRMED_CALLS: AtomicUsize = AtomicUsize::new(0);
    fn counted_for_unconfirmed(authorized: AuthorizedListRoot) -> Result<Listing, ListFailure> {
        UNCONFIRMED_CALLS.fetch_add(1, Ordering::SeqCst);
        list_root(authorized)
    }

    #[tokio::test]
    async fn an_allow_that_is_not_confirmed_lists_nothing() {
        let fixture = Fixture::new("unconfirmed", &[]);
        let workspace = fixture.admit("ws");
        // 1. The append of the allow fails.
        let failing = Kept {
            fail_at: Some(0),
            ..Kept::default()
        };
        let mut audit = log(&failing);
        let mut fs = fs_run(&workspace, counted_for_unconfirmed);
        let (result, out, _) = step(
            &mut audit,
            &mut fs,
            1,
            &list_dot(),
            later(),
            std::future::pending(),
        )
        .await;
        assert!(
            matches!(result, Err(AgentError::FsDecisionNotRecorded(_))),
            "{:?}",
            result.err()
        );
        assert!(out.is_empty());
        // 2. Ctrl-C while the allow is being written: the write is unconfirmed.
        let held = Kept {
            hold_at: Some(0),
            ..Kept::default()
        };
        let mut audit = log(&held);
        let mut fs = fs_run(&workspace, counted_for_unconfirmed);
        let (result, out, _) = step(
            &mut audit,
            &mut fs,
            1,
            &list_dot(),
            later(),
            std::future::ready(()),
        )
        .await;
        held.release();
        assert!(
            matches!(
                result,
                Err(AgentError::FsDecisionNotRecorded(AuditError::Cancelled))
            ),
            "{:?}",
            result.err()
        );
        assert!(out.is_empty());
        // In neither case did the executor run, and no outcome was written.
        assert_eq!(UNCONFIRMED_CALLS.load(Ordering::SeqCst), 0);
        assert!(!failing.events().contains(&"fs_outcome".to_owned()));
    }

    static ONCE_CALLS: AtomicUsize = AtomicUsize::new(0);
    fn counted_for_once(authorized: AuthorizedListRoot) -> Result<Listing, ListFailure> {
        ONCE_CALLS.fetch_add(1, Ordering::SeqCst);
        list_root(authorized)
    }

    #[tokio::test]
    async fn only_one_listing_is_attempted_per_session() {
        let fixture = Fixture::new("once", &["kept-name.txt"]);
        let workspace = fixture.admit("ws");
        let kept = Kept::default();
        let mut audit = log(&kept);
        let mut fs = fs_run(&workspace, counted_for_once);
        let (first, out, report) = step(
            &mut audit,
            &mut fs,
            1,
            &list_dot(),
            later(),
            std::future::pending(),
        )
        .await;
        assert!(matches!(first, Ok(FsStep::Continue(ref answer)) if answer == LISTED_RESPONSE));
        assert!(out.contains("\"kept-name.txt\""), "{out}");
        assert_eq!(report.fs_outcome, Some(FsOutcomeKind::Succeeded));
        let (second, out, _) = step(
            &mut audit,
            &mut fs,
            2,
            &list_dot(),
            later(),
            std::future::pending(),
        )
        .await;
        assert!(
            matches!(second, Ok(FsStep::Continue(ref answer)) if *answer == denied_response("list_files"))
        );
        assert!(out.contains(crate::fs_policy::DENY_ALREADY_LISTED), "{out}");
        assert_eq!(ONCE_CALLS.load(Ordering::SeqCst), 1);
        assert_eq!(kept.events(), ["fs_decision", "fs_outcome", "fs_decision"]);
        let records = kept.records();
        assert_eq!(records[0]["decision"], "allow");
        assert_eq!(records[1]["outcome"], "succeeded");
        assert_eq!(records[1]["entries"], 1);
        assert_eq!(records[2]["decision"], "deny");
        assert_eq!(records[2]["reason"], crate::fs_policy::DENY_ALREADY_LISTED);
        // The allow's ids correlate with the session, the turn and the action.
        assert_eq!(
            records[0]["request_id"],
            "0123456789abcdef0123456789abcdef-0-1"
        );
        assert_eq!(
            records[0]["action_id"],
            "0123456789abcdef0123456789abcdef-0-1:1"
        );
        assert_eq!(records[1]["action_id"], records[0]["action_id"]);
    }

    static LATE_CALLS: AtomicUsize = AtomicUsize::new(0);
    fn counted_for_late(authorized: AuthorizedListRoot) -> Result<Listing, ListFailure> {
        LATE_CALLS.fetch_add(1, Ordering::SeqCst);
        list_root(authorized)
    }

    #[tokio::test]
    async fn a_deadline_passed_before_the_commitment_point_is_not_attempted() {
        let fixture = Fixture::new("late", &[]);
        let workspace = fixture.admit("ws");
        let kept = Kept::default();
        let mut audit = log(&kept);
        let mut fs = fs_run(&workspace, counted_for_late);
        let past = Instant::now();
        let (result, out, report) = step(
            &mut audit,
            &mut fs,
            1,
            &list_dot(),
            past,
            std::future::pending(),
        )
        .await;
        assert!(matches!(
            result,
            Ok(FsStep::Ended(AgentEnd::SessionTimedOut))
        ));
        assert_eq!(LATE_CALLS.load(Ordering::SeqCst), 0);
        assert!(out.is_empty());
        assert_eq!(report.fs_outcome, Some(FsOutcomeKind::NotAttempted));
        let records = kept.records();
        assert_eq!(records[0]["decision"], "allow");
        assert_eq!(records[1]["outcome"], "not_attempted");
        assert_eq!(records[1]["reason"], "session_timed_out");
    }

    /// A seam that tells the test it has been entered, then waits (at most `SEAM_LIMIT`) until
    /// the test lets it go, and returns a failure: a listing that is under way.
    struct Hold {
        entered: Mutex<Option<tokio::sync::oneshot::Sender<()>>>,
        released: (Mutex<bool>, Condvar),
        calls: AtomicUsize,
    }

    impl Hold {
        fn new() -> Self {
            Self {
                entered: Mutex::new(None),
                released: (Mutex::new(false), Condvar::new()),
                calls: AtomicUsize::new(0),
            }
        }

        fn arm(&self) -> tokio::sync::oneshot::Receiver<()> {
            let (tell, told) = tokio::sync::oneshot::channel();
            *self.entered.lock().unwrap() = Some(tell);
            told
        }

        fn run(&self) -> Result<Listing, ListFailure> {
            self.pause();
            Err(ListFailure::Io)
        }

        /// Counts the call, tells the test, and waits (at most `SEAM_LIMIT`) to be let go.
        fn pause(&self) {
            self.calls.fetch_add(1, Ordering::SeqCst);
            if let Some(tell) = self.entered.lock().unwrap().take() {
                let _ = tell.send(());
            }
            let (released, signal) = &self.released;
            let guard = released.lock().unwrap();
            let _ = signal
                .wait_timeout_while(guard, SEAM_LIMIT, |released| !*released)
                .unwrap();
        }

        fn release(&self) {
            *self.released.0.lock().unwrap() = true;
            self.released.1.notify_all();
        }
    }

    static CANCEL_HOLD: OnceLock<Hold> = OnceLock::new();
    fn held_for_cancel(_: AuthorizedListRoot) -> Result<Listing, ListFailure> {
        CANCEL_HOLD.get_or_init(Hold::new).run()
    }

    #[tokio::test]
    async fn ctrl_c_while_the_listing_runs_abandons_it_and_shows_nothing() {
        let fixture = Fixture::new("abandon", &["never-shown.txt"]);
        let workspace = fixture.admit("ws");
        let kept = Kept::default();
        let mut audit = log(&kept);
        let mut fs = fs_run(&workspace, held_for_cancel);
        let hold = CANCEL_HOLD.get_or_init(Hold::new);
        // Ctrl-C arrives exactly when the worker has begun (after the commitment point).
        let entered = hold.arm();
        let cancel = async {
            let _ = entered.await;
        };
        let (result, out, report) =
            step(&mut audit, &mut fs, 1, &list_dot(), later(), cancel).await;
        hold.release();
        assert!(matches!(result, Ok(FsStep::Ended(AgentEnd::Cancelled))));
        assert_eq!(hold.calls.load(Ordering::SeqCst), 1);
        assert!(out.is_empty(), "{out}");
        assert_eq!(report.fs_outcome, Some(FsOutcomeKind::Abandoned));
        let records = kept.records();
        assert_eq!(records[1]["outcome"], "abandoned");
        assert_eq!(records[1]["reason"], "cancelled");
        assert_eq!(records[1]["entries"], 0);
    }

    static TIMEOUT_HOLD: OnceLock<Hold> = OnceLock::new();
    fn held_for_timeout(_: AuthorizedListRoot) -> Result<Listing, ListFailure> {
        TIMEOUT_HOLD.get_or_init(Hold::new).run()
    }

    #[tokio::test]
    async fn a_listing_past_its_wait_limit_is_abandoned_and_the_session_goes_on() {
        let fixture = Fixture::new("slow", &[]);
        let workspace = fixture.admit("ws");
        let kept = Kept::default();
        let mut audit = log(&kept);
        let mut fs = FsRun {
            exec_timeout: Duration::from_millis(100),
            ..fs_run(&workspace, held_for_timeout)
        };
        let hold = TIMEOUT_HOLD.get_or_init(Hold::new);
        let (result, out, report) = step(
            &mut audit,
            &mut fs,
            1,
            &list_dot(),
            later(),
            std::future::pending(),
        )
        .await;
        hold.release();
        assert!(
            matches!(result, Ok(FsStep::Continue(ref answer)) if answer == NO_CONFIRMED_RESULT_RESPONSE)
        );
        // Slice 3A Round 1, P2-2: only the wait is known to have ended.
        assert_eq!(
            out,
            "step 1: list_files: Assay stopped waiting (execution_timed_out); whether the listing finished is unknown, and no result is available or shown\n"
        );
        for claim in ["did not complete", "failed", "terminated", "never started"] {
            assert!(!out.contains(claim), "{claim} in {out}");
            assert!(!NO_CONFIRMED_RESULT_RESPONSE.contains(claim), "{claim}");
        }
        assert!(NO_CONFIRMED_RESULT_RESPONSE.contains("Whether it finished is unknown"));
        assert_eq!(report.fs_outcome, Some(FsOutcomeKind::Abandoned));
        assert_eq!(kept.records()[1]["reason"], "execution_timed_out");
    }

    #[tokio::test]
    async fn a_listing_whose_outcome_is_not_recorded_is_not_shown() {
        let fixture = Fixture::new("unrecorded", &["secret-name.txt"]);
        let workspace = fixture.admit("ws");
        let failing = Kept {
            fail_at: Some(1),
            ..Kept::default()
        };
        let mut audit = log(&failing);
        let mut fs = fs_run(&workspace, list_root);
        let (result, out, _) = step(
            &mut audit,
            &mut fs,
            1,
            &list_dot(),
            later(),
            std::future::pending(),
        )
        .await;
        assert!(
            matches!(result, Err(AgentError::FsOutcomeNotRecorded(_))),
            "{:?}",
            result.err()
        );
        assert!(out.is_empty(), "{out}");
        assert_eq!(failing.events(), ["fs_decision"]);
        let text = AgentError::FsOutcomeNotRecorded(AuditError::Abandoned).to_string();
        assert!(text.contains("no listing is shown"), "{text}");
    }

    /// Slice 3A Round 1, P2-3: the allow record's action name is the permit's own (there is no
    /// argument to give another), and one session state allows one listing, whatever became of
    /// it.
    #[tokio::test]
    async fn the_allow_names_the_permits_action_and_a_session_allows_one_listing() {
        let fixture = Fixture::new("label", &[]);
        let workspace = fixture.admit("ws");
        let kept = Kept::default();
        let mut audit = log(&kept);
        let at = |turn| ActionRef::new("0123456789abcdef0123456789abcdef-0", turn);
        let mut session = FsSession::new(&workspace);
        let FsDecision::Allow(permit) = decide(&mut session, &list_dot(), at(1)) else {
            panic!("the first listing is allowed")
        };
        assert_eq!(permit.kind(), "list_files");
        let receipt = audit
            .record_fs_allow(&permit, std::future::pending())
            .await
            .unwrap();
        assert_eq!(receipt.kind(), "list_files");
        let records = kept.records();
        assert_eq!(records.len(), 1);
        assert_eq!(records[0]["event"], "fs_decision");
        assert_eq!(records[0]["decision"], "allow");
        assert_eq!(records[0]["action"], "list_files");
        assert_eq!(records[0]["operation"], LIST_ROOT);
        // Every later request of the session is denied: before the first is confirmed, after it
        // is, and after its authorization is used up.
        let denied =
            |session: &mut FsSession<'_>, turn| match decide(session, &list_dot(), at(turn)) {
                FsDecision::Deny { operation, reason } => {
                    assert_eq!(
                        (operation, reason),
                        (LIST_ROOT, crate::fs_policy::DENY_ALREADY_LISTED)
                    );
                }
                other => panic!("turn {turn}: {other:?}"),
            };
        denied(&mut session, 2);
        let authorized = permit.confirm(receipt, &workspace).unwrap();
        denied(&mut session, 3);
        drop(authorized);
        denied(&mut session, 4);
    }

    #[tokio::test]
    async fn a_receipt_authorizes_only_its_own_action_and_directory() {
        let fixture = Fixture::new("binding", &[]);
        let first = fixture.admit("ws");
        let second = fixture.extra_workspace();
        let kept = Kept::default();
        let mut audit = log(&kept);
        let at = |turn| ActionRef::new("0123456789abcdef0123456789abcdef-0", turn);
        let permit = |workspace: &Workspace, turn| match decide(
            &mut FsSession::new(workspace),
            &list_dot(),
            at(turn),
        ) {
            FsDecision::Allow(permit) => permit,
            other => panic!("{other:?}"),
        };
        // A receipt for another action (turn 2) does not authorize turn 1.
        let other_action = audit
            .record_fs_allow(&permit(&first, 2), std::future::pending())
            .await
            .unwrap();
        assert_eq!(
            permit(&first, 1).confirm(other_action, &first).err(),
            Some(BindingError::Action)
        );
        // A receipt for the same action on another directory does not authorize this one.
        let other_directory = audit
            .record_fs_allow(&permit(&second, 1), std::future::pending())
            .await
            .unwrap();
        assert_eq!(
            permit(&first, 1).confirm(other_directory, &first).err(),
            Some(BindingError::Resource)
        );
        // The right receipt with the wrong workspace is refused too.
        let own = audit
            .record_fs_allow(&permit(&first, 1), std::future::pending())
            .await
            .unwrap();
        assert_eq!(
            permit(&first, 1).confirm(own, &second).err(),
            Some(BindingError::Resource)
        );
        // Only the matching triple makes an authorization.
        let own = audit
            .record_fs_allow(&permit(&first, 1), std::future::pending())
            .await
            .unwrap();
        let authorized = permit(&first, 1).confirm(own, &first).unwrap();
        assert_eq!(authorized.resource(), first.id());
        assert_eq!(authorized.action(), &at(1));
        assert_eq!(
            authorized.receipt().operation(),
            crate::fs_policy::LIST_ROOT
        );
    }

    #[tokio::test]
    async fn a_grant_that_cannot_be_recorded_stops_before_any_request() {
        let fixture = Fixture::new("grant", &[]);
        let workspace = fixture.admit("ws");
        let failing = Kept {
            fail_at: Some(0),
            ..Kept::default()
        };
        let mut audit = log(&failing);
        let (_, _, config) = counted_log_and_config();
        let dial = Dial::recorder();
        let result = run_session(
            new_id,
            Some(fs_run(&workspace, list_root)),
            None,
            &config,
            &mut audit,
            "local",
            "list the files",
            &Timeouts::DEFAULT,
            &dial,
            &AgentLimits::DEFAULT,
            &mut tokio::io::sink(),
            std::future::pending(),
        )
        .await;
        assert!(
            matches!(result, Err(AgentError::GrantNotRecorded(_))),
            "{result:?}"
        );
        assert!(dial.attempts().is_empty());
        assert!(failing.records().is_empty());
    }

    #[test]
    fn the_model_facing_answers_carry_no_workspace_data() {
        for text in [
            LISTED_RESPONSE,
            NOT_COMPLETED_RESPONSE,
            NO_CONFIRMED_RESULT_RESPONSE,
            &denied_response("read_file"),
        ] {
            assert!(text.len() < 400, "{text}");
            for word in ["entries", "entry", "/", "file name", "error"] {
                assert!(!text.contains(word), "{word} in {text}");
            }
        }
        assert!(LISTED_RESPONSE.contains("NOT DISCLOSED"));
        assert!(WORKSPACE_SYSTEM_PROMPT.contains("NOT sent to you"));
        for line in WORKSPACE_SYSTEM_PROMPT
            .lines()
            .filter(|line| line.starts_with('{'))
        {
            assert!(parse_action(line).is_ok(), "{line}");
        }
    }

    // ---- Slice 3B-1: reading the admitted file, driven directly with executor seams ----

    use crate::fs_exec::{FileText, ReadFailure};
    use crate::fs_policy::{AuthorizedReadFile, DENY_ALREADY_READ, DENY_LIST, DENY_READ_PATH};
    use crate::workspace::{AdmittedFile, GrantedPath};

    /// A random marker from the operating system (not from Assay's own id code).
    fn canary(label: &str) -> String {
        use std::io::Read;
        let mut bytes = [0_u8; 8];
        std::fs::File::open("/dev/urandom")
            .unwrap()
            .read_exact(&mut bytes)
            .unwrap();
        let hex: String = bytes.iter().map(|b| format!("{b:02x}")).collect();
        format!("{label}-CANARY-{hex}")
    }

    impl Fixture {
        /// Writes `text` into the workspace file `name` (made by `Fixture::new`).
        fn write(&self, name: &str, text: &[u8]) {
            std::fs::write(self.base.join("ws").join(name), text).unwrap();
        }

        fn admit_file(&self, workspace: &Workspace, name: &str) -> AdmittedFile {
            workspace
                .admit_file(&GrantedPath::parse(name).unwrap(), &self.protected())
                .unwrap()
        }
    }

    fn read_run<'w>(
        workspace: &'w Workspace,
        list_root: bool,
        file: &'w AdmittedFile,
        read_exec: crate::fs_exec::ReadExecutor,
    ) -> FsRun<'w> {
        FsRun {
            session: FsSession::with_grants(workspace, list_root, Some(file)),
            exec: list_root_seam_unused,
            exec_timeout: SEAM_LIMIT,
            read_exec,
            read_timeout: SEAM_LIMIT,
            write_grant: None,
        }
    }

    fn list_root_seam_unused(authorized: AuthorizedListRoot) -> Result<Listing, ListFailure> {
        list_root(authorized)
    }

    fn read(path: &str) -> Action {
        Action::ReadFile {
            path: path.to_owned(),
        }
    }

    static EXACT_CALLS: AtomicUsize = AtomicUsize::new(0);
    fn counted_for_exact(authorized: AuthorizedReadFile) -> Result<FileText, ReadFailure> {
        EXACT_CALLS.fetch_add(1, Ordering::SeqCst);
        read_file(authorized)
    }

    #[tokio::test]
    async fn only_the_exact_path_is_read_once_and_the_listing_keeps_its_own_allowance() {
        let fixture = Fixture::new("read-exact", &["notes.txt", "other.txt"]);
        let secret = canary("exact");
        let other = canary("other");
        fixture.write("notes.txt", format!("{secret}\nsecond line\n").as_bytes());
        fixture.write("other.txt", other.as_bytes());
        let workspace = fixture.admit("ws");
        let file = fixture.admit_file(&workspace, "notes.txt");
        let kept = Kept::default();
        let mut audit = log(&kept);
        let mut fs = read_run(&workspace, true, &file, counted_for_exact);
        let mut turn = 0;
        let mut next = |action: Action| {
            turn += 1;
            (turn, action)
        };
        // Wrong paths: denied, recorded, nothing read, nothing used up.
        for path in [
            "./notes.txt",
            "notes.txt/",
            "NOTES.txt",
            "../ws/notes.txt",
            "other.txt",
            "/notes.txt",
            "notes.txt ",
        ] {
            let (turn, action) = next(read(path));
            let (result, out, report) = step(
                &mut audit,
                &mut fs,
                turn,
                &action,
                later(),
                std::future::pending(),
            )
            .await;
            assert!(
                matches!(result, Ok(FsStep::Continue(ref a)) if *a == denied_response("read_file")),
                "{path}"
            );
            assert!(out.contains(DENY_READ_PATH), "{out}");
            assert_eq!(report.read_outcome, None);
        }
        assert_eq!(EXACT_CALLS.load(Ordering::SeqCst), 0);
        // The exact path: read once, shown with the prefix, answered without any of it.
        let (turn_ok, action) = next(read("notes.txt"));
        let (result, out, report) = step(
            &mut audit,
            &mut fs,
            turn_ok,
            &action,
            later(),
            std::future::pending(),
        )
        .await;
        assert!(matches!(result, Ok(FsStep::Continue(ref a)) if a == READ_RESPONSE));
        assert!(
            out.contains(&format!("  | {secret}\n  | second line\n")),
            "{out}"
        );
        assert!(!out.contains(&other));
        assert_eq!(report.read_outcome, Some(FsOutcomeKind::Succeeded));
        assert_eq!(report.read_reason, None);
        assert_eq!(EXACT_CALLS.load(Ordering::SeqCst), 1);
        // A second read of the same file: denied.
        let (turn, action) = next(read("notes.txt"));
        let (result, out, _) = step(
            &mut audit,
            &mut fs,
            turn,
            &action,
            later(),
            std::future::pending(),
        )
        .await;
        assert!(
            matches!(result, Ok(FsStep::Continue(ref a)) if *a == denied_response("read_file"))
        );
        assert!(out.contains(DENY_ALREADY_READ), "{out}");
        assert_eq!(EXACT_CALLS.load(Ordering::SeqCst), 1);
        // The listing has its own one attempt.
        let (turn, action) = next(list_dot());
        let (result, _, report) = step(
            &mut audit,
            &mut fs,
            turn,
            &action,
            later(),
            std::future::pending(),
        )
        .await;
        assert!(matches!(result, Ok(FsStep::Continue(ref a)) if a == LISTED_RESPONSE));
        assert_eq!(report.fs_outcome, Some(FsOutcomeKind::Succeeded));

        let records = kept.records();
        let text = kept.lines.lock().unwrap().join("\n");
        assert!(!text.contains(&secret) && !text.contains(&other));
        assert!(!text.contains("notes.txt"), "{text}");
        let denials = &records[..7];
        for record in denials {
            assert_eq!(record["decision"], "deny");
            assert_eq!(record["operation"], "read_file");
            assert_eq!(record["reason"], DENY_READ_PATH);
            assert!(record.get("file_ino").is_none(), "{record}");
        }
        let allow = &records[7];
        assert_eq!(allow["decision"], "allow");
        assert_eq!(allow["action"], "read_file");
        assert_eq!(allow["operation"], "read_file");
        assert_eq!(allow["reason"], "operator grant: read the named file once");
        assert_eq!(allow["file_ino"], file.id().ino());
        assert_eq!(allow["file_dev"], file.id().dev());
        assert_eq!(allow["resource_ino"], workspace.id().ino());
        let outcome = &records[8];
        assert_eq!(outcome["event"], "fs_outcome");
        assert_eq!(outcome["operation"], "read_file");
        assert_eq!(outcome["outcome"], "succeeded");
        assert_eq!(
            outcome["content_bytes"],
            secret.len() + "\nsecond line\n".len()
        );
        assert!(outcome.get("entries").is_none(), "{outcome}");
        assert_eq!(outcome["action_id"], allow["action_id"]);
        assert_eq!(records[9]["reason"], DENY_ALREADY_READ);
        // The listing's records keep their shape: no read fields.
        assert_eq!(records[10]["operation"], "list_root");
        assert!(records[10].get("file_ino").is_none());
        assert!(records[11].get("content_bytes").is_none());
        assert!(records[11].get("entries").is_some());
    }

    #[tokio::test]
    async fn each_operation_needs_its_own_grant() {
        let fixture = Fixture::new("read-grants", &["notes.txt"]);
        fixture.write("notes.txt", b"text");
        let workspace = fixture.admit("ws");
        let file = fixture.admit_file(&workspace, "notes.txt");
        // Read only: the listing is denied, as "none".
        let kept = Kept::default();
        let mut audit = log(&kept);
        let mut fs = read_run(&workspace, false, &file, read_file);
        let (result, out, report) = step(
            &mut audit,
            &mut fs,
            1,
            &list_dot(),
            later(),
            std::future::pending(),
        )
        .await;
        assert!(
            matches!(result, Ok(FsStep::Continue(ref a)) if *a == denied_response("list_files"))
        );
        assert!(out.contains(DENY_LIST), "{out}");
        assert_eq!(report.fs_outcome, None);
        let record = &kept.records()[0];
        assert_eq!(
            (record["operation"].as_str(), record["reason"].as_str()),
            (Some("none"), Some(DENY_LIST))
        );
        // List only (Slice 3A): reading is denied exactly as before.
        let kept = Kept::default();
        let mut audit = log(&kept);
        let mut fs = fs_run(&workspace, list_root);
        let (result, _, _) = step(
            &mut audit,
            &mut fs,
            1,
            &read("notes.txt"),
            later(),
            std::future::pending(),
        )
        .await;
        assert!(
            matches!(result, Ok(FsStep::Continue(ref a)) if *a == denied_response("read_file"))
        );
        let record = &kept.records()[0];
        assert_eq!(record["operation"], "none");
        assert_eq!(record["reason"], crate::fs_policy::DENY_READ);
    }

    static UNCONFIRMED_READS: AtomicUsize = AtomicUsize::new(0);
    fn counted_unconfirmed_read(authorized: AuthorizedReadFile) -> Result<FileText, ReadFailure> {
        UNCONFIRMED_READS.fetch_add(1, Ordering::SeqCst);
        read_file(authorized)
    }

    #[tokio::test]
    async fn a_read_allow_that_is_not_confirmed_reads_nothing() {
        let fixture = Fixture::new("read-unconfirmed", &["notes.txt"]);
        let secret = canary("unconfirmed");
        fixture.write("notes.txt", secret.as_bytes());
        let workspace = fixture.admit("ws");
        let file = fixture.admit_file(&workspace, "notes.txt");
        // 1. The append of the allow fails.
        let failing = Kept {
            fail_at: Some(0),
            ..Kept::default()
        };
        let mut audit = log(&failing);
        let mut fs = read_run(&workspace, false, &file, counted_unconfirmed_read);
        let (result, out, _) = step(
            &mut audit,
            &mut fs,
            1,
            &read("notes.txt"),
            later(),
            std::future::pending(),
        )
        .await;
        assert!(
            matches!(result, Err(AgentError::ReadDecisionNotRecorded(_))),
            "{:?}",
            result.err()
        );
        assert!(out.is_empty());
        // Round 1, P3: the operator is told the contents were not read, not that nothing was
        // listed, and that admission had opened the file.
        let text = AgentError::ReadDecisionNotRecorded(AuditError::Abandoned).to_string();
        assert!(text.contains("contents were not read"), "{text}");
        assert!(
            text.contains("opened and its metadata checked at admission"),
            "{text}"
        );
        assert!(!text.contains("listed"), "{text}");
        // 2. Ctrl-C while the allow is being written.
        let held = Kept {
            hold_at: Some(0),
            ..Kept::default()
        };
        let mut audit = log(&held);
        let mut fs = read_run(&workspace, false, &file, counted_unconfirmed_read);
        let (result, out, _) = step(
            &mut audit,
            &mut fs,
            1,
            &read("notes.txt"),
            later(),
            std::future::ready(()),
        )
        .await;
        held.release();
        assert!(matches!(
            result,
            Err(AgentError::ReadDecisionNotRecorded(AuditError::Cancelled))
        ));
        assert!(out.is_empty());
        assert_eq!(UNCONFIRMED_READS.load(Ordering::SeqCst), 0);
        assert!(failing.records().is_empty());
    }

    static ORDER_READS: AtomicUsize = AtomicUsize::new(0);
    fn counted_order_read(authorized: AuthorizedReadFile) -> Result<FileText, ReadFailure> {
        ORDER_READS.fetch_add(1, Ordering::SeqCst);
        read_file(authorized)
    }

    #[tokio::test]
    async fn the_reader_is_not_called_while_the_allow_is_still_being_written() {
        let fixture = Fixture::new("read-order", &["notes.txt"]);
        fixture.write("notes.txt", b"ordered");
        let workspace = fixture.admit("ws");
        let file = fixture.admit_file(&workspace, "notes.txt");
        let held = Kept {
            hold_at: Some(0),
            ..Kept::default()
        };
        let mut audit = log(&held);
        let mut fs = read_run(&workspace, false, &file, counted_order_read);
        // While the allow's append is held, the reader has not been called; once it is let go
        // and confirmed, the reader is called once.
        let check = async {
            tokio::time::sleep(Duration::from_millis(200)).await;
            let before = ORDER_READS.load(Ordering::SeqCst);
            held.release();
            before
        };
        let action = read("notes.txt");
        let ((result, out, report), before) = tokio::join!(
            step(
                &mut audit,
                &mut fs,
                1,
                &action,
                later(),
                std::future::pending()
            ),
            check
        );
        assert_eq!(before, 0);
        assert!(matches!(result, Ok(FsStep::Continue(ref a)) if a == READ_RESPONSE));
        assert!(out.contains("  | ordered\n"), "{out}");
        assert_eq!(report.read_outcome, Some(FsOutcomeKind::Succeeded));
        assert_eq!(ORDER_READS.load(Ordering::SeqCst), 1);
        assert_eq!(held.events(), ["fs_decision", "fs_outcome"]);
    }

    #[tokio::test]
    async fn a_read_whose_outcome_is_not_recorded_shows_none_of_its_text() {
        let fixture = Fixture::new("read-unrecorded", &["notes.txt"]);
        let secret = canary("unrecorded");
        fixture.write("notes.txt", secret.as_bytes());
        let workspace = fixture.admit("ws");
        let file = fixture.admit_file(&workspace, "notes.txt");
        let failing = Kept {
            fail_at: Some(1),
            ..Kept::default()
        };
        let mut audit = log(&failing);
        let mut fs = read_run(&workspace, false, &file, read_file);
        let (result, out, _) = step(
            &mut audit,
            &mut fs,
            1,
            &read("notes.txt"),
            later(),
            std::future::pending(),
        )
        .await;
        assert!(
            matches!(result, Err(AgentError::ReadOutcomeNotRecorded(_))),
            "{:?}",
            result.err()
        );
        assert!(out.is_empty(), "{out}");
        assert_eq!(failing.events(), ["fs_decision"]);
        let text = AgentError::ReadOutcomeNotRecorded(AuditError::Abandoned).to_string();
        assert!(text.contains("none of its text is shown"), "{text}");
        assert!(!text.contains(&secret));
    }

    static LATE_READS: AtomicUsize = AtomicUsize::new(0);
    fn counted_late_read(authorized: AuthorizedReadFile) -> Result<FileText, ReadFailure> {
        LATE_READS.fetch_add(1, Ordering::SeqCst);
        read_file(authorized)
    }

    #[tokio::test]
    async fn a_deadline_passed_before_the_read_commitment_point_is_not_attempted() {
        let fixture = Fixture::new("read-late", &["notes.txt"]);
        fixture.write("notes.txt", b"late");
        let workspace = fixture.admit("ws");
        let file = fixture.admit_file(&workspace, "notes.txt");
        let kept = Kept::default();
        let mut audit = log(&kept);
        let mut fs = read_run(&workspace, false, &file, counted_late_read);
        let (result, out, report) = step(
            &mut audit,
            &mut fs,
            1,
            &read("notes.txt"),
            Instant::now(),
            std::future::pending(),
        )
        .await;
        assert!(matches!(
            result,
            Ok(FsStep::Ended(AgentEnd::SessionTimedOut))
        ));
        assert_eq!(LATE_READS.load(Ordering::SeqCst), 0);
        assert!(out.is_empty());
        assert_eq!(report.read_outcome, Some(FsOutcomeKind::NotAttempted));
        let records = kept.records();
        assert_eq!(records[1]["outcome"], "not_attempted");
        assert_eq!(records[1]["reason"], "session_timed_out");
        assert_eq!(records[1]["content_bytes"], 0);
    }

    static READ_CANCEL_HOLD: OnceLock<Hold> = OnceLock::new();
    fn held_read_for_cancel(_: AuthorizedReadFile) -> Result<FileText, ReadFailure> {
        READ_CANCEL_HOLD.get_or_init(Hold::new).pause();
        Err(ReadFailure::Io)
    }

    #[tokio::test]
    async fn ctrl_c_while_the_read_runs_abandons_it_and_shows_nothing() {
        let fixture = Fixture::new("read-abandon", &["notes.txt"]);
        let secret = canary("abandon");
        fixture.write("notes.txt", secret.as_bytes());
        let workspace = fixture.admit("ws");
        let file = fixture.admit_file(&workspace, "notes.txt");
        let kept = Kept::default();
        let mut audit = log(&kept);
        let mut fs = read_run(&workspace, false, &file, held_read_for_cancel);
        let hold = READ_CANCEL_HOLD.get_or_init(Hold::new);
        let entered = hold.arm();
        let cancel = async {
            let _ = entered.await;
        };
        let (result, out, report) =
            step(&mut audit, &mut fs, 1, &read("notes.txt"), later(), cancel).await;
        hold.release();
        assert!(matches!(result, Ok(FsStep::Ended(AgentEnd::Cancelled))));
        assert_eq!(hold.calls.load(Ordering::SeqCst), 1);
        assert!(out.is_empty(), "{out}");
        assert_eq!(report.read_outcome, Some(FsOutcomeKind::Abandoned));
        let records = kept.records();
        assert_eq!(records[1]["outcome"], "abandoned");
        assert_eq!(records[1]["reason"], "cancelled");
    }

    static READ_TIMEOUT_HOLD: OnceLock<Hold> = OnceLock::new();
    fn held_read_for_timeout(_: AuthorizedReadFile) -> Result<FileText, ReadFailure> {
        READ_TIMEOUT_HOLD.get_or_init(Hold::new).pause();
        Err(ReadFailure::Io)
    }

    #[tokio::test]
    async fn a_read_past_its_wait_limit_is_abandoned_and_the_session_goes_on() {
        let fixture = Fixture::new("read-slow", &["notes.txt"]);
        fixture.write("notes.txt", b"slow");
        let workspace = fixture.admit("ws");
        let file = fixture.admit_file(&workspace, "notes.txt");
        let kept = Kept::default();
        let mut audit = log(&kept);
        let mut fs = FsRun {
            read_timeout: Duration::from_millis(100),
            ..read_run(&workspace, false, &file, held_read_for_timeout)
        };
        let hold = READ_TIMEOUT_HOLD.get_or_init(Hold::new);
        let (result, out, report) = step(
            &mut audit,
            &mut fs,
            1,
            &read("notes.txt"),
            later(),
            std::future::pending(),
        )
        .await;
        hold.release();
        assert!(
            matches!(result, Ok(FsStep::Continue(ref a)) if a == READ_NO_CONFIRMED_RESULT_RESPONSE)
        );
        assert_eq!(
            out,
            "step 1: read_file: Assay stopped waiting (execution_timed_out); whether the read finished is unknown, and no text is available or shown\n"
        );
        for claim in ["did not complete", "failed", "terminated", "never started"] {
            assert!(
                !READ_NO_CONFIRMED_RESULT_RESPONSE.contains(claim),
                "{claim}"
            );
        }
        assert_eq!(report.read_outcome, Some(FsOutcomeKind::Abandoned));
        assert_eq!(report.read_reason, Some("execution_timed_out"));
        assert_eq!(kept.records()[1]["reason"], "execution_timed_out");
    }

    #[tokio::test]
    async fn a_read_receipt_authorizes_only_its_own_action_workspace_file_and_path() {
        let mut fixture = Fixture::new("read-binding", &["notes.txt", "other.txt"]);
        fixture.write("notes.txt", b"bound");
        fixture.write("other.txt", b"other");
        let workspace = fixture.admit("ws");
        let second = fixture.extra_workspace();
        let file = fixture.admit_file(&workspace, "notes.txt");
        let other_file = fixture.admit_file(&workspace, "other.txt");
        let kept = Kept::default();
        let mut audit = log(&kept);
        let at = |turn| ActionRef::new("0123456789abcdef0123456789abcdef-0", turn);
        let permit = |file: &AdmittedFile, path: &str, turn| match decide(
            &mut FsSession::with_grants(&workspace, false, Some(file)),
            &read(path),
            at(turn),
        ) {
            FsDecision::AllowRead(permit) => permit,
            other => panic!("{other:?}"),
        };
        // A receipt for another action does not authorize this one.
        let other_action = audit
            .record_fs_allow_read(&permit(&file, "notes.txt", 2), std::future::pending())
            .await
            .unwrap();
        assert_eq!(
            permit(&file, "notes.txt", 1)
                .confirm(other_action, &workspace, &file)
                .err(),
            Some(BindingError::Action)
        );
        // A receipt for another file does not authorize this one, and a permit cannot be used
        // with another admitted file.
        let other = audit
            .record_fs_allow_read(&permit(&other_file, "other.txt", 1), std::future::pending())
            .await
            .unwrap();
        assert_eq!(
            permit(&file, "notes.txt", 1)
                .confirm(other, &workspace, &file)
                .err(),
            Some(BindingError::File)
        );
        let own = audit
            .record_fs_allow_read(&permit(&file, "notes.txt", 1), std::future::pending())
            .await
            .unwrap();
        assert_eq!(
            permit(&file, "notes.txt", 1)
                .confirm(own, &workspace, &other_file)
                .err(),
            Some(BindingError::File)
        );
        // The right receipt with another workspace is refused.
        let own = audit
            .record_fs_allow_read(&permit(&file, "notes.txt", 1), std::future::pending())
            .await
            .unwrap();
        assert_eq!(
            permit(&file, "notes.txt", 1)
                .confirm(own, &second, &file)
                .err(),
            Some(BindingError::Resource)
        );
        // Round 1 evidence note: the same file (same device and inode, same workspace) admitted
        // again under another path is refused by the path check alone. The file is renamed and
        // admitted a second time, so the two admissions differ only in their path.
        let renamed_path = fixture.base.join("ws").join("renamed.txt");
        std::fs::rename(fixture.base.join("ws").join("notes.txt"), &renamed_path).unwrap();
        // Round 2, P3: the file now lives under its new name, so the fixture must remove that
        // name, or `ws` (and the fixture folder) is left behind.
        fixture.files.push(renamed_path);
        let renamed = fixture.admit_file(&workspace, "renamed.txt");
        assert_eq!(renamed.id(), file.id());
        let own = audit
            .record_fs_allow_read(&permit(&file, "notes.txt", 1), std::future::pending())
            .await
            .unwrap();
        assert_eq!(
            permit(&file, "notes.txt", 1)
                .confirm(own, &workspace, &renamed)
                .err(),
            Some(BindingError::Path)
        );
        // Only the matching set makes an authorization, and it carries its own proof.
        let own = audit
            .record_fs_allow_read(&permit(&file, "notes.txt", 1), std::future::pending())
            .await
            .unwrap();
        let authorized = permit(&file, "notes.txt", 1)
            .confirm(own, &workspace, &file)
            .unwrap();
        assert_eq!(authorized.action(), &at(1));
        assert_eq!(
            authorized.receipt().operation(),
            crate::fs_policy::READ_FILE
        );
        assert_eq!(authorized.receipt().file(), file.id());
        assert_eq!(authorized.file_id(), file.id());
        // Every allow record names the read and the permit's own file.
        for record in kept.records() {
            assert_eq!(record["action"], "read_file");
            assert_eq!(record["operation"], "read_file");
        }
    }

    #[tokio::test]
    async fn the_read_grant_is_recorded_before_any_request_or_nothing_happens() {
        let fixture = Fixture::new("read-grant", &["notes.txt"]);
        fixture.write("notes.txt", b"granted");
        let workspace = fixture.admit("ws");
        let file = fixture.admit_file(&workspace, "notes.txt");
        let (_, _, config) = counted_log_and_config();
        // Both grants recorded, list first, then the read (with the file's identity, no path).
        for (fail_at, expected) in [(Some(0), 0), (Some(1), 1)] {
            let failing = Kept {
                fail_at,
                ..Kept::default()
            };
            let mut audit = log(&failing);
            let dial = Dial::recorder();
            let result = run_session(
                new_id,
                Some(read_run(&workspace, true, &file, read_file)),
                None,
                &config,
                &mut audit,
                "local",
                "read the notes",
                &Timeouts::DEFAULT,
                &dial,
                &AgentLimits::DEFAULT,
                &mut tokio::io::sink(),
                std::future::pending(),
            )
            .await;
            assert!(
                matches!(result, Err(AgentError::GrantNotRecorded(_))),
                "{result:?}"
            );
            assert!(dial.attempts().is_empty());
            let records = failing.records();
            assert_eq!(records.len(), expected);
            if let Some(list) = records.first() {
                assert_eq!(list["capability"], "list_root");
                assert!(list.get("file_ino").is_none());
            }
        }
    }

    #[tokio::test]
    async fn a_file_from_another_workspace_is_refused_before_anything() {
        let fixture = Fixture::new("read-mismatch", &["notes.txt"]);
        fixture.write("notes.txt", b"elsewhere");
        let workspace = fixture.admit("ws");
        let second = fixture.extra_workspace();
        let file = fixture.admit_file(&workspace, "notes.txt");
        let (mut audit, appends, config) = counted_log_and_config();
        let dial = Dial::recorder();
        let result = run_agent_with_read(
            &config,
            &mut audit,
            "local",
            "read",
            &Timeouts::DEFAULT,
            &dial,
            &AgentLimits::DEFAULT,
            &second,
            false,
            &file,
            &mut tokio::io::sink(),
            std::future::pending(),
        )
        .await;
        assert!(
            matches!(result, Err(AgentError::FileNotInWorkspace)),
            "{result:?}"
        );
        assert_eq!(appends.load(Ordering::Relaxed), 0);
        assert!(dial.attempts().is_empty());
    }

    /// A Ctrl-C that has come once `flag` is set. It never registers a waker, so it is looked
    /// at only when something else polls the step: here, never between the outcome append and
    /// the confirmation of that write (the audit wait is biased toward the finished write), so
    /// the first look that sees it is the one after the outcome is confirmed.
    struct CtrlCAfter(Arc<std::sync::atomic::AtomicBool>);

    impl Future for CtrlCAfter {
        type Output = ();
        fn poll(self: Pin<&mut Self>, _: &mut Context<'_>) -> std::task::Poll<()> {
            if self.0.load(Ordering::SeqCst) {
                std::task::Poll::Ready(())
            } else {
                std::task::Poll::Pending
            }
        }
    }

    /// The release boundary (Round 1, P2), for one operation: the outcome append (record 1) is
    /// either stalled until just past the session deadline, or followed by Ctrl-C. Returns the
    /// step's result, output, report and kept records.
    async fn released_late(
        fs: &mut FsRun<'_>,
        action: &Action,
        by_deadline: bool,
    ) -> (Result<FsStep, AgentError>, String, AgentReport, Kept) {
        let deadline = Instant::now() + Duration::from_secs(1);
        let kept = if by_deadline {
            Kept {
                stall_until: Some((1, deadline.into_std() + Duration::from_millis(20))),
                ..Kept::default()
            }
        } else {
            Kept {
                signal_at: Some(1),
                ..Kept::default()
            }
        };
        let mut audit = log(&kept);
        let cancel = CtrlCAfter(Arc::clone(&kept.signal));
        let (result, out, report) = step(&mut audit, fs, 1, action, deadline, cancel).await;
        (result, out, report, kept)
    }

    #[tokio::test]
    async fn a_read_is_not_shown_when_the_session_stops_while_its_outcome_is_recorded() {
        for by_deadline in [true, false] {
            let fixture = Fixture::new("read-release", &["notes.txt"]);
            let secret = canary("release");
            fixture.write("notes.txt", secret.as_bytes());
            let workspace = fixture.admit("ws");
            let file = fixture.admit_file(&workspace, "notes.txt");
            let mut fs = read_run(&workspace, false, &file, read_file);
            let (result, out, report, kept) =
                released_late(&mut fs, &read("notes.txt"), by_deadline).await;
            let expected = if by_deadline {
                AgentEnd::SessionTimedOut
            } else {
                AgentEnd::Cancelled
            };
            assert!(
                matches!(&result, Ok(FsStep::Ended(end)) if *end == expected),
                "{by_deadline}: {:?}",
                result.as_ref().err()
            );
            // Read, recorded as succeeded, and withheld: not one byte shown.
            assert!(out.is_empty(), "{out}");
            assert_eq!(report.read_outcome, Some(FsOutcomeKind::Succeeded));
            assert_eq!(report.read_reason, None);
            assert!(report.read_withheld);
            let records = kept.records();
            assert_eq!(kept.events(), ["fs_decision", "fs_outcome"]);
            assert_eq!(records[1]["outcome"], "succeeded");
            assert_eq!(records[1]["content_bytes"], secret.len());
        }
    }

    #[tokio::test]
    async fn a_listing_is_not_shown_when_the_session_stops_while_its_outcome_is_recorded() {
        for by_deadline in [true, false] {
            let fixture = Fixture::new("list-release", &["never-shown.txt"]);
            let workspace = fixture.admit("ws");
            let mut fs = fs_run(&workspace, list_root);
            let (result, out, report, kept) =
                released_late(&mut fs, &list_dot(), by_deadline).await;
            let expected = if by_deadline {
                AgentEnd::SessionTimedOut
            } else {
                AgentEnd::Cancelled
            };
            assert!(
                matches!(&result, Ok(FsStep::Ended(end)) if *end == expected),
                "{by_deadline}: {:?}",
                result.as_ref().err()
            );
            assert!(out.is_empty(), "{out}");
            assert_eq!(report.fs_outcome, Some(FsOutcomeKind::Succeeded));
            assert!(report.listing_withheld);
            assert_eq!(kept.events(), ["fs_decision", "fs_outcome"]);
            assert_eq!(kept.records()[1]["outcome"], "succeeded");
        }
    }

    #[test]
    fn the_read_answers_and_prompts_carry_no_file_data() {
        for text in [
            READ_RESPONSE,
            READ_NOT_COMPLETED_RESPONSE,
            READ_NO_CONFIRMED_RESULT_RESPONSE,
        ] {
            assert!(text.len() < 400, "{text}");
            assert!(text.contains("\"read_file\""));
            for word in ["bytes", "/", "file name", "error", "path"] {
                assert!(!text.contains(word), "{word} in {text}");
            }
        }
        assert!(READ_RESPONSE.contains("NOT DISCLOSED"));
        for prompt in [READ_SYSTEM_PROMPT, LIST_AND_READ_SYSTEM_PROMPT] {
            assert!(prompt.contains("NOT sent to you"), "{prompt}");
            for line in prompt.lines().filter(|line| line.starts_with('{')) {
                assert!(parse_action(line).is_ok(), "{line}");
            }
        }
        assert_eq!(
            workspace_prompt(true, false, false),
            WORKSPACE_SYSTEM_PROMPT
        );
        assert_eq!(workspace_prompt(false, true, false), READ_SYSTEM_PROMPT);
        assert_eq!(
            workspace_prompt(true, true, false),
            LIST_AND_READ_SYSTEM_PROMPT
        );
        assert_eq!(
            workspace_prompt(false, true, true),
            READ_DISCLOSE_SYSTEM_PROMPT
        );
        assert_eq!(
            workspace_prompt(true, true, true),
            LIST_AND_READ_DISCLOSE_SYSTEM_PROMPT
        );
    }

    #[tokio::test]
    async fn no_agent_id_refuses_before_any_record_or_dial() {
        for make_id in [exhausted as fn() -> Result<String, IdError>, unreadable] {
            let (mut audit, appends, config) = counted_log_and_config();
            let dial = Dial::recorder();
            let result = run_agent_identified(
                make_id,
                &config,
                &mut audit,
                "local",
                "list the files",
                &Timeouts::DEFAULT,
                &dial,
                &AgentLimits::DEFAULT,
                &mut tokio::io::sink(),
                std::future::pending(),
            )
            .await;
            assert!(
                matches!(result, Err(AgentError::IdUnavailable(_))),
                "{result:?}"
            );
            assert_eq!(appends.load(std::sync::atomic::Ordering::Relaxed), 0);
            assert!(dial.attempts().is_empty(), "{:?}", dial.attempts());
        }
    }

    // -----------------------------------------------------------------------------------
    // Slice 3B-2: the disclosure gate, one request at a time. A real disclosure-bearing history
    // is made the way the program makes it (a read through `fs_step` in a session with a grant,
    // its kept text framed by `Conversation::enter_bearing`); then `one_request` runs with a
    // sink that keeps, fails or holds chosen records. The dial recorder refuses every
    // connection before a socket exists, so nothing here is ever submitted: what these tests
    // establish is the order and the stopping points up to the dial, and `not_transmitted`.
    // Submission itself (`possibly_transmitted`, `exchange_completed`) needs a real server and
    // is tested in `tests/fs_disclose.rs`.
    // -----------------------------------------------------------------------------------

    use crate::config::ModelEntry;
    use crate::disclosure::{Conversation, DisclosureGrant};

    const BOUNDARY: &str = "BOUNDARY-unit";
    const AGENT: &str = "0123456789abcdef0123456789abcdef-0";

    fn model_config(name: &str, address: &str, path: &str, model: &str) -> Config {
        let mut models = std::collections::BTreeMap::new();
        models.insert(
            name.to_owned(),
            ModelEntry {
                address: address.to_owned(),
                path: path.to_owned(),
                model: model.to_owned(),
            },
        );
        Config {
            audit_log: std::path::PathBuf::from("unused.jsonl"),
            models,
            source: None,
        }
    }

    fn granted_config() -> Config {
        model_config("m", "127.0.0.1:9", "/v1/chat/completions", "local-model")
    }

    fn grant() -> DisclosureGrant {
        DisclosureGrant::for_session(&granted_config(), "m", "m").unwrap()
    }

    // ---- The read display's statement and its budget (operator-transparency Round 1 P2) ----

    /// A grant whose recipient is named `name` (any length or characters the config accepts).
    fn grant_named(name: &str) -> DisclosureGrant {
        let config = model_config(name, "127.0.0.1:9", "/v1/chat/completions", "local-model");
        DisclosureGrant::for_session(&config, name, name).unwrap()
    }

    /// The quoted, escaped name inside a statement, and whether it was marked as shortened.
    fn shown_name(statement: &str) -> (&str, bool) {
        let rest = statement.strip_prefix(READ_DISCLOSURE_HEAD).unwrap();
        let rest = rest.strip_suffix(READ_DISCLOSURE_TAIL).unwrap();
        match rest.strip_suffix(RECIPIENT_SHORTENED_NOTE) {
            Some(quoted) => (quoted, true),
            None => (rest, false),
        }
    }

    /// True if `shown` is made only of whole `units`, end to end.
    fn whole_units(mut shown: &str, units: &[&str]) -> bool {
        while !shown.is_empty() {
            match units.iter().find_map(|unit| shown.strip_prefix(unit)) {
                Some(rest) => shown = rest,
                None => return false,
            }
        }
        true
    }

    #[test]
    fn every_fixed_statement_fits_the_reserve_and_a_short_name_is_shown_whole() {
        use crate::fs_exec::READ_STATEMENT_RESERVE_BYTES as RESERVE;
        assert!(READ_LOCAL_ONLY_STATEMENT.len() <= RESERVE);
        assert!(READ_DISCLOSURE_FALLBACK.len() <= RESERVE);
        let shortened_at_least = READ_DISCLOSURE_HEAD.len()
            + 2
            + MIN_SHOWN_RECIPIENT_BYTES
            + RECIPIENT_SHORTENED_NOTE.len()
            + READ_DISCLOSURE_TAIL.len();
        assert!(shortened_at_least <= RESERVE, "{shortened_at_least}");
        assert_eq!(
            read_display_statement(None, RESERVE),
            "file read: Local display only. Model disclosure is not authorized.\n"
        );
        // A normal short name: whole, quoted, unmarked, even in the smallest room it can get.
        let grant = grant();
        assert_eq!(
            read_display_statement(Some(&grant), RESERVE),
            "file read: Disclosure enabled. File text may be included in subsequent authorized requests to model \"m\".\n"
        );
        assert_eq!(
            read_display_statement(Some(&grant), MAX_READ_DISPLAY_BYTES),
            read_display_statement(Some(&grant), RESERVE)
        );
        // A name that fits whole is shown whole even where the shortened form would not fit.
        let tight = READ_DISCLOSURE_HEAD.len() + READ_DISCLOSURE_TAIL.len() + 3;
        assert_eq!(
            shown_name(&read_display_statement(Some(&grant), tight)),
            ("\"m\"", false)
        );
        // Too little room for a useful part of a long name: the truthful fallback.
        let long = grant_named(&"n".repeat(1000));
        assert_eq!(
            read_display_statement(Some(&long), shortened_at_least - 1),
            READ_DISCLOSURE_FALLBACK
        );
        assert_eq!(
            read_display_statement(Some(&long), 0),
            READ_DISCLOSURE_FALLBACK
        );
        let least = read_display_statement(Some(&long), shortened_at_least);
        let (name, shortened) = shown_name(&least);
        assert!(shortened);
        assert_eq!(name.len(), 2 + MIN_SHOWN_RECIPIENT_BYTES);
        assert_eq!(least.len(), shortened_at_least);
    }

    #[test]
    fn the_reviewers_oversized_recipient_is_shortened_marked_and_bounded() {
        use crate::fs_exec::READ_STATEMENT_RESERVE_BYTES as RESERVE;
        // Round 1 P2: a 266,240-byte ASCII name made a 266,344-byte statement on its own.
        let name = "r".repeat(266_240);
        let grant = grant_named(&name);
        for room in [
            RESERVE,
            RESERVE + 1,
            4096,
            MAX_READ_DISPLAY_BYTES - 200,
            MAX_READ_DISPLAY_BYTES,
        ] {
            let statement = read_display_statement(Some(&grant), room);
            assert!(statement.len() <= room, "{room}: {}", statement.len());
            let (quoted, shortened) = shown_name(&statement);
            assert!(shortened, "{room}");
            let inner = quoted.strip_prefix('"').unwrap().strip_suffix('"').unwrap();
            assert!(inner.len() >= MIN_SHOWN_RECIPIENT_BYTES);
            assert!(inner.bytes().all(|byte| byte == b'r'));
            // It uses all the room it has (each character of this name is one byte).
            assert_eq!(statement.len(), room);
        }
        // The grant itself is untouched.
        assert_eq!(grant.recipient().name(), name);
        assert_eq!(grant.recipient().model(), "local-model");
    }

    #[test]
    fn an_escaped_or_multibyte_name_is_cut_only_between_whole_characters_and_escapes() {
        // Escaping grows these five times (`\u{1}`): the full form is never built.
        let controls = grant_named(&"\u{1}".repeat(100_000));
        // Two-byte letters kept as they are, and a bidi override shown as an eight-byte escape.
        let mixed = grant_named(&"\u{e9}\u{202e}".repeat(30_000));
        for room in (600..640).chain([4096, 100_000, MAX_READ_DISPLAY_BYTES]) {
            let statement = read_display_statement(Some(&controls), room);
            assert!(statement.len() <= room);
            let (quoted, shortened) = shown_name(&statement);
            assert!(shortened);
            let inner = quoted.strip_prefix('"').unwrap().strip_suffix('"').unwrap();
            assert!(whole_units(inner, &["\\u{1}"]), "{room}: {inner}");

            let statement = read_display_statement(Some(&mixed), room);
            assert!(statement.len() <= room);
            let (quoted, shortened) = shown_name(&statement);
            assert!(shortened);
            let inner = quoted.strip_prefix('"').unwrap().strip_suffix('"').unwrap();
            assert!(
                whole_units(inner, &["\u{e9}", "\\u{202e}"]),
                "{room}: {inner}"
            );
            assert!(!statement.contains('\u{202e}'));
        }
        // Short hostile names are shown whole, every hazard visible as text.
        let hostile = grant_named("a\"b\\c\nd\te\u{1b}[2Jf\u{202e}g'h\u{e9}");
        let statement = read_display_statement(Some(&hostile), 512);
        assert_eq!(
            shown_name(&statement),
            (r#""a\"b\\c\nd\te\u{1b}[2Jf\u{202e}g'hé""#, false)
        );
        assert_eq!(statement.lines().count(), 1);
        assert!(!statement.contains('\u{1b}') && !statement.contains('\u{202e}'));
    }

    #[tokio::test]
    async fn a_maximum_read_with_an_oversized_recipient_stays_within_the_display_limit() {
        // The largest permitted file, of the text that grows most when shown (32,767 newlines
        // then one ESC, operator-transparency Round 2), and the reviewer's oversized recipient:
        // the whole display fills the limit exactly and no more, the statement is shortened and
        // marked, and the text kept for the model is the file's.
        let name = "r".repeat(266_240);
        let grant = grant_named(&name);
        let text = format!("{}\x1b", "\n".repeat(MAX_READ_BYTES - 1));
        let fixture = Fixture::new("display-budget", &["notes.txt"]);
        fixture.write("notes.txt", text.as_bytes());
        let workspace = fixture.admit("ws");
        let file = fixture.admit_file(&workspace, "notes.txt");
        let mut fs = read_run(&workspace, false, &file, read_file);
        let kept = Kept::default();
        let mut audit = log(&kept);
        let (config, limits, dial) = (granted_config(), AgentLimits::DEFAULT, Dial::recorder());
        let mut session = session_for(&config, &limits, &dial, later());
        session.grant = Some(&grant);
        session.boundary = BOUNDARY;
        let mut out: Vec<u8> = Vec::new();
        let mut display = Display::default();
        let mut report = AgentReport::new(AGENT, AgentEnd::RequestLimit);
        let cancel = std::future::pending::<()>();
        tokio::pin!(cancel);
        let step = tokio::time::timeout(
            SEAM_LIMIT,
            fs_step(
                &session,
                &mut audit,
                &mut fs,
                1,
                &read("notes.txt"),
                &mut out,
                &mut display,
                &mut report,
                cancel.as_mut(),
            ),
        )
        .await
        .unwrap()
        .unwrap();
        assert_eq!(report.read_outcome, Some(FsOutcomeKind::Succeeded));
        let shown = String::from_utf8(out).unwrap();
        assert_eq!(shown.len(), MAX_READ_DISPLAY_BYTES);
        let (statement, rest) = shown.split_once('\n').unwrap();
        let statement = format!("{statement}\n");
        assert!(shown_name(&statement).1, "shortened and marked");
        assert_eq!(rest.len(), 163_933);
        assert!(rest.starts_with(&format!(
            "file read: {MAX_READ_BYTES} bytes of UTF-8 text, each line shown after \"  |\"\n"
        )));
        assert_eq!(
            rest.lines().filter(|line| *line == "  | ").count(),
            MAX_READ_BYTES - 1
        );
        assert!(rest.ends_with("\n  | \\x1b\nfile read: end of text\n"));
        let FsStep::Disclose {
            text: kept_text, ..
        } = step
        else {
            panic!("a successful read in a granted session gives its text");
        };
        assert_eq!(kept_text.len(), MAX_READ_BYTES);
        let framed = kept_text.framed_for_model(BOUNDARY).unwrap();
        assert!(framed.contains(&text));
        assert_eq!(grant.recipient().name(), name);
    }

    /// A disclosure-bearing history holding `text`, made by the real read step, and the read's
    /// own records (`fs_decision`, `fs_outcome`).
    async fn bearing_history(text: &str, grant: &DisclosureGrant) -> (Conversation, Vec<String>) {
        let fixture = Fixture::new("disclose", &["notes.txt"]);
        fixture.write("notes.txt", text.as_bytes());
        let workspace = fixture.admit("ws");
        let file = fixture.admit_file(&workspace, "notes.txt");
        let mut fs = read_run(&workspace, false, &file, read_file);
        let kept = Kept::default();
        let mut audit = log(&kept);
        let (config, limits, dial) = (granted_config(), AgentLimits::DEFAULT, Dial::recorder());
        let mut session = session_for(&config, &limits, &dial, later());
        session.grant = Some(grant);
        session.boundary = BOUNDARY;
        let mut out: Vec<u8> = Vec::new();
        let mut display = Display::default();
        let mut report = AgentReport::new(AGENT, AgentEnd::RequestLimit);
        let cancel = std::future::pending::<()>();
        tokio::pin!(cancel);
        let step = tokio::time::timeout(
            SEAM_LIMIT,
            fs_step(
                &session,
                &mut audit,
                &mut fs,
                1,
                &read("notes.txt"),
                &mut out,
                &mut display,
                &mut report,
                cancel.as_mut(),
            ),
        )
        .await
        .unwrap()
        .unwrap();
        let FsStep::Disclose {
            text: kept_text,
            source,
        } = step
        else {
            panic!("a successful read in a granted session gives its text");
        };
        assert_eq!(kept_text.len(), text.len());
        let mut conversation = Conversation::new(READ_DISCLOSE_SYSTEM_PROMPT, "task");
        conversation
            .enter_bearing(
                "{\"action\":\"read_file\",\"path\":\"notes.txt\"}".to_owned(),
                &kept_text,
                &source,
                BOUNDARY,
            )
            .unwrap();
        assert!(conversation.plain().is_none());
        assert!(dial.attempts().is_empty());
        (conversation, kept.events())
    }

    /// One request (turn 2) of a disclosure-bearing history, as `converse` makes it.
    struct Gated {
        result: Result<Turn, AgentError>,
        report: AgentReport,
        attempts: Vec<std::net::SocketAddr>,
    }

    #[allow(clippy::too_many_arguments)]
    async fn gated_request(
        conversation: &mut Conversation,
        config: &Config,
        model: &str,
        grant: &DisclosureGrant,
        limits: &AgentLimits,
        kept: &Kept,
        deadline: Instant,
        cancel: impl Future<Output = ()>,
    ) -> Gated {
        let dial = Dial::recorder();
        let mut session = session_for(config, limits, &dial, deadline);
        session.model = model;
        session.grant = Some(grant);
        session.boundary = BOUNDARY;
        let mut audit = log(kept);
        let mut report = AgentReport::new(AGENT, AgentEnd::RequestLimit);
        report.disclosure = Some(DisclosureReport {
            recipient: "m".to_owned(),
            bearing: true,
            ..DisclosureReport::default()
        });
        tokio::pin!(cancel);
        let result = tokio::time::timeout(
            SEAM_LIMIT,
            one_request(
                &session,
                &mut audit,
                2,
                conversation,
                &mut report,
                cancel.as_mut(),
            ),
        )
        .await
        .unwrap();
        Gated {
            result,
            report,
            attempts: dial.attempts(),
        }
    }

    fn ended(gated: &Gated) -> Option<&AgentEnd> {
        match &gated.result {
            Ok(Turn::Ended(end)) => Some(end),
            _ => None,
        }
    }

    /// Every disclosure record carries exactly these fields, and none of them the text.
    fn assert_disclosure_shape(record: &serde_json::Value, secret: &str) {
        let keys: Vec<&str> = record
            .as_object()
            .unwrap()
            .keys()
            .map(String::as_str)
            .collect();
        let allowed: &[&str] = match record["event"].as_str().unwrap() {
            "disclosure_decision" => &[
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
                "body_bytes",
            ],
            "disclosure_outcome" => &[
                "ts",
                "agent_id",
                "turn",
                "request_id",
                "event",
                "transmission",
                "source_action_id",
                "outcome",
                "reason",
            ],
            other => panic!("not a disclosure record: {other}"),
        };
        for key in &keys {
            assert!(allowed.contains(key), "unexpected field {key} in {record}");
        }
        let text = record.to_string();
        assert!(!text.contains(secret), "{text}");
        assert!(!text.contains("notes.txt"), "{text}");
    }

    #[tokio::test]
    async fn a_bearing_request_is_decided_recorded_then_never_submitted_when_the_dial_fails() {
        let secret = canary("gate");
        let grant = grant();
        let (mut conversation, read_events) = bearing_history(&secret, &grant).await;
        assert_eq!(read_events, ["fs_decision", "fs_outcome"]);
        let kept = Kept::default();
        let gated = gated_request(
            &mut conversation,
            &granted_config(),
            "m",
            &grant,
            &AgentLimits::DEFAULT,
            &kept,
            later(),
            std::future::pending(),
        )
        .await;
        assert!(matches!(ended(&gated), Some(AgentEnd::TurnFailed { .. })));
        // The approved order: disclosure decision, network decision, (dial), network outcome,
        // disclosure outcome.
        assert_eq!(
            kept.events(),
            [
                "disclosure_decision",
                "decision",
                "outcome",
                "disclosure_outcome"
            ]
        );
        assert_eq!(gated.attempts, ["127.0.0.1:9".parse().unwrap()]);
        let records = kept.records();
        let decision = &records[0];
        assert_eq!(decision["decision"], "allow");
        assert_eq!(decision["turn"], 2);
        assert_eq!(decision["request_id"], format!("{AGENT}-2"));
        assert_eq!(decision["transmission"], 1);
        assert_eq!(decision["source_action_id"], format!("{AGENT}-1:1"));
        assert_eq!(decision["recipient"], "m");
        assert_eq!(decision["target"], "127.0.0.1:9");
        assert_eq!(decision["content_bytes"], secret.len());
        assert!(decision["body_bytes"].as_u64().unwrap() > secret.len() as u64);
        assert_eq!(records[1]["decision"], "allow");
        assert_eq!(records[2]["outcome"], "failed");
        assert_eq!(records[3]["outcome"], "not_transmitted");
        assert_eq!(records[3]["reason"], "request_failed");
        assert_disclosure_shape(&records[0], &secret);
        assert_disclosure_shape(&records[3], &secret);
        let disclosure = gated.report.disclosure.unwrap();
        assert_eq!(
            (
                disclosure.authorized,
                disclosure.not_transmitted,
                disclosure.possibly_transmitted,
                disclosure.completed
            ),
            (1, 1, 0, 0)
        );
    }

    #[tokio::test]
    async fn a_disclosure_decision_that_is_not_confirmed_sends_and_records_nothing_more() {
        let grant = grant();
        for stop in ["append", "ctrl-c"] {
            let (mut conversation, _) = bearing_history(&canary("undecided"), &grant).await;
            let kept = if stop == "append" {
                Kept {
                    fail_at: Some(0),
                    ..Kept::default()
                }
            } else {
                Kept {
                    hold_at: Some(0),
                    ..Kept::default()
                }
            };
            let releaser = kept.clone();
            let cancel = async move {
                if stop == "ctrl-c" {
                    tokio::time::sleep(Duration::from_millis(50)).await;
                } else {
                    std::future::pending::<()>().await;
                }
            };
            let gated = gated_request(
                &mut conversation,
                &granted_config(),
                "m",
                &grant,
                &AgentLimits::DEFAULT,
                &kept,
                later(),
                cancel,
            )
            .await;
            releaser.release();
            assert!(
                matches!(
                    gated.result,
                    Err(AgentError::DisclosureDecisionNotRecorded(_))
                ),
                "{stop}"
            );
            assert!(gated.attempts.is_empty(), "{stop}");
            assert!(
                !kept
                    .events()
                    .iter()
                    .any(|event| event == "decision" || event == "disclosure_outcome"),
                "{stop}: {:?}",
                kept.events()
            );
            assert_eq!(gated.report.disclosure.unwrap().authorized, 0, "{stop}");
        }
    }

    #[tokio::test]
    async fn a_failed_network_decision_after_a_confirmed_disclosure_allow_is_not_transmitted() {
        let grant = grant();
        let (mut conversation, _) = bearing_history(&canary("network"), &grant).await;
        let kept = Kept {
            fail_once_at: Some(1),
            ..Kept::default()
        };
        let gated = gated_request(
            &mut conversation,
            &granted_config(),
            "m",
            &grant,
            &AgentLimits::DEFAULT,
            &kept,
            later(),
            std::future::pending(),
        )
        .await;
        assert!(matches!(
            gated.result,
            Err(AgentError::DecisionNotRecorded(AuditError::Failed(_)))
        ));
        assert!(gated.attempts.is_empty());
        assert_eq!(kept.events(), ["disclosure_decision", "disclosure_outcome"]);
        let records = kept.records();
        assert_eq!(records[0]["decision"], "allow");
        assert_eq!(records[1]["outcome"], "not_transmitted");
        assert_eq!(records[1]["reason"], "audit_record_failed");
        // A log that keeps failing gets one try and no more: the allow stays without an
        // outcome (indeterminate), and the failed record is not retried.
        let (mut conversation, _) = bearing_history(&canary("network"), &grant).await;
        let kept = Kept {
            fail_at: Some(1),
            ..Kept::default()
        };
        let gated = gated_request(
            &mut conversation,
            &granted_config(),
            "m",
            &grant,
            &AgentLimits::DEFAULT,
            &kept,
            later(),
            std::future::pending(),
        )
        .await;
        assert!(matches!(
            gated.result,
            Err(AgentError::DecisionNotRecorded(_))
        ));
        assert!(gated.attempts.is_empty());
        assert_eq!(kept.events(), ["disclosure_decision"]);
    }

    #[tokio::test]
    async fn an_abandoned_network_decision_write_leaves_the_disclosure_indeterminate() {
        // Ctrl-C while the network decision is being written: the write is given up on, the log
        // refuses every later write, and no outcome is made up. A reader sees an allow with no
        // outcome, which must be read as possibly transmitted.
        let grant = grant();
        let (mut conversation, _) = bearing_history(&canary("abandoned"), &grant).await;
        let kept = Kept {
            hold_at: Some(1),
            ..Kept::default()
        };
        let releaser = kept.clone();
        let gated = gated_request(
            &mut conversation,
            &granted_config(),
            "m",
            &grant,
            &AgentLimits::DEFAULT,
            &kept,
            later(),
            tokio::time::sleep(Duration::from_millis(50)),
        )
        .await;
        releaser.release();
        assert!(matches!(
            gated.result,
            Err(AgentError::DecisionNotRecorded(AuditError::Cancelled))
        ));
        assert!(gated.attempts.is_empty());
        assert!(
            !kept
                .events()
                .iter()
                .any(|event| event == "disclosure_outcome"),
            "{:?}",
            kept.events()
        );
    }

    #[tokio::test]
    async fn a_failed_network_outcome_of_an_unsubmitted_request_is_still_not_transmitted() {
        let grant = grant();
        let (mut conversation, _) = bearing_history(&canary("outcome"), &grant).await;
        let kept = Kept {
            fail_once_at: Some(2),
            ..Kept::default()
        };
        let gated = gated_request(
            &mut conversation,
            &granted_config(),
            "m",
            &grant,
            &AgentLimits::DEFAULT,
            &kept,
            later(),
            std::future::pending(),
        )
        .await;
        assert!(matches!(
            gated.result,
            Err(AgentError::OutcomeNotRecorded(_))
        ));
        assert_eq!(
            kept.events(),
            ["disclosure_decision", "decision", "disclosure_outcome"]
        );
        assert_eq!(kept.records()[2]["outcome"], "not_transmitted");
    }

    #[tokio::test]
    async fn ctrl_c_before_the_dial_and_a_failed_network_outcome_still_record_not_transmitted() {
        // Round 1 finding: Ctrl-C heard in the look before dialling (so used up), then the
        // network outcome's append fails once. The log was handed back and is still usable, so
        // `not_transmitted / audit_record_failed` is recorded once, with Ctrl-C replaced by a
        // future that never ends; the session still ends with the original error.
        let grant = grant();
        for persistent in [false, true] {
            let (mut conversation, _) = bearing_history(&canary("ctrl-c-gap"), &grant).await;
            let kept = Kept {
                signal_at: Some(1),
                fail_once_at: if persistent { None } else { Some(2) },
                fail_at: if persistent { Some(2) } else { None },
                ..Kept::default()
            };
            let cancel = CtrlCAfter(Arc::clone(&kept.signal));
            let gated = gated_request(
                &mut conversation,
                &granted_config(),
                "m",
                &grant,
                &AgentLimits::DEFAULT,
                &kept,
                later(),
                cancel,
            )
            .await;
            assert!(
                matches!(
                    gated.result,
                    Err(AgentError::OutcomeNotRecorded(AuditError::Failed(_)))
                ),
                "{persistent}: the original error is kept"
            );
            assert!(gated.attempts.is_empty(), "{persistent}: never dialled");
            let records = kept.records();
            assert_eq!(records[0]["event"], "disclosure_decision");
            assert_eq!(records[0]["decision"], "allow");
            assert_eq!(records[1]["event"], "decision");
            if persistent {
                // The log still fails: nothing is made up, and the failed record is not retried.
                assert_eq!(kept.events(), ["disclosure_decision", "decision"]);
            } else {
                assert_eq!(
                    kept.events(),
                    ["disclosure_decision", "decision", "disclosure_outcome"],
                    "the failed network outcome is not retried"
                );
                assert_eq!(records[2]["outcome"], "not_transmitted");
                assert_eq!(records[2]["reason"], "audit_record_failed");
                assert_eq!(records[2]["request_id"], records[0]["request_id"]);
                assert_eq!(records[2]["transmission"], records[0]["transmission"]);
            }
        }
    }

    #[tokio::test]
    async fn a_disclosure_outcome_that_is_not_confirmed_is_an_error() {
        let grant = grant();
        for stop in ["append", "ctrl-c"] {
            let (mut conversation, _) = bearing_history(&canary("unrecorded"), &grant).await;
            // Ctrl-C comes once the network outcome is kept, so the first write that hears it
            // is the disclosure outcome.
            let kept = if stop == "append" {
                Kept {
                    fail_at: Some(3),
                    ..Kept::default()
                }
            } else {
                Kept {
                    signal_at: Some(2),
                    hold_at: Some(3),
                    ..Kept::default()
                }
            };
            let releaser = kept.clone();
            let cancel = CtrlCAfter(Arc::clone(&kept.signal));
            let gated = gated_request(
                &mut conversation,
                &granted_config(),
                "m",
                &grant,
                &AgentLimits::DEFAULT,
                &kept,
                later(),
                cancel,
            )
            .await;
            releaser.release();
            assert!(
                matches!(
                    gated.result,
                    Err(AgentError::DisclosureOutcomeNotRecorded(_))
                ),
                "{stop}"
            );
            let events = kept.events();
            assert_eq!(&events[..3], ["disclosure_decision", "decision", "outcome"]);
            let disclosure = gated.report.disclosure.unwrap();
            assert_eq!(
                disclosure.not_transmitted + disclosure.possibly_transmitted + disclosure.completed,
                0,
                "{stop}: an unconfirmed outcome is never counted"
            );
        }
    }

    #[tokio::test]
    async fn ctrl_c_or_the_deadline_after_the_decisions_stops_before_the_dial() {
        let grant = grant();
        for by_deadline in [false, true] {
            let (mut conversation, _) = bearing_history(&canary("late"), &grant).await;
            let deadline = Instant::now() + Duration::from_millis(200);
            // The network decision is confirmed just after the deadline, or Ctrl-C comes once it
            // is kept: the look before dialling sees it.
            let kept = if by_deadline {
                Kept {
                    stall_until: Some((1, deadline.into_std() + Duration::from_millis(20))),
                    ..Kept::default()
                }
            } else {
                Kept {
                    signal_at: Some(1),
                    ..Kept::default()
                }
            };
            let cancel = CtrlCAfter(Arc::clone(&kept.signal));
            let gated = gated_request(
                &mut conversation,
                &granted_config(),
                "m",
                &grant,
                &AgentLimits::DEFAULT,
                &kept,
                if by_deadline { deadline } else { later() },
                cancel,
            )
            .await;
            let expected = if by_deadline {
                AgentEnd::SessionTimedOut
            } else {
                AgentEnd::Cancelled
            };
            assert_eq!(ended(&gated), Some(&expected), "{by_deadline}");
            assert!(gated.attempts.is_empty(), "{by_deadline}");
            assert_eq!(
                kept.events(),
                [
                    "disclosure_decision",
                    "decision",
                    "outcome",
                    "disclosure_outcome"
                ]
            );
            let records = kept.records();
            assert_eq!(records[3]["outcome"], "not_transmitted");
            assert_eq!(
                records[3]["reason"],
                if by_deadline {
                    "session_timed_out"
                } else {
                    "cancelled"
                }
            );
        }
    }

    #[tokio::test]
    async fn each_recipient_binding_field_is_checked_before_every_carrying_request() {
        let grant = grant();
        let cases = [
            (
                "m",
                model_config("m", "127.0.0.1:9", "/v1/chat/completions", "other-model"),
                "recipient_model_changed",
            ),
            (
                "m",
                model_config("m", "127.0.0.1:10", "/v1/chat/completions", "local-model"),
                "recipient_address_changed",
            ),
            (
                "m",
                model_config("m", "127.0.0.1:9", "/v2/chat", "local-model"),
                "recipient_endpoint_changed",
            ),
            (
                "n",
                model_config("n", "127.0.0.1:9", "/v1/chat/completions", "local-model"),
                "recipient_name_changed",
            ),
        ];
        for (model, config, reason) in cases {
            let (mut conversation, _) = bearing_history(&canary("binding"), &grant).await;
            let kept = Kept::default();
            let gated = gated_request(
                &mut conversation,
                &config,
                model,
                &grant,
                &AgentLimits::DEFAULT,
                &kept,
                later(),
                std::future::pending(),
            )
            .await;
            assert!(
                matches!(ended(&gated), Some(AgentEnd::Denied { .. })),
                "{reason}"
            );
            assert!(gated.attempts.is_empty(), "{reason}");
            assert_eq!(kept.events(), ["disclosure_decision"], "{reason}");
            let record = &kept.records()[0];
            assert_eq!(record["decision"], "deny");
            assert_eq!(record["reason"], reason);
            assert!(
                record["body_bytes"].is_u64(),
                "a body was prepared: {record}"
            );
            assert_eq!(gated.report.disclosure.unwrap().denied, Some(reason));
        }
    }

    #[tokio::test]
    async fn a_recipient_the_network_policy_refuses_is_denied_twice_without_a_body() {
        let grant = grant();
        let (mut conversation, _) = bearing_history(&canary("policy"), &grant).await;
        let kept = Kept::default();
        let refused = model_config("m", "10.0.0.1:9", "/v1/chat/completions", "local-model");
        let gated = gated_request(
            &mut conversation,
            &refused,
            "m",
            &grant,
            &AgentLimits::DEFAULT,
            &kept,
            later(),
            std::future::pending(),
        )
        .await;
        assert!(matches!(ended(&gated), Some(AgentEnd::Denied { .. })));
        assert!(gated.attempts.is_empty());
        assert_eq!(kept.events(), ["disclosure_decision", "decision"]);
        let records = kept.records();
        assert_eq!(records[0]["decision"], "deny");
        assert_eq!(records[0]["reason"], "recipient_not_allowed");
        assert!(
            records[0].get("body_bytes").is_none(),
            "no body: {}",
            records[0]
        );
        assert_eq!(records[1]["decision"], "deny");
    }

    #[tokio::test]
    async fn the_body_cap_is_exact_on_the_serialized_body_and_nothing_is_cut() {
        // Text that JSON escaping enlarges: quotes, backslashes, control characters.
        let secret = format!("{}\"\\\u{1}\t{}", canary("cap"), "\u{7}".repeat(50));
        let grant = grant();
        // First, the exact length of this history's body, from the allow record.
        let (mut conversation, _) = bearing_history(&secret, &grant).await;
        let kept = Kept::default();
        gated_request(
            &mut conversation,
            &granted_config(),
            "m",
            &grant,
            &AgentLimits::DEFAULT,
            &kept,
            later(),
            std::future::pending(),
        )
        .await;
        let exact = usize::try_from(kept.records()[0]["body_bytes"].as_u64().unwrap()).unwrap();
        assert!(exact > secret.len() + 50 * 5, "escaping counted: {exact}");
        for (limit, allowed) in [(exact, true), (exact - 1, false)] {
            let (mut conversation, _) = bearing_history(&secret, &grant).await;
            let kept = Kept::default();
            let limits = AgentLimits {
                max_disclosure_request_bytes: limit,
                ..AgentLimits::DEFAULT
            };
            let gated = gated_request(
                &mut conversation,
                &granted_config(),
                "m",
                &grant,
                &limits,
                &kept,
                later(),
                std::future::pending(),
            )
            .await;
            let record = &kept.records()[0];
            if allowed {
                assert_eq!(record["decision"], "allow", "{limit}");
                assert_eq!(record["body_bytes"], exact);
                assert_eq!(gated.attempts.len(), 1);
            } else {
                assert_eq!(record["decision"], "deny", "{limit}");
                assert_eq!(record["reason"], "request_too_large");
                assert!(record.get("body_bytes").is_none(), "{record}");
                assert_eq!(ended(&gated), Some(&AgentEnd::HistoryFull));
                assert!(gated.attempts.is_empty());
                assert_eq!(kept.events(), ["disclosure_decision"]);
            }
        }
    }

    /// One gated request (turn 2) of a bearing history padded with `pad` ASCII bytes, under
    /// `limit`. ASCII adds exactly one serialized byte per byte, so a measured body can be
    /// grown to any exact length.
    async fn padded_request(secret: &str, pad: usize, limit: usize) -> (Kept, Gated) {
        let grant = grant();
        let (mut conversation, _) = bearing_history(secret, &grant).await;
        conversation.push_exchange("a".repeat(pad), "go on".to_owned());
        let kept = Kept::default();
        let limits = AgentLimits {
            max_disclosure_request_bytes: limit,
            ..AgentLimits::DEFAULT
        };
        let gated = gated_request(
            &mut conversation,
            &granted_config(),
            "m",
            &grant,
            &limits,
            &kept,
            later(),
            std::future::pending(),
        )
        .await;
        (kept, gated)
    }

    #[tokio::test]
    async fn a_larger_configured_limit_cannot_raise_the_disclosure_ceiling() {
        // Round 1 finding: a caller's limit above 524,288 bytes went straight to the serializer.
        let secret = canary("ceiling");
        let base_pad = 400_000;
        let (kept, _) = padded_request(&secret, base_pad, MAX_DISCLOSURE_REQUEST_BYTES).await;
        let measured = kept.records()[0]["body_bytes"].as_u64().unwrap();
        let measured = usize::try_from(measured).unwrap();
        assert!(measured < MAX_DISCLOSURE_REQUEST_BYTES, "{measured}");
        // The pad that makes the body exactly one byte over the ceiling.
        let over = base_pad + (MAX_DISCLOSURE_REQUEST_BYTES + 1 - measured);
        for limit in [MAX_DISCLOSURE_REQUEST_BYTES + 1, usize::MAX] {
            // A body of exactly 524,289 bytes is refused even under a larger limit.
            let (kept, gated) = padded_request(&secret, over, limit).await;
            let record = &kept.records()[0];
            assert_eq!(record["decision"], "deny", "{limit}: {record}");
            assert_eq!(record["reason"], "request_too_large");
            assert!(record.get("body_bytes").is_none(), "{record}");
            assert_eq!(ended(&gated), Some(&AgentEnd::HistoryFull));
            assert!(gated.attempts.is_empty());
            assert_eq!(kept.events(), ["disclosure_decision"]);
            // A body of exactly 524,288 bytes is still accepted, whole.
            let (kept, gated) = padded_request(&secret, over - 1, limit).await;
            let record = &kept.records()[0];
            assert_eq!(record["decision"], "allow", "{limit}: {record}");
            assert_eq!(record["body_bytes"], MAX_DISCLOSURE_REQUEST_BYTES);
            assert_eq!(gated.attempts.len(), 1);
        }
        assert_eq!(
            effective_request_limit(1000),
            1000,
            "a smaller limit is kept"
        );
    }

    #[tokio::test]
    async fn a_text_containing_the_framing_boundary_is_not_disclosed() {
        let grant = grant();
        let fixture = Fixture::new("collide", &["notes.txt"]);
        let secret = format!("{} {BOUNDARY} more", canary("collide"));
        fixture.write("notes.txt", secret.as_bytes());
        let workspace = fixture.admit("ws");
        let file = fixture.admit_file(&workspace, "notes.txt");
        let mut fs = read_run(&workspace, false, &file, read_file);
        let kept = Kept::default();
        let mut audit = log(&kept);
        let (config, limits, dial) = (granted_config(), AgentLimits::DEFAULT, Dial::recorder());
        let mut session = session_for(&config, &limits, &dial, later());
        session.grant = Some(&grant);
        session.boundary = BOUNDARY;
        let mut out: Vec<u8> = Vec::new();
        let mut display = Display::default();
        let mut report = AgentReport::new(AGENT, AgentEnd::RequestLimit);
        report.disclosure = Some(DisclosureReport::default());
        let cancel = std::future::pending::<()>();
        tokio::pin!(cancel);
        let step = fs_step(
            &session,
            &mut audit,
            &mut fs,
            1,
            &read("notes.txt"),
            &mut out,
            &mut display,
            &mut report,
            cancel.as_mut(),
        )
        .await
        .unwrap();
        let FsStep::Disclose { text, source } = step else {
            panic!("the read succeeded");
        };
        let mut conversation = Conversation::new(READ_DISCLOSE_SYSTEM_PROMPT, "task");
        let end = enter_bearing(
            &session,
            &mut audit,
            1,
            &mut conversation,
            "{\"action\":\"read_file\",\"path\":\"notes.txt\"}".to_owned(),
            &text,
            &source,
            &mut report,
            cancel.as_mut(),
        )
        .await
        .unwrap();
        assert!(matches!(end, Some(AgentEnd::Denied { .. })));
        assert!(
            conversation.plain().is_some(),
            "nothing entered the history"
        );
        assert_eq!(
            kept.events(),
            ["fs_decision", "fs_outcome", "disclosure_decision"]
        );
        let record = &kept.records()[2];
        assert_eq!(record["decision"], "deny");
        assert_eq!(record["reason"], "framing_collision");
        assert_eq!(record["turn"], 2);
        assert!(record.get("body_bytes").is_none(), "{record}");
        assert_disclosure_shape(record, &secret);
        let disclosure = report.disclosure.unwrap();
        assert!(!disclosure.bearing);
        assert_eq!(disclosure.denied, Some("framing_collision"));
        assert!(dial.attempts().is_empty());
    }

    #[tokio::test]
    async fn a_disclosure_grant_that_is_not_confirmed_stops_the_session_before_any_dial() {
        let grant = grant();
        let fixture = Fixture::new("grant-fail", &["notes.txt"]);
        fixture.write("notes.txt", b"unused");
        let workspace = fixture.admit("ws");
        let file = fixture.admit_file(&workspace, "notes.txt");
        // Record 0 is the read's `fs_grant`, record 1 the disclosure grant.
        let failing = Kept {
            fail_at: Some(1),
            ..Kept::default()
        };
        let mut audit = log(&failing);
        let dial = Dial::recorder();
        let mut out: Vec<u8> = Vec::new();
        let result = tokio::time::timeout(
            SEAM_LIMIT,
            run_session(
                new_id,
                Some(read_run(&workspace, false, &file, read_file)),
                Some(&grant),
                &granted_config(),
                &mut audit,
                "m",
                "task",
                &Timeouts::DEFAULT,
                &dial,
                &AgentLimits::DEFAULT,
                &mut out,
                std::future::pending::<()>(),
            ),
        )
        .await
        .unwrap();
        assert!(matches!(
            result,
            Err(AgentError::DisclosureGrantNotRecorded(_))
        ));
        assert!(dial.attempts().is_empty());
        assert_eq!(failing.events(), ["fs_grant"]);
    }

    /// Slice 3C-1 (P2-R2-4, category U): the write grant (record 1) and the disclosure grant
    /// after it (record 2) each fail by a failed append, a failed sync, and a wait given up on:
    /// Ctrl-C while the append is held, or (Round 1 remediation, section 7) the audit write time
    /// limit passing while it is held (`with_write_timeout`, a short limit; the hold is the test
    /// sink's own gate, released afterwards, never a stuck system call). In every case: the
    /// matching error, no dial, and no record after the failed one (a failed sync leaves its
    /// own line, as on disk).
    #[tokio::test]
    async fn a_write_grant_or_the_disclosure_grant_after_it_that_is_not_confirmed_stops_before_any_dial()
     {
        #[derive(Clone, Copy, Debug)]
        enum Failure {
            Append,
            Sync,
            Abandoned,
            TimedOut,
        }
        /// The write time limit for the `TimedOut` cases: short, so the test does not wait
        /// `AUDIT_WRITE_TIMEOUT`, and far inside `SEAM_LIMIT`.
        const SHORT_WRITE_LIMIT: Duration = Duration::from_millis(200);
        let grant = grant();
        for at in [1_usize, 2] {
            for failure in [
                Failure::Append,
                Failure::Sync,
                Failure::Abandoned,
                Failure::TimedOut,
            ] {
                let fixture = Fixture::new("write-grant-fail", &["notes.txt"]);
                fixture.write("notes.txt", b"unused");
                let workspace = fixture.admit("ws");
                let file = fixture.admit_file(&workspace, "notes.txt");
                let failing = match failure {
                    Failure::Append => Kept {
                        fail_at: Some(at),
                        ..Kept::default()
                    },
                    Failure::Sync => Kept {
                        fail_sync_at: Some(at),
                        ..Kept::default()
                    },
                    Failure::Abandoned | Failure::TimedOut => Kept {
                        hold_at: Some(at),
                        ..Kept::default()
                    },
                };
                let holding = Arc::clone(&failing.holding);
                // Ctrl-C, only once the chosen append is being held (never, otherwise).
                let cancel = async move {
                    if matches!(failure, Failure::Abandoned) {
                        while !holding.load(Ordering::SeqCst) {
                            tokio::time::sleep(Duration::from_millis(2)).await;
                        }
                    } else {
                        std::future::pending::<()>().await;
                    }
                };
                let mut audit = match failure {
                    Failure::TimedOut => log(&failing).with_write_timeout(SHORT_WRITE_LIMIT),
                    _ => log(&failing),
                };
                let dial = Dial::recorder();
                let mut out: Vec<u8> = Vec::new();
                let mut recording = WriteGrantRecording::NotAttempted;
                let mut fs = read_run(&workspace, false, &file, read_file);
                fs.write_grant = Some(WriteGrant {
                    id: file.id(),
                    recording: &mut recording,
                });
                let result = tokio::time::timeout(
                    SEAM_LIMIT,
                    run_session(
                        new_id,
                        Some(fs),
                        Some(&grant),
                        &granted_config(),
                        &mut audit,
                        "m",
                        "task",
                        &Timeouts::DEFAULT,
                        &dial,
                        &AgentLimits::DEFAULT,
                        &mut out,
                        cancel,
                    ),
                )
                .await
                .unwrap();
                // Round 2, P2-R2-3: a write grant whose record was not confirmed is
                // `Unconfirmed` (attempted; it may be in the log, as after a failed sync); one
                // confirmed before the disclosure grant failed stays `Confirmed`, though the
                // session returned an error.
                let expected_recording = match at {
                    1 => WriteGrantRecording::Unconfirmed,
                    _ => WriteGrantRecording::Confirmed,
                };
                let events = failing.events();
                let was_held = failing.holding.load(Ordering::SeqCst);
                failing.release();
                let case = format!("record {at}, {failure:?}: {:?}", result.as_ref().err());
                if matches!(failure, Failure::Abandoned | Failure::TimedOut) {
                    assert!(was_held, "{case}: given up on while held, not before");
                }
                let audit_error = match (&result, at) {
                    (Err(AgentError::GrantNotRecorded(error)), 1) => error,
                    (Err(AgentError::DisclosureGrantNotRecorded(error)), 2) => error,
                    _ => panic!("{case}"),
                };
                assert!(
                    matches!(
                        (failure, audit_error),
                        (Failure::Append, AuditError::Failed(_))
                            | (Failure::Sync, AuditError::SyncFailed(_))
                            | (Failure::Abandoned, AuditError::Cancelled)
                            | (Failure::TimedOut, AuditError::TimedOut)
                    ),
                    "{case}"
                );
                assert!(dial.attempts().is_empty(), "{case}");
                let expected: &[&str] = match (at, failure) {
                    (1, Failure::Sync)
                    | (2, Failure::Append | Failure::Abandoned | Failure::TimedOut) => {
                        &["fs_grant", "fs_grant"]
                    }
                    (2, Failure::Sync) => &["fs_grant", "fs_grant", "disclosure_grant"],
                    _ => &["fs_grant"],
                };
                assert_eq!(events, expected, "{case}");
                let records = failing.records();
                assert_eq!(records[0]["capability"], "read_file", "{case}");
                if let Some(write) = records.get(1) {
                    assert_eq!(write["capability"], "write_file", "{case}");
                    assert_eq!(write["file_ino"], file.id().ino(), "{case}");
                }
                assert!(out.is_empty(), "{case}");
                assert_eq!(recording, expected_recording, "{case}");
            }
        }
    }

    /// Slice 3C-1 Round 2, P2-R2-3 (category U, the production session at the instrumented
    /// sink): a write grant confirmed before a later record fails stays `Confirmed`, whichever
    /// record that is (the first request's decision, its outcome, or the end), while the session
    /// returns that record's error, with its exit status unchanged. A read grant that fails
    /// first leaves the write grant `NotAttempted`. The positions come from a run with nothing
    /// failing, so the test follows the writer's order instead of assuming it.
    #[tokio::test]
    async fn a_confirmed_write_grant_stays_confirmed_when_a_later_record_fails() {
        /// One production session with a write grant and a disclosure grant, writing to `kept`;
        /// the first request is refused by the dial recorder. Returns its result and its dials.
        async fn session(
            kept: &Kept,
            recording: &mut WriteGrantRecording,
        ) -> (Result<AgentReport, AgentError>, usize) {
            let grant = grant();
            let fixture = Fixture::new("write-grant-later", &["notes.txt"]);
            fixture.write("notes.txt", b"unused");
            let workspace = fixture.admit("ws");
            let file = fixture.admit_file(&workspace, "notes.txt");
            let mut audit = log(kept);
            let dial = Dial::recorder();
            let mut out: Vec<u8> = Vec::new();
            let mut fs = read_run(&workspace, false, &file, read_file);
            fs.write_grant = Some(WriteGrant {
                id: file.id(),
                recording,
            });
            let result = tokio::time::timeout(
                SEAM_LIMIT,
                run_session(
                    new_id,
                    Some(fs),
                    Some(&grant),
                    &granted_config(),
                    &mut audit,
                    "m",
                    "task",
                    &Timeouts::DEFAULT,
                    &dial,
                    &AgentLimits::DEFAULT,
                    &mut out,
                    std::future::pending::<()>(),
                ),
            )
            .await
            .unwrap();
            (result, dial.attempts().len())
        }
        // Nothing failing: where each record falls.
        let clean = Kept::default();
        let mut recording = WriteGrantRecording::NotAttempted;
        let (result, dials) = session(&clean, &mut recording).await;
        assert!(result.is_ok());
        assert_eq!(recording, WriteGrantRecording::Confirmed);
        assert_eq!(dials, 1);
        let events = clean.events();
        assert_eq!(
            events[..4],
            ["fs_grant", "fs_grant", "disclosure_grant", "decision"]
        );
        let at = |event: &str| events.iter().position(|seen| *seen == event).unwrap();
        for (fail_at, expected_recording, expected_dials) in [
            (0, WriteGrantRecording::NotAttempted, 0),
            (at("decision"), WriteGrantRecording::Confirmed, 0),
            (at("outcome"), WriteGrantRecording::Confirmed, 1),
            (at("agent_end"), WriteGrantRecording::Confirmed, 1),
        ] {
            for sync in [false, true] {
                let failing = if sync {
                    Kept {
                        fail_sync_at: Some(fail_at),
                        ..Kept::default()
                    }
                } else {
                    Kept {
                        fail_at: Some(fail_at),
                        ..Kept::default()
                    }
                };
                let mut recording = WriteGrantRecording::NotAttempted;
                let (result, dials) = session(&failing, &mut recording).await;
                let case = format!(
                    "record {fail_at} ({}), sync {sync}: {:?}",
                    events[fail_at],
                    result.as_ref().err()
                );
                let error_fits = match events[fail_at].as_str() {
                    "fs_grant" => matches!(result, Err(AgentError::GrantNotRecorded(_))),
                    "decision" => matches!(result, Err(AgentError::DecisionNotRecorded(_))),
                    "outcome" => matches!(result, Err(AgentError::OutcomeNotRecorded(_))),
                    "agent_end" => matches!(result, Err(AgentError::EndNotRecorded { .. })),
                    _ => false,
                };
                assert!(error_fits, "{case}");
                assert_eq!(recording, expected_recording, "{case}");
                assert_eq!(dials, expected_dials, "{case}");
            }
        }
    }

    /// Slice 3C-1 Round 1, P2-4 (category U): the write grant is said to be confirmed only
    /// after its record was confirmed. A session that went on to its first request (refused by
    /// the dial recorder) says so; one stopped by Ctrl-C already waiting before its grants, and
    /// one with no write grant, do not, though both are reports, not errors. (Round 2,
    /// P2-R2-3: the state is now the session's `WriteGrantRecording`, kept outside its result,
    /// in place of a field of the report; this test was renamed with it.)
    #[tokio::test]
    async fn the_write_grant_is_said_to_be_confirmed_only_after_its_confirmation() {
        let grant = grant();
        for (write, stopped_first, expected) in [
            (true, false, WriteGrantRecording::Confirmed),
            (true, true, WriteGrantRecording::NotAttempted),
            (false, false, WriteGrantRecording::NotAttempted),
        ] {
            let fixture = Fixture::new("write-grant-flag", &["notes.txt"]);
            fixture.write("notes.txt", b"unused");
            let workspace = fixture.admit("ws");
            let file = fixture.admit_file(&workspace, "notes.txt");
            let kept = Kept::default();
            let mut audit = log(&kept);
            let dial = Dial::recorder();
            let mut out: Vec<u8> = Vec::new();
            let mut recording = WriteGrantRecording::NotAttempted;
            let mut fs = read_run(&workspace, false, &file, read_file);
            if write {
                fs.write_grant = Some(WriteGrant {
                    id: file.id(),
                    recording: &mut recording,
                });
            }
            let cancel = async move {
                if !stopped_first {
                    std::future::pending::<()>().await;
                }
            };
            let report = tokio::time::timeout(
                SEAM_LIMIT,
                run_session(
                    new_id,
                    Some(fs),
                    Some(&grant),
                    &granted_config(),
                    &mut audit,
                    "m",
                    "task",
                    &Timeouts::DEFAULT,
                    &dial,
                    &AgentLimits::DEFAULT,
                    &mut out,
                    cancel,
                ),
            )
            .await
            .unwrap()
            .unwrap();
            let case = format!("write {write}, stopped first {stopped_first}");
            assert_eq!(recording, expected, "{case}");
            let capabilities: Vec<String> = kept
                .records()
                .iter()
                .filter(|record| record["event"] == "fs_grant")
                .map(|record| record["capability"].as_str().unwrap().to_owned())
                .collect();
            assert_eq!(
                capabilities.contains(&"write_file".to_owned()),
                expected == WriteGrantRecording::Confirmed,
                "{case}"
            );
            if stopped_first {
                assert_eq!(report.end, AgentEnd::Cancelled, "{case}");
                assert_eq!(kept.events(), ["agent_end"], "{case}");
                assert!(dial.attempts().is_empty(), "{case}");
            } else {
                assert_eq!(dial.attempts().len(), 1, "{case}");
            }
        }
    }

    /// Slice 3C-1: a write grant must name the file admitted for reading, in the same workspace,
    /// and come with a disclosure grant; otherwise nothing is recorded or dialled.
    #[tokio::test]
    async fn a_write_grant_for_another_file_or_without_disclosure_is_refused_before_any_record() {
        let grant = grant();
        let fixture = Fixture::new("write-grant-bind", &["a.txt", "b.txt"]);
        let workspace = fixture.admit("ws");
        let read_a = fixture.admit_file(&workspace, "a.txt");
        let read_b = fixture.admit_file(&workspace, "b.txt");
        let write_a = workspace.admit_write_file(&read_a).unwrap();
        let write_b = workspace.admit_write_file(&read_b).unwrap();
        for (write, disclose) in [(&write_b, Some(&grant)), (&write_a, None)] {
            let kept = Kept::default();
            let mut audit = log(&kept);
            let dial = Dial::recorder();
            let mut out: Vec<u8> = Vec::new();
            let mut recording = WriteGrantRecording::NotAttempted;
            let result = tokio::time::timeout(
                SEAM_LIMIT,
                run_read_session(
                    &granted_config(),
                    &mut audit,
                    "m",
                    "task",
                    &Timeouts::DEFAULT,
                    &dial,
                    &AgentLimits::DEFAULT,
                    &workspace,
                    false,
                    &read_a,
                    disclose,
                    Some((write, &mut recording)),
                    &mut out,
                    std::future::pending::<()>(),
                ),
            )
            .await
            .unwrap();
            assert!(
                matches!(result, Err(AgentError::WriteGrantNotBound)),
                "{:?}",
                result.err()
            );
            assert!(kept.events().is_empty());
            assert!(dial.attempts().is_empty());
            // Round 2, P2-R2-3: an error before the write grant was attempted.
            assert_eq!(recording, WriteGrantRecording::NotAttempted);
        }
    }

    /// Slice 3C-1 (category U, at the policy boundary): write proposals, before and after the
    /// read and the listing, are each denied with operation `none`, use neither allowance, and
    /// are never anything but a denial (there is no write permit to make).
    #[tokio::test]
    async fn write_proposals_are_denied_and_use_no_allowance() {
        let fixture = Fixture::new("write-no-allowance", &["notes.txt"]);
        let workspace = fixture.admit("ws");
        let file = fixture.admit_file(&workspace, "notes.txt");
        let mut session = FsSession::with_grants(&workspace, true, Some(&file));
        let at = |turn| ActionRef::new("0123456789abcdef0123456789abcdef-0", turn);
        let write = |path: &str| Action::WriteFile {
            path: path.to_owned(),
            content: "replacement".to_owned(),
        };
        let denied = |decision: FsDecision| {
            matches!(
                decision,
                FsDecision::Deny {
                    operation: crate::fs_policy::NO_OPERATION,
                    reason: crate::fs_policy::DENY_WRITE
                }
            )
        };
        for turn in 1..=3 {
            assert!(denied(decide(&mut session, &write("notes.txt"), at(turn))));
        }
        assert!(matches!(
            decide(&mut session, &read("notes.txt"), at(4)),
            FsDecision::AllowRead(_)
        ));
        for turn in 5..=7 {
            assert!(denied(decide(&mut session, &write("notes.txt"), at(turn))));
        }
        assert!(denied(decide(&mut session, &write("other.txt"), at(8))));
        assert!(matches!(
            decide(&mut session, &list_dot(), at(9)),
            FsDecision::Allow(_)
        ));
        assert!(denied(decide(&mut session, &write("notes.txt"), at(10))));
        // The read allowance was there exactly once: a second read is now denied as used.
        assert!(matches!(
            decide(&mut session, &read("notes.txt"), at(11)),
            FsDecision::Deny {
                reason: crate::fs_policy::DENY_ALREADY_READ,
                ..
            }
        ));
    }

    #[tokio::test]
    async fn a_read_withheld_at_the_release_boundary_gives_no_text_to_disclose() {
        // Ctrl-C (or the deadline) after the read's outcome is confirmed, in a session with a
        // disclosure grant: the step ends there, with no text for the history.
        let grant = grant();
        for by_deadline in [false, true] {
            let fixture = Fixture::new("withheld-grant", &["notes.txt"]);
            let secret = canary("withheld");
            fixture.write("notes.txt", secret.as_bytes());
            let workspace = fixture.admit("ws");
            let file = fixture.admit_file(&workspace, "notes.txt");
            let mut fs = read_run(&workspace, false, &file, read_file);
            let deadline = Instant::now() + Duration::from_millis(200);
            let kept = if by_deadline {
                Kept {
                    stall_until: Some((1, deadline.into_std() + Duration::from_millis(20))),
                    ..Kept::default()
                }
            } else {
                Kept {
                    signal_at: Some(1),
                    ..Kept::default()
                }
            };
            let mut audit = log(&kept);
            let (config, limits, dial) = (granted_config(), AgentLimits::DEFAULT, Dial::recorder());
            let mut session = session_for(
                &config,
                &limits,
                &dial,
                if by_deadline { deadline } else { later() },
            );
            session.grant = Some(&grant);
            session.boundary = BOUNDARY;
            let mut out: Vec<u8> = Vec::new();
            let mut display = Display::default();
            let mut report = AgentReport::new(AGENT, AgentEnd::RequestLimit);
            let cancel = CtrlCAfter(Arc::clone(&kept.signal));
            tokio::pin!(cancel);
            let step = tokio::time::timeout(
                SEAM_LIMIT,
                fs_step(
                    &session,
                    &mut audit,
                    &mut fs,
                    1,
                    &read("notes.txt"),
                    &mut out,
                    &mut display,
                    &mut report,
                    cancel.as_mut(),
                ),
            )
            .await
            .unwrap();
            let expected = if by_deadline {
                AgentEnd::SessionTimedOut
            } else {
                AgentEnd::Cancelled
            };
            assert!(
                matches!(&step, Ok(FsStep::Ended(end)) if *end == expected),
                "{by_deadline}"
            );
            assert!(report.read_withheld);
            assert!(out.is_empty());
            assert_eq!(kept.events(), ["fs_decision", "fs_outcome"]);
        }
    }
}
