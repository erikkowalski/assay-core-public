//! Whether a parsed model action may touch the workspace, and the objects that carry that
//! answer to the executor (Task 9, Slices 3A and 3B-1).
//!
//! **Four distinct things, four distinct types:**
//! 1. A **parsed action** (`protocol::Action`): what the model asked for, as data. Untrusted.
//! 2. A **policy decision** (`FsDecision`): `decide` compares the action with the operator's
//!    grant. An allow carries a `ListRootPermit`; it is not yet executable.
//! 3. A **confirmed audit decision** (`audit::AllowReceipt`): made only by `audit.rs`, and only
//!    after the `fs_decision` allow record for that permit was appended and synced.
//! 4. An **executable authorization** (`AuthorizedListRoot`): made only by
//!    `ListRootPermit::confirm`, from the permit and a receipt that match it exactly, together
//!    with the admitted workspace. The executor (`fs_exec::list_root`) accepts nothing else.
//!
//! **What the rule is in this slice.** Only `{"action":"list_files","path":"."}` can be allowed,
//! and only once per session: the second listing request is denied (and recorded). The path
//! must be exactly `"."`; nothing is normalized, so `"./"`, `""`, `".."`, `"/"` and every other
//! path are denied. Reading, writing and running commands are always denied. The model's words
//! cannot change any of this: the grant comes from the operator's command line, and `decide`
//! looks only at the action's kind and path.
//!
//! **What Rust's types establish, and what they do not.** Outside this module, no code can build
//! a `ListRootPermit` or an `AuthorizedListRoot` (their fields are private and there is no
//! public constructor); outside `audit.rs`, no code can build an `AllowReceipt`. None of them is
//! `Clone` or `Copy`, and each step takes the previous object by value, so each is used once.
//! So code elsewhere in the crate cannot reach the executor without going through `decide`, an
//! allow record and `confirm`. What the compiler does **not** establish: that `decide` applies
//! the right rule, that `audit.rs` makes a receipt only after a confirmed write, or that the
//! code in these modules is not changed to do otherwise. Those depend on this code being right,
//! on its tests and on review. Privacy is a guard against mistakes, not against a hostile edit.
//!
//! **Outside the crate (Slice 3A Round 1, P2-3).** `FsSession`, `decide`, `FsDecision`,
//! `ListRootPermit`, `AuthorizedListRoot` and `BindingError` are `pub(crate)`, and so are the
//! receipt, the `record_fs_*` methods of `audit.rs` and the whole of `fs_exec`. A program that
//! uses Assay Core as a library cannot make a session state of its own (and so cannot reset the
//! one-listing allowance), evaluate the policy, make a receipt or call the executor; its only
//! way to a listing is `agent::run_agent_in_workspace`, which records the grant, keeps one
//! `FsSession` for the whole conversation and records every decision and outcome. The fixed
//! reasons and `ActionRef` (a correlation label) stay public. This protects the supported
//! interfaces; it is not a boundary against code compiled into the program itself, which can
//! do anything the program can.
//!
//! **Slice 3B-1: reading one named file.** The same four steps, with their own types:
//! `FsDecision::AllowRead` carries a `ReadFilePermit` (session, request, action, operation
//! `read_file`, workspace identity, admitted-file identity and the exact granted path); only
//! `audit.rs` makes the matching `audit::ReadAllowReceipt`, after the read's allow record is
//! confirmed; and only `ReadFilePermit::confirm`, given that receipt, the same workspace and the
//! same `AdmittedFile`, makes the `AuthorizedReadFile` that `fs_exec::read_file` accepts. A
//! listing permit or receipt cannot become a read authorization, or the other way round: they
//! are different types, and no type here authorizes writing, running or disclosure. The rule:
//! a `read_file` action is allowed only when the operator granted a file (`--allow-read`), its
//! path is byte for byte the granted path (nothing is normalized, so `./a`, `a/`, `A` and
//! `b/../a` are denied as `DENY_READ_PATH`), and no read has been allowed yet in this session
//! (`DENY_ALREADY_READ`). The allowance is used up when the allow is decided: a read that then
//! fails, is cancelled or is abandoned does not give it back, and a denied wrong path does not
//! use it. Listing and reading have separate grants and separate allowances; without the
//! listing grant, a listing is denied with `DENY_LIST`. Without a read grant a read is denied
//! exactly as in Slice 3A (`DENY_READ`).
//!
//! **The allow record's action name comes from the permit** (P2-3): `decide` stores the parsed
//! action's protocol name in the permit, `record_fs_allow` writes that name (it takes no name of
//! its own) and copies it into the receipt, and `confirm` checks it again. A list-root permit can
//! only ever produce an allow record that says `list_files`.

use crate::audit::{AllowReceipt, ReadAllowReceipt};
use crate::protocol::Action;
use crate::workspace::{AdmittedFile, GrantedPath, ProtectedFiles, ResourceId, Workspace};
use std::fmt;
use std::os::fd::OwnedFd;
use std::sync::Arc;

/// The listing operation (Slice 3A), as written in the audit log.
pub const LIST_ROOT: &str = "list_root";
/// The reading operation (Slice 3B-1), as written in the audit log.
pub const READ_FILE: &str = "read_file";
/// The write grant's capability word in its `fs_grant` record (Slice 3C-1). It records the
/// operator's grant only: `decide` never allows writing in this checkpoint, whatever was
/// granted, so no decision or outcome ever carries it as an operation.
pub const WRITE_FILE: &str = "write_file";
/// The operation word for an action that names no filesystem operation Assay offers.
pub const NO_OPERATION: &str = "none";

/// The fixed reasons a filesystem request is denied (written in the audit log and shown
/// locally, never sent to the model).
pub const DENY_PATH: &str = "only the workspace itself (\".\") may be listed";
pub const DENY_ALREADY_LISTED: &str = "the one listing of this session was already attempted";
pub const DENY_READ: &str = "reading files is not available";
pub const DENY_WRITE: &str = "writing files is not available";
pub const DENY_COMMAND: &str = "running commands is not available";
pub const DENY_NOT_FILESYSTEM: &str = "not a filesystem action";
/// Slice 3B-1: a listing in a session whose operator granted only reading.
pub const DENY_LIST: &str = "listing the workspace was not granted in this session";
/// Slice 3B-1: any path other than the operator's exact `--allow-read` text.
pub const DENY_READ_PATH: &str = "only the file the operator named may be read, by its exact path";
/// Slice 3B-1: a second read in the same session.
pub const DENY_ALREADY_READ: &str = "the one read of this session was already attempted";

/// Correlation labels for one model-requested action: the session, the request (turn) and the
/// action. Labels, never credentials: nothing checks them as proof of anything.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ActionRef {
    agent_id: String,
    turn: u32,
    request_id: String,
    action_id: String,
}

impl ActionRef {
    /// The action of `turn` in session `agent_id`. The request id is `<agent_id>-<turn>`, as for
    /// every agent request; the action id adds `:1` (one action per turn; a colon never occurs
    /// in a session id).
    pub fn new(agent_id: &str, turn: u32) -> Self {
        let request_id = format!("{agent_id}-{turn}");
        Self {
            agent_id: agent_id.to_owned(),
            turn,
            action_id: format!("{request_id}:1"),
            request_id,
        }
    }

    pub fn agent_id(&self) -> &str {
        &self.agent_id
    }

    pub fn turn(&self) -> u32 {
        self.turn
    }

    pub fn request_id(&self) -> &str {
        &self.request_id
    }

    pub fn action_id(&self) -> &str {
        &self.action_id
    }
}

/// One session's filesystem state: the operator's workspace and grants, and whether the one
/// listing and the one read have been used. Made by the agent loop, once per session. The two
/// allowances are separate: using one never uses, or restores, the other.
pub(crate) struct FsSession<'w> {
    workspace: &'w Workspace,
    /// `--allow list-root` was given.
    list_root: bool,
    /// `--allow-read`: the admitted file, if one was named.
    read: Option<&'w AdmittedFile>,
    listing_used: bool,
    read_used: bool,
}

impl<'w> FsSession<'w> {
    /// A session with only the listing grant (Slice 3A).
    pub(crate) fn new(workspace: &'w Workspace) -> Self {
        Self::with_grants(workspace, true, None)
    }

    /// A session with the operator's grants: the listing, the read of one admitted file, or
    /// both.
    pub(crate) fn with_grants(
        workspace: &'w Workspace,
        list_root: bool,
        read: Option<&'w AdmittedFile>,
    ) -> Self {
        Self {
            workspace,
            list_root,
            read,
            listing_used: false,
            read_used: false,
        }
    }

    pub(crate) fn read_grant(&self) -> Option<&'w AdmittedFile> {
        self.read
    }

    pub(crate) fn lists(&self) -> bool {
        self.list_root
    }

    pub(crate) fn workspace(&self) -> &'w Workspace {
        self.workspace
    }
}

/// The policy's answer.
#[derive(Debug)]
pub(crate) enum FsDecision {
    /// Listing allowed, once the allow record is confirmed.
    Allow(ListRootPermit),
    /// Reading the admitted file allowed, once its allow record is confirmed (Slice 3B-1).
    AllowRead(ReadFilePermit),
    /// Denied: the operation word and a fixed reason, both Assay's own.
    Deny {
        operation: &'static str,
        reason: &'static str,
    },
}

/// Decides one parsed action. An allow uses up that operation's one attempt at once, so a
/// second request is denied even if the first never ran, failed or was abandoned. A denial
/// (a wrong path, for example) uses up nothing.
///
/// **Reading (Slice 3B-1):** allowed only if the operator named a file (`--allow-read`), only
/// if the model's path is **byte for byte** the operator's text (nothing is normalized: `./a`,
/// `a//b`, another letter case or Unicode form are all denied, even where macOS would open the
/// same file), and only once. The decision never looks at the file or its contents.
pub(crate) fn decide(session: &mut FsSession<'_>, action: &Action, at: ActionRef) -> FsDecision {
    let deny = |operation, reason| FsDecision::Deny { operation, reason };
    match action {
        Action::ListFiles { .. } if !session.list_root => deny(NO_OPERATION, DENY_LIST),
        Action::ListFiles { path } if path.as_str() != "." => deny(LIST_ROOT, DENY_PATH),
        Action::ListFiles { .. } if session.listing_used => deny(LIST_ROOT, DENY_ALREADY_LISTED),
        Action::ListFiles { .. } => {
            session.listing_used = true;
            FsDecision::Allow(ListRootPermit {
                at,
                kind: action.kind(),
                resource: session.workspace.id(),
            })
        }
        Action::ReadFile { path } => match session.read {
            None => deny(NO_OPERATION, DENY_READ),
            Some(file) if path.as_bytes() != file.path().as_str().as_bytes() => {
                deny(READ_FILE, DENY_READ_PATH)
            }
            Some(_) if session.read_used => deny(READ_FILE, DENY_ALREADY_READ),
            Some(file) => {
                session.read_used = true;
                FsDecision::AllowRead(ReadFilePermit {
                    at,
                    kind: action.kind(),
                    workspace: session.workspace.id(),
                    file: file.id(),
                    path: file.path().clone(),
                })
            }
        },
        Action::WriteFile { .. } => deny(NO_OPERATION, DENY_WRITE),
        Action::RunCommand { .. } => deny(NO_OPERATION, DENY_COMMAND),
        Action::Finish { .. } => deny(NO_OPERATION, DENY_NOT_FILESYSTEM),
    }
}

/// A policy allow for listing the workspace, for one action, before its record is confirmed.
/// Not executable: it becomes so only through `confirm`.
#[derive(Debug)]
pub(crate) struct ListRootPermit {
    at: ActionRef,
    /// The parsed action's protocol name (always `list_files`: no other action is allowed).
    kind: &'static str,
    resource: ResourceId,
}

impl ListRootPermit {
    pub(crate) fn action(&self) -> &ActionRef {
        &self.at
    }

    /// The protocol name of the action this permit allows, for its allow record.
    pub(crate) fn kind(&self) -> &'static str {
        self.kind
    }

    pub(crate) fn resource(&self) -> ResourceId {
        self.resource
    }

    pub(crate) fn operation(&self) -> &'static str {
        LIST_ROOT
    }

    /// Turns this permit into an executable authorization, if `receipt` confirms an allow for
    /// exactly this action (ids and name), this operation and this resource, and `workspace` is
    /// that resource. The permit and the receipt are used up either way.
    pub(crate) fn confirm(
        self,
        receipt: AllowReceipt,
        workspace: &Workspace,
    ) -> Result<AuthorizedListRoot, BindingError> {
        if receipt.action() != &self.at || receipt.kind() != self.kind {
            return Err(BindingError::Action);
        }
        if receipt.operation() != LIST_ROOT {
            return Err(BindingError::Operation);
        }
        if receipt.resource() != self.resource || workspace.id() != self.resource {
            return Err(BindingError::Resource);
        }
        Ok(AuthorizedListRoot {
            at: self.at,
            resource: self.resource,
            directory: workspace.directory(),
            receipt,
        })
    }
}

/// Why a receipt did not match its permit (no authorization was made).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum BindingError {
    Action,
    Operation,
    Resource,
    /// Slice 3B-1: a different file, or a file admitted in another workspace.
    File,
    /// Slice 3B-1: the permit's path is not the admitted file's path.
    Path,
}

impl fmt::Display for BindingError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Action => "the confirmed decision is for a different action",
            Self::Operation => "the confirmed decision is for a different operation",
            Self::Resource => "the confirmed decision is for a different directory",
            Self::File => "the confirmed decision is for a different file",
            Self::Path => "the confirmed decision is for a different path",
        })
    }
}

/// Executable authorization to list the top level of the admitted workspace, once. It binds the
/// session, request and action ids, the list-root operation, the open directory and the
/// receipt of the confirmed allow. The executor takes it by value.
#[derive(Debug)]
pub(crate) struct AuthorizedListRoot {
    // `at` and `receipt` travel with the authorization so it carries its own proof; the
    // executor needs only the directory and the identity, and only the tests read these two.
    #[cfg_attr(not(test), allow(dead_code))]
    at: ActionRef,
    resource: ResourceId,
    directory: Arc<OwnedFd>,
    #[cfg_attr(not(test), allow(dead_code))]
    receipt: AllowReceipt,
}

impl AuthorizedListRoot {
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn action(&self) -> &ActionRef {
        &self.at
    }

    pub(crate) fn resource(&self) -> ResourceId {
        self.resource
    }

    /// The receipt this authorization was made from.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn receipt(&self) -> &AllowReceipt {
        &self.receipt
    }

    /// The admitted directory: the only thing the executor can list.
    pub(crate) fn directory(&self) -> &OwnedFd {
        &self.directory
    }
}

/// A policy allow for reading the admitted file, for one action, before its record is confirmed
/// (Slice 3B-1). It binds the session, request and action (`at`), the action's protocol name,
/// the read operation, the workspace, the admitted file's identity and the operator's exact
/// path. Not executable: it becomes so only through `confirm`. Not `Clone` or `Copy`.
#[derive(Debug)]
pub(crate) struct ReadFilePermit {
    at: ActionRef,
    /// The parsed action's protocol name (always `read_file`).
    kind: &'static str,
    workspace: ResourceId,
    file: ResourceId,
    path: GrantedPath,
}

impl ReadFilePermit {
    pub(crate) fn action(&self) -> &ActionRef {
        &self.at
    }

    pub(crate) fn kind(&self) -> &'static str {
        self.kind
    }

    pub(crate) fn operation(&self) -> &'static str {
        READ_FILE
    }

    pub(crate) fn workspace(&self) -> ResourceId {
        self.workspace
    }

    pub(crate) fn file(&self) -> ResourceId {
        self.file
    }

    /// Turns this permit into an executable authorization, if `receipt` confirms an allow for
    /// exactly this action (ids and name), the read operation, this workspace and this file, and
    /// `workspace` and `file` are those same resources, with `file` admitted under this exact
    /// path. The permit and the receipt are used up either way.
    pub(crate) fn confirm(
        self,
        receipt: ReadAllowReceipt,
        workspace: &Workspace,
        file: &AdmittedFile,
    ) -> Result<AuthorizedReadFile, BindingError> {
        if receipt.action() != &self.at || receipt.kind() != self.kind {
            return Err(BindingError::Action);
        }
        if receipt.operation() != READ_FILE {
            return Err(BindingError::Operation);
        }
        if receipt.workspace() != self.workspace || workspace.id() != self.workspace {
            return Err(BindingError::Resource);
        }
        if receipt.file() != self.file
            || file.id() != self.file
            || file.workspace_id() != self.workspace
        {
            return Err(BindingError::File);
        }
        if file.path() != &self.path {
            return Err(BindingError::Path);
        }
        Ok(AuthorizedReadFile {
            at: self.at,
            workspace_id: self.workspace,
            workspace: workspace.directory(),
            file_id: self.file,
            file: file.descriptor(),
            path: self.path,
            protected: file.protected().clone(),
            receipt,
        })
    }
}

/// Executable authorization to read the admitted file, once (Slice 3B-1). It carries the
/// **descriptor opened at admission** (the only thing the executor reads from), the held
/// workspace descriptor and the operator's path (used only to check that the path still leads
/// to that same file, never to open it for reading), the identities, the protected files and
/// the receipt of the confirmed allow. The executor (`fs_exec::read_file`) takes it by value.
#[derive(Debug)]
pub(crate) struct AuthorizedReadFile {
    #[cfg_attr(not(test), allow(dead_code))]
    at: ActionRef,
    workspace_id: ResourceId,
    workspace: Arc<OwnedFd>,
    file_id: ResourceId,
    file: Arc<OwnedFd>,
    path: GrantedPath,
    protected: ProtectedFiles,
    #[cfg_attr(not(test), allow(dead_code))]
    receipt: ReadAllowReceipt,
}

impl AuthorizedReadFile {
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn action(&self) -> &ActionRef {
        &self.at
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn receipt(&self) -> &ReadAllowReceipt {
        &self.receipt
    }

    pub(crate) fn workspace_id(&self) -> ResourceId {
        self.workspace_id
    }

    pub(crate) fn workspace(&self) -> &OwnedFd {
        &self.workspace
    }

    pub(crate) fn file_id(&self) -> ResourceId {
        self.file_id
    }

    /// The descriptor opened at admission: the only thing that is read.
    pub(crate) fn file(&self) -> &OwnedFd {
        &self.file
    }

    pub(crate) fn path(&self) -> &GrantedPath {
        &self.path
    }

    pub(crate) fn protected(&self) -> &ProtectedFiles {
        &self.protected
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn action_ids_extend_the_request_id() {
        let at = ActionRef::new("0123456789abcdef0123456789abcdef-2a", 3);
        assert_eq!(at.request_id(), "0123456789abcdef0123456789abcdef-2a-3");
        assert_eq!(at.action_id(), "0123456789abcdef0123456789abcdef-2a-3:1");
        assert_eq!(at.turn(), 3);
        assert_eq!(at.agent_id(), "0123456789abcdef0123456789abcdef-2a");
    }

    #[test]
    fn every_deny_reason_is_short_and_fixed() {
        for reason in [
            DENY_PATH,
            DENY_ALREADY_LISTED,
            DENY_READ,
            DENY_WRITE,
            DENY_COMMAND,
            DENY_NOT_FILESYSTEM,
            DENY_LIST,
            DENY_READ_PATH,
            DENY_ALREADY_READ,
        ] {
            assert!(!reason.is_empty() && reason.len() < 80, "{reason}");
            assert!(!reason.chars().any(char::is_control));
        }
    }
}
