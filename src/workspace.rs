//! The operator's workspace grant for `assay agent --workspace DIR --allow list-root` (Task 9,
//! Slice 3A).
//!
//! **What admission does.** It opens the directory the operator named, checks the directory
//! that was actually opened, and keeps that open directory as the session's one filesystem
//! resource. The model never reaches this module: the path comes only from the operator's
//! command line, which is trusted to *select* the workspace. What the workspace contains is not
//! trusted.
//!
//! **The steps, in order** (any failure refuses; nothing falls back to another mode):
//! 1. Trailing slashes and trailing `.` components are dropped, repeatedly, so the last
//!    component is looked at as itself: `link/`, `link/.` and `link//././` would otherwise all
//!    mean "the directory the link points to", making the link an earlier component that step
//!    2 never looks at (Slice 3A Round 1, P1-2). Only a final component that is exactly `.` is
//!    dropped: `..`, a `.` in the middle of the path and names such as `a.` are kept as they
//!    are, and `.` on its own (the current directory) and `/` stay as they are.
//! 2. The last component is looked at without following it (`lstat`): a symbolic link is
//!    refused. Earlier components may be links (for example `/var`, which is `/private/var` on
//!    macOS); the operator chose that path.
//! 3. The directory is opened with `O_DIRECTORY | O_NOFOLLOW` (and `O_CLOEXEC`). `O_NOFOLLOW`
//!    refuses a last component that is a link at the moment of opening, so a link swapped in
//!    after step 2 is refused too.
//! 4. The **opened** directory is checked with `fstat`: a directory, not writable by group or
//!    others, owned by this process's effective user id (`geteuid`).
//! 5. Its parent folders are found by opening `..` again and again **from the opened
//!    directory**, never from the path text, and compared by identity (device and inode
//!    numbers) with the protected locations below. Identity, not spelling, so `/var` and
//!    `/private/var`, a different letter case on a case-insensitive volume, or a different
//!    Unicode normalization of the same name all compare equal.
//!
//! **Refused:** the filesystem root; the home directory and every folder above it; inside or
//! equal to a protected system location (`SYSTEM_SUBTREES`) or a protected folder in the home
//! directory (`HOME_SUBTREES`); a folder above a protected system location or `/Volumes`; a
//! folder that holds the config file or the audit log at any depth (looked at both where the
//! path names them and where they really are). A protected location that does not exist is
//! skipped. Any other error while checking refuses.
//!
//! **The resource is the open directory, not its path.** After admission, renaming the
//! directory does not change what is listed, and a different directory later placed at the
//! original path is never listed. If the directory is removed, the listing fails (Linux) or is
//! empty (observed on macOS).
//!
//! **Limits:**
//! - The mode bits show only the classic owner, group and other permissions. An access control
//!   list (ACL) can give other users write access that the mode bits do not show; the standard
//!   library and this check cannot see ACLs.
//! - Other processes of the same user can always change the workspace. That is outside the
//!   threat model: they already have the user's authority.
//! - The protected lists are short and named, not a complete catalogue of sensitive places, and
//!   a hard link to a protected file inside the workspace is not detected (only names are ever
//!   listed in this slice).
//! - The home directory is taken from `HOME` (operator-controlled). Without an absolute `HOME`
//!   that exists, admission refuses.
//! - Every check is an ordinary blocking call. The command line runs admission on a helper
//!   thread, bounded by `WORKSPACE_ADMIT_TIMEOUT` and raced against Ctrl-C.

use crate::audit::AuditLog;
use crate::config::Config;
use crate::sanitize::quote_bytes;
use rustix::fs::{
    AtFlags, FileType, Mode, OFlags, Stat, fcntl_setfl, fstat, lstat, open, openat, stat, statat,
};
use rustix::io::Errno;
use std::fmt;
use std::io;
use std::os::fd::OwnedFd;
use std::os::unix::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

/// How long admission may take, as one overall deadline (it is a handful of file calls).
pub const WORKSPACE_ADMIT_TIMEOUT: Duration = Duration::from_secs(5);

/// The most parent folders followed above any directory. A real path is far shorter; past
/// this, admission refuses rather than keep going.
const MAX_ANCESTRY: usize = 128;

/// System locations a workspace may not be inside of, or equal to (macOS). A workspace above
/// one of them is refused too.
pub const SYSTEM_SUBTREES: [&str; 12] = [
    "/System",
    "/Library",
    "/Applications",
    "/bin",
    "/sbin",
    "/usr",
    "/etc",
    "/dev",
    "/cores",
    "/opt",
    "/private/var/db",
    "/private/var/root",
];

/// A workspace may not be this folder or above it (a folder inside it is allowed).
const ABOVE_ONLY: [&str; 1] = ["/Volumes"];

/// Folders in the home directory a workspace may not be inside of, or equal to.
pub const HOME_SUBTREES: [&str; 3] = ["Library", ".ssh", ".gnupg"];

/// Which directory: its device and inode numbers, as `fstat` or `stat` reports them. A label
/// for comparison and for the audit log, not a credential.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResourceId {
    dev: u64,
    ino: u64,
}

impl ResourceId {
    pub fn dev(self) -> u64 {
        self.dev
    }

    pub fn ino(self) -> u64 {
        self.ino
    }

    /// macOS gives `st_dev` as a signed 32-bit number and `st_ino` as an unsigned 64-bit one;
    /// every identity in Assay is made here, the same way, so they compare correctly.
    pub(crate) fn of(status: &Stat) -> Self {
        Self {
            dev: status.st_dev as u64,
            ino: status.st_ino,
        }
    }

    /// The same two numbers from the standard library's metadata of an **open** file (an
    /// `fstat` of its descriptor). `MetadataExt::dev` converts `st_dev` exactly as `of` does
    /// (`as u64`), so the two forms compare equal for the same object (unit-tested).
    pub(crate) fn of_open_file(metadata: &std::fs::Metadata) -> Self {
        use std::os::unix::fs::MetadataExt;
        Self {
            dev: metadata.dev(),
            ino: metadata.ino(),
        }
    }
}

/// The path a protected resource (the config file, the audit log) is opened by, and looked up
/// by afterwards (Slice 3B-1 Round 2, P1). An absolute `path` is returned as it is. A relative
/// one is joined, byte for byte, to the working directory **now** (`getcwd`, which the standard
/// library's `current_dir` calls), so a later change of working directory cannot make a later
/// lookup name a different file. Nothing else is done to the path: no symbolic link is resolved,
/// no `.` or `..` component is removed or collapsed, and a trailing slash is kept, so the result
/// is looked up exactly as the relative path was from the working directory at that moment.
///
/// `None` when the path is empty (opening it fails anyway) or the working directory cannot be
/// read. The caller then opens `path` as given and records no identity for it, so a file read,
/// which needs one, refuses (`ProtectionUnknown`); `run`, `compare` and the other modes are
/// unaffected.
///
/// What it does not do: `getcwd` gives the directory's path at that moment. If a folder on that
/// path is renamed or replaced between `getcwd` and the open (microseconds, at startup), the
/// absolute path and the directory diverge; the open then uses the absolute path, so the file
/// opened and the path checked later are still the same text.
pub(crate) fn stable_lookup_path(path: &Path) -> Option<PathBuf> {
    if path.is_absolute() {
        return Some(path.to_path_buf());
    }
    if path.as_os_str().is_empty() {
        return None;
    }
    std::env::current_dir()
        .ok()
        .map(|directory| directory.join(path))
}

/// An admitted workspace: the open directory (the session's one filesystem resource), its
/// identity, and the operator's path as it is shown on the terminal. Its fields are private:
/// only `admit` and `admit_with_home` make one.
pub struct Workspace {
    directory: Arc<OwnedFd>,
    id: ResourceId,
    shown: String,
}

impl Workspace {
    /// The identity of the directory that was opened and checked.
    pub fn id(&self) -> ResourceId {
        self.id
    }

    /// The operator's path, quoted and escaped for a terminal (`quote_bytes`). Shown locally
    /// only; never recorded in the audit log and never sent to a model.
    pub fn shown(&self) -> &str {
        &self.shown
    }

    /// The open directory, shared with the executor's helper thread.
    pub(crate) fn directory(&self) -> Arc<OwnedFd> {
        Arc::clone(&self.directory)
    }
}

/// Why a workspace was refused. Each message is Assay's own text; a system error is shown only
/// as its kind.
#[derive(Debug, Clone, PartialEq)]
pub enum AdmitError {
    Empty,
    Missing,
    SymbolicLink,
    NotADirectory,
    WritableByOthers,
    NotOwnedByUser,
    FilesystemRoot,
    HomeOrAbove,
    Protected,
    HoldsConfigOrAudit,
    NoHome,
    /// A check could not be made, so the workspace is refused (what was being done, and the
    /// system's error kind).
    Unverifiable(&'static str, io::ErrorKind),
}

impl fmt::Display for AdmitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let text = match self {
            Self::Empty => "the workspace path is empty",
            Self::Missing => "the workspace does not exist",
            Self::SymbolicLink => "the workspace is a symbolic link; name the directory itself",
            Self::NotADirectory => "the workspace is not a directory",
            Self::WritableByOthers => "the workspace can be written by its group or by others",
            Self::NotOwnedByUser => "the workspace is not owned by the user running Assay",
            Self::FilesystemRoot => "the workspace is the filesystem root",
            Self::HomeOrAbove => "the workspace is the home directory or a folder above it",
            Self::Protected => "the workspace is, is inside, or is above a protected location",
            Self::HoldsConfigOrAudit => "the workspace holds the config file or the audit log",
            Self::NoHome => "the home directory is unknown (HOME must name an existing folder)",
            Self::Unverifiable(what, kind) => {
                return write!(
                    f,
                    "refused: the workspace could not be checked: cannot {what} ({kind})"
                );
            }
        };
        write!(f, "refused: {text}")
    }
}

/// Admits `path` for this session, with the home directory taken from `HOME`. `config` and
/// `audit_log` are the paths of the files Assay protects.
pub fn admit(path: &Path, config: &Path, audit_log: &Path) -> Result<Workspace, AdmitError> {
    let home = std::env::var_os("HOME")
        .map(PathBuf::from)
        .filter(|home| home.is_absolute())
        .ok_or(AdmitError::NoHome)?;
    admit_with_home(path, &home, config, audit_log)
}

/// `admit` with the home directory passed in (the operator's, or a test fixture's).
pub fn admit_with_home(
    path: &Path,
    home: &Path,
    config: &Path,
    audit_log: &Path,
) -> Result<Workspace, AdmitError> {
    // Step 1: the same text is used for `lstat`, `open` and the name shown.
    let named = root_entry(path)?;
    // Step 2: the last component as itself, before anything can resolve it.
    match lstat(named) {
        Ok(status) if FileType::from_raw_mode(status.st_mode) == FileType::Symlink => {
            return Err(AdmitError::SymbolicLink);
        }
        Ok(_) => {}
        Err(Errno::NOENT) => return Err(AdmitError::Missing),
        Err(error) => return Err(unverifiable("look at the workspace", error)),
    }
    // Step 3: open it, refusing a link that appeared since.
    let flags = OFlags::RDONLY | OFlags::DIRECTORY | OFlags::NOFOLLOW | OFlags::CLOEXEC;
    let directory = match open(named, flags, Mode::empty()) {
        Ok(directory) => directory,
        Err(Errno::LOOP) => return Err(AdmitError::SymbolicLink),
        Err(Errno::NOTDIR) => return Err(AdmitError::NotADirectory),
        Err(Errno::NOENT) => return Err(AdmitError::Missing),
        Err(error) => return Err(unverifiable("open the workspace", error)),
    };
    // Step 4: what was opened.
    let status = fstat(&directory).map_err(|error| unverifiable("look at the workspace", error))?;
    if FileType::from_raw_mode(status.st_mode) != FileType::Directory {
        return Err(AdmitError::NotADirectory);
    }
    let id = ResourceId::of(&status);

    // Step 5: where it is, by identity.
    let above = ancestry_of_directory(&directory)?;
    if above.len() == 1 {
        return Err(AdmitError::FilesystemRoot);
    }
    for place in SYSTEM_SUBTREES
        .iter()
        .map(PathBuf::from)
        .chain(HOME_SUBTREES.iter().map(|name| home.join(name)))
    {
        if let Some(place) = identity_if_present(&place)?
            && above.contains(&place)
        {
            return Err(AdmitError::Protected);
        }
    }
    match identity_if_present(home)? {
        None => return Err(AdmitError::NoHome),
        Some(_) => {
            if ancestry_of_path(home)?.contains(&id) {
                return Err(AdmitError::HomeOrAbove);
            }
        }
    }
    for place in SYSTEM_SUBTREES.iter().chain(ABOVE_ONLY.iter()) {
        let place = Path::new(place);
        if identity_if_present(place)?.is_some() && ancestry_of_path(place)?.contains(&id) {
            return Err(AdmitError::Protected);
        }
    }
    for file in [config, audit_log] {
        for folder in folders_holding(file)? {
            if ancestry_of_path(&folder)?.contains(&id) {
                return Err(AdmitError::HoldsConfigOrAudit);
            }
        }
    }

    // Checked last, so a protected place is reported as such even when it is not the user's.
    if status.st_mode & 0o022 != 0 {
        return Err(AdmitError::WritableByOthers);
    }
    if status.st_uid != rustix::process::geteuid().as_raw() {
        return Err(AdmitError::NotOwnedByUser);
    }
    Ok(Workspace {
        directory: Arc::new(directory),
        id,
        shown: quote_bytes(named.as_os_str().as_bytes()),
    })
}

fn unverifiable(what: &'static str, error: Errno) -> AdmitError {
    AdmitError::Unverifiable(what, io::Error::from(error).kind())
}

/// `path` without trailing slashes and without trailing components that are exactly `.`,
/// repeatedly, so its last component names the entry itself (`/` and `.` stay as they are).
/// Works on the raw bytes, so a name that is not UTF-8 is kept unchanged. Nothing else is
/// rewritten: `..` and every earlier component keep their meaning.
fn root_entry(path: &Path) -> Result<&Path, AdmitError> {
    let bytes = path.as_os_str().as_bytes();
    if bytes.is_empty() {
        return Err(AdmitError::Empty);
    }
    let mut end = bytes.len();
    loop {
        while end > 1 && bytes[end - 1] == b'/' {
            end -= 1;
        }
        // A last component that is exactly `.` (preceded by a slash): drop it, then its slash.
        if end >= 2 && bytes[end - 1] == b'.' && bytes[end - 2] == b'/' {
            end -= 1;
            continue;
        }
        break;
    }
    Ok(Path::new(std::ffi::OsStr::from_bytes(&bytes[..end])))
}

/// The identities of the opened directory and every folder above it, found by opening `..`
/// from the directory itself. The last one is the filesystem root (its `..` is itself).
fn ancestry_of_directory(directory: &OwnedFd) -> Result<Vec<ResourceId>, AdmitError> {
    let flags = OFlags::RDONLY | OFlags::DIRECTORY | OFlags::CLOEXEC;
    let look = |error| unverifiable("trace the workspace's parent folders", error);
    let mut chain = vec![ResourceId::of(&fstat(directory).map_err(look)?)];
    let mut current = openat(directory, "..", flags, Mode::empty()).map_err(look)?;
    for _ in 0..MAX_ANCESTRY {
        let id = ResourceId::of(&fstat(&current).map_err(look)?);
        if chain.last() == Some(&id) {
            return Ok(chain);
        }
        chain.push(id);
        current = openat(&current, "..", flags, Mode::empty()).map_err(look)?;
    }
    Err(AdmitError::Unverifiable(
        "trace the workspace's parent folders",
        io::ErrorKind::Other,
    ))
}

/// The identities of a trusted location (a protected place, the home directory, the folder of
/// the config or the audit log) and every folder above it. The location is resolved once to
/// its real path (`canonicalize`: every link and `..` resolved), whose folders are then its
/// real parents; each is looked at with `stat`. (Not `place/..`: that needs permission to
/// search `place` itself, which a protected folder such as `/private/var/root` refuses.) A link
/// above a trusted location that changes during admission could mislead this; such links are
/// the operator's or the system's.
fn ancestry_of_path(place: &Path) -> Result<Vec<ResourceId>, AdmitError> {
    let what = "trace a protected location's parent folders";
    let real = std::fs::canonicalize(place)
        .map_err(|error| AdmitError::Unverifiable(what, error.kind()))?;
    let mut chain = Vec::new();
    for folder in real.ancestors().take(MAX_ANCESTRY + 1) {
        chain.push(ResourceId::of(
            &stat(folder).map_err(|error| unverifiable(what, error))?,
        ));
    }
    if real.ancestors().count() > MAX_ANCESTRY + 1 {
        return Err(AdmitError::Unverifiable(what, io::ErrorKind::Other));
    }
    Ok(chain)
}

/// The identity of `place` (links followed), or `None` if it does not exist.
fn identity_if_present(place: &Path) -> Result<Option<ResourceId>, AdmitError> {
    match stat(place) {
        Ok(status) => Ok(Some(ResourceId::of(&status))),
        Err(Errno::NOENT) => Ok(None),
        Err(error) => Err(unverifiable("look at a protected location", error)),
    }
}

/// The folder a protected file is named in, and the folder it really is in (they differ when
/// the path goes through a link, or the file is one).
fn folders_holding(file: &Path) -> Result<[PathBuf; 2], AdmitError> {
    let named = match file.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent.to_path_buf(),
        _ => PathBuf::from("."),
    };
    let real = std::fs::canonicalize(file)
        .map_err(|error| AdmitError::Unverifiable("find the config or audit log", error.kind()))?;
    let real = real
        .parent()
        .map_or_else(|| PathBuf::from("/"), Path::to_path_buf);
    Ok([named, real])
}

// ---- Task 9, Slice 3B-1: the one file the operator names for reading ----
//
// **Admission is not a read.** `Workspace::admit_file` runs once, at the start, because the
// operator named the file on the command line (`--allow-read REL`). It walks to the file from
// the held workspace, opens it and looks at its metadata (`fstat`); it never reads a byte of
// its contents. It keeps the opened descriptor: that descriptor, not the path, is the file the
// session may read. Reading happens later, only for a model request that the policy allowed and
// whose allow record was confirmed (`fs_policy`, `fs_exec::read_file`).

/// Longest path `--allow-read` accepts, in bytes (the protocol's own path limit).
pub const MAX_READ_PATH_BYTES: usize = 1024;
/// Most components (names between slashes) in that path.
pub const MAX_READ_COMPONENTS: usize = 16;
/// Longest single component, in bytes.
pub const MAX_COMPONENT_BYTES: usize = 255;
/// Largest file that may be admitted or read, in bytes (metadata size and bytes actually read
/// are each checked against it).
pub const MAX_READ_BYTES: usize = 32 * 1024;

/// The operator's exact path for `--allow-read`, after the syntax checks below. Nothing is
/// rewritten: what is kept is the operator's text, and a model's request must match it byte for
/// byte.
///
/// Its debugging form shows only its length, so it cannot reach a diagnostic by accident.
#[derive(Clone, PartialEq, Eq)]
pub struct GrantedPath(String);

impl fmt::Debug for GrantedPath {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "GrantedPath({} bytes)", self.0.len())
    }
}

/// Why an `--allow-read` path was refused. Fixed text; the path itself is never repeated.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PathError {
    Empty,
    Absolute,
    TooLong,
    TooManyComponents,
    ComponentTooLong,
    EmptyComponent,
    DotComponent,
    ControlCharacter,
}

impl fmt::Display for PathError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Empty => "--allow-read needs a file path",
            Self::Absolute => {
                "--allow-read takes a path relative to the workspace, not one starting with /"
            }
            Self::TooLong => "--allow-read: the path is longer than 1024 bytes",
            Self::TooManyComponents => "--allow-read: the path has more than 16 parts",
            Self::ComponentTooLong => "--allow-read: a part of the path is longer than 255 bytes",
            Self::EmptyComponent => {
                "--allow-read: the path has an empty part (a doubled or trailing /)"
            }
            Self::DotComponent => "--allow-read: the path may not contain . or .. as a part",
            Self::ControlCharacter => "--allow-read: the path contains a control character",
        })
    }
}

impl GrantedPath {
    /// Checks the operator's text. Relative; not empty; at most `MAX_READ_PATH_BYTES` bytes and
    /// `MAX_READ_COMPONENTS` components of at most `MAX_COMPONENT_BYTES` bytes; no empty
    /// component (so no leading, doubled or trailing `/`); no `.` or `..` component; no control
    /// character.
    pub fn parse(text: &str) -> Result<Self, PathError> {
        if text.is_empty() {
            return Err(PathError::Empty);
        }
        if text.starts_with('/') {
            return Err(PathError::Absolute);
        }
        if text.len() > MAX_READ_PATH_BYTES {
            return Err(PathError::TooLong);
        }
        if text.chars().any(char::is_control) {
            return Err(PathError::ControlCharacter);
        }
        let mut count = 0;
        for component in text.split('/') {
            count += 1;
            if count > MAX_READ_COMPONENTS {
                return Err(PathError::TooManyComponents);
            }
            if component.is_empty() {
                return Err(PathError::EmptyComponent);
            }
            if component == "." || component == ".." {
                return Err(PathError::DotComponent);
            }
            if component.len() > MAX_COMPONENT_BYTES {
                return Err(PathError::ComponentTooLong);
            }
        }
        Ok(Self(text.to_owned()))
    }

    /// The operator's text, exactly as given.
    pub(crate) fn as_str(&self) -> &str {
        &self.0
    }

    /// Slice 3C-1: whether any part of the path is `.git` in any ASCII letter case (`.git`,
    /// `.GIT`, `.Git` and so on). A write path with such a part is refused. This is a narrow
    /// rule about the operator's path text only: it does not protect Git metadata reached any
    /// other way (another name for the same file, or a spelling that a file system treats as
    /// equal without being an ASCII case variant).
    pub fn has_git_component(&self) -> bool {
        self.0
            .split('/')
            .any(|part| part.eq_ignore_ascii_case(".git"))
    }

    /// The folders on the way, then the file's own name (never empty: `parse` refused that).
    fn split(&self) -> (Vec<&str>, &str) {
        let mut parts: Vec<&str> = self.0.split('/').collect();
        let last = parts.pop().unwrap_or("");
        (parts, last)
    }
}

/// The config file and the audit log **this program is actually using** (Slice 3B-1 Round 1,
/// P1): their stable lookup paths (`stable_lookup_path`: the absolute path each was opened by,
/// Round 2) and their **original identities**, read from the descriptors Assay used, not from a
/// later look at their paths. The config's comes from the descriptor its text was
/// read through (`Config::load`); the audit log's from the descriptor `AuditLog::open` opened
/// and keeps. Made only by `ProtectedResources::of`, which refuses (fails closed) when either is
/// unknown: a config not loaded from a file, or an audit log that is not a file Assay opened.
///
/// An original identity is not the same as what the path names now. If the config file is
/// renamed away after loading and another file put at its path, the original identity is still
/// the file that was read, and the path now names a different one; both are protected.
#[derive(Debug, Clone)]
pub struct ProtectedResources {
    paths: [PathBuf; 2],
    original: [ResourceId; 2],
}

/// Equal only when both original identities match **and** both paths are spelled the same,
/// byte for byte (Slice 3B-1 closeout P3). `PathBuf`'s own `==` compares path components, so it
/// would call `/a/./b` and `/a/b` equal; comparing `as_os_str()` keeps the conservative rule
/// that any other spelling is a different binding.
impl PartialEq for ProtectedResources {
    fn eq(&self, other: &Self) -> bool {
        self.original == other.original
            && self
                .paths
                .iter()
                .zip(&other.paths)
                .all(|(mine, theirs)| mine.as_os_str() == theirs.as_os_str())
    }
}

impl Eq for ProtectedResources {}

impl ProtectedResources {
    /// The resources behind `config` and `audit`, or `ProtectionUnknown`.
    pub fn of(config: &Config, audit: &AuditLog) -> Result<Self, FileAdmitError> {
        let (Some(config), Some((audit_path, audit_id))) = (config.source(), audit.origin()) else {
            return Err(FileAdmitError::ProtectionUnknown);
        };
        Ok(Self {
            paths: [config.path().to_path_buf(), audit_path.to_path_buf()],
            original: [config.id(), audit_id],
        })
    }
}

/// The protected resources as admission found them: their original identities (above), the
/// identities their paths had at admission, and the paths, looked at again at read time. A file
/// with any of these identities is never admitted or read.
#[derive(Debug, Clone)]
pub(crate) struct ProtectedFiles {
    resources: ProtectedResources,
    at_admission: [ResourceId; 2],
}

impl ProtectedFiles {
    /// Their paths' identities now (`stat` follows links, so this is the file itself, wherever
    /// the path leads). Any error is returned: the caller fails closed.
    pub(crate) fn identities_now(&self) -> Result<[ResourceId; 2], Errno> {
        let paths = &self.resources.paths;
        Ok([
            ResourceId::of(&stat(&paths[0])?),
            ResourceId::of(&stat(&paths[1])?),
        ])
    }

    /// Whether `id` is either resource as Assay opened it, or what either path named at
    /// admission.
    pub(crate) fn admitted_as(&self, id: ResourceId) -> bool {
        self.resources.original.contains(&id) || self.at_admission.contains(&id)
    }

    /// Whether these are exactly the resources `other` describes: the same original identities
    /// **and** the same lookup paths, spelled byte for byte the same (Slice 3B-1 Round 2, P1;
    /// closeout P3). Two different names for the same file do not match, even while they name
    /// the same inode: the paths are what the read-time check looks at, and two names can later
    /// lead to different files.
    pub(crate) fn protects(&self, other: &ProtectedResources) -> bool {
        self.resources == *other
    }
}

/// One admission's private mark (Slice 3C-1 Round 1, P2-1): a fresh allocation made by each
/// `Workspace::admit_file`, shared only with the `WritableFile` made from that admission. Two
/// marks are the same only if they are the same allocation (`Arc::ptr_eq`), so a write handle
/// says which read admission it came from, not just which inode it names. Nothing outside this
/// module can make, copy out or compare one.
struct Admission(Arc<()>);

impl Admission {
    fn new() -> Self {
        Self(Arc::new(()))
    }

    fn shared(&self) -> Self {
        Self(Arc::clone(&self.0))
    }

    fn is(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

/// The one file the operator named, admitted: the **opened descriptor** (the session's file
/// resource), its identity, the workspace it was found in, the operator's path and its size at
/// admission. Made only by `Workspace::admit_file`; its fields are private. It is not `Clone`:
/// each value is one admission, with its own private mark.
pub struct AdmittedFile {
    file: Arc<OwnedFd>,
    admission: Admission,
    id: ResourceId,
    workspace: ResourceId,
    path: GrantedPath,
    size: u64,
    protected: ProtectedFiles,
    shown: String,
}

impl fmt::Debug for AdmittedFile {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "AdmittedFile({:?})", self.id)
    }
}

impl AdmittedFile {
    /// The identity of the file that was opened and checked.
    pub fn id(&self) -> ResourceId {
        self.id
    }

    /// The identity of the workspace it was admitted in.
    pub fn workspace_id(&self) -> ResourceId {
        self.workspace
    }

    /// Its size when it was admitted (metadata only; it may change before it is read).
    pub fn size(&self) -> u64 {
        self.size
    }

    /// The operator's path, quoted and escaped for a terminal. Shown locally only; never
    /// recorded and never sent to a model.
    pub fn shown(&self) -> &str {
        &self.shown
    }

    pub(crate) fn path(&self) -> &GrantedPath {
        &self.path
    }

    pub(crate) fn descriptor(&self) -> Arc<OwnedFd> {
        Arc::clone(&self.file)
    }

    pub(crate) fn protected(&self) -> &ProtectedFiles {
        &self.protected
    }
}

/// Why the named file was refused at admission. Fixed text, without the path.
#[derive(Debug, Clone, PartialEq)]
pub enum FileAdmitError {
    Missing,
    SymbolicLink,
    NotADirectory,
    NotARegularFile,
    CrossesFilesystem,
    HardLinked,
    Protected,
    TooLarge,
    /// The object opened was not the one looked at a moment before (it was replaced).
    Changed,
    /// The workspace descriptor no longer leads to the admitted workspace.
    WorkspaceChanged,
    /// Which config file or audit log this program is using is not known (Round 1, P1).
    ProtectionUnknown,
    Unverifiable(&'static str, io::ErrorKind),
}

impl fmt::Display for FileAdmitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let text = match self {
            Self::Missing => "the file named by --allow-read does not exist in the workspace",
            Self::SymbolicLink => {
                "the file named by --allow-read is, or is reached through, a symbolic link"
            }
            Self::NotADirectory => {
                "a part of the --allow-read path before the file is not a folder"
            }
            Self::NotARegularFile => "the file named by --allow-read is not a regular file",
            Self::CrossesFilesystem => {
                "the --allow-read path leaves the workspace's volume (another file system is mounted on it)"
            }
            Self::HardLinked => {
                "the file named by --allow-read has more than one name (a hard link); such files are not read"
            }
            Self::Protected => "the file named by --allow-read is the config file or the audit log",
            Self::TooLarge => "the file named by --allow-read is larger than 32 KiB",
            Self::Changed => "the file named by --allow-read changed while it was being checked",
            Self::WorkspaceChanged => "the workspace changed before the file could be checked",
            Self::ProtectionUnknown => {
                "the config file and audit log this program is using could not both be identified, so they could not be protected"
            }
            Self::Unverifiable(what, kind) => {
                return write!(
                    f,
                    "refused: the file named by --allow-read could not be checked: cannot {what} ({kind})"
                );
            }
        };
        write!(f, "refused: {text}")
    }
}

/// How a walk from the workspace to a file's folder failed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum WalkError {
    Missing,
    SymbolicLink,
    NotADirectory,
    CrossesFilesystem,
    WorkspaceChanged,
    Io(Errno),
}

/// Opens the folder that holds `path`'s last component, starting from the held workspace
/// descriptor and never from path text: `.` of the held descriptor (checked to be the
/// workspace), then each folder component in turn, each opened relative to the one before with
/// `O_DIRECTORY | O_NOFOLLOW`, after a look that does not follow links. Each folder must be a
/// directory on the workspace's own device (a mounted volume is refused). Also returns the last
/// component.
///
/// Holding each opened folder means a later rename does not redirect the walk; it does not mean
/// the folder is still inside the workspace once the walk is done (a same-user process could
/// move it out meanwhile).
pub(crate) fn open_parent<'p>(
    workspace: &OwnedFd,
    workspace_id: ResourceId,
    path: &'p GrantedPath,
) -> Result<(OwnedFd, &'p str), WalkError> {
    let flags = OFlags::RDONLY | OFlags::DIRECTORY | OFlags::NOFOLLOW | OFlags::CLOEXEC;
    let mut folder = openat(workspace, ".", flags, Mode::empty()).map_err(walk_errno)?;
    if ResourceId::of(&fstat(&folder).map_err(WalkError::Io)?) != workspace_id {
        return Err(WalkError::WorkspaceChanged);
    }
    let (folders, last) = path.split();
    for name in folders {
        let seen = statat(&folder, name, AtFlags::SYMLINK_NOFOLLOW).map_err(walk_errno)?;
        match FileType::from_raw_mode(seen.st_mode) {
            FileType::Directory => {}
            FileType::Symlink => return Err(WalkError::SymbolicLink),
            _ => return Err(WalkError::NotADirectory),
        }
        let next = openat(&folder, name, flags, Mode::empty()).map_err(walk_errno)?;
        let status = fstat(&next).map_err(WalkError::Io)?;
        if FileType::from_raw_mode(status.st_mode) != FileType::Directory {
            return Err(WalkError::NotADirectory);
        }
        if status.st_dev as u64 != workspace_id.dev() {
            return Err(WalkError::CrossesFilesystem);
        }
        folder = next;
    }
    Ok((folder, last))
}

fn walk_errno(error: Errno) -> WalkError {
    match error {
        Errno::NOENT => WalkError::Missing,
        Errno::LOOP => WalkError::SymbolicLink,
        Errno::NOTDIR => WalkError::NotADirectory,
        other => WalkError::Io(other),
    }
}

impl Workspace {
    /// Admits the one file the operator named (`--allow-read`), for this session. See the
    /// comment above `MAX_READ_PATH_BYTES`. The steps, in order (any failure refuses):
    /// 1. Walk to its folder from the held workspace (`open_parent`).
    /// 2. Look at the last component without following it (`statat` with
    ///    `AT_SYMLINK_NOFOLLOW`): a link or anything but a regular file is refused here, so a
    ///    FIFO or device is normally never opened at all. This look is not relied on.
    /// 3. Open it relative to its folder with `O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_NOCTTY |
    ///    O_CLOEXEC`. These are safeguards for the case where something else was put there
    ///    after step 2: no link is followed, a FIFO's open does not wait for a writer, and a
    ///    terminal does not become the controlling terminal. They are not a guarantee that
    ///    opening an arbitrary replacement (a device, say) cannot block or have effects of its
    ///    own; step 4 refuses it afterwards but cannot undo what the open did, and the caller's
    ///    time limit bounds only how long Assay waits.
    /// 4. Check **what was opened** (`fstat`): a regular file, on the workspace's device, with
    ///    exactly one link, the same object step 2 saw, not one of the `protect` resources (by
    ///    their original identities, and by what their paths name now), and at most
    ///    `MAX_READ_BYTES` bytes.
    /// 5. Clear `O_NONBLOCK` (`fcntl` with `F_SETFL`), and keep the descriptor.
    ///
    /// Nothing is read from the file.
    pub fn admit_file(
        &self,
        path: &GrantedPath,
        protect: &ProtectedResources,
    ) -> Result<AdmittedFile, FileAdmitError> {
        let unverifiable =
            |what, error: Errno| FileAdmitError::Unverifiable(what, io::Error::from(error).kind());
        // The current-path check (kept from the first version): what the two paths name now.
        let at_admission = [
            ResourceId::of(
                &stat(&protect.paths[0])
                    .map_err(|error| unverifiable("look at the config file", error))?,
            ),
            ResourceId::of(
                &stat(&protect.paths[1])
                    .map_err(|error| unverifiable("look at the audit log", error))?,
            ),
        ];
        let protected = ProtectedFiles {
            resources: protect.clone(),
            at_admission,
        };
        // Step 1.
        let (folder, name) =
            open_parent(&self.directory, self.id, path).map_err(|error| match error {
                WalkError::Missing => FileAdmitError::Missing,
                WalkError::SymbolicLink => FileAdmitError::SymbolicLink,
                WalkError::NotADirectory => FileAdmitError::NotADirectory,
                WalkError::CrossesFilesystem => FileAdmitError::CrossesFilesystem,
                WalkError::WorkspaceChanged => FileAdmitError::WorkspaceChanged,
                WalkError::Io(error) => unverifiable("walk to the file", error),
            })?;
        // Step 2.
        let seen = match statat(&folder, name, AtFlags::SYMLINK_NOFOLLOW) {
            Ok(seen) => seen,
            Err(Errno::NOENT) => return Err(FileAdmitError::Missing),
            Err(error) => return Err(unverifiable("look at the file", error)),
        };
        match FileType::from_raw_mode(seen.st_mode) {
            FileType::RegularFile => {}
            FileType::Symlink => return Err(FileAdmitError::SymbolicLink),
            _ => return Err(FileAdmitError::NotARegularFile),
        }
        // Step 3.
        let flags =
            OFlags::RDONLY | OFlags::NOFOLLOW | OFlags::NONBLOCK | OFlags::NOCTTY | OFlags::CLOEXEC;
        let file = match openat(&folder, name, flags, Mode::empty()) {
            Ok(file) => file,
            Err(Errno::NOENT) => return Err(FileAdmitError::Missing),
            Err(Errno::LOOP) => return Err(FileAdmitError::SymbolicLink),
            // What macOS and Linux answer for a socket.
            Err(Errno::OPNOTSUPP | Errno::NXIO) => return Err(FileAdmitError::NotARegularFile),
            Err(error) => return Err(unverifiable("open the file", error)),
        };
        // Step 4.
        let status = fstat(&file).map_err(|error| unverifiable("look at the file", error))?;
        let id = ResourceId::of(&status);
        if FileType::from_raw_mode(status.st_mode) != FileType::RegularFile {
            return Err(FileAdmitError::NotARegularFile);
        }
        if id != ResourceId::of(&seen) {
            return Err(FileAdmitError::Changed);
        }
        if id.dev() != self.id.dev() {
            return Err(FileAdmitError::CrossesFilesystem);
        }
        if protected.admitted_as(id) {
            return Err(FileAdmitError::Protected);
        }
        if status.st_nlink != 1 {
            return Err(FileAdmitError::HardLinked);
        }
        let size = u64::try_from(status.st_size).unwrap_or(u64::MAX);
        if size > MAX_READ_BYTES as u64 {
            return Err(FileAdmitError::TooLarge);
        }
        // Step 5.
        fcntl_setfl(&file, OFlags::empty())
            .map_err(|error| unverifiable("prepare the file for reading", error))?;
        Ok(AdmittedFile {
            file: Arc::new(file),
            admission: Admission::new(),
            id,
            workspace: self.id,
            path: path.clone(),
            size,
            protected,
            shown: quote_bytes(path.as_str().as_bytes()),
        })
    }

    /// Slice 3C-1: admits the file already admitted for reading (`read`) a second time, for
    /// writing, **without writing anything**. Writing is not available in this checkpoint: the
    /// result only lets the operator's write grant name an object that was actually opened for
    /// writing and checked. The path, and the protected resources, are `read`'s own, so the two
    /// grants cannot name different paths. The steps, in order (any failure refuses):
    /// 1. `read` must have been admitted in this workspace, and its path must have no `.git`
    ///    part in any ASCII letter case (`GrantedPath::has_git_component`).
    /// 2. Walk to its folder again from the held workspace (`open_parent`), and look at the last
    ///    component without following it: a regular file, the same object as `read`, and
    ///    passing the write-access rule below. So a file that fails it is not opened at all.
    /// 3. Open it relative to that folder, write-only, with no-follow, non-blocking,
    ///    no-controlling-terminal and close-on-exec, as `admit_file` does for reading. It is
    ///    never opened to create, empty, add to the end of, or read and write the file.
    /// 4. Check **what was opened** (`fstat`): a regular file, the same object as `read` and as
    ///    `read`'s own descriptor looked at now, on the workspace's device, not one of the
    ///    protected resources (by their original identities, by what their paths named at
    ///    admission, and by what they name now), with exactly one link, at most `MAX_READ_BYTES`
    ///    bytes, and passing the write-access rule again.
    ///
    /// **The write-access rule (D10):** the file is owned by this process's effective user,
    /// has neither the set-user-id nor the set-group-id bit, and cannot be written by its group
    /// or by others. These are the classic mode bits and the owner only: an access control list
    /// or a file flag is not inspected, and an open descriptor does not show that a fresh open
    /// would be allowed later. A file the user may not write is refused at step 3, because the
    /// open itself fails.
    ///
    /// Nothing is read from or written to the file, and its permissions are not changed. The
    /// descriptor stays open in the returned `WritableFile`, which offers no way to use it.
    pub fn admit_write_file(&self, read: &AdmittedFile) -> Result<WritableFile, WriteAdmitError> {
        let unverifiable =
            |what, error: Errno| WriteAdmitError::Unverifiable(what, io::Error::from(error).kind());
        // Step 1.
        if read.workspace_id() != self.id {
            return Err(WriteAdmitError::NotInWorkspace);
        }
        if read.path().has_git_component() {
            return Err(WriteAdmitError::GitPath);
        }
        // Step 2.
        let (folder, name) =
            open_parent(&self.directory, self.id, read.path()).map_err(|error| match error {
                WalkError::Missing => WriteAdmitError::Missing,
                WalkError::SymbolicLink => WriteAdmitError::SymbolicLink,
                WalkError::NotADirectory => WriteAdmitError::NotADirectory,
                WalkError::CrossesFilesystem => WriteAdmitError::CrossesFilesystem,
                WalkError::WorkspaceChanged => WriteAdmitError::WorkspaceChanged,
                WalkError::Io(error) => unverifiable("walk to the file", error),
            })?;
        let seen = match statat(&folder, name, AtFlags::SYMLINK_NOFOLLOW) {
            Ok(seen) => seen,
            Err(Errno::NOENT) => return Err(WriteAdmitError::Missing),
            Err(error) => return Err(unverifiable("look at the file", error)),
        };
        match FileType::from_raw_mode(seen.st_mode) {
            FileType::RegularFile => {}
            FileType::Symlink => return Err(WriteAdmitError::SymbolicLink),
            _ => return Err(WriteAdmitError::NotARegularFile),
        }
        if ResourceId::of(&seen) != read.id() {
            return Err(WriteAdmitError::Changed);
        }
        write_access(&seen)?;
        // Step 3. The one write-only open in Assay (Slice 3C-1, reviewed): see the comment above.
        let flags =
            OFlags::WRONLY | OFlags::NOFOLLOW | OFlags::NONBLOCK | OFlags::NOCTTY | OFlags::CLOEXEC;
        let file = match openat(&folder, name, flags, Mode::empty()) {
            Ok(file) => file,
            Err(Errno::NOENT) => return Err(WriteAdmitError::Missing),
            Err(Errno::LOOP) => return Err(WriteAdmitError::SymbolicLink),
            Err(Errno::OPNOTSUPP | Errno::NXIO | Errno::ISDIR) => {
                return Err(WriteAdmitError::NotARegularFile);
            }
            Err(Errno::ACCESS | Errno::PERM | Errno::ROFS | Errno::TXTBSY) => {
                return Err(WriteAdmitError::NotWritable);
            }
            Err(error) => return Err(unverifiable("open the file for writing", error)),
        };
        // Step 4.
        let status = fstat(&file).map_err(|error| unverifiable("look at the file", error))?;
        let id = ResourceId::of(&status);
        if FileType::from_raw_mode(status.st_mode) != FileType::RegularFile {
            return Err(WriteAdmitError::NotARegularFile);
        }
        if id != read.id() {
            return Err(WriteAdmitError::Changed);
        }
        let held = fstat(&*read.descriptor())
            .map_err(|error| unverifiable("look at the file admitted for reading", error))?;
        if ResourceId::of(&held) != id {
            return Err(WriteAdmitError::Changed);
        }
        if id.dev() != self.id.dev() {
            return Err(WriteAdmitError::CrossesFilesystem);
        }
        let protected = read.protected();
        let now = protected
            .identities_now()
            .map_err(|error| unverifiable("look at the config file and audit log", error))?;
        if protected.admitted_as(id) || now.contains(&id) {
            return Err(WriteAdmitError::Protected);
        }
        if status.st_nlink != 1 {
            return Err(WriteAdmitError::HardLinked);
        }
        let size = u64::try_from(status.st_size).unwrap_or(u64::MAX);
        if size > MAX_READ_BYTES as u64 {
            return Err(WriteAdmitError::TooLarge);
        }
        write_access(&status)?;
        Ok(WritableFile {
            _descriptor: file,
            from: read.admission.shared(),
            id,
            workspace: self.id,
        })
    }
}

/// Slice 3C-1: the file admitted for reading, admitted again for writing: its write-only
/// descriptor, its identity, and the private mark of the read admission it was made from (Round
/// 1, P2-1). Made only by `Workspace::admit_write_file`.
///
/// It goes only with that read admission (`admitted_from`): another admission of the same inode,
/// under another spelling of its path or of the protected resources' paths, or a later
/// admission of the file at a new path, is a different admission, so the exact path, the
/// protected resources and their lookup paths it was checked against are always the ones of the
/// read admission it is offered with.
///
/// **It cannot be used to write.** Its descriptor is held only so that the write grant names an
/// object that was really opened for writing and checked; it is closed when this is dropped.
/// There is deliberately no method or field access that reaches the descriptor, and in this
/// checkpoint every `write_file` proposal is denied by policy (`fs_policy::decide`), whatever
/// was granted. Only the identity is used, to record the grant.
pub struct WritableFile {
    /// Held open and never used. The leading underscore says so; nothing reads it.
    _descriptor: OwnedFd,
    from: Admission,
    id: ResourceId,
    workspace: ResourceId,
}

impl fmt::Debug for WritableFile {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "WritableFile({:?})", self.id)
    }
}

impl WritableFile {
    /// The identity of the file that was opened for writing and checked (the same file as the
    /// one admitted for reading).
    pub fn id(&self) -> ResourceId {
        self.id
    }

    /// The identity of the workspace it was admitted in.
    pub fn workspace_id(&self) -> ResourceId {
        self.workspace
    }

    /// Whether this was made from exactly `read` (the same admission, not only the same file):
    /// the private marks are one allocation, and the identities agree.
    pub(crate) fn admitted_from(&self, read: &AdmittedFile) -> bool {
        self.from.is(&read.admission) && self.id == read.id && self.workspace == read.workspace
    }
}

/// The write-access rule (D10, Slice 3C-1) for a file about to be granted for writing.
fn write_access(status: &Stat) -> Result<(), WriteAdmitError> {
    write_access_of(
        status.st_uid,
        u32::from(status.st_mode),
        rustix::process::geteuid().as_raw(),
    )
}

/// The rule itself, on plain numbers (so a unit test can check an owner that a test cannot
/// create): owned by `euid`, no set-user-id or set-group-id bit, not writable by group or
/// others.
fn write_access_of(owner: u32, mode: u32, euid: u32) -> Result<(), WriteAdmitError> {
    if owner != euid {
        return Err(WriteAdmitError::NotOwnedByUser);
    }
    if mode & 0o6000 != 0 {
        return Err(WriteAdmitError::SetId);
    }
    if mode & 0o022 != 0 {
        return Err(WriteAdmitError::WritableByOthers);
    }
    Ok(())
}

/// Why the file could not be admitted for writing (Slice 3C-1). Fixed text, without the path.
#[derive(Debug, Clone, PartialEq)]
pub enum WriteAdmitError {
    /// The file admitted for reading belongs to another workspace.
    NotInWorkspace,
    /// A part of the path is `.git` in some ASCII letter case.
    GitPath,
    Missing,
    SymbolicLink,
    NotADirectory,
    NotARegularFile,
    CrossesFilesystem,
    HardLinked,
    Protected,
    TooLarge,
    /// Not the object admitted for reading, or it was replaced while being checked.
    Changed,
    WorkspaceChanged,
    NotOwnedByUser,
    /// The set-user-id or set-group-id bit is set.
    SetId,
    WritableByOthers,
    /// Opening it for writing was refused (permissions, a read-only volume, or a lock).
    NotWritable,
    Unverifiable(&'static str, io::ErrorKind),
}

impl fmt::Display for WriteAdmitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let text = match self {
            Self::NotInWorkspace => {
                "the file named by --allow-write was not admitted in this workspace"
            }
            Self::GitPath => {
                "the --allow-write path has a .git part (in any letter case); such paths are never granted for writing"
            }
            Self::Missing => "the file named by --allow-write does not exist in the workspace",
            Self::SymbolicLink => {
                "the file named by --allow-write is, or is reached through, a symbolic link"
            }
            Self::NotADirectory => {
                "a part of the --allow-write path before the file is not a folder"
            }
            Self::NotARegularFile => "the file named by --allow-write is not a regular file",
            Self::CrossesFilesystem => {
                "the --allow-write path leaves the workspace's volume (another file system is mounted on it)"
            }
            Self::HardLinked => {
                "the file named by --allow-write has more than one name (a hard link)"
            }
            Self::Protected => {
                "the file named by --allow-write is the config file or the audit log"
            }
            Self::TooLarge => "the file named by --allow-write is larger than 32 KiB",
            Self::Changed => {
                "the file named by --allow-write is not the file admitted for reading, or changed while it was being checked"
            }
            Self::WorkspaceChanged => "the workspace changed before the file could be checked",
            Self::NotOwnedByUser => {
                "the file named by --allow-write is not owned by the user running Assay"
            }
            Self::SetId => {
                "the file named by --allow-write has the set-user-id or set-group-id bit set"
            }
            Self::WritableByOthers => {
                "the file named by --allow-write can be written by its group or by others"
            }
            Self::NotWritable => {
                "the file named by --allow-write cannot be opened for writing (its permissions, a read-only volume or a lock)"
            }
            Self::Unverifiable(what, kind) => {
                return write!(
                    f,
                    "refused: the file named by --allow-write could not be checked: cannot {what} ({kind})"
                );
            }
        };
        write!(f, "refused: {text}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn granted_paths_are_strict_and_never_rewritten() {
        for good in ["a", "notes.txt", "src/a.rs", "a.b/c..d/.hidden", "dir/-x"] {
            assert_eq!(GrantedPath::parse(good).unwrap().as_str(), good);
        }
        let long_part = "a".repeat(MAX_COMPONENT_BYTES + 1);
        let too_long = "a/".repeat(MAX_READ_PATH_BYTES / 2 + 1);
        let too_many = vec!["a"; MAX_READ_COMPONENTS + 1].join("/");
        let most = vec!["a"; MAX_READ_COMPONENTS].join("/");
        assert!(GrantedPath::parse(&most).is_ok());
        assert!(GrantedPath::parse(&"a".repeat(MAX_COMPONENT_BYTES)).is_ok());
        for (bad, why) in [
            ("", PathError::Empty),
            ("/etc/passwd", PathError::Absolute),
            ("/", PathError::Absolute),
            (too_long.as_str(), PathError::TooLong),
            (too_many.as_str(), PathError::TooManyComponents),
            (long_part.as_str(), PathError::ComponentTooLong),
            ("a//b", PathError::EmptyComponent),
            ("a/", PathError::EmptyComponent),
            (".", PathError::DotComponent),
            ("./a", PathError::DotComponent),
            ("a/./b", PathError::DotComponent),
            ("..", PathError::DotComponent),
            ("a/../b", PathError::DotComponent),
            ("a\nb", PathError::ControlCharacter),
            ("a\u{1b}b", PathError::ControlCharacter),
        ] {
            assert_eq!(GrantedPath::parse(bad), Err(why), "{bad:?}");
            let text = why.to_string();
            assert!(text.starts_with("--allow-read"), "{text}");
        }
        // The debugging form shows only the length.
        let path = GrantedPath::parse("secret-name.txt").unwrap();
        assert_eq!(format!("{path:?}"), "GrantedPath(15 bytes)");
        assert_eq!(path.split(), (vec![], "secret-name.txt"));
        let nested = GrantedPath::parse("a/b/c").unwrap();
        assert_eq!(nested.split(), (vec!["a", "b"], "c"));
    }

    #[test]
    fn every_file_refusal_says_refused_and_names_no_path() {
        for error in [
            FileAdmitError::Missing,
            FileAdmitError::SymbolicLink,
            FileAdmitError::NotADirectory,
            FileAdmitError::NotARegularFile,
            FileAdmitError::CrossesFilesystem,
            FileAdmitError::HardLinked,
            FileAdmitError::Protected,
            FileAdmitError::TooLarge,
            FileAdmitError::Changed,
            FileAdmitError::WorkspaceChanged,
            FileAdmitError::ProtectionUnknown,
            FileAdmitError::Unverifiable("open the file", io::ErrorKind::PermissionDenied),
        ] {
            let text = error.to_string();
            assert!(text.starts_with("refused: "), "{text}");
            assert!(!text.contains('/'), "{text}");
        }
    }

    #[test]
    fn an_open_files_identity_is_the_same_whichever_way_it_is_read() {
        // Round 1, P1: the config's and audit log's identities come from the standard
        // library's metadata of their open descriptors; every other identity from `fstat` or
        // `stat` through `ResourceId::of`. Both must give equal values for one object, or the
        // protection would compare unlike numbers. (The current directory and a file in it.)
        let directory = std::fs::File::open(".").unwrap();
        assert_eq!(
            ResourceId::of_open_file(&directory.metadata().unwrap()),
            ResourceId::of(&fstat(&directory).unwrap())
        );
        let file = std::fs::File::open("Cargo.toml").unwrap();
        let by_metadata = ResourceId::of_open_file(&file.metadata().unwrap());
        assert_eq!(by_metadata, ResourceId::of(&fstat(&file).unwrap()));
        assert_eq!(by_metadata, ResourceId::of(&stat("Cargo.toml").unwrap()));
    }

    #[test]
    fn trailing_slashes_and_dots_are_dropped_but_the_root_and_dot_stay() {
        let strip = |text: &[u8]| {
            root_entry(Path::new(std::ffi::OsStr::from_bytes(text)))
                .map(|path| path.as_os_str().as_bytes().to_vec())
        };
        assert_eq!(strip(b"ws///"), Ok(b"ws".to_vec()));
        assert_eq!(strip(b"/a/b/"), Ok(b"/a/b".to_vec()));
        assert_eq!(strip(b"/"), Ok(b"/".to_vec()));
        assert_eq!(strip(b"//"), Ok(b"/".to_vec()));
        assert_eq!(strip(b""), Err(AdmitError::Empty));
        // Slice 3A Round 1, P1-2: trailing `.` components.
        assert_eq!(strip(b"alias/."), Ok(b"alias".to_vec()));
        assert_eq!(strip(b"alias//././"), Ok(b"alias".to_vec()));
        assert_eq!(strip(b"parent/linked/."), Ok(b"parent/linked".to_vec()));
        assert_eq!(strip(b"/."), Ok(b"/".to_vec()));
        assert_eq!(strip(b"/./."), Ok(b"/".to_vec()));
        assert_eq!(strip(b"."), Ok(b".".to_vec()));
        assert_eq!(strip(b"./"), Ok(b".".to_vec()));
        assert_eq!(strip(b"./."), Ok(b".".to_vec()));
        // Kept: `..`, a middle `.`, and names that only end or start with a dot.
        assert_eq!(strip(b"a/.."), Ok(b"a/..".to_vec()));
        assert_eq!(strip(b".."), Ok(b"..".to_vec()));
        assert_eq!(strip(b"a/./b"), Ok(b"a/./b".to_vec()));
        assert_eq!(strip(b"a/b."), Ok(b"a/b.".to_vec()));
        assert_eq!(strip(b"a/.b/"), Ok(b"a/.b".to_vec()));
        // Bytes that are not UTF-8 are kept as they are.
        assert_eq!(strip(b"w\xff/./"), Ok(b"w\xff".to_vec()));
    }

    #[test]
    fn the_filesystem_root_is_refused() {
        // Only opened and looked at (fstat and its `..`); nothing in it is listed.
        let home = std::env::temp_dir();
        let result = admit_with_home(Path::new("/"), &home, Path::new("/"), Path::new("/"));
        assert_eq!(result.err(), Some(AdmitError::FilesystemRoot));
    }

    #[test]
    fn every_refusal_says_refused_and_names_no_path() {
        for error in [
            AdmitError::Empty,
            AdmitError::Missing,
            AdmitError::SymbolicLink,
            AdmitError::NotADirectory,
            AdmitError::WritableByOthers,
            AdmitError::NotOwnedByUser,
            AdmitError::FilesystemRoot,
            AdmitError::HomeOrAbove,
            AdmitError::Protected,
            AdmitError::HoldsConfigOrAudit,
            AdmitError::NoHome,
            AdmitError::Unverifiable("open the workspace", io::ErrorKind::PermissionDenied),
        ] {
            let text = error.to_string();
            assert!(text.starts_with("refused: "), "{text}");
            assert!(!text.contains('/') || text.contains("HOME"), "{text}");
        }
    }

    #[test]
    fn a_git_part_in_any_ascii_case_is_found_anywhere_in_the_path() {
        for git in [
            ".git",
            ".GIT",
            ".Git",
            ".gIt",
            "a/.git",
            "a/.GIT/b",
            ".git/config",
            "x/y/.giT",
        ] {
            assert!(
                GrantedPath::parse(git).unwrap().has_git_component(),
                "{git}"
            );
        }
        for other in [
            "git",
            ".gitignore",
            "a.git",
            "x/.git2/y",
            "notes.txt",
            ".github/x",
            "\u{2024}git",
        ] {
            assert!(
                !GrantedPath::parse(other).unwrap().has_git_component(),
                "{other}"
            );
        }
    }

    #[test]
    fn the_write_access_rule_needs_the_owner_and_no_set_id_or_shared_write_bit() {
        // D10 on plain numbers: an owner other than the user cannot be made without root, so
        // that refusal is shown here only (evidence category U).
        assert_eq!(write_access_of(501, 0o100_644, 501), Ok(()));
        assert_eq!(write_access_of(501, 0o100_600, 501), Ok(()));
        assert_eq!(write_access_of(501, 0o100_444, 501), Ok(()));
        assert_eq!(
            write_access_of(0, 0o100_644, 501),
            Err(WriteAdmitError::NotOwnedByUser)
        );
        assert_eq!(
            write_access_of(502, 0o100_600, 501),
            Err(WriteAdmitError::NotOwnedByUser)
        );
        for setid in [0o104_644, 0o102_644, 0o106_600] {
            assert_eq!(
                write_access_of(501, setid, 501),
                Err(WriteAdmitError::SetId),
                "{setid:o}"
            );
        }
        for shared in [0o100_664, 0o100_646, 0o100_666, 0o100_620, 0o100_602] {
            assert_eq!(
                write_access_of(501, shared, 501),
                Err(WriteAdmitError::WritableByOthers),
                "{shared:o}"
            );
        }
    }

    #[test]
    fn every_write_refusal_says_refused_names_the_write_option_and_no_path() {
        for error in [
            WriteAdmitError::NotInWorkspace,
            WriteAdmitError::GitPath,
            WriteAdmitError::Missing,
            WriteAdmitError::SymbolicLink,
            WriteAdmitError::NotADirectory,
            WriteAdmitError::NotARegularFile,
            WriteAdmitError::CrossesFilesystem,
            WriteAdmitError::HardLinked,
            WriteAdmitError::Protected,
            WriteAdmitError::TooLarge,
            WriteAdmitError::Changed,
            WriteAdmitError::NotOwnedByUser,
            WriteAdmitError::SetId,
            WriteAdmitError::WritableByOthers,
            WriteAdmitError::NotWritable,
            WriteAdmitError::Unverifiable("open the file for writing", io::ErrorKind::Other),
        ] {
            let text = error.to_string();
            assert!(text.starts_with("refused: "), "{text}");
            assert!(text.contains("--allow-write"), "{text}");
            assert!(!text.contains('/'), "{text}");
        }
        let text = WriteAdmitError::WorkspaceChanged.to_string();
        assert!(text.starts_with("refused: "), "{text}");
    }

    #[test]
    fn the_two_admitted_descriptors_are_read_only_and_write_only_for_one_file() {
        // Slice 3C-1: what the descriptors were opened for, looked at directly (category U),
        // and that admitting for writing changes nothing about the file.
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let base = std::env::temp_dir().join(format!(
            "assay-unit-write-modes-{}-{nanos}",
            std::process::id()
        ));
        for folder in ["", "home", "ws"] {
            std::fs::create_dir(base.join(folder)).unwrap();
        }
        let (config_path, audit_path) = (base.join("assay.json"), base.join("audit.jsonl"));
        std::fs::write(&audit_path, b"").unwrap();
        std::fs::write(
            &config_path,
            serde_json::json!({"audit_log": audit_path, "models": {}}).to_string(),
        )
        .unwrap();
        let target = base.join("ws").join("notes.txt");
        std::fs::write(&target, b"unchanged text\n").unwrap();
        let before = std::fs::metadata(&target).unwrap();
        let workspace = admit_with_home(
            &base.join("ws"),
            &base.join("home"),
            &config_path,
            &audit_path,
        )
        .unwrap();
        let config = Config::load(&config_path).unwrap();
        let audit = AuditLog::open(&audit_path).unwrap();
        let protect = ProtectedResources::of(&config, &audit).unwrap();
        let read = workspace
            .admit_file(&GrantedPath::parse("notes.txt").unwrap(), &protect)
            .unwrap();
        let writable = workspace.admit_write_file(&read).unwrap();
        assert_eq!(writable.id(), read.id());
        assert_eq!(writable.workspace_id(), workspace.id());
        let mode = |flags: OFlags| flags & OFlags::RWMODE;
        assert_eq!(
            mode(rustix::fs::fcntl_getfl(&*read.descriptor()).unwrap()),
            OFlags::RDONLY
        );
        let write_flags = rustix::fs::fcntl_getfl(&writable._descriptor).unwrap();
        assert_eq!(mode(write_flags), OFlags::WRONLY);
        for never in [OFlags::APPEND, OFlags::CREATE, OFlags::TRUNC] {
            assert!(!write_flags.contains(never), "{never:?}");
        }
        drop(writable);
        drop(read);
        let after = std::fs::metadata(&target).unwrap();
        assert_eq!(std::fs::read(&target).unwrap(), b"unchanged text\n");
        assert_eq!(after.len(), before.len());
        assert_eq!(after.modified().unwrap(), before.modified().unwrap());
        use std::os::unix::fs::PermissionsExt;
        assert_eq!(after.permissions().mode(), before.permissions().mode());
        for file in [&target, &config_path, &audit_path] {
            std::fs::remove_file(file).unwrap();
        }
        for folder in ["ws", "home", ""] {
            std::fs::remove_dir(base.join(folder)).unwrap();
        }
    }

    #[test]
    fn a_resource_id_is_device_and_inode() {
        let here = stat(".").unwrap();
        let id = ResourceId::of(&here);
        assert_eq!(id.ino(), here.st_ino);
        assert_eq!(id.dev(), here.st_dev as u64);
    }
}
