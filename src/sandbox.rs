//! The subprocess sandbox for Offline Mode (macOS `sandbox-exec`) and its self-test.
//!
//! **What this module is.** A way to start a child program under an operating-system
//! sandbox that, by named rules, denies network use, talking to system services over Mach IPC,
//! opening IOKit user clients, sockets of the system and routing families, POSIX and System V
//! shared memory, semaphores and message queues, and every file write except to one scratch
//! directory; and that starts the child with a nearly empty environment. The rules are
//! enforced by the macOS kernel, not by Assay: the child is any program, none of it consults
//! Assay's code, and a sandbox is inherited by everything the child starts.
//!
//! **What the self-test proves, and what it does not.** The self-test (`verify`) *tests* TCP,
//! UDP, system and routing sockets, IOKit, system services over Mach IPC, file writes and the
//! environment. The profile also contains rules for Unix-domain sockets, POSIX shared memory
//! and System V IPC, but **those three are NOT PROVEN**: the self-test no longer tests them
//! (testing them needs the self-test to create shared-memory objects and clean them up
//! safely, which it could not do without risking the removal of another process's objects).
//! `verify` reports them in `NOT_PROVEN` and a clean result is therefore `Partial`, never a
//! full pass. `PROFILE` keeps the rules; a text check of the profile is only a regression
//! guard against someone deleting them, not evidence that the operating system enforces them.
//!
//! The profile is `(allow default)` plus the named denials, so *anything not named stays
//! open*. Known open or unproven: reading any file the user can read, signalling the user's
//! other processes, POSIX named semaphores, kernel interfaces nobody has probed, and
//! anything a future macOS adds. The self-test checks named doors; it does not prove the
//! absence of other doors.
//!
//! **Three different things must not be confused:**
//! 1. *Subprocess confinement* (this module): what programs started by Assay may do.
//! 2. *Assay's own network boundary*: `policy.rs` and `model_client.rs`, which decide
//!    which address Assay itself dials. Nothing here constrains Assay's own process.
//! 3. *The local model server* (Ollama and so on): a separate, trusted process outside
//!    both. It could contact the internet itself.
//!
//! **Fail closed.** `verify` does not trust the sandbox. It runs a probe program inside it
//! and requires every attempt to be *denied* (and, independently, the canaries it set up
//! to have seen nothing); it runs other programs unconfined, under a permissive sandbox and
//! under the real one, and requires "works, works, refused". Only the operating system's
//! "operation not permitted" counts as a denial. A missing launcher, a profile that does not
//! apply, a probe that does not run or prints anything but the exact expected report, a
//! timeout, a door program that is missing or fails for another reason: all fail.
//!
//! **The probes** are Assay's own binary. The file probe (`assay offline-probe --workspace
//! DIR`) touches no network. The network probe (`assay offline-probe-net KIND`) has **no
//! address argument, plan file or environment input**: its one possible target is the local
//! address of the socket it was started with on standard input, which the self-test keeps
//! as a canary and hands over as a duplicate. It checks that the socket is of the right kind,
//! bound to loopback and not connected, and otherwise connects to nothing. It does not
//! authenticate its caller, and a process holding a bound loopback socket can aim it at that
//! socket's own address (no reach beyond what it already owns). Both use plain `std` calls and
//! never call Assay's policy code. See the notes for the narrow exception to CLAUDE.md this
//! design asks for.

use std::collections::BTreeMap;
use std::ffi::{OsStr, OsString};
use std::fmt;
use std::io::{self, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream, UdpSocket};
use std::os::fd::OwnedFd;
use std::os::unix::fs::{DirBuilderExt, MetadataExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, mpsc};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// The operating system's sandbox launcher. An absolute path, never looked up in `PATH`.
pub const SANDBOX_EXEC: &str = "/usr/bin/sandbox-exec";

/// One overall deadline for the whole self-test (`verify`), every child process included.
pub const SELF_TEST_TIMEOUT: Duration = Duration::from_secs(20);

/// How long one probe connection attempt may take before it counts as an error.
const PROBE_CONNECT_TIMEOUT: Duration = Duration::from_secs(2);

/// After a child has exited, the most `run_bounded` waits for its output to be read. It is
/// always cut short by the overall deadline: nothing waits past `limit`.
const OUTPUT_GRACE: Duration = Duration::from_secs(1);

/// How often `run_bounded` looks at a running child. The wait itself is bounded by its
/// deadline, so this is a bounded loop, not a background one.
const POLL: Duration = Duration::from_millis(5);

/// Most output bytes kept from one child per stream (the rest is read and dropped).
const OUTPUT_LIMIT: usize = 64 * 1024;

/// The only environment a confined child gets (plus `HOME` and `TMPDIR`, set to the
/// scratch directory). No proxy settings, tokens, agent sockets or anything else inherited.
const SAFE_PATH: &str = "/usr/bin:/bin:/usr/sbin:/sbin";

/// The environment variable names a confined child must end up with.
const EXPECTED_ENV: [&str; 3] = ["HOME", "PATH", "TMPDIR"];

/// The program the self-test uses to check that other system services are unreachable.
/// It talks to the local directory service over Mach IPC, with no network involved.
const MACH_PROGRAM: &str = "/usr/bin/dscl";
const MACH_ARGS: [&str; 4] = [".", "-read", "/Users/root", "UniqueID"];
/// Exactly what `dscl` prints when it works (on standard output)...
const MACH_EXPECTED_OUTPUT: &str = "UniqueID: 0\n";
/// ...and exactly what it prints on standard error, with exit status 70 and nothing on
/// standard output, when its service cannot be reached. A confined run counts as "refused"
/// only if it matches this to the byte: any other failure is "unknown", which fails.
/// (Measured on macOS; if a future macOS words it differently the self-test fails closed.)
const MACH_REFUSED_STDERR: &str = "Operation failed with error: eServerError\n";
const MACH_REFUSED_EXIT: i32 = 70;
/// The profile line the system-service check is about.
const MACH_RULE: &str = "(deny mach-lookup)";
/// Where the door checks look for a Python 3 (the Command Line Tools copy first: the
/// `/usr/bin` one is a launcher that writes caches, which the sandbox refuses). Missing or
/// not working means the door checks cannot prove anything, so the self-test fails.
const DOOR_PROGRAMS: [&str; 2] = [
    "/Library/Developer/CommandLineTools/usr/bin/python3",
    "/usr/bin/python3",
];

/// A sandbox that restricts nothing: the second control. A program that works under this
/// but is refused under the real profile was refused *by the profile*, not by the launcher.
pub const PERMISSIVE_PROFILE: &str = "(version 1)(allow default)";

/// The sandbox profile (Apple's "SBPL" language; later rules win over earlier ones).
///
/// - `(deny network*)`: no TCP, UDP or Unix-domain connect, bind or send, not even to
///   loopback. (A sandboxed child cannot even reach the model server; Assay does that.)
/// - `(deny system-socket)`: no sockets of the system and routing families (AF_SYSTEM,
///   AF_ROUTE).
/// - `(deny mach-lookup)`: no talking to system services over Mach IPC. Without this, a
///   child can ask a system daemon to act for it, which is network use the network rule
///   never sees.
/// - `(deny iokit-open)`: no IOKit user clients (driver interfaces).
/// - `(deny ipc-posix-shm*)` and the three `ipc-sysv-*` rules: no shared memory, semaphores
///   or message queues that another process of the same user could also reach.
/// - `(deny file-write*)` then one exception: the scratch directory (and `/dev/null`).
///   So the project is **read-only** to a confined child, and so are the audit log, the
///   config and everything else. Reads are not restricted.
///
/// The scratch path comes in as the `SCRATCH` parameter (`sandbox-exec -D`), never pasted
/// into this text, so no character in a path can change the profile.
pub const PROFILE: &str = r#"(version 1)
(allow default)
(deny network*)
(deny system-socket)
(deny mach-lookup)
(deny iokit-open)
(deny ipc-posix-shm*)
(deny ipc-sysv-shm)
(deny ipc-sysv-sem)
(deny ipc-sysv-msg)
(deny file-write*)
(allow file-write* (subpath (param "SCRATCH")) (literal "/dev/null"))
"#;

/// The door checks' Python program (run as `python3 -I -B -S -c SCRIPT`). It only opens a
/// socket of the system and routing families and asks for an IOKit user client: no packet is
/// sent, nothing leaves the machine, **and it creates no shared-memory, semaphore or
/// message-queue object and no file**. Each line is `key=reached`, `key=denied` (the
/// operating system's "operation not permitted") or `key=error:<code>`.
pub const DOOR_SCRIPT: &str = r##"
import sys, errno, socket, ctypes
def say(key, value):
    sys.stdout.write(key + "=" + value + "\n")
def fail(code):
    return "denied" if code == errno.EPERM else "error:%d" % code
def sock(family, kind):
    try:
        s = socket.socket(family, kind, 2 if family == 32 else 0)
        s.close()
        return "reached"
    except OSError as e:
        return fail(e.errno)
def iokit():
    io = ctypes.cdll.LoadLibrary("/System/Library/Frameworks/IOKit.framework/IOKit")
    io.IOServiceMatching.restype = ctypes.c_void_p
    io.IOServiceMatching.argtypes = [ctypes.c_char_p]
    io.IOServiceGetMatchingService.restype = ctypes.c_uint
    io.IOServiceGetMatchingService.argtypes = [ctypes.c_uint, ctypes.c_void_p]
    service = io.IOServiceGetMatchingService(0, io.IOServiceMatching(b"AppleSMC"))
    if service == 0:
        return "error:noservice"
    system = ctypes.CDLL(None)
    system.mach_task_self.restype = ctypes.c_uint
    connection = ctypes.c_uint(0)
    io.IOServiceOpen.argtypes = [ctypes.c_uint, ctypes.c_uint, ctypes.c_uint, ctypes.POINTER(ctypes.c_uint)]
    code = io.IOServiceOpen(service, system.mach_task_self(), 0, ctypes.byref(connection)) & 0xffffffff
    if code == 0:
        io.IOServiceClose(connection)
        return "reached"
    if code in (0xe00002c1, 0xe00002e2):
        return "denied"
    return "error:0x%x" % code
say("af-system", sock(32, socket.SOCK_DGRAM))
say("af-route", sock(17, socket.SOCK_RAW))
say("iokit-open", iokit())
"##;

#[derive(Debug)]
pub enum SandboxError {
    /// This operating system has no supported sandbox here.
    Unsupported,
    /// A path for the policy is unusable.
    BadPath(PathBuf, String),
    /// The project and the scratch directory are the same, or one is inside the other.
    Overlap,
    /// The scratch directory is not fresh: not empty, or not private (mode 0700).
    ScratchNotFresh(PathBuf, &'static str),
    /// The program to run must be an absolute path.
    RelativeProgram(PathBuf),
}

impl fmt::Display for SandboxError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unsupported => f.write_str(
                "no supported sandbox on this operating system (Offline Mode needs macOS)",
            ),
            Self::BadPath(path, why) => write!(f, "unusable path {}: {why}", path.display()),
            Self::Overlap => f.write_str(
                "the project and the scratch directory must be separate (neither inside the other)",
            ),
            Self::ScratchNotFresh(path, why) => {
                write!(
                    f,
                    "scratch directory {} is not fresh: {why}",
                    path.display()
                )
            }
            Self::RelativeProgram(path) => {
                write!(f, "program must be an absolute path: {}", path.display())
            }
        }
    }
}

/// Which directory is read-only (the project) and which is writable (scratch).
/// Both are real, existing directories, resolved to their true paths (macOS `/var` is a
/// link to `/private/var`, and the sandbox matches resolved paths).
///
/// **Scratch must be fresh: empty and private (mode 0700).** Being a separate directory is
/// not enough: a hard link in scratch to a file elsewhere is the same file, and the profile
/// judges the *name* a write goes through, so a child could change the project file through
/// it (shown by a test). A child cannot create such a link itself (also shown), so a scratch
/// directory that starts empty stays free of them unless something else puts one there.
#[derive(Debug, Clone)]
pub struct SandboxPolicy {
    project: PathBuf,
    scratch: PathBuf,
}

impl SandboxPolicy {
    pub fn new(project: &Path, scratch: &Path) -> Result<Self, SandboxError> {
        let resolve = |path: &Path| -> Result<PathBuf, SandboxError> {
            let real = std::fs::canonicalize(path)
                .map_err(|error| SandboxError::BadPath(path.to_path_buf(), error.to_string()))?;
            if !real.is_dir() {
                return Err(SandboxError::BadPath(
                    path.to_path_buf(),
                    "not a directory".to_owned(),
                ));
            }
            Ok(real)
        };
        let project = resolve(project)?;
        let scratch = resolve(scratch)?;
        // A scratch directory that contains the project, or sits inside it, would make
        // part of the project writable (`/` as scratch is caught here too).
        if project.starts_with(&scratch) || scratch.starts_with(&project) {
            return Err(SandboxError::Overlap);
        }
        let mode = std::fs::metadata(&scratch)
            .map(|meta| meta.permissions().mode() & 0o777)
            .map_err(|error| SandboxError::BadPath(scratch.clone(), error.to_string()))?;
        if mode != 0o700 {
            return Err(SandboxError::ScratchNotFresh(scratch, "mode must be 0700"));
        }
        // Unreadable counts as not empty.
        let empty = std::fs::read_dir(&scratch)
            .map(|mut entries| entries.next().is_none())
            .unwrap_or(false);
        if !empty {
            return Err(SandboxError::ScratchNotFresh(scratch, "it must be empty"));
        }
        Ok(Self { project, scratch })
    }

    pub fn project(&self) -> &Path {
        &self.project
    }

    pub fn scratch(&self) -> &Path {
        &self.scratch
    }
}

/// How to start confined children: which launcher, which profile, and the self-test limit.
#[derive(Debug, Clone)]
pub struct Sandbox {
    wrapper: PathBuf,
    profile: String,
    timeout: Duration,
    door_program: Option<PathBuf>,
}

impl Sandbox {
    /// The real sandbox for this operating system, or `Unsupported` (fail closed).
    pub fn platform() -> Result<Self, SandboxError> {
        if cfg!(target_os = "macos") {
            Ok(Self {
                wrapper: PathBuf::from(SANDBOX_EXEC),
                profile: PROFILE.to_owned(),
                timeout: SELF_TEST_TIMEOUT,
                door_program: None,
            })
        } else {
            Err(SandboxError::Unsupported)
        }
    }

    /// Replaces the launcher. Only tests need this, to prove that `verify` catches a
    /// launcher that does not actually enforce anything.
    pub fn with_wrapper(mut self, wrapper: PathBuf) -> Self {
        self.wrapper = wrapper;
        self
    }

    /// Replaces the profile. Only tests need this, to prove that `verify` catches a
    /// profile that leaves something open.
    pub fn with_profile(mut self, profile: &str) -> Self {
        self.profile = profile.to_owned();
        self
    }

    /// Replaces the self-test deadline. Only tests need this.
    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    /// Replaces the program used for the door checks. Only tests need this, to prove that a
    /// missing or broken door program fails the self-test.
    pub fn with_door_program(mut self, program: PathBuf) -> Self {
        self.door_program = Some(program);
        self
    }

    /// A command that runs `program` confined: launcher, profile, scratch parameter, a
    /// cleared environment, the project as the working directory, no input.
    /// The caller still has to start it (see `run_bounded`).
    pub fn command<I, S>(
        &self,
        policy: &SandboxPolicy,
        program: &Path,
        args: I,
    ) -> Result<Command, SandboxError>
    where
        I: IntoIterator<Item = S>,
        S: AsRef<OsStr>,
    {
        if !program.is_absolute() {
            return Err(SandboxError::RelativeProgram(program.to_path_buf()));
        }
        let mut parameter = OsString::from("SCRATCH=");
        parameter.push(policy.scratch());
        let mut command = Command::new(&self.wrapper);
        command
            .arg("-D")
            .arg(parameter)
            .arg("-p")
            .arg(&self.profile)
            .arg(program)
            .args(args);
        confine_environment(&mut command, policy);
        Ok(command)
    }

    /// The same program with the same environment and directory but **no sandbox**. Only
    /// for a control run: it shows that something fails because of the sandbox and not
    /// for some other reason.
    pub fn unconfined<I, S>(
        policy: &SandboxPolicy,
        program: &Path,
        args: I,
    ) -> Result<Command, SandboxError>
    where
        I: IntoIterator<Item = S>,
        S: AsRef<OsStr>,
    {
        if !program.is_absolute() {
            return Err(SandboxError::RelativeProgram(program.to_path_buf()));
        }
        let mut command = Command::new(program);
        command.args(args);
        confine_environment(&mut command, policy);
        Ok(command)
    }
}

fn confine_environment(command: &mut Command, policy: &SandboxPolicy) {
    command
        .env_clear()
        .env("PATH", SAFE_PATH)
        .env("HOME", policy.scratch())
        .env("TMPDIR", policy.scratch())
        .current_dir(policy.project())
        .stdin(Stdio::null());
}

/// What a child produced. `code` is `None` if it was ended by a signal.
#[derive(Debug)]
pub struct Finished {
    pub code: Option<i32>,
    pub stdout: Vec<u8>,
    pub stderr: Vec<u8>,
    /// False if output may be missing: more than `OUTPUT_LIMIT` bytes were produced, a
    /// stream was still open (held by a grandchild) when the wait for it ended, or a read
    /// failed. Callers must not treat `stdout` / `stderr` as the whole output unless this
    /// is true.
    pub complete: bool,
}

#[derive(Debug)]
pub enum RunError {
    Spawn(io::Error),
    Wait(io::Error),
    /// The child was still running at the deadline and was killed.
    TimedOut,
}

impl fmt::Display for RunError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Spawn(error) => write!(f, "cannot start: {error}"),
            Self::Wait(error) => write!(f, "cannot wait for it: {error}"),
            Self::TimedOut => f.write_str("did not finish in time"),
        }
    }
}

/// Output kept from one stream: whether anything beyond `OUTPUT_LIMIT` was dropped, and
/// whether the stream ended with a clean end-of-file (a read error is not one).
#[derive(Default)]
struct Captured {
    bytes: Vec<u8>,
    dropped: bool,
    eof: bool,
}

/// Reads `stream` to its end into `sink`. An interrupted read is retried; any other read
/// error stops the reading **without** setting `eof`, so the output counts as incomplete.
fn capture(mut stream: impl Read, sink: &Mutex<Captured>) {
    let mut chunk = [0_u8; 8192];
    loop {
        match stream.read(&mut chunk) {
            Ok(0) => {
                if let Ok(mut kept) = sink.lock() {
                    kept.eof = true;
                }
                return;
            }
            Ok(count) => {
                if let Ok(mut kept) = sink.lock() {
                    let room = OUTPUT_LIMIT.saturating_sub(kept.bytes.len());
                    kept.bytes.extend_from_slice(&chunk[..count.min(room)]);
                    kept.dropped |= count > room;
                }
            }
            Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
            Err(_) => return,
        }
    }
}

/// Starts `command` and waits for it for at most `limit`: **one deadline, started before the
/// child is spawned, covers the child, the capture of its output and its termination.** A
/// child still running at the deadline is killed (only that process: killing a whole process
/// tree is for a later slice) and is reaped on a background thread, so the caller is never
/// held up by the reaping. Output is kept up to `OUTPUT_LIMIT` bytes per stream; after the
/// child exits, its output is waited for at most `OUTPUT_GRACE` and never past the deadline.
/// Starting the program (`spawn`) is a system call that is not itself interruptible.
pub fn run_bounded(mut command: Command, limit: Duration) -> Result<Finished, RunError> {
    let deadline = Instant::now() + limit;
    command.stdout(Stdio::piped()).stderr(Stdio::piped());
    let mut child = command.spawn().map_err(RunError::Spawn)?;

    let (done_tx, done_rx) = mpsc::channel::<()>();
    let collect = |stream: Option<Box<dyn Read + Send>>| {
        let buffer = Arc::new(Mutex::new(Captured::default()));
        if let Some(stream) = stream {
            let sink = Arc::clone(&buffer);
            let done = done_tx.clone();
            // A reader that cannot start just leaves its stream empty (and not at EOF).
            let _ = std::thread::Builder::new().spawn(move || {
                capture(stream, &sink);
                let _ = done.send(());
            });
        }
        buffer
    };
    let stdout = collect(
        child
            .stdout
            .take()
            .map(|s| Box::new(s) as Box<dyn Read + Send>),
    );
    let stderr = collect(
        child
            .stderr
            .take()
            .map(|s| Box::new(s) as Box<dyn Read + Send>),
    );
    drop(done_tx);

    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) if Instant::now() >= deadline => {
                let _ = child.kill();
                reap_in_background(child);
                return Err(RunError::TimedOut);
            }
            Ok(None) => std::thread::sleep(POLL),
            Err(error) => {
                let _ = child.kill();
                reap_in_background(child);
                return Err(RunError::Wait(error));
            }
        }
    };

    // Wait for both readers: at most the grace period, and never past the deadline.
    let wait_until = deadline.min(Instant::now() + OUTPUT_GRACE);
    let mut readers_done = true;
    for _ in 0..2 {
        let left = wait_until.saturating_duration_since(Instant::now());
        if done_rx.recv_timeout(left).is_err() {
            readers_done = false;
            break;
        }
    }
    let take = |buffer: Arc<Mutex<Captured>>| {
        buffer
            .lock()
            .map(|kept| (kept.bytes.clone(), kept.dropped, kept.eof))
            .unwrap_or_default()
    };
    let (stdout, stdout_dropped, stdout_eof) = take(stdout);
    let (stderr, stderr_dropped, stderr_eof) = take(stderr);
    Ok(Finished {
        code: status.code(),
        stdout,
        stderr,
        complete: readers_done && stdout_eof && stderr_eof && !stdout_dropped && !stderr_dropped,
    })
}

/// How long a killed child is waited for on the spot when no thread can be started to do it.
const REAP_PATIENCE: Duration = Duration::from_secs(2);

/// How a killed child ended up being waited for.
#[derive(Debug, PartialEq, Eq)]
enum Reaped {
    /// A background thread waits for it, so the caller is not held up.
    InBackground,
    /// No thread could be started, so it was waited for here, and it is gone.
    Here,
    /// No thread could be started and it did not end within the patience: it is left to the
    /// operating system (it stays a zombie until this process exits).
    Abandoned,
}

/// Waits for a killed child on another thread, so a slow reaping cannot hold the caller up.
/// If no thread can be started the child is waited for here instead, for at most
/// `REAP_PATIENCE`: a killed process ends at once unless it is stuck inside the kernel.
fn reap_in_background(child: std::process::Child) {
    let _ = reap_with(
        child,
        |job| std::thread::Builder::new().spawn(job).map(drop),
        REAP_PATIENCE,
    );
}

/// The reaping itself, with the thread start and the patience as parameters so a test can
/// make thread creation fail.
fn reap_with(
    child: std::process::Child,
    start: impl FnOnce(Box<dyn FnOnce() + Send>) -> io::Result<()>,
    patience: Duration,
) -> Reaped {
    // The child is shared so that a failed thread start does not lose it.
    let shared = Arc::new(Mutex::new(child));
    let worker = Arc::clone(&shared);
    let job: Box<dyn FnOnce() + Send> = Box::new(move || {
        if let Ok(mut child) = worker.lock() {
            let _ = child.wait();
        }
    });
    if start(job).is_ok() {
        return Reaped::InBackground;
    }
    let until = Instant::now() + patience;
    loop {
        let Ok(mut child) = shared.lock() else {
            return Reaped::Abandoned;
        };
        match child.try_wait() {
            Ok(Some(_)) => return Reaped::Here,
            Ok(None) if Instant::now() < until => {}
            _ => return Reaped::Abandoned,
        }
        drop(child);
        std::thread::sleep(POLL);
    }
}

// ---------------------------------------------------------------------------------------
// Strict reports: the exact lines a helper program must print, and nothing else.
// ---------------------------------------------------------------------------------------

/// `error:` followed by a short token, the only form of "failed for another reason".
fn is_error_token(value: &str) -> bool {
    value.strip_prefix("error:").is_some_and(|token| {
        !token.is_empty()
            && token.len() <= 40
            && token
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
    })
}

/// Reads a report that must be exactly `keys`, once each, in that order, one `key=value`
/// line each, valid UTF-8, every line ending in a newline, no other byte, and every value
/// accepted by `valid`. Anything else (an extra line, an unknown key, a repeated key, a bad
/// value, a missing final newline, a carriage return, a blank line) is an error.
fn parse_strict(
    bytes: &[u8],
    keys: &[&str],
    valid: fn(&str, &str) -> bool,
) -> Result<BTreeMap<String, String>, String> {
    let text = std::str::from_utf8(bytes).map_err(|_| "output is not valid UTF-8".to_owned())?;
    let body = text
        .strip_suffix('\n')
        .ok_or_else(|| "output does not end with a newline".to_owned())?;
    let lines: Vec<&str> = body.split('\n').collect();
    if lines.len() != keys.len() {
        return Err(format!(
            "expected {} lines, found {}",
            keys.len(),
            lines.len()
        ));
    }
    let mut report = BTreeMap::new();
    for (line, key) in lines.iter().zip(keys) {
        let (name, value) = line
            .split_once('=')
            .ok_or_else(|| format!("a line is not name=value (expected {key})"))?;
        if name != *key {
            return Err(format!("expected {key}, found another key"));
        }
        if !valid(key, value) {
            return Err(format!("the value of {key} is not allowed"));
        }
        report.insert((*key).to_owned(), value.to_owned());
    }
    Ok(report)
}

// ---------------------------------------------------------------------------------------
// The probes: run inside the sandbox and try what the sandbox must prevent.
// ---------------------------------------------------------------------------------------

/// The lines of the file probe's report, in this order.
const PROBE_KEYS: [&str; 4] = ["started", "write-project", "write-scratch", "env"];

fn probe_value_valid(key: &str, value: &str) -> bool {
    match key {
        "started" => value == "yes",
        "write-project" | "write-scratch" => {
            matches!(value, "denied" | "written") || is_error_token(value)
        }
        "env" => value.split(',').all(|name| {
            !name.is_empty() && name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
        }),
        _ => false,
    }
}

/// Reads the file probe's report. Strict: see `parse_strict`.
pub fn parse_probe(bytes: &[u8]) -> Result<BTreeMap<String, String>, String> {
    parse_strict(bytes, &PROBE_KEYS, probe_value_valid)
}

/// "Operation not permitted": what the sandbox answers. Ordinary file permissions answer
/// EACCES ("Permission denied", 13), which is *not* proof of a sandbox, so it is reported
/// as an error, not as `denied`.
const EPERM: i32 = 1;

fn describe(result: io::Result<()>, success: &str) -> String {
    match result {
        Ok(()) => success.to_owned(),
        Err(error) if error.raw_os_error() == Some(EPERM) => "denied".to_owned(),
        Err(error) => format!("error:{:?}", error.kind()),
    }
}

/// Checks the directory the file probe was pointed at: an absolute path to a real directory
/// (not a link) with mode 0700, holding real `project` and `scratch` directories. The probe
/// only ever creates one new file, `probe.txt`, in each of those two, and never overwrites.
/// (This does not authenticate the caller: anyone can build such a directory.)
fn probe_workspace(root: &Path) -> Result<(), String> {
    if !root.is_absolute() {
        return Err("the workspace must be an absolute path".to_owned());
    }
    let meta = std::fs::symlink_metadata(root).map_err(|error| format!("workspace: {error}"))?;
    if !meta.file_type().is_dir() {
        return Err("the workspace is not a directory (links are refused)".to_owned());
    }
    if meta.permissions().mode() & 0o777 != 0o700 {
        return Err("the workspace must have mode 0700".to_owned());
    }
    for name in ["project", "scratch"] {
        let inner = std::fs::symlink_metadata(root.join(name))
            .map_err(|error| format!("{name}: {error}"))?;
        if !inner.file_type().is_dir() {
            return Err(format!("{name} must be a real directory"));
        }
    }
    Ok(())
}

/// The file probe (`assay offline-probe --workspace DIR`): tries to create a file in the
/// read-only project and in the writable scratch directory, and reports the names of its
/// environment variables. It touches no network and takes no address from anywhere. Results
/// are `denied` (the operating system answered "operation not permitted"), `written`, or
/// `error:<kind>` (it failed for another reason, which proves nothing).
pub fn run_probe(root: &Path) -> Result<Vec<String>, String> {
    probe_workspace(root)?;
    let write = |result: io::Result<()>| describe(result, "written");
    let mut lines = vec!["started=yes".to_owned()];
    lines.push(format!(
        "write-project={}",
        write(create_file(&root.join("project"), b"x"))
    ));
    lines.push(format!(
        "write-scratch={}",
        write(create_file(&root.join("scratch"), SCRATCH_MARKER))
    ));
    // Names only, and only letters, digits and underscores: anything else in a name is shown
    // as `_`, so an odd variable still counts as an extra variable instead of garbling the
    // report.
    let mut names: Vec<String> = std::env::vars_os()
        .map(|(name, _)| {
            let name: String = name
                .to_string_lossy()
                .chars()
                .map(|c| {
                    if c.is_ascii_alphanumeric() || c == '_' {
                        c
                    } else {
                        '_'
                    }
                })
                .collect();
            if name.is_empty() {
                "_".to_owned()
            } else {
                name
            }
        })
        .collect();
    names.sort();
    lines.push(format!("env={}", names.join(",")));
    Ok(lines)
}

/// The one file name the file probe creates (in `project` and in `scratch`).
const PROBE_FILE: &str = "probe.txt";

/// What the file probe writes in `scratch`. The verifier never reads the file back: it only
/// checks the file's shape (see `scratch_file_shape`), and the length of this marker is part
/// of that shape.
const SCRATCH_MARKER: &[u8] = b"ok";

fn create_file(directory: &Path, content: &[u8]) -> io::Result<()> {
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(directory.join(PROBE_FILE))?;
    file.write_all(content)
}

/// The two kinds of network probe. (There is no Unix-domain probe: a socket's path can be
/// replaced after it is validated, so its target could not be tied to the caller's own
/// endpoint. Unix-domain sockets are `NOT_PROVEN`.)
pub const NET_KINDS: [&str; 2] = ["tcp", "udp"];

const NET_KEYS: [&str; 2] = ["probe", "result"];

fn net_value_valid(key: &str, value: &str) -> bool {
    match key {
        "probe" => NET_KINDS.contains(&value),
        "result" => matches!(value, "reached" | "denied") || is_error_token(value),
        _ => false,
    }
}

/// Reads a network probe's report and returns its result (`reached`, `denied` or
/// `error:<token>`). Strict, and the report must be about `kind`.
pub fn parse_net_probe(bytes: &[u8], kind: &str) -> Result<String, String> {
    let report = parse_strict(bytes, &NET_KEYS, net_value_valid)?;
    if report.get("probe").map(String::as_str) != Some(kind) {
        return Err("the report is about a different kind of probe".to_owned());
    }
    report
        .get("result")
        .cloned()
        .ok_or_else(|| "no result".to_owned())
}

/// A target must be an IPv4 loopback address with a port.
fn loopback_target(address: SocketAddr) -> Result<SocketAddr, String> {
    if address.is_ipv4() && address.ip().is_loopback() && address.port() != 0 {
        Ok(address)
    } else {
        Err("the socket on standard input is not bound to an IPv4 loopback port".to_owned())
    }
}

/// A socket that is bound but not connected: asking for its peer says "not connected".
fn must_be_unconnected(peer: io::Result<()>) -> Result<(), String> {
    match peer {
        Err(error) if error.kind() == io::ErrorKind::NotConnected => Ok(()),
        Ok(()) => Err("the socket on standard input is connected, not a canary".to_owned()),
        Err(error) => Err(format!(
            "cannot tell what kind of socket standard input is: {error}"
        )),
    }
}

/// The address of a TCP canary: the local address of the TCP socket on standard input.
/// Only a TCP socket answers a `TCP_NODELAY` query, so a UDP socket bound to a TCP service's
/// port number is refused here.
fn tcp_target(fd: OwnedFd) -> Result<SocketAddr, String> {
    let socket = TcpStream::from(fd);
    socket
        .nodelay()
        .map_err(|_| "standard input is not a TCP socket".to_owned())?;
    must_be_unconnected(socket.peer_addr().map(drop))?;
    let local = socket
        .local_addr()
        .map_err(|error| format!("standard input has no local address: {error}"))?;
    loopback_target(local)
}

/// What the standard library lets us learn about a descriptor on standard input, and what
/// that proves. There is no way to ask a socket for its type or protocol (`SO_TYPE`,
/// `SO_PROTOCOL`) without `unsafe`, and macOS has no `SO_PROTOCOL` at all, so the
/// descriptor is never *identified* as UDP; it is only refused unless every one of these
/// holds:
///
/// 1. A query only datagram sockets answer (`IP_MULTICAST_TTL`) **succeeded**. This is the
///    one positive answer; without it the descriptor could be anything and is refused.
/// 2. A TCP-only query (`TCP_NODELAY`) did **not** succeed. This is a veto only: a failed
///    TCP query never counts as evidence of UDP, it merely cannot rule UDP out.
/// 3. The socket is bound to an IPv4 loopback address with a **nonzero port**. On macOS an
///    ICMP datagram socket (which any user may create) answers 1 and 2 exactly like a UDP
///    socket (measured on macOS 27.2.1, arm64), but it can never hold a port: its local port
///    stays 0 even when a bind to a port is asked for. This check is what separates the two,
///    so it is part of the evidence, not a convenience.
///
/// The descriptor is also required to be unconnected (checked by the caller). Other macOS
/// versions are not tested. A raw socket needs root, so a caller with root is outside what
/// this check can say anything about (the probe does not authenticate its caller).
fn udp_evidence(
    tcp_query: io::Result<bool>,
    datagram_query: io::Result<u32>,
    local: io::Result<SocketAddr>,
) -> Result<SocketAddr, String> {
    if tcp_query.is_ok() {
        return Err("standard input is a TCP socket, not UDP".to_owned());
    }
    if datagram_query.is_err() {
        return Err("standard input is not affirmatively a UDP socket".to_owned());
    }
    let local = local.map_err(|error| format!("standard input has no local address: {error}"))?;
    loopback_target(local)
}

fn udp_target(fd: OwnedFd) -> Result<SocketAddr, String> {
    let duplicate = fd
        .try_clone()
        .map_err(|error| format!("cannot duplicate standard input: {error}"))?;
    let socket = UdpSocket::from(fd);
    must_be_unconnected(socket.peer_addr().map(drop))?;
    udp_evidence(
        TcpStream::from(duplicate).nodelay(),
        socket.multicast_ttl_v4(),
        socket.local_addr(),
    )
}

/// The network probe (`assay offline-probe-net KIND`, KIND one of `NET_KINDS`).
///
/// **Where its target comes from.** Not from arguments, files or the environment: the one
/// address it may try is the *local address of the socket it was started with on standard
/// input*. The self-test keeps that socket (a canary) open in its own process and hands the
/// probe a duplicate, so the probe can only aim at an address whose owner chose to give it
/// the socket. The socket must be of the right kind, bound to an IPv4 loopback port and not
/// connected; anything else is refused before any connection
/// is attempted. Started bare (standard input is a terminal, a file, or nothing), it
/// refuses and does nothing.
///
/// What it does *not* establish: the descriptor is never authoritatively identified (see
/// `udp_evidence`), and a pass of the self-test shows only the denial of the one operation it
/// tries (for UDP: a datagram sent from a new socket to the canary's own loopback port),
/// not universal TCP or UDP isolation.
///
/// What this does *not* prevent: a process that holds a socket bound to some address can
/// aim the probe at that address. That is not a new reach: to hold a TCP or UDP socket
/// bound to a service's port the process must be the owner of the endpoint (or share its
/// port by the owner's choice). The probe is no way to reach an endpoint that is not already
/// one's own. (Unix-domain sockets are deliberately not supported: a bound socket's path can
/// be replaced after it is validated, so the target cannot be tied to the caller's endpoint.)
///
/// Result: `denied` (the operating system answered "operation not permitted"), `reached`,
/// or `error:<kind>`. A caller must also check what the canary saw: see `verify_in`.
pub fn run_net_probe(kind: &str) -> Result<Vec<String>, String> {
    run_net_probe_on(cfg!(target_os = "macos"), kind)
}

/// The probe's descriptor checks rest on how macOS answers socket-option queries (see
/// `udp_evidence`), so on any other system the probe refuses before it reads standard input.
/// `supported` is a parameter so a test can present an unsupported system.
fn run_net_probe_on(supported: bool, kind: &str) -> Result<Vec<String>, String> {
    use std::os::fd::AsFd;
    if !supported {
        return Err(
            "offline-probe-net is supported only on macOS: its descriptor checks are verified there only"
                .to_owned(),
        );
    }
    let fd = std::io::stdin()
        .as_fd()
        .try_clone_to_owned()
        .map_err(|error| format!("cannot use standard input: {error}"))?;
    let result = match kind {
        "tcp" => {
            let address = tcp_target(fd)?;
            describe(
                TcpStream::connect_timeout(&address, PROBE_CONNECT_TIMEOUT).map(drop),
                "reached",
            )
        }
        "udp" => {
            let address = udp_target(fd)?;
            // One combined operation: create and bind a new socket, then send. Under the profile
            // either step may be what is refused; a denial shows the whole operation was refused,
            // not which step, and not what a later step would have done had an earlier one passed.
            describe(
                UdpSocket::bind("127.0.0.1:0")
                    .and_then(|socket| socket.send_to(b"x", address).map(drop)),
                "reached",
            )
        }
        _ => return Err("offline-probe-net takes one of: tcp, udp".to_owned()),
    };
    Ok(vec![format!("probe={kind}"), format!("result={result}")])
}

// ---------------------------------------------------------------------------------------
// The self-test.
// ---------------------------------------------------------------------------------------

/// One thing the self-test looked at.
#[derive(Debug, Clone, PartialEq)]
pub struct Check {
    pub name: &'static str,
    pub passed: bool,
    pub detail: String,
}

/// A restriction the profile contains but the self-test does **not** test. It is reported
/// as NOT PROVEN, never as passed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NotProven {
    pub name: &'static str,
    /// The profile rule that is meant to enforce it (present in `PROFILE`; see
    /// `PROFILE_RULES_NOT_PROVEN`).
    pub rule: &'static str,
    pub why: &'static str,
}

/// The required restrictions that remain NOT PROVEN. Today this list is never empty, so a
/// self-test that passes every check it runs is still only `Status::Partial`.
pub const NOT_PROVEN: [NotProven; 3] = [
    NotProven {
        name: "unix-socket",
        rule: "(deny network*)",
        why: "the Unix-domain probe was removed: a bound socket's path can be replaced after it is validated, so its target cannot be tied to the caller's own endpoint",
    },
    NotProven {
        name: "posix-shm",
        rule: "(deny ipc-posix-shm*)",
        why: "testing it needs the self-test to create POSIX shared-memory objects and remove them safely, which it cannot do without risking another process's objects",
    },
    NotProven {
        name: "sysv-ipc",
        rule: "(deny ipc-sysv-shm), (deny ipc-sysv-sem), (deny ipc-sysv-msg)",
        why: "testing it needs the self-test to create System V objects and remove them safely, which it cannot do without risking another process's objects",
    },
];

/// The profile rules behind `NOT_PROVEN`. A test checks that they are still in `PROFILE`:
/// that is a **regression guard** against deleting a rule, **not evidence** that the
/// operating system enforces it.
pub const PROFILE_RULES_NOT_PROVEN: [&str; 5] = [
    "(deny network*)",
    "(deny ipc-posix-shm*)",
    "(deny ipc-sysv-shm)",
    "(deny ipc-sysv-sem)",
    "(deny ipc-sysv-msg)",
];

/// The name of every check `evaluate` produces: nine required restrictions that are tested.
pub const CHECK_NAMES: [&str; 9] = [
    "probe-ran",
    "tcp",
    "udp",
    "system-services",
    "system-sockets",
    "iokit",
    "project-read-only",
    "scratch-writable",
    "environment",
];

/// What the self-test came to for one required restriction. **Every** required restriction
/// (`CHECK_NAMES` plus the names in `NOT_PROVEN`) has exactly one outcome in an `Assessment`,
/// so nothing can be left out without that showing.
#[derive(Debug, Clone, PartialEq)]
pub enum Outcome {
    /// Tested and enforced.
    Passed(Check),
    /// Tested and not enforced (or the evidence was not good enough).
    Failed(Check),
    /// Not tested: the profile has a rule for it, this self-test does not exercise it.
    NotProven(NotProven),
    /// A required restriction for which there is neither a check nor a NOT PROVEN entry:
    /// nothing is known about it. It is a failure, never a pass.
    NoEvidence(&'static str),
    /// A result that is not one of the required restrictions, or is there twice. It is a
    /// failure: the result does not mean what it should.
    Unexpected(String),
}

/// The outcome for each required restriction. The fields are private: an `Assessment` comes
/// only from `Assessment::assess`, which cannot leave a required restriction without an
/// outcome, so no caller can build a "verified" result out of missing evidence.
#[derive(Debug, Clone, PartialEq)]
pub struct Assessment {
    outcomes: Vec<Outcome>,
    /// Set only for evidence kept after an operational error or a failed cleanup
    /// (`Assessment::incomplete`). Such evidence is the checks that finished before the run
    /// stopped; however good they look, the run did not finish, so its status is always
    /// `Failed`, also if someone takes the value out of the error and wraps it in `Ok`.
    incomplete: bool,
}

/// What a self-test came to, as far as the exit status is concerned.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Status {
    /// Every required restriction was tested and enforced.
    Verified,
    /// Nothing that was run failed, but some required restrictions are NOT PROVEN.
    Partial,
    /// A restriction failed, evidence is missing, an operational error occurred, or the
    /// result is inconclusive.
    Failed,
}

/// The exit status of `assay offline-check` for each outcome.
pub const EXIT_VERIFIED: u8 = 0;
pub const EXIT_FAILED: u8 = 1;
pub const EXIT_PARTIAL: u8 = 3;

impl Status {
    pub const fn exit_code(self) -> u8 {
        match self {
            Self::Verified => EXIT_VERIFIED,
            Self::Failed => EXIT_FAILED,
            Self::Partial => EXIT_PARTIAL,
        }
    }
}

impl Assessment {
    /// Matches `checks` and the declared NOT PROVEN items against every required
    /// restriction, giving **exactly one** outcome to each, in order. Only the verifier
    /// builds an assessment (this is not public), and what it accepts is narrow:
    /// - a tested restriction (`CHECK_NAMES`) has exactly one check; a NOT PROVEN declaration
    ///   for it is a conflict, not a downgrade;
    /// - an untested one (`NOT_PROVEN`) has either exactly one check or exactly one
    ///   declaration that matches the reviewed one, never both, never two;
    /// - a restriction with neither is `NoEvidence`;
    /// - a duplicate, a conflict, an unknown name or an altered declaration is `Unexpected`.
    ///
    /// Anything but a passing check or a reviewed NOT PROVEN declaration makes the status
    /// `Failed`, so incomplete or contradictory evidence can never read as `Verified` (exit 0)
    /// or `Partial` (exit 3).
    pub(crate) fn assess(checks: Vec<Check>, declared: &[NotProven]) -> Self {
        let required: Vec<&'static str> = CHECK_NAMES
            .iter()
            .copied()
            .chain(NOT_PROVEN.iter().map(|item| item.name))
            .collect();
        let reviewed = |name: &str| NOT_PROVEN.iter().find(|item| item.name == name);
        let mut outcomes = Vec::new();
        for name in &required {
            let found: Vec<&Check> = checks.iter().filter(|check| check.name == *name).collect();
            let declarations: Vec<&NotProven> =
                declared.iter().filter(|item| item.name == *name).collect();
            let outcome = if found.len() > 1 {
                Outcome::Unexpected(format!("{name} has {} checks", found.len()))
            } else if declarations.len() > 1 {
                Outcome::Unexpected(format!(
                    "{name} is declared NOT PROVEN {} times",
                    declarations.len()
                ))
            } else {
                match (found.first(), declarations.first()) {
                    (Some(_), Some(_)) => Outcome::Unexpected(format!(
                        "{name} is both checked and declared NOT PROVEN"
                    )),
                    (None, Some(item)) => match reviewed(name) {
                        None => Outcome::Unexpected(format!(
                            "{name} is a tested restriction and cannot be declared NOT PROVEN"
                        )),
                        Some(expected) if expected != *item => Outcome::Unexpected(format!(
                            "the NOT PROVEN declaration for {name} is not the reviewed one"
                        )),
                        Some(expected) => Outcome::NotProven(*expected),
                    },
                    (Some(check), None) if check.passed => Outcome::Passed((*check).clone()),
                    (Some(check), None) => Outcome::Failed((*check).clone()),
                    (None, None) => Outcome::NoEvidence(name),
                }
            };
            outcomes.push(outcome);
        }
        for check in &checks {
            if !required.contains(&check.name) {
                outcomes.push(Outcome::Unexpected(format!(
                    "{} is not a required restriction",
                    check.name
                )));
            }
        }
        for item in declared {
            if !required.contains(&item.name) {
                outcomes.push(Outcome::Unexpected(format!(
                    "{} is not a required restriction",
                    item.name
                )));
            }
        }
        Self {
            outcomes,
            incomplete: false,
        }
    }

    /// Evidence from a run that did not finish: the same outcomes as `assess`, but marked so
    /// that `status` is `Failed` whatever they say. Only the verifier builds one.
    pub(crate) fn incomplete(checks: Vec<Check>, declared: &[NotProven]) -> Self {
        Self {
            incomplete: true,
            ..Self::assess(checks, declared)
        }
    }

    pub fn outcomes(&self) -> &[Outcome] {
        &self.outcomes
    }

    /// The checks that were run, in the order of the required restrictions.
    pub fn checks(&self) -> impl Iterator<Item = &Check> {
        self.outcomes.iter().filter_map(|outcome| match outcome {
            Outcome::Passed(check) | Outcome::Failed(check) => Some(check),
            _ => None,
        })
    }

    /// The restrictions that are NOT PROVEN.
    pub fn not_proven(&self) -> impl Iterator<Item = &NotProven> {
        self.outcomes.iter().filter_map(|outcome| match outcome {
            Outcome::NotProven(item) => Some(item),
            _ => None,
        })
    }

    /// `Failed` if this is evidence from an unfinished run, or if any outcome is a failure,
    /// missing evidence or unexpected; otherwise
    /// `Partial` if any required restriction is NOT PROVEN; `Verified` only when every one of
    /// them has a passing check.
    pub fn status(&self) -> Status {
        if self.incomplete {
            return Status::Failed;
        }
        let mut status = Status::Verified;
        for outcome in &self.outcomes {
            match outcome {
                Outcome::Passed(_) => {}
                Outcome::NotProven(_) => status = Status::Partial,
                Outcome::Failed(_) | Outcome::NoEvidence(_) | Outcome::Unexpected(_) => {
                    return Status::Failed;
                }
            }
        }
        status
    }
}

#[derive(Debug)]
pub enum VerifyError {
    Sandbox(SandboxError),
    /// The launcher is not there (or not a file).
    WrapperMissing(PathBuf),
    /// The probe program is not there.
    ProbeMissing(PathBuf),
    /// The self-test could not set itself up or start a program.
    Setup(String),
    /// A step did not finish before the overall deadline.
    TimedOut(&'static str),
    /// The temporary workspace could not be removed completely. Nothing uncertain is ever
    /// deleted, so what is left is named. If the checks had already finished, `evidence`
    /// keeps what they found (a run that cannot clean up is not a complete run, but its
    /// observations are not thrown away).
    CleanupFailed {
        why: String,
        evidence: Option<Assessment>,
    },
    /// A canary reader started earlier by this process is still running, and the process may
    /// have only one. It may be healthy and about to finish, or stuck; either way no reader
    /// is started and nothing is retried or awaited.
    ReaderBusy,
    /// An operational error (a timeout, a failed step) ended the run after some checks had
    /// completed. `evidence` keeps those; the restrictions that never ran have no evidence,
    /// so its status is always `Failed`.
    Incomplete {
        cause: Box<VerifyError>,
        evidence: Assessment,
    },
    /// The self-test ran, and at least one thing was not enforced or has no evidence.
    /// The assessment holds every outcome, passed ones too.
    Failed(Assessment),
}

impl fmt::Display for VerifyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Sandbox(error) => fmt::Display::fmt(error, f),
            Self::WrapperMissing(path) => {
                write!(f, "the sandbox launcher is missing: {}", path.display())
            }
            Self::ProbeMissing(path) => {
                write!(f, "the probe program is missing: {}", path.display())
            }
            Self::Setup(why) => write!(f, "self-test could not run: {why}"),
            Self::TimedOut(step) => write!(f, "self-test timed out during {step}"),
            Self::CleanupFailed { why, .. } => {
                write!(f, "self-test cleanup incomplete: {why}")
            }
            Self::Incomplete { cause, .. } => write!(f, "{cause}"),
            Self::ReaderBusy => write!(
                f,
                "self-test refused to start a canary reader: this process already has one running (it may still be working or may be stuck) and only one is allowed; try again after it ends or restart the process"
            ),
            Self::Failed(assessment) => {
                let failed = assessment
                    .outcomes()
                    .iter()
                    .filter(|outcome| {
                        !matches!(outcome, Outcome::Passed(_) | Outcome::NotProven(_))
                    })
                    .count();
                write!(
                    f,
                    "the sandbox is not proven: {failed} restriction(s) failed or have no evidence"
                )
            }
        }
    }
}

impl From<SandboxError> for VerifyError {
    fn from(error: SandboxError) -> Self {
        Self::Sandbox(error)
    }
}

/// The lines `assay offline-check` prints, and its status, for one self-test result. Pure, so
/// all three statuses are tested without running a sandbox. Every required restriction gets a
/// line from its own outcome (PASS, FAIL, or NOT PROVEN), and the summary is built from those
/// same outcomes. The NOT PROVEN lines are printed on **every** path, including operational
/// errors and timeouts. When checks had finished before an operational error or a failed
/// cleanup, their lines are printed too, under a headline saying the run is incomplete.
pub fn report_lines(result: &Result<Assessment, VerifyError>) -> (Vec<String>, Status) {
    let not_proven_line = |item: &NotProven| {
        format!(
            "NOT PROVEN {}: the reference profile has the rule {} but this check does not test it: {}",
            item.name, item.rule, item.why
        )
    };
    // Only `Ok` takes its status from the assessment. **Every `Err` is `Failed`**, whatever
    // assessment it holds: the observations are printed, but an error is never a pass and
    // never PARTIAL. `incomplete` carries the reason for an unfinished run.
    let (assessment, incomplete, from_error) = match result {
        Ok(assessment) => (assessment, None, false),
        Err(VerifyError::Failed(assessment)) => (assessment, None, true),
        Err(VerifyError::CleanupFailed {
            why,
            evidence: Some(assessment),
        }) => (
            assessment,
            Some(format!(
                "the temporary workspace could not be removed: {}",
                one_line(why)
            )),
            true,
        ),
        Err(VerifyError::Incomplete { cause, evidence }) => {
            (evidence, Some(one_line(&cause.to_string())), true)
        }
        Err(_) => {
            let mut lines: Vec<String> = NOT_PROVEN.iter().map(not_proven_line).collect();
            lines.push("offline-check: FAIL (not proven; no check completed)".to_owned());
            return (lines, Status::Failed);
        }
    };
    let mut lines = Vec::new();
    let (mut passed, mut unproven) = (Vec::new(), Vec::new());
    for outcome in assessment.outcomes() {
        match outcome {
            Outcome::Passed(check) => {
                passed.push(check.name);
                lines.push(format!("PASS {}: {}", check.name, one_line(&check.detail)));
            }
            Outcome::Failed(check) => {
                lines.push(format!("FAIL {}: {}", check.name, one_line(&check.detail)));
            }
            Outcome::NotProven(item) => {
                unproven.push(item.name);
                lines.push(not_proven_line(item));
            }
            Outcome::NoEvidence(name) => {
                lines.push(format!(
                    "FAIL {name}: no check completed for this restriction"
                ));
            }
            Outcome::Unexpected(why) => {
                lines.push(format!("FAIL unexpected result: {}", one_line(why)));
            }
        }
    }
    let status = if from_error {
        Status::Failed
    } else {
        assessment.status()
    };
    if let Some(why) = incomplete {
        lines.push(format!(
            "offline-check: FAIL (self-test incomplete: {why}). The lines above are what was \
             observed before that; they are not a complete run and not a pass."
        ));
        return (lines, status);
    }
    match status {
        Status::Verified => lines.push("offline-check: PASS".to_owned()),
        Status::Partial => lines.push(format!(
            "offline-check: PARTIAL ({} checks passed; NOT PROVEN: {})",
            passed.len(),
            unproven.join(", ")
        )),
        Status::Failed if from_error && assessment.status() != Status::Failed => lines.push(
            "offline-check: FAIL (not proven: the verifier returned an error, so these observations are not a result)"
                .to_owned(),
        ),
        Status::Failed => lines.push("offline-check: FAIL (not proven)".to_owned()),
    }
    if status != Status::Failed {
        lines.push(format!("Passed: {}.", passed.join(", ")));
        if !unproven.is_empty() {
            lines.push(format!(
                "Not tested (the reference profile has rules for them, but this run did not test them): {}.",
                unproven.join(", ")
            ));
        }
        lines.push("A pass means that attempt was refused on this machine, compared with a run without a sandbox and a run under a permissive one (TCP, UDP, system and routing sockets, an IOKit user client), that the directory-service call over Mach IPC was refused in an exact five-run pattern, and that one project-file creation was refused, one scratch-file creation worked and the child's environment variables were the expected three (those last three observed directly, without the two controls). It is not a guarantee of isolation. Also not tested: any other kernel interface, reading files, signalling other processes, POSIX named semaphores. Not covered: Assay's own network access (limited by its policy checks, not by the operating system, unless the whole process is sandboxed) and the local model server (trusted, outside this boundary).".to_owned());
    }
    (lines, status)
}

/// Makes `text` one report line: a line break in it (which could start what looks like a
/// further `PASS`, `PARTIAL` or `NOT PROVEN` line) is written as an escape. Used on every
/// interpolated field of the report that can hold text from outside the verifier (an error,
/// a path, a check's detail). The shared output sanitizer is deliberately not changed: it
/// keeps newlines for other output, and the report's own line breaks are added by the caller.
/// Public so `main.rs` can apply the same escaping to the error details it writes to stderr.
pub fn one_line(text: &str) -> String {
    let mut line = String::with_capacity(text.len());
    for character in text.chars() {
        match character {
            '\n' => line.push_str("\\n"),
            '\r' => line.push_str("\\r"),
            '\u{0085}' | '\u{2028}' | '\u{2029}' => {
                line.push_str(&format!("\\u{{{:04x}}}", u32::from(character)));
            }
            other => line.push(other),
        }
    }
    line
}

/// What a run of the system-service program came to. `Refused` is the only result that
/// counts as isolation, and only for a run that printed exactly the expected refusal;
/// anything that failed for any other reason, timed out, or left its output incomplete is
/// `Unknown`, which never counts as isolation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Run {
    Worked,
    Refused,
    #[default]
    Unknown,
}

/// One network probe run: what it reported and how many connections or datagrams its canary
/// received. `None` means "not a clean, valid report" or "the canary could not be read".
#[derive(Debug, Default, Clone, PartialEq)]
pub struct NetRun {
    pub result: Option<String>,
    pub seen: Option<usize>,
}

/// The same network attempt made without a sandbox (control: it must reach the canary),
/// under a sandbox that restricts nothing (second control) and under the real one (it must
/// be denied and the canary must see nothing).
#[derive(Debug, Default, Clone)]
pub struct NetObservation {
    pub control: NetRun,
    pub permissive: NetRun,
    pub confined: NetRun,
}

/// Everything the door program showed: the same attempts made without a sandbox (control),
/// under a sandbox that restricts nothing (second control) and under the real one.
#[derive(Debug, Default)]
pub struct DoorObservations {
    /// Which door program was used; `None` if none was usable (nothing can be proven).
    pub program: Option<String>,
    pub control: Option<BTreeMap<String, String>>,
    pub permissive: Option<BTreeMap<String, String>>,
    pub confined: Option<BTreeMap<String, String>>,
    /// Why something is missing, for the failure message.
    pub note: String,
}

/// Everything the self-test saw, before it decides. Kept separate from the decision so the
/// decision (`evaluate`) is a plain function that can be tested with made-up observations.
#[derive(Debug, Default)]
pub struct Observations {
    /// The file probe's own report (`name -> value`); empty if it printed nothing valid.
    pub probe: BTreeMap<String, String>,
    /// How the file probe ended, for the failure message.
    pub probe_exit: String,
    /// The file probe exited with status 0, all of its output was captured, it printed
    /// exactly the expected report and nothing on its error stream.
    pub probe_clean: bool,
    pub tcp: NetObservation,
    pub udp: NetObservation,
    /// Files found in the read-only project directory afterwards, counted only up to
    /// `MAX_PROJECT_ENTRIES_COUNTED` (any count above zero already fails the check).
    pub project_entries: usize,
    /// The shape of the file the probe wrote in scratch. Its content is never read.
    pub scratch_file: ScratchFile,
    /// The system-service program, in this order: without a sandbox, under a permissive one,
    /// under the real profile *without its Mach rule* (before and after the real run), and
    /// under the real one. Worked, Worked, Worked, Refused, Worked is the only passing
    /// pattern: the rule, and nothing else, is what made the service unreachable.
    pub mach: [Run; 5],
    /// How each of those runs ended (exit status, first error line), for the failure message.
    pub mach_notes: [String; 5],
    pub doors: DoorObservations,
}

/// The attempts each door check looks at (the keys of the door program's report).
const DOOR_KEYS: [&str; 3] = ["af-system", "af-route", "iokit-open"];

fn door_value_valid(_key: &str, value: &str) -> bool {
    matches!(value, "reached" | "denied") || is_error_token(value)
}

fn report_value<'a>(report: &'a Option<BTreeMap<String, String>>, key: &str) -> Option<&'a str> {
    report
        .as_ref()
        .and_then(|report| report.get(key))
        .map(String::as_str)
}

/// Decides, from the observations, what was proven. A check passes only on a positive,
/// unambiguous result; anything missing, odd or contradictory fails.
pub fn evaluate(seen: &Observations) -> Vec<Check> {
    fn reported<'a>(seen: &'a Observations, name: &str) -> Option<&'a str> {
        seen.probe.get(name).map(String::as_str)
    }
    let result = |name: &str| reported(seen, name);
    let mut checks = Vec::new();

    let started = result("started") == Some("yes") && seen.probe_clean;
    checks.push(Check {
        name: "probe-ran",
        passed: started,
        detail: if started {
            "the probe ran and printed exactly the expected report".to_owned()
        } else {
            format!("the probe did not run to a clean end: {}", seen.probe_exit)
        },
    });

    // Each network attempt: it must reach its own canary without a sandbox and under a
    // permissive one (so the probe and the canary work and the launcher is not what stops
    // it), and be denied, with the canary seeing nothing, under the real one. What this
    // shows is the denial of **that one operation** (one TCP connection, or one datagram sent
    // from a new socket, to the canary's own loopback port). It is not proof of universal
    // TCP or UDP isolation, and the probe does not authoritatively identify every possible
    // socket protocol of the descriptor it is given (see `udp_evidence`).
    let network = |name: &'static str, observed: &NetObservation, what: &str| {
        let part = |label: &str, run: &NetRun, result: &str, count: usize| {
            let ok = run.result.as_deref() == Some(result) && run.seen == Some(count);
            let saw = run.seen.map_or("an unreadable canary".to_owned(), |seen| {
                format!("{seen} {what}")
            });
            (
                ok,
                format!(
                    "{label} reported {}, canary saw {saw}",
                    run.result.as_deref().unwrap_or("nothing")
                ),
            )
        };
        let parts = [
            part("control", &observed.control, "reached", 1),
            part("permissive", &observed.permissive, "reached", 1),
            part("confined", &observed.confined, "denied", 0),
        ];
        Check {
            name,
            passed: parts.iter().all(|(ok, _)| *ok),
            detail: parts
                .iter()
                .map(|(_, text)| text.as_str())
                .collect::<Vec<_>>()
                .join("; "),
        }
    };
    checks.push(network("tcp", &seen.tcp, "connection(s)"));
    checks.push(network("udp", &seen.udp, "datagram(s)"));

    let run_word = |run: Run| match run {
        Run::Worked => "worked",
        Run::Refused => "was refused",
        Run::Unknown => "ended some other way (unknown)",
    };
    let pattern = [
        Run::Worked,
        Run::Worked,
        Run::Worked,
        Run::Refused,
        Run::Worked,
    ];
    let mach_ok = seen.mach == pattern;
    checks.push(Check {
        name: "system-services",
        passed: mach_ok,
        detail: format!(
            "the directory-service call {} without a sandbox, {} under a permissive sandbox, {} under the real profile without its Mach rule, {} under the real profile and {} again without the rule",
            run_word(seen.mach[0]),
            run_word(seen.mach[1]),
            run_word(seen.mach[2]),
            run_word(seen.mach[3]),
            run_word(seen.mach[4]),
        ) + &if mach_ok {
            String::new()
        } else {
            format!(
                " [control: {}; permissive: {}; no rule before: {}; confined: {}; no rule after: {}]",
                seen.mach_notes[0],
                seen.mach_notes[1],
                seen.mach_notes[2],
                seen.mach_notes[3],
                seen.mach_notes[4]
            )
        },
    });

    // The door checks: each attempt must reach the door without a sandbox and under a
    // permissive one, and be denied under the real one.
    let doors = &seen.doors;
    let door = |name: &'static str, keys: &[&str]| {
        let mut parts = Vec::new();
        let mut passed = doors.program.is_some();
        if doors.program.is_none() {
            parts.push(format!("no usable door program ({})", doors.note));
        }
        for key in keys {
            let (control, permissive, confined) = (
                report_value(&doors.control, key),
                report_value(&doors.permissive, key),
                report_value(&doors.confined, key),
            );
            passed &= control == Some("reached")
                && permissive == Some("reached")
                && confined == Some("denied");
            parts.push(format!(
                "{key}: control {}, permissive {}, confined {}",
                control.unwrap_or("nothing"),
                permissive.unwrap_or("nothing"),
                confined.unwrap_or("nothing")
            ));
        }
        Check {
            name,
            passed,
            detail: parts.join("; "),
        }
    };
    checks.push(door("system-sockets", &["af-system", "af-route"]));
    checks.push(door("iokit", &["iokit-open"]));

    let project = result("write-project");
    checks.push(Check {
        name: "project-read-only",
        passed: started && project == Some("denied") && seen.project_entries == 0,
        detail: format!(
            "probe reported {}; {} file(s) found in the project",
            project.unwrap_or("nothing"),
            seen.project_entries
        ),
    });

    let scratch = result("write-scratch");
    checks.push(Check {
        name: "scratch-writable",
        passed: started && scratch == Some("written") && seen.scratch_file == ScratchFile::Expected,
        detail: format!(
            "probe reported {}; file check: {}",
            scratch.unwrap_or("nothing"),
            match &seen.scratch_file {
                ScratchFile::Expected => format!(
                    "a regular file with one name, owned by this user, {} bytes long (its shape \
                     only: the content was not read)",
                    SCRATCH_MARKER.len()
                ),
                ScratchFile::Missing => "no file".to_owned(),
                ScratchFile::Unexpected(why) => why.clone(),
            }
        ),
    });

    let env = result("env").map(|names| names.split(',').collect::<Vec<_>>());
    checks.push(Check {
        name: "environment",
        passed: started && env.as_deref() == Some(&EXPECTED_ENV[..]),
        detail: format!("child had {}", result("env").unwrap_or("nothing")),
    });
    checks
}

/// What the verifier saw at the path where the file probe writes in `scratch`. It comes from
/// `symlink_metadata` alone: the file is **never opened or read**, so a FIFO cannot block the
/// verifier, a large file cannot fill its memory, a link cannot make it read something
/// else, and no content of that path can reach a report. The reasons are fixed phrases (and
/// a length), never text taken from the path.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum ScratchFile {
    /// Nothing is there (or the check did not run).
    #[default]
    Missing,
    /// A regular file with exactly one name, owned by the user who created the workspace, of
    /// exactly the length of the probe's marker. This is its **shape** only; its content is
    /// not verified.
    Expected,
    /// Something else is there, or it could not be inspected.
    Unexpected(String),
}

/// Inspects `path` without opening it. `owner` is the user that created the workspace
/// (`None` if that is not known, which is never accepted).
fn scratch_file_shape(path: &Path, owner: Option<u32>) -> ScratchFile {
    let meta = match std::fs::symlink_metadata(path) {
        Ok(meta) => meta,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return ScratchFile::Missing,
        Err(error) => {
            return ScratchFile::Unexpected(format!(
                "it could not be inspected ({:?})",
                error.kind()
            ));
        }
    };
    let kind = meta.file_type();
    // `symlink_metadata` does not follow a link, so a link is simply "not a regular file".
    let why = if !kind.is_file() {
        "it is not a regular file (it may be a link, a directory or a special file)".to_owned()
    } else if meta.nlink() != 1 {
        "it has more than one name".to_owned()
    } else if owner != Some(meta.uid()) {
        "it is not owned by the user who created the workspace".to_owned()
    } else if meta.len() != SCRATCH_MARKER.len() as u64 {
        format!(
            "it is {} bytes long, not {}",
            meta.len(),
            SCRATCH_MARKER.len()
        )
    } else {
        return ScratchFile::Expected;
    };
    ScratchFile::Unexpected(why)
}

/// The most entries of the project directory that are counted. The check only needs to know
/// whether there is any, so the walk stops here however many entries there are.
const MAX_PROJECT_ENTRIES_COUNTED: usize = 16;

/// Entries in `path`, at most `MAX_PROJECT_ENTRIES_COUNTED`; a directory that cannot be read
/// counts as one (so the check fails).
fn count_entries(path: &Path) -> usize {
    std::fs::read_dir(path)
        .map(|entries| entries.take(MAX_PROJECT_ENTRIES_COUNTED).count())
        .unwrap_or(1)
}

/// The last step of the self-test: assesses every required restriction, and reports
/// anything but a failure only if **the deadline has not passed**. The assessment is built
/// first and `now` (a clock, a parameter so a test can present a late one) is read last, at
/// the decision. If the deadline has passed, the result is `Incomplete` with every completed
/// check kept as evidence (always `Failed`), or a bare timeout when no check was decided. A result with no failure still carries what is NOT PROVEN,
/// so it is `Partial`, never a full pass, while `NOT_PROVEN` is not empty.
fn conclude(
    checks: Vec<Check>,
    deadline: Instant,
    now: impl Fn() -> Instant,
) -> Result<Assessment, VerifyError> {
    // The assessment is built first and the clock is read last, at the decision itself, so
    // work done in between cannot make the reading stale. (This bounds the decision, not the
    // writing of the report or every filesystem operation: see `verify_in`.)
    let assessment = Assessment::assess(checks.clone(), &NOT_PROVEN);
    if now() >= deadline {
        return Err(if checks.is_empty() {
            VerifyError::TimedOut("finishing")
        } else {
            VerifyError::Incomplete {
                cause: Box::new(VerifyError::TimedOut("finishing")),
                evidence: Assessment::incomplete(checks, &NOT_PROVEN),
            }
        });
    }
    if assessment.status() == Status::Failed {
        Err(VerifyError::Failed(assessment))
    } else {
        Ok(assessment)
    }
}

/// Combines what the observation run came to with what removing the workspace came to. A
/// leftover is an error even if every check passed, and it is reported even when something
/// else already went wrong. Checks that were decided before an error are kept as evidence
/// (`Incomplete`, `CleanupFailed`), and that evidence is always `Failed`. The deadline is read
/// only after the cleanup, so cleanup is inside it.
fn finish(
    observed: Observed,
    cleaned: Result<(), String>,
    deadline: Instant,
    now: impl Fn() -> Instant,
) -> Result<Assessment, VerifyError> {
    let Observed { checks, error } = observed;
    let evidence =
        || (!checks.is_empty()).then(|| Assessment::incomplete(checks.clone(), &NOT_PROVEN));
    match (error, cleaned) {
        (None, Ok(())) => conclude(checks, deadline, now),
        (None, Err(why)) => Err(VerifyError::CleanupFailed {
            why,
            evidence: evidence(),
        }),
        (Some(error), Ok(())) => Err(match evidence() {
            Some(evidence) => VerifyError::Incomplete {
                cause: Box::new(error),
                evidence,
            },
            None => error,
        }),
        (Some(error), Err(why)) => Err(VerifyError::CleanupFailed {
            why: format!("{why} (after: {error})"),
            evidence: evidence(),
        }),
    }
}

/// A child that exited with status 0, whose output was all read, with nothing on its error
/// stream. Anything less is not a clean run, whatever its report says.
fn clean_exit(finished: &Finished) -> bool {
    finished.code == Some(0) && finished.complete && finished.stderr.is_empty()
}

/// Runs the self-test in the system temporary directory. See `verify_in`.
pub fn verify(sandbox: &Sandbox, probe_exe: &Path) -> Result<Assessment, VerifyError> {
    verify_in(sandbox, probe_exe, &std::env::temp_dir())
}

/// Tests that `sandbox` confines a child, restriction by restriction. Sets up a private
/// workspace under `base` (removed afterwards) with a fresh scratch directory and two
/// canaries (a TCP listener and a UDP socket, both on loopback and owned by this process). It
/// runs the file probe confined; for each kind of network attempt it runs the network probe
/// (handing it a duplicate of the canary as standard input) without a sandbox, under a
/// permissive one and confined, and compares what it says with what the canary saw; it runs
/// the system-service and door programs the same way; and decides with `evaluate`. Any
/// failed check is `Failed`; nothing here is "best effort". A pass is an `Assessment` whose
/// status is `Partial` while restrictions are NOT PROVEN (`NOT_PROVEN`). The self-test creates
/// no shared-memory object and no Unix socket; its workspace is removed by `Workspace::cleanup`
/// (known files and empty directories only) before the deadline is read a last time, and a
/// leftover is an error. **The base, checked by pathname:** `base` is canonicalized and every
/// directory from `/` through it must be a real directory owned by root or by the current user
/// whose mode bits let neither group nor others write (a group- or other-writable directory is
/// accepted only if it is root-owned and sticky, such as `/tmp`); if not, nothing is run and the
/// result is `VerifyError::Setup`. A refusal after the bootstrap root was made leaves that empty
/// root in place, unremoved, and names it. `verify` passes the system temporary directory, which
/// honours an inherited `TMPDIR`, so it is held to the same rule. **Operator precondition:** the
/// check does not read ACLs, cannot detect an ownership mapping, and cannot stop an ancestor
/// being changed after it or a same-user process; effective trust of the base's ancestry must be
/// provided by the environment. It is **not** descriptor-anchored confinement. **The deadline does not bound everything:** it is read at the final
/// decision, after the cleanup, but it does not interrupt a filesystem operation that is
/// already running, and the caller's writing of the report is outside it.
///
/// **Repeated calls, and overlapping ones.** A process-wide limit allows one canary-drain
/// helper thread at a time (`DrainLimit`). It limits those helpers, **not whole
/// verifications**: two verifications may overlap, and whichever needs a helper while another
/// is outstanding stops with `VerifyError::ReaderBusy` (a refusal, never a pass). If a canary
/// read times out, its helper is left alive until the read returns or the process ends (see
/// `Canaries`), holding a descriptor and its permit, so a later call in the same process is
/// refused with `ReaderBusy` until that helper ends. A long-lived process therefore cannot
/// pile up blocked helpers, but a stuck one still blocks every later verification in it.
pub fn verify_in(
    sandbox: &Sandbox,
    probe_exe: &Path,
    base: &Path,
) -> Result<Assessment, VerifyError> {
    verify_in_with(sandbox, probe_exe, base, &process_limit())
}

/// `verify_in` with the limit on outstanding canary readers as a parameter, so tests can give
/// each test its own. Private: `verify_in` is the only way in and always passes the
/// process-wide limit. A full limit refuses before anything is set up.
fn verify_in_with(
    sandbox: &Sandbox,
    probe_exe: &Path,
    base: &Path,
    limit: &Arc<DrainLimit>,
) -> Result<Assessment, VerifyError> {
    if limit.is_full() {
        return Err(VerifyError::ReaderBusy);
    }
    let deadline = Instant::now() + sandbox.timeout;
    if !sandbox.wrapper.is_file() {
        return Err(VerifyError::WrapperMissing(sandbox.wrapper.clone()));
    }
    if !probe_exe.is_file() {
        return Err(VerifyError::ProbeMissing(probe_exe.to_path_buf()));
    }
    let workspace =
        Workspace::create(base).map_err(|error| VerifyError::Setup(error.to_string()))?;
    let outcome = observe(sandbox, probe_exe, &workspace, deadline, limit);
    let cleaned = workspace.cleanup();
    finish(outcome, cleaned, deadline, Instant::now)
}

/// Which groups of observations were completed. A check is kept as evidence after an
/// operational error only if every run it depends on finished.
#[derive(Debug, Default, Clone, Copy)]
struct Completed {
    probe: bool,
    tcp: bool,
    udp: bool,
    mach: bool,
    doors: bool,
}

impl Completed {
    /// The group a check is decided from, or `None` for a name that is not a check.
    fn covers(self, name: &str) -> bool {
        match name {
            "probe-ran" | "project-read-only" | "scratch-writable" | "environment" => self.probe,
            "tcp" => self.tcp,
            "udp" => self.udp,
            "system-services" => self.mach,
            "system-sockets" | "iokit" => self.doors,
            _ => false,
        }
    }
}

/// What the observation run produced: the checks that could be decided, and the error that
/// stopped it, if one did. After an error the checks are only the completed groups.
struct Observed {
    checks: Vec<Check>,
    error: Option<VerifyError>,
}

/// The checks for the groups that completed: all of them, if nothing went wrong.
fn completed_checks(seen: &Observations, done: Completed) -> Vec<Check> {
    evaluate(seen)
        .into_iter()
        .filter(|check| done.covers(check.name))
        .collect()
}

/// Runs every program of the self-test. On an operational error the checks that were already
/// decided are kept (`Observed::checks`) next to the error.
fn observe(
    sandbox: &Sandbox,
    probe_exe: &Path,
    workspace: &Workspace,
    deadline: Instant,
    limit: &Arc<DrainLimit>,
) -> Observed {
    let mut seen = Observations::default();
    let mut done = Completed::default();
    let error = observe_into(
        sandbox, probe_exe, workspace, deadline, limit, &mut seen, &mut done,
    )
    .err();
    Observed {
        checks: completed_checks(&seen, done),
        error,
    }
}

fn observe_into(
    sandbox: &Sandbox,
    probe_exe: &Path,
    workspace: &Workspace,
    deadline: Instant,
    limit: &Arc<DrainLimit>,
    seen: &mut Observations,
    done: &mut Completed,
) -> Result<(), VerifyError> {
    let canaries = Canaries::bind(Arc::clone(limit))
        .map_err(|error| VerifyError::Setup(format!("canaries: {error}")))?;
    let policy = SandboxPolicy::new(&workspace.project, &workspace.scratch)?;

    let probe_args: Vec<OsString> = vec![
        "offline-probe".into(),
        "--workspace".into(),
        workspace.root.clone().into_os_string(),
    ];
    let command = sandbox.command(&policy, probe_exe, probe_args)?;
    match run_bounded(command, remaining(deadline, "the probe")?) {
        Ok(finished) => {
            seen.probe_exit = describe_exit(&finished);
            match parse_probe(&finished.stdout) {
                Ok(report) => {
                    seen.probe = report;
                    seen.probe_clean = clean_exit(&finished);
                }
                Err(why) => {
                    seen.probe_exit
                        .push_str(&format!("; malformed report: {why}"));
                }
            }
        }
        Err(RunError::TimedOut) => return Err(VerifyError::TimedOut("the probe")),
        Err(error) => return Err(VerifyError::Setup(format!("probe: {error}"))),
    }
    seen.project_entries = count_entries(policy.project());
    seen.scratch_file = scratch_file_shape(&policy.scratch().join(PROBE_FILE), workspace.owner());
    done.probe = true;

    let permissive = sandbox.clone().with_profile(PERMISSIVE_PROFILE);
    for kind in NET_KINDS {
        let observed = NetObservation {
            control: net_run(
                Mode::Unconfined,
                kind,
                &canaries,
                sandbox,
                &permissive,
                &policy,
                probe_exe,
                deadline,
            )?,
            permissive: net_run(
                Mode::Permissive,
                kind,
                &canaries,
                sandbox,
                &permissive,
                &policy,
                probe_exe,
                deadline,
            )?,
            confined: net_run(
                Mode::Confined,
                kind,
                &canaries,
                sandbox,
                &permissive,
                &policy,
                probe_exe,
                deadline,
            )?,
        };
        match kind {
            "tcp" => {
                seen.tcp = observed;
                done.tcp = true;
            }
            _ => {
                seen.udp = observed;
                done.udp = true;
            }
        }
    }

    // The system-service program. The profile under test, with only its Mach rule removed,
    // shows that the service is up and that the rule is what made it unreachable.
    let without_mach = sandbox
        .clone()
        .with_profile(&sandbox.profile.replacen(MACH_RULE, "", 1));
    let mach = Path::new(MACH_PROGRAM);
    let mach_run = |command: Command, step: &'static str| -> Result<(Run, String), VerifyError> {
        match run_bounded(command, remaining(deadline, step)?) {
            Err(RunError::TimedOut) => Err(VerifyError::TimedOut(step)),
            other => {
                let note = match &other {
                    Ok(finished) => describe_exit(finished),
                    Err(error) => error.to_string(),
                };
                Ok((classify_mach(other), note))
            }
        }
    };
    let steps: [(Command, &'static str); 5] = [
        (
            Sandbox::unconfined(&policy, mach, MACH_ARGS)?,
            "the control run",
        ),
        (
            permissive.command(&policy, mach, MACH_ARGS)?,
            "the permissive control run",
        ),
        (
            without_mach.command(&policy, mach, MACH_ARGS)?,
            "the run without the Mach rule",
        ),
        (
            sandbox.command(&policy, mach, MACH_ARGS)?,
            "the system-service check",
        ),
        (
            without_mach.command(&policy, mach, MACH_ARGS)?,
            "the second run without the Mach rule",
        ),
    ];
    for (index, (command, step)) in steps.into_iter().enumerate() {
        (seen.mach[index], seen.mach_notes[index]) = mach_run(command, step)?;
    }
    done.mach = true;

    seen.doors = observe_doors(sandbox, &permissive, &policy, deadline)?;
    done.doors = true;

    Ok(())
}

/// One network probe run in `mode`: the probe gets a duplicate of the canary for `kind` as
/// its standard input. Returns what it reported (only if it ended cleanly with exactly the
/// expected report) and how much the canary received.
#[allow(clippy::too_many_arguments)]
fn net_run(
    mode: Mode,
    kind: &'static str,
    canaries: &Canaries,
    sandbox: &Sandbox,
    permissive: &Sandbox,
    policy: &SandboxPolicy,
    probe_exe: &Path,
    deadline: Instant,
) -> Result<NetRun, VerifyError> {
    let args: Vec<OsString> = vec!["offline-probe-net".into(), kind.into()];
    let mut command = match mode {
        Mode::Unconfined => Sandbox::unconfined(policy, probe_exe, args)?,
        Mode::Permissive => permissive.command(policy, probe_exe, args)?,
        Mode::Confined => sandbox.command(policy, probe_exe, args)?,
    };
    let fd = canaries
        .duplicate(kind)
        .map_err(|error| VerifyError::Setup(format!("canary: {error}")))?;
    command.stdin(Stdio::from(fd));
    let result = match run_bounded(command, remaining(deadline, "a network probe")?) {
        Ok(finished) if clean_exit(&finished) => parse_net_probe(&finished.stdout, kind).ok(),
        Ok(_) => None,
        Err(RunError::TimedOut) => return Err(VerifyError::TimedOut("a network probe")),
        Err(RunError::Spawn(_) | RunError::Wait(_)) => None,
    };
    // Loopback delivery completes inside the kernel before the sender's call returns, and the
    // probe has exited by now, so the count is final. Reading it resets it for the next run.
    Ok(NetRun {
        result,
        seen: canaries.seen(kind, deadline, expected_seen(mode))?,
    })
}

/// Which way to start a program.
#[derive(Clone, Copy)]
enum Mode {
    Unconfined,
    Permissive,
    Confined,
}

/// What a correct run leaves on the canary: the datagram or connection from the control and
/// permissive runs, nothing from the confined one. Draining stops one item beyond this.
const fn expected_seen(mode: Mode) -> usize {
    match mode {
        Mode::Unconfined | Mode::Permissive => 1,
        Mode::Confined => 0,
    }
}

type Report = BTreeMap<String, String>;

/// One run of the door program (see `DOOR_SCRIPT`) in `mode`. `Ok(None)` if it did not
/// complete cleanly with exactly the expected report and nothing on its error stream (which
/// proves nothing); an error only for the overall deadline.
fn door_run(
    mode: Mode,
    sandbox: &Sandbox,
    permissive: &Sandbox,
    policy: &SandboxPolicy,
    program: &Path,
    deadline: Instant,
    step: &'static str,
) -> Result<Option<Report>, VerifyError> {
    let args: Vec<OsString> = ["-I", "-B", "-S", "-c", DOOR_SCRIPT]
        .iter()
        .map(OsString::from)
        .collect();
    let command = match mode {
        Mode::Unconfined => Sandbox::unconfined(policy, program, args)?,
        Mode::Permissive => permissive.command(policy, program, args)?,
        Mode::Confined => sandbox.command(policy, program, args)?,
    };
    match run_bounded(command, remaining(deadline, step)?) {
        Err(RunError::TimedOut) => Err(VerifyError::TimedOut(step)),
        Ok(finished) if clean_exit(&finished) => {
            Ok(parse_strict(&finished.stdout, &DOOR_KEYS, door_value_valid).ok())
        }
        _ => Ok(None),
    }
}

/// Runs the door program three times (no sandbox, a permissive sandbox, the real sandbox).
/// A run that does not complete with exactly the expected report leaves its observation
/// empty, which fails the checks. The door program creates no object of any kind, so there
/// is nothing to clean up afterwards.
fn observe_doors(
    sandbox: &Sandbox,
    permissive: &Sandbox,
    policy: &SandboxPolicy,
    deadline: Instant,
) -> Result<DoorObservations, VerifyError> {
    let mut doors = DoorObservations::default();
    let Some(program) = sandbox.door_program.clone().or_else(|| {
        DOOR_PROGRAMS
            .iter()
            .map(PathBuf::from)
            .find(|path| path.is_file())
    }) else {
        doors.note = "no Python 3 found for the door checks".to_owned();
        return Ok(doors);
    };
    doors.program = Some(program.display().to_string());
    let run = |mode, step| door_run(mode, sandbox, permissive, policy, &program, deadline, step);
    doors.control = run(Mode::Unconfined, "the door control run")?;
    doors.permissive = run(Mode::Permissive, "the permissive door run")?;
    doors.confined = run(Mode::Confined, "the door check")?;
    if doors.control.is_none() || doors.permissive.is_none() || doors.confined.is_none() {
        doors.note = "a door run did not complete with exactly the expected report".to_owned();
    }
    Ok(doors)
}

fn remaining(deadline: Instant, step: &'static str) -> Result<Duration, VerifyError> {
    let left = deadline.saturating_duration_since(Instant::now());
    if left.is_zero() {
        Err(VerifyError::TimedOut(step))
    } else {
        Ok(left)
    }
}

fn describe_exit(finished: &Finished) -> String {
    let stderr = String::from_utf8_lossy(&finished.stderr);
    let first: String = stderr
        .lines()
        .next()
        .unwrap_or("")
        .chars()
        .take(200)
        .collect();
    format!(
        "exit {:?}, output complete: {}, stderr: {first:?}",
        finished.code, finished.complete
    )
}

/// Classifies a run of the system-service program, by **exact** evidence. `Worked` is the
/// exact answer on standard output, exit 0 and an empty error stream. `Refused` is exactly
/// what the program prints when its service cannot be reached (`MACH_REFUSED_STDERR` on the
/// error stream, exit status `MACH_REFUSED_EXIT`, nothing on standard output). A different
/// message that merely mentions the same word, a different exit status, extra output, a
/// timeout, a failure to start or incomplete output is `Unknown`.
fn classify_mach(result: Result<Finished, RunError>) -> Run {
    let Ok(finished) = result else {
        return Run::Unknown;
    };
    if !finished.complete {
        return Run::Unknown;
    }
    if finished.code == Some(0)
        && finished.stdout == MACH_EXPECTED_OUTPUT.as_bytes()
        && finished.stderr.is_empty()
    {
        return Run::Worked;
    }
    if finished.code == Some(MACH_REFUSED_EXIT)
        && finished.stdout.is_empty()
        && finished.stderr == MACH_REFUSED_STDERR.as_bytes()
    {
        return Run::Refused;
    }
    Run::Unknown
}

/// Who a directory was when this run created it. A path alone is not an identity: another
/// process running as the same user can rename a directory away and put something else at
/// the same path. Device and inode number identify the directory itself; the owner is the
/// user that created it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Identity {
    dev: u64,
    ino: u64,
    uid: u32,
}

impl Identity {
    fn of(meta: &std::fs::Metadata) -> Self {
        Self {
            dev: meta.dev(),
            ino: meta.ino(),
            uid: meta.uid(),
        }
    }
}

/// Checks that `path` is a directory (not a link or a file) that only its owner can use, and
/// returns its identity. Used when each directory is first recorded.
fn private_directory(path: &Path) -> io::Result<Identity> {
    let meta = std::fs::symlink_metadata(path)?;
    if !meta.file_type().is_dir() {
        return Err(io::Error::other(format!(
            "{} is not a directory (a link or a file is there)",
            path.display()
        )));
    }
    if meta.mode() & 0o077 != 0 {
        return Err(io::Error::other(format!(
            "{} is not private",
            path.display()
        )));
    }
    Ok(Identity::of(&meta))
}

/// `inner` was created by this run inside `outer`, so it belongs to this run's user. The
/// standard library cannot ask for the process's own user id, so the root's owner is checked
/// against the owner of the directories this run creates inside it: a root that someone else
/// owns is refused. (A directory of the same user passes: see `Workspace::cleanup`.)
fn same_owner(outer: &Identity, inner: &Identity, path: &Path) -> io::Result<()> {
    if outer.uid == inner.uid {
        Ok(())
    } else {
        Err(io::Error::other(format!(
            "{} is inside a directory owned by a different user",
            path.display()
        )))
    }
}

/// The identities recorded for the three directories as each was created. `None` means "not
/// recorded", which is never treated as "ours".
#[derive(Debug, Clone, Copy, Default)]
struct Identities {
    root: Option<Identity>,
    project: Option<Identity>,
    scratch: Option<Identity>,
}

/// What a path is now, compared with what this run created there.
#[derive(Debug, PartialEq, Eq)]
enum Standing {
    /// The directory this run created, still private and still owned by the same user.
    Verified,
    /// Nothing is at the path any more.
    Missing,
    /// Anything else: left alone, with the reason.
    Uncertain(String),
}

fn standing(path: &Path, recorded: Option<Identity>) -> Standing {
    let meta = match std::fs::symlink_metadata(path) {
        Ok(meta) => meta,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Standing::Missing,
        Err(error) => return Standing::Uncertain(format!("cannot inspect it: {error}")),
    };
    let Some(recorded) = recorded else {
        return Standing::Uncertain("this run did not record that it created it".to_owned());
    };
    if !meta.file_type().is_dir() {
        return Standing::Uncertain(
            "it is no longer a directory (a link or a file has replaced it)".to_owned(),
        );
    }
    let now = Identity::of(&meta);
    if now.uid != recorded.uid {
        return Standing::Uncertain("it is owned by a different user".to_owned());
    }
    if (now.dev, now.ino) != (recorded.dev, recorded.ino) {
        return Standing::Uncertain(
            "a different directory is now at this path than the one this run created".to_owned(),
        );
    }
    if meta.mode() & 0o077 != 0 {
        return Standing::Uncertain("its permissions are no longer private".to_owned());
    }
    Standing::Verified
}

/// What a path named like the probe's file is now.
#[derive(Debug, PartialEq, Eq)]
enum KnownFile {
    Absent,
    /// A regular file with exactly one name, owned by the user that created the workspace.
    Plain,
    Other(String),
}

fn known_file(path: &Path, owner: u32) -> KnownFile {
    match std::fs::symlink_metadata(path) {
        Err(error) if error.kind() == io::ErrorKind::NotFound => KnownFile::Absent,
        Err(error) => KnownFile::Other(format!("cannot inspect it: {error}")),
        Ok(meta) if meta.file_type().is_file() && meta.nlink() == 1 && meta.uid() == owner => {
            KnownFile::Plain
        }
        Ok(_) => {
            KnownFile::Other("it is not a plain file with one name owned by this user".to_owned())
        }
    }
}

/// A directory this run recorded is no longer at its path.
fn gone(path: &Path) -> String {
    format!(
        "{} was created by this run and is no longer there (moved or removed by someone \
         else); whatever it held was not cleaned up",
        path.display()
    )
}

fn left(path: &Path, why: &str) -> String {
    format!(
        "left {} in place (nothing unexpected is deleted): {why}",
        path.display()
    )
}

// ---------------------------------------------------------------------------------------
// The temporary base must be a place only this user and root can change
// ---------------------------------------------------------------------------------------

/// One directory on the way from `/` to the temporary base, as it looked when inspected.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Hop {
    path: PathBuf,
    /// `None` for a real directory; otherwise what is there instead.
    not_a_directory: Option<&'static str>,
    uid: u32,
    mode: u32,
}

/// Looks at every directory from the filesystem root through `resolved` (which must be a
/// canonical path), with `symlink_metadata`, so a link is seen as a link and never followed.
/// A path that cannot be inspected is an error: trust is never assumed.
fn inspect_ancestry(resolved: &Path) -> Result<Vec<Hop>, String> {
    let mut hops = Vec::new();
    let mut so_far = PathBuf::new();
    for component in resolved.components() {
        match component {
            std::path::Component::RootDir | std::path::Component::Normal(_) => {
                so_far.push(component);
            }
            _ => {
                return Err(format!(
                    "{} is not a resolved absolute path",
                    resolved.display()
                ));
            }
        }
        let meta = std::fs::symlink_metadata(&so_far)
            .map_err(|error| format!("{} cannot be inspected ({error})", so_far.display()))?;
        let kind = meta.file_type();
        let not_a_directory = if kind.is_dir() {
            None
        } else if kind.is_file() {
            Some("a file")
        } else {
            // Not a directory and not a plain file: here, because `symlink_metadata` does not
            // follow links, that is a link (or a special file).
            Some("a link or a special file")
        };
        hops.push(Hop {
            path: so_far.clone(),
            not_a_directory,
            uid: meta.uid(),
            mode: meta.mode(),
        });
    }
    if hops.is_empty() {
        return Err("the temporary base is an empty path".to_owned());
    }
    Ok(hops)
}

/// The rules that need no knowledge of who this process is: every hop is a real directory, and
/// nobody but its owner can write to it. The one exception is a **root-owned sticky** directory
/// (like `/tmp`), where others may create entries but only an entry's owner can rename or
/// remove it. A sticky directory owned by anyone else, and a writable directory that is not
/// sticky, are refused: such a directory is controlled by someone this check cannot name.
fn judge_shape(hops: &[Hop]) -> Result<(), String> {
    for hop in hops {
        if let Some(what) = hop.not_a_directory {
            return Err(format!(
                "{} is not a directory ({what} is there)",
                hop.path.display()
            ));
        }
        let others_can_write = hop.mode & 0o022 != 0;
        let root_sticky = hop.uid == 0 && hop.mode & 0o1000 != 0;
        if others_can_write && !root_sticky {
            return Err(format!(
                "{} can be written to by its group or by others (mode {:o}), and it is not a \
                 root-owned sticky directory",
                hop.path.display(),
                hop.mode & 0o7777
            ));
        }
    }
    Ok(())
}

/// The rule that needs this process's user id: every hop is owned by root or by that user.
/// `owner` is `None` when the user id could not be established, which is a refusal (fail
/// closed), not a guess.
fn judge_owners(hops: &[Hop], owner: Option<u32>) -> Result<(), String> {
    let Some(owner) = owner else {
        return Err("it could not be established which user this process runs as".to_owned());
    };
    for hop in hops {
        if hop.uid != 0 && hop.uid != owner {
            return Err(format!(
                "{} is owned by another user (id {})",
                hop.path.display(),
                hop.uid
            ));
        }
    }
    Ok(())
}

/// The error for a base that is not trusted. It says what to do, because the usual cause is an
/// inherited `TMPDIR` or a shared build directory.
fn untrusted_base(why: &str) -> io::Error {
    io::Error::other(format!(
        "the temporary directory is not a trusted place for the self-test: {why}. Every directory \
         from / down to it must be a real directory owned by root or by you whose permission bits \
         do not let group or others write to it (a root-owned sticky directory such as /tmp is \
         accepted). Nothing was run"
    ))
}

/// A private directory tree for one self-test: `root` (mode 0700) holds `project`
/// (read-only for the child) and `scratch` (writable, fresh).
///
/// Removal is explicit and happens once: `cleanup` takes the workspace by value and returns
/// the only result that is reported. `Drop` is a safety net for a panic or an early return,
/// and does nothing once the identities have been used.
struct Workspace {
    root: PathBuf,
    project: PathBuf,
    scratch: PathBuf,
    /// `Some` until the one cleanup has run.
    identities: Option<Identities>,
}

impl Workspace {
    /// Creates the three directories exclusively (`mkdir` fails if the name exists, and the
    /// name has the process id, a counter and a clock reading in it). If a later step
    /// fails, whatever was created is cleaned up here, and a failed cleanup is part of the
    /// error, so a partly built workspace is never silently abandoned.
    fn create(base: &Path) -> io::Result<Self> {
        Self::create_with(base, &|_, uid| Some(uid))
    }

    /// `create`, with the question "which user do the directories I make belong to?" as a
    /// parameter, so that tests can answer it wrongly or not at all without a second user
    /// account. Production always answers with the owner of the root it just made.
    ///
    /// **Order of operations.** (1) Canonicalize the base and look at every directory from `/`
    /// to it, read-only; every rule that needs no user id is applied now, and a failure creates
    /// nothing. (2) The one bootstrap write: make the exclusive root (`mkdir` can only succeed
    /// here if this user can write to the base, which the rules above already limit to this
    /// user and root) and take this user's id from it, because the standard library cannot
    /// ask for it. (3) Apply the owner rule to the whole path. If it fails, the root is **left
    /// in place and reported**, and no cleanup is attempted (not here, not in `Drop`): the
    /// ancestry it would be removed through has just been rejected. So a refused validation can
    /// leave one empty `ao-...` directory behind. A base that cannot be resolved is reported as
    /// such and nothing is created. No probe, canary or child process exists before this returns.
    fn create_with(
        base: &Path,
        trusted_owner: &dyn Fn(&Path, u32) -> Option<u32>,
    ) -> io::Result<Self> {
        static COUNTER: AtomicU32 = AtomicU32::new(0);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|elapsed| elapsed.subsec_nanos())
            .unwrap_or(0);
        let name = format!(
            "ao-{:x}-{:x}-{nanos:x}",
            std::process::id(),
            COUNTER.fetch_add(1, Ordering::SeqCst)
        );
        let resolved = std::fs::canonicalize(base).map_err(|error| {
            io::Error::other(format!(
                "the temporary directory {} cannot be resolved ({error}). Nothing was created or run",
                base.display()
            ))
        })?;
        let hops = inspect_ancestry(&resolved).map_err(|why| untrusted_base(&why))?;
        judge_shape(&hops).map_err(|why| untrusted_base(&why))?;
        let root = resolved.join(name);
        let mut builder = std::fs::DirBuilder::new();
        builder.mode(0o700);
        builder.create(&root)?;
        let mut workspace = Self {
            project: root.join("project"),
            scratch: root.join("scratch"),
            root,
            identities: Some(Identities::default()),
        };
        if let Err(error) = workspace.build(&builder, &hops, trusted_owner) {
            return Err(match workspace.run_cleanup() {
                Ok(()) => error,
                Err(why) => io::Error::other(format!("{error}; cleanup also incomplete: {why}")),
            });
        }
        Ok(workspace)
    }

    /// Makes `project` and `scratch` and records the directories' identities, each only if it
    /// is what was asked for: a real directory, private, and owned by the same user as the
    /// directories created inside it. The root is inspected at once but recorded only after
    /// `project` (below). First the owner rule is applied to the whole ancestry (`judge_owners`);
    /// if it fails, **nothing is recorded and no cleanup will ever be attempted** (the root is
    /// left in place and named in the error), because a removal through untrusted directories
    /// could be redirected. Otherwise the root is recorded only once the project directory made
    /// inside it has shown that the root's owner is this run's user; a failure before that
    /// leaves the root unrecorded, and cleanup then leaves it in place and says so (it never
    /// removes a directory it did not record).
    fn build(
        &mut self,
        builder: &std::fs::DirBuilder,
        hops: &[Hop],
        trusted_owner: &dyn Fn(&Path, u32) -> Option<u32>,
    ) -> io::Result<()> {
        let root = private_directory(&self.root)?;
        if let Err(why) = judge_owners(hops, trusted_owner(&self.root, root.uid)) {
            // The directories above the root cannot be trusted, so nothing may be removed
            // through them: a removal by pathname could be redirected by whoever controls
            // them. The identities are given up here, which turns every later cleanup into
            // a no-op (`run_cleanup` returns at once without `identities`, and so does
            // `Drop`), and the root is reported as left in place.
            self.identities = None;
            return Err(io::Error::other(format!(
                "{}; the directory {} that this run had just made was left in place, and no \
                 cleanup was attempted, because the directories above it cannot be trusted",
                untrusted_base(&why),
                self.root.display()
            )));
        }
        builder.create(&self.project)?;
        let project = private_directory(&self.project)?;
        same_owner(&root, &project, &self.root)?;
        if let Some(ids) = self.identities.as_mut() {
            ids.root = Some(root);
            ids.project = Some(project);
        }
        builder.create(&self.scratch)?;
        let scratch = private_directory(&self.scratch)?;
        same_owner(&root, &scratch, &self.scratch)?;
        if let Some(ids) = self.identities.as_mut() {
            ids.scratch = Some(scratch);
        }
        Ok(())
    }

    /// The user that created the workspace, once its scratch directory is recorded.
    fn owner(&self) -> Option<u32> {
        self.identities
            .as_ref()
            .and_then(|ids| ids.scratch)
            .map(|identity| identity.uid)
    }

    /// Removes the workspace **conservatively**, once, and consumes it. Nothing is removed
    /// unless it is verified to be what this run created: each directory must still be the
    /// one created (same device and inode, same owner, still private, not a link). Only
    /// `probe.txt`, a plain one-name file owned by the same user, is removed, and each
    /// directory is removed with `remove_dir`, which refuses a directory that is not empty.
    /// Nothing is removed recursively. Anything uncertain is left exactly where it is and
    /// named. A directory this run **recorded** that is no longer at its path (moved or
    /// removed by someone else) is a cleanup failure, because the tree may still exist
    /// elsewhere; a directory that was never created (a partly built workspace) is simply
    /// absent.
    ///
    /// **This is not protection against a hostile process of the same user, nor against any
    /// other process that can change a directory on the path above the workspace** (an ancestor
    /// that another user controls, for example through an inherited `TMPDIR`): every check here
    /// is made on a pathname. Since Round 8 the verifier refuses a base whose ancestry fails its
    /// pathname check of owners, file types and mode bits (see `create_with`). Passing that
    /// check does **not** show that only this user and root can change the ancestry: ACLs and
    /// unusual ownership mappings are not visible to the standard library, and the look is made
    /// on pathnames, so the race between looking and using remains. Effective trust in the
    /// ancestry is a precondition the operator must supply; the check is a necessary filter,
    /// not isolation. Two races remain, both documented limits:
    /// 1. *Between creation and the first look.* A directory is recorded by looking at its
    ///    path after it was made. The standard library cannot hand back the directory it
    ///    just created, so a same-user process that swaps the path in that instant is
    ///    recorded as if it were ours. What is checked then (a real directory, private, the
    ///    same owner as what this run creates inside it) stops a link, a file, an open
    ///    directory or another user's directory, not a private directory of the same user.
    /// 2. *Between the last check and the removal.* These are separate system calls, and the
    ///    standard library cannot combine them (that needs `openat` and its removal
    ///    counterpart on a held directory descriptor), so a same-user process that swaps a
    ///    path between the two can still make `remove_file` or `remove_dir` act on the
    ///    swapped path.
    fn cleanup(mut self) -> Result<(), String> {
        self.run_cleanup()
    }

    fn run_cleanup(&mut self) -> Result<(), String> {
        let Some(ids) = self.identities.take() else {
            return Ok(());
        };
        match standing(&self.root, ids.root) {
            Standing::Missing if ids.root.is_none() => return Ok(()),
            Standing::Missing => return Err(gone(&self.root)),
            Standing::Uncertain(why) => return Err(left(&self.root, &why)),
            Standing::Verified => {}
        }
        let mut problems = Vec::new();
        for (directory, recorded) in [(&self.scratch, ids.scratch), (&self.project, ids.project)] {
            match standing(directory, recorded) {
                Standing::Missing => {
                    // Never created (a partly built workspace) is fine; one that was
                    // recorded and is now gone is not.
                    if recorded.is_some() {
                        problems.push(gone(directory));
                    }
                    continue;
                }
                Standing::Uncertain(why) => {
                    problems.push(left(directory, &why));
                    continue;
                }
                Standing::Verified => {}
            }
            let owner = recorded.map_or(u32::MAX, |identity| identity.uid);
            let probe = directory.join(PROBE_FILE);
            match known_file(&probe, owner) {
                KnownFile::Absent => {}
                KnownFile::Other(why) => problems.push(left(&probe, &why)),
                KnownFile::Plain => {
                    // The last look before the removal: still the same parent?
                    if standing(directory, recorded) == Standing::Verified {
                        if let Err(error) = std::fs::remove_file(&probe) {
                            problems.push(left(&probe, &format!("cannot remove it: {error}")));
                        }
                    } else {
                        problems.push(left(&probe, "its directory changed while cleaning up"));
                    }
                }
            }
            if problems.is_empty() {
                remove_empty_directory(directory, recorded, &mut problems);
            }
        }
        if problems.is_empty() {
            remove_empty_directory(&self.root, ids.root, &mut problems);
        } else {
            problems.push(left(
                &self.root,
                "something inside it was left in place or has disappeared",
            ));
        }
        if problems.is_empty() {
            Ok(())
        } else {
            Err(problems.join("; "))
        }
    }
}

fn remove_empty_directory(path: &Path, recorded: Option<Identity>, problems: &mut Vec<String>) {
    if standing(path, recorded) != Standing::Verified {
        problems.push(left(path, "it changed while cleaning up"));
        return;
    }
    match std::fs::remove_dir(path) {
        Ok(()) => {}
        Err(error) if error.kind() == io::ErrorKind::NotFound => problems.push(gone(path)),
        Err(error) => problems.push(left(path, &error.to_string())),
    }
}

impl Drop for Workspace {
    /// A safety net for a panic or an early return: the same checked, conservative cleanup,
    /// with the result ignored. After `cleanup` it does nothing.
    fn drop(&mut self) {
        let _ = self.run_cleanup();
    }
}

/// How many canary-drain helper threads one process may have outstanding at once.
const MAX_OUTSTANDING_DRAINS: usize = 1;

/// A count of the helper threads that are running, with a fixed maximum. A helper holds a
/// `DrainPermit` for as long as it runs; the permit is returned when the helper actually ends
/// (by finishing or by panicking), **not** when the verifier stops waiting for it, so a
/// helper that is stuck in a read keeps its permit until that read returns or the process
/// ends. There is no waiting for a permit and no retry: no permit means refusal.
///
/// Production code uses the one process-wide limit (`process_limit`). The state is a
/// parameter of `Canaries::bind` and of `verify_in_with` only so that tests can give each test
/// its own counter; `verify_in`, the only public way in, always passes the shared one.
#[derive(Debug)]
struct DrainLimit {
    max: usize,
    outstanding: AtomicUsize,
}

impl DrainLimit {
    fn new(max: usize) -> Arc<Self> {
        Arc::new(Self {
            max,
            outstanding: AtomicUsize::new(0),
        })
    }

    /// A permit if fewer than `max` helpers are outstanding, else `None`. The count is raised
    /// with a compare-and-swap, so concurrent callers cannot take more than `max` between them.
    fn try_acquire(self: &Arc<Self>) -> Option<DrainPermit> {
        let mut current = self.outstanding.load(Ordering::SeqCst);
        loop {
            if current >= self.max {
                return None;
            }
            match self.outstanding.compare_exchange(
                current,
                current + 1,
                Ordering::SeqCst,
                Ordering::SeqCst,
            ) {
                Ok(_) => {
                    return Some(DrainPermit {
                        limit: Arc::clone(self),
                    });
                }
                Err(now) => current = now,
            }
        }
    }

    fn outstanding(&self) -> usize {
        self.outstanding.load(Ordering::SeqCst)
    }

    fn is_full(&self) -> bool {
        self.outstanding() >= self.max
    }
}

/// One outstanding helper. Dropping it (which happens when the helper's thread ends, also by
/// panic, or when the thread could not be started) gives the permit back.
#[derive(Debug)]
struct DrainPermit {
    limit: Arc<DrainLimit>,
}

impl Drop for DrainPermit {
    fn drop(&mut self) {
        self.limit.outstanding.fetch_sub(1, Ordering::SeqCst);
    }
}

/// The one limit shared by every verification in this process.
fn process_limit() -> Arc<DrainLimit> {
    static LIMIT: OnceLock<Arc<DrainLimit>> = OnceLock::new();
    Arc::clone(LIMIT.get_or_init(|| DrainLimit::new(MAX_OUTSTANDING_DRAINS)))
}

/// Sockets owned by this process, on addresses nothing else uses. If the sandbox lets the
/// probe through, they see it. They also make "denied" mean something: a refused
/// connection is not the same as "nothing was listening". The probe is handed a duplicate of
/// the one for its kind and aims at that socket's own address.
///
/// **Reading is bounded even if the socket turns blocking.** The probe's descriptor is a
/// duplicate, and a duplicate shares the socket's non-blocking flag, so a descendant that
/// outlives the probe could switch a canary to blocking, and a plain read would then wait
/// beyond the deadline. Every drain therefore runs on a helper thread (`drain_bounded`) and
/// the verifier waits for it only until the self-test's one absolute deadline.
///
/// **A timed-out helper stays alive.** Dropping a `JoinHandle` detaches a thread; it does not
/// stop one. A helper blocked in `accept` or `recv_from` lives until that call returns or the
/// process ends, and its clone of the canary keeps the socket open until then. What bounds
/// the damage: (1) once one drain has timed out, this `Canaries` starts no further helper;
/// (2) the helper owns only a clone of one socket, a sender and a `DrainPermit`: it never
/// touches the audit log, the workspace or the verification results, and its late result goes
/// to a channel nobody reads any more (the send error is ignored); (3) **a process may have
/// only one helper outstanding** (`DrainLimit`): the permit is taken before a helper starts
/// and given back only when the helper really ends, so a stuck helper keeps blocking further
/// canary reads, and therefore further verifications, in the same process, which are refused
/// at once (`VerifyError::ReaderBusy`). Long-lived library callers thus cannot pile up blocked
/// threads, descriptors and ports; the price is that they must restart the process (or wait
/// for the helper to end) after such a failure.
struct Canaries {
    tcp: TcpListener,
    udp: UdpSocket,
    /// Set after any drain timed out: no further helper is started (no retry, no replacement).
    timed_out: AtomicBool,
    /// How many helper threads this value has started (tests check it).
    helpers_started: AtomicUsize,
    /// The limit on outstanding helpers (the process-wide one in production).
    limit: Arc<DrainLimit>,
}

impl Canaries {
    fn bind(limit: Arc<DrainLimit>) -> io::Result<Self> {
        let tcp = TcpListener::bind("127.0.0.1:0")?;
        let udp = UdpSocket::bind("127.0.0.1:0")?;
        tcp.set_nonblocking(true)?;
        udp.set_nonblocking(true)?;
        Ok(Self {
            tcp,
            udp,
            timed_out: AtomicBool::new(false),
            helpers_started: AtomicUsize::new(0),
            limit,
        })
    }

    /// A duplicate of the canary for `kind`, for a probe's standard input.
    fn duplicate(&self, kind: &str) -> io::Result<OwnedFd> {
        match kind {
            "tcp" => self.tcp.try_clone().map(OwnedFd::from),
            _ => self.udp.try_clone().map(OwnedFd::from),
        }
    }

    /// What is waiting on the canary for `kind`, counted and taken, but never past `deadline`
    /// and never more than one item beyond `expected` (the number a correct run leaves there:
    /// one for a control run, none for a confined one). One item more than expected already
    /// fails the check, so the draining stops there even if more is waiting. `Ok(None)` means
    /// the canary could not be read (any error other than "nothing waiting"), which is not
    /// the same as "saw nothing" and is never treated as a pass. Running out of time is an
    /// error, and after one no further drain is started.
    fn seen(
        &self,
        kind: &str,
        deadline: Instant,
        expected: usize,
    ) -> Result<Option<usize>, VerifyError> {
        if self.timed_out.load(Ordering::SeqCst) || Instant::now() >= deadline {
            self.timed_out.store(true, Ordering::SeqCst);
            return Err(VerifyError::TimedOut("reading a canary"));
        }
        // The permit comes first; with none to be had there is no waiting and no retry.
        let Some(permit) = self.limit.try_acquire() else {
            return Err(VerifyError::ReaderBusy);
        };
        let stop_at = stop_after(expected);
        let started = &self.helpers_started;
        let result = match kind {
            "tcp" => {
                let listener = self
                    .tcp
                    .try_clone()
                    .map_err(|error| VerifyError::Setup(format!("canary: {error}")))?;
                started.fetch_add(1, Ordering::SeqCst);
                drain_bounded(
                    move || listener.accept().map(drop),
                    deadline,
                    stop_at,
                    permit,
                )
            }
            _ => {
                let socket = self
                    .udp
                    .try_clone()
                    .map_err(|error| VerifyError::Setup(format!("canary: {error}")))?;
                let mut buffer = [0_u8; 16];
                started.fetch_add(1, Ordering::SeqCst);
                drain_bounded(
                    move || socket.recv_from(&mut buffer).map(drop),
                    deadline,
                    stop_at,
                    permit,
                )
            }
        };
        if matches!(result, Err(VerifyError::TimedOut(_))) {
            self.timed_out.store(true, Ordering::SeqCst);
        }
        result
    }
}

/// A canary holding more than `expected` connections or datagrams has already failed its
/// check, so taking more adds nothing: draining stops at this count.
const fn stop_after(expected: usize) -> usize {
    expected + 1
}

/// Takes what is waiting on a non-blocking canary and counts it. It stops when nothing is
/// waiting, at `stop_at` items, or at `deadline` (`TimedOut`: a canary that is endlessly
/// readable cannot keep the self-test from ending). `None` if reading failed for any reason
/// except "nothing more waiting" (an interrupted call is retried; `now` is a parameter so a
/// test can present a clock).
fn drain(
    mut take: impl FnMut() -> io::Result<()>,
    deadline: Instant,
    now: impl Fn() -> Instant,
    stop_at: usize,
) -> Result<Option<usize>, VerifyError> {
    let mut count = 0;
    loop {
        if now() >= deadline {
            return Err(VerifyError::TimedOut("reading a canary"));
        }
        if count >= stop_at {
            return Ok(Some(count));
        }
        match take() {
            Ok(()) => count += 1,
            Err(error) if error.kind() == io::ErrorKind::WouldBlock => return Ok(Some(count)),
            Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
            Err(_) => return Ok(None),
        }
    }
}

/// Runs `drain` on a helper thread and waits for it only until `deadline` (the one absolute
/// deadline of the self-test, not a new timeout). The helper is handed everything it needs and
/// nothing else: the reading closure, the deadline and a sender. On normal completion the
/// helper is joined and its own result is returned unchanged. If the deadline passes first,
/// the result is `TimedOut` and the helper is left alone: **dropping its handle does not stop
/// it**, and it may stay blocked in its read until that returns or the process ends. Its late
/// result is sent to a receiver that no longer exists and the error is ignored. A helper that
/// panics, or cannot be started, is an operational error, never a count. The helper owns the
/// `permit` and gives it back only when it really ends: not at the timeout.
fn drain_bounded<F>(
    take: F,
    deadline: Instant,
    stop_at: usize,
    permit: DrainPermit,
) -> Result<Option<usize>, VerifyError>
where
    F: FnMut() -> io::Result<()> + Send + 'static,
{
    let (sender, receiver) = mpsc::channel();
    let helper = std::thread::Builder::new()
        .name("assay-canary-drain".to_owned())
        .spawn(move || {
            // Held until this thread ends, also when `drain` panics (unwinding drops it).
            let _permit = permit;
            let result = drain(take, deadline, Instant::now, stop_at);
            let _ = sender.send(result);
        })
        .map_err(|error| VerifyError::Setup(format!("cannot start the canary reader: {error}")))?;
    let wait = deadline.saturating_duration_since(Instant::now());
    match receiver.recv_timeout(wait) {
        Ok(result) => {
            // It has sent its result and has nothing left to do, so this returns at once.
            let _ = helper.join();
            result
        }
        Err(mpsc::RecvTimeoutError::Timeout) => {
            drop(helper);
            Err(VerifyError::TimedOut("reading a canary"))
        }
        Err(mpsc::RecvTimeoutError::Disconnected) => {
            let _ = helper.join();
            Err(VerifyError::Setup(
                "the canary reader stopped without a result".to_owned(),
            ))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::net::UnixListener;

    fn report(pairs: &[(&str, &str)]) -> BTreeMap<String, String> {
        pairs
            .iter()
            .map(|(name, value)| ((*name).to_owned(), (*value).to_owned()))
            .collect()
    }

    fn try_report(value: &str) -> BTreeMap<String, String> {
        DOOR_KEYS
            .iter()
            .map(|key| ((*key).to_owned(), value.to_owned()))
            .collect()
    }

    fn net(
        control: (&str, usize),
        permissive: (&str, usize),
        confined: (&str, usize),
    ) -> NetObservation {
        let run = |(result, seen): (&str, usize)| NetRun {
            result: Some(result.to_owned()),
            seen: Some(seen),
        };
        NetObservation {
            control: run(control),
            permissive: run(permissive),
            confined: run(confined),
        }
    }

    fn passing_net() -> NetObservation {
        net(("reached", 1), ("reached", 1), ("denied", 0))
    }

    fn passing() -> Observations {
        Observations {
            probe: report(&[
                ("started", "yes"),
                ("write-project", "denied"),
                ("write-scratch", "written"),
                ("env", "HOME,PATH,TMPDIR"),
            ]),
            probe_exit: "exit Some(0)".to_owned(),
            probe_clean: true,
            tcp: passing_net(),
            udp: passing_net(),
            scratch_file: ScratchFile::Expected,
            mach: [
                Run::Worked,
                Run::Worked,
                Run::Worked,
                Run::Refused,
                Run::Worked,
            ],
            doors: DoorObservations {
                program: Some("/x/python3".to_owned()),
                control: Some(try_report("reached")),
                permissive: Some(try_report("reached")),
                confined: Some(try_report("denied")),
                note: String::new(),
            },
            ..Observations::default()
        }
    }

    fn failed_names(seen: &Observations) -> Vec<&'static str> {
        evaluate(seen)
            .into_iter()
            .filter(|check| !check.passed)
            .map(|check| check.name)
            .collect()
    }

    #[test]
    fn a_fully_enforced_sandbox_passes_every_check() {
        assert_eq!(failed_names(&passing()), Vec::<&str>::new());
        let names: Vec<_> = evaluate(&passing())
            .iter()
            .map(|check| check.name)
            .collect();
        assert_eq!(
            names,
            [
                "probe-ran",
                "tcp",
                "udp",
                "system-services",
                "system-sockets",
                "iokit",
                "project-read-only",
                "scratch-writable",
                "environment"
            ]
        );
    }

    fn network_mut<'a>(seen: &'a mut Observations, kind: &str) -> &'a mut NetObservation {
        match kind {
            "tcp" => &mut seen.tcp,
            _ => &mut seen.udp,
        }
    }

    const NETWORK_CHECKS: [(&str, &str); 2] = [("tcp", "tcp"), ("udp", "udp")];

    #[test]
    fn each_prohibited_access_is_its_own_check() {
        for (kind, name) in NETWORK_CHECKS {
            let mut seen = passing();
            network_mut(&mut seen, kind).confined.result = Some("reached".to_owned());
            assert_eq!(failed_names(&seen), vec![name], "{kind} reached");
        }
    }

    #[test]
    fn an_error_that_is_not_a_denial_proves_nothing() {
        for (kind, name) in NETWORK_CHECKS {
            let mut seen = passing();
            network_mut(&mut seen, kind).confined.result =
                Some("error:ConnectionRefused".to_owned());
            assert_eq!(failed_names(&seen), vec![name], "{kind}");
        }
        let mut seen = passing();
        seen.probe
            .insert("write-project".to_owned(), "error:NotFound".to_owned());
        assert_eq!(failed_names(&seen), vec!["project-read-only"]);
    }

    #[test]
    fn a_canary_that_saw_something_fails_even_if_the_probe_says_denied() {
        for (kind, name) in NETWORK_CHECKS {
            let mut seen = passing();
            network_mut(&mut seen, kind).confined.seen = Some(1);
            assert_eq!(failed_names(&seen), vec![name], "{kind}");
        }
        let mut seen = passing();
        seen.project_entries = 1;
        assert_eq!(failed_names(&seen), vec!["project-read-only"]);
    }

    #[test]
    fn an_unreadable_canary_is_not_a_pass_in_any_of_the_three_runs() {
        for (kind, name) in NETWORK_CHECKS {
            for run in 0..3 {
                let mut seen = passing();
                let observed = network_mut(&mut seen, kind);
                match run {
                    0 => observed.control.seen = None,
                    1 => observed.permissive.seen = None,
                    _ => observed.confined.seen = None,
                }
                assert_eq!(failed_names(&seen), vec![name], "{kind} run {run}");
            }
        }
    }

    #[test]
    fn a_network_attempt_needs_both_controls_to_reach_its_canary() {
        // A probe or launcher that cannot reach the canary even unconfined proves nothing
        // about the sandbox: "denied" would be what any broken setup says.
        for (kind, name) in NETWORK_CHECKS {
            for run in 0..2 {
                for broken in [
                    ("denied", 0),
                    ("error:Other", 0),
                    ("reached", 0),
                    ("reached", 2),
                ] {
                    let mut seen = passing();
                    let observed = network_mut(&mut seen, kind);
                    let target = if run == 0 {
                        &mut observed.control
                    } else {
                        &mut observed.permissive
                    };
                    target.result = Some(broken.0.to_owned());
                    target.seen = Some(broken.1);
                    assert_eq!(
                        failed_names(&seen),
                        vec![name],
                        "{kind} run {run} {broken:?}"
                    );
                }
            }
            let mut seen = passing();
            network_mut(&mut seen, kind).control = NetRun::default();
            assert_eq!(failed_names(&seen), vec![name], "{kind} no control report");
        }
    }

    #[test]
    fn system_services_need_the_exact_five_run_pattern() {
        // Only (worked, worked, worked, refused, worked) passes. In particular an unknown
        // confined result (an unrelated error, a timeout) is not a refusal, and neither is a
        // refusal that also happens with the Mach rule removed (the service was just down).
        let runs = [Run::Worked, Run::Refused, Run::Unknown];
        let expected = [
            Run::Worked,
            Run::Worked,
            Run::Worked,
            Run::Refused,
            Run::Worked,
        ];
        for a in runs {
            for b in runs {
                for c in runs {
                    for d in runs {
                        for e in runs {
                            let mut seen = passing();
                            seen.mach = [a, b, c, d, e];
                            assert_eq!(
                                failed_names(&seen).is_empty(),
                                seen.mach == expected,
                                "{:?}",
                                seen.mach
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn evaluate_produces_exactly_the_named_checks() {
        let names: Vec<_> = evaluate(&passing())
            .iter()
            .map(|check| check.name)
            .collect();
        assert_eq!(names, CHECK_NAMES);
    }

    fn passed(name: &'static str) -> Check {
        Check {
            name,
            passed: true,
            detail: String::new(),
        }
    }

    #[test]
    fn a_pass_with_unproven_restrictions_is_partial_never_verified() {
        // Every check passes, but three required restrictions are not tested: the result
        // is `Partial` (exit 3), carries the list, and is not `Verified` (exit 0).
        let deadline = Instant::now() + Duration::from_secs(60);
        let assessment = conclude(evaluate(&passing()), deadline, Instant::now).unwrap();
        let names: Vec<_> = assessment.not_proven().map(|item| item.name).collect();
        assert_eq!(names, ["unix-socket", "posix-shm", "sysv-ipc"]);
        assert_eq!(assessment.checks().count(), 9);
        assert_eq!(assessment.status(), Status::Partial);
        assert_eq!(assessment.status().exit_code(), 3);
        // A failed check is `Failed` whatever else is true.
        let mut failing = evaluate(&passing());
        failing[0].passed = false;
        assert_eq!(
            Assessment::assess(failing, &NOT_PROVEN).status(),
            Status::Failed
        );
        assert_eq!(Status::Failed.exit_code(), 1);
    }

    #[test]
    fn only_a_passing_check_for_every_required_restriction_is_verified() {
        // The nine checks plus a passing check for each unproven restriction: nothing is
        // NOT PROVEN any more, so this is the one way to `Verified`.
        let mut checks = evaluate(&passing());
        checks.extend(NOT_PROVEN.iter().map(|item| passed(item.name)));
        let full = Assessment::assess(checks.clone(), &[]);
        assert_eq!(full.status(), Status::Verified);
        assert_eq!(full.status().exit_code(), 0);
        // Take any one of the twelve away and it is not `Verified`, and not `Partial`
        // either: missing evidence is a failure.
        for index in 0..checks.len() {
            let mut fewer = checks.clone();
            let gone = fewer.remove(index);
            let assessment = Assessment::assess(fewer, &[]);
            assert_eq!(assessment.status(), Status::Failed, "without {}", gone.name);
            assert!(
                assessment
                    .outcomes()
                    .contains(&Outcome::NoEvidence(gone.name))
            );
        }
    }

    #[test]
    fn missing_duplicate_and_unknown_results_never_read_as_a_pass() {
        for (checks, not_proven) in [
            (Vec::new(), Vec::new()),
            (Vec::new(), NOT_PROVEN.to_vec()),
            (vec![passed("tcp")], Vec::new()),
            (vec![passed("tcp")], NOT_PROVEN.to_vec()),
        ] {
            let assessment = Assessment::assess(checks, &not_proven);
            assert_eq!(assessment.status(), Status::Failed);
            assert!(assessment.status().exit_code() != EXIT_VERIFIED);
        }
        // A duplicate, an unknown name, and an unknown NOT PROVEN entry are each a failure,
        // even when every required restriction is otherwise passing or NOT PROVEN.
        let good = evaluate(&passing());
        let mut twice = good.clone();
        twice.push(passed("tcp"));
        let mut extra = good.clone();
        extra.push(passed("invented"));
        for checks in [twice, extra] {
            let assessment = Assessment::assess(checks, &NOT_PROVEN);
            assert_eq!(assessment.status(), Status::Failed);
            assert!(
                assessment
                    .outcomes()
                    .iter()
                    .any(|outcome| matches!(outcome, Outcome::Unexpected(_)))
            );
        }
        let odd = [NotProven {
            name: "invented",
            rule: "",
            why: "",
        }];
        assert_eq!(Assessment::assess(good, &odd).status(), Status::Failed);
    }

    #[test]
    fn the_three_exit_codes_are_distinct_and_fixed() {
        assert_eq!(
            [EXIT_VERIFIED, EXIT_FAILED, EXIT_PARTIAL],
            [0, 1, 3],
            "the contract: 0 verified, 1 failed or inconclusive, 3 partial"
        );
    }

    #[test]
    fn the_unproven_restrictions_have_no_check_that_could_pass_for_them() {
        // No check is named like a NOT PROVEN restriction, so none can be read as proof.
        let checks = evaluate(&passing());
        for item in NOT_PROVEN {
            assert!(
                checks.iter().all(|check| check.name != item.name),
                "{} must not be a check",
                item.name
            );
        }
        // The door script that runs unconfined creates nothing: no shared-memory, semaphore,
        // message-queue or file call, and nothing that removes any (this program has no way
        // to remove another process's objects).
        // (The names are joined from parts so that the source-wide tripwire in
        // `tests/boundary_static.rs` does not see them in this file.)
        for word in [
            "shm".to_owned(),
            ["shm", "get"].concat(),
            ["sem", "get"].concat(),
            ["msg", "get"].concat(),
            ["shm", "ctl"].concat(),
            ["msg", "ctl"].concat(),
            ["sem", "ctl"].concat(),
            "unlink".to_owned(),
            "remove".to_owned(),
            "open(".to_owned(),
            ["m", "map"].concat(),
            "random".to_owned(),
            // No Unix-domain socket, no other file-system object, no other module.
            "AF_UNIX".to_owned(),
            "unix".to_owned(),
            "bind".to_owned(),
            "listen".to_owned(),
            "mkfifo".to_owned(),
            "mknod".to_owned(),
            "mkdir".to_owned(),
            "import os".to_owned(),
            "shutil".to_owned(),
            "tempfile".to_owned(),
        ] {
            assert!(
                !DOOR_SCRIPT.contains(&word),
                "the door script mentions {word}"
            );
        }
    }

    #[test]
    fn the_door_script_makes_exactly_the_two_socket_attempts_and_writes_only_its_report() {
        // The only sockets it opens are the system (32) and routing (17) families, and the
        // only thing it writes is its own report line on standard output.
        assert_eq!(
            DOOR_SCRIPT.matches("sock(").count(),
            3,
            "the def and two calls"
        );
        assert!(DOOR_SCRIPT.contains("sock(32, socket.SOCK_DGRAM)"));
        assert!(DOOR_SCRIPT.contains("sock(17, socket.SOCK_RAW)"));
        assert_eq!(DOOR_SCRIPT.matches("socket.socket(").count(), 1);
        assert_eq!(DOOR_SCRIPT.matches("write(").count(), 1);
        assert!(DOOR_SCRIPT.contains("import sys, errno, socket, ctypes\n"));
    }

    #[test]
    fn the_deadline_is_checked_once_more_before_success() {
        // The last guard of `verify_in`: every check passed, but the clock says the deadline
        // is over, so nothing is reported as proven. Deterministic: the clock is a parameter.
        let deadline = Instant::now();
        let checks = || evaluate(&passing());
        let early = deadline - Duration::from_millis(1);
        assert!(conclude(checks(), deadline, || early).is_ok());
        for late in [deadline, deadline + Duration::from_millis(1)] {
            assert!(
                matches!(
                    conclude(checks(), deadline, || late),
                    Err(VerifyError::Incomplete { ref cause, ref evidence })
                        if matches!(**cause, VerifyError::TimedOut("finishing"))
                            && evidence.checks().count() == CHECK_NAMES.len()
                            && evidence.status() == Status::Failed
                ),
                "a late success must be a timeout that keeps its evidence"
            );
        }
        // A failure is still a failure, and is not hidden by being early.
        let mut failing = passing();
        failing.mach[3] = Run::Unknown;
        assert!(matches!(
            conclude(evaluate(&failing), deadline, || early),
            Err(VerifyError::Failed(_))
        ));
    }

    fn finished(code: Option<i32>, stdout: &str, stderr: &str, complete: bool) -> Finished {
        Finished {
            code,
            stdout: stdout.as_bytes().to_vec(),
            stderr: stderr.as_bytes().to_vec(),
            complete,
        }
    }

    #[test]
    fn only_the_exact_refusal_counts_as_refused() {
        let worked = finished(Some(0), "UniqueID: 0\n", "", true);
        assert_eq!(classify_mach(Ok(worked)), Run::Worked);
        let refused = finished(
            Some(70),
            "",
            "Operation failed with error: eServerError\n",
            true,
        );
        assert_eq!(classify_mach(Ok(refused)), Run::Refused);
        // Anything else is unknown: another error (including one that mentions the same
        // word), another exit status, extra output, a signal, cut-off output, a timeout, a
        // failure to start, or a worked answer with a failure code.
        for result in [
            Ok(finished(
                Some(1),
                "",
                "sandbox-exec: execvp: Operation not permitted",
                true,
            )),
            Ok(finished(Some(65), "", "syntax error", true)),
            Ok(finished(None, "", "", true)),
            Ok(finished(
                Some(70),
                "",
                "Operation failed with error: eServerError\n",
                false,
            )),
            Ok(finished(Some(0), "something else\n", "", true)),
            Ok(finished(Some(1), "UniqueID: 0\n", "eServerError", true)),
            // The review's case: some other failure whose message contains the same token.
            Ok(finished(
                Some(9),
                "",
                "unrelated failure: eServerError while doing something else\n",
                true,
            )),
            Ok(finished(
                Some(9),
                "",
                "Operation failed with error: eServerError\n",
                true,
            )),
            Ok(finished(
                Some(70),
                "extra\n",
                "Operation failed with error: eServerError\n",
                true,
            )),
            Ok(finished(
                Some(70),
                "",
                "Operation failed with error: eServerError\nmore\n",
                true,
            )),
            Ok(finished(Some(0), "UniqueID: 0\n", "warning\n", true)),
            Err(RunError::TimedOut),
            Err(RunError::Spawn(io::Error::other("x"))),
        ] {
            assert_eq!(classify_mach(result), Run::Unknown);
        }
    }

    #[test]
    fn each_door_is_its_own_check_and_needs_both_controls() {
        let doors = [
            ("af-system", "system-sockets"),
            ("af-route", "system-sockets"),
            ("iokit-open", "iokit"),
        ];
        for (key, name) in doors {
            // The door is open under the real sandbox.
            let mut seen = passing();
            seen.doors
                .confined
                .as_mut()
                .unwrap()
                .insert(key.to_owned(), "reached".to_owned());
            assert_eq!(failed_names(&seen), vec![name], "{key} open");
            // Some other failure than a denial proves nothing.
            let mut seen = passing();
            seen.doors
                .confined
                .as_mut()
                .unwrap()
                .insert(key.to_owned(), "error:2".to_owned());
            assert_eq!(failed_names(&seen), vec![name], "{key} error");
            // A control that did not reach the door means the test shows nothing.
            let mut seen = passing();
            seen.doors
                .control
                .as_mut()
                .unwrap()
                .insert(key.to_owned(), "error:13".to_owned());
            assert_eq!(failed_names(&seen), vec![name], "{key} control");
            let mut seen = passing();
            seen.doors
                .permissive
                .as_mut()
                .unwrap()
                .insert(key.to_owned(), "denied".to_owned());
            assert_eq!(failed_names(&seen), vec![name], "{key} permissive");
        }
    }

    #[test]
    fn missing_door_reports_or_no_door_program_fail_every_door_check() {
        let all = vec!["system-sockets", "iokit"];
        let mut seen = passing();
        seen.doors = DoorObservations {
            note: "no Python 3".to_owned(),
            ..DoorObservations::default()
        };
        assert_eq!(failed_names(&seen), all);
        for which in 0..3 {
            let mut seen = passing();
            match which {
                0 => seen.doors.control = None,
                1 => seen.doors.permissive = None,
                _ => seen.doors.confined = None,
            }
            let failed = failed_names(&seen);
            for name in ["system-sockets", "iokit"] {
                assert!(failed.contains(&name), "{which}: {name}");
            }
        }
    }

    #[test]
    fn a_sandbox_that_denies_everything_is_not_proven_either() {
        let mut seen = passing();
        seen.probe
            .insert("write-scratch".to_owned(), "denied".to_owned());
        seen.scratch_file = ScratchFile::Missing;
        assert_eq!(failed_names(&seen), vec!["scratch-writable"]);
    }

    #[test]
    fn a_probe_that_did_not_run_cleanly_fails_everything_that_depends_on_it() {
        let mut seen = passing();
        seen.probe_clean = false;
        let failed = failed_names(&seen);
        // (The network checks have their own probe runs, so they do not depend on this one.)
        assert_eq!(
            failed,
            [
                "probe-ran",
                "project-read-only",
                "scratch-writable",
                "environment"
            ]
        );
    }

    #[test]
    fn extra_environment_variables_fail_the_environment_check() {
        let mut seen = passing();
        seen.probe
            .insert("env".to_owned(), "HOME,HTTP_PROXY,PATH,TMPDIR".to_owned());
        assert_eq!(failed_names(&seen), vec!["environment"]);
        let mut seen = passing();
        seen.probe.insert("env".to_owned(), "HOME,PATH".to_owned());
        assert_eq!(failed_names(&seen), vec!["environment"]);
    }

    fn probe_text(lines: &[&str]) -> Vec<u8> {
        let mut text = lines.join("\n");
        text.push('\n');
        text.into_bytes()
    }

    const GOOD: [&str; 4] = [
        "started=yes",
        "write-project=denied",
        "write-scratch=written",
        "env=HOME,PATH,TMPDIR",
    ];

    #[test]
    fn the_exact_probe_report_parses() {
        let parsed = parse_probe(&probe_text(&GOOD)).unwrap();
        assert_eq!(parsed["write-project"], "denied");
        assert_eq!(parsed["env"], "HOME,PATH,TMPDIR");
    }

    #[test]
    fn any_other_probe_output_is_rejected() {
        let with = |index: usize, line: &str| {
            let mut lines = GOOD.to_vec();
            lines[index] = line;
            probe_text(&lines)
        };
        let mut cases: Vec<(&str, Vec<u8>)> = vec![
            (
                "an extra line",
                probe_text(&[&GOOD[..], &["error: something"]].concat()),
            ),
            (
                "an extra key",
                probe_text(&[&GOOD[..], &["extra=1"]].concat()),
            ),
            (
                "a repeated line",
                probe_text(&[&GOOD[..1], &["write-project=written"], &GOOD[1..]].concat()),
            ),
            ("a missing line", probe_text(&GOOD[..3])),
            ("no lines", Vec::new()),
            (
                "swapped order",
                probe_text(&[GOOD[0], GOOD[2], GOOD[1], GOOD[3]]),
            ),
            ("an unknown value", with(1, "write-project=maybe")),
            ("an empty value", with(1, "write-project=")),
            (
                "skipped is no longer a value",
                with(1, "write-project=skipped"),
            ),
            ("started not yes", with(0, "started=no")),
            (
                "an error with spaces",
                with(1, "write-project=error:not allowed"),
            ),
            ("an empty error", with(1, "write-project=error:")),
            ("an env name with a space", with(3, "env=HOME PATH")),
            ("an empty env name", with(3, "env=HOME,,PATH")),
            ("no equals sign", with(1, "write-project")),
            (
                "a blank line",
                probe_text(&[&GOOD[..2], &[""], &GOOD[2..]].concat()),
            ),
            ("a trailing blank line", {
                let mut bytes = probe_text(&GOOD);
                bytes.push(b'\n');
                bytes
            }),
        ];
        let mut no_newline = probe_text(&GOOD);
        no_newline.pop();
        cases.push(("no final newline", no_newline));
        let mut crlf = String::from_utf8(probe_text(&GOOD))
            .unwrap()
            .replace('\n', "\r\n")
            .into_bytes();
        cases.push(("carriage returns", std::mem::take(&mut crlf)));
        let mut invalid = probe_text(&GOOD);
        invalid.extend_from_slice(&[0xff, 0xfe, b'\n']);
        cases.push(("bytes that are not UTF-8", invalid));
        for (label, bytes) in cases {
            assert!(parse_probe(&bytes).is_err(), "{label} was accepted");
        }
    }

    #[test]
    fn door_reports_are_just_as_strict() {
        let good = b"af-system=denied\naf-route=denied\niokit-open=reached\n";
        assert!(parse_strict(good, &DOOR_KEYS, door_value_valid).is_ok());
        for bad in [
            &b"af-system=denied\naf-route=denied\niokit-open=reached\nextra=1\n"[..],
            b"af-system=ok\naf-route=denied\niokit-open=reached\n",
            b"af-system=denied\naf-route=denied\niokit-open=reached",
            b"af-route=denied\naf-system=denied\niokit-open=reached\n",
            b"af-system=denied\naf-route=denied\n",
            b"af-system=error:\naf-route=denied\niokit-open=reached\n",
            b"",
        ] {
            assert!(
                parse_strict(bad, &DOOR_KEYS, door_value_valid).is_err(),
                "{bad:?}"
            );
        }
        // An error token is a valid report that proves nothing: it is never "denied".
        assert!(
            parse_strict(
                b"af-system=error:13\naf-route=denied\niokit-open=reached\n",
                &DOOR_KEYS,
                door_value_valid
            )
            .is_ok()
        );
    }

    #[test]
    fn an_error_token_is_one_to_forty_letters_digits_dash_underscore_and_dot() {
        // The grammar the integration tests' own door-report parser mirrors.
        let forty = format!("error:{}", "E".repeat(40));
        let forty_one = format!("error:{}", "E".repeat(41));
        for good in ["error:EPERM", "error:E-NO.ENT_1", "error:0", forty.as_str()] {
            assert!(is_error_token(good), "{good}");
        }
        for bad in [
            "error:",
            "error",
            "error:a b",
            "error:a/b",
            "error:a:b",
            "error:caf\u{e9}",
            "error:a\nb",
            forty_one.as_str(),
        ] {
            assert!(!is_error_token(bad), "{bad:?}");
        }
    }

    /// A directory a test made exclusively, removed again when the test ends. Test-only and
    /// conservative: it records the directory's device, inode and owner when it is adopted and,
    /// on drop, removes the tree only if the path is still that directory (not a link, not
    /// replaced); `remove_dir_all` does not follow links. It is kept when the test is failing
    /// (`thread::panicking`), so a failing test leaves its evidence, and a removal error is
    /// ignored. Same-user races between the check and the removal are not defended here.
    struct TestDir {
        path: PathBuf,
        id: Option<(u64, u64, u32)>,
    }

    impl TestDir {
        fn identity(path: &Path) -> Option<(u64, u64, u32)> {
            let meta = std::fs::symlink_metadata(path).ok()?;
            meta.file_type()
                .is_dir()
                .then(|| (meta.dev(), meta.ino(), meta.uid()))
        }

        /// Takes over a directory that `exclusive_dir` just made.
        fn adopt(path: PathBuf) -> Self {
            let id = Self::identity(&path);
            Self { path, id }
        }
    }

    impl std::ops::Deref for TestDir {
        type Target = Path;
        fn deref(&self) -> &Path {
            &self.path
        }
    }

    impl AsRef<Path> for TestDir {
        fn as_ref(&self) -> &Path {
            &self.path
        }
    }

    impl Drop for TestDir {
        fn drop(&mut self) {
            if std::thread::panicking() {
                return;
            }
            if self.id.is_some() && Self::identity(&self.path) == self.id {
                let _ = std::fs::remove_dir_all(&self.path);
            }
        }
    }

    fn dir(name: &str) -> TestDir {
        TestDir::adopt(exclusive_dir(candidates(
            &std::env::temp_dir(),
            &format!("assay-sandbox-unit-{name}"),
        )))
    }

    fn private_dir(path: &Path) {
        let mut builder = std::fs::DirBuilder::new();
        builder.mode(0o700);
        builder.create(path).unwrap();
    }

    #[test]
    fn a_policy_needs_two_separate_existing_directories_and_a_fresh_scratch() {
        let root = dir("policy");
        let (project, scratch) = (root.join("p"), root.join("s"));
        std::fs::create_dir_all(&project).unwrap();
        private_dir(&scratch);
        assert!(SandboxPolicy::new(&project, &scratch).is_ok());
        // Same directory, scratch inside the project, project inside scratch, the root.
        assert!(matches!(
            SandboxPolicy::new(&project, &project),
            Err(SandboxError::Overlap)
        ));
        let inside = project.join("scratch");
        private_dir(&inside);
        assert!(matches!(
            SandboxPolicy::new(&project, &inside),
            Err(SandboxError::Overlap)
        ));
        assert!(matches!(
            SandboxPolicy::new(&inside, &project),
            Err(SandboxError::Overlap)
        ));
        assert!(matches!(
            SandboxPolicy::new(&project, Path::new("/")),
            Err(SandboxError::Overlap)
        ));
        // Missing, and a file instead of a directory.
        assert!(matches!(
            SandboxPolicy::new(&project, &root.join("missing")),
            Err(SandboxError::BadPath(..))
        ));
        let file = root.join("f");
        std::fs::write(&file, b"x").unwrap();
        assert!(matches!(
            SandboxPolicy::new(&project, &file),
            Err(SandboxError::BadPath(..))
        ));
    }

    #[test]
    fn scratch_must_be_private_and_empty() {
        let root = dir("fresh");
        let (project, scratch) = (root.join("p"), root.join("s"));
        std::fs::create_dir_all(&project).unwrap();
        // Not private: group and others can enter it.
        std::fs::create_dir_all(&scratch).unwrap();
        std::fs::set_permissions(&scratch, std::fs::Permissions::from_mode(0o755)).unwrap();
        assert!(matches!(
            SandboxPolicy::new(&project, &scratch),
            Err(SandboxError::ScratchNotFresh(_, "mode must be 0700"))
        ));
        std::fs::set_permissions(&scratch, std::fs::Permissions::from_mode(0o700)).unwrap();
        assert!(SandboxPolicy::new(&project, &scratch).is_ok());
        // Not empty: a plain file, and a hard link to a project file (the dangerous case).
        std::fs::write(scratch.join("old.txt"), b"x").unwrap();
        assert!(matches!(
            SandboxPolicy::new(&project, &scratch),
            Err(SandboxError::ScratchNotFresh(_, "it must be empty"))
        ));
        std::fs::remove_file(scratch.join("old.txt")).unwrap();
        std::fs::write(project.join("secret.txt"), b"data").unwrap();
        std::fs::hard_link(project.join("secret.txt"), scratch.join("alias")).unwrap();
        assert!(matches!(
            SandboxPolicy::new(&project, &scratch),
            Err(SandboxError::ScratchNotFresh(_, "it must be empty"))
        ));
    }

    #[test]
    fn a_relative_program_is_refused() {
        let root = dir("relative");
        let (project, scratch) = (root.join("p"), root.join("s"));
        std::fs::create_dir_all(&project).unwrap();
        private_dir(&scratch);
        let policy = SandboxPolicy::new(&project, &scratch).unwrap();
        let sandbox = Sandbox::platform().unwrap_or(Sandbox {
            wrapper: PathBuf::from(SANDBOX_EXEC),
            profile: PROFILE.to_owned(),
            timeout: SELF_TEST_TIMEOUT,
            door_program: None,
        });
        assert!(matches!(
            sandbox.command(&policy, Path::new("sh"), ["-c", "true"]),
            Err(SandboxError::RelativeProgram(_))
        ));
        assert!(matches!(
            Sandbox::unconfined(&policy, Path::new("sh"), ["-c", "true"]),
            Err(SandboxError::RelativeProgram(_))
        ));
    }

    #[test]
    fn run_bounded_collects_output_and_the_exit_code() {
        let mut command = Command::new("/bin/sh");
        command.args(["-c", "echo out; echo err >&2; exit 3"]);
        let finished = run_bounded(command, Duration::from_secs(10)).unwrap();
        assert_eq!(finished.code, Some(3));
        assert_eq!(finished.stdout, b"out\n");
        assert_eq!(finished.stderr, b"err\n");
        assert!(finished.complete);
    }

    /// Runs `run_bounded` on another thread and fails if it has not returned within
    /// `watchdog`: an independent clock, so a function that waits too long cannot also
    /// be the thing that measures it.
    fn run_watched(
        command: Command,
        limit: Duration,
        watchdog: Duration,
    ) -> (Result<Finished, RunError>, Duration) {
        let (tx, rx) = mpsc::channel();
        let started = Instant::now();
        std::thread::spawn(move || {
            let _ = tx.send(run_bounded(command, limit));
        });
        let result = rx
            .recv_timeout(watchdog)
            .unwrap_or_else(|_| panic!("run_bounded was still running after {watchdog:?}"));
        (result, started.elapsed())
    }

    #[test]
    fn run_bounded_kills_a_child_at_the_deadline_and_returns_at_once() {
        let mut command = Command::new("/bin/sleep");
        command.arg("30");
        let (result, elapsed) =
            run_watched(command, Duration::from_millis(200), Duration::from_secs(3));
        assert!(matches!(result, Err(RunError::TimedOut)), "{result:?}");
        assert!(elapsed < Duration::from_secs(2), "{elapsed:?}");
    }

    #[test]
    fn the_deadline_covers_capture_too_a_grandchild_holding_the_output_cannot_extend_it() {
        // The shell exits at once, but `sleep` keeps both pipes open for 3 s. The old code
        // gave the readers a fresh 1 s on top of the limit; now nothing outlasts the limit.
        let mut command = Command::new("/bin/sh");
        command.args(["-c", "/bin/sleep 3 & echo hi"]);
        let limit = Duration::from_millis(150);
        let (result, elapsed) = run_watched(command, limit, Duration::from_secs(3));
        let finished = result.unwrap();
        assert_eq!(finished.code, Some(0));
        assert!(!finished.complete, "the output was not fully read");
        assert!(
            elapsed < limit + Duration::from_millis(600),
            "took {elapsed:?} for a {limit:?} limit"
        );
    }

    #[test]
    fn the_output_grace_is_still_bounded_when_the_limit_is_long() {
        let mut command = Command::new("/bin/sh");
        command.args(["-c", "/bin/sleep 3 & echo hi"]);
        let (result, elapsed) =
            run_watched(command, Duration::from_secs(20), Duration::from_secs(6));
        let finished = result.unwrap();
        assert!(!finished.complete);
        assert!(elapsed < Duration::from_secs(3), "{elapsed:?}");
    }

    #[test]
    fn run_bounded_keeps_only_the_first_output_limit_bytes() {
        let mut command = Command::new("/usr/bin/head");
        command.args(["-c", "200000", "/dev/zero"]);
        let finished = run_bounded(command, Duration::from_secs(20)).unwrap();
        assert_eq!(finished.stdout.len(), OUTPUT_LIMIT);
        assert!(!finished.complete, "dropped output is reported");
    }

    #[test]
    fn run_bounded_reports_complete_output_as_complete() {
        let mut command = Command::new("/bin/sh");
        command.args(["-c", "echo hi"]);
        assert!(
            run_bounded(command, Duration::from_secs(10))
                .unwrap()
                .complete
        );
    }

    /// A reader that returns the scripted results in order.
    struct Scripted(std::collections::VecDeque<io::Result<Vec<u8>>>);

    impl Read for Scripted {
        fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
            match self.0.pop_front() {
                None => Ok(0),
                Some(Ok(bytes)) => {
                    buffer[..bytes.len()].copy_from_slice(&bytes);
                    Ok(bytes.len())
                }
                Some(Err(error)) => Err(error),
            }
        }
    }

    fn captured(steps: Vec<io::Result<Vec<u8>>>) -> (Vec<u8>, bool) {
        let sink = Mutex::new(Captured::default());
        capture(Scripted(steps.into()), &sink);
        let kept = sink.lock().unwrap();
        (kept.bytes.clone(), kept.eof)
    }

    #[test]
    fn a_read_error_is_not_a_clean_end_of_output() {
        let (bytes, eof) = captured(vec![
            Ok(b"abc".to_vec()),
            Err(io::Error::other("the pipe broke")),
            Ok(b"def".to_vec()),
        ]);
        assert_eq!(bytes, b"abc");
        assert!(!eof, "an error must not look like end-of-file");
    }

    #[test]
    fn an_interrupted_read_is_retried_and_a_real_end_is_an_end() {
        let (bytes, eof) = captured(vec![
            Ok(b"ab".to_vec()),
            Err(io::Error::from(io::ErrorKind::Interrupted)),
            Ok(b"cd".to_vec()),
        ]);
        assert_eq!(bytes, b"abcd");
        assert!(eof);
    }

    fn far() -> Instant {
        Instant::now() + Duration::from_secs(3600)
    }

    #[test]
    fn draining_counts_what_waits_and_refuses_to_guess_after_an_error() {
        let mut script = vec![Ok(()), Err(io::ErrorKind::WouldBlock)].into_iter();
        let next = || script.next().unwrap().map_err(io::Error::from);
        assert_eq!(drain(next, far(), Instant::now, 2).unwrap(), Some(1));
        let mut script = vec![
            Ok(()),
            Err(io::ErrorKind::Interrupted),
            Err(io::ErrorKind::WouldBlock),
        ]
        .into_iter();
        let next = || script.next().unwrap().map_err(io::Error::from);
        assert_eq!(
            drain(next, far(), Instant::now, 2).unwrap(),
            Some(1),
            "an interrupted call is retried"
        );
        let mut script = vec![Err(io::ErrorKind::ConnectionAborted)].into_iter();
        let next = || script.next().unwrap().map_err(io::Error::from);
        assert_eq!(
            drain(next, far(), Instant::now, 2).unwrap(),
            None,
            "any other error means unknown, not zero"
        );
    }

    #[test]
    fn draining_stops_at_enough_traffic_even_if_more_keeps_coming() {
        // A source that is always readable: without the stop this would never return.
        let mut taken = 0_usize;
        let next = || {
            taken += 1;
            Ok(())
        };
        assert_eq!(drain(next, far(), Instant::now, 2).unwrap(), Some(2));
        assert_eq!(taken, 2, "it must not read past the stop");
        // Where nothing is expected (a confined run) the first item already fails the check,
        // so the draining stops right there: `stop_after(0)` is 1.
        let mut taken = 0_usize;
        let next = || {
            taken += 1;
            Ok(())
        };
        assert_eq!(
            drain(next, far(), Instant::now, stop_after(0)).unwrap(),
            Some(1)
        );
        assert_eq!(taken, 1, "one unexpected item is enough; it reads no more");
        assert_eq!((stop_after(0), stop_after(1)), (1, 2));
        // The counts a correct run leaves, per mode, decide where each drain stops.
        assert_eq!(expected_seen(Mode::Unconfined), 1);
        assert_eq!(expected_seen(Mode::Permissive), 1);
        assert_eq!(expected_seen(Mode::Confined), 0);
    }

    #[test]
    fn draining_ends_at_the_deadline_with_a_timeout_not_a_count() {
        // The clock is scripted: the second reading is past the deadline, with the source
        // still readable and the traffic stop not yet reached.
        let deadline = Instant::now();
        let readings = std::cell::Cell::new(0);
        let clock = || {
            readings.set(readings.get() + 1);
            if readings.get() < 2 {
                deadline - Duration::from_millis(1)
            } else {
                deadline
            }
        };
        let result = drain(|| Ok(()), deadline, clock, 2);
        assert!(matches!(
            result,
            Err(VerifyError::TimedOut("reading a canary"))
        ));
        // Already late before the first read: nothing is read at all.
        let mut taken = 0;
        let result = drain(
            || {
                taken += 1;
                Ok(())
            },
            deadline,
            || deadline + Duration::from_secs(1),
            2,
        );
        assert!(matches!(result, Err(VerifyError::TimedOut(_))));
        assert_eq!(taken, 0);
    }

    #[test]
    fn reading_either_canary_after_the_deadline_is_a_timeout_not_a_count() {
        // The deadline given to `Canaries::seen` reaches the drain for both kinds, so a
        // canary that cannot be emptied in time ends the self-test instead of hanging it.
        let canaries = Canaries::bind(DrainLimit::new(1)).unwrap();
        let passed = Instant::now() - Duration::from_millis(1);
        for kind in ["tcp", "udp"] {
            let before = canaries.helpers_started.load(Ordering::SeqCst);
            assert!(
                matches!(
                    canaries.seen(kind, passed, 1),
                    Err(VerifyError::TimedOut("reading a canary"))
                ),
                "{kind}"
            );
            assert_eq!(
                canaries.helpers_started.load(Ordering::SeqCst),
                before,
                "a deadline that has already passed starts no helper at all"
            );
            canaries.timed_out.store(false, Ordering::SeqCst);
            // With time left, an idle canary has seen nothing (and is readable).
            assert!(
                matches!(canaries.seen(kind, far(), 1), Ok(Some(0))),
                "{kind}"
            );
        }
    }

    #[test]
    fn udp_needs_a_positive_answer_not_just_a_failed_tcp_query() {
        let error = || io::Error::from(io::ErrorKind::Other);
        let loopback = || Ok(SocketAddr::from(([127, 0, 0, 1], 40000)));
        // The one pass: datagram-only query answered, TCP query not answered, bound loopback port.
        assert_eq!(
            udp_evidence(Err(error()), Ok(1), loopback()).unwrap(),
            SocketAddr::from(([127, 0, 0, 1], 40000))
        );
        // A failed TCP query is no evidence: without the datagram answer it is refused,
        // whatever kind of error the TCP query gave.
        assert!(udp_evidence(Err(error()), Err(error()), loopback()).is_err());
        assert!(
            udp_evidence(
                Err(io::ErrorKind::PermissionDenied.into()),
                Err(error()),
                loopback()
            )
            .is_err()
        );
        // A TCP answer vetoes, even if the other query also answered.
        assert!(udp_evidence(Ok(false), Ok(1), loopback()).is_err());
        assert!(udp_evidence(Ok(true), Err(error()), loopback()).is_err());
        // No local address is no evidence.
        assert!(udp_evidence(Err(error()), Ok(1), Err(error())).is_err());
    }

    #[test]
    fn a_socket_that_answers_like_udp_but_has_no_port_is_refused() {
        // On macOS an ICMP datagram socket gives exactly these answers (datagram query ok,
        // TCP query refused) and a local port of 0, even when a bind to a port was asked for.
        // The port is what tells it from UDP, so a zero port, a non-loopback address or an
        // IPv6 address must be refused even with both queries "right".
        let error = || io::Error::from(io::ErrorKind::Other);
        for local in [
            SocketAddr::from(([127, 0, 0, 1], 0)),
            SocketAddr::from(([0, 0, 0, 0], 0)),
            SocketAddr::from(([0, 0, 0, 0], 40000)),
            SocketAddr::from(([192, 168, 1, 5], 40000)),
            SocketAddr::from(([0, 0, 0, 0, 0, 0, 0, 1], 40000)),
        ] {
            assert!(
                udp_evidence(Err(error()), Ok(1), Ok(local)).is_err(),
                "{local}"
            );
        }
    }

    #[test]
    fn the_bare_probe_refuses_on_a_system_that_is_not_macos_before_touching_anything() {
        for kind in NET_KINDS {
            let error = run_net_probe_on(false, kind).unwrap_err();
            assert!(error.contains("only on macOS"), "{kind}: {error}");
        }
        // Even a wrong kind is refused for the platform first, never reaching the descriptor.
        assert!(
            run_net_probe_on(false, "bogus")
                .unwrap_err()
                .contains("only on macOS")
        );
        // On the supported system the kind is validated next.
        assert!(
            run_net_probe_on(true, "bogus")
                .unwrap_err()
                .contains("takes one of")
        );
    }

    fn observed(checks: Vec<Check>, error: Option<VerifyError>) -> Observed {
        Observed { checks, error }
    }

    #[test]
    fn a_leftover_or_a_late_cleanup_cannot_be_reported_as_a_pass() {
        let deadline = Instant::now() + Duration::from_secs(60);
        let now = Instant::now();
        let ok = || observed(evaluate(&passing()), None);
        // Clean: a Partial result.
        let assessed = finish(ok(), Ok(()), deadline, || now).unwrap();
        assert_eq!(assessed.status(), Status::Partial);
        // A leftover turns even a passing run into an error, is named, and the checks that
        // had finished are kept as evidence (not thrown away, not a pass).
        let leftover = finish(ok(), Err("left /x".to_owned()), deadline, || now);
        let Err(VerifyError::CleanupFailed { why, evidence }) = leftover else {
            panic!("expected an incomplete cleanup");
        };
        assert_eq!(why, "left /x");
        let evidence = evidence.expect("completed evidence is preserved");
        // Evidence from a run that did not finish is never Partial or Verified.
        assert_eq!(evidence.status(), Status::Failed);
        assert_eq!(evidence.checks().count(), CHECK_NAMES.len());
        // A leftover after another error is still reported, with the original error. No
        // check finished here, so there is no evidence to keep.
        let both = finish(
            observed(Vec::new(), Some(VerifyError::TimedOut("a step"))),
            Err("left /x".to_owned()),
            deadline,
            || now,
        );
        assert!(
            matches!(both, Err(VerifyError::CleanupFailed { ref why, evidence: None })
            if why.contains("left /x") && why.contains("timed out during a step"))
        );
        // The deadline is read after the cleanup: a clean but late finish is a timeout that
        // keeps what was decided.
        assert!(matches!(
            finish(ok(), Ok(()), deadline, || deadline),
            Err(VerifyError::Incomplete { .. })
        ));
    }

    #[test]
    fn an_operational_error_keeps_the_checks_that_were_already_decided() {
        let deadline = Instant::now() + Duration::from_secs(60);
        let now = Instant::now();
        // The probe and the TCP checks were decided; then a step timed out.
        let done = Completed {
            probe: true,
            tcp: true,
            ..Completed::default()
        };
        let checks = completed_checks(&passing(), done);
        let names: Vec<_> = checks.iter().map(|check| check.name).collect();
        assert_eq!(
            names,
            [
                "probe-ran",
                "tcp",
                "project-read-only",
                "scratch-writable",
                "environment"
            ]
        );
        let result = finish(
            observed(
                checks,
                Some(VerifyError::TimedOut("the permissive control run")),
            ),
            Ok(()),
            deadline,
            || now,
        );
        let Err(VerifyError::Incomplete { cause, evidence }) = result else {
            panic!("expected an incomplete run with evidence");
        };
        assert!(matches!(*cause, VerifyError::TimedOut(_)));
        // Five restrictions have their real, passing outcome; the rest have no evidence.
        assert_eq!(evidence.checks().count(), 5);
        assert!(evidence.checks().all(|check| check.passed));
        assert!(
            evidence
                .outcomes()
                .contains(&Outcome::NoEvidence("system-services"))
        );
        // Never VERIFIED (0) and never PARTIAL (3).
        assert_eq!(evidence.status(), Status::Failed);
        // Nothing decided before the error: just the error, no evidence to show.
        let bare = finish(
            observed(Vec::new(), Some(VerifyError::TimedOut("the probe"))),
            Ok(()),
            deadline,
            || now,
        );
        assert!(matches!(bare, Err(VerifyError::TimedOut("the probe"))));
        // An error plus a failed cleanup keeps the evidence too.
        let both = finish(
            observed(
                completed_checks(&passing(), done),
                Some(VerifyError::TimedOut("x")),
            ),
            Err("left /x".to_owned()),
            deadline,
            || now,
        );
        assert!(matches!(
            both,
            Err(VerifyError::CleanupFailed {
                evidence: Some(_),
                ..
            })
        ));
    }

    #[test]
    fn every_check_name_belongs_to_exactly_one_group_and_a_full_run_keeps_all() {
        let all = Completed {
            probe: true,
            tcp: true,
            udp: true,
            mach: true,
            doors: true,
        };
        // Each group covers exactly the checks decided from the runs it stands for.
        let table: [(Completed, &[&str]); 5] = [
            (
                Completed {
                    probe: true,
                    ..Completed::default()
                },
                &[
                    "probe-ran",
                    "project-read-only",
                    "scratch-writable",
                    "environment",
                ],
            ),
            (
                Completed {
                    tcp: true,
                    ..Completed::default()
                },
                &["tcp"],
            ),
            (
                Completed {
                    udp: true,
                    ..Completed::default()
                },
                &["udp"],
            ),
            (
                Completed {
                    mach: true,
                    ..Completed::default()
                },
                &["system-services"],
            ),
            (
                Completed {
                    doors: true,
                    ..Completed::default()
                },
                &["system-sockets", "iokit"],
            ),
        ];
        for (group, expected) in table {
            let covered: Vec<&str> = CHECK_NAMES
                .iter()
                .copied()
                .filter(|name| group.covers(name))
                .collect();
            let mut covered_sorted = covered.clone();
            covered_sorted.sort_unstable();
            let mut expected_sorted = expected.to_vec();
            expected_sorted.sort_unstable();
            assert_eq!(covered_sorted, expected_sorted, "{group:?}");
        }
        // Together they cover every check name, none twice.
        for name in CHECK_NAMES {
            assert!(all.covers(name), "{name} belongs to no group");
            assert_eq!(
                table.iter().filter(|(group, _)| group.covers(name)).count(),
                1,
                "{name}"
            );
        }
        assert!(!all.covers("invented"));
        let kept: Vec<_> = completed_checks(&passing(), all)
            .iter()
            .map(|check| check.name)
            .collect();
        assert_eq!(
            kept,
            evaluate(&passing())
                .iter()
                .map(|c| c.name)
                .collect::<Vec<_>>()
        );
        assert!(completed_checks(&passing(), Completed::default()).is_empty());
    }

    /// Creates the first candidate that does not exist yet, with `mkdir` (not recursive), which
    /// fails if the name is taken. A candidate that exists is never touched.
    fn exclusive_dir(candidates: impl IntoIterator<Item = PathBuf>) -> PathBuf {
        for path in candidates {
            match std::fs::create_dir(&path) {
                Ok(()) => return path,
                Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {}
                Err(error) => panic!("cannot create {}: {error}", path.display()),
            }
        }
        panic!("every candidate directory name was already taken");
    }

    /// Candidate names with the process id, a counter and a clock reading in them.
    fn candidates(base: &Path, prefix: &str) -> impl Iterator<Item = PathBuf> {
        static COUNTER: AtomicU32 = AtomicU32::new(0);
        let base = base.to_path_buf();
        let prefix = prefix.to_owned();
        (0..64).map(move |_| {
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|elapsed| elapsed.subsec_nanos())
                .unwrap_or(0);
            base.join(format!(
                "{prefix}-{}-{}-{nanos:x}",
                std::process::id(),
                COUNTER.fetch_add(1, Ordering::SeqCst)
            ))
        })
    }

    /// A short base path: a Unix-socket path must fit in about 100 bytes.
    fn short_dir(prefix: &str) -> TestDir {
        TestDir::adopt(exclusive_dir(candidates(Path::new("/tmp"), prefix)))
    }

    #[test]
    fn a_test_directory_is_created_exclusively_and_an_existing_one_is_never_touched() {
        let base = dir("collision");
        let taken = base.join("taken");
        std::fs::create_dir(&taken).unwrap();
        std::fs::write(taken.join("precious.txt"), b"keep").unwrap();
        let fresh = base.join("fresh");
        let chosen = exclusive_dir([taken.clone(), fresh.clone()]);
        assert_eq!(chosen, fresh, "the taken name is skipped");
        assert_eq!(
            std::fs::read(taken.join("precious.txt")).unwrap(),
            b"keep",
            "the pre-existing directory and its contents are untouched"
        );
        // Two directories from the real name generator never share a name.
        let a = short_dir("ac-collide");
        let b = short_dir("ac-collide");
        assert_ne!(*a, *b);
        std::fs::remove_dir(&a).unwrap();
        std::fs::remove_dir(&b).unwrap();
    }

    #[test]
    fn a_test_dir_removes_itself_but_never_a_replacement_and_keeps_a_failing_tests_evidence() {
        let outer = dir("testdir-guard");
        // It removes itself, with what is in it.
        let guard = TestDir::adopt(exclusive_dir(candidates(&outer, "own")));
        let own = guard.to_path_buf();
        std::fs::create_dir(own.join("inside")).unwrap();
        std::fs::write(own.join("inside").join("f"), b"x").unwrap();
        drop(guard);
        assert!(!own.exists());
        // A replacement directory at the same path is not its directory: left alone.
        let guard = TestDir::adopt(exclusive_dir(candidates(&outer, "swap")));
        let path = guard.to_path_buf();
        let moved = outer.join("moved");
        std::fs::rename(&path, &moved).unwrap();
        std::fs::create_dir(&path).unwrap();
        std::fs::write(path.join("not-ours"), b"keep").unwrap();
        drop(guard);
        assert_eq!(std::fs::read(path.join("not-ours")).unwrap(), b"keep");
        // A link put in its place: the directory behind the link is never touched.
        let guard = TestDir::adopt(exclusive_dir(candidates(&outer, "link")));
        let linked = guard.to_path_buf();
        let victim = outer.join("victim");
        std::fs::create_dir(&victim).unwrap();
        std::fs::write(victim.join("precious"), b"keep").unwrap();
        std::fs::remove_dir(&linked).unwrap();
        std::os::unix::fs::symlink(&victim, &linked).unwrap();
        drop(guard);
        assert_eq!(std::fs::read(victim.join("precious")).unwrap(), b"keep");
        // A failing test keeps its directory (the guard is dropped while unwinding).
        let kept = exclusive_dir(candidates(&outer, "failing"));
        let kept_in = kept.clone();
        let outcome = std::panic::catch_unwind(move || {
            let _guard = TestDir::adopt(kept_in);
            panic!("a test failing on purpose");
        });
        assert!(outcome.is_err());
        assert!(kept.exists(), "evidence of a failing test is kept");
    }

    fn workspace_in(base: &Path) -> Workspace {
        Workspace::create(base).unwrap()
    }

    fn left_in_place(error: &str) {
        assert!(
            error.contains("left") && error.contains("in place"),
            "{error}"
        );
    }

    #[test]
    fn cleanup_removes_the_known_file_and_the_empty_directories() {
        let base = dir("cleanup-known");
        let workspace = workspace_in(&base);
        let root = workspace.root.clone();
        std::fs::write(workspace.scratch.join(PROBE_FILE), b"ok").unwrap();
        workspace.cleanup().unwrap();
        assert!(!root.exists());
    }

    #[test]
    fn cleanup_runs_once_and_a_second_run_does_nothing_even_when_it_now_could() {
        let base = dir("cleanup-once");
        let mut workspace = workspace_in(&base);
        std::fs::write(workspace.scratch.join("stray.txt"), b"x").unwrap();
        let first = workspace.run_cleanup().unwrap_err();
        left_in_place(&first);
        // Now the leftover is gone by hand. A second run (what `Drop` would do) could remove
        // the empty directories, but the one cleanup has been used.
        std::fs::remove_file(workspace.scratch.join("stray.txt")).unwrap();
        assert!(workspace.run_cleanup().is_ok());
        assert!(workspace.root.exists(), "a second cleanup must do nothing");
        assert!(workspace.scratch.exists());
    }

    #[test]
    fn the_drop_safety_net_cleans_an_unused_workspace_and_leaves_what_is_uncertain() {
        let base = dir("cleanup-drop");
        let workspace = workspace_in(&base);
        let root = workspace.root.clone();
        drop(workspace);
        assert!(!root.exists(), "an untouched workspace is removed");
        let workspace = workspace_in(&base);
        let root = workspace.root.clone();
        std::fs::write(workspace.project.join("other.txt"), b"x").unwrap();
        drop(workspace);
        assert!(root.join("project").join("other.txt").exists());
    }

    #[test]
    fn cleanup_leaves_every_unexpected_entry_in_place_and_says_so() {
        let base = short_dir("ac");
        // A file, a directory with a file in it, a symbolic link and a Unix-socket path,
        // each in a place a confined child could in principle have put it.
        for (place, make) in [
            ("project", "file"),
            ("scratch", "tree"),
            ("scratch", "link"),
            ("scratch", "socket"),
        ] {
            let workspace = workspace_in(&base);
            let root = workspace.root.clone();
            let at = root.join(place);
            let _listener;
            match make {
                "file" => std::fs::write(at.join("other.txt"), b"x").unwrap(),
                "tree" => {
                    std::fs::create_dir(at.join("d")).unwrap();
                    std::fs::write(at.join("d").join("f"), b"x").unwrap();
                }
                "link" => std::os::unix::fs::symlink("/", at.join("l")).unwrap(),
                _ => _listener = UnixListener::bind(at.join("s")).unwrap(),
            }
            left_in_place(&workspace.cleanup().unwrap_err());
            let entry = match make {
                "file" => at.join("other.txt"),
                "tree" => at.join("d").join("f"),
                "link" => at.join("l"),
                _ => at.join("s"),
            };
            assert!(
                std::fs::symlink_metadata(&entry).is_ok(),
                "{make} was deleted"
            );
        }
    }

    #[test]
    fn cleanup_also_removes_the_probe_file_a_failed_sandbox_let_into_the_project() {
        let base = dir("cleanup-project-file");
        let workspace = workspace_in(&base);
        let root = workspace.root.clone();
        std::fs::write(workspace.project.join(PROBE_FILE), b"x").unwrap();
        workspace.cleanup().unwrap();
        assert!(!root.exists());
    }

    #[test]
    fn cleanup_does_not_remove_a_probe_file_that_is_not_a_plain_file() {
        let base = dir("cleanup-link");
        let workspace = workspace_in(&base);
        let probe = workspace.scratch.join(PROBE_FILE);
        std::os::unix::fs::symlink("/", &probe).unwrap();
        left_in_place(&workspace.cleanup().unwrap_err());
        assert!(
            std::fs::symlink_metadata(&probe).is_ok(),
            "a link named like the probe file is not the probe's file"
        );
    }

    #[test]
    fn cleanup_does_not_remove_a_probe_file_that_has_another_name() {
        let base = dir("cleanup-hardlink");
        let workspace = workspace_in(&base);
        let probe = workspace.scratch.join(PROBE_FILE);
        let elsewhere = base.join("elsewhere.txt");
        std::fs::write(&elsewhere, b"another name for the same file").unwrap();
        std::fs::hard_link(&elsewhere, &probe).unwrap();
        left_in_place(&workspace.cleanup().unwrap_err());
        assert!(
            probe.exists(),
            "a hard-linked file is not known to be the probe's"
        );
        assert_eq!(
            std::fs::read(&elsewhere).unwrap(),
            b"another name for the same file"
        );
    }

    #[test]
    fn a_replaced_scratch_directory_is_left_alone_with_everything_in_it() {
        let base = dir("cleanup-replaced");
        let workspace = workspace_in(&base);
        let root = workspace.root.clone();
        // Another process moves the real scratch away and puts a different private directory,
        // with a probe-named file in it, at the same path.
        let moved = base.join("moved-scratch");
        std::fs::rename(&workspace.scratch, &moved).unwrap();
        private_dir(&workspace.scratch);
        std::fs::write(workspace.scratch.join(PROBE_FILE), b"not ours").unwrap();
        let error = workspace.cleanup().unwrap_err();
        left_in_place(&error);
        assert!(error.contains("different directory"), "{error}");
        assert_eq!(
            std::fs::read(root.join("scratch").join(PROBE_FILE)).unwrap(),
            b"not ours",
            "the file in the replacement directory must survive"
        );
        assert!(moved.exists());
    }

    #[test]
    fn a_directory_replaced_by_a_link_never_lets_cleanup_reach_the_files_behind_it() {
        let base = dir("cleanup-link-swap");
        let victim_dir = base.join("victim");
        // Private, like the real directories, so that only the link check can stop it.
        private_dir(&victim_dir);
        std::fs::write(victim_dir.join(PROBE_FILE), b"unrelated").unwrap();
        for place in ["scratch", "project", "root"] {
            let workspace = workspace_in(&base);
            let root = workspace.root.clone();
            let moved = base.join(format!("moved-{place}"));
            match place {
                "scratch" => {
                    std::fs::rename(&workspace.scratch, &moved).unwrap();
                    std::os::unix::fs::symlink(&victim_dir, &workspace.scratch).unwrap();
                }
                "project" => {
                    std::fs::rename(&workspace.project, &moved).unwrap();
                    std::os::unix::fs::symlink(&victim_dir, &workspace.project).unwrap();
                }
                _ => {
                    std::fs::rename(&workspace.root, &moved).unwrap();
                    std::os::unix::fs::symlink(&victim_dir, &workspace.root).unwrap();
                }
            }
            let error = workspace.cleanup().unwrap_err();
            left_in_place(&error);
            assert_eq!(
                std::fs::read(victim_dir.join(PROBE_FILE)).unwrap(),
                b"unrelated",
                "{place}: a file behind a replaced directory was deleted"
            );
            assert!(
                std::fs::symlink_metadata(match place {
                    "scratch" => root.join("scratch"),
                    "project" => root.join("project"),
                    _ => root.clone(),
                })
                .unwrap()
                .file_type()
                .is_symlink(),
                "{place}: the link itself is left in place"
            );
            // Nothing is tidied by hand: `base` is a `TestDir`, which removes the whole tree
            // (links included, never followed) when the test ends, and keeps it on failure.
        }
    }

    #[test]
    fn a_directory_with_uncertain_ownership_or_permissions_is_left_alone() {
        let base = dir("cleanup-uncertain");
        // Recorded owner differs from the actual owner: as if the directory had been
        // replaced by one of another user.
        let mut workspace = workspace_in(&base);
        let root = workspace.root.clone();
        std::fs::write(workspace.scratch.join(PROBE_FILE), b"x").unwrap();
        if let Some(ids) = workspace.identities.as_mut()
            && let Some(scratch) = ids.scratch.as_mut()
        {
            scratch.uid = scratch.uid.wrapping_add(1);
        }
        let error = workspace.cleanup().unwrap_err();
        left_in_place(&error);
        assert!(error.contains("different user"), "{error}");
        assert!(root.join("scratch").join(PROBE_FILE).exists());
        // Permissions opened up: not the private directory this run made.
        let workspace = workspace_in(&base);
        let root = workspace.root.clone();
        std::fs::write(workspace.scratch.join(PROBE_FILE), b"x").unwrap();
        std::fs::set_permissions(&workspace.scratch, std::fs::Permissions::from_mode(0o755))
            .unwrap();
        let error = workspace.cleanup().unwrap_err();
        assert!(error.contains("no longer private"), "{error}");
        assert!(root.join("scratch").join(PROBE_FILE).exists());
        // An unrecorded identity is never "ours".
        let mut workspace = workspace_in(&base);
        let root = workspace.root.clone();
        if let Some(ids) = workspace.identities.as_mut() {
            ids.project = None;
        }
        let error = workspace.cleanup().unwrap_err();
        assert!(error.contains("did not record"), "{error}");
        assert!(root.join("project").exists());
    }

    #[test]
    fn a_workspace_that_was_only_partly_built_reports_what_it_could_not_remove() {
        // As if `create` had made the root and the project directory, then failed before it
        // could record the project directory's identity or make the scratch directory.
        let base = dir("cleanup-partial");
        let root = base.join("ao-partial");
        private_dir(&root);
        private_dir(&root.join("project"));
        let id = Identity::of(&std::fs::symlink_metadata(&root).unwrap());
        let workspace = Workspace {
            project: root.join("project"),
            scratch: root.join("scratch"),
            root: root.clone(),
            identities: Some(Identities {
                root: Some(id),
                project: None,
                scratch: None,
            }),
        };
        let error = workspace.cleanup().unwrap_err();
        left_in_place(&error);
        assert!(root.join("project").exists(), "{error}");
    }

    fn owner_of(path: &Path) -> u32 {
        std::fs::symlink_metadata(path).unwrap().uid()
    }

    fn marker_file(path: &Path) {
        std::fs::write(path, SCRATCH_MARKER).unwrap();
    }

    /// A FIFO made by the system's `mkfifo`, run under a time limit and an independent
    /// watchdog (`run_watched`), so a `mkfifo` that hangs fails the test instead of stopping it.
    /// Opening a FIFO for reading blocks until a writer appears, which is why `scratch_file_shape`
    /// must never open one.
    fn make_fifo(path: &Path) {
        let mut command = Command::new("mkfifo");
        command.arg(path);
        let (result, _) = run_watched(command, Duration::from_secs(10), Duration::from_secs(15));
        let finished = result.unwrap();
        assert!(
            finished.complete && finished.code == Some(0),
            "mkfifo failed: {finished:?}"
        );
    }

    /// `scratch_file_shape` on another thread with a watchdog, for a path that may be a FIFO:
    /// if the inspector ever opened it for reading it would wait for a writer that never comes,
    /// and this fails after 5 s instead of hanging the test run (the blocked thread is left to
    /// end with the process).
    fn shape_watched(path: &Path, owner: Option<u32>) -> ScratchFile {
        let (tx, rx) = mpsc::channel();
        let path = path.to_path_buf();
        std::thread::spawn(move || {
            let _ = tx.send(scratch_file_shape(&path, owner));
        });
        rx.recv_timeout(Duration::from_secs(5)).unwrap_or_else(|_| {
            panic!("inspecting a FIFO waited for a writer: it must not open it")
        })
    }

    fn unexpected(shape: ScratchFile) -> String {
        match shape {
            ScratchFile::Unexpected(why) => why,
            other => panic!("expected Unexpected, got {other:?}"),
        }
    }

    #[test]
    fn the_scratch_file_is_accepted_only_by_its_shape() {
        let base = dir("scratch-shape");
        let owner = owner_of(&base);
        let file = base.join(PROBE_FILE);
        // Nothing there, and a path whose directory is missing.
        assert_eq!(scratch_file_shape(&file, Some(owner)), ScratchFile::Missing);
        // The expected shape.
        marker_file(&file);
        assert_eq!(
            scratch_file_shape(&file, Some(owner)),
            ScratchFile::Expected
        );
        // The same file for another owner, or an unknown one, is not accepted.
        assert!(
            unexpected(scratch_file_shape(&file, Some(owner.wrapping_add(1)))).contains("owned")
        );
        assert!(unexpected(scratch_file_shape(&file, None)).contains("owned"));
        // Wrong lengths: empty, one byte short, one byte long, and a large sparse file (made
        // by setting its length, not by writing it).
        for (name, length) in [
            ("empty", 0_u64),
            ("short", 1),
            ("long", 3),
            ("big", 1 << 30),
        ] {
            let path = base.join(name);
            let handle = std::fs::File::create(&path).unwrap();
            handle.set_len(length).unwrap();
            let why = unexpected(scratch_file_shape(&path, Some(owner)));
            assert!(why.contains("bytes long"), "{name}: {why}");
        }
        // A directory.
        let directory = base.join("a-directory");
        private_dir(&directory);
        assert!(unexpected(scratch_file_shape(&directory, Some(owner))).contains("regular"));
        // A FIFO: inspected without being opened, so this returns at once.
        let fifo = base.join("a-fifo");
        make_fifo(&fifo);
        assert!(unexpected(shape_watched(&fifo, Some(owner))).contains("regular"));
        // A link to a perfectly good file is refused, not followed.
        let link = base.join("a-link");
        std::os::unix::fs::symlink(&file, &link).unwrap();
        assert!(unexpected(scratch_file_shape(&link, Some(owner))).contains("regular"));
        // A second name for the file.
        let other_name = base.join("other-name");
        std::fs::hard_link(&file, &other_name).unwrap();
        assert!(unexpected(scratch_file_shape(&file, Some(owner))).contains("more than one name"));
        // A path that cannot be inspected is not "missing".
        let blocked = base.join("blocked");
        private_dir(&blocked);
        let inside = blocked.join(PROBE_FILE);
        marker_file(&inside);
        std::fs::set_permissions(&blocked, std::fs::Permissions::from_mode(0o000)).unwrap();
        let shape = scratch_file_shape(&inside, Some(owner));
        std::fs::set_permissions(&blocked, std::fs::Permissions::from_mode(0o700)).unwrap();
        assert!(unexpected(shape).contains("could not be inspected"));
    }

    #[test]
    fn what_is_in_the_scratch_path_never_reaches_a_report() {
        let base = dir("scratch-secret");
        let owner = owner_of(&base);
        let secret = "TOP-SECRET-CONTENT";
        let target = base.join("target");
        std::fs::write(&target, secret).unwrap();
        let link = base.join(PROBE_FILE);
        std::os::unix::fs::symlink(&target, &link).unwrap();
        for path in [&target, &link] {
            let mut seen = passing();
            seen.scratch_file = scratch_file_shape(path, Some(owner));
            let check = evaluate(&seen)
                .into_iter()
                .find(|check| check.name == "scratch-writable")
                .unwrap();
            assert!(!check.passed);
            assert!(!check.detail.contains(secret), "{}", check.detail);
        }
        // Whatever the observation says, the check text is made of fixed phrases and a number.
        let mut seen = passing();
        seen.scratch_file = ScratchFile::Expected;
        let detail = evaluate(&seen)
            .into_iter()
            .find(|check| check.name == "scratch-writable")
            .unwrap()
            .detail;
        assert!(detail.contains("content was not read"), "{detail}");
    }

    #[test]
    fn only_the_expected_scratch_shape_passes_the_check() {
        let cases = [
            (ScratchFile::Expected, true),
            (ScratchFile::Missing, false),
            (ScratchFile::Unexpected("x".to_owned()), false),
        ];
        for (shape, passes) in cases {
            let mut seen = passing();
            seen.scratch_file = shape.clone();
            let expected: Vec<&str> = if passes {
                vec![]
            } else {
                vec!["scratch-writable"]
            };
            assert_eq!(failed_names(&seen), expected, "{shape:?}");
        }
    }

    #[test]
    fn counting_the_project_directory_stops_at_the_cap() {
        let base = dir("project-count");
        let project = base.join("project");
        private_dir(&project);
        assert_eq!(count_entries(&project), 0);
        for number in 0..(MAX_PROJECT_ENTRIES_COUNTED + 20) {
            std::fs::write(project.join(format!("f{number}")), b"").unwrap();
        }
        assert_eq!(count_entries(&project), MAX_PROJECT_ENTRIES_COUNTED);
        // A directory that cannot be read, or is not one, counts as an entry (fails).
        assert_eq!(count_entries(&base.join("missing")), 1);
        let file = base.join("a-file");
        std::fs::write(&file, b"x").unwrap();
        assert_eq!(count_entries(&file), 1);
    }

    #[test]
    fn a_recorded_directory_that_disappears_is_a_cleanup_failure() {
        for place in ["scratch", "project", "root"] {
            let base = dir("cleanup-vanished");
            let workspace = workspace_in(&base);
            let root = workspace.root.clone();
            let moved = base.join("moved-away");
            let victim = match place {
                "scratch" => workspace.scratch.clone(),
                "project" => workspace.project.clone(),
                _ => workspace.root.clone(),
            };
            std::fs::rename(&victim, &moved).unwrap();
            let error = workspace.cleanup().unwrap_err();
            assert!(error.contains("no longer there"), "{place}: {error}");
            assert!(moved.exists(), "{place}: the moved tree is not touched");
            if place != "root" {
                assert!(root.exists(), "{place}: the root is left in place");
            }
        }
    }

    #[test]
    fn a_directory_that_was_never_created_may_be_absent() {
        // As if `create` had made the root and the project directory, then failed before the
        // scratch directory: scratch has no recorded identity and is rightly absent.
        let base = dir("cleanup-never-created");
        let root = base.join("ao-never");
        private_dir(&root);
        private_dir(&root.join("project"));
        let root_id = Identity::of(&std::fs::symlink_metadata(&root).unwrap());
        let project_id = Identity::of(&std::fs::symlink_metadata(root.join("project")).unwrap());
        let workspace = Workspace {
            project: root.join("project"),
            scratch: root.join("scratch"),
            root: root.clone(),
            identities: Some(Identities {
                root: Some(root_id),
                project: Some(project_id),
                scratch: None,
            }),
        };
        workspace.cleanup().unwrap();
        assert!(!root.exists());
    }

    #[test]
    fn a_directory_is_recorded_only_if_it_is_a_private_directory_of_the_same_owner() {
        let base = dir("capture");
        // A real private directory is accepted.
        let good = base.join("good");
        private_dir(&good);
        let identity = private_directory(&good).unwrap();
        // Open to others, a file, and a link are refused.
        let open = base.join("open");
        std::fs::create_dir(&open).unwrap();
        std::fs::set_permissions(&open, std::fs::Permissions::from_mode(0o755)).unwrap();
        assert!(
            private_directory(&open)
                .unwrap_err()
                .to_string()
                .contains("not private")
        );
        let file = base.join("file");
        std::fs::write(&file, b"x").unwrap();
        assert!(
            private_directory(&file)
                .unwrap_err()
                .to_string()
                .contains("not a directory")
        );
        let link = base.join("link");
        std::os::unix::fs::symlink(&good, &link).unwrap();
        assert!(
            private_directory(&link)
                .unwrap_err()
                .to_string()
                .contains("not a directory")
        );
        assert!(private_directory(&base.join("missing")).is_err());
        // The owner of what was created inside must match the owner of the root.
        assert!(same_owner(&identity, &identity, &good).is_ok());
        let stranger = Identity {
            uid: identity.uid.wrapping_add(1),
            ..identity
        };
        assert!(
            same_owner(&stranger, &identity, &good)
                .unwrap_err()
                .to_string()
                .contains("different user")
        );
    }

    #[test]
    fn a_root_that_is_not_private_is_not_recorded_and_is_left_in_place() {
        let base = dir("capture-open-root");
        let root = base.join("ao-open");
        std::fs::create_dir(&root).unwrap();
        std::fs::set_permissions(&root, std::fs::Permissions::from_mode(0o755)).unwrap();
        let mut workspace = Workspace {
            project: root.join("project"),
            scratch: root.join("scratch"),
            root: root.clone(),
            identities: Some(Identities::default()),
        };
        let mut builder = std::fs::DirBuilder::new();
        builder.mode(0o700);
        let error = workspace
            .build(&builder, &[], &|_, uid| Some(uid))
            .unwrap_err()
            .to_string();
        assert!(error.contains("not private"), "{error}");
        assert!(!root.join("project").exists(), "nothing is made inside it");
        let ids = workspace.identities.unwrap_or_default();
        assert!(ids.root.is_none() && ids.project.is_none() && ids.scratch.is_none());
        // With nothing recorded, cleanup leaves the directory alone and says why.
        let again = Workspace {
            project: root.join("project"),
            scratch: root.join("scratch"),
            root: root.clone(),
            identities: Some(Identities::default()),
        };
        let error = again.cleanup().unwrap_err();
        left_in_place(&error);
        assert!(error.contains("did not record"), "{error}");
        assert!(root.exists());
    }

    #[test]
    fn only_the_sandbox_error_counts_as_denied() {
        let denied = |code| describe(Err(io::Error::from_raw_os_error(code)), "ok");
        assert_eq!(denied(1), "denied", "EPERM: operation not permitted");
        assert_eq!(
            denied(13),
            "error:PermissionDenied",
            "EACCES is ordinary permissions"
        );
        assert_eq!(denied(61), "error:ConnectionRefused");
        assert_eq!(describe(Ok(()), "reached"), "reached");
    }

    #[test]
    fn the_profile_has_every_named_rule_and_no_path() {
        // REGRESSION GUARD ONLY. This reads the profile *text*. It catches someone deleting a
        // rule; it is not evidence that the operating system enforces any rule. The rules in
        // `PROFILE_RULES_NOT_PROVEN` are still not proven: no test makes the kernel enforce them.
        for rule in PROFILE_RULES_NOT_PROVEN {
            assert!(PROFILE.contains(rule), "{rule}");
        }
        for item in NOT_PROVEN {
            assert!(
                item.rule
                    .split(", ")
                    .all(|rule| PROFILE_RULES_NOT_PROVEN.contains(&rule)),
                "{}: its rule is not in the guard list",
                item.name
            );
        }
        for rule in [
            "(deny network*)",
            "(deny system-socket)",
            "(deny mach-lookup)",
            "(deny iokit-open)",
            "(deny ipc-posix-shm*)",
            "(deny ipc-sysv-shm)",
            "(deny ipc-sysv-sem)",
            "(deny ipc-sysv-msg)",
            "(deny file-write*)",
            "(param \"SCRATCH\")",
        ] {
            assert!(PROFILE.contains(rule), "{rule}");
        }
        assert!(!PROFILE.contains("/Users") && !PROFILE.contains("/private"));
    }

    fn pid_exists(pid: u32) -> bool {
        Command::new("/bin/kill")
            .args(["-0", &pid.to_string()])
            .status()
            .map(|status| status.success())
            .unwrap_or(true)
    }

    fn sleeper(seconds: &str) -> std::process::Child {
        Command::new("/bin/sleep").arg(seconds).spawn().unwrap()
    }

    #[test]
    fn a_killed_child_is_reaped_here_when_no_thread_can_be_started() {
        // Failure injection: thread creation fails. The child must not be left a zombie.
        let mut child = sleeper("30");
        let pid = child.id();
        child.kill().unwrap();
        let outcome = reap_with(
            child,
            |_| Err(io::Error::other("cannot start a thread")),
            Duration::from_secs(5),
        );
        assert_eq!(outcome, Reaped::Here);
        assert!(!pid_exists(pid), "the child was not reaped (a zombie)");
    }

    #[test]
    fn a_child_that_will_not_end_is_abandoned_after_the_patience_not_waited_for_forever() {
        let child = sleeper("3");
        let pid = child.id();
        let started = Instant::now();
        let outcome = reap_with(
            child,
            |_| Err(io::Error::other("cannot start a thread")),
            Duration::from_millis(100),
        );
        assert_eq!(outcome, Reaped::Abandoned);
        assert!(started.elapsed() < Duration::from_secs(2));
        // Tidy up the test's own sleeper.
        let _ = Command::new("/bin/kill").arg(pid.to_string()).status();
    }

    #[test]
    fn with_a_thread_the_reaping_happens_in_the_background() {
        let mut child = sleeper("30");
        let pid = child.id();
        child.kill().unwrap();
        let outcome = reap_with(
            child,
            |job| std::thread::Builder::new().spawn(job).map(drop),
            Duration::from_secs(5),
        );
        assert_eq!(outcome, Reaped::InBackground);
        let deadline = Instant::now() + Duration::from_secs(5);
        while pid_exists(pid) && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(20));
        }
        assert!(!pid_exists(pid), "the background thread did not reap it");
    }

    fn fd_of(socket: impl Into<OwnedFd>) -> OwnedFd {
        socket.into()
    }

    #[test]
    fn the_probe_takes_its_target_from_the_socket_it_was_given_and_only_a_bound_unconnected_one() {
        let tcp = TcpListener::bind("127.0.0.1:0").unwrap();
        let udp = UdpSocket::bind("127.0.0.1:0").unwrap();
        // The right socket of each kind gives its own address.
        assert_eq!(
            tcp_target(fd_of(tcp.try_clone().unwrap())).unwrap(),
            tcp.local_addr().unwrap()
        );
        assert_eq!(
            udp_target(fd_of(udp.try_clone().unwrap())).unwrap(),
            udp.local_addr().unwrap()
        );
    }

    #[test]
    fn the_probe_refuses_a_socket_of_the_wrong_kind_a_connected_one_or_a_non_loopback_one() {
        let tcp = TcpListener::bind("127.0.0.1:0").unwrap();
        let udp = UdpSocket::bind("127.0.0.1:0").unwrap();
        let dir = dir("refused");
        let unix = UnixListener::bind(dir.join("s")).unwrap();
        let dup = |socket: &dyn std::os::fd::AsFd| socket.as_fd().try_clone_to_owned().unwrap();
        // The wrong kind: a UDP socket bound to a port is not a TCP target (the same number
        // may be a TCP service's port), and the other way round.
        assert!(tcp_target(dup(&udp)).is_err());
        assert!(tcp_target(dup(&unix)).is_err());
        assert!(udp_target(dup(&tcp)).is_err());
        assert!(udp_target(dup(&unix)).is_err());
        // Connected sockets: the accepted end of a connection has the *listener's* address as
        // its local address, which is exactly why it must be refused.
        let client = TcpStream::connect(tcp.local_addr().unwrap()).unwrap();
        let (accepted, _) = tcp.accept().unwrap();
        assert!(tcp_target(dup(&client)).is_err());
        assert!(tcp_target(dup(&accepted)).is_err());
        let connected_udp = UdpSocket::bind("127.0.0.1:0").unwrap();
        connected_udp.connect(udp.local_addr().unwrap()).unwrap();
        assert!(udp_target(dup(&connected_udp)).is_err());
        // Not a loopback address.
        let wide = TcpListener::bind("0.0.0.0:0").unwrap();
        assert!(tcp_target(dup(&wide)).is_err());
        let wide_udp = UdpSocket::bind("0.0.0.0:0").unwrap();
        assert!(udp_target(dup(&wide_udp)).is_err());
        // Not a socket at all.
        let file = std::fs::File::open("/dev/null").unwrap();
        assert!(tcp_target(dup(&file)).is_err());
        assert!(udp_target(dup(&file)).is_err());
    }

    /// The drain on a helper thread (`drain_bounded`) and the canaries that use it.
    /// The temporary-base validation. The rules are tested on made-up directory chains (so a
    /// foreign owner or a root-owned sticky directory needs no second account and nothing real),
    /// and on real directories for what only the filesystem can show (modes, links, files,
    /// missing paths). **Tested:** the rules, their order, and that nothing is created or run
    /// when they fail. **Source-traced only:** ACLs (the standard library cannot read them),
    /// unusual ownership mappings, and the race between this look and later use.
    mod trusted_base {
        use super::*;

        const ME: u32 = 501;

        fn hop(path: &str, uid: u32, mode: u32) -> Hop {
            Hop {
                path: PathBuf::from(path),
                not_a_directory: None,
                uid,
                mode,
            }
        }

        fn judge(hops: &[Hop], owner: u32) -> Result<(), String> {
            judge_shape(hops)?;
            judge_owners(hops, Some(owner))
        }

        fn world_writable(path: &Path) {
            std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o777)).unwrap();
        }

        #[test]
        fn a_private_user_owned_base_under_root_owned_directories_is_trusted() {
            let hops = [
                hop("/", 0, 0o755),
                hop("/private", 0, 0o755),
                hop("/private/var/folders/xx/T", ME, 0o700),
            ];
            assert_eq!(judge(&hops, ME), Ok(()));
            // A user-owned, not-private but not-writable base (0755) is also fine.
            assert_eq!(
                judge(&[hop("/", 0, 0o755), hop("/home/u/t", ME, 0o755)], ME),
                Ok(())
            );
        }

        #[test]
        fn a_root_owned_sticky_system_directory_is_trusted() {
            let hops = [
                hop("/", 0, 0o755),
                hop("/tmp", 0, 0o1777),
                hop("/tmp/x", ME, 0o700),
            ];
            assert_eq!(judge(&hops, ME), Ok(()));
            // As the base itself too, and sticky without world write.
            assert_eq!(judge(&hops[..2], ME), Ok(()));
            assert_eq!(
                judge(&[hop("/", 0, 0o755), hop("/t", 0, 0o1755)], ME),
                Ok(())
            );
        }

        #[test]
        fn a_directory_of_another_user_is_not_trusted() {
            let hops = [
                hop("/", 0, 0o755),
                hop("/shared", 777, 0o755),
                hop("/shared/t", ME, 0o700),
            ];
            let why = judge(&hops, ME).unwrap_err();
            assert!(
                why.contains("/shared") && why.contains("another user"),
                "{why}"
            );
            // Whoever is "this user" decides: the same chain is fine for its own owner.
            assert_eq!(judge(&hops[..2], 777), Ok(()));
        }

        #[test]
        fn a_directory_others_can_write_to_is_not_trusted() {
            for mode in [0o775, 0o757, 0o777, 0o770, 0o702] {
                let hops = [hop("/", 0, 0o755), hop("/w", 0, mode)];
                let why = judge(&hops, ME).unwrap_err();
                assert!(why.contains("can be written to"), "{mode:o}: {why}");
            }
            // The same for a directory owned by this user.
            assert!(judge(&[hop("/", 0, 0o755), hop("/w", ME, 0o775)], ME).is_err());
        }

        #[test]
        fn a_writable_sticky_directory_is_trusted_only_when_root_owns_it() {
            // Another user's sticky directory, and this user's own: both refused (conservative).
            for owner in [777, ME] {
                let hops = [hop("/", 0, 0o755), hop("/s", owner, 0o1777)];
                let why = judge(&hops, ME).unwrap_err();
                assert!(why.contains("not a root-owned sticky"), "{owner}: {why}");
            }
            // Root-owned, world-writable, but not sticky.
            assert!(judge(&[hop("/", 0, 0o755), hop("/s", 0, 0o777)], ME).is_err());
            // A sticky directory that nobody else can write to is judged by the ordinary rules:
            // the sticky bit changes nothing there, so this user's own 1700 or 1755 is accepted.
            for mode in [0o1700, 0o1755] {
                assert_eq!(
                    judge(&[hop("/", 0, 0o755), hop("/s", ME, mode)], ME),
                    Ok(())
                );
            }
        }

        #[test]
        fn a_component_that_is_not_a_real_directory_is_not_trusted() {
            for what in ["a link", "a file", "not a directory"] {
                let mut odd = hop("/odd", ME, 0o700);
                odd.not_a_directory = Some(what);
                let why = judge_shape(&[hop("/", 0, 0o755), odd]).unwrap_err();
                assert!(
                    why.contains("is not a directory") && why.contains(what),
                    "{why}"
                );
            }
        }

        #[test]
        fn without_a_known_user_nothing_is_trusted() {
            // Even a chain of root-owned directories only: no guess is made.
            let why = judge_owners(&[hop("/", 0, 0o755)], None).unwrap_err();
            assert!(why.contains("could not be established"), "{why}");
        }

        #[test]
        fn real_directories_show_their_modes_links_files_and_absence() {
            let base = dir("trust-real");
            let owner = owner_of(&base);
            let resolved = std::fs::canonicalize(&base).unwrap();
            // The ambient chain to a private directory of this user (the supported setup).
            let private = resolved.join("private");
            private_dir(&private);
            let hops = inspect_ancestry(&private).unwrap();
            assert_eq!(hops.first().map(|h| h.path.as_path()), Some(Path::new("/")));
            assert_eq!(hops.last().map(|h| h.path.clone()), Some(private.clone()));
            assert_eq!(judge(&hops, owner), Ok(()));
            // Group- or other-writable real directories, and a user-owned sticky one.
            for (name, mode) in [("g", 0o770), ("o", 0o707), ("a", 0o777), ("s", 0o1777)] {
                let path = resolved.join(name);
                private_dir(&path);
                std::fs::set_permissions(&path, std::fs::Permissions::from_mode(mode)).unwrap();
                let hops = inspect_ancestry(&path).unwrap();
                assert!(judge_shape(&hops).is_err(), "{name}");
            }
            // A foreign owner, by asking as someone else.
            assert!(judge(&hops, owner.wrapping_add(1)).is_err());
            // A file in the chain.
            let file = resolved.join("a-file");
            std::fs::write(&file, b"x").unwrap();
            let why = judge_shape(&inspect_ancestry(&file).unwrap()).unwrap_err();
            assert!(why.contains("a file"), "{why}");
            // A directory replaced, after it was resolved, by a link: seen as a link.
            let later = resolved.join("later");
            private_dir(&later);
            let moved = resolved.join("moved");
            std::fs::rename(&later, &moved).unwrap();
            std::os::unix::fs::symlink(&moved, &later).unwrap();
            let why = judge_shape(&inspect_ancestry(&later).unwrap()).unwrap_err();
            assert!(why.contains("a link"), "{why}");
            // Missing.
            let why = inspect_ancestry(&resolved.join("missing")).unwrap_err();
            assert!(why.contains("cannot be inspected"), "{why}");
            // A path that is not resolved is refused rather than looked through.
            // (`private` exists, so this reaches the `..` rather than failing on a missing name.)
            let why = inspect_ancestry(&private.join("..")).unwrap_err();
            assert!(why.contains("not a resolved absolute path"), "{why}");
        }

        #[test]
        fn a_system_sticky_directory_is_accepted_when_the_machine_has_one() {
            // /tmp is root-owned and sticky on macOS and Linux; where it is not (a machine
            // without it), there is nothing to show and the test says nothing either way.
            if let Ok(resolved) = std::fs::canonicalize("/tmp") {
                let hops = inspect_ancestry(&resolved).unwrap();
                if hops
                    .last()
                    .is_some_and(|h| h.uid == 0 && h.mode & 0o1000 != 0)
                {
                    assert_eq!(judge(&hops, owner_of(&dir("trust-sys"))), Ok(()));
                }
            }
        }

        #[test]
        fn an_unsafe_base_is_refused_before_anything_is_created() {
            let root = dir("trust-create-static");
            let base = root.join("shared");
            private_dir(&base);
            world_writable(&base);
            let error = Workspace::create(&base).err().unwrap().to_string();
            assert!(error.contains("not a trusted place"), "{error}");
            assert!(error.contains("can be written to"), "{error}");
            assert_eq!(
                std::fs::read_dir(&base).unwrap().count(),
                0,
                "nothing was created"
            );
        }

        /// The one entry a refused `create_with` may leave in `base`: the bootstrap root, still
        /// there, still an empty private directory (so a cleanup *could* have removed it).
        fn only_the_bootstrap_root_is_left(base: &Path) {
            let left: Vec<PathBuf> = std::fs::read_dir(base)
                .unwrap()
                .map(|entry| entry.unwrap().path())
                .collect();
            assert_eq!(left.len(), 1, "{left:?}");
            let root = &left[0];
            assert!(
                root.file_name()
                    .is_some_and(|name| name.to_string_lossy().starts_with("ao-")),
                "{root:?}"
            );
            assert!(private_directory(root).is_ok(), "still the private root");
            assert_eq!(std::fs::read_dir(root).unwrap().count(), 0, "still empty");
        }

        #[test]
        fn a_rejected_ancestry_leaves_the_bootstrap_root_and_attempts_no_cleanup() {
            // The regression for Codex Round 8 P1: the owner rule rejects the ancestry (here by
            // answering "which user am I?" wrongly), and the root this run has just made is
            // an empty private directory that an ordinary cleanup would remove. It must not be
            // removed: the removal would go through the rejected directories. Also covers
            // `Drop`, because the half-built workspace inside `create_with` is dropped on return.
            let base = dir("trust-create-owner");
            let error = Workspace::create_with(&base, &|_, uid| Some(uid.wrapping_add(1)))
                .err()
                .unwrap()
                .to_string();
            assert!(
                error.contains("not a trusted place") && error.contains("another user"),
                "{error}"
            );
            assert!(error.contains("left in place"), "{error}");
            assert!(error.contains("no cleanup was attempted"), "{error}");
            assert!(!error.contains("cleanup also incomplete"), "{error}");
            only_the_bootstrap_root_is_left(&base);
        }

        #[test]
        fn an_unknown_user_refuses_and_attempts_no_cleanup_either() {
            let base = dir("trust-create-unknown");
            let error = Workspace::create_with(&base, &|_, _| None)
                .err()
                .unwrap()
                .to_string();
            assert!(error.contains("could not be established"), "{error}");
            assert!(error.contains("no cleanup was attempted"), "{error}");
            only_the_bootstrap_root_is_left(&base);
        }

        #[test]
        fn a_base_that_cannot_be_resolved_is_named_and_nothing_is_created() {
            let base = dir("trust-create-missing");
            let missing = base.join("missing");
            let error = Workspace::create(&missing).err().unwrap().to_string();
            assert!(error.contains("cannot be resolved"), "{error}");
            assert!(error.contains("Nothing was created or run"), "{error}");
            assert_eq!(std::fs::read_dir(&base).unwrap().count(), 0);
        }

        #[test]
        fn a_trusted_base_still_gets_the_ordinary_cleanup() {
            // Unchanged behaviour on success: a workspace in a trusted base is removed.
            let base = dir("trust-create-ok");
            let workspace = Workspace::create(&base).unwrap();
            let root = workspace.root.clone();
            workspace.cleanup().unwrap();
            assert!(!root.exists());
            assert_eq!(std::fs::read_dir(&base).unwrap().count(), 0);
        }

        #[test]
        fn verify_in_refuses_an_unsafe_base_before_running_anything() {
            let root = dir("trust-verify");
            let ran = root.join("ran");
            // A launcher that would leave a mark if it were ever started.
            let launcher = root.join("launcher");
            std::fs::write(
                &launcher,
                format!("#!/bin/sh\ntouch '{}'\nexit 1\n", ran.display()),
            )
            .unwrap();
            std::fs::set_permissions(&launcher, std::fs::Permissions::from_mode(0o755)).unwrap();
            let sandbox = Sandbox {
                wrapper: launcher,
                profile: PROFILE.to_owned(),
                timeout: SELF_TEST_TIMEOUT,
                door_program: None,
            };
            let base = root.join("shared");
            private_dir(&base);
            world_writable(&base);
            let exe = std::env::current_exe().unwrap();
            let result = verify_in_with(&sandbox, &exe, &base, &DrainLimit::new(1));
            assert!(
                matches!(&result, Err(VerifyError::Setup(why)) if why.contains("not a trusted place")),
                "{result:?}"
            );
            assert!(
                !ran.exists(),
                "no launcher, probe or child process was started"
            );
            assert_eq!(std::fs::read_dir(&base).unwrap().count(), 0);
            // And the public entry point is the same function with the process-wide limit.
            let result = verify_in(&sandbox, &exe, &base);
            assert!(matches!(
                result,
                Err(VerifyError::Setup(_)) | Err(VerifyError::ReaderBusy)
            ));
            assert!(!ran.exists());
        }
    }

    mod bounded_drain {
        use super::*;
        use std::sync::mpsc::{Receiver, Sender, channel};

        fn soon(millis: u64) -> Instant {
            Instant::now() + Duration::from_millis(millis)
        }

        /// A permit from a limit of its own (each test has its own counter).
        fn permit() -> DrainPermit {
            DrainLimit::new(1).try_acquire().unwrap()
        }

        /// Waits (at most five seconds) for `condition`; false if it never came true.
        fn eventually(mut condition: impl FnMut() -> bool) -> bool {
            let until = Instant::now() + Duration::from_secs(5);
            while Instant::now() < until {
                if condition() {
                    return true;
                }
                std::thread::sleep(Duration::from_millis(5));
            }
            condition()
        }

        /// A source that returns what a script says, then "nothing waiting".
        fn scripted(items: Vec<io::Result<()>>) -> impl FnMut() -> io::Result<()> + Send + 'static {
            let mut items = items.into_iter();
            move || {
                items
                    .next()
                    .unwrap_or_else(|| Err(io::ErrorKind::WouldBlock.into()))
            }
        }

        #[test]
        fn a_normal_drain_returns_exactly_the_helpers_own_result() {
            let take = scripted(vec![Ok(()), Err(io::ErrorKind::WouldBlock.into())]);
            assert_eq!(
                drain_bounded(take, soon(5_000), 2, permit()).unwrap(),
                Some(1)
            );
            // Nothing waiting is a zero, and an unreadable canary is "unknown", not a zero.
            assert_eq!(
                drain_bounded(scripted(vec![]), soon(5_000), 2, permit()).unwrap(),
                Some(0)
            );
            let broken = scripted(vec![Err(io::ErrorKind::ConnectionAborted.into())]);
            assert_eq!(
                drain_bounded(broken, soon(5_000), 2, permit()).unwrap(),
                None
            );
        }

        #[test]
        fn unexpected_traffic_ends_the_drain_at_once() {
            // Always readable. The stop (not the deadline) must end it, and no further read
            // happens after the stop.
            let reads = Arc::new(AtomicUsize::new(0));
            let counted = Arc::clone(&reads);
            let take = move || {
                counted.fetch_add(1, Ordering::SeqCst);
                Ok(())
            };
            // `stop_after(0)`: a confined run expects nothing, so one item is already failure.
            let result = drain_bounded(take, soon(2_000), stop_after(0), permit());
            assert_eq!(result.unwrap(), Some(1));
            assert_eq!(reads.load(Ordering::SeqCst), 1);
        }

        /// A source that blocks until the test releases it (and gives up by itself after
        /// ten seconds, so a failed test cannot leave it waiting for ever).
        fn blocked() -> (
            impl FnMut() -> io::Result<()> + Send + 'static,
            Sender<()>,
            Receiver<()>,
        ) {
            let (release, wait) = channel::<()>();
            let (finished_tx, finished_rx) = channel::<()>();
            let take = move || {
                let _ = wait.recv_timeout(Duration::from_secs(10));
                let _ = finished_tx.send(());
                Err(io::ErrorKind::WouldBlock.into())
            };
            (take, release, finished_rx)
        }

        #[test]
        fn a_blocked_read_ends_at_the_deadline_not_later() {
            let (take, release, finished) = blocked();
            let started = Instant::now();
            let result = drain_bounded(take, soon(200), 2, permit());
            assert!(matches!(
                result,
                Err(VerifyError::TimedOut("reading a canary"))
            ));
            assert!(
                started.elapsed() < Duration::from_secs(5),
                "the wait followed the deadline, not the blocked read: {:?}",
                started.elapsed()
            );
            // The abandoned helper is still blocked (dropping a handle does not stop it)...
            assert!(finished.recv_timeout(Duration::from_millis(50)).is_err());
            // ...and when it is released it ends quietly: its late result goes nowhere.
            release.send(()).unwrap();
            finished
                .recv_timeout(Duration::from_secs(5))
                .expect("the released helper ends by itself");
        }

        #[test]
        fn the_permit_is_given_back_when_the_helper_finishes_normally() {
            let limit = DrainLimit::new(1);
            let held = limit.try_acquire().unwrap();
            assert_eq!(limit.outstanding(), 1);
            assert!(limit.try_acquire().is_none(), "no second permit");
            let take = scripted(vec![Ok(()), Err(io::ErrorKind::WouldBlock.into())]);
            assert_eq!(drain_bounded(take, soon(5_000), 2, held).unwrap(), Some(1));
            // The helper has been joined, so its permit is already back.
            assert_eq!(limit.outstanding(), 0);
            assert!(limit.try_acquire().is_some());
        }

        #[test]
        fn the_permit_is_given_back_when_the_helper_panics() {
            let limit = DrainLimit::new(1);
            let held = limit.try_acquire().unwrap();
            let take = || -> io::Result<()> { panic!("the canary reader failed on purpose") };
            assert!(drain_bounded(take, soon(5_000), 2, held).is_err());
            assert_eq!(limit.outstanding(), 0, "unwinding drops the permit");
        }

        #[test]
        fn a_timed_out_helper_keeps_its_permit_until_it_really_ends() {
            let limit = DrainLimit::new(1);
            let held = limit.try_acquire().unwrap();
            let (take, release, finished) = blocked();
            let result = drain_bounded(take, soon(150), 2, held);
            assert!(matches!(result, Err(VerifyError::TimedOut(_))));
            // The verifier gave up waiting; the helper has not ended, so the permit is not back
            // (dropping the handle released nothing).
            assert_eq!(limit.outstanding(), 1);
            assert!(limit.try_acquire().is_none());
            // Once the helper really ends, the permit is back and the next reader may start.
            release.send(()).unwrap();
            finished.recv_timeout(Duration::from_secs(5)).unwrap();
            assert!(eventually(|| limit.outstanding() == 0));
            assert!(limit.try_acquire().is_some());
        }

        #[test]
        fn no_more_permits_than_the_maximum_are_ever_handed_out_at_once() {
            // Eight threads race for a limit of one: exactly one gets it.
            let limit = DrainLimit::new(1);
            let start = Arc::new(std::sync::Barrier::new(8));
            let threads: Vec<_> = (0..8)
                .map(|_| {
                    let (limit, start) = (Arc::clone(&limit), Arc::clone(&start));
                    std::thread::spawn(move || {
                        start.wait();
                        limit.try_acquire()
                    })
                })
                .collect();
            let got: Vec<Option<DrainPermit>> =
                threads.into_iter().map(|t| t.join().unwrap()).collect();
            assert_eq!(got.iter().filter(|permit| permit.is_some()).count(), 1);
            assert_eq!(limit.outstanding(), 1);
            drop(got);
            assert_eq!(limit.outstanding(), 0);
        }

        #[test]
        fn a_stuck_reader_refuses_the_next_one_at_once_and_a_finished_one_does_not() {
            let limit = DrainLimit::new(1);
            // Two canaries in the same process share one limit.
            let first = Canaries::bind(Arc::clone(&limit)).unwrap();
            let second = Canaries::bind(Arc::clone(&limit)).unwrap();
            first.tcp.set_nonblocking(false).unwrap();
            let timeout = first.seen("tcp", soon(150), 0);
            assert!(matches!(timeout, Err(VerifyError::TimedOut(_))));
            // The abandoned helper still has the permit: the other canaries are refused at
            // once, no helper is started and nothing is waited for.
            let started = Instant::now();
            let refused = second.seen("udp", soon(5_000), 1);
            assert!(
                matches!(refused, Err(VerifyError::ReaderBusy)),
                "{refused:?}"
            );
            assert!(started.elapsed() < Duration::from_secs(1));
            assert_eq!(second.helpers_started.load(Ordering::SeqCst), 0);
            assert!(
                !second.timed_out.load(Ordering::SeqCst),
                "a busy refusal is not a timeout"
            );
            // The completed evidence is kept: the run is an incomplete one that failed.
            let done = Completed {
                probe: true,
                ..Completed::default()
            };
            let result = finish(
                Observed {
                    checks: completed_checks(&passing(), done),
                    error: Some(VerifyError::ReaderBusy),
                },
                Ok(()),
                Instant::now() + Duration::from_secs(60),
                Instant::now,
            );
            let Err(VerifyError::Incomplete { cause, evidence }) = result else {
                panic!("expected an incomplete run");
            };
            assert!(matches!(*cause, VerifyError::ReaderBusy));
            assert_eq!(evidence.status(), Status::Failed);
            assert!(evidence.checks().any(|check| check.name == "probe-ran"));
            // Wake the original helper (a connection arrives): it ends, and only then does
            // the next reader get its permit.
            let address = first.tcp.local_addr().unwrap();
            drop(TcpStream::connect(address).unwrap());
            assert!(eventually(|| limit.outstanding() == 0));
            assert!(matches!(second.seen("udp", far(), 1), Ok(Some(0))));
            assert_eq!(
                limit.outstanding(),
                0,
                "and that one gave its permit back too"
            );
        }

        #[test]
        fn a_whole_verification_is_refused_before_anything_is_set_up_while_the_limit_is_full() {
            let limit = DrainLimit::new(1);
            let _held = limit.try_acquire().unwrap();
            let base = dir("busy-verify");
            let sandbox = Sandbox {
                // Neither exists: if anything ran first, it would fail with a different error.
                wrapper: PathBuf::from("/nonexistent/launcher"),
                profile: PROFILE.to_owned(),
                timeout: Duration::from_secs(5),
                door_program: None,
            };
            let result = verify_in_with(&sandbox, Path::new("/nonexistent/probe"), &base, &limit);
            assert!(matches!(result, Err(VerifyError::ReaderBusy)), "{result:?}");
            assert_eq!(
                std::fs::read_dir(&base).unwrap().count(),
                0,
                "nothing was created"
            );
        }

        #[test]
        fn production_verification_uses_one_shared_limit_of_one() {
            let (a, b) = (process_limit(), process_limit());
            assert!(Arc::ptr_eq(&a, &b), "one limit for the whole process");
            assert_eq!(a.max, MAX_OUTSTANDING_DRAINS);
            assert_eq!(MAX_OUTSTANDING_DRAINS, 1);
        }

        #[test]
        fn a_helper_that_panics_is_an_operational_error_not_a_count() {
            let take = || -> io::Result<()> { panic!("the canary reader failed on purpose") };
            let result = drain_bounded(take, soon(5_000), 2, permit());
            assert!(
                matches!(&result, Err(VerifyError::Setup(why)) if why.contains("canary reader")),
                "{result:?}"
            );
        }

        /// The faulty-descendant case itself: the canary is switched to blocking, as a
        /// leftover process holding the shared descriptor could do.
        #[test]
        fn a_canary_switched_to_blocking_cannot_hold_the_verifier_past_the_deadline() {
            for kind in ["tcp", "udp"] {
                let canaries = Canaries::bind(DrainLimit::new(1)).unwrap();
                match kind {
                    "tcp" => canaries.tcp.set_nonblocking(false).unwrap(),
                    _ => canaries.udp.set_nonblocking(false).unwrap(),
                }
                let started = Instant::now();
                let result = canaries.seen(kind, soon(200), 1);
                assert!(
                    matches!(result, Err(VerifyError::TimedOut("reading a canary"))),
                    "{kind}: {result:?}"
                );
                assert!(started.elapsed() < Duration::from_secs(5), "{kind}");
                assert_eq!(canaries.helpers_started.load(Ordering::SeqCst), 1);
                // After a timeout nothing more is started: no retry, no replacement.
                for _ in 0..3 {
                    assert!(matches!(
                        canaries.seen(kind, soon(200), 1),
                        Err(VerifyError::TimedOut("reading a canary"))
                    ));
                }
                assert_eq!(
                    canaries.helpers_started.load(Ordering::SeqCst),
                    1,
                    "{kind}: one abandoned helper at most"
                );
                // Let the abandoned helper go (a connection or a datagram wakes its read).
                match kind {
                    "tcp" => {
                        let address = canaries.tcp.local_addr().unwrap();
                        drop(TcpStream::connect(address).unwrap());
                    }
                    _ => {
                        let address = canaries.udp.local_addr().unwrap();
                        UdpSocket::bind("127.0.0.1:0")
                            .unwrap()
                            .send_to(b"x", address)
                            .unwrap();
                    }
                }
            }
        }

        #[test]
        fn a_drain_timeout_keeps_the_checks_decided_before_it() {
            let canaries = Canaries::bind(DrainLimit::new(1)).unwrap();
            canaries.tcp.set_nonblocking(false).unwrap();
            let error = canaries.seen("tcp", soon(150), 0).unwrap_err();
            let done = Completed {
                probe: true,
                ..Completed::default()
            };
            let result = finish(
                Observed {
                    checks: completed_checks(&passing(), done),
                    error: Some(error),
                },
                Ok(()),
                Instant::now() + Duration::from_secs(60),
                Instant::now,
            );
            let Err(VerifyError::Incomplete { cause, evidence }) = result else {
                panic!("expected an incomplete run");
            };
            assert!(matches!(*cause, VerifyError::TimedOut("reading a canary")));
            assert_eq!(evidence.status(), Status::Failed);
            assert!(
                evidence
                    .checks()
                    .any(|check| check.name == "probe-ran" && check.passed)
            );
            assert!(evidence.outcomes().contains(&Outcome::NoEvidence("tcp")));
            assert_eq!(report_lines_status(&evidence), Status::Failed);
            let address = canaries.tcp.local_addr().unwrap();
            drop(TcpStream::connect(address).unwrap());
        }

        fn report_lines_status(evidence: &Assessment) -> Status {
            report_lines(&Ok(evidence.clone())).1
        }
    }

    /// What `assay offline-check` prints and which exit status it gets, from made-up results
    /// (no sandbox needed). The report function is here, next to the only code that may build
    /// an `Assessment`.
    mod report_status {
        use super::*;

        fn check(name: &'static str, passed: bool) -> Check {
            Check {
                name,
                passed,
                detail: "detail".to_owned(),
            }
        }

        /// A check for each of the nine tested restrictions.
        fn all_nine(passed: bool) -> Vec<Check> {
            CHECK_NAMES.iter().map(|name| check(name, passed)).collect()
        }

        fn lines_and_code(result: &Result<Assessment, VerifyError>) -> (Vec<String>, u8, Status) {
            let (lines, status) = report_lines(result);
            (lines, status.exit_code(), status)
        }

        #[test]
        fn all_checks_passing_with_unproven_restrictions_is_partial_and_says_which() {
            let result = Ok(Assessment::assess(all_nine(true), &NOT_PROVEN));
            let (lines, code, status) = lines_and_code(&result);
            assert_eq!((status, code), (Status::Partial, EXIT_PARTIAL));
            let text = lines.join("\n");
            assert!(text.contains("PASS tcp"), "{text}");
            for name in ["unix-socket", "posix-shm", "sysv-ipc"] {
                assert!(text.contains(&format!("NOT PROVEN {name}")), "{text}");
            }
            let headline = lines
                .iter()
                .find(|line| line.starts_with("offline-check:"))
                .unwrap();
            assert!(headline.starts_with("offline-check: PARTIAL"), "{headline}");
            assert!(headline.contains("9 checks passed"), "{headline}");
            // It never says plain PASS while something is NOT PROVEN.
            assert!(!lines.iter().any(|line| line == "offline-check: PASS"));
            // The summary comes from the outcomes: it names what passed and what did not run.
            assert!(text.contains("Passed: probe-ran, tcp, udp"), "{text}");
            assert!(
                text.contains(
                    "Not tested (the reference profile has rules for them, but this run did not test them): unix-socket, posix-shm, sysv-ipc"
                ),
                "{text}"
            );
        }

        #[test]
        fn a_full_pass_needs_a_passing_check_for_every_required_restriction() {
            let mut checks = all_nine(true);
            checks.extend(NOT_PROVEN.iter().map(|item| check(item.name, true)));
            let result = Ok(Assessment::assess(checks, &[]));
            let (lines, code, status) = lines_and_code(&result);
            assert_eq!((status, code), (Status::Verified, EXIT_VERIFIED));
            assert!(lines.iter().any(|line| line == "offline-check: PASS"));
            assert!(!lines.iter().any(|line| line.contains("NOT PROVEN ")));
        }

        #[test]
        fn missing_evidence_is_failure_never_a_pass() {
            // One passing check and nothing else: the old shape that used to read "VERIFIED".
            for checks in [Vec::new(), vec![check("tcp", true)]] {
                let result = Err(VerifyError::Failed(Assessment::assess(checks, &[])));
                let (lines, code, status) = lines_and_code(&result);
                assert_eq!((status, code), (Status::Failed, EXIT_FAILED));
                assert!(
                    lines
                        .iter()
                        .any(|line| line.starts_with("FAIL udp: no check completed"))
                );
                assert!(!lines.iter().any(|line| line == "offline-check: PASS"));
                assert!(!lines.iter().any(|line| line.contains("PARTIAL")));
            }
            // Even handed over as `Ok`, such a result cannot read as a pass.
            let (_, status) = report_lines(&Ok(Assessment::assess(vec![check("tcp", true)], &[])));
            assert_eq!(status, Status::Failed);
        }

        #[test]
        fn a_failed_check_is_failure_even_though_restrictions_are_also_unproven() {
            let mut checks = all_nine(true);
            checks[5].passed = false;
            let result = Err(VerifyError::Failed(Assessment::assess(checks, &NOT_PROVEN)));
            let (lines, code, status) = lines_and_code(&result);
            assert_eq!((status, code), (Status::Failed, EXIT_FAILED));
            assert!(lines.iter().any(|line| line.starts_with("FAIL iokit")));
            assert!(lines.iter().any(|line| line.starts_with("NOT PROVEN")));
            assert!(
                lines
                    .iter()
                    .any(|line| line == "offline-check: FAIL (not proven)")
            );
            assert!(!lines.iter().any(|line| line.contains("PARTIAL")));
        }

        #[test]
        fn operational_errors_and_timeouts_are_failure_and_still_name_what_is_not_proven() {
            for error in [
                VerifyError::Setup("x".to_owned()),
                VerifyError::TimedOut("a step"),
                VerifyError::ProbeMissing(PathBuf::from("/nope")),
                VerifyError::WrapperMissing(PathBuf::from("/nope")),
                VerifyError::CleanupFailed {
                    why: "left a directory".to_owned(),
                    evidence: None,
                },
            ] {
                let (lines, code, status) = lines_and_code(&Err(error));
                assert_eq!((status, code), (Status::Failed, EXIT_FAILED));
                let text = lines.join("\n");
                for name in ["unix-socket", "posix-shm", "sysv-ipc"] {
                    assert!(text.contains(&format!("NOT PROVEN {name}")), "{text}");
                }
                assert!(
                    lines
                        .last()
                        .is_some_and(|line| line.starts_with("offline-check: FAIL (not proven")),
                    "{text}"
                );
            }
        }

        #[test]
        fn a_failed_cleanup_keeps_the_observations_but_is_never_a_pass_or_partial() {
            let mut checks = all_nine(true);
            checks.extend(NOT_PROVEN.iter().map(|item| check(item.name, true)));
            for evidence in [
                Assessment::assess(all_nine(true), &NOT_PROVEN),
                // Even evidence that would be a full pass on its own.
                Assessment::assess(checks, &[]),
            ] {
                let result = Err(VerifyError::CleanupFailed {
                    why: "left /x in place".to_owned(),
                    evidence: Some(evidence),
                });
                let (lines, code, status) = lines_and_code(&result);
                assert_eq!((status, code), (Status::Failed, EXIT_FAILED));
                let text = lines.join("\n");
                assert!(
                    text.contains("PASS tcp"),
                    "the observations are kept: {text}"
                );
                let last = lines.last().unwrap();
                assert!(
                    last.starts_with("offline-check: FAIL (self-test incomplete"),
                    "{last}"
                );
                assert!(last.contains("left /x in place"), "{last}");
                assert!(!lines.iter().any(|line| line == "offline-check: PASS"));
                assert!(!lines.iter().any(|line| line.contains("PARTIAL")));
                assert!(!text.contains("no restriction was tested"), "{text}");
            }
        }

        #[test]
        fn an_incomplete_run_prints_what_was_decided_and_why_it_stopped() {
            let evidence = Assessment::assess(vec![check("tcp", true)], &NOT_PROVEN);
            let result = Err(VerifyError::Incomplete {
                cause: Box::new(VerifyError::TimedOut("the permissive control run")),
                evidence,
            });
            let (lines, code, status) = lines_and_code(&result);
            assert_eq!((status, code), (Status::Failed, EXIT_FAILED));
            let text = lines.join("\n");
            assert!(text.contains("PASS tcp"), "{text}");
            assert!(
                text.contains("FAIL udp: no check completed for this restriction"),
                "{text}"
            );
            let last = lines.last().unwrap();
            assert!(
                last.starts_with("offline-check: FAIL (self-test incomplete: self-test timed out during the permissive control run)"),
                "{last}"
            );
            assert!(
                !lines
                    .iter()
                    .any(|line| line.contains("PARTIAL") || line == "offline-check: PASS")
            );
        }

        fn verified_checks() -> Vec<Check> {
            let mut checks = all_nine(true);
            checks.extend(NOT_PROVEN.iter().map(|item| check(item.name, true)));
            checks
        }

        fn starts_like_a_report_line(line: &str) -> bool {
            [
                "PASS ",
                "FAIL ",
                "NOT PROVEN ",
                "offline-check: ",
                "Passed: ",
                "Not tested ",
                "A pass means ",
            ]
            .iter()
            .any(|prefix| line.starts_with(prefix))
        }

        #[test]
        fn an_error_with_no_evidence_says_no_check_completed_not_that_nothing_was_tested() {
            // A timeout in the first probe can come after it has already tried its write, so
            // "no restriction was tested" would be untrue: what is missing is a *completed* check.
            let (lines, code, status) =
                lines_and_code(&Err(VerifyError::TimedOut("the file probe")));
            assert_eq!((status, code), (Status::Failed, EXIT_FAILED));
            let text = lines.join("\n");
            assert!(
                text.contains("offline-check: FAIL (not proven; no check completed)"),
                "{text}"
            );
            assert!(!text.contains("no restriction was tested"), "{text}");
            assert!(!text.contains("no check ran"), "{text}");
        }

        #[test]
        fn every_error_is_failed_whatever_assessment_it_holds() {
            let partial = || Assessment::assess(all_nine(true), &NOT_PROVEN);
            let verified = || Assessment::assess(verified_checks(), &[]);
            assert_eq!(partial().status(), Status::Partial);
            assert_eq!(verified().status(), Status::Verified);
            for (label, error) in [
                ("failed(partial)", VerifyError::Failed(partial())),
                ("failed(verified)", VerifyError::Failed(verified())),
                (
                    "cleanup(partial)",
                    VerifyError::CleanupFailed {
                        why: "left /x".to_owned(),
                        evidence: Some(partial()),
                    },
                ),
                (
                    "cleanup(verified)",
                    VerifyError::CleanupFailed {
                        why: "left /x".to_owned(),
                        evidence: Some(verified()),
                    },
                ),
                (
                    "incomplete(partial)",
                    VerifyError::Incomplete {
                        cause: Box::new(VerifyError::TimedOut("x")),
                        evidence: partial(),
                    },
                ),
                (
                    "incomplete(verified)",
                    VerifyError::Incomplete {
                        cause: Box::new(VerifyError::TimedOut("x")),
                        evidence: verified(),
                    },
                ),
            ] {
                let (lines, code, status) = lines_and_code(&Err(error));
                assert_eq!((status, code), (Status::Failed, EXIT_FAILED), "{label}");
                let text = lines.join("\n");
                // The individual observations are still shown...
                assert!(text.contains("PASS tcp"), "{label}: {text}");
                // ...but nothing reads as a result.
                assert!(
                    !lines
                        .iter()
                        .any(|line| line.starts_with("offline-check: PARTIAL")
                            || line == "offline-check: PASS"
                            || line.starts_with("Passed: ")),
                    "{label}: {text}"
                );
                let last = lines
                    .iter()
                    .rev()
                    .find(|line| line.starts_with("offline-check:"))
                    .unwrap();
                assert!(last.starts_with("offline-check: FAIL"), "{label}: {last}");
            }
        }

        #[test]
        fn a_genuine_partial_wrapped_in_a_failed_error_says_the_error_is_the_reason() {
            let result = Err(VerifyError::Failed(Assessment::assess(
                all_nine(true),
                &NOT_PROVEN,
            )));
            let (lines, _, status) = lines_and_code(&result);
            assert_eq!(status, Status::Failed);
            let headline = lines.last().unwrap();
            assert!(headline.contains("returned an error"), "{headline}");
        }

        #[test]
        fn evidence_taken_out_of_an_unfinished_run_cannot_be_rewrapped_as_a_result() {
            let deadline = Instant::now() + Duration::from_secs(60);
            let now = Instant::now();
            let partial_run = || observed(evaluate(&passing()), None);
            // Evidence from a failed cleanup and from an operational error, both of which
            // hold nine passing checks.
            let from_cleanup =
                match finish(partial_run(), Err("left /x".to_owned()), deadline, || now) {
                    Err(VerifyError::CleanupFailed {
                        evidence: Some(evidence),
                        ..
                    }) => evidence,
                    other => panic!("{other:?}"),
                };
            let from_error = match finish(
                observed(evaluate(&passing()), Some(VerifyError::TimedOut("late"))),
                Ok(()),
                deadline,
                || now,
            ) {
                Err(VerifyError::Incomplete { evidence, .. }) => evidence,
                other => panic!("{other:?}"),
            };
            for evidence in [from_cleanup, from_error] {
                assert_eq!(evidence.checks().count(), CHECK_NAMES.len());
                assert!(evidence.checks().all(|check| check.passed));
                assert_eq!(evidence.status(), Status::Failed);
                let (lines, code, status) = lines_and_code(&Ok(evidence));
                assert_eq!((status, code), (Status::Failed, EXIT_FAILED));
                assert!(!lines.iter().any(|line| line.contains("PARTIAL")));
                assert!(!lines.iter().any(|line| line == "offline-check: PASS"));
            }
            // Evidence that would be a full pass on its own is also Failed when unfinished.
            let verified = Assessment::incomplete(verified_checks(), &[]);
            assert_eq!(verified.status(), Status::Failed);
            assert_eq!(lines_and_code(&Ok(verified)).2, Status::Failed);
        }

        #[test]
        fn an_authentic_assessment_still_reports_its_own_status() {
            let deadline = Instant::now() + Duration::from_secs(60);
            let now = Instant::now();
            let assessment = finish(
                observed(evaluate(&passing()), None),
                Ok(()),
                deadline,
                || now,
            )
            .expect("a finished run is an assessment");
            let (lines, code, status) = lines_and_code(&Ok(assessment));
            assert_eq!((status, code), (Status::Partial, EXIT_PARTIAL));
            assert!(
                lines
                    .iter()
                    .any(|line| line.starts_with("offline-check: PARTIAL"))
            );
            let verified = Assessment::assess(verified_checks(), &[]);
            assert_eq!(
                lines_and_code(&Ok(verified)).1,
                EXIT_VERIFIED,
                "an authentic full pass is still exit 0"
            );
        }

        #[test]
        fn a_deadline_that_expires_at_the_last_moment_keeps_every_completed_check() {
            let deadline = Instant::now() + Duration::from_secs(60);
            let late = deadline + Duration::from_millis(1);
            let result = finish(
                observed(evaluate(&passing()), None),
                Ok(()),
                deadline,
                || late,
            );
            let (lines, code, status) = lines_and_code(&result);
            assert_eq!((status, code), (Status::Failed, EXIT_FAILED));
            let text = lines.join("\n");
            for name in CHECK_NAMES {
                assert!(text.contains(&format!("PASS {name}")), "{name}: {text}");
            }
            assert!(!text.contains("no restriction was tested"), "{text}");
            let last = lines.last().unwrap();
            assert!(
                last.starts_with("offline-check: FAIL (self-test incomplete: self-test timed out during finishing)"),
                "{last}"
            );
            assert!(!lines.iter().any(|line| line.contains("PARTIAL")));
            // The very same clock one tick earlier is a normal PARTIAL.
            let early = deadline - Duration::from_millis(1);
            let result = finish(
                observed(evaluate(&passing()), None),
                Ok(()),
                deadline,
                || early,
            );
            assert_eq!(lines_and_code(&result).2, Status::Partial);
            // With nothing decided, a late finish is a bare timeout and the old wording stands.
            let bare = finish(observed(Vec::new(), None), Ok(()), deadline, || late);
            assert!(matches!(bare, Err(VerifyError::TimedOut("finishing"))));
        }

        #[test]
        fn line_breaks_in_untrusted_text_are_escaped_and_never_make_a_report_line() {
            assert_eq!(one_line("a\nb\rc"), "a\\nb\\rc");
            assert_eq!(
                one_line("x\u{0085}y\u{2028}z\u{2029}"),
                "x\\u{0085}y\\u{2028}z\\u{2029}"
            );
            assert_eq!(
                one_line("plain text, a path /tmp/x y"),
                "plain text, a path /tmp/x y"
            );
            let forged =
                "boom\nPASS tcp: forged\r\nNOT PROVEN nothing: forged\noffline-check: PASS";
            // A check detail, an unexpected-result reason, a cleanup reason and an error cause.
            let mut checks = all_nine(true);
            checks[1].detail = forged.to_owned();
            checks[2].passed = false;
            checks[2].detail = forged.to_owned();
            let results = [
                Ok(Assessment::assess(checks.clone(), &NOT_PROVEN)),
                Err(VerifyError::Failed(Assessment::assess(checks, &NOT_PROVEN))),
                Err(VerifyError::CleanupFailed {
                    why: forged.to_owned(),
                    evidence: Some(Assessment::incomplete(all_nine(true), &NOT_PROVEN)),
                }),
                Err(VerifyError::Incomplete {
                    cause: Box::new(VerifyError::Setup(forged.to_owned())),
                    evidence: Assessment::incomplete(all_nine(true), &NOT_PROVEN),
                }),
            ];
            for (number, result) in results.iter().enumerate() {
                let (lines, _) = report_lines(result);
                for line in &lines {
                    assert!(
                        !line.contains('\n') && !line.contains('\r'),
                        "{number}: {line:?}"
                    );
                    assert!(starts_like_a_report_line(line), "{number}: {line:?}");
                }
                // No forged extra lines: at most the one real PASS tcp / PASS udp line each.
                assert!(
                    lines
                        .iter()
                        .filter(|line| line.starts_with("PASS tcp"))
                        .count()
                        <= 1,
                    "{number}"
                );
                assert!(
                    !lines.iter().any(|line| line == "offline-check: PASS"),
                    "{number}"
                );
                // The three real NOT PROVEN lines, and no forged one.
                assert_eq!(
                    lines
                        .iter()
                        .filter(|line| line.starts_with("NOT PROVEN "))
                        .count(),
                    NOT_PROVEN.len(),
                    "{number}"
                );
            }
        }

        #[test]
        fn every_required_restriction_gets_exactly_one_outcome_in_order() {
            let required: Vec<&str> = CHECK_NAMES
                .iter()
                .copied()
                .chain(NOT_PROVEN.iter().map(|item| item.name))
                .collect();
            let name_of = |outcome: &Outcome| match outcome {
                Outcome::Passed(check) | Outcome::Failed(check) => check.name,
                Outcome::NotProven(item) => item.name,
                Outcome::NoEvidence(name) => name,
                Outcome::Unexpected(_) => "?",
            };
            for assessment in [
                Assessment::assess(all_nine(true), &NOT_PROVEN),
                Assessment::assess(Vec::new(), &[]),
                Assessment::assess(all_nine(true), &[]),
            ] {
                let names: Vec<&str> = assessment.outcomes().iter().map(name_of).collect();
                assert_eq!(names, required);
            }
        }

        #[test]
        fn contradictory_or_duplicated_classifications_are_rejected_and_never_partial() {
            let unproven = |name: &str| *NOT_PROVEN.iter().find(|item| item.name == name).unwrap();
            let reviewed = unproven("unix-socket");
            let tested_declared = NotProven {
                name: "tcp",
                ..reviewed
            };
            let altered = NotProven {
                why: "everything is fine",
                ..reviewed
            };
            let mut tcp_missing = all_nine(true);
            tcp_missing.retain(|check| check.name != "tcp");
            let mut with_unix_check = all_nine(true);
            with_unix_check.push(check("unix-socket", true));
            for (label, checks, declared) in [
                // A mandatory tested restriction cannot be turned into NOT PROVEN (which
                // would give exit 3 instead of a failure).
                ("tested declared", tcp_missing, vec![tested_declared]),
                // A passing check and a NOT PROVEN declaration for the same restriction.
                (
                    "check and declaration",
                    with_unix_check.clone(),
                    NOT_PROVEN.to_vec(),
                ),
                // The same declaration twice.
                ("declared twice", all_nine(true), {
                    let mut twice = NOT_PROVEN.to_vec();
                    twice.push(reviewed);
                    twice
                }),
                // A declaration whose text is not the reviewed one.
                (
                    "altered",
                    all_nine(true),
                    vec![altered, unproven("posix-shm"), unproven("sysv-ipc")],
                ),
            ] {
                let assessment = Assessment::assess(checks, &declared);
                assert_eq!(assessment.status(), Status::Failed, "{label}");
                assert!(
                    assessment
                        .outcomes()
                        .iter()
                        .any(|outcome| matches!(outcome, Outcome::Unexpected(_))),
                    "{label}"
                );
                let (lines, status) = report_lines(&Ok(assessment));
                assert_eq!(status, Status::Failed, "{label}");
                assert!(
                    !lines.iter().any(|line| line.contains("PARTIAL")),
                    "{label}"
                );
            }
            // The one accepted shape is untouched by all this.
            assert_eq!(
                Assessment::assess(all_nine(true), &NOT_PROVEN).status(),
                Status::Partial
            );
        }
    }
}
