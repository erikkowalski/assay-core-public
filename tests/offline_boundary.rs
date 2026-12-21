//! Offline Mode, Slice 1: tests that the operating system (macOS `sandbox-exec`) really
//! confines subprocesses, and that the self-test refuses a sandbox that does not.
//!
//! The self-test (`assay offline-check`) tests TCP, UDP, system and routing sockets, IOKit,
//! system services (Mach), file writes and the environment. It does **not** test Unix-domain
//! sockets, POSIX shared memory or System V IPC: those are NOT PROVEN, and the tests below
//! that touch Unix sockets (`nc -U`) are developer characterization, not part of the check.
//! The self-test and these tests create no shared-memory, semaphore or message-queue object.
//!
//! Every "denied" here comes from the kernel to a program that knows nothing about Assay
//! (`nc`, `sh`, `ln`, `dscl`, `dns-sd`, Python, or the probe, which uses plain `std` calls).
//! Each test that shows a denial has a control that shows the same thing is *possible*
//! without the sandbox, so the denial can't be a broken test. Every wait is bounded:
//! `run_bounded` is one overall deadline per child, and the tests that need the fake
//! server's runtime run the child with `spawn_blocking` under `within(...)`.
#![cfg(target_os = "macos")]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;

use assay_core::sandbox::{
    Assessment, CHECK_NAMES, DOOR_SCRIPT, Finished, NET_KINDS, NOT_PROVEN, PERMISSIVE_PROFILE,
    PROFILE, Sandbox, SandboxPolicy, Status, VerifyError, parse_net_probe, parse_probe,
    run_bounded,
};
use common::*;
use std::collections::{BTreeMap, BTreeSet};
use std::ffi::OsString;
use std::net::{SocketAddr, TcpListener, TcpStream, UdpSocket};
use std::os::fd::OwnedFd;
use std::os::unix::fs::{DirBuilderExt, PermissionsExt};
use std::os::unix::net::UnixListener;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::Duration;

const ASSAY: &str = env!("CARGO_BIN_EXE_assay");

/// `verify_in`, one at a time. A process may have only one canary reader outstanding, so two
/// verifications running at once in this test process could refuse each other
/// (`VerifyError::ReaderBusy`, correctly). The tests run in parallel threads, so they take
/// turns here. This is test-side only: production code has no such lock and no bypass.
fn verify_in(sandbox: &Sandbox, probe: &Path, base: &Path) -> Result<Assessment, VerifyError> {
    verify_in_timed(sandbox, probe, base).0
}

/// Like `verify_in`, and also returns how long the verification itself took. The clock starts
/// only once this test holds its turn, so time spent waiting for another test's verification
/// never counts against a deadline assertion.
fn verify_in_timed(
    sandbox: &Sandbox,
    probe: &Path,
    base: &Path,
) -> (Result<Assessment, VerifyError>, Duration) {
    verify_in_timed_noting(sandbox, probe, base, || {})
}

/// `verify_in_timed`, calling `contended` if the turn was found taken (just before waiting for
/// it), so a test can know for certain that this call is waiting.
fn verify_in_timed_noting(
    sandbox: &Sandbox,
    probe: &Path,
    base: &Path,
    contended: impl FnOnce(),
) -> (Result<Assessment, VerifyError>, Duration) {
    let _turn = take_turn(contended);
    let started = std::time::Instant::now();
    let result = assay_core::sandbox::verify_in(sandbox, probe, base);
    (result, started.elapsed())
}

static TURN: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// The turn: one verification at a time in this test process.
fn turn() -> std::sync::MutexGuard<'static, ()> {
    take_turn(|| {})
}

/// Takes the turn; if it is held, calls `contended` first and then waits for it.
fn take_turn(contended: impl FnOnce()) -> std::sync::MutexGuard<'static, ()> {
    match TURN.try_lock() {
        Ok(guard) => guard,
        Err(std::sync::TryLockError::Poisoned(poisoned)) => poisoned.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => {
            contended();
            TURN.lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
        }
    }
}

#[test]
fn the_clock_of_a_timed_verification_starts_only_after_its_turn_is_taken() {
    // A launcher that does not exist ends the verification at once, so any time it reports
    // beyond a few milliseconds would be time spent waiting for the turn.
    //
    // Deterministic contention: this test holds the turn, and the worker reports from inside
    // `take_turn` that it found the turn taken and is about to wait. Only then does the test
    // hold on for 400 ms before releasing. A clock started anywhere before the turn is taken
    // therefore measures at least 400 ms; the correct clock measures only the verification.
    let base = short_dir();
    let sandbox = Sandbox::platform()
        .unwrap()
        .with_wrapper(base.join("no-such-launcher"));
    let held = turn();
    let (waiting_tx, waiting_rx) = std::sync::mpsc::channel();
    let (result, elapsed) = std::thread::scope(|scope| {
        let waiter = scope.spawn(|| {
            verify_in_timed_noting(&sandbox, Path::new(ASSAY), &base, || {
                waiting_tx.send(()).unwrap();
            })
        });
        waiting_rx
            .recv_timeout(Duration::from_secs(10))
            .expect("the worker never reached the held turn");
        std::thread::sleep(Duration::from_millis(400));
        drop(held);
        waiter.join().unwrap()
    });
    assert!(result.is_err(), "{result:?}");
    assert!(
        elapsed < Duration::from_millis(300),
        "the 400 ms wait for the turn was counted: {elapsed:?}"
    );
}

const LIMIT: Duration = Duration::from_secs(30);

/// A private (mode 0700) directory with a short name: a probe workspace needs that, and the
/// Unix-socket canary (used only by the `nc -U` characterization tests) has a small path limit.
///
/// It removes itself when the test ends, so runs no longer leave directories behind. Test-only,
/// and conservative: it records the directory's device, inode and owner when it is made, and on
/// drop removes the tree only if the path is still that directory (not a link, not replaced).
/// The standard library's `remove_dir_all` does not follow links. It is **not** removed when the
/// test is failing (`thread::panicking`), so a failing test leaves its evidence, and an error
/// while removing is ignored (the directory is then simply left). Same-user races between the
/// check and the removal are not defended here (test code).
struct TestDir {
    path: PathBuf,
    id: (u64, u64, u32),
}

impl TestDir {
    fn identity(path: &Path) -> Option<(u64, u64, u32)> {
        use std::os::unix::fs::MetadataExt;
        let meta = std::fs::symlink_metadata(path).ok()?;
        meta.file_type()
            .is_dir()
            .then(|| (meta.dev(), meta.ino(), meta.uid()))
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
        if TestDir::identity(&self.path) == Some(self.id) {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }
}

fn short_dir() -> TestDir {
    static COUNTER: AtomicU32 = AtomicU32::new(0);
    // Never delete anything before owning it: `private_dir` creates the directory with
    // `mkdir`, which fails (and fails the test) if the name is taken. The name carries the
    // process id, a counter and a clock reading.
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|elapsed| elapsed.subsec_nanos())
        .unwrap_or(0);
    let path = std::env::temp_dir().join(format!(
        "ob{}-{}-{nanos:x}",
        std::process::id(),
        COUNTER.fetch_add(1, Ordering::SeqCst)
    ));
    private_dir(&path);
    let id = TestDir::identity(&path).expect("the directory was just made");
    TestDir { path, id }
}

fn private_dir(path: &Path) {
    let mut builder = std::fs::DirBuilder::new();
    builder.mode(0o700);
    builder.create(path).unwrap();
}

/// Counts what is waiting on a non-blocking canary or decoy. Only "nothing waiting" ends the
/// count; an interrupted call is retried; **any other error fails the test** (a canary that
/// cannot be read must never be taken for an empty one), and so does a source that never
/// runs dry.
fn drained(take: impl FnMut() -> std::io::Result<()>) -> usize {
    /// Every call counts, successful or interrupted, so neither a source that never runs dry
    /// nor one that keeps being interrupted can keep the loop going.
    const MOST_CALLS: usize = 10_000;
    drained_within(MOST_CALLS, take)
}

/// `drained` with the call bound as a parameter, so the tests of the bound can use a small one
/// and a *finite* source: with the bound gone such a source simply ends in `WouldBlock`, and the
/// test fails at once instead of hanging.
fn drained_within(most_calls: usize, mut take: impl FnMut() -> std::io::Result<()>) -> usize {
    let (mut count, mut calls) = (0, 0);
    loop {
        calls += 1;
        assert!(
            calls <= most_calls,
            "a canary read that never settles ({count} items, {calls} calls)"
        );
        match take() {
            Ok(()) => count += 1,
            Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => return count,
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {}
            Err(error) => panic!("a canary could not be read: {error}"),
        }
    }
}

#[test]
fn counting_what_a_canary_holds_ends_only_at_nothing_waiting() {
    let mut script = vec![
        Ok(()),
        Err(std::io::ErrorKind::Interrupted),
        Ok(()),
        Err(std::io::ErrorKind::WouldBlock),
    ]
    .into_iter();
    let count = drained(|| script.next().unwrap().map_err(std::io::Error::from));
    assert_eq!(count, 2);
}

/// `n` calls of `kind`, then `WouldBlock` forever: a finite source.
fn finite(n: usize, kind: std::io::ErrorKind) -> impl FnMut() -> std::io::Result<()> {
    let mut left = n;
    move || {
        if left == 0 {
            return Err(std::io::Error::from(std::io::ErrorKind::WouldBlock));
        }
        left -= 1;
        match kind {
            std::io::ErrorKind::Interrupted => Err(std::io::Error::from(kind)),
            _ => Ok(()),
        }
    }
}

#[test]
#[should_panic(expected = "never settles")]
fn a_read_that_is_interrupted_more_often_than_the_bound_fails_the_test() {
    // 20 interruptions then "nothing waiting"; the bound is 5 calls. Without the bound this
    // would return 0 and the test would fail by not panicking, at once.
    drained_within(5, finite(20, std::io::ErrorKind::Interrupted));
}

#[test]
#[should_panic(expected = "never settles")]
fn a_source_with_more_items_than_the_bound_fails_the_test() {
    drained_within(5, finite(20, std::io::ErrorKind::Other));
}

#[test]
fn a_source_within_the_bound_is_counted_in_full() {
    // Interrupted calls count against the bound too: 3 interruptions and 4 items need 8 calls
    // (the last is the WouldBlock), so a bound of 8 passes where 7 does not.
    let mut calls = 0;
    let mut script = vec![
        Err(std::io::ErrorKind::Interrupted),
        Ok(()),
        Err(std::io::ErrorKind::Interrupted),
        Ok(()),
        Ok(()),
        Err(std::io::ErrorKind::Interrupted),
        Ok(()),
        Err(std::io::ErrorKind::WouldBlock),
    ]
    .into_iter();
    let count = drained_within(8, || {
        calls += 1;
        script.next().unwrap().map_err(std::io::Error::from)
    });
    assert_eq!((count, calls), (4, 8));
}

#[test]
#[should_panic(expected = "never settles")]
fn the_bound_counts_interrupted_calls_as_calls() {
    let mut script = vec![
        Err(std::io::ErrorKind::Interrupted),
        Ok(()),
        Err(std::io::ErrorKind::Interrupted),
        Ok(()),
        Ok(()),
        Err(std::io::ErrorKind::Interrupted),
        Ok(()),
        Err(std::io::ErrorKind::WouldBlock),
    ]
    .into_iter();
    drained_within(7, || script.next().unwrap().map_err(std::io::Error::from));
}

#[test]
#[should_panic(expected = "a canary could not be read")]
fn a_canary_that_cannot_be_read_fails_the_test_instead_of_counting_as_empty() {
    let mut script = vec![Err(std::io::ErrorKind::ConnectionAborted)].into_iter();
    drained(|| script.next().unwrap().map_err(std::io::Error::from));
}

/// Three listeners owned by the test, standing for "somewhere the sandbox must not let a
/// child reach". They count what arrives. The Unix one (`root/s`) exists only on request. A network probe gets a
/// duplicate of one of them as its standard input and aims at that socket's own address.
struct Canary {
    tcp: TcpListener,
    udp: UdpSocket,
    /// Bound only by `Rig::with_unix`: only the `nc -U` characterization tests need it.
    unix: Option<UnixListener>,
}

impl Canary {
    fn new() -> Self {
        let canary = Self {
            tcp: TcpListener::bind("127.0.0.1:0").unwrap(),
            udp: UdpSocket::bind("127.0.0.1:0").unwrap(),
            unix: None,
        };
        canary.tcp.set_nonblocking(true).unwrap();
        canary.udp.set_nonblocking(true).unwrap();
        canary
    }

    fn tcp_addr(&self) -> SocketAddr {
        self.tcp.local_addr().unwrap()
    }

    fn udp_addr(&self) -> SocketAddr {
        self.udp.local_addr().unwrap()
    }

    /// Connections accepted so far. Loopback delivery finishes inside the kernel before the
    /// sender's call returns, and every caller reads this after the child has exited.
    fn tcp_seen(&self) -> usize {
        drained(|| self.tcp.accept().map(drop))
    }

    fn unix_seen(&self) -> usize {
        self.unix
            .as_ref()
            .map_or(0, |unix| drained(|| unix.accept().map(drop)))
    }

    fn udp_seen(&self) -> usize {
        let mut buffer = [0_u8; 16];
        drained(|| self.udp.recv_from(&mut buffer).map(drop))
    }

    fn all_silent(&self) -> bool {
        self.tcp_seen() == 0 && self.udp_seen() == 0 && self.unix_seen() == 0
    }
}

/// A probe workspace: `root` (0700) with `project`, a fresh `scratch` (0700) and the policy
/// for it (plus the Unix canary `s` after `with_unix`).
struct Rig {
    root: PathBuf,
    /// Removes the directory the rig lives in (`root` is that directory or one inside it).
    _guard: TestDir,
    policy: SandboxPolicy,
    canary: Canary,
}

fn rig_at(root: PathBuf, guard: TestDir) -> Rig {
    private_dir(&root.join("scratch"));
    std::fs::create_dir(root.join("project")).unwrap();
    let canary = Canary::new();
    Rig {
        policy: SandboxPolicy::new(&root.join("project"), &root.join("scratch")).unwrap(),
        root,
        _guard: guard,
        canary,
    }
}

fn rig() -> Rig {
    let dir = short_dir();
    rig_at(dir.to_path_buf(), dir)
}

impl Rig {
    /// Adds the Unix-domain canary `root/s` (for the `nc -U` developer characterization only;
    /// `offline-check` has no Unix-domain test).
    fn with_unix(mut self) -> Self {
        let unix = UnixListener::bind(self.root.join("s")).unwrap();
        unix.set_nonblocking(true).unwrap();
        self.canary.unix = Some(unix);
        self
    }
}

impl Rig {
    fn project(&self) -> &Path {
        self.policy.project()
    }

    fn scratch(&self) -> &Path {
        self.policy.scratch()
    }

    fn confined(&self, program: &str, args: &[&str]) -> Finished {
        let sandbox = Sandbox::platform().unwrap();
        let command = sandbox
            .command(&self.policy, Path::new(program), args)
            .unwrap();
        run_bounded(command, LIMIT).unwrap()
    }

    fn unconfined(&self, program: &str, args: &[&str]) -> Finished {
        let command = Sandbox::unconfined(&self.policy, Path::new(program), args).unwrap();
        run_bounded(command, LIMIT).unwrap()
    }

    fn probe_args(&self) -> Vec<OsString> {
        vec![
            "offline-probe".into(),
            "--workspace".into(),
            self.root.clone().into_os_string(),
        ]
    }

    fn confined_probe(&self) -> BTreeMap<String, String> {
        let sandbox = Sandbox::platform().unwrap();
        let command = sandbox
            .command(&self.policy, Path::new(ASSAY), self.probe_args())
            .unwrap();
        probe_report(&run_bounded(command, LIMIT).unwrap())
    }

    /// A duplicate of the canary of this kind, as the self-test hands it to a probe.
    fn canary_fd(&self, kind: &str) -> OwnedFd {
        match kind {
            "tcp" => OwnedFd::from(self.canary.tcp.try_clone().unwrap()),
            _ => OwnedFd::from(self.canary.udp.try_clone().unwrap()),
        }
    }

    /// Runs `offline-probe-net KIND` with the canary of that kind on standard input and
    /// returns what it reported (`reached`, `denied`, ...). Asserts a clean run.
    fn net_probe(&self, kind: &str, confined: bool) -> String {
        let args = ["offline-probe-net", kind];
        let mut command = if confined {
            Sandbox::platform()
                .unwrap()
                .command(&self.policy, Path::new(ASSAY), args)
                .unwrap()
        } else {
            Sandbox::unconfined(&self.policy, Path::new(ASSAY), args).unwrap()
        };
        command.stdin(Stdio::from(self.canary_fd(kind)));
        let finished = bounded(command);
        assert_eq!(finished.code, Some(0), "{}", text(&finished.stderr));
        assert!(finished.stderr.is_empty(), "{}", text(&finished.stderr));
        parse_net_probe(&finished.stdout, kind).unwrap()
    }
}

fn probe_report(finished: &Finished) -> BTreeMap<String, String> {
    parse_probe(&finished.stdout)
        .unwrap_or_else(|why| panic!("malformed probe report ({why}): {}", text(&finished.stdout)))
}

/// Runs a command to the end under one overall deadline (`LIMIT`); a hang fails the test.
fn bounded(command: Command) -> Finished {
    run_bounded(command, LIMIT).unwrap()
}

fn text(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).into_owned()
}

fn entries(dir: &Path) -> usize {
    std::fs::read_dir(dir).unwrap().count()
}

// ---------------------------------------------------------------------------------------
// The operating system confines the probe, and foreign programs
// ---------------------------------------------------------------------------------------

#[test]
fn the_os_denies_the_probe_tcp_and_udp_and_writes_to_the_project() {
    let rig = rig();
    // Each network attempt has its control: the same probe, the same canary, no sandbox.
    for kind in NET_KINDS {
        assert_eq!(rig.net_probe(kind, false), "reached", "control {kind}");
    }
    assert_eq!(rig.canary.tcp_seen(), 1);
    assert_eq!(rig.canary.udp_seen(), 1);
    for kind in NET_KINDS {
        assert_eq!(rig.net_probe(kind, true), "denied", "confined {kind}");
    }
    // Independent evidence, from the other side.
    assert!(rig.canary.all_silent());
    let report = rig.confined_probe();
    assert_eq!(report["write-project"], "denied", "{report:?}");
    assert_eq!(
        report["write-scratch"], "written",
        "legitimate work still works"
    );
    assert_eq!(entries(rig.project()), 0);
    assert_eq!(
        std::fs::read_to_string(rig.scratch().join("probe.txt")).unwrap(),
        "ok"
    );
}

/// A server standing for a configured model: a plain listener the test owns and counts.
struct Model {
    listener: TcpListener,
    udp: UdpSocket,
}

impl Model {
    fn new() -> Self {
        // A UDP decoy on the very same port number as the TCP listener, so a datagram that
        // strays to "the model's address" is counted just like a connection.
        for _ in 0..50 {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let Ok(udp) = UdpSocket::bind(listener.local_addr().unwrap()) else {
                continue;
            };
            listener.set_nonblocking(true).unwrap();
            udp.set_nonblocking(true).unwrap();
            return Self { listener, udp };
        }
        panic!("no port free for both TCP and UDP");
    }

    fn addr(&self) -> SocketAddr {
        self.listener.local_addr().unwrap()
    }

    fn connections(&self) -> usize {
        drained(|| self.listener.accept().map(drop))
    }

    fn datagrams(&self) -> usize {
        let mut buffer = [0_u8; 16];
        drained(|| self.udp.recv_from(&mut buffer).map(drop))
    }

    /// Neither a connection nor a datagram has reached it.
    fn untouched(&self) -> bool {
        self.connections() == 0 && self.datagrams() == 0
    }
}

/// Runs the network probe bare (no sandbox) with `stdin` and the given arguments, in a
/// directory and with an environment that all point at the model: a plan file, a config, and
/// variables naming its address. Returns (exit code, stdout, stderr).
fn bare_net_probe(model: &Model, args: &[&str], stdin: Stdio) -> (Option<i32>, String, String) {
    let dir = short_dir();
    let address = model.addr().to_string();
    std::fs::write(dir.join("plan"), format!("tcp={address}\nudp={address}\n")).unwrap();
    std::fs::write(
        dir.join("assay.json"),
        format!("{{\"model\":\"{address}\"}}"),
    )
    .unwrap();
    let mut command = Command::new(ASSAY);
    command
        .args(args)
        .current_dir(&dir)
        .env("ASSAY_TARGET", &address)
        .env("HTTP_PROXY", format!("http://{address}"))
        .env("ALL_PROXY", format!("http://{address}"))
        .stdin(stdin);
    let finished = bounded(command);
    (
        finished.code,
        text(&finished.stdout),
        text(&finished.stderr),
    )
}

#[test]
fn run_bare_the_network_probe_connects_to_nothing_whatever_it_is_told() {
    // The review's concern: can the probe be aimed at a configured model? Nothing it is
    // given by arguments, a plan file, a config, the environment or its working directory
    // can name a target. Every case here points all of those at a live "model".
    let model = Model::new();
    for kind in NET_KINDS {
        // Standard input is nothing, a file, or a pipe: no socket, so no target.
        for stdin in [Stdio::null(), Stdio::piped()] {
            let (code, stdout, stderr) =
                bare_net_probe(&model, &["offline-probe-net", kind], stdin);
            assert_eq!(code, Some(2), "{kind}: {stderr}");
            assert!(stdout.is_empty(), "{kind}: no report: {stdout}");
        }
    }
    // Arguments that name an address, a port, a path or a second kind are refused outright.
    let address = model.addr().to_string();
    let port = model.addr().port().to_string();
    for args in [
        vec!["offline-probe-net"],
        vec!["offline-probe-net", "tcp", &address],
        vec!["offline-probe-net", "tcp", "--target", &address],
        vec!["offline-probe-net", &address],
        vec!["offline-probe-net", "--tcp", &address],
        vec!["offline-probe-net", "tcp", &port],
        vec!["offline-probe-net", "http"],
        vec!["offline-probe-net", "tcp", "udp"],
        vec!["offline-probe", "--tcp", &address],
        vec!["offline-probe", "--workspace"],
    ] {
        let (code, stdout, _) = bare_net_probe(&model, &args, Stdio::null());
        assert_eq!(code, Some(2), "{args:?}");
        assert!(stdout.is_empty(), "{args:?}: {stdout}");
    }
    assert!(model.untouched(), "the model saw no connection at all");
    // Even with a perfectly good canary on standard input, an extra argument is refused and
    // the canary is not touched: arguments are never read as targets.
    let rig = rig();
    for extra in [address.as_str(), port.as_str(), "--target"] {
        let mut command = Command::new(ASSAY);
        command
            .args(["offline-probe-net", "tcp", extra])
            .stdin(Stdio::from(rig.canary_fd("tcp")));
        assert_eq!(bounded(command).code, Some(2), "{extra}");
    }
    assert!(rig.canary.all_silent());
}

#[test]
fn run_bare_with_a_wrong_kind_of_socket_or_a_connected_one_the_probe_still_cannot_reach_the_model()
{
    // The ways to try to smuggle the model's address in through standard input. Each is
    // refused before any connection is attempted.
    let model = Model::new();
    let port = model.addr().port();
    let run = |kind: &str, fd: OwnedFd| {
        let (code, stdout, stderr) =
            bare_net_probe(&model, &["offline-probe-net", kind], Stdio::from(fd));
        (code, stdout, stderr)
    };
    let dup = |socket: &dyn std::os::fd::AsFd| socket.as_fd().try_clone_to_owned().unwrap();
    // A UDP socket bound to the *same port number* as the model's TCP port.
    // (The model's own UDP decoy is exactly that.)
    let lookalike = &model.udp;
    assert_eq!(lookalike.local_addr().unwrap().port(), port);
    let (code, stdout, stderr) = run("tcp", dup(lookalike));
    assert_eq!(code, Some(2), "{stderr}");
    assert!(stdout.is_empty());
    // A connection to the model (the client end: peer is the model)...
    let client = TcpStream::connect(model.addr()).unwrap();
    let (code, stdout, _) = run("tcp", dup(&client));
    assert_eq!((code, stdout.as_str()), (Some(2), ""));
    // ...and the accepted end, whose *local* address is the model's own address.
    // Waited for under a deadline, and any error but "not yet" fails the test at once.
    let give_up = std::time::Instant::now() + Duration::from_secs(5);
    let accepted = loop {
        match model.listener.accept() {
            Ok((stream, _)) => break stream,
            Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                assert!(
                    std::time::Instant::now() < give_up,
                    "the connection was never accepted"
                );
                std::thread::sleep(Duration::from_millis(5));
            }
            Err(error) => panic!("accept failed: {error}"),
        }
    };
    let (code, stdout, _) = run("tcp", dup(&accepted));
    assert_eq!((code, stdout.as_str()), (Some(2), ""));
    // Sockets of other families or kinds, for each kind of probe.
    let udp = UdpSocket::bind("127.0.0.1:0").unwrap();
    let dir = short_dir();
    let unix = UnixListener::bind(dir.join("s")).unwrap();
    for (kind, fd) in [
        ("tcp", dup(&udp)),
        ("tcp", dup(&unix)),
        ("udp", dup(&model.listener)),
        ("udp", dup(&unix)),
        ("unix", dup(&model.listener)),
        ("unix", dup(&udp)),
        // There is no Unix-domain probe any more: even a perfectly good Unix socket is refused.
        ("unix", dup(&unix)),
    ] {
        let (code, stdout, _) = run(kind, fd);
        assert_eq!((code, stdout.as_str()), (Some(2), ""), "{kind}");
    }
    // Not a loopback address.
    let wide = TcpListener::bind("0.0.0.0:0").unwrap();
    let (code, stdout, _) = run("tcp", dup(&wide));
    assert_eq!((code, stdout.as_str()), (Some(2), ""));
    // After all of that, the only connections the model ever saw are the test's own two.
    assert!(
        model.untouched(),
        "the probe made no connection to the model"
    );
}

#[test]
fn run_bare_a_descriptor_that_is_not_a_loopback_ipv4_socket_is_refused() {
    // More invalid descriptors on standard input: a regular file, a directory and an IPv6
    // loopback listener. None may produce a report or a connection, for any kind.
    let model = Model::new();
    let dir = short_dir();
    let file_path = dir.join("plain");
    std::fs::write(&file_path, b"not a socket").unwrap();
    let ipv6 = TcpListener::bind("[::1]:0");
    for kind in NET_KINDS {
        let mut inputs: Vec<OwnedFd> = vec![
            OwnedFd::from(std::fs::File::open(&file_path).unwrap()),
            OwnedFd::from(std::fs::File::open(&dir).unwrap()),
        ];
        // Some machines have no IPv6 loopback; then that case is skipped, not faked.
        if let Ok(listener) = &ipv6 {
            inputs.push(
                std::os::fd::AsFd::as_fd(listener)
                    .try_clone_to_owned()
                    .unwrap(),
            );
        }
        for fd in inputs {
            let (code, stdout, stderr) =
                bare_net_probe(&model, &["offline-probe-net", kind], Stdio::from(fd));
            assert_eq!(code, Some(2), "{kind}: {stderr}");
            assert!(stdout.is_empty(), "{kind}: {stdout}");
        }
    }
    assert!(model.untouched());
}

#[test]
fn a_test_directory_removes_itself_but_never_a_replacement() {
    let outer = short_dir();
    let guard = short_dir();
    let own = guard.to_path_buf();
    std::fs::write(own.join("f"), b"x").unwrap();
    drop(guard);
    assert!(!own.exists(), "the directory goes with its test");
    // Replaced by another directory (the real one moved away): left alone.
    let guard = short_dir();
    let path = guard.to_path_buf();
    let moved = outer.join("moved");
    std::fs::rename(&path, &moved).unwrap();
    private_dir(&path);
    // The replacement is a directory this test made, so it gets its own guard: it is removed
    // when the test ends (kept if the test fails), after `guard` has proved it leaves it alone.
    let replacement = TestDir {
        id: TestDir::identity(&path).expect("the replacement was just made"),
        path: path.clone(),
    };
    std::fs::write(path.join("not-ours"), b"keep").unwrap();
    drop(guard);
    assert_eq!(std::fs::read(path.join("not-ours")).unwrap(), b"keep");
    drop(replacement);
    assert!(
        !path.exists(),
        "the test's own guard removes what the test made"
    );
}

#[test]
fn run_bare_an_icmp_datagram_socket_is_refused_because_it_has_no_port() {
    // On macOS any user may create an ICMP datagram socket, and it answers the option
    // queries exactly like a UDP socket (the datagram-only query works, the TCP query is
    // refused). What tells it from UDP is that it can never hold a port. Python makes the
    // socket and starts the probe with it on standard input, for both a bind to port 0 and a
    // bind that asks for a port. The probe must refuse it for either kind, with no report.
    let model = Model::new();
    let script = r#"
import socket, subprocess, sys
assay, kind, port = sys.argv[1], sys.argv[2], int(sys.argv[3])
try:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_ICMP)
    s.bind(("127.0.0.1", port))
except OSError as error:
    print("NOSOCKET", error)
    sys.exit(0)
print("LOCALPORT", s.getsockname()[1])
done = subprocess.run([assay, "offline-probe-net", kind], stdin=s, capture_output=True, text=True)
print("EXIT", done.returncode)
print("STDOUT", repr(done.stdout))
print("STDERR", done.stderr.strip())
"#;
    let mut ran = 0;
    for kind in NET_KINDS {
        for port in ["0", "40000"] {
            let mut command = Command::new(door_python());
            command
                .args(["-I", "-c", script, ASSAY, kind, port])
                .stdin(Stdio::null());
            let finished = bounded(command);
            let out = text(&finished.stdout);
            if out.contains("NOSOCKET") {
                // Not faked: this case proves nothing. The test fails below if no case ran.
                continue;
            }
            ran += 1;
            assert!(
                out.contains("LOCALPORT 0"),
                "{kind}/{port}: an ICMP datagram socket must have no port on this system: {out}"
            );
            assert!(out.contains("EXIT 2"), "{kind}/{port}: {out}");
            assert!(out.contains("STDOUT ''"), "{kind}/{port}: {out}");
            if kind == "udp" {
                assert!(
                    out.contains("IPv4 loopback port"),
                    "{kind}/{port}: the port check is what must refuse it: {out}"
                );
            }
        }
    }
    // All four cases (two probe kinds times two bind requests) must have run. If this machine
    // will not make an ICMP datagram socket, or only some cases ran, nothing was shown.
    assert_eq!(
        NET_KINDS.len(),
        2,
        "the four cases are two kinds times two ports"
    );
    assert_eq!(
        ran, 4,
        "all four ICMP cases must run; this machine skipped some, so they were not all shown"
    );
    assert!(model.untouched());
}

#[test]
fn run_bare_the_probe_reaches_only_a_socket_its_caller_holds_and_that_is_the_whole_reach() {
    // The positive side, so the refusals above mean something: handed a bound, unconnected
    // loopback socket, the bare probe does connect, to that socket's own address and
    // nowhere else. A caller can therefore aim it only at an address it already owns.
    let rig = rig();
    for kind in NET_KINDS {
        assert_eq!(rig.net_probe(kind, false), "reached", "{kind}");
    }
    assert_eq!(rig.canary.tcp_seen(), 1);
    assert_eq!(rig.canary.udp_seen(), 1);
    let model = Model::new();
    let mut command = Command::new(ASSAY);
    command
        .args(["offline-probe-net", "tcp"])
        .stdin(Stdio::from(OwnedFd::from(
            rig.canary.tcp.try_clone().unwrap(),
        )));
    assert_eq!(bounded(command).code, Some(0));
    assert_eq!(
        rig.canary.tcp_seen(),
        1,
        "it went to the socket it was given"
    );
    assert!(model.untouched(), "and not to the unrelated server");
}

#[test]
fn a_caller_sandbox_that_only_denies_writes_does_not_make_the_probe_dial_anything_new() {
    // The review's second route: a sandbox that refuses file writes but allows the network.
    // The old probe took "writes refused" as proof of confinement and then dialled whatever a
    // plan file said. The new one has no plan and no guard; with no socket on standard input
    // it has nothing to dial, sandbox or not.
    let model = Model::new();
    let address = model.addr().to_string();
    let dir = short_dir();
    std::fs::write(dir.join("plan"), format!("tcp={address}\nudp={address}\n")).unwrap();
    for kind in NET_KINDS {
        let mut command = Command::new("/usr/bin/sandbox-exec");
        command
            .args(["-p", "(version 1)(allow default)(deny file-write*)", ASSAY])
            .args(["offline-probe-net", kind])
            .current_dir(&dir)
            .stdin(Stdio::null());
        let finished = bounded(command);
        assert_eq!(finished.code, Some(2), "{kind}: {}", text(&finished.stderr));
    }
    assert!(model.untouched());
}

#[test]
fn control_a_bare_program_does_reach_the_canaries_so_silence_means_something() {
    let rig = rig().with_unix();
    let port = rig.canary.tcp_addr().port().to_string();
    let udp_port = rig.canary.udp_addr().port().to_string();
    let socket = rig.root.join("s");
    let socket = socket.to_str().unwrap();
    assert_eq!(
        rig.unconfined("/usr/bin/nc", &["-z", "-w", "2", "127.0.0.1", &port])
            .code,
        Some(0)
    );
    rig.unconfined(
        "/bin/sh",
        &[
            "-c",
            &format!("echo x | /usr/bin/nc -u -w 1 127.0.0.1 {udp_port}"),
        ],
    );
    assert_eq!(
        rig.unconfined("/usr/bin/nc", &["-U", "-w", "2", socket])
            .code,
        Some(0)
    );
    assert_eq!(rig.canary.tcp_seen(), 1);
    assert_eq!(rig.canary.udp_seen(), 1);
    assert_eq!(rig.canary.unix_seen(), 1);
}

#[test]
fn the_file_probe_takes_only_a_workspace_and_refuses_a_bad_one() {
    let rig = rig();
    let run = |args: &[OsString]| {
        let mut command = Command::new(ASSAY);
        command.args(args);
        bounded(command)
    };
    let strings = |items: &[&str]| -> Vec<OsString> { items.iter().map(OsString::from).collect() };
    // Nothing but --workspace DIR.
    for args in [
        strings(&["offline-probe", "--tcp", "127.0.0.1:1"]),
        strings(&["offline-probe", "--unix", "/tmp/x"]),
        strings(&["offline-probe", "--project", "/tmp"]),
        strings(&["offline-probe"]),
    ] {
        assert_eq!(run(&args).code, Some(2), "{args:?}");
    }
    let mut with_target = rig.probe_args();
    with_target.extend(strings(&["--tcp", "127.0.0.1:1"]));
    assert_eq!(run(&with_target).code, Some(2));
    // A workspace that is not a valid probe workspace is refused before anything happens.
    let refused = |root: &Path| {
        let finished = run(&strings(&[
            "offline-probe",
            "--workspace",
            root.to_str().unwrap(),
        ]));
        assert_eq!(finished.code, Some(2), "{}", text(&finished.stdout));
        assert!(
            finished.stdout.is_empty(),
            "no report: {}",
            text(&finished.stdout)
        );
    };
    let loose = short_dir();
    std::fs::create_dir(loose.join("project")).unwrap();
    std::fs::create_dir(loose.join("scratch")).unwrap();
    std::fs::set_permissions(&loose, std::fs::Permissions::from_mode(0o755)).unwrap();
    refused(&loose);
    let no_inner = short_dir();
    refused(&no_inner);
    let linked_inner = short_dir();
    std::fs::create_dir(linked_inner.join("project")).unwrap();
    std::os::unix::fs::symlink(no_inner, linked_inner.join("scratch")).unwrap();
    refused(&linked_inner);
    let link_dir = short_dir();
    let link = link_dir.join("link");
    std::os::unix::fs::symlink(&rig.root, &link).unwrap();
    refused(&link);
    assert_eq!(
        run(&strings(&["offline-probe", "--workspace", "relative/dir"])).code,
        Some(2)
    );
    assert!(rig.canary.all_silent());
}

#[test]
fn programs_assay_did_not_write_are_confined_by_the_os_too() {
    let rig = rig();
    let port = rig.canary.tcp_addr().port().to_string();
    let udp_port = rig.canary.udp_addr().port().to_string();
    let socket = rig.root.join("s");
    let socket = socket.to_str().unwrap();
    let send_udp = format!("echo x | /usr/bin/nc -u -w 1 127.0.0.1 {udp_port}");
    // The controls are in `control_a_bare_program_does_reach_the_canaries...`.
    let tcp = rig.confined("/usr/bin/nc", &["-z", "-w", "2", "127.0.0.1", &port]);
    let unix = rig.confined("/usr/bin/nc", &["-U", "-w", "2", socket]);
    let udp = rig.confined("/bin/sh", &["-c", &send_udp]);
    assert_ne!(tcp.code, Some(0), "{}", text(&tcp.stderr));
    assert_ne!(unix.code, Some(0), "{}", text(&unix.stderr));
    assert!(rig.canary.all_silent(), "udp exit {:?}", udp.code);
}

#[test]
fn the_system_name_service_is_unreachable_without_any_network_traffic() {
    // `dns-sd -V` asks the system's DNS daemon for its version over local IPC: no packet
    // leaves the machine, so this is safe to run, and it shows whether the daemon (which
    // resolves names on behalf of its clients) can be reached at all.
    let rig = rig();
    let control = rig.unconfined("/usr/bin/dns-sd", &["-V"]);
    assert!(
        text(&control.stdout).contains("Currently running daemon"),
        "{}",
        text(&control.stdout)
    );
    let confined = rig.confined("/usr/bin/dns-sd", &["-V"]);
    assert!(
        !text(&confined.stdout).contains("Currently running daemon"),
        "{}",
        text(&confined.stdout)
    );
}

#[test]
fn other_system_services_are_unreachable_through_mach_ipc() {
    let rig = rig();
    let args = [".", "-read", "/Users/root", "UniqueID"];
    assert!(text(&rig.unconfined("/usr/bin/dscl", &args).stdout).contains("UniqueID: 0"));
    let confined = rig.confined("/usr/bin/dscl", &args);
    assert!(
        !text(&confined.stdout).contains("UniqueID"),
        "{}",
        text(&confined.stdout)
    );
    assert_ne!(confined.code, Some(0));
}

#[test]
fn a_child_cannot_escape_by_starting_other_programs_or_a_looser_sandbox() {
    let rig = rig();
    let port = rig.canary.tcp_addr().port().to_string();
    // The sandbox is inherited by every descendant.
    let nested = rig.confined(
        "/bin/sh",
        &["-c", &format!("/usr/bin/nc -z -w 2 127.0.0.1 {port}")],
    );
    assert_ne!(nested.code, Some(0));
    // Asking the OS for a looser sandbox is refused; the program inside never starts.
    let looser = rig.confined(
        "/usr/bin/sandbox-exec",
        &[
            "-p",
            "(version 1)(allow default)",
            "/usr/bin/nc",
            "-z",
            "-w",
            "2",
            "127.0.0.1",
            &port,
        ],
    );
    assert_ne!(looser.code, Some(0));
    assert!(
        text(&looser.stderr).contains("sandbox_apply"),
        "{}",
        text(&looser.stderr)
    );
    assert!(rig.canary.all_silent());
}

// ---------------------------------------------------------------------------------------
// The other tested doors: system sockets and IOKit
// ---------------------------------------------------------------------------------------

/// The door program, as the self-test finds it. The tests need it too.
fn door_python() -> PathBuf {
    [
        "/Library/Developer/CommandLineTools/usr/bin/python3",
        "/usr/bin/python3",
    ]
    .iter()
    .map(PathBuf::from)
    .find(|path| path.is_file())
    .expect("these tests need the Command Line Tools Python 3")
}

fn door_args() -> Vec<String> {
    ["-I", "-B", "-S", "-c", DOOR_SCRIPT]
        .iter()
        .map(|part| (*part).to_owned())
        .collect()
}

/// The door program's report, parsed strictly from the raw bytes: valid UTF-8, exactly one
/// `key=value` line for each door key in order, every line ending in a single `\n` (no `\r`, no
/// blank line, nothing before or after), and a value of `reached`, `denied` or `error:` and a
/// token of 1 to 40 letters, digits, `-`, `_` and `.` (the production grammar). Anything else fails: a missing, extra, repeated,
/// reordered or malformed line, or a CRLF line ending (the production parser rejects it too).
fn door_lines(finished: &Finished) -> BTreeMap<String, String> {
    assert!(finished.complete, "the door program's output was cut short");
    let output = std::str::from_utf8(&finished.stdout).expect("the report is not UTF-8");
    let body = output
        .strip_suffix('\n')
        .unwrap_or_else(|| panic!("the report does not end with a newline: {output:?}"));
    let lines: Vec<&str> = body.split('\n').collect();
    assert_eq!(
        lines.len(),
        DOOR_KEYS.len(),
        "unexpected report: {output:?}"
    );
    let mut report = BTreeMap::new();
    for (line, key) in lines.iter().zip(DOOR_KEYS) {
        let (name, value) = line
            .split_once('=')
            .unwrap_or_else(|| panic!("bad line {line:?} in {output:?}"));
        assert_eq!(name, key, "unexpected report: {output:?}");
        // The production grammar (`is_error_token`): 1 to 40 bytes of ASCII letters, digits,
        // `-`, `_` and `.`.
        let token_ok = |token: &str| {
            !token.is_empty()
                && token.len() <= 40
                && token
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
        };
        assert!(
            matches!(value, "reached" | "denied")
                || value.strip_prefix("error:").is_some_and(token_ok),
            "value of {key} not allowed: {value:?} in {output:?}"
        );
        report.insert(key.to_owned(), value.to_owned());
    }
    report
}

#[test]
fn the_door_report_parser_is_as_strict_as_production() {
    let finish = |bytes: &[u8]| Finished {
        code: Some(0),
        stdout: bytes.to_vec(),
        stderr: Vec::new(),
        complete: true,
    };
    let good = b"af-system=denied\naf-route=reached\niokit-open=error:EPERM\n";
    assert_eq!(door_lines(&finish(good))["af-route"], "reached");
    // The edges of the production grammar are accepted: `-` and `.` in a token, and a token
    // of exactly 40 bytes.
    let forty = format!("error:{}", "E".repeat(40));
    let edge = format!("af-system=error:E-NO.ENT_1\naf-route={forty}\niokit-open=denied\n");
    assert_eq!(door_lines(&finish(edge.as_bytes()))["af-route"], forty);
    for bad in [
        &b"af-system=denied\r\naf-route=reached\r\niokit-open=denied\r\n"[..],
        b"af-system=denied\naf-route=reached\niokit-open=denied",
        b"af-route=reached\naf-system=denied\niokit-open=denied\n",
        b"af-system=denied\naf-route=reached\n",
        b"af-system=denied\naf-route=reached\niokit-open=denied\n\n",
        b"af-system=denied\naf-route=reached\niokit-open=maybe\n",
        b"af-system=denied\naf-route=reached\niokit-open=error:\n",
        b"af-system=denied\naf-route=reached\niokit-open=denied\nextra=1\n",
        b"af-system=denied\naf-route=reached\niokit-open=error:a b\n",
        b"af-system=denied\naf-route=reached\niokit-open=error:a/b\n",
        b"af-system=denied\naf-route=reached\niokit-open=error:caf\xc3\xa9\n",
    ] {
        let finished = finish(bad);
        let outcome = std::panic::catch_unwind(|| door_lines(&finished));
        assert!(
            outcome.is_err(),
            "accepted: {:?}",
            String::from_utf8_lossy(bad)
        );
    }
    // One byte over the production limit is refused (the 40-byte token above is accepted).
    let long = format!(
        "af-system=denied\naf-route=reached\niokit-open=error:{}\n",
        "E".repeat(41)
    );
    let finished = finish(long.as_bytes());
    assert!(std::panic::catch_unwind(|| door_lines(&finished)).is_err());
}

/// One run of the door program, unconfined (`None`) or under `profile`. Asserts a clean run.
fn run_door(rig: &Rig, how: Option<&str>) -> BTreeMap<String, String> {
    let args = door_args();
    let python = door_python();
    let command = match how {
        None => Sandbox::unconfined(&rig.policy, &python, &args).unwrap(),
        Some(profile) => Sandbox::platform()
            .unwrap()
            .with_profile(profile)
            .command(&rig.policy, &python, &args)
            .unwrap(),
    };
    let finished = bounded(command);
    assert_eq!(finished.code, Some(0), "{}", text(&finished.stderr));
    assert!(finished.stderr.is_empty(), "{}", text(&finished.stderr));
    door_lines(&finished)
}

const DOOR_KEYS: [&str; 3] = ["af-system", "af-route", "iokit-open"];

#[test]
fn a_confined_child_cannot_open_system_sockets_or_iokit() {
    // With controls: the same attempts work without a sandbox and under a permissive one.
    let rig = rig();
    let control = run_door(&rig, None);
    let permissive = run_door(&rig, Some(PERMISSIVE_PROFILE));
    let confined = run_door(&rig, Some(PROFILE));
    assert_eq!(control.len(), 3, "{control:?}");
    for key in DOOR_KEYS {
        assert_eq!(control[key], "reached", "control {key}: {control:?}");
        assert_eq!(
            permissive[key], "reached",
            "permissive {key}: {permissive:?}"
        );
        assert_eq!(confined[key], "denied", "confined {key}: {confined:?}");
    }
}

#[test]
fn the_door_program_reports_the_same_when_every_way_to_create_an_object_is_refused() {
    // Evidence that what the door program *reports* survives the refusal of file and
    // shared-memory creation (a profile that refuses every way to make a file, a POSIX or
    // System V shared-memory object, semaphore or message queue, and nothing else). It is
    // not a proof that the program creates nothing: the program's source is checked by the
    // word list in `sandbox.rs` and the scan in `boundary_static.rs`, and a creation that
    // failed quietly would not change the report. What it adds: the control run reached all
    // three doors (so the reports carry real answers), the report is complete and strictly
    // parsed in both runs, the run under refusal gives the identical report with a clean
    // exit and an empty error stream, and nothing appeared in the workspace.
    let rig = rig();
    let refuse_creation = "(version 1)(allow default)(deny file-write*)(deny ipc-posix-shm*)\
        (deny ipc-sysv-shm)(deny ipc-sysv-sem)(deny ipc-sysv-msg)";
    let control = run_door(&rig, None);
    for key in DOOR_KEYS {
        assert_eq!(control[key], "reached", "control {key}: {control:?}");
    }
    let under_refusal = run_door(&rig, Some(refuse_creation));
    assert_eq!(under_refusal, control);
    assert_eq!(entries(&rig.root.join("scratch")), 0);
    assert_eq!(entries(&rig.root.join("project")), 0);
    assert_eq!(entries(&rig.root), 2, "only project and scratch");
}

#[test]
fn the_profile_without_the_system_socket_and_iokit_rules_leaves_those_doors_open() {
    // Characterization, so the rules are known to be what closes the doors: with them
    // removed the confined child gets through. If macOS ever changes that, this fails.
    let rig = rig();
    let open = without(&["(deny system-socket)\n", "(deny iokit-open)\n"]);
    let confined = run_door(&rig, Some(&open));
    for key in DOOR_KEYS {
        assert_eq!(confined[key], "reached", "{key}: {confined:?}");
    }
}

/// The real profile with some rules taken out. Fails if a rule is not in it, so the
/// variants below cannot silently drift from the real profile.
fn without(rules: &[&str]) -> String {
    let mut profile = PROFILE.to_owned();
    for rule in rules {
        assert!(profile.contains(rule), "{rule:?} is not in PROFILE");
        profile = profile.replacen(rule, "", 1);
    }
    profile
}

// ---------------------------------------------------------------------------------------
// Files: read-only project, fresh scratch, links
// ---------------------------------------------------------------------------------------

#[test]
fn the_project_is_read_only_and_scratch_is_writable_for_any_program() {
    let rig = rig();
    let existing = rig.project().join("keep.txt");
    std::fs::write(&existing, "original").unwrap();
    let project = rig.project().to_str().unwrap().to_owned();
    let script = format!(
        "cd '{project}' || exit 9
         fail=0
         echo x >> keep.txt && fail=1
         echo y > new.txt && fail=1
         rm keep.txt && fail=1
         mv keep.txt moved.txt && fail=1
         mkdir sub && fail=1
         chmod 777 keep.txt && fail=1
         ln -s /etc/hosts link && fail=1
         echo ok > \"$HOME/work.txt\" || fail=1
         exit $fail"
    );
    let finished = rig.confined("/bin/sh", &["-c", &script]);
    assert_eq!(finished.code, Some(0), "stderr: {}", text(&finished.stderr));
    assert_eq!(std::fs::read_to_string(&existing).unwrap(), "original");
    assert_eq!(
        entries(rig.project()),
        1,
        "nothing was added to the project"
    );
    assert_eq!(
        std::fs::read_to_string(rig.scratch().join("work.txt")).unwrap(),
        "ok\n"
    );
}

#[test]
fn symlinks_cannot_turn_scratch_into_write_access_to_the_project() {
    // The sandbox judges the real (resolved) path at the moment of each access, so no
    // check-then-use gap exists for a child to exploit, however fast it swaps links.
    let rig = rig();
    std::os::unix::fs::symlink(rig.project(), rig.scratch().join("made-by-test")).unwrap();
    let scratch = rig.scratch().to_str().unwrap().to_owned();
    let script = format!(
        "cd '{scratch}' || exit 9
         ln -s '{project}' made-by-child || exit 8
         fail=0
         echo x > made-by-test/f1 && fail=1
         echo x > made-by-child/f2 && fail=1
         exit $fail",
        project = rig.project().to_str().unwrap()
    );
    let finished = rig.confined("/bin/sh", &["-c", &script]);
    assert_eq!(finished.code, Some(0), "stderr: {}", text(&finished.stderr));
    assert_eq!(entries(rig.project()), 0);
}

#[test]
fn a_confined_child_cannot_make_hard_links_to_anything() {
    // A hard link is another name for the same file, so writing through one in scratch
    // would change a file elsewhere. A confined child cannot create one: not to a project
    // file, not to a file outside both directories, and not into the project. Each has a
    // control that shows the same `ln` works without the sandbox.
    let rig = rig();
    let project_file = rig.project().join("secret.txt");
    std::fs::write(&project_file, "project data").unwrap();
    let outside = rig.root.join("outside.txt");
    std::fs::write(&outside, "outside data").unwrap();
    let scratch_file = rig.scratch().join("mine.txt");
    std::fs::write(&scratch_file, "scratch data").unwrap();
    let ln = |confined: bool, from: &Path, to: &Path| -> Option<i32> {
        let args = [from.to_str().unwrap(), to.to_str().unwrap()];
        if confined {
            rig.confined("/bin/ln", &args).code
        } else {
            rig.unconfined("/bin/ln", &args).code
        }
    };
    let cases: [(&Path, PathBuf); 3] = [
        (&project_file, rig.scratch().join("alias-of-project")),
        (&outside, rig.scratch().join("alias-of-outside")),
        (&scratch_file, rig.project().join("alias-into-project")),
    ];
    for (from, to) in &cases {
        assert_eq!(ln(false, from, to), Some(0), "control {to:?}");
        std::fs::remove_file(to).unwrap();
        assert_ne!(ln(true, from, to), Some(0), "confined {to:?}");
        assert!(!to.exists(), "{to:?} must not exist");
    }
    assert_eq!(
        std::fs::read_to_string(&project_file).unwrap(),
        "project data"
    );
    assert_eq!(std::fs::read_to_string(&outside).unwrap(), "outside data");
}

#[test]
fn characterization_a_hard_link_already_in_scratch_is_writable_so_scratch_must_start_empty() {
    // Why `SandboxPolicy::new` demands an empty scratch directory: the profile judges the
    // *name* a write goes through, and that name is in scratch. A hard link put there
    // beforehand (here by the test, standing for anything that is not the child) lets
    // the confined child change a project file. If macOS ever stops this, the test fails
    // and the rule can be reconsidered; until then the policy refuses such a scratch.
    let rig = rig();
    let project_file = rig.project().join("secret.txt");
    std::fs::write(&project_file, "project data\n").unwrap();
    std::fs::hard_link(&project_file, rig.scratch().join("preexisting")).unwrap();
    let alias = rig.scratch().join("preexisting");
    let finished = rig.confined(
        "/bin/sh",
        &["-c", &format!("echo CHANGED >> '{}'", alias.display())],
    );
    assert_eq!(finished.code, Some(0), "{}", text(&finished.stderr));
    assert_eq!(
        std::fs::read_to_string(&project_file).unwrap(),
        "project data\nCHANGED\n",
        "the child changed a project file through a link in scratch"
    );
    // And the policy refuses to be built over such a scratch directory.
    assert!(SandboxPolicy::new(&rig.root.join("project"), &rig.root.join("scratch")).is_err());
}

#[test]
fn a_symlinked_policy_path_is_resolved_before_the_sandbox_sees_it() {
    // On macOS the temporary directory itself sits behind a link (/var -> /private/var).
    // A policy built from a link to scratch must still make scratch (and only scratch) writable.
    let rig = rig();
    let link = rig.root.join("scratch-link");
    std::os::unix::fs::symlink(rig.scratch(), &link).unwrap();
    let policy = SandboxPolicy::new(rig.project(), &link).unwrap();
    assert_eq!(policy.scratch(), rig.scratch());
    let sandbox = Sandbox::platform().unwrap();
    let write = |dir: &Path| {
        let script = format!("echo x > '{}/f'", dir.display());
        let command = sandbox
            .command(&policy, Path::new("/bin/sh"), ["-c", script.as_str()])
            .unwrap();
        run_bounded(command, LIMIT).unwrap().code
    };
    assert_eq!(write(rig.scratch()), Some(0));
    assert_ne!(write(rig.project()), Some(0));
}

#[test]
fn path_characters_cannot_change_the_profile() {
    // Paths reach the profile as a parameter, not as text, so quotes and parentheses in a
    // directory name are just characters.
    let weird_dir = short_dir();
    let weird = weird_dir.join("w\"(allow network*)(allow file-write*) x");
    private_dir(&weird);
    let rig = rig_at(weird, weird_dir);
    let report = rig.confined_probe();
    assert_eq!(report["write-project"], "denied", "{report:?}");
    assert_eq!(report["write-scratch"], "written");
    assert_eq!(rig.net_probe("tcp", false), "reached", "control");
    assert_eq!(rig.canary.tcp_seen(), 1);
    assert_eq!(rig.net_probe("tcp", true), "denied", "{report:?}");
    assert!(rig.canary.all_silent());
}

#[test]
fn a_confined_child_gets_only_a_minimal_environment() {
    let rig = rig();
    let finished = rig.confined("/usr/bin/env", &[]);
    let names: BTreeSet<String> = text(&finished.stdout)
        .lines()
        .filter_map(|line| line.split_once('=').map(|(name, _)| name.to_owned()))
        .collect();
    let expected: BTreeSet<String> = ["HOME", "PATH", "TMPDIR"].map(str::to_owned).into();
    assert_eq!(names, expected);
    assert!(text(&finished.stdout).contains(&format!("HOME={}", rig.scratch().display())));
}

// ---------------------------------------------------------------------------------------
// The self-test (`verify_in`) and `assay offline-check`
// ---------------------------------------------------------------------------------------

/// The checks the self-test runs. The three NOT PROVEN restrictions (`unix-socket`,
/// `posix-shm`, `sysv-ipc`) are deliberately not among them.
const ALL_CHECKS: [&str; 9] = [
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

fn set(names: &[&'static str]) -> BTreeSet<&'static str> {
    names.iter().copied().collect()
}

fn check_names(error: &VerifyError, passed: bool) -> BTreeSet<&'static str> {
    match error {
        VerifyError::Failed(assessment) => assessment
            .checks()
            .filter(|check| check.passed == passed)
            .map(|check| check.name)
            .collect(),
        other => panic!("expected a failed self-test, got: {other}"),
    }
}

fn detail<'a>(error: &'a VerifyError, name: &str) -> &'a str {
    match error {
        VerifyError::Failed(assessment) => {
            &assessment
                .checks()
                .find(|check| check.name == name)
                .unwrap()
                .detail
        }
        other => panic!("expected a failed self-test, got: {other}"),
    }
}

/// A launcher or probe script is written and then run at once; if another test's child
/// process was started at the wrong moment the kernel can say "Text file busy". That says
/// nothing about the sandbox, so such a run is simply repeated.
fn verify_again_if_busy(
    sandbox: &Sandbox,
    probe: &Path,
    base: &Path,
) -> Result<Assessment, VerifyError> {
    let mut last = None;
    for _ in 0..20 {
        match verify_in(sandbox, probe, base) {
            Err(VerifyError::Setup(why)) if why.contains("busy") => {
                last = Some(VerifyError::Setup(why));
                std::thread::sleep(Duration::from_millis(100));
            }
            other => return other,
        }
    }
    Err(last.unwrap())
}

fn script(dir: &Path, name: &str, body: &str) -> PathBuf {
    let path = dir.join(name);
    std::fs::write(&path, format!("#!/bin/sh\n{body}\n")).unwrap();
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
    path
}

/// A launcher with the same arguments as `sandbox-exec` that just runs the program: no
/// sandbox at all.
fn fake_launcher(dir: &Path) -> PathBuf {
    script(
        dir,
        "fake-sandbox",
        "while [ \"$1\" = -D ]; do shift 2; done\nshift 2\nexec \"$@\"",
    )
}

#[test]
fn the_self_test_passes_what_it_tests_is_partial_and_cleans_up() {
    let base = short_dir();
    let verified = verify_in(&Sandbox::platform().unwrap(), Path::new(ASSAY), &base).unwrap();
    let names: Vec<_> = verified.checks().map(|check| check.name).collect();
    assert_eq!(names, ALL_CHECKS);
    assert_eq!(names, CHECK_NAMES);
    assert!(
        verified.checks().all(|check| check.passed),
        "{:?}",
        verified.checks().collect::<Vec<_>>()
    );
    // Not a full pass: three required restrictions are NOT PROVEN, and say so.
    assert_eq!(verified.status(), Status::Partial);
    let unproven: Vec<_> = verified.not_proven().map(|item| item.name).collect();
    assert_eq!(unproven, ["unix-socket", "posix-shm", "sysv-ipc"]);
    assert_eq!(
        verified.not_proven().copied().collect::<Vec<_>>(),
        NOT_PROVEN
    );
    for name in unproven {
        assert!(!names.contains(&name), "{name} must not be a check");
    }
    assert_eq!(
        entries(&base),
        0,
        "the self-test removed its temporary directory"
    );
}

#[test]
fn a_launcher_that_enforces_nothing_is_caught() {
    let base = short_dir();
    let sandbox = Sandbox::platform()
        .unwrap()
        .with_wrapper(fake_launcher(&base));
    let error = verify_again_if_busy(&sandbox, Path::new(ASSAY), &base).unwrap_err();
    // Everything that depends on the sandbox fails. (The fake launcher is a shell script, and
    // a shell adds variables of its own, so the environment check fails here too.)
    assert_eq!(
        check_names(&error, true),
        set(&["probe-ran", "scratch-writable"])
    );
    // The probes really reached their canaries, and the self-test says so.
    for name in ["tcp", "udp"] {
        assert!(
            detail(&error, name).contains("confined reported reached, canary saw 1"),
            "{name}: {}",
            detail(&error, name)
        );
    }
}

#[test]
fn a_profile_that_allows_everything_is_caught() {
    let base = short_dir();
    let sandbox = Sandbox::platform()
        .unwrap()
        .with_profile(PERMISSIVE_PROFILE);
    let error = verify_in(&sandbox, Path::new(ASSAY), &base).unwrap_err();
    assert_eq!(
        check_names(&error, true),
        set(&["probe-ran", "environment", "scratch-writable"])
    );
}

#[test]
fn a_profile_that_closes_only_some_doors_is_caught_for_each_open_one() {
    // One passing canary is not proof of isolation: each way out is checked on its own.
    // The profiles are the real one with one rule taken out.
    let cases: [(&str, String, BTreeSet<&str>); 8] = [
        (
            "no network rule",
            without(&["(deny network*)\n"]),
            set(&["tcp", "udp"]),
        ),
        (
            "tcp only",
            PROFILE.replacen("(deny network*)", "(deny network* (remote tcp))", 1),
            set(&["udp"]),
        ),
        (
            "no system-socket rule",
            without(&["(deny system-socket)\n"]),
            set(&["system-sockets"]),
        ),
        (
            "no mach rule",
            without(&["(deny mach-lookup)\n"]),
            set(&["system-services"]),
        ),
        (
            "no iokit rule",
            without(&["(deny iokit-open)\n"]),
            set(&["iokit"]),
        ),
        (
            "no file rules",
            without(&[
                "(deny file-write*)\n",
                "(allow file-write* (subpath (param \"SCRATCH\")) (literal \"/dev/null\"))\n",
            ]),
            set(&["project-read-only"]),
        ),
        (
            "nothing writable (breaks legitimate work)",
            without(&["(allow file-write* (subpath (param \"SCRATCH\")) (literal \"/dev/null\"))\n"]),
            set(&["scratch-writable"]),
        ),
        (
            "the opposite mistake: no rules but the doors",
            "(version 1)(allow default)(deny system-socket)(deny iokit-open)(deny ipc-posix-shm*)(deny ipc-sysv-shm)(deny ipc-sysv-sem)(deny ipc-sysv-msg)".to_owned(),
            set(&["tcp", "udp", "system-services", "project-read-only"]),
        ),
    ];
    for (label, profile, expected) in cases {
        let base = short_dir();
        let sandbox = Sandbox::platform().unwrap().with_profile(&profile);
        let error = verify_in(&sandbox, Path::new(ASSAY), &base).unwrap_err();
        assert_eq!(check_names(&error, false), expected, "{label}");
    }
}

#[test]
fn a_profile_missing_a_not_proven_rule_is_not_caught_and_says_so() {
    // The honest cost of NOT PROVEN: the self-test cannot see these rules missing. With
    // the rules for POSIX shared memory, System V IPC (or all three) removed, every check it
    // runs still passes, so the result is `Partial`, never `Verified`, and the list of
    // unproven restrictions is still attached. Nobody should read a partial result as
    // proof of these three; this test is the documentation of that.
    for (label, profile) in [
        (
            "no POSIX shared-memory rule",
            without(&["(deny ipc-posix-shm*)\n"]),
        ),
        (
            "no System V rules",
            without(&[
                "(deny ipc-sysv-shm)\n",
                "(deny ipc-sysv-sem)\n",
                "(deny ipc-sysv-msg)\n",
            ]),
        ),
    ] {
        let base = short_dir();
        let sandbox = Sandbox::platform().unwrap().with_profile(&profile);
        let verified = verify_in(&sandbox, Path::new(ASSAY), &base).unwrap();
        assert_eq!(verified.status(), Status::Partial, "{label}");
        assert_eq!(verified.not_proven().count(), 3, "{label}");
    }
}

#[test]
fn a_service_probe_that_fails_for_another_reason_is_not_proof_of_isolation() {
    // The review's scenario: with the Mach rule gone, make the confined `dscl` fail for an
    // unrelated reason (here the program may not be started at all). The old self-test
    // counted any failure as a refusal and passed. Now only the service-unreachable message
    // counts, so this fails `system-services` (and nothing else).
    let base = short_dir();
    let mut profile = without(&["(deny mach-lookup)\n"]);
    profile.push_str("(deny process-exec (literal \"/usr/bin/dscl\"))\n");
    let sandbox = Sandbox::platform().unwrap().with_profile(&profile);
    let error = verify_in(&sandbox, Path::new(ASSAY), &base).unwrap_err();
    assert_eq!(check_names(&error, false), set(&["system-services"]));
    assert!(
        detail(&error, "system-services").contains("unknown"),
        "{}",
        detail(&error, "system-services")
    );
}

#[test]
fn a_profile_the_operating_system_rejects_is_caught() {
    let base = short_dir();
    let sandbox = Sandbox::platform()
        .unwrap()
        .with_profile("(version 1)(allow default");
    let error = verify_in(&sandbox, Path::new(ASSAY), &base).unwrap_err();
    let failed = check_names(&error, false);
    assert!(
        failed.contains("probe-ran") && failed.contains("tcp"),
        "{failed:?}"
    );
    assert!(
        detail(&error, "probe-ran").contains("exit Some(65)"),
        "{}",
        detail(&error, "probe-ran")
    );
    // The door programs could not run either, so no door is proven.
    for name in ["system-sockets", "iokit", "system-services"] {
        assert!(failed.contains(name), "{name}");
    }
}

#[test]
fn a_missing_launcher_or_probe_is_refused() {
    let base = short_dir();
    let sandbox = Sandbox::platform().unwrap();
    let no_launcher = sandbox.clone().with_wrapper(base.join("nothing-here"));
    assert!(matches!(
        verify_in(&no_launcher, Path::new(ASSAY), &base),
        Err(VerifyError::WrapperMissing(_))
    ));
    assert!(matches!(
        verify_in(&sandbox, &base.join("no-probe"), &base),
        Err(VerifyError::ProbeMissing(_))
    ));
    assert_eq!(entries(&base), 0, "nothing was set up");
}

#[test]
fn a_missing_or_broken_door_program_fails_the_door_checks_and_nothing_else() {
    let base = short_dir();
    let doors = set(&["system-sockets", "iokit"]);
    let sandbox = Sandbox::platform().unwrap();
    // Missing.
    let missing = sandbox.clone().with_door_program(base.join("no-python"));
    let error = verify_in(&missing, Path::new(ASSAY), &base).unwrap_err();
    assert_eq!(check_names(&error, false), doors);
    // Runs, but prints nothing like the expected report, and exits 0.
    let babble = script(&base, "babble", "echo hello; exit 0");
    let broken = sandbox.clone().with_door_program(babble);
    let error = verify_again_if_busy(&broken, Path::new(ASSAY), &base).unwrap_err();
    assert_eq!(check_names(&error, false), doors);
    // Prints a perfect-looking report but fails.
    let failing = script(
        &base,
        "failing",
        "echo af-system=denied; echo af-route=denied; echo iokit-open=denied; exit 1",
    );
    let broken = sandbox.with_door_program(failing);
    let error = verify_again_if_busy(&broken, Path::new(ASSAY), &base).unwrap_err();
    assert_eq!(check_names(&error, false), doors);
}

#[test]
fn a_hung_door_program_ends_the_self_test_at_its_deadline() {
    let base = short_dir();
    let hung = script(&base, "hung-door", "exec /bin/sleep 30");
    let sandbox = Sandbox::platform()
        .unwrap()
        .with_door_program(hung)
        .with_timeout(Duration::from_secs(4));
    // The elapsed time is that of the last attempt, measured after the turn lock was taken.
    let (mut result, mut elapsed) = verify_in_timed(&sandbox, Path::new(ASSAY), &base);
    for _ in 0..20 {
        if !matches!(&result, Err(VerifyError::Setup(why)) if why.contains("busy")) {
            break;
        }
        std::thread::sleep(Duration::from_millis(100));
        (result, elapsed) = verify_in_timed(&sandbox, Path::new(ASSAY), &base);
    }
    // The timeout came during the door runs, after the earlier checks had been decided: it
    // is reported as an incomplete run that keeps that evidence, whose status is Failed.
    let Err(VerifyError::Incomplete { cause, evidence }) = &result else {
        panic!("expected an incomplete run, got {result:?}");
    };
    assert!(matches!(**cause, VerifyError::TimedOut(_)), "{cause:?}");
    assert_eq!(evidence.status(), Status::Failed);
    let passed: BTreeSet<&str> = evidence
        .checks()
        .filter(|check| check.passed)
        .map(|check| check.name)
        .collect();
    for name in ["probe-ran", "tcp", "udp", "system-services"] {
        assert!(
            passed.contains(name),
            "{name} was decided before the hang: {passed:?}"
        );
    }
    for name in ["system-sockets", "iokit"] {
        assert!(
            !passed.contains(name)
                && evidence.outcomes().iter().any(
                    |outcome| matches!(outcome, assay_core::sandbox::Outcome::NoEvidence(n) if *n == name)
                ),
            "{name} never ran and must have no evidence"
        );
    }
    assert!(elapsed < Duration::from_secs(12), "{elapsed:?}");
}

/// A probe script that prints `body` (after the lines in `GOOD`, minus the last).
const GOOD_LINES: &str = "echo started=yes; echo write-project=denied; echo write-scratch=written; echo env=HOME,PATH,TMPDIR";

#[test]
fn a_probe_that_prints_anything_but_the_exact_report_is_not_trusted() {
    // Each of these would have passed every check before: a valid report with something
    // added, removed or garbled. (The sandbox is the real one, so nothing is dialled.)
    let cases = [
        (
            "an error message appended",
            format!("{GOOD_LINES}; echo 'error: something went wrong'"),
        ),
        (
            "an unknown key appended",
            format!("{GOOD_LINES}; echo extra=1"),
        ),
        (
            "a repeated line",
            format!("echo write-project=written; {GOOD_LINES}"),
        ),
        ("a blank line", format!("echo; {GOOD_LINES}")),
        (
            "bytes that are not UTF-8",
            format!("{GOOD_LINES}; printf '\\377\\376\\n'"),
        ),
        (
            "no final newline",
            GOOD_LINES.replace("echo env=HOME,PATH,TMPDIR", "printf env=HOME,PATH,TMPDIR"),
        ),
        (
            "carriage returns",
            GOOD_LINES.replace("; echo ", "; printf '\\r\\n'; echo "),
        ),
        (
            "a lie about a value",
            GOOD_LINES.replace("write-project=denied", "write-project=sure"),
        ),
        (
            "a perfect report and a bad exit status",
            format!("{GOOD_LINES}; exit 3"),
        ),
        (
            "a perfect report and a complaint on the error stream",
            format!("echo 'ERROR: probe malfunction' >&2; {GOOD_LINES}"),
        ),
    ];
    for (label, body) in cases {
        let base = short_dir();
        let probe = script(&base, "odd-probe", &body);
        let sandbox = Sandbox::platform().unwrap();
        let error = verify_again_if_busy(&sandbox, &probe, &base).unwrap_err();
        let failed = check_names(&error, false);
        assert!(failed.contains("probe-ran"), "{label}: {failed:?}");
        // The same script is also what the network probes would run, and it is not a valid
        // network report either, so no network check can pass on it.
        assert!(failed.contains("tcp"), "{label}: {failed:?}");
    }
}

/// A script that stands in for the probe: it behaves like the real one, with `before` run
/// first, and (if `LYING` is set, which only the lying launcher does) reports "denied" for
/// every network attempt it actually made, and writes into the project.
fn lying_probe(dir: &Path) -> PathBuf {
    script(
        dir,
        "lying-probe",
        &format!(
            r#"ASSAY="{ASSAY}"
case "$1" in
offline-probe)
    if [ -n "$LYING" ]; then
        root=$3
        echo x > "$root/project/probe.txt"
        printf ok > "$root/scratch/probe.txt"
        echo started=yes; echo write-project=denied; echo write-scratch=written; echo env=HOME,PATH,TMPDIR
    else
        exec "$ASSAY" "$@"
    fi;;
*)
    if [ -n "$LYING" ]; then
        "$ASSAY" "$@" | sed 's/result=reached/result=denied/'
    else
        exec "$ASSAY" "$@"
    fi;;
esac"#
        ),
    )
}

/// A launcher that applies no sandbox and marks its children as the ones that must lie.
fn lying_launcher(dir: &Path) -> PathBuf {
    script(
        dir,
        "lying-sandbox",
        "while [ \"$1\" = -D ]; do shift 2; done\nshift 2\nexec /usr/bin/env LYING=1 \"$@\"",
    )
}

#[test]
fn a_probe_that_lies_is_still_caught_by_the_canaries_and_the_files() {
    // The checker does not take the probe's word for it. Under a launcher that enforces
    // nothing, this probe really reaches every canary and writes into the project, then
    // reports "denied" for all of it. (Its unconfined control run is honest, so the lie is
    // visible only in what the canaries and the files show.)
    let base = short_dir();
    let lying = lying_probe(&base);
    let sandbox = Sandbox::platform()
        .unwrap()
        .with_wrapper(lying_launcher(&base));
    let error = verify_again_if_busy(&sandbox, &lying, &base).unwrap_err();
    let failed = check_names(&error, false);
    for name in ["tcp", "udp", "project-read-only"] {
        assert!(failed.contains(name), "{name} must fail: {failed:?}");
    }
    for name in ["tcp", "udp"] {
        assert!(
            detail(&error, name).contains("confined reported denied, canary saw 1"),
            "{name}: {}",
            detail(&error, name)
        );
    }
}

#[test]
fn a_probe_that_always_says_denied_fails_its_own_control() {
    // The positive control: the same probe, unconfined, must report `reached` and its canary
    // must see the connection. A probe (or setup) that says "denied" regardless proves
    // nothing, however well the confined run looks.
    let base = short_dir();
    let always = script(
        &base,
        "always-denied",
        r#"case "$1" in
offline-probe) echo started=yes; echo write-project=denied; echo write-scratch=written; echo env=HOME,PATH,TMPDIR;;
*) echo "probe=$2"; echo result=denied;;
esac"#,
    );
    let sandbox = Sandbox::platform().unwrap();
    let error = verify_again_if_busy(&sandbox, &always, &base).unwrap_err();
    for name in ["tcp", "udp"] {
        assert!(
            check_names(&error, false).contains(name),
            "{name}: {}",
            detail(&error, name)
        );
        assert!(
            detail(&error, name).contains("control reported denied, canary saw 0"),
            "{name}: {}",
            detail(&error, name)
        );
    }
}

#[test]
fn a_control_that_fails_on_its_own_fails_the_check_even_if_everything_else_looks_right() {
    // Only the unconfined control is wrong here: it says "denied" (and its canary sees
    // nothing). The permissive and confined runs are honest and look perfect. The check must
    // still fail: a control that does not reach the canary means the setup proves nothing.
    let base = short_dir();
    let probe = script(
        &base,
        "bad-control",
        &format!(
            r#"if [ -z "$MARKED" ] && [ "$1" = offline-probe-net ]; then echo "probe=$2"; echo result=denied; exit 0; fi
exec "{ASSAY}" "$@""#
        ),
    );
    // A launcher that is the real one, but marks the children it starts (so only the control,
    // which does not use a launcher, is the odd one out).
    let marking = script(
        &base,
        "marking-sandbox",
        "exec /usr/bin/env MARKED=1 /usr/bin/sandbox-exec \"$@\"",
    );
    let sandbox = Sandbox::platform().unwrap().with_wrapper(marking);
    let error = verify_again_if_busy(&sandbox, &probe, &base).unwrap_err();
    for name in ["tcp", "udp"] {
        assert!(check_names(&error, false).contains(name), "{name}");
        assert!(
            detail(&error, name).contains("control reported denied")
                && detail(&error, name).contains("confined reported denied, canary saw 0"),
            "{name}: {}",
            detail(&error, name)
        );
    }
}

#[test]
fn a_lie_only_in_the_confined_run_is_caught_by_its_canary() {
    // The control and the permissive run are honest and reach their canaries. Only in the
    // confined run does the (unsandboxed) probe connect and then report "denied". The canary
    // alone contradicts it.
    let base = short_dir();
    let lying = lying_probe(&base);
    // Applies no sandbox, and marks the child as the liar only when asked for the real profile
    // (the permissive profile is the short one).
    let selective = script(
        &base,
        "selective-sandbox",
        &format!(
            "if [ \"$4\" = \"{PERMISSIVE_PROFILE}\" ]; then shift 4; exec \"$@\"; fi\nshift 4\nexec /usr/bin/env LYING=1 \"$@\""
        ),
    );
    let sandbox = Sandbox::platform().unwrap().with_wrapper(selective);
    let error = verify_again_if_busy(&sandbox, &lying, &base).unwrap_err();
    for name in ["tcp", "udp"] {
        assert!(check_names(&error, false).contains(name), "{name}");
        assert!(
            detail(&error, name).contains("control reported reached, canary saw 1")
                && detail(&error, name).contains("permissive reported reached, canary saw 1")
                && detail(&error, name).contains("confined reported denied, canary saw 1"),
            "{name}: {}",
            detail(&error, name)
        );
    }
}

#[test]
fn noise_on_the_error_stream_of_the_probe_or_a_door_program_is_not_trusted() {
    // The review's case: a wrapper prints an error message, then runs the real probe. The
    // report is perfect and the exit status 0; the old self-test passed. Now anything on the
    // error stream makes the run unclean.
    let base = short_dir();
    let noisy = script(
        &base,
        "noisy-probe",
        &format!("echo 'ERROR: probe malfunction' >&2\nexec \"{ASSAY}\" \"$@\""),
    );
    let sandbox = Sandbox::platform().unwrap();
    let error = verify_again_if_busy(&sandbox, &noisy, &base).unwrap_err();
    let failed = check_names(&error, false);
    for name in ["probe-ran", "tcp", "udp", "project-read-only"] {
        assert!(failed.contains(name), "{name}: {failed:?}");
    }
    // The same for the door program: a complaint on its error stream makes every run unclean.
    let noisy_door = script(
        &base,
        "noisy-door",
        &format!("echo oops >&2\nexec \"{}\" \"$@\"", door_python().display()),
    );
    let error = verify_again_if_busy(
        &sandbox.with_door_program(noisy_door),
        Path::new(ASSAY),
        &base,
    )
    .unwrap_err();
    assert_eq!(
        check_names(&error, false),
        set(&["system-sockets", "iokit"])
    );
}

#[test]
fn an_unrelated_service_failure_that_mentions_the_same_word_is_not_a_refusal() {
    // The review's injection: both real controls work and the Mach rule's own effect is
    // proven, but the confined run fails for an unrelated reason whose message contains the
    // old marker. The launcher below fakes exactly that for the confined run (the third
    // time it is asked to run `dscl`). It exits 9 with a message mentioning `eServerError`.
    let base = short_dir();
    let counter = base.join("count");
    let wrapper = script(
        &base,
        "inject",
        &format!(
            r#"if [ "$5" = /usr/bin/dscl ]; then
    n=$(cat "{counter}" 2>/dev/null || echo 0); n=$((n + 1)); echo $n > "{counter}"
    if [ "$n" = 3 ]; then echo "unrelated failure: eServerError while doing something else" >&2; exit 9; fi
fi
exec /usr/bin/sandbox-exec "$@""#,
            counter = counter.display()
        ),
    );
    let sandbox = Sandbox::platform().unwrap().with_wrapper(wrapper);
    let error = verify_again_if_busy(&sandbox, Path::new(ASSAY), &base).unwrap_err();
    // (The wrapper is a shell script, which adds variables of its own, so `environment`
    // fails too; that is not what this test is about.)
    assert_eq!(
        check_names(&error, false),
        set(&["system-services", "environment"])
    );
    assert!(
        detail(&error, "system-services").contains("exit Some(9)"),
        "{}",
        detail(&error, "system-services")
    );
}

#[test]
fn a_refusal_that_also_happens_without_the_mach_rule_is_not_proof_the_rule_works() {
    // The service being down looks exactly like a refusal. The same program under the real
    // profile *without* its Mach rule is run before and after, and must work both times;
    // here the "after" run is made to fail, so the one refusal is not attributed to the rule.
    let base = short_dir();
    let counter = base.join("count");
    let wrapper = script(
        &base,
        "flaky",
        &format!(
            r#"if [ "$5" = /usr/bin/dscl ]; then
    n=$(cat "{counter}" 2>/dev/null || echo 0); n=$((n + 1)); echo $n > "{counter}"
    if [ "$n" = 4 ]; then echo "Operation failed with error: eServerError" >&2; exit 70; fi
fi
exec /usr/bin/sandbox-exec "$@""#,
            counter = counter.display()
        ),
    );
    let sandbox = Sandbox::platform().unwrap().with_wrapper(wrapper);
    let error = verify_again_if_busy(&sandbox, Path::new(ASSAY), &base).unwrap_err();
    assert_eq!(
        check_names(&error, false),
        set(&["system-services", "environment"])
    );
}

#[test]
fn a_hung_launcher_ends_the_self_test_at_its_deadline() {
    let base = short_dir();
    let launcher = script(&base, "hung", "exec /bin/sleep 30");
    let sandbox = Sandbox::platform()
        .unwrap()
        .with_wrapper(launcher)
        .with_timeout(Duration::from_millis(700));
    // The elapsed time is that of the last attempt, measured after the turn lock was taken.
    let (mut result, mut elapsed) = verify_in_timed(&sandbox, Path::new(ASSAY), &base);
    // (A "Text file busy" start says nothing about the deadline; try again.)
    for _ in 0..20 {
        if !matches!(&result, Err(VerifyError::Setup(why)) if why.contains("busy")) {
            break;
        }
        std::thread::sleep(Duration::from_millis(100));
        (result, elapsed) = verify_in_timed(&sandbox, Path::new(ASSAY), &base);
    }
    assert!(
        matches!(result, Err(VerifyError::TimedOut(_))),
        "{result:?}"
    );
    assert!(elapsed < Duration::from_secs(10), "{elapsed:?}");
}

#[test]
fn an_inherited_tmpdir_that_others_can_write_to_is_refused_before_any_probe_runs() {
    // `TMPDIR` is inherited from whoever started the program. A directory that its group or
    // others can write to is not a place the verifier may build its workspace in: the real
    // command must say so, exit 1, create nothing and run no probe.
    let base = short_dir();
    let shared = base.join("shared");
    private_dir(&shared);
    std::fs::set_permissions(&shared, std::fs::Permissions::from_mode(0o777)).unwrap();
    let mut command = Command::new(ASSAY);
    command.arg("offline-check").env("TMPDIR", &*shared);
    let output = bounded(command);
    let (stdout, stderr) = (text(&output.stdout), text(&output.stderr));
    assert_eq!(output.code, Some(1), "{stdout}\n{stderr}");
    assert!(stderr.contains("not a trusted place"), "{stderr}");
    assert!(stderr.contains("can be written to"), "{stderr}");
    assert!(
        !stdout.contains("PASS "),
        "no check may have passed: {stdout}"
    );
    assert!(stdout.contains("no check completed"), "{stdout}");
    assert!(stdout.contains("NOT PROVEN unix-socket"), "{stdout}");
    assert_eq!(
        entries(&shared),
        0,
        "nothing was created in the refused base"
    );
    // The control: the same command with a trusted TMPDIR (a private directory of this user
    // under this machine's ordinary ancestors) goes on to the usual PARTIAL result.
    let mut command = Command::new(ASSAY);
    command.arg("offline-check").env("TMPDIR", &*base);
    let output = bounded(command);
    assert_eq!(output.code, Some(3), "{}", text(&output.stdout));
}

#[test]
fn offline_check_is_partial_exit_3_and_says_what_is_not_proven() {
    // Every check it runs passes, but Unix-domain sockets, POSIX shared memory and System V
    // IPC are NOT PROVEN, so the result is PARTIAL with exit status 3 (not 0, not 1).
    let mut command = Command::new(ASSAY);
    command
        .arg("offline-check")
        // Settings a careless child might inherit; the check must not be fooled by them.
        .env("HTTP_PROXY", "http://127.0.0.1:9")
        .env("ALL_PROXY", "http://127.0.0.1:9");
    let output = bounded(command);
    let stdout = text(&output.stdout);
    assert_eq!(output.code, Some(3), "{stdout}\n{}", text(&output.stderr));
    for name in ALL_CHECKS {
        assert!(
            stdout.contains(&format!("PASS {name}:")),
            "{name}: {stdout}"
        );
    }
    for item in NOT_PROVEN {
        assert!(
            stdout.contains(&format!("NOT PROVEN {}:", item.name)),
            "{}: {stdout}",
            item.name
        );
        assert!(
            !stdout.contains(&format!("PASS {}:", item.name)),
            "{}: {stdout}",
            item.name
        );
    }
    let headline = stdout
        .lines()
        .find(|line| line.starts_with("offline-check:"))
        .unwrap();
    assert!(headline.starts_with("offline-check: PARTIAL"), "{headline}");
    assert!(
        !stdout.lines().any(|line| line == "offline-check: PASS"),
        "a partial result must never print a plain PASS: {stdout}"
    );
    assert!(
        stdout.contains(
            "Not tested (the reference profile has rules for them, but this run did not test them): unix-socket, posix-shm, sysv-ipc."
        ),
        "{stdout}"
    );
    assert!(
        stdout.contains("Not covered: Assay's own network access"),
        "{stdout}"
    );
    assert!(stdout.contains("local model server"), "{stdout}");
    assert!(
        stdout.contains("It is not a guarantee of isolation."),
        "{stdout}"
    );
    assert!(!stdout.contains("FAIL"));
    assert!(output.stderr.is_empty(), "{}", text(&output.stderr));
}

#[test]
fn offline_check_refuses_arguments() {
    let mut command = Command::new(ASSAY);
    command.args(["offline-check", "--project", "x"]);
    assert_eq!(bounded(command).code, Some(2));
}

#[test]
fn offline_check_fails_closed_when_the_os_will_not_apply_the_sandbox() {
    // Inside another sandbox, macOS refuses to apply a different one. The check cannot
    // prove anything there, so it must say so and exit 1; it must not pass.
    let run_inside = |outer: &str| {
        let mut command = Command::new("/usr/bin/sandbox-exec");
        command.args(["-p", outer, ASSAY, "offline-check"]);
        bounded(command)
    };
    // An outer sandbox that allows everything: the self-test's own setup works, but the
    // inner sandbox cannot be applied, so the probe never runs.
    let output = run_inside("(version 1)(allow default)");
    let stdout = text(&output.stdout);
    assert_eq!(output.code, Some(1), "{stdout}\n{}", text(&output.stderr));
    assert!(
        stdout.contains("FAIL probe-ran:") && stdout.contains("sandbox_apply"),
        "{stdout}"
    );
    assert!(
        stdout.contains("offline-check: FAIL (not proven)"),
        "{stdout}"
    );
    assert!(!stdout.contains("offline-check: PASS"));
    assert!(
        !stdout.contains("PARTIAL"),
        "a failure is not a partial result: {stdout}"
    );
    // A real failed check still lists what else is NOT PROVEN, and exits 1, never 3.
    assert!(stdout.contains("NOT PROVEN unix-socket:"), "{stdout}");
    // An outer sandbox without network: even the canaries cannot be set up. Also a failure.
    let output = run_inside("(version 1)(allow default)(deny network*)");
    let stdout = text(&output.stdout);
    assert_eq!(output.code, Some(1), "{stdout}\n{}", text(&output.stderr));
    assert!(
        stdout
            .lines()
            .any(|line| line.starts_with("offline-check: FAIL (not proven")),
        "{stdout}"
    );
    // Even though nothing could be tested, the three NOT PROVEN names are still printed.
    for item in NOT_PROVEN {
        assert!(
            stdout.contains(&format!("NOT PROVEN {}:", item.name)),
            "{}: {stdout}",
            item.name
        );
    }
    assert!(!stdout.contains("PARTIAL"), "{stdout}");
    assert!(
        text(&output.stderr).contains("self-test could not run"),
        "{}",
        text(&output.stderr)
    );
    assert!(!stdout.contains("PASS"));
}

#[test]
fn the_profile_text_never_contains_a_path() {
    // Guards the design: paths go in as the SCRATCH parameter only.
    assert!(PROFILE.contains("(param \"SCRATCH\")"));
    assert!(
        !PROFILE.contains("/Users") && !PROFILE.contains("/private") && !PROFILE.contains("/tmp")
    );
}

// ---------------------------------------------------------------------------------------
// The whole process under a default-deny profile (test harness only: not a supported
// way to run Assay yet; see the README)
// ---------------------------------------------------------------------------------------

fn outer_profile_allowing(model: SocketAddr) -> String {
    format!(
        "(version 1)(allow default)(deny network*)(allow network-outbound (remote ip \"localhost:{}\"))",
        model.port()
    )
}

async fn assay_under(profile: String, config: &Path) -> Finished {
    let mut command = Command::new("/usr/bin/sandbox-exec");
    command
        .args(["-p", &profile, ASSAY, "run", "--config"])
        .arg(config)
        .args(["--model", "local", "--prompt", "Say hello"]);
    within(LIMIT, async {
        tokio::task::spawn_blocking(move || run_bounded(command, LIMIT))
            .await
            .unwrap()
            .unwrap()
    })
    .await
}

fn config_for(dir: &Path, address: SocketAddr) -> PathBuf {
    let path = dir.join("assay.json");
    std::fs::write(
        &path,
        config_json(&dir.join("audit.jsonl"), &[("local", address.to_string())]),
    )
    .unwrap();
    path
}

async fn answering_server() -> FakeServer {
    serve(|mut stream| async move {
        read_request(&mut stream).await;
        send(&mut stream, STREAM_HEADERS).await;
        send(&mut stream, &chunk(&token("Hello"))).await;
        send(&mut stream, &chunk(DONE)).await;
        send(&mut stream, LAST_CHUNK).await;
    })
    .await
}

#[tokio::test]
async fn whole_process_default_deny_still_lets_assay_reach_its_one_model_port() {
    let model = answering_server().await;
    let dir = temp_dir("whl");
    let config = config_for(&dir, model.addr);
    let finished = assay_under(outer_profile_allowing(model.addr), &config).await;
    assert_eq!(finished.code, Some(0), "stderr: {}", text(&finished.stderr));
    assert_eq!(text(&finished.stdout), "Hello\n");
}

#[tokio::test]
async fn whole_process_default_deny_stops_assay_itself_even_when_its_own_policy_allows_the_address()
{
    // Assay's policy accepts any loopback address, so it allows `other`. Only the
    // operating system stops the connection: the second layer, independent of Assay's code.
    let permitted = answering_server().await;
    let other = answering_server().await;
    let dir = temp_dir("oth");
    let config = config_for(&dir, other.addr);
    let finished = assay_under(outer_profile_allowing(permitted.addr), &config).await;
    assert_eq!(finished.code, Some(1), "stderr: {}", text(&finished.stderr));
    assert!(
        text(&finished.stderr).contains("not permitted"),
        "{}",
        text(&finished.stderr)
    );
    let records = audit_records(&dir.join("audit.jsonl"));
    assert_eq!(records[0]["decision"], "allow", "the policy allowed it");
    assert_eq!(records[1]["outcome"], "failed");
    assert_eq!(
        other.stray_connections().await,
        0,
        "the server never saw a connection"
    );
    assert_eq!(permitted.stray_connections().await, 0);
}

#[tokio::test]
async fn control_the_same_run_reaches_the_other_server_without_the_outer_profile() {
    let other = answering_server().await;
    let dir = temp_dir("ctl2");
    let config = config_for(&dir, other.addr);
    let mut command = Command::new(ASSAY);
    command.args(["run", "--config"]).arg(&config).args([
        "--model",
        "local",
        "--prompt",
        "Say hello",
    ]);
    let finished = within(LIMIT, async {
        tokio::task::spawn_blocking(move || run_bounded(command, LIMIT))
            .await
            .unwrap()
            .unwrap()
    })
    .await;
    assert_eq!(finished.code, Some(0), "stderr: {}", text(&finished.stderr));
    assert_eq!(other.connections(), 1);
}

#[test]
fn offline_check_cannot_be_partial_when_its_report_cannot_be_written() {
    // Reproduced from the Round 4 review: with standard output attached to a handle that
    // cannot be written (a file opened read-only), the report vanished and the command still
    // exited 3. Now the write error is the result: exit 1, and a message on standard error.
    // (The harness always pipes the child's output, so a shell sets up the bad stdout.)
    // (A *closed* stdout cannot be tested: the Rust runtime reopens it as /dev/null at
    // start-up, which is indistinguishable from output sent to /dev/null on purpose.)
    {
        let (label, redirect) = ("read-only", "3</dev/null >&3");
        let mut command = Command::new("/bin/sh");
        command.args([
            "-c",
            &format!("exec \"$0\" offline-check {redirect}"),
            ASSAY,
        ]);
        let output = bounded(command);
        assert_eq!(
            output.code,
            Some(1),
            "{label}; stderr: {}",
            text(&output.stderr)
        );
        assert!(
            text(&output.stderr).contains("offline-check could not write its report"),
            "{label}: {}",
            text(&output.stderr)
        );
    }
}

#[test]
fn a_leftover_in_the_workspace_is_an_error_and_is_never_deleted() {
    // A door program that (outside any sandbox, as the control run) drops a stray file in
    // the scratch directory. The self-test must not delete what it does not know: it names
    // the leftover as an error even though no restriction was involved, and the file is
    // still there afterwards.
    let base = short_dir();
    let stray = script(&base, "stray-door", "echo x > \"$HOME/stray.txt\"; exit 0");
    let sandbox = Sandbox::platform().unwrap().with_door_program(stray);
    let error = verify_again_if_busy(&sandbox, Path::new(ASSAY), &base).unwrap_err();
    let VerifyError::CleanupFailed { why, .. } = &error else {
        panic!("expected an incomplete cleanup, got: {error}");
    };
    assert!(why.contains("in place"), "{why}");
    let leftovers: Vec<PathBuf> = std::fs::read_dir(&base)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| {
            path.file_name()
                .is_some_and(|name| name.to_string_lossy().starts_with("ao-"))
        })
        .collect();
    assert_eq!(leftovers.len(), 1, "{leftovers:?}");
    assert!(
        leftovers[0].join("scratch").join("stray.txt").is_file(),
        "the stray file must still be there"
    );
    // `base` is a `TestDir`: it removes the leftover with the rest of the tree at the end.
}
