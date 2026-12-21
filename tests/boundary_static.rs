//! A tripwire for Offline Mode: reads the source and the dependency list and fails if
//! network or process APIs appear somewhere new. It is a reminder to stop and review, not
//! a proof: code can reach the network in ways a text search will not find, which is why
//! the real boundary is the operating-system sandbox tested in `offline_boundary.rs`.
//! It matches exact spellings and finds the end of production code by the first `#[cfg(test)]`
//! and by indentation, so a renamed import, a macro or generated code can evade it.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::collections::BTreeSet;
use std::path::Path;

/// Every `.rs` file under `src/`, at any depth: (path relative to `src/`, text).
fn source_files() -> Vec<(String, String)> {
    fn walk(dir: &Path, root: &Path, files: &mut Vec<(String, String)>) {
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                walk(&path, root, files);
            } else if path.extension().and_then(|ext| ext.to_str()) == Some("rs") {
                // `/`-separated on every system (rebuilt from the components), so names compare
                // equal to the literals in these checks on Windows too.
                let name = path
                    .strip_prefix(root)
                    .unwrap()
                    .components()
                    .map(|part| part.as_os_str().to_string_lossy().into_owned())
                    .collect::<Vec<_>>()
                    .join("/");
                files.push((name, std::fs::read_to_string(&path).unwrap()));
            }
        }
    }
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut files = Vec::new();
    walk(&root, &root, &mut files);
    assert!(files.len() >= 10, "the scan found the source files");
    files
}

/// The part of a file that is not its unit-test module. Every file in `src/` ends with one
/// `#[cfg(test)] mod tests { ... }` and nothing after it (checked by
/// `every_source_file_ends_with_its_one_test_module`), so what comes before it is the
/// production code.
fn production(text: &str) -> &str {
    text.split("#[cfg(test)]").next().unwrap_or(text)
}

/// Every `token` may appear only in the files listed for it.
fn assert_only_in(token: &str, allowed: &[&str]) {
    let found: BTreeSet<String> = source_files()
        .into_iter()
        .filter(|(_, text)| text.contains(token))
        .map(|(name, _)| name)
        .collect();
    let allowed: BTreeSet<String> = allowed.iter().map(|name| (*name).to_owned()).collect();
    assert!(
        found.is_subset(&allowed),
        "{token} now appears in {found:?}; it was reviewed only for {allowed:?}. \
         New network or process use needs review (see notes/task9-changes.md)."
    );
}

#[test]
fn sockets_and_name_lookups_appear_only_where_they_were_reviewed() {
    // The model client dials the one approved address. The sandbox module owns the
    // self-test's loopback canaries and the probe that must be refused.
    assert_only_in("TcpStream", &["model_client.rs", "sandbox.rs"]);
    for token in [
        "TcpListener",
        "UdpSocket",
        "UnixStream",
        "UnixListener",
        "UnixDatagram",
    ] {
        assert_only_in(token, &["sandbox.rs"]);
    }
    // Nothing may resolve a name: `SocketAddr::parse` accepts only IP literals.
    for token in ["lookup_host", "ToSocketAddrs", "getaddrinfo"] {
        assert_only_in(token, &[]);
    }
}

/// Every file whose **production** code contains `token`.
fn production_files_with(token: &str) -> BTreeSet<String> {
    source_files()
        .into_iter()
        .filter(|(_, text)| production(text).contains(token))
        .map(|(name, _)| name)
        .collect()
}

#[test]
fn disclosure_authorizations_are_made_and_used_only_where_they_were_reviewed() {
    // Task 9, Slice 3B-2. A body that may carry file text reaches the transport only as an
    // `AuthorizedRequest`, which only `PreparedRequest::authorize` makes (disclosure.rs), from a
    // receipt only a confirmed write makes (audit.rs); only the client opens it
    // (`into_transport`), and only the agent sends one (`connect_authorized`). A tripwire on
    // spellings, like every check here.
    let only = |token: &str, allowed: &[&str]| {
        let found = production_files_with(token);
        let allowed: BTreeSet<String> = allowed.iter().map(|name| (*name).to_owned()).collect();
        assert_eq!(found, allowed, "{token}");
    };
    only(".into_transport()", &["model_client.rs"]);
    only("fn into_transport", &["disclosure.rs"]);
    only("AuthorizedRequest {", &["disclosure.rs"]);
    only("DisclosureReceipt {", &["audit.rs"]);
    only("connect_authorized(", &["agent.rs", "model_client.rs"]);
    only("framed_for_model(", &["disclosure.rs", "fs_exec.rs"]);
}

#[test]
fn every_source_file_ends_with_its_one_test_module() {
    // This is what makes `production` mean "everything but the tests": a second
    // `#[cfg(test)]` item or a top-level item after the test module would hide code from the
    // scans below.
    for (name, text) in source_files() {
        let parts: Vec<&str> = text.split("#[cfg(test)]").collect();
        assert!(parts.len() <= 2, "{name} has more than one #[cfg(test)]");
        if let Some(tests) = parts.get(1) {
            let top_level: Vec<&str> = tests
                .lines()
                .filter(|line| !line.is_empty() && !line.starts_with([' ', '\t', '/']))
                .collect();
            assert_eq!(
                top_level,
                ["mod tests {", "}"],
                "{name}: the test module must be the last thing in the file"
            );
        }
    }
}

#[test]
fn no_unix_domain_socket_is_created_by_any_production_code() {
    // Unix-domain sockets are NOT PROVEN, and the self-test has no Unix probe. A Unix socket
    // API may appear only in unit tests (the `nc -U` characterization lives in `tests/`).
    for token in [
        "UnixStream",
        "UnixListener",
        "UnixDatagram",
        "os::unix::net",
        "AF_UNIX",
        "from_pathname",
        "SocketAddr::from_abstract",
    ] {
        for (name, text) in source_files() {
            assert!(
                !production(&text).contains(token),
                "{token} appears in the production code of {name}"
            );
        }
    }
}

#[test]
fn nothing_in_the_source_can_create_or_remove_shared_memory_semaphores_or_queues() {
    // Task 9 removed the self-test's creation of POSIX and System V objects and the cleanup
    // that went with it (a cleanup that could remove another process's objects). No code may
    // bring them back unreviewed: none of these calls or tools may appear anywhere in `src/`,
    // tests included. (The sandbox profile *denies* these interfaces by rule; that is not a
    // call. Like every scan here, this is a tripwire, not proof.)
    for token in [
        "shm_open",
        "shm_unlink",
        "_posixshmem",
        "shmget",
        "shmat",
        "shmdt",
        "shmctl",
        "semget",
        "semop",
        "semctl",
        "msgget",
        "msgsnd",
        "msgrcv",
        "msgctl",
        "sem_open",
        "sem_unlink",
        "sem_close",
        "sem_init",
        "sem_destroy",
        "sem_post",
        "sem_wait",
        "mq_open",
        "mq_unlink",
        "mq_send",
        "mq_receive",
        "IPC_RMID",
        "ipcrm",
        "ftruncate",
        "mmap",
    ] {
        assert_only_in(token, &[]);
    }
}

#[test]
fn the_only_removals_in_the_production_code_are_the_reviewed_cleanup_calls() {
    // `Workspace::run_cleanup` in `sandbox.rs` removes the probe's own file (in scratch and
    // in project) with one `remove_file` call, and `remove_empty_directory` removes the
    // directories with one `remove_dir` call, which refuses a directory that is not empty.
    // Both are reached only after the identity checks (`standing`, `known_file`). Nothing
    // removes a directory tree, and no other removal, unlink or rename call exists. A new
    // removal call fails this test until it is reviewed. (A text scan: a tripwire, not proof.)
    for (name, text) in source_files() {
        let code = production(&text);
        for token in [
            "remove_dir_all",
            "unlink",
            "rename(",
            "hard_link",
            "symlink(",
        ] {
            assert!(!code.contains(token), "{token} appears in {name}");
        }
        let (files, directories) = (
            code.matches("fs::remove_file(").count(),
            code.matches("fs::remove_dir(").count(),
        );
        let expected = if name == "sandbox.rs" { (1, 1) } else { (0, 0) };
        assert_eq!(
            (files, directories),
            expected,
            "{name}: reviewed removal calls (remove_file, remove_dir)"
        );
    }
    let sandbox = source_files()
        .into_iter()
        .find(|(name, _)| name == "sandbox.rs")
        .unwrap()
        .1;
    let code = production(&sandbox);
    let cleanup = code
        .split("fn cleanup(mut self)")
        .nth(1)
        .unwrap()
        .split("\nimpl Drop for Workspace")
        .next()
        .unwrap();
    assert!(cleanup.contains("fs::remove_file(") && cleanup.contains("fs::remove_dir("));
    assert!(
        cleanup.contains("standing(") && cleanup.contains("known_file("),
        "removals are guarded by the identity checks"
    );
    assert_eq!(
        cleanup.matches("PROBE_FILE").count(),
        1,
        "only the probe's file"
    );
}

#[test]
fn test_code_removes_directory_trees_only_through_its_guards() {
    // A REGRESSION TRIPWIRE, not security enforcement: a text scan that notices the ordinary
    // spelling `remove_dir_all(` and nothing else (a renamed import, a macro, another removal
    // API or a helper that calls it indirectly all evade it).
    //
    // A test that calls `remove_dir_all` itself bypasses the identity check that the guards
    // (`TestDir` in `src/sandbox.rs` and `tests/offline_boundary.rs`, `TempDir` in
    // `tests/common/mod.rs`) make before removing anything. Each guard has exactly one such call,
    // in its `Drop`. Every other `.rs` file under `src/` and `tests/`, at any depth, must have none
    // (this file is skipped: it names the call in order to look for it).
    fn walk(dir: &Path, files: &mut Vec<std::path::PathBuf>) {
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                walk(&path, files);
            } else if path.extension().and_then(|ext| ext.to_str()) == Some("rs") {
                files.push(path);
            }
        }
    }
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let guards = [
        "src/sandbox.rs",
        "tests/offline_boundary.rs",
        "tests/common/mod.rs",
    ];
    let mut files = Vec::new();
    walk(&root.join("src"), &mut files);
    walk(&root.join("tests"), &mut files);
    assert!(files.len() >= 15, "the scan found the files");
    for path in files {
        // Compared with `/`-separated literals on every system: the name is rebuilt from the
        // path's components, so a native `\` separator cannot make a guard look unlisted.
        let name = path
            .strip_prefix(root)
            .unwrap()
            .components()
            .map(|part| part.as_os_str().to_string_lossy().into_owned())
            .collect::<Vec<_>>()
            .join("/");
        if name == "tests/boundary_static.rs" {
            continue;
        }
        let expected = usize::from(guards.contains(&name.as_str()));
        let text = std::fs::read_to_string(&path).unwrap();
        assert_eq!(
            text.matches("remove_dir_all(").count(),
            expected,
            "{name}: direct recursive removals; tests must rely on their directory guard"
        );
    }
    // Each guard only removes what it made, and only while its test is passing.
    for file in guards {
        let text = std::fs::read_to_string(root.join(file)).unwrap();
        // The few lines before the guard's one removal call.
        let at = text.find("remove_dir_all(").unwrap();
        let mut start = at.saturating_sub(300);
        while !text.is_char_boundary(start) {
            start -= 1;
        }
        let drop_body = &text[start..at];
        assert!(
            drop_body.contains("thread::panicking()") && drop_body.contains("identity("),
            "{file}: the guard's Drop must keep failing tests' directories and check identity"
        );
    }
}

#[test]
fn starting_other_programs_appears_only_where_it_was_reviewed() {
    // `main.rs` has it only in a unit test (it sends Ctrl-C to itself).
    assert_only_in("Command::new", &["sandbox.rs", "main.rs"]);
    assert_only_in("tokio::process", &[]);
}

#[test]
fn no_http_client_stack_with_its_own_resolver_proxy_or_tls_is_a_dependency() {
    let lock =
        std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("Cargo.lock")).unwrap();
    let packages: BTreeSet<&str> = lock
        .lines()
        .filter_map(|line| line.strip_prefix("name = \""))
        .filter_map(|rest| rest.strip_suffix('"'))
        .collect();
    assert!(packages.contains("hyper"), "the scan read the lock file");
    for banned in [
        "reqwest",
        "ureq",
        "isahc",
        "surf",
        "attohttpc",
        "minreq",
        "curl",
        "curl-sys",
        "openssl",
        "openssl-sys",
        "native-tls",
        "rustls",
        "hyper-tls",
        "hyper-rustls",
        "tokio-rustls",
        "tokio-native-tls",
        "hickory-resolver",
        "trust-dns-resolver",
        "c-ares",
        "socks",
        "tokio-socks",
    ] {
        assert!(!packages.contains(banned), "{banned} is in Cargo.lock");
    }
}

#[test]
fn hyper_util_keeps_only_the_tokio_adapter() {
    // `client-legacy` brings a connector with DNS resolution and proxy support.
    let manifest =
        std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml")).unwrap();
    let line = manifest
        .lines()
        .find(|line| line.starts_with("hyper-util"))
        .unwrap();
    for feature in [
        "client-legacy",
        "client-proxy",
        "client-pool",
        "full",
        "client",
    ] {
        assert!(
            !line.contains(&format!("\"{feature}\"")),
            "hyper-util feature {feature}: {line}"
        );
    }
    assert!(line.contains("\"tokio\""), "{line}");
}

#[test]
fn an_assessment_can_only_be_built_by_the_verifier() {
    // A text tripwire, not a proof: `Assessment::assess` stays crate-private, the type has
    // no derived way to build an empty or arbitrary value, and its outcomes are private.
    let sandbox = source_files()
        .into_iter()
        .find(|(name, _)| name == "sandbox.rs")
        .unwrap()
        .1;
    let code = production(&sandbox);
    assert!(code.contains("pub(crate) fn assess("));
    assert!(!code.contains("pub fn assess("));
    let before = code.split("pub struct Assessment {").next().unwrap();
    let declaration: Vec<&str> = before.lines().rev().take(2).collect();
    assert!(
        declaration.contains(&"#[derive(Debug, Clone, PartialEq)]"),
        "no Default or other constructor may be derived: {declaration:?}"
    );
    let body = code
        .split("pub struct Assessment {")
        .nth(1)
        .unwrap()
        .split('}')
        .next()
        .unwrap();
    assert!(
        !body.contains("pub "),
        "the outcomes must stay private: {body}"
    );
}

#[test]
fn production_verification_cannot_bypass_the_process_wide_reader_limit() {
    // A text tripwire, not a proof. The only public way to verify is `verify_in`, which passes
    // the one process-wide limit; the parameterised version is private; and the only place
    // that makes a limit in production code is the function that makes the shared one.
    let sandbox = source_files()
        .into_iter()
        .find(|(name, _)| name == "sandbox.rs")
        .unwrap()
        .1;
    let code = production(&sandbox);
    assert!(code.contains("fn verify_in_with("));
    assert!(!code.contains("pub fn verify_in_with("));
    assert!(code.contains("verify_in_with(sandbox, probe_exe, base, &process_limit())"));
    assert_eq!(
        code.matches("DrainLimit::new(").count(),
        1,
        "a limit is made in one place only"
    );
    assert!(code.contains("LIMIT.get_or_init(|| DrainLimit::new(MAX_OUTSTANDING_DRAINS))"));
}

#[test]
fn descriptor_calls_and_the_authorization_objects_stay_where_they_were_reviewed() {
    // A tripwire for Task 9, Slice 3A, not enforcement: Rust's privacy is what stops other
    // modules from building these objects; this notices the ordinary spellings moving.
    // `rustix` (descriptor-relative calls) is used only by admission and the executor, and only
    // the executor reads a directory.
    assert_only_in("rustix::", &["workspace.rs", "fs_exec.rs"]);
    assert_only_in("Dir::new", &["fs_exec.rs"]);
    assert_only_in("openat(", &["workspace.rs", "fs_exec.rs"]);
    // The permit and the executable authorization are built only by the policy module, and the
    // receipt only by the audit log, after a confirmed allow record. A struct literal is
    // `Name {` not preceded by `struct `, `impl `, `for `, `&` or `-> ` (a declaration or a type), nor
    // by a letter, digit or `_` (part of a longer name: Slice 3B-1's `ReadAllowReceipt {` is not
    // an `AllowReceipt {`).
    let builds = |text: &str, name: &str| {
        let literal = format!("{name} {{");
        text.match_indices(&literal)
            .filter(|(at, _)| {
                let before = &text[..*at];
                let joined = before
                    .chars()
                    .next_back()
                    .is_some_and(|c| c.is_alphanumeric() || c == '_');
                !joined
                    && !["struct ", "impl ", "for ", "&", "-> "]
                        .iter()
                        .any(|prefix| before.ends_with(prefix))
            })
            .count()
    };
    for (name, home, count) in [
        ("ListRootPermit", "fs_policy.rs", 1),
        ("AuthorizedListRoot", "fs_policy.rs", 1),
        ("AllowReceipt", "audit.rs", 1),
        // Slice 3B-1.
        ("ReadFilePermit", "fs_policy.rs", 1),
        ("AuthorizedReadFile", "fs_policy.rs", 1),
        ("ReadAllowReceipt", "audit.rs", 1),
        ("AdmittedFile", "workspace.rs", 1),
        // Slice 3C-1 (C12): the write-admitted file, made only by write admission.
        ("WritableFile", "workspace.rs", 1),
    ] {
        for (file, text) in source_files() {
            let expected = if file == home { count } else { 0 };
            assert_eq!(builds(&text, name), expected, "{name} built in {file}");
        }
    }
    // The real executor is chosen in one place, outside the tests.
    let agent = source_files()
        .into_iter()
        .find(|(name, _)| name == "agent.rs")
        .unwrap()
        .1;
    assert_eq!(production(&agent).matches("exec: list_root").count(), 1);
    // Slice 3B-1: so is the real reader, and only the reader reads file contents (`pread` of the
    // descriptor kept at admission).
    assert_eq!(
        production(&agent).matches("read_exec: read_file").count(),
        1
    );
    assert_only_in("pread(", &["fs_exec.rs"]);
    assert_only_in("fcntl_setfl(", &["workspace.rs"]);
    // Slice 3A Round 1, P2-3: one session state per session, made only by the agent loop, so
    // the one-listing allowance is never reset; and the policy is evaluated only there.
    for (file, text) in source_files() {
        let (sessions, decisions) = if file == "agent.rs" { (1, 1) } else { (0, 0) };
        let text = production(&text);
        assert_eq!(text.matches("FsSession::new(").count(), sessions, "{file}");
        // Slice 3B-1: the session with a read grant, likewise.
        assert_eq!(
            text.matches("FsSession::with_grants(").count(),
            sessions,
            "{file}"
        );
        assert_eq!(text.matches("decide(&mut").count(), decisions, "{file}");
    }
}

#[test]
fn the_filesystem_code_opens_read_only_and_never_writes_moves_or_follows_by_path() {
    // A tripwire, not a proof: the spellings that would add writing, creating, moving, removing,
    // changing ownership or permissions, changing the working directory, or reaching a
    // descriptor through a `/dev/fd` path. None may appear in the production code of the
    // modules that touch the workspace. The one exception (Slice 3C-1, C12): `WRONLY`, exactly
    // once, in `workspace.rs`, checked by `the_one_write_only_open_is_the_reviewed_one` below.
    for file in ["workspace.rs", "fs_exec.rs", "fs_policy.rs"] {
        let text = source_files()
            .into_iter()
            .find(|(name, _)| name == file)
            .unwrap()
            .1;
        let code = production(&text);
        let code = if file == "workspace.rs" {
            // Take out the one reviewed occurrence; any other `WRONLY` is still found below.
            code.replacen(WRITE_ONLY_OPEN, "", 1)
        } else {
            code.to_owned()
        };
        for token in [
            "WRONLY",
            "RDWR",
            "CREATE",
            "TRUNC",
            "APPEND",
            "unlinkat",
            "renameat",
            "mkdirat",
            "linkat",
            "symlinkat",
            "fchmod",
            "fchown",
            "chmod",
            "chown",
            "chdir",
            "fchdir",
            "/dev/fd",
            "readlink",
            "read_to",
            "File::open",
            "OpenOptions",
            "Command::",
            "set_current_dir",
        ] {
            assert!(
                !code.contains(token),
                "{token} appears in the production code of {file}"
            );
        }
    }
}

/// The one write-only open in Assay's production code (Slice 3C-1, C12), exactly as reviewed:
/// write-only, no-follow, non-blocking, no controlling terminal, close-on-exec; never create,
/// truncate, append or read-write.
const WRITE_ONLY_OPEN: &str =
    "OFlags::WRONLY | OFlags::NOFOLLOW | OFlags::NONBLOCK | OFlags::NOCTTY | OFlags::CLOEXEC;";

#[test]
fn the_one_write_only_open_is_the_reviewed_one() {
    // Slice 3C-1 (C12, Addendum D2.3). A count is only a tripwire, so this also pins the
    // whole flag expression, where it is used, and what can reach the descriptor it makes.
    // The behaviour behind it (the flags the descriptor really has, an unchanged file, and every
    // write proposal denied) is tested in `src/workspace.rs`, `src/agent.rs` and
    // `tests/fs_write_grant.rs`.
    let files = source_files();
    let production_of = |file: &str| -> String {
        production(&files.iter().find(|(name, _)| name == file).unwrap().1).to_owned()
    };
    // `WRONLY` occurs in production code exactly once, in workspace.rs, in this expression.
    for (file, text) in &files {
        let expected = usize::from(file == "workspace.rs");
        assert_eq!(
            production(text).matches("WRONLY").count(),
            expected,
            "WRONLY in the production code of {file}"
        );
    }
    let workspace = production_of("workspace.rs");
    assert_eq!(workspace.matches(WRITE_ONLY_OPEN).count(), 1);
    // ...and those flags are what the one write-admission `openat` is given.
    let at = workspace.find(WRITE_ONLY_OPEN).unwrap();
    let after = &workspace[at..];
    let open = after.find("openat(").unwrap();
    assert!(
        after[open..].starts_with("openat(&folder, name, flags, Mode::empty())"),
        "the write-only flags are not what the next openat is given"
    );
    assert!(
        after[..open].trim_start_matches(WRITE_ONLY_OPEN).trim() == "let file = match",
        "something comes between the flags and their openat"
    );
    // Positioned writes, truncation and sync are in no production file (C12).
    for (file, text) in &files {
        for token in ["pwrite(", "ftruncate(", "fsync("] {
            assert!(
                !production(text).contains(token),
                "{token} appears in the production code of {file}"
            );
        }
    }
    // No standard-library or other route to writing a file, in the modules that touch the
    // workspace.
    for file in ["workspace.rs", "fs_exec.rs", "fs_policy.rs", "agent.rs"] {
        let code = production_of(file);
        for token in [
            "write_at(",
            "write_all_at(",
            "set_len(",
            "pwritev",
            "write_exec",
            "from_raw_fd",
            "as_raw_fd",
            "into_raw_fd",
        ] {
            assert!(
                !code.contains(token),
                "{token} in the production code of {file}"
            );
        }
    }
    // The write descriptor is reachable from nowhere: its private field is named twice in
    // production code (the declaration and the one construction), both in workspace.rs, and
    // nowhere else at all; `WritableFile` offers only `id` and `workspace_id` publicly, and
    // `admitted_from` (a yes or no) inside the crate.
    for (file, text) in &files {
        let expected = if file == "workspace.rs" { 2 } else { 0 };
        assert_eq!(
            production(text).matches("_descriptor").count(),
            expected,
            "_descriptor in the production code of {file}"
        );
    }
    let methods = workspace
        .split("impl WritableFile {")
        .nth(1)
        .unwrap()
        .split("\n}\n")
        .next()
        .unwrap();
    let names: Vec<&str> = methods
        .match_indices("pub fn ")
        .map(|(at, _)| methods[at + 7..].split('(').next().unwrap())
        .collect();
    assert_eq!(names, ["id", "workspace_id"]);
    // Round 1, P2-1: the one crate-visible method says which read admission it was made from,
    // and returns only that answer.
    assert_eq!(
        methods
            .matches("pub(crate) fn admitted_from(&self, read: &AdmittedFile) -> bool {")
            .count(),
        1,
        "{methods}"
    );
    assert_eq!(methods.matches("fn ").count(), 3, "{methods}");
    // The policy never learns of the write grant, so it cannot allow a write: fs_policy.rs
    // names neither the type nor the grant, and still maps every write proposal to its denial.
    let policy = production_of("fs_policy.rs");
    for token in [
        "WritableFile",
        "write_grant",
        "WriteGrantRecording",
        "AllowWrite",
        "WriteFilePermit",
    ] {
        assert!(!policy.contains(token), "{token} in fs_policy.rs");
    }
    assert_eq!(
        policy
            .matches("Action::WriteFile { .. } => deny(NO_OPERATION, DENY_WRITE),")
            .count(),
        1
    );
    assert_eq!(policy.matches("Action::WriteFile").count(), 1);
    // In agent.rs the write grant is only an identity: the type is named only to take its
    // `id`, and the only things done with `write_grant` are recording it and saying what became
    // of that record (Round 2, P2-R2-3: `Unconfirmed` from the attempt, `Confirmed` after it).
    let agent = production_of("agent.rs");
    assert_eq!(agent.matches("record_fs_write_grant(").count(), 1);
    assert_eq!(
        agent
            .matches("fs.write_grant = write.map(|(write, recording)| WriteGrant {")
            .count(),
        1
    );
    assert_eq!(agent.matches("id: write.id(),").count(), 1);
    assert_eq!(agent.matches("*written.recording = ").count(), 2);
    assert_eq!(
        agent
            .matches("*written.recording = WriteGrantRecording::Unconfirmed;")
            .count(),
        1
    );
    assert_eq!(
        agent
            .matches("*written.recording = WriteGrantRecording::Confirmed;")
            .count(),
        1
    );
    // Round 3, P2-R3-2: the public entry point resets the caller's state, once, and that is the
    // only other assignment to it.
    assert_eq!(agent.matches("*recording = ").count(), 1);
    assert_eq!(
        agent
            .matches("*recording = WriteGrantRecording::NotAttempted;")
            .count(),
        1
    );
}
