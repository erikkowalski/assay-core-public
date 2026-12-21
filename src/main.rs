//! The `assay` command-line tool.
//!
//!     assay run --model local --prompt "Explain TCP half-close" [--config assay.json]
//!     assay compare --models local,other --prompt "Explain TCP half-close" [--config assay.json]
//!     assay agent --model local --task "Fix the bug" --dry-run [--config assay.json]
//!     assay agent --model local --task "Look around" --workspace DIR --allow list-root [--config assay.json]
//!     assay agent --model local --task "Read notes.txt" --workspace DIR --allow-read notes.txt [--allow list-root] [--config assay.json]
//!     assay offline-check
//!
//! Exit codes: 0 completed, 1 denied or failed (including audit failures),
//! 2 bad arguments or config, 130 cancelled with Ctrl-C.
//!
//! `agent --dry-run` is EXPERIMENTAL: it talks to the model in the action protocol and
//! simulates every answer; nothing is ever executed. Exit codes: 0 the model finished,
//! 1 any other end or an audit problem, 2 bad arguments, 130 cancelled.
//!
//! `agent --workspace DIR --allow list-root` is EXPERIMENTAL (Task 9, Slice 3A): the same
//! conversation, except that the model's `{"action":"list_files","path":"."}` may list the top
//! level of DIR once, for the operator's eyes only. Same exit codes; a refused workspace is 1.
//!
//! `agent --workspace DIR --allow-read FILE` is EXPERIMENTAL (Task 9, Slice 3B-1): the model's
//! `read_file` of exactly FILE (a path relative to DIR) may read that one file once, for the
//! operator's eyes only; `--allow list-root` may be given too. Same exit codes: an exit of 0
//! means the model finished, not that the read succeeded (the summary says how it ended). A
//! refused workspace or file is 1.
//!
//! `offline-check` tests the subprocess sandbox restriction by restriction: 0 every required
//! restriction verified, 1 a restriction failed, evidence is missing, an error occurred or the
//! report could not be written in full, 3 everything that ran passed but some restrictions are
//! NOT PROVEN (today's normal result), 2 bad arguments. `offline-probe` and `offline-probe-net` are internal: the programs
//! `offline-check` runs inside the sandbox; they are not for people.

use assay_core::agent::{
    AgentEnd, AgentError, AgentLimits, AgentReport, DisclosureReport, LateStop,
    WriteGrantRecording, describe_report, run_agent, run_agent_in_workspace,
    run_agent_with_disclosure, run_agent_with_read, run_agent_with_write_grant,
};
use assay_core::audit::{AuditLog, FsOutcomeKind};
use assay_core::compare::{
    CompareError, CompareReport, MAX_MODELS, MIN_MODELS, Status, compare, format_report,
};
use assay_core::config::Config;
use assay_core::disclosure::{DisclosureGrant, MAX_DISCLOSURE_REQUEST_BYTES, RecipientBinding};
use assay_core::model_client::{Dial, Timeouts};
use assay_core::run::{Outcome, RunError, run};
use assay_core::workspace::{
    AdmittedFile, GrantedPath, ProtectedResources, Workspace, WritableFile,
};
use std::future::Future;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use tokio::io::{AsyncWrite, AsyncWriteExt};

const USAGE: &str = "usage: assay run --model NAME --prompt TEXT [--config PATH]";
const COMPARE_USAGE: &str =
    "       assay compare --models NAME,NAME[,NAME[,NAME]] --prompt TEXT [--config PATH]";
const AGENT_USAGE: &str = "       assay agent --model NAME --task TEXT --dry-run [--config PATH]   (experimental)
       assay agent --model NAME --task TEXT --workspace DIR --allow list-root [--config PATH]   (experimental)
       assay agent --model NAME --task TEXT --workspace DIR --allow-read FILE [--allow list-root] [--disclose-read-to NAME] [--config PATH]   (experimental)
       assay agent --model NAME --task TEXT --workspace DIR --allow-read FILE --disclose-read-to NAME --allow-write FILE [--allow list-root] [--config PATH]   (experimental; writing is not available)";
const OFFLINE_USAGE: &str = "       assay offline-check";

struct Args {
    config: PathBuf,
    model: String,
    prompt: String,
}

struct AgentArgs {
    config: PathBuf,
    model: String,
    task: String,
    mode: AgentMode,
}

/// Which kind of agent session the operator asked for. There is no default: one of the two
/// must be named in full, and a workspace that is refused never falls back to a dry run.
#[derive(Debug, PartialEq)]
enum AgentMode {
    /// `--dry-run`: nothing is executed.
    DryRun,
    /// `--workspace DIR --allow list-root`: DIR may be listed once (Task 9, Slice 3A).
    Workspace(PathBuf),
    /// `--workspace DIR --allow-read FILE [--allow list-root] [--disclose-read-to NAME]`: FILE
    /// may be read once, and DIR listed once if `list_root` (Task 9, Slice 3B-1). With
    /// `disclose_to` (Slice 3B-2), the read's text may be sent to that model, which is always
    /// the session's own `--model` (checked when parsing).
    ///
    /// `write` (Slice 3C-1): `--allow-write FILE` was also given, naming exactly the same path
    /// as `--allow-read`, with `--disclose-read-to` (both checked when parsing). The file is then
    /// admitted for writing too and the grant recorded, but **writing is not available**: every
    /// write proposal is refused.
    Read {
        workspace: PathBuf,
        list_root: bool,
        file: GrantedPath,
        disclose_to: Option<String>,
        write: bool,
    },
}

struct CompareArgs {
    config: PathBuf,
    models: Vec<String>,
    prompt: String,
}

enum Command {
    Run(Args),
    Compare(CompareArgs),
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("offline-check") => return offline_check_command(&args[1..]),
        Some("offline-probe") => return offline_probe_command(&args[1..]),
        Some("offline-probe-net") => return offline_probe_net_command(&args[1..]),
        Some("agent") => {
            return match parse_agent_args(args.into_iter()) {
                Ok(args) => agent_command(&args),
                Err(message) => {
                    report(&message);
                    report(AGENT_USAGE);
                    ExitCode::from(2)
                }
            };
        }
        _ => {}
    }
    let command = if args.first().map(String::as_str) == Some("compare") {
        parse_compare_args(args.into_iter()).map(Command::Compare)
    } else {
        parse_args(args.into_iter()).map(Command::Run)
    };
    match command {
        Ok(Command::Run(args)) => run_command(&args),
        Ok(Command::Compare(args)) => compare_command(&args),
        Err(message) => {
            report(&message);
            report(USAGE);
            report(COMPARE_USAGE);
            report(AGENT_USAGE);
            report(OFFLINE_USAGE);
            ExitCode::from(2)
        }
    }
}

/// Everything both commands need before they start: the config, the audit log and the
/// async runtime. The error is the exit code to stop with (already reported).
fn start(config_path: &Path) -> Result<(Config, AuditLog, tokio::runtime::Runtime), ExitCode> {
    let config = match Config::load(config_path) {
        Ok(config) => config,
        Err(error) => {
            report(&error.to_string());
            return Err(ExitCode::from(2));
        }
    };
    // No audit log means no decision can be recorded, so nothing may run.
    let audit = match AuditLog::open(&config.audit_log) {
        Ok(audit) => audit,
        Err(error) => {
            report(&format!("refused: {error}"));
            return Err(ExitCode::from(1));
        }
    };
    let runtime = match tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
    {
        Ok(runtime) => runtime,
        Err(error) => {
            report(&format!("cannot start the async runtime: {error}"));
            return Err(ExitCode::from(1));
        }
    };
    Ok((config, audit, runtime))
}

fn run_command(args: &Args) -> ExitCode {
    let (config, mut audit, runtime) = match start(&args.config) {
        Ok(started) => started,
        Err(code) => return code,
    };

    let result = runtime.block_on(async {
        let mut out = tokio::io::stdout();
        // One Ctrl-C listener for the whole run, so Ctrl-C is still heard after the
        // answer has finished (see `finish_line`).
        let cancel = ctrl_c();
        tokio::pin!(cancel);
        // Installed before the first audit write, so Ctrl-C is never left to the operating
        // system's default (which would kill the process in the middle of a write).
        if listen_now(cancel.as_mut()) {
            return None;
        }
        let result = run(
            &config,
            &mut audit,
            &args.model,
            &args.prompt,
            &Timeouts::DEFAULT,
            &mut out,
            &mut cancel,
        )
        .await;
        if matches!(result, Ok(Outcome::Completed { .. })) {
            finish_line(&mut out, &mut cancel).await;
        }
        Some(result)
    });
    // Don't wait for background work: if stdout is a pipe nobody reads, a write may be
    // stuck forever, and waiting for it would undo the cancellation. The same goes for an
    // audit write stuck in the file system: its helper thread is left behind (the write is
    // not cancelled) and ends with the process.
    runtime.shutdown_background();

    let Some(result) = result else {
        report("cancelled before anything was recorded");
        return ExitCode::from(130);
    };
    if let Some(message) = message(&result) {
        report(&message);
    }
    ExitCode::from(exit_code(&result))
}

fn compare_command(args: &CompareArgs) -> ExitCode {
    let (config, mut audit, runtime) = match start(&args.config) {
        Ok(started) => started,
        Err(code) => return code,
    };
    let done = runtime.block_on(async {
        let cancel = ctrl_c();
        tokio::pin!(cancel);
        // Installed before the first audit write (see `run_command`).
        if listen_now(cancel.as_mut()) {
            return None;
        }
        // The one place stderr is written asynchronously: progress lines during the run.
        let mut progress = tokio::io::stderr();
        let result = compare(
            &config,
            &mut audit,
            &args.models,
            &args.prompt,
            &Timeouts::DEFAULT,
            &mut progress,
            &mut cancel,
        )
        .await;
        let printed = match &result {
            // After a cancel nothing more is printed.
            Ok(report) if !report.cancelled => {
                print_report(
                    &mut tokio::io::stdout(),
                    &format_report(report),
                    &mut cancel,
                )
                .await
            }
            _ => Printed::NothingToPrint,
        };
        Some((result, printed))
    });
    // As in `run`: don't wait for work that may be stuck on a blocked stdout or stderr, or
    // on an audit write stuck in the file system (that write is not cancelled; its helper
    // thread is left behind and ends with the process).
    runtime.shutdown_background();
    let Some((result, printed)) = done else {
        report("cancelled before anything was recorded");
        return ExitCode::from(130);
    };

    match &result {
        Err(error) => report(&error.to_string()),
        Ok(done) => {
            if done.cancelled {
                report("cancelled");
            }
            if done.unrecorded_outcomes > 0 {
                report(&format!(
                    "{} outcome(s) could not be confirmed in the audit log{}",
                    done.unrecorded_outcomes,
                    done.first_outcome_error
                        .as_ref()
                        .map(|why| format!(" (first problem: {why})"))
                        .unwrap_or_default()
                ));
            }
        }
    }
    match &printed {
        Printed::Cancelled => report("cancelled while printing the answers"),
        Printed::WriteFailed(error) => report(&format!("cannot write the answers: {error}")),
        Printed::Done | Printed::NothingToPrint => {}
    }
    ExitCode::from(compare_exit_code(&result, &printed))
}

/// How the final printing of a compare ended.
enum Printed {
    Done,
    /// Ctrl-C arrived before everything was written.
    Cancelled,
    WriteFailed(io::Error),
    /// The compare was refused or cancelled, so there was nothing to print.
    NothingToPrint,
}

/// Prints the report, raced against Ctrl-C because a write to a pipe nobody reads can
/// block forever.
async fn print_report(
    out: &mut (dyn AsyncWrite + Unpin),
    text: &str,
    cancel: impl Future<Output = ()>,
) -> Printed {
    tokio::select! {
        biased;
        () = cancel => Printed::Cancelled,
        result = async {
            out.write_all(text.as_bytes()).await?;
            out.flush().await
        } => match result {
            Ok(()) => Printed::Done,
            Err(error) => Printed::WriteFailed(error),
        },
    }
}

/// The exit code for each way a compare can end. An audit failure always wins (an
/// answer that isn't on record is never a success). Ctrl-C during the final printing is
/// 130, unlike `run`'s final newline: there the answer had already been shown, here the
/// printing is the only time any answer is shown.
fn compare_exit_code(result: &Result<CompareReport, CompareError>, printed: &Printed) -> u8 {
    let Ok(report) = result else {
        return 1;
    };
    if report.unrecorded_outcomes > 0 {
        1
    } else if report.cancelled || matches!(printed, Printed::Cancelled) {
        130
    } else if matches!(printed, Printed::WriteFailed(_))
        || report
            .models
            .iter()
            .any(|model| matches!(model.status, Status::Denied { .. } | Status::Failed { .. }))
    {
        1
    } else {
        0
    }
}

/// Ends the answer's line with a newline. Even this one byte can block if stdout is a
/// pipe nobody reads, so it is raced against Ctrl-C too. The request is already
/// recorded as completed by now, so the exit code stays 0 either way.
async fn finish_line(out: &mut (dyn AsyncWrite + Unpin), cancel: impl Future<Output = ()>) {
    tokio::select! {
        biased;
        () = cancel => {}
        () = async {
            let _ = out.write_all(b"\n").await;
            let _ = out.flush().await;
        } => {}
    }
}

/// The exit code for each way a run can end. Kept separate so it can be unit-tested.
fn exit_code(result: &Result<Outcome, RunError>) -> u8 {
    match result {
        Ok(Outcome::Completed { .. }) => 0,
        Ok(Outcome::Cancelled { .. }) => 130,
        Ok(Outcome::Denied { .. } | Outcome::Failed { .. }) => 1,
        // Includes an answer whose outcome could not be recorded: never a success.
        Err(_) => 1,
    }
}

/// The message for stderr, if any. Nothing goes to stdout here, because stdout may be
/// the thing that is blocked.
fn message(result: &Result<Outcome, RunError>) -> Option<String> {
    match result {
        Ok(Outcome::Completed { .. }) => None,
        Ok(Outcome::Cancelled { .. }) => Some("cancelled".to_owned()),
        Ok(Outcome::Denied { reason }) => Some(format!("denied: {reason}")),
        Ok(Outcome::Failed { reason, .. }) => Some(format!("failed: {reason}")),
        Err(error) => Some(error.to_string()),
    }
}

/// `assay agent`: EXPERIMENTAL. One conversation with one model in the action protocol.
/// `--dry-run` answers every valid request with "not executed"; nothing is read, written or
/// run. `--workspace DIR --allow list-root` first admits DIR (`workspace::admit`, refusing
/// with exit 1 before any session record), then lets the model's `list_files` of `"."` list it
/// once, shown here and never sent to the model. `--allow-read FILE` (Slice 3B-1) also admits
/// FILE in DIR (`Workspace::admit_file`: opened and checked, not read), then lets the model's
/// `read_file` of exactly FILE read it once, shown here and never sent to the model.
/// `--disclose-read-to NAME` (Slice 3B-2) lets that read's text also go to the session's own
/// model in the requests that follow it; the grant is checked against the configuration first
/// (`DisclosureGrant::for_session`), refusing with exit 1 before any session record. None of
/// these establishes that Offline Mode's security boundary is complete or approved.
fn agent_command(args: &AgentArgs) -> ExitCode {
    let (config, mut audit, runtime) = match start(&args.config) {
        Ok(started) => started,
        Err(code) => return code,
    };
    let grant = match &args.mode {
        AgentMode::Read {
            disclose_to: Some(recipient),
            ..
        } => match DisclosureGrant::for_session(&config, &args.model, recipient) {
            Ok(grant) => Some(grant),
            Err(refused) => {
                report(&refused.to_string());
                report("no session record was written and nothing was connected");
                return ExitCode::from(1);
            }
        },
        _ => None,
    };
    if let Some(grant) = &grant {
        report(DISCLOSURE_STATEMENT);
        report(&describe_recipient(grant.recipient()));
    }
    report(match &args.mode {
        AgentMode::DryRun => {
            "agent --dry-run is EXPERIMENTAL: it only simulates. No file is read or written and no command is run, whatever the model asks. It does not mean Offline Mode's security boundary is complete or approved."
        }
        AgentMode::Workspace(_) => {
            "agent --workspace is EXPERIMENTAL: the model may ask to list the top level of the workspace, once. The names are shown here only and never sent to the model. Nothing is read, written or run. It does not mean Offline Mode's security boundary is complete or approved."
        }
        AgentMode::Read {
            write: true,
            list_root: false,
            ..
        } => WRITE_GRANT_NOTICE,
        AgentMode::Read { write: true, .. } => WRITE_GRANT_NOTICE_WITH_LISTING,
        AgentMode::Read {
            disclose_to: Some(_),
            list_root: false,
            ..
        } => {
            "agent --workspace --allow-read --disclose-read-to is EXPERIMENTAL: the model may ask to read the one file named by --allow-read, once. Its text is shown here and, as stated above, may be sent to the model. Nothing is written or run. It does not mean Offline Mode's security boundary is complete or approved."
        }
        AgentMode::Read {
            disclose_to: Some(_),
            ..
        } => {
            "agent --workspace --allow-read --disclose-read-to is EXPERIMENTAL: the model may ask to read the one file named by --allow-read, once, and to list the top level of the workspace, once. The file's text is shown here and, as stated above, may be sent to the model; the listing is shown here only and never sent to the model. Nothing is written or run. It does not mean Offline Mode's security boundary is complete or approved."
        }
        AgentMode::Read {
            list_root: false, ..
        } => {
            "agent --workspace --allow-read is EXPERIMENTAL: the model may ask to read the one file named by --allow-read, once. Its text is shown here only and never sent to the model. Nothing is written or run. It does not mean Offline Mode's security boundary is complete or approved."
        }
        AgentMode::Read { .. } => {
            "agent --workspace --allow-read is EXPERIMENTAL: the model may ask to read the one file named by --allow-read, once, and to list the top level of the workspace, once. What is read or listed is shown here only and never sent to the model. Nothing is written or run. It does not mean Offline Mode's security boundary is complete or approved."
        }
    });
    // Slice 3C-1 Round 2, P2-R2-3: what became of the write grant record, kept outside the
    // session's result so a later error cannot erase a confirmation. For reporting only.
    let mut recording = WriteGrantRecording::NotAttempted;
    let result = runtime.block_on(async {
        let mut out = tokio::io::stdout();
        let cancel = ctrl_c();
        tokio::pin!(cancel);
        // Installed before the first audit write, as in `run`.
        if listen_now(cancel.as_mut()) {
            return Started::Cancelled;
        }
        let write = matches!(args.mode, AgentMode::Read { write: true, .. });
        let (path, file) = match &args.mode {
            AgentMode::DryRun => {
                return Started::Ran(Box::new(
                    run_agent(
                        &config,
                        &mut audit,
                        &args.model,
                        &args.task,
                        &Timeouts::DEFAULT,
                        &Dial::Network,
                        &AgentLimits::DEFAULT,
                        &mut out,
                        &mut cancel,
                    )
                    .await,
                ));
            }
            AgentMode::Workspace(path) => (path, None),
            AgentMode::Read {
                workspace, file, ..
            } => {
                // Round 1, P1: the config file and audit log this program actually loaded and
                // opened, identified from their own descriptors before anything else happens.
                match ProtectedResources::of(&config, &audit) {
                    Ok(protect) => (workspace, Some((file.clone(), protect))),
                    Err(refused) => return Started::Refused(refused.to_string()),
                }
            }
        };
        let (workspace, admitted, writable) = match admit_workspace(
            path,
            file,
            write,
            &args.config,
            &config.audit_log,
            &mut cancel,
        )
        .await
        {
            Ok(admitted) => admitted,
            Err(refused) => return refused,
        };
        let Some(file) = admitted else {
            report(&format!(
                "workspace admitted: {} (device {}, inode {}); capability: list-root (list its top level once)",
                workspace.shown(),
                workspace.id().dev(),
                workspace.id().ino()
            ));
            return Started::Ran(Box::new(
                run_agent_in_workspace(
                    &config,
                    &mut audit,
                    &args.model,
                    &args.task,
                    &Timeouts::DEFAULT,
                    &Dial::Network,
                    &AgentLimits::DEFAULT,
                    &workspace,
                    &mut out,
                    &mut cancel,
                )
                .await,
            ));
        };
        let list_root = matches!(args.mode, AgentMode::Read { list_root: true, .. });
        report(&format!(
            "workspace admitted: {} (device {}, inode {}); capabilities: read-file (read one named file once){}{}",
            workspace.shown(),
            workspace.id().dev(),
            workspace.id().ino(),
            if list_root {
                ", list-root (list its top level once)"
            } else {
                ""
            },
            if grant.is_some() {
                ", disclose-read (send that file's text to the model)"
            } else {
                ""
            }
        ));
        if let Some(writable) = &writable {
            report(&admitted_for_writing(
                file.shown(),
                writable.id().dev(),
                writable.id().ino(),
            ));
        }
        report(&format!(
            "file admitted for reading: {} (device {}, inode {}, {} bytes): it was opened and its metadata checked, and none of it has been read; {}",
            file.shown(),
            file.id().dev(),
            file.id().ino(),
            file.size(),
            if grant.is_some() {
                "if the model asks for it and the read succeeds, its text is shown here and may be sent to the model in the requests that follow"
            } else {
                "if the model asks for it, its text is shown here only and never sent to the model"
            }
        ));
        if let (Some(grant), Some(writable)) = (&grant, &writable) {
            return Started::Ran(Box::new(
                run_agent_with_write_grant(
                    &config,
                    &mut audit,
                    &args.model,
                    &args.task,
                    &Timeouts::DEFAULT,
                    &Dial::Network,
                    &AgentLimits::DEFAULT,
                    &workspace,
                    list_root,
                    &file,
                    writable,
                    grant,
                    &mut recording,
                    &mut out,
                    &mut cancel,
                )
                .await,
            ));
        }
        if let Some(grant) = &grant {
            return Started::Ran(Box::new(
                run_agent_with_disclosure(
                    &config,
                    &mut audit,
                    &args.model,
                    &args.task,
                    &Timeouts::DEFAULT,
                    &Dial::Network,
                    &AgentLimits::DEFAULT,
                    &workspace,
                    list_root,
                    &file,
                    grant,
                    &mut out,
                    &mut cancel,
                )
                .await,
            ));
        }
        Started::Ran(Box::new(
            run_agent_with_read(
                &config,
                &mut audit,
                &args.model,
                &args.task,
                &Timeouts::DEFAULT,
                &Dial::Network,
                &AgentLimits::DEFAULT,
                &workspace,
                list_root,
                &file,
                &mut out,
                &mut cancel,
            )
            .await,
        ))
    });
    // As in `run`: don't wait for a stuck output, audit write, admission, listing or read.
    runtime.shutdown_background();

    let result = match result {
        Started::Ran(result) => *result,
        Started::Cancelled => {
            report("cancelled before anything was recorded");
            return ExitCode::from(130);
        }
        Started::Refused(message) => {
            report(&message);
            report(
                "no session record was written and nothing was connected (the audit log file itself may already have been opened or created)",
            );
            return ExitCode::from(1);
        }
    };
    match (&result, &args.mode) {
        (Ok(done), AgentMode::DryRun) => {
            report(&format!(
                "{} (dry run: nothing was executed)",
                describe_report(done)
            ));
            report(&format!(
                "requests: {}, valid actions parsed: {} (none executed), rejected replies: {}",
                done.requests, done.actions, done.rejections
            ));
        }
        (Ok(done), AgentMode::Workspace(_)) => {
            report(&describe_report(done));
            report(&format!(
                "requests: {}, valid actions parsed: {}, rejected replies: {}, workspace listing: {}",
                done.requests,
                done.actions,
                done.rejections,
                describe_listing(done)
            ));
        }
        (
            Ok(done),
            AgentMode::Read {
                list_root, write, ..
            },
        ) => {
            report(&describe_report(done));
            let listing = if *list_root {
                describe_listing(done)
            } else {
                "not granted".to_owned()
            };
            report(&format!(
                "requests: {}, valid actions parsed: {}, rejected replies: {}, workspace listing: {listing}, file read: {}",
                done.requests,
                done.actions,
                done.rejections,
                describe_read(done)
            ));
            if done.read_outcome != Some(FsOutcomeKind::Succeeded) {
                report(
                    "note: the exit status says how the session ended, not whether the file read succeeded",
                );
            }
            if let Some(disclosure) = &done.disclosure {
                for line in describe_disclosure(disclosure) {
                    report(&line);
                }
            }
            if *write {
                report(&write_grant_after(recording, &result));
            }
        }
        (Err(error), mode) => {
            report(&error.to_string());
            if matches!(mode, AgentMode::Read { write: true, .. }) {
                report(&write_grant_after(recording, &result));
            }
            if matches!(
                mode,
                AgentMode::Read {
                    disclose_to: Some(_),
                    ..
                }
            ) {
                report(
                    "file text disclosure: the session ended with an error, so no summary is given; the audit log's disclosure_decision and disclosure_outcome records say which requests were authorized to carry the file text and how each ended (an allow with no outcome after it may have been sent)",
                );
            }
        }
    }
    ExitCode::from(agent_exit_code(&result))
}

/// What is said before a session with a write grant (Slice 3C-1), **before admission** (Round
/// 1, P2-4): only that the grant was requested and what admission will check. Nothing has been
/// admitted or recorded yet, so neither is said. It does not say "Nothing is written": Assay's
/// replacement operation does not exist, but output the operator redirects into the file, or
/// another program, can still change it.
const WRITE_GRANT_NOTICE: &str = "agent --workspace --allow-read --disclose-read-to --allow-write is EXPERIMENTAL: the model may ask to read the one file named by --allow-read, once. Its text is shown here and, as stated above, may be sent to the model. Write grant requested: Assay will now check whether the file named by --allow-write can be admitted for writing (the same file as --allow-read, owned by you, not writable by its group or others, with no set-user-id or set-group-id bit, at most 32 KiB, one name), by opening it write-only; the grant is recorded only if that succeeds. Writing files is not available in this build: every write proposal will be refused. Assay's own file replacement does not exist yet; this says nothing about other programs, or output you redirect into the file. No command is run. It does not mean Offline Mode's security boundary is complete or approved.";

/// The same, with `--allow list-root`.
const WRITE_GRANT_NOTICE_WITH_LISTING: &str = "agent --workspace --allow-read --disclose-read-to --allow-write is EXPERIMENTAL: the model may ask to read the one file named by --allow-read, once, and to list the top level of the workspace, once. The file's text is shown here and, as stated above, may be sent to the model; the listing is shown here only and never sent to the model. Write grant requested: Assay will now check whether the file named by --allow-write can be admitted for writing (the same file as --allow-read, owned by you, not writable by its group or others, with no set-user-id or set-group-id bit, at most 32 KiB, one name), by opening it write-only; the grant is recorded only if that succeeds. Writing files is not available in this build: every write proposal will be refused. Assay's own file replacement does not exist yet; this says nothing about other programs, or output you redirect into the file. No command is run. It does not mean Offline Mode's security boundary is complete or approved.";

/// What is said once the write admission has succeeded (Round 1, P2-4), before the session: the
/// write-only open and its checks are done; the grant is **not yet** recorded (that happens
/// in the session, before its first request). The only no-modification statement is about
/// the admitted descriptor, which Assay never writes through; nothing is said about the file's
/// contents, which output redirected into it could already have changed.
fn admitted_for_writing(shown: &str, dev: u64, ino: u64) -> String {
    format!(
        "write-only descriptor admitted: {shown} (device {dev}, inode {ino}): the file was opened write-only and passed the write checks; the write grant is not recorded yet (it is recorded before the first request). File replacement remains unavailable: Assay never writes through this descriptor, and every write proposal will be refused"
    )
}

/// What is said about the write grant once the session is over (Round 1, P2-4; Round 2,
/// P2-R2-3), from what the session said became of its record (`WriteGrantRecording`), which a
/// later error does not erase:
///
/// - **confirmed:** "recorded and confirmed", and, if the session then ended with an error,
///   which later step failed, as a separate statement (the error itself is reported just
///   before);
/// - **attempted, not confirmed:** neither recorded nor absent: it may or may not be in the log;
/// - **not attempted:** not recorded, and why (the session stopped, or the error above came
///   first).
///
/// A visible `fs_grant` line is never taken as confirmation. Either way, no write proposal was
/// carried out by Assay, because there is no operation that could carry one out. Like every
/// line through `report`, this is best-effort: a blocked or closed stderr may lose it.
fn write_grant_after(
    recording: WriteGrantRecording,
    result: &Result<AgentReport, AgentError>,
) -> String {
    const UNAVAILABLE: &str =
        "File replacement remains unavailable: no write proposal was carried out by Assay";
    match (recording, result) {
        (WriteGrantRecording::Confirmed, Ok(_)) => {
            format!("write grant recorded and confirmed in the audit log. {UNAVAILABLE}")
        }
        (WriteGrantRecording::Confirmed, Err(error)) => format!(
            "write grant recorded and confirmed in the audit log. After that, {} failed (reported above); that later failure does not change the confirmed write grant record. {UNAVAILABLE}",
            failed_after_the_write_grant(error)
        ),
        (WriteGrantRecording::Unconfirmed, _) => format!(
            "write grant not confirmed: recording it was attempted, but its confirmation was not established (reported above), so it may or may not be in the audit log. {UNAVAILABLE}"
        ),
        (WriteGrantRecording::NotAttempted, Ok(_)) => format!(
            "write grant not recorded: the session stopped before its grants were recorded. {UNAVAILABLE}"
        ),
        (WriteGrantRecording::NotAttempted, Err(_)) => format!(
            "write grant not recorded: the session ended with the error above before recording it was attempted. {UNAVAILABLE}"
        ),
    }
}

/// The step an error after a confirmed write grant came from (Round 2, P2-R2-3), named from
/// the error itself, never assumed. The refusals before a session (no id, an unbound file,
/// protection or grant) cannot follow a confirmed write grant; they are named as checks.
fn failed_after_the_write_grant(error: &AgentError) -> &'static str {
    match error {
        AgentError::DisclosureGrantNotRecorded(_) => "recording the disclosure grant",
        AgentError::GrantNotRecorded(_) => "recording a grant",
        AgentError::DecisionNotRecorded(_) => "recording a request's decision",
        AgentError::OutcomeNotRecorded(_) => "recording a request's outcome",
        AgentError::ActionNotRecorded(_) => "recording a parsed action",
        AgentError::EndNotRecorded { .. } => "recording the session's end",
        AgentError::FsDecisionNotRecorded(_) => "recording a filesystem decision",
        AgentError::FsOutcomeNotRecorded(_) => "recording the listing's outcome",
        AgentError::ReadDecisionNotRecorded(_) => "recording the read's decision",
        AgentError::ReadOutcomeNotRecorded(_) => "recording the read's outcome",
        AgentError::DisclosureDecisionNotRecorded(_) => "recording a disclosure decision",
        AgentError::DisclosureOutcomeNotRecorded(_) => "recording a disclosure outcome",
        AgentError::IdUnavailable(_)
        | AgentError::ProtectionNotBound
        | AgentError::FileNotInWorkspace
        | AgentError::DisclosureNotBound
        | AgentError::WriteGrantNotBound => "a check before the session",
    }
}

/// What is said before a session with a disclosure grant (Slice 3B-2, approved wording).
const DISCLOSURE_STATEMENT: &str = "Experimental model disclosure is enabled for the specified file. If a matching read succeeds, up to 32 KiB of file text may be included in subsequent requests to the configured model and endpoint for the remainder of this session. The service may retain, log or forward the text. A loopback address does not establish local inference or authenticate the listening process. Model replies may reproduce the disclosed information.";

/// The recipient as configured (identifying metadata only; `report` sanitizes the line).
fn describe_recipient(recipient: &RecipientBinding) -> String {
    format!(
        "disclosure recipient: model {:?} (model identifier {:?}) at {}, endpoint path {}; each request that may carry the text is at most {} KiB, and needs its own recorded decision",
        recipient.name(),
        recipient.model(),
        recipient.target(),
        recipient.endpoint_path(),
        MAX_DISCLOSURE_REQUEST_BYTES / 1024
    )
}

/// The disclosure summary (Slice 3B-2): whether the text entered the history, how many requests
/// were authorized to carry it, and how those ended, kept apart. Never a bare "sent N".
fn describe_disclosure(disclosure: &DisclosureReport) -> Vec<String> {
    let mut lines = Vec::new();
    if !disclosure.bearing {
        lines.push(format!(
            "file text disclosure to {:?}: none (the text was never put in a request){}",
            disclosure.recipient,
            disclosure
                .denied
                .map(|reason| format!("; denied: {reason}"))
                .unwrap_or_default()
        ));
        return lines;
    }
    lines.push(format!(
        "file text disclosure to {:?}: requests authorized to carry it: {}; of those: not transmitted {}, possibly transmitted {}, exchange completed {}{}",
        disclosure.recipient,
        disclosure.authorized,
        disclosure.not_transmitted,
        disclosure.possibly_transmitted,
        disclosure.completed,
        disclosure
            .denied
            .map(|reason| format!("; a later request was denied: {reason}"))
            .unwrap_or_default()
    ));
    lines.push(
        "note: \"exchange completed\" means only that the request and its streamed reply finished; it says nothing about what the service did with the text. \"possibly transmitted\" means some, all or none of the request may have reached it".to_owned(),
    );
    lines
}

/// How the session's one read ended, for the summary line: the recorded outcome and, unless it
/// succeeded, its fixed reason.
/// If the session stopped after the outcome was recorded but before it was shown (Round 1, P2),
/// that is said too: the recorded outcome is unchanged and nothing was shown.
fn describe_read(done: &AgentReport) -> String {
    let outcome = match (done.read_outcome, done.read_reason) {
        (None, _) => "not attempted (none allowed)".to_owned(),
        (Some(outcome), Some(reason)) => format!("{} ({reason})", outcome.as_str()),
        (Some(outcome), None) => outcome.as_str().to_owned(),
    };
    if done.read_withheld {
        format!("{outcome}, not shown (the session stopped before it could be)")
    } else {
        outcome
    }
}

/// How the session's one listing ended, for the summary line, said the same way.
fn describe_listing(done: &AgentReport) -> String {
    let outcome = done
        .fs_outcome
        .map_or("not attempted (none allowed)", |outcome| outcome.as_str());
    if done.listing_withheld {
        format!("{outcome}, not shown (the session stopped before it could be)")
    } else {
        outcome.to_owned()
    }
}

/// How the start of an agent session went.
enum Started {
    /// Boxed: a report is large, and this is returned through `Result` (Slice 3B-2).
    Ran(Box<Result<AgentReport, AgentError>>),
    /// Ctrl-C before anything was recorded.
    Cancelled,
    /// The workspace or the file was refused (or could not be checked); no session record was
    /// written (the audit log file may already have been opened or created).
    Refused(String),
}

/// Admits the workspace and, if `file` is given, the file in it, on one helper thread (their
/// checks are ordinary blocking calls), bounded as a whole by `WORKSPACE_ADMIT_TIMEOUT` and
/// raced against Ctrl-C. Ctrl-C comes first. A refusal of either never falls back to another
/// mode. With `write` (Slice 3C-1), the same file is then admitted for writing too, in the same
/// helper and under the same bound; nothing is written.
async fn admit_workspace(
    path: &Path,
    file: Option<(GrantedPath, ProtectedResources)>,
    write: bool,
    config_path: &Path,
    audit_path: &Path,
    cancel: &mut std::pin::Pin<&mut impl Future<Output = ()>>,
) -> Result<(Workspace, Option<AdmittedFile>, Option<WritableFile>), Started> {
    use assay_core::workspace::{WORKSPACE_ADMIT_TIMEOUT, admit};
    let (path, config_path, audit_path) = (
        path.to_path_buf(),
        config_path.to_path_buf(),
        audit_path.to_path_buf(),
    );
    let checking = tokio::task::spawn_blocking(move || {
        let workspace = admit(&path, &config_path, &audit_path).map_err(|e| e.to_string())?;
        let admitted = match &file {
            Some((file, protect)) => Some(
                workspace
                    .admit_file(file, protect)
                    .map_err(|e| e.to_string())?,
            ),
            None => None,
        };
        let writable = match (&admitted, write) {
            (Some(admitted), true) => Some(
                workspace
                    .admit_write_file(admitted)
                    .map_err(|e| e.to_string())?,
            ),
            _ => None,
        };
        Ok::<_, String>((workspace, admitted, writable))
    });
    tokio::select! {
        biased;
        () = cancel.as_mut() => Err(Started::Cancelled),
        checked = tokio::time::timeout(WORKSPACE_ADMIT_TIMEOUT, checking) => match checked {
            Ok(Ok(Ok(admitted))) => Ok(admitted),
            Ok(Ok(Err(refused))) => Err(Started::Refused(refused)),
            Ok(Err(_)) => Err(Started::Refused("refused: the workspace check stopped unexpectedly".to_owned())),
            Err(_) => Err(Started::Refused("refused: the workspace could not be checked in time".to_owned())),
        },
    }
}

/// 0 only if the model finished, its `agent_end` record was confirmed (an `Ok` means it was)
/// and the look after that found neither the deadline passed nor Ctrl-C waiting; 130 if
/// cancelled (also when Ctrl-C was waiting after a confirmed `finished`); 1 for everything
/// else, including every audit problem and an end record that could not be confirmed.
fn agent_exit_code(result: &Result<AgentReport, AgentError>) -> u8 {
    match result {
        Ok(done) => match (&done.end, done.late_stop) {
            (AgentEnd::Finished { .. }, None) => 0,
            (AgentEnd::Finished { .. }, Some(LateStop::Cancelled)) | (AgentEnd::Cancelled, _) => {
                130
            }
            _ => 1,
        },
        Err(_) => 1,
    }
}

/// Every option `assay agent` recognizes. None of them may be taken as another option's value.
///
/// Slice 3C-1 added `--allow-write`, so that word, which another option used to accept as its
/// value (for example `--task --allow-write`), is now refused there: the one compatibility
/// exception of the slice (P3-1).
const AGENT_OPTIONS: [&str; 9] = [
    "--dry-run",
    "--config",
    "--model",
    "--task",
    "--workspace",
    "--allow",
    "--allow-read",
    "--disclose-read-to",
    "--allow-write",
];

fn parse_agent_args(mut args: impl Iterator<Item = String>) -> Result<AgentArgs, String> {
    if args.next().as_deref() != Some("agent") {
        return Err("expected the `agent` command".to_owned());
    }
    let mut config = None;
    let mut model = None;
    let mut task = None;
    let mut workspace = None;
    let mut allow = None;
    let mut allow_read = None;
    let mut disclose_to = None;
    let mut allow_write = None;
    let mut dry_run = false;
    while let Some(flag) = args.next() {
        let slot = match flag.as_str() {
            "--dry-run" => {
                if dry_run {
                    return Err("--dry-run given twice".to_owned());
                }
                dry_run = true;
                continue;
            }
            "--config" => &mut config,
            "--model" => &mut model,
            "--task" => &mut task,
            "--workspace" => &mut workspace,
            "--allow" => &mut allow,
            "--allow-read" => &mut allow_read,
            "--disclose-read-to" => &mut disclose_to,
            "--allow-write" => &mut allow_write,
            _ => return Err(format!("unknown option {flag}")),
        };
        if slot.is_some() {
            return Err(format!("{flag} given twice"));
        }
        let value = args.next().ok_or_else(|| format!("{flag} needs a value"))?;
        // A missing value must not swallow the next option: `--task --dry-run` would
        // otherwise drop the operator's dry-run choice (Slice 3A Round 1, P1-1).
        if AGENT_OPTIONS.contains(&value.as_str()) {
            return Err(if flag == "--allow-read" || flag == "--allow-write" {
                format!(
                    "{flag} needs a value, but the next argument is the option {value} (a file with that name cannot be granted)"
                )
            } else if flag == "--disclose-read-to" {
                format!(
                    "{flag} needs a value, but the next argument is the option {value} (it must name the --model)"
                )
            } else {
                format!(
                    "{flag} needs a value, but the next argument is the option {value} (for a folder with that name, write ./{value})"
                )
            });
        }
        *slot = Some(value);
    }
    // Slice 3C-1: a write grant needs every other grant named, and the same file, exactly.
    if let Some(write_path) = &allow_write {
        if dry_run {
            return Err(
                "--dry-run cannot be combined with --allow-write: choose one mode".to_owned(),
            );
        }
        if workspace.is_none() {
            return Err("--allow-write needs --workspace DIR".to_owned());
        }
        let Some(read_path) = &allow_read else {
            return Err(
                "--allow-write needs --allow-read naming the same file: a write grant never implies a read"
                    .to_owned(),
            );
        };
        if disclose_to.is_none() {
            return Err(
                "--allow-write needs --disclose-read-to naming the session's model".to_owned(),
            );
        }
        if write_path != read_path {
            return Err(
                "--allow-write must name exactly the same path as --allow-read, byte for byte (no other spelling of it)"
                    .to_owned(),
            );
        }
        let parsed = GrantedPath::parse(write_path).map_err(|error| error.to_string())?;
        if parsed.has_git_component() {
            return Err(
                "--allow-write refuses a path with a .git part (in any letter case)".to_owned(),
            );
        }
    }
    if disclose_to.is_some() && allow_read.is_none() {
        return Err(if dry_run {
            "--dry-run cannot be combined with --disclose-read-to: choose one mode".to_owned()
        } else {
            "--disclose-read-to needs --allow-read FILE: only a granted read can be disclosed (never a listing)".to_owned()
        });
    }
    let mode = match (dry_run, workspace, allow, allow_read) {
        (true, None, None, None) => AgentMode::DryRun,
        (true, _, _, _) => {
            return Err(
                "--dry-run cannot be combined with --workspace, --allow, --allow-read, --disclose-read-to or --allow-write: choose one mode"
                    .to_owned(),
            );
        }
        (false, Some(_), None, None) => {
            return Err(
                "--workspace needs --allow list-root or --allow-read FILE (or both): nothing is granted by default"
                    .to_owned(),
            );
        }
        (false, Some(workspace), allow, allow_read) => {
            if let Some(allow) = &allow
                && allow != "list-root"
            {
                return Err(
                    "--allow supports only list-root (list the workspace's top level once)"
                        .to_owned(),
                );
            }
            if workspace.is_empty() {
                return Err("--workspace needs a folder".to_owned());
            }
            match allow_read {
                None => AgentMode::Workspace(PathBuf::from(workspace)),
                Some(file) => AgentMode::Read {
                    workspace: PathBuf::from(workspace),
                    list_root: allow.is_some(),
                    file: GrantedPath::parse(&file).map_err(|error| error.to_string())?,
                    disclose_to: disclose_to.clone(),
                    write: allow_write.is_some(),
                },
            }
        }
        (false, None, Some(_), _) => return Err("--allow needs --workspace DIR".to_owned()),
        (false, None, None, Some(_)) => {
            return Err("--allow-read needs --workspace DIR".to_owned());
        }
        (false, None, None, None) => {
            return Err(
                "agent needs --dry-run, or --workspace DIR --allow list-root (or --allow-read FILE, or both)"
                    .to_owned(),
            );
        }
    };
    let model = model.ok_or("missing --model")?;
    // The only recipient a grant can name is the session's own model, named exactly: no other
    // model, no alias, no fallback.
    if let Some(recipient) = &disclose_to
        && *recipient != model
    {
        return Err(
            "--disclose-read-to must name the session's own model: the same name as --model, exactly"
                .to_owned(),
        );
    }
    Ok(AgentArgs {
        config: PathBuf::from(config.unwrap_or_else(|| "assay.json".to_owned())),
        model,
        task: task.ok_or("missing --task")?,
        mode,
    })
}

/// A plain file handle on this process's standard output. Unlike `io::stdout()`, writing to
/// it reports every error. (The standard library quietly treats "bad file descriptor" as
/// success for `io::stdout()`, which hides a stdout that was closed or opened read-only.)
#[cfg(unix)]
fn stdout_file() -> io::Result<std::fs::File> {
    use std::os::fd::AsFd;
    io::stdout()
        .as_fd()
        .try_clone_to_owned()
        .map(std::fs::File::from)
}

/// Writes the report, sanitized, and flushes it. Any write or flush error is returned: a
/// report that did not reach its reader in full is not a result.
#[cfg(unix)]
fn write_report(out: &mut impl Write, lines: &[String]) -> io::Result<()> {
    for line in lines {
        writeln!(out, "{}", assay_core::sanitize::sanitize(line))?;
    }
    out.flush()
}

/// The exit status once the report has been written: the status's own code, or 1 if the
/// report could not be written completely (even if the checks themselves came to `Partial`).
#[cfg(unix)]
fn report_exit_code(
    written: io::Result<()>,
    status: assay_core::sandbox::Status,
) -> assay_core::sandbox::Status {
    match written {
        Ok(()) => status,
        Err(_) => assay_core::sandbox::Status::Failed,
    }
}

/// `assay offline-check`: runs the sandbox self-test (`sandbox::verify`) and prints one
/// line per required restriction (PASS, FAIL, or NOT PROVEN). Exit 0 only if every required
/// restriction was verified; 3 if nothing that ran failed but some required restriction is
/// NOT PROVEN (a partial result, **not** a full pass: today's normal result); 1 if a
/// restriction failed, evidence is missing, an operational error occurred, the result was
/// inconclusive (including a missing sandbox), or the report could not be written to stdout
/// in full; 2 for arguments. It records nothing in the audit log and never contacts a model:
/// the only addresses it touches are its own loopback canaries, and only from inside the
/// sandbox, where they should be refused. It creates no shared-memory object and no file
/// outside its own temporary directory. Ctrl-C ends it at once (the operating system's
/// default; the probe is in the same process group and ends too), and its temporary directory
/// may then be left behind.
#[cfg(unix)]
fn offline_check_command(extra: &[String]) -> ExitCode {
    use assay_core::sandbox::{Sandbox, VerifyError, verify};
    if !extra.is_empty() {
        report("offline-check takes no arguments");
        report(OFFLINE_USAGE);
        return ExitCode::from(2);
    }
    // Taken first, before the self-test opens any descriptor of its own.
    let out = stdout_file();
    let result = match std::env::current_exe() {
        Ok(probe) => Sandbox::platform()
            .map_err(VerifyError::from)
            .and_then(|sandbox| verify(&sandbox, &probe)),
        Err(error) => Err(VerifyError::Setup(format!(
            "cannot find this program to use as the probe: {error}"
        ))),
    };
    if let Some(message) = offline_stderr_message(&result) {
        report(&message);
    }
    let (lines, status) = assay_core::sandbox::report_lines(&result);
    let written = out.and_then(|file| write_report(&mut io::BufWriter::new(file), &lines));
    if let Err(error) = &written {
        report(&offline_error_text(&format!(
            "offline-check could not write its report: {error}"
        )));
    }
    ExitCode::from(report_exit_code(written, status).exit_code())
}

/// An error detail from `offline-check` as one line of stderr. The detail can hold text from
/// outside the program (an operating-system message, a path, what a probe printed), so a line
/// break in it is written as an escape and cannot start what looks like a further line (a
/// `PASS`, say). Nothing is hidden: the error is still written in full, and the shared
/// sanitizer in `report` still makes the other control characters visible.
#[cfg(unix)]
fn offline_error_text(text: &str) -> String {
    assay_core::sandbox::one_line(text)
}

/// What `offline-check` writes to stderr for its result, if anything: the error, on one line.
/// A `Failed` result is not repeated there, because its checks are in the report itself.
#[cfg(unix)]
fn offline_stderr_message(
    result: &Result<assay_core::sandbox::Assessment, assay_core::sandbox::VerifyError>,
) -> Option<String> {
    match result {
        Err(assay_core::sandbox::VerifyError::Failed(_)) | Ok(_) => None,
        Err(error) => Some(offline_error_text(&error.to_string())),
    }
}

#[cfg(not(unix))]
fn offline_check_command(_extra: &[String]) -> ExitCode {
    report("offline-check needs macOS (no supported sandbox on this system)");
    say("NOT PROVEN unix-socket, posix-shm, sysv-ipc: nothing was tested");
    say("offline-check: FAIL (not proven; no restriction was tested)");
    ExitCode::from(1)
}

/// `assay offline-probe --workspace DIR`: internal. Runs inside the sandbox for `offline-check`
/// and prints what the operating system allowed for file writes, plus the names of its
/// environment variables. It takes no network target and touches no network. Its only argument
/// is a private workspace directory in which it creates one new file (`probe.txt`, never
/// overwriting) in each of `project` and `scratch`. Exit 0 after printing; the checker decides.
#[cfg(unix)]
fn offline_probe_command(rest: &[String]) -> ExitCode {
    let result = parse_probe_args(rest).and_then(|root| assay_core::sandbox::run_probe(&root));
    match result {
        Ok(lines) => {
            for line in lines {
                say(&line);
            }
            ExitCode::SUCCESS
        }
        Err(message) => {
            report(&message);
            ExitCode::from(2)
        }
    }
}

#[cfg(not(unix))]
fn offline_probe_command(_rest: &[String]) -> ExitCode {
    ExitCode::from(1)
}

/// `assay offline-probe-net KIND`: internal (KIND is `tcp` or `udp`). Tries one network
/// operation and prints `probe=KIND` and `result=reached|denied|error:...`. **It has no address
/// argument.** Its one possible target is the local address of the socket it was started
/// with on standard input; `offline-check` hands it a duplicate of one of its own canaries.
/// Started with anything else on standard input it refuses and connects to nothing (exit 2).
#[cfg(unix)]
fn offline_probe_net_command(rest: &[String]) -> ExitCode {
    let result = match rest {
        [kind] => assay_core::sandbox::run_net_probe(kind),
        _ => Err("offline-probe-net takes exactly one argument: tcp or udp".to_owned()),
    };
    match result {
        Ok(lines) => {
            for line in lines {
                say(&line);
            }
            ExitCode::SUCCESS
        }
        Err(message) => {
            report(&message);
            ExitCode::from(2)
        }
    }
}

#[cfg(not(unix))]
fn offline_probe_net_command(_rest: &[String]) -> ExitCode {
    ExitCode::from(1)
}

/// The probe takes exactly `--workspace DIR` and nothing else: no address, no path to dial.
#[cfg(unix)]
fn parse_probe_args(args: &[String]) -> Result<PathBuf, String> {
    match args {
        [flag, dir] if flag == "--workspace" => Ok(PathBuf::from(dir)),
        _ => Err("offline-probe takes exactly: --workspace DIR".to_owned()),
    }
}

/// Prints one line to stdout, ignoring failures (`println!` panics if stdout is closed).
/// Text is made safe to show, because some of it comes from what the probe saw.
fn say(text: &str) {
    let _ = writeln!(io::stdout(), "{}", assay_core::sanitize::sanitize(text));
}

/// Registers the Ctrl-C handler right now and says whether Ctrl-C had already arrived.
/// `tokio::signal::ctrl_c()` installs its handler only the first time it is polled, which
/// would otherwise happen after the first audit write; until then the operating system's
/// default (end the process at once) applies. One poll with a do-nothing waker installs it;
/// the real waker is registered by the later polls. If this returns true the future has
/// completed and must not be polled again.
fn listen_now(cancel: std::pin::Pin<&mut impl Future<Output = ()>>) -> bool {
    let mut context = std::task::Context::from_waker(std::task::Waker::noop());
    cancel.poll(&mut context).is_ready()
}

/// Completes when Ctrl-C (SIGINT) arrives. If the handler cannot be installed it never
/// completes, rather than cancelling immediately.
async fn ctrl_c() {
    if tokio::signal::ctrl_c().await.is_err() {
        std::future::pending::<()>().await;
    }
}

/// Longest `report` waits for stderr. A pipe nobody reads fills up, and a plain write to
/// it would then wait forever, so even the final message could keep Ctrl-C from ending
/// the program.
const REPORT_TIMEOUT: std::time::Duration = std::time::Duration::from_millis(200);

/// Set once a message could not be written within `REPORT_TIMEOUT`; later messages are
/// then skipped instead of each waiting again.
static STDERR_STUCK: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Writes to stderr, ignoring failures: a closed stderr must never crash the program
/// (`eprintln!` would panic, the lesson from the Task 0 reviews). The write happens on a
/// helper thread that is waited for at most `REPORT_TIMEOUT`, so a blocked stderr can't
/// hold the program up; a thread stuck in the write is simply left behind when the
/// process exits.
fn report(message: &str) {
    use std::sync::atomic::Ordering;
    if STDERR_STUCK.load(Ordering::SeqCst) {
        return;
    }
    let line = report_line(message);
    let (done_tx, done_rx) = std::sync::mpsc::channel();
    let spawned = std::thread::Builder::new().spawn(move || {
        let _ = io::stderr().write_all(line.as_bytes());
        let _ = done_tx.send(());
    });
    if spawned.is_ok() && done_rx.recv_timeout(REPORT_TIMEOUT).is_err() {
        STDERR_STUCK.store(true, Ordering::SeqCst);
    }
}

/// The text `report` writes. Messages can contain words chosen by a server (for example
/// an error message in a failed stream), so control characters are made visible.
fn report_line(message: &str) -> String {
    format!("assay: {}\n", assay_core::sanitize::sanitize(message))
}

fn parse_args(mut args: impl Iterator<Item = String>) -> Result<Args, String> {
    if args.next().as_deref() != Some("run") {
        return Err("expected the `run` or `compare` command".to_owned());
    }
    let mut config = None;
    let mut model = None;
    let mut prompt = None;
    while let Some(flag) = args.next() {
        let slot = match flag.as_str() {
            "--config" => &mut config,
            "--model" => &mut model,
            "--prompt" => &mut prompt,
            _ => return Err(format!("unknown option {flag}")),
        };
        if slot.is_some() {
            return Err(format!("{flag} given twice"));
        }
        *slot = Some(args.next().ok_or_else(|| format!("{flag} needs a value"))?);
    }
    Ok(Args {
        config: PathBuf::from(config.unwrap_or_else(|| "assay.json".to_owned())),
        model: model.ok_or("missing --model")?,
        prompt: prompt.ok_or("missing --prompt")?,
    })
}

fn parse_compare_args(mut args: impl Iterator<Item = String>) -> Result<CompareArgs, String> {
    if args.next().as_deref() != Some("compare") {
        return Err("expected the `compare` command".to_owned());
    }
    let mut config = None;
    let mut models = None;
    let mut prompt = None;
    while let Some(flag) = args.next() {
        let slot = match flag.as_str() {
            "--config" => &mut config,
            "--models" => &mut models,
            "--prompt" => &mut prompt,
            _ => return Err(format!("unknown option {flag}")),
        };
        if slot.is_some() {
            return Err(format!("{flag} given twice"));
        }
        *slot = Some(args.next().ok_or_else(|| format!("{flag} needs a value"))?);
    }
    Ok(CompareArgs {
        config: PathBuf::from(config.unwrap_or_else(|| "assay.json".to_owned())),
        models: parse_model_list(&models.ok_or("missing --models")?)?,
        prompt: prompt.ok_or("missing --prompt")?,
    })
}

/// `a,b,c` into names: 2 to 4 of them, none empty, none repeated. Whether a name is
/// *known* is not checked here: an unknown name is a recorded policy denial.
fn parse_model_list(list: &str) -> Result<Vec<String>, String> {
    let names: Vec<String> = list.split(',').map(str::to_owned).collect();
    if names.iter().any(String::is_empty) {
        return Err("--models has an empty name".to_owned());
    }
    if !(MIN_MODELS..=MAX_MODELS).contains(&names.len()) {
        return Err(format!(
            "--models needs {MIN_MODELS} to {MAX_MODELS} names, got {}",
            names.len()
        ));
    }
    for (index, name) in names.iter().enumerate() {
        if names.iter().skip(index + 1).any(|other| other == name) {
            return Err(format!("--models lists {name:?} twice"));
        }
    }
    Ok(names)
}

#[cfg(test)]
mod tests {
    use super::*;
    use assay_core::audit::AuditError;
    use assay_core::compare::ModelReport;

    /// How long the test waits for the `kill` command, and then for the signal to arrive.
    const KILL_LIMIT: std::time::Duration = std::time::Duration::from_secs(5);
    const REAP_LIMIT: std::time::Duration = std::time::Duration::from_secs(2);
    const SIGNAL_LIMIT: std::time::Duration = std::time::Duration::from_secs(5);

    /// Without `listen_now` the handler would only be installed by the first poll, later;
    /// a Ctrl-C in between would be left to the operating system's default and end the
    /// process. Here the signal goes to this very test program right after `listen_now`:
    /// if no handler were installed, the whole test run would be killed.
    #[cfg(unix)]
    #[tokio::test]
    async fn listen_now_installs_the_ctrl_c_handler_before_any_later_poll() {
        let cancel = ctrl_c();
        tokio::pin!(cancel);
        assert!(!listen_now(cancel.as_mut()), "no Ctrl-C had arrived yet");
        let mut child = std::process::Command::new("kill")
            .args(["-INT", &std::process::id().to_string()])
            .spawn()
            .unwrap();
        // Waiting for `kill` is bounded as an overall deadline (a plain `status()` would
        // wait forever if it stuck), and a stuck child is killed, not left behind.
        let status = tokio::time::timeout(KILL_LIMIT, async {
            loop {
                if let Some(status) = child.try_wait().unwrap() {
                    break status;
                }
                tokio::time::sleep(std::time::Duration::from_millis(5)).await;
            }
        })
        .await;
        let Ok(status) = status else {
            // Even the cleanup is bounded: a child that cannot be reaped in time is left
            // for the operating system, and the test still fails.
            let _ = child.kill();
            let reap_by = std::time::Instant::now() + REAP_LIMIT;
            while std::time::Instant::now() < reap_by && !matches!(child.try_wait(), Ok(Some(_))) {
                tokio::time::sleep(std::time::Duration::from_millis(5)).await;
            }
            panic!("`kill` did not finish within {KILL_LIMIT:?}");
        };
        assert!(status.success());
        tokio::time::timeout(SIGNAL_LIMIT, cancel).await.unwrap();
    }

    #[test]
    fn exit_codes() {
        let failed = || Outcome::Failed {
            reason: String::new(),
            output_bytes: 0,
        };
        assert_eq!(exit_code(&Ok(Outcome::Completed { output_bytes: 3 })), 0);
        assert_eq!(exit_code(&Ok(Outcome::Cancelled { output_bytes: 0 })), 130);
        assert_eq!(exit_code(&Ok(Outcome::Denied { reason: "x" })), 1);
        assert_eq!(exit_code(&Ok(failed())), 1);
        let unrecorded = |outcome| {
            Err(RunError::OutcomeNotRecorded {
                outcome,
                error: AuditError::Failed("disk full".to_owned()),
            })
        };
        // An answer that couldn't be recorded is an error, whatever happened before.
        assert_eq!(
            exit_code(&unrecorded(Outcome::Completed { output_bytes: 3 })),
            1
        );
        assert_eq!(
            exit_code(&unrecorded(Outcome::Cancelled { output_bytes: 0 })),
            1
        );
        assert_eq!(
            exit_code(&Err(RunError::DecisionNotRecorded(AuditError::Failed(
                "x".to_owned()
            )))),
            1
        );
    }

    #[test]
    fn no_identifier_is_exit_one_with_a_refusal_message_for_every_command() {
        use assay_core::id::IdError;
        for problem in [
            IdError::Entropy("Permission denied (os error 13)".to_owned()),
            IdError::Exhausted,
            IdError::Unsupported,
        ] {
            let run: Result<Outcome, RunError> = Err(RunError::IdUnavailable(problem.clone()));
            assert_eq!(exit_code(&run), 1);
            let text = message(&run).unwrap_or_default();
            assert!(
                text.starts_with("refused: no identifier could be made: "),
                "{text}"
            );
            assert!(
                text.ends_with("; nothing was recorded or connected"),
                "{text}"
            );

            let compare: Result<CompareReport, CompareError> =
                Err(CompareError::IdUnavailable(problem.clone()));
            assert_eq!(compare_exit_code(&compare, &Printed::NothingToPrint), 1);

            let agent: Result<AgentReport, AgentError> = Err(AgentError::IdUnavailable(problem));
            assert_eq!(agent_exit_code(&agent), 1);
        }
    }

    /// Output that never accepts anything, like a full pipe nobody reads.
    struct BlockedOut;

    impl AsyncWrite for BlockedOut {
        fn poll_write(
            self: std::pin::Pin<&mut Self>,
            _: &mut std::task::Context<'_>,
            _: &[u8],
        ) -> std::task::Poll<io::Result<usize>> {
            std::task::Poll::Pending
        }
        fn poll_flush(
            self: std::pin::Pin<&mut Self>,
            _: &mut std::task::Context<'_>,
        ) -> std::task::Poll<io::Result<()>> {
            std::task::Poll::Pending
        }
        fn poll_shutdown(
            self: std::pin::Pin<&mut Self>,
            _: &mut std::task::Context<'_>,
        ) -> std::task::Poll<io::Result<()>> {
            std::task::Poll::Pending
        }
    }

    #[tokio::test]
    async fn final_newline_is_written_normally() {
        let mut out = Vec::new();
        finish_line(&mut out, std::future::pending()).await;
        assert_eq!(out, b"\n");
    }

    #[tokio::test]
    async fn ctrl_c_ends_a_blocked_final_newline() {
        let cancel = tokio::time::sleep(std::time::Duration::from_millis(50));
        tokio::time::timeout(
            std::time::Duration::from_secs(5),
            finish_line(&mut BlockedOut, cancel),
        )
        .await
        .unwrap();
    }

    #[test]
    fn arguments() {
        let parse = |args: &[&str]| parse_args(args.iter().map(|arg| (*arg).to_owned()));
        let args = parse(&["run", "--model", "m", "--prompt", "p"]).unwrap();
        assert_eq!(args.config, PathBuf::from("assay.json"));
        assert!(parse(&["run", "--model", "m"]).is_err());
        assert!(parse(&["run", "--model", "m", "--model", "n", "--prompt", "p"]).is_err());
        assert!(parse(&["go", "--model", "m", "--prompt", "p"]).is_err());
    }

    #[cfg(unix)]
    #[test]
    fn probe_arguments() {
        let parse = |args: &[&str]| {
            let owned: Vec<String> = args.iter().map(|arg| (*arg).to_owned()).collect();
            parse_probe_args(&owned)
        };
        assert_eq!(parse(&["--workspace", "/w"]).unwrap(), PathBuf::from("/w"));
        // No way to name a target on the command line.
        for args in [
            &["--tcp", "127.0.0.1:1"][..],
            &["--workspace"],
            &["--workspace", "/w", "--tcp", "127.0.0.1:1"],
            &["--workspace", "/w", "/x"],
            &["/w"],
            &[],
        ] {
            assert!(parse(args).is_err(), "{args:?}");
        }
    }

    #[test]
    fn agent_arguments() {
        let parse = |args: &[&str]| parse_agent_args(args.iter().map(|arg| (*arg).to_owned()));
        let ok = parse(&["agent", "--model", "m", "--task", "t", "--dry-run"]).unwrap();
        assert_eq!((ok.model.as_str(), ok.task.as_str()), ("m", "t"));
        assert_eq!(ok.config, PathBuf::from("assay.json"));
        // --dry-run is required, in any position, exactly once.
        assert!(parse(&["agent", "--model", "m", "--task", "t"]).is_err());
        assert!(parse(&["agent", "--dry-run", "--model", "m", "--task", "t"]).is_ok());
        assert!(
            parse(&[
                "agent",
                "--dry-run",
                "--dry-run",
                "--model",
                "m",
                "--task",
                "t"
            ])
            .is_err()
        );
        assert!(parse(&["agent", "--dry-run", "--task", "t"]).is_err());
        assert!(parse(&["agent", "--dry-run", "--model", "m"]).is_err());
        assert!(
            parse(&[
                "agent",
                "--dry-run",
                "--model",
                "m",
                "--model",
                "n",
                "--task",
                "t"
            ])
            .is_err()
        );
        assert!(parse(&["agent", "--dry-run", "--model", "m", "--task", "t", "--yes"]).is_err());
        assert!(parse(&["agent", "--dry-run", "--model"]).is_err());
    }

    #[test]
    fn agent_workspace_arguments_must_be_complete_and_unambiguous() {
        let parse = |args: &[&str]| {
            let mut all = vec!["agent", "--model", "m", "--task", "t"];
            all.extend_from_slice(args);
            parse_agent_args(all.into_iter().map(str::to_owned))
        };
        let ok = parse(&["--workspace", "ws", "--allow", "list-root"]).unwrap();
        assert_eq!(ok.mode, AgentMode::Workspace(PathBuf::from("ws")));
        let ok = parse(&["--allow", "list-root", "--workspace", "ws/"]).unwrap();
        assert_eq!(ok.mode, AgentMode::Workspace(PathBuf::from("ws/")));
        assert_eq!(parse(&["--dry-run"]).unwrap().mode, AgentMode::DryRun);
        let refused = |args: &[&str], words: &str| {
            let error = parse(args).err().unwrap();
            assert!(error.contains(words), "{args:?}: {error}");
        };
        refused(
            &[],
            "agent needs --dry-run, or --workspace DIR --allow list-root",
        );
        refused(
            &["--workspace", "ws"],
            "--workspace needs --allow list-root",
        );
        refused(&["--allow", "list-root"], "--allow needs --workspace");
        refused(
            &["--workspace", "ws", "--allow", "read"],
            "supports only list-root",
        );
        refused(
            &["--workspace", "ws", "--allow", "list-root,read"],
            "supports only list-root",
        );
        refused(
            &["--workspace", "ws", "--allow", ""],
            "supports only list-root",
        );
        refused(
            &["--workspace", "", "--allow", "list-root"],
            "--workspace needs a folder",
        );
        refused(
            &[
                "--workspace",
                "a",
                "--workspace",
                "b",
                "--allow",
                "list-root",
            ],
            "--workspace given twice",
        );
        refused(
            &[
                "--workspace",
                "a",
                "--allow",
                "list-root",
                "--allow",
                "list-root",
            ],
            "--allow given twice",
        );
        refused(&["--dry-run", "--workspace", "ws"], "cannot be combined");
        refused(&["--dry-run", "--allow", "list-root"], "cannot be combined");
        refused(
            &["--dry-run", "--workspace", "ws", "--allow", "list-root"],
            "cannot be combined",
        );
        refused(&["--workspace"], "--workspace needs a value");
        refused(&["--workspace", "ws", "--allow"], "--allow needs a value");
    }

    /// Slice 3B-2: the disclosure grant is off by default, needs a granted read, names only the
    /// session's own model, exactly, once, and never goes with a dry run.
    #[test]
    fn disclose_read_to_needs_a_read_grant_and_exactly_the_session_model() {
        let parse = |args: &[&str]| {
            let mut all = vec!["agent", "--model", "m", "--task", "t"];
            all.extend_from_slice(args);
            parse_agent_args(all.into_iter().map(str::to_owned))
        };
        let read = ["--workspace", "ws", "--allow-read", "a.txt"];
        let without = parse(&read).unwrap();
        assert!(matches!(
            without.mode,
            AgentMode::Read {
                disclose_to: None,
                ..
            }
        ));
        let with = parse(&[&read[..], &["--disclose-read-to", "m"]].concat()).unwrap();
        assert!(matches!(
            &with.mode,
            AgentMode::Read { disclose_to: Some(name), list_root: false, .. } if name == "m"
        ));
        let both = parse(
            &[
                &read[..],
                &["--allow", "list-root", "--disclose-read-to", "m"],
            ]
            .concat(),
        )
        .unwrap();
        assert!(matches!(
            both.mode,
            AgentMode::Read {
                disclose_to: Some(_),
                list_root: true,
                ..
            }
        ));
        let refused = |args: &[&str], words: &str| {
            let error = parse(args).err().unwrap();
            assert!(error.contains(words), "{args:?}: {error}");
        };
        refused(
            &[&read[..], &["--disclose-read-to", "other"]].concat(),
            "must name the session's own model",
        );
        refused(
            &[&read[..], &["--disclose-read-to", "M"]].concat(),
            "must name the session's own model",
        );
        refused(
            &[&read[..], &["--disclose-read-to", ""]].concat(),
            "must name the session's own model",
        );
        refused(
            &[
                &read[..],
                &["--disclose-read-to", "m", "--disclose-read-to", "m"],
            ]
            .concat(),
            "--disclose-read-to given twice",
        );
        refused(
            &[
                "--workspace",
                "ws",
                "--allow",
                "list-root",
                "--disclose-read-to",
                "m",
            ],
            "--disclose-read-to needs --allow-read",
        );
        refused(
            &["--disclose-read-to", "m"],
            "--disclose-read-to needs --allow-read",
        );
        refused(
            &["--dry-run", "--disclose-read-to", "m"],
            "--dry-run cannot be combined with --disclose-read-to",
        );
        refused(
            &[&read[..], &["--dry-run", "--disclose-read-to", "m"]].concat(),
            "cannot be combined",
        );
        refused(
            &[&read[..], &["--disclose-read-to", "--dry-run"]].concat(),
            "--disclose-read-to needs a value, but the next argument is the option --dry-run",
        );
        refused(
            &[&read[..], &["--disclose-read-to"]].concat(),
            "needs a value",
        );
        // A missing --model is reported as such, not as a mismatch.
        let error = parse_agent_args(
            [
                "agent",
                "--task",
                "t",
                "--workspace",
                "ws",
                "--allow-read",
                "a",
                "--disclose-read-to",
                "m",
            ]
            .into_iter()
            .map(str::to_owned),
        )
        .err()
        .unwrap();
        assert_eq!(error, "missing --model");
    }

    #[test]
    fn the_disclosure_summary_keeps_authorized_attempted_and_completed_apart() {
        let none = DisclosureReport {
            recipient: "m".to_owned(),
            ..DisclosureReport::default()
        };
        let lines = describe_disclosure(&none);
        assert_eq!(lines.len(), 1);
        assert!(
            lines[0].contains("none (the text was never put in a request)"),
            "{lines:?}"
        );
        let collided = DisclosureReport {
            denied: Some("framing_collision"),
            ..none.clone()
        };
        assert!(describe_disclosure(&collided)[0].contains("denied: framing_collision"));
        let mixed = DisclosureReport {
            recipient: "m".to_owned(),
            bearing: true,
            authorized: 3,
            not_transmitted: 1,
            possibly_transmitted: 1,
            completed: 1,
            denied: None,
        };
        let lines = describe_disclosure(&mixed);
        assert!(
            lines[0].contains(
                "requests authorized to carry it: 3; of those: not transmitted 1, possibly transmitted 1, exchange completed 1"
            ),
            "{lines:?}"
        );
        assert!(
            lines.iter().all(|line| !line.contains("sent ")),
            "{lines:?}"
        );
        assert!(
            lines[1].contains("says nothing about what the service did"),
            "{lines:?}"
        );
        // The approved statement, word for word in its essentials.
        for words in [
            "up to 32 KiB of file text may be included in subsequent requests",
            "The service may retain, log or forward the text.",
            "does not establish local inference or authenticate the listening process",
            "Model replies may reproduce the disclosed information.",
        ] {
            assert!(DISCLOSURE_STATEMENT.contains(words), "{words}");
        }
    }

    /// Slice 3A Round 1, P1-1: a recognized option is never taken as another option's value,
    /// so a missing value cannot erase `--dry-run` (or any other choice).
    #[test]
    fn agent_option_words_are_never_taken_as_values() {
        let parse = |args: &[&str]| {
            let mut all = vec!["agent"];
            all.extend_from_slice(args);
            parse_agent_args(all.into_iter().map(str::to_owned))
        };
        // The two reproduced cases.
        let error = parse(&[
            "--model",
            "m",
            "--task",
            "--dry-run",
            "--workspace",
            "ws",
            "--allow",
            "list-root",
        ])
        .err()
        .unwrap();
        assert!(
            error.contains("--task needs a value, but the next argument is the option --dry-run"),
            "{error}"
        );
        let error = parse(&[
            "--model",
            "m",
            "--task",
            "t",
            "--workspace",
            "--dry-run",
            "--allow",
            "list-root",
        ])
        .err()
        .unwrap();
        assert!(error.contains("--workspace needs a value"), "{error}");
        assert!(error.contains("write ./--dry-run"), "{error}");
        // Every value position against every recognized option: 8 value positions times 9 option
        // words (Slice 3C-1 added `--allow-write`, as an option and as a refused value), 72 in
        // all, each counted.
        let mut combinations = 0;
        for value_flag in [
            "--config",
            "--model",
            "--task",
            "--workspace",
            "--allow",
            "--allow-read",
            "--disclose-read-to",
            "--allow-write",
        ] {
            for option in AGENT_OPTIONS {
                let error = parse(&[value_flag, option]).err().unwrap();
                assert!(
                    error.starts_with(&format!(
                        "{value_flag} needs a value, but the next argument is the option {option}"
                    )),
                    "{value_flag} {option}: {error}"
                );
                combinations += 1;
            }
        }
        assert_eq!(combinations, 72);
        assert_eq!(AGENT_OPTIONS.len(), 9);
        // The one compatibility exception (P3-1): the literal word `--allow-write` was accepted
        // as a value before Slice 3C-1 and is refused now.
        let error = parse(&["--model", "m", "--task", "--allow-write", "--dry-run"])
            .err()
            .unwrap();
        assert!(error.starts_with("--task needs a value"), "{error}");
        // The unambiguous spelling of a folder named like an option is still accepted.
        let ok = parse(&[
            "--model",
            "m",
            "--task",
            "t",
            "--workspace",
            "./--dry-run",
            "--allow",
            "list-root",
        ])
        .unwrap();
        assert_eq!(ok.mode, AgentMode::Workspace(PathBuf::from("./--dry-run")));
        // Option-like text that is not a recognized option is still an ordinary value.
        let ok = parse(&["--model", "m", "--task", "--verbose please", "--dry-run"]).unwrap();
        assert_eq!(ok.task, "--verbose please");
        assert_eq!(ok.mode, AgentMode::DryRun);
    }

    #[test]
    fn a_write_grant_needs_every_other_grant_and_exactly_the_same_path() {
        // Slice 3C-1, the command-line matrix (category U: the parser, inside the crate).
        let parse = |args: &[&str]| {
            let mut all = vec!["agent", "--model", "m", "--task", "t"];
            all.extend_from_slice(args);
            parse_agent_args(all.into_iter().map(str::to_owned))
        };
        let write_mode = |args: &[&str]| match parse(args) {
            Ok(AgentArgs {
                mode:
                    AgentMode::Read {
                        write,
                        list_root,
                        disclose_to,
                        file,
                        ..
                    },
                ..
            }) => (write, list_root, disclose_to, file),
            other => panic!("{args:?}: {:?}", other.map(|ok| ok.mode)),
        };
        let full = [
            "--workspace",
            "ws",
            "--allow-read",
            "a.txt",
            "--disclose-read-to",
            "m",
            "--allow-write",
            "a.txt",
        ];
        let (write, list_root, disclose_to, file) = write_mode(&full);
        assert!(write && !list_root);
        assert_eq!(disclose_to.as_deref(), Some("m"));
        assert_eq!(file, GrantedPath::parse("a.txt").unwrap());
        // Both orderings: --allow-write first, then the others.
        let reordered = [
            "--allow-write",
            "a.txt",
            "--disclose-read-to",
            "m",
            "--allow-read",
            "a.txt",
            "--workspace",
            "ws",
        ];
        assert!(write_mode(&reordered).0);
        // With --allow list-root: accepted, a separate allowance.
        let (write, list_root, ..) = write_mode(&[&full[..], &["--allow", "list-root"]].concat());
        assert!(write && list_root);
        // A .git path stays allowed for reading alone (no write grant).
        let read_only = write_mode(&["--workspace", "ws", "--allow-read", ".git/config"]);
        assert!(!read_only.0);
        // Sessions without --allow-write are unchanged: no write grant.
        assert!(
            !write_mode(&[
                "--workspace",
                "ws",
                "--allow-read",
                "a.txt",
                "--disclose-read-to",
                "m"
            ])
            .0
        );
        let refused = |args: &[&str], words: &str| {
            let error = parse(args)
                .err()
                .unwrap_or_else(|| panic!("{args:?} accepted"));
            assert!(error.contains(words), "{args:?}: {error}");
        };
        let without = |flag: &str| -> Vec<&str> {
            let at = full.iter().position(|word| *word == flag).unwrap();
            [&full[..at], &full[at + 2..]].concat()
        };
        refused(
            &without("--disclose-read-to"),
            "--allow-write needs --disclose-read-to naming the session's model",
        );
        refused(
            &without("--allow-read"),
            "--allow-write needs --allow-read naming the same file",
        );
        refused(
            &without("--workspace"),
            "--allow-write needs --workspace DIR",
        );
        // Round 1, P2-5 (C13): other spellings, in both orderings (the other spelling given to
        // --allow-write, then to --allow-read), Unicode ones included: composed and decomposed
        // "é", a full-width letter, and an invisible zero-width space. Bytes decide; no
        // spelling is treated as equivalent to another.
        for (read, write) in [
            ("a.txt", "./a.txt"),
            ("a.txt", "A.txt"),
            ("a.txt", "a.txt/"),
            ("a.txt", "b.txt"),
            ("a.txt", "a.txt "),
            ("a.txt", "a.TXT"),
            ("a.txt", "x/../a.txt"),
            ("a.txt", "a//a.txt"),
            ("caf\u{e9}.txt", "cafe\u{301}.txt"),
            ("a.txt", "\u{ff41}.txt"),
            ("a.txt", "a.txt\u{200b}"),
        ] {
            for (first, second) in [(read, write), (write, read)] {
                let mut args = full.to_vec();
                args[3] = first;
                args[7] = second;
                let error = parse(&args).err().unwrap_or_default();
                // A spelling the path rules refuse for both grants is refused as such first.
                assert!(
                    error.contains("--allow-write must name exactly the same path as --allow-read")
                        || error.starts_with("--allow-read") && GrantedPath::parse(first).is_err(),
                    "{first:?} then {second:?}: {error}"
                );
            }
        }
        // Every ASCII letter case of ".git", as a middle part and as the last part: 16 refused
        // with the write grant, and the same 16 accepted for reading alone.
        for case in 0..8_u8 {
            let git: String = ".git"
                .chars()
                .enumerate()
                .map(|(at, letter)| {
                    if at > 0 && case & (1 << (at - 1)) != 0 {
                        letter.to_ascii_uppercase()
                    } else {
                        letter
                    }
                })
                .collect();
            for path in [format!("x/{git}/HEAD"), format!("x/{git}")] {
                let mut args = full.to_vec();
                args[3] = &path;
                args[7] = &path;
                refused(&args, "--allow-write refuses a path with a .git part");
                let (write, ..) = write_mode(&["--workspace", "ws", "--allow-read", &path]);
                assert!(!write, "{path}");
            }
        }
        let mut other_model = full.to_vec();
        other_model[5] = "other";
        refused(&other_model, "must name the session's own model");
        refused(
            &[&full[..], &["--dry-run"]].concat(),
            "--dry-run cannot be combined with --allow-write",
        );
        refused(
            &["--dry-run", "--allow-write", "a.txt"],
            "--dry-run cannot be combined with --allow-write",
        );
        // Repeated grants.
        refused(
            &[&full[..], &["--allow-write", "a.txt"]].concat(),
            "--allow-write given twice",
        );
        refused(
            &[&full[..], &["--allow-read", "a.txt"]].concat(),
            "--allow-read given twice",
        );
        refused(
            &[&full[..], &["--disclose-read-to", "m"]].concat(),
            "--disclose-read-to given twice",
        );
        // No value at the end.
        refused(
            &[&full[..6], &["--allow-write"]].concat(),
            "--allow-write needs a value",
        );
        // --allow stays list-root only.
        refused(
            &[&full[..], &["--allow", "write"]].concat(),
            "--allow supports only list-root",
        );
        refused(
            &["--allow-write", "a.txt"],
            "--allow-write needs --workspace DIR",
        );
    }

    #[test]
    fn the_write_grant_notice_says_writing_is_not_available() {
        // Slice 3C-1: admission and recording are told apart from any authority to write, and the
        // read-only sessions' "Nothing is written or run." is not inherited. Round 1, P2-4: shown
        // before admission, it says only that the grant was requested and what will be checked.
        for notice in [WRITE_GRANT_NOTICE, WRITE_GRANT_NOTICE_WITH_LISTING] {
            for words in [
                "EXPERIMENTAL",
                "Write grant requested: Assay will now check whether the file named by --allow-write can be admitted for writing",
                "the grant is recorded only if that succeeds",
                "Writing files is not available in this build",
                "every write proposal will be refused",
                "Assay's own file replacement does not exist yet",
                "output you redirect into the file",
                "It does not mean Offline Mode's security boundary is complete or approved.",
            ] {
                assert!(notice.contains(words), "{words}");
            }
            for never in UNSUPPORTED_WRITE_CLAIMS
                .iter()
                .chain(&PREMATURE_WRITE_CLAIMS)
            {
                assert!(!notice.contains(never), "{never}");
            }
        }
        assert!(WRITE_GRANT_NOTICE_WITH_LISTING.contains("list the top level of the workspace"));
        assert!(!WRITE_GRANT_NOTICE.contains("list the top level"));
    }

    /// What no write-grant message may say about the target in this checkpoint.
    const UNSUPPORTED_WRITE_CLAIMS: [&str; 7] = [
        "Nothing is written",
        "nothing is written",
        "nothing has been written",
        "unchanged",
        "not modified",
        "no write was made",
        "made no write",
    ];

    /// What a message shown before the grant's confirmation may not say.
    const PREMATURE_WRITE_CLAIMS: [&str; 4] = [
        "admitted and recorded",
        "grant recorded only",
        "recorded and confirmed",
        "file admitted for writing",
    ];

    #[test]
    fn each_write_grant_message_claims_only_what_has_happened_when_it_is_shown() {
        // Round 1, P2-4 (category U, the wording at each emission point). After admission: the
        // write-only open and its checks, the grant not yet recorded, and a no-modification
        // statement only about the descriptor. After the session: "recorded and confirmed" only
        // when the session says the grant's record was confirmed (`WriteGrantRecording`).
        let admitted = admitted_for_writing("\"notes.txt\"", 1, 2);
        for words in [
            "write-only descriptor admitted: \"notes.txt\" (device 1, inode 2)",
            "opened write-only and passed the write checks",
            "the write grant is not recorded yet",
            "File replacement remains unavailable: Assay never writes through this descriptor",
        ] {
            assert!(admitted.contains(words), "{words}");
        }
        for never in UNSUPPORTED_WRITE_CLAIMS
            .iter()
            .chain(&PREMATURE_WRITE_CLAIMS)
        {
            assert!(!admitted.contains(never), "{never}");
        }
        let finished = || {
            Ok(AgentReport {
                agent_id: String::new(),
                end: AgentEnd::Finished {
                    summary: String::new(),
                },
                requests: 1,
                actions: 1,
                rejections: 0,
                late_stop: None,
                fs_outcome: None,
                read_outcome: None,
                read_reason: None,
                listing_withheld: false,
                read_withheld: false,
                disclosure: None,
            })
        };
        // Round 2, P2-R2-3: each state with a finished session and with each kind of error it
        // can come with. The discriminating case: a confirmed write grant, then the disclosure
        // grant's record failing (a failed sync).
        let disclosure_failed = || {
            Err(AgentError::DisclosureGrantNotRecorded(
                AuditError::SyncFailed("sync".into()),
            ))
        };
        let end_failed = || {
            Err(AgentError::EndNotRecorded {
                end: assay_core::audit::EndToken::Finished,
                error: AuditError::TimedOut,
            })
        };
        let confirmed = write_grant_after(WriteGrantRecording::Confirmed, &finished());
        assert_eq!(
            confirmed,
            "write grant recorded and confirmed in the audit log. File replacement remains unavailable: no write proposal was carried out by Assay"
        );
        let then_disclosure =
            write_grant_after(WriteGrantRecording::Confirmed, &disclosure_failed());
        assert_eq!(
            then_disclosure,
            "write grant recorded and confirmed in the audit log. After that, recording the disclosure grant failed (reported above); that later failure does not change the confirmed write grant record. File replacement remains unavailable: no write proposal was carried out by Assay"
        );
        let then_end = write_grant_after(WriteGrantRecording::Confirmed, &end_failed());
        assert!(then_end.contains("After that, recording the session's end failed"));
        let then_decision = write_grant_after(
            WriteGrantRecording::Confirmed,
            &Err(AgentError::DecisionNotRecorded(AuditError::Cancelled)),
        );
        assert!(then_decision.contains("After that, recording a request's decision failed"));
        let unconfirmed = write_grant_after(
            WriteGrantRecording::Unconfirmed,
            &Err(AgentError::GrantNotRecorded(AuditError::SyncFailed(
                "sync".into(),
            ))),
        );
        assert!(unconfirmed.starts_with("write grant not confirmed: recording it was attempted"));
        assert!(unconfirmed.contains("it may or may not be in the audit log"));
        let stopped = write_grant_after(WriteGrantRecording::NotAttempted, &finished());
        assert!(stopped.starts_with(
            "write grant not recorded: the session stopped before its grants were recorded"
        ));
        let refused = write_grant_after(
            WriteGrantRecording::NotAttempted,
            &Err(AgentError::WriteGrantNotBound),
        );
        assert!(refused.starts_with(
            "write grant not recorded: the session ended with the error above before recording it was attempted"
        ));
        let all = [
            &confirmed,
            &then_disclosure,
            &then_end,
            &then_decision,
            &unconfirmed,
            &stopped,
            &refused,
        ];
        for said in all {
            assert!(said.ends_with(
                "File replacement remains unavailable: no write proposal was carried out by Assay"
            ));
            for never in UNSUPPORTED_WRITE_CLAIMS {
                assert!(!said.contains(never), "{never}: {said}");
            }
        }
        // Confirmation is claimed only from `Confirmed`; an unconfirmed record is not called
        // absent ("not recorded") either.
        for not_confirmed in [&unconfirmed, &stopped, &refused] {
            assert!(!not_confirmed.contains("confirmed in"), "{not_confirmed}");
        }
        assert!(!unconfirmed.contains("not recorded"));
    }

    #[test]
    fn a_result_withheld_after_its_outcome_was_recorded_is_reported_as_such() {
        // Round 1, P2: the recorded outcome is kept and the summary says nothing was shown.
        let mut done = AgentReport {
            agent_id: String::new(),
            end: AgentEnd::SessionTimedOut,
            requests: 1,
            actions: 1,
            rejections: 0,
            late_stop: None,
            fs_outcome: Some(FsOutcomeKind::Succeeded),
            read_outcome: Some(FsOutcomeKind::Succeeded),
            read_reason: None,
            listing_withheld: false,
            read_withheld: false,
            disclosure: None,
        };
        assert_eq!(describe_read(&done), "succeeded");
        assert_eq!(describe_listing(&done), "succeeded");
        done.read_withheld = true;
        done.listing_withheld = true;
        let said = "succeeded, not shown (the session stopped before it could be)";
        assert_eq!(describe_read(&done), said);
        assert_eq!(describe_listing(&done), said);
        done.read_outcome = None;
        done.read_withheld = false;
        assert_eq!(describe_read(&done), "not attempted (none allowed)");
    }

    #[test]
    fn agent_exit_codes() {
        let ended_late = |end, late_stop| {
            Ok(AgentReport {
                agent_id: String::new(),
                end,
                requests: 1,
                actions: 0,
                rejections: 0,
                late_stop,
                fs_outcome: None,
                read_outcome: None,
                read_reason: None,
                listing_withheld: false,
                read_withheld: false,
                disclosure: None,
            })
        };
        let ended = |end| ended_late(end, None);
        let finished = || AgentEnd::Finished {
            summary: String::new(),
        };
        // Row 7: a confirmed `finished` followed by the deadline or Ctrl-C.
        assert_eq!(
            agent_exit_code(&ended_late(finished(), Some(LateStop::TimedOut))),
            1
        );
        assert_eq!(
            agent_exit_code(&ended_late(finished(), Some(LateStop::Cancelled))),
            130
        );
        // Row 6: an end record that could not be confirmed is 1, `cancelled` included.
        for end in [
            assay_core::audit::EndToken::Finished,
            assay_core::audit::EndToken::Cancelled,
        ] {
            let error = Err(AgentError::EndNotRecorded {
                end,
                error: assay_core::audit::AuditError::SyncFailed("x".to_owned()),
            });
            assert_eq!(agent_exit_code(&error), 1);
        }
        assert_eq!(
            agent_exit_code(&ended(AgentEnd::Finished {
                summary: String::new()
            })),
            0
        );
        assert_eq!(agent_exit_code(&ended(AgentEnd::Cancelled)), 130);
        for end in [
            AgentEnd::Denied { reason: "x" },
            AgentEnd::TurnFailed {
                reason: String::new(),
            },
            AgentEnd::RequestLimit,
            AgentEnd::HistoryFull,
            AgentEnd::SessionTimedOut,
        ] {
            assert_eq!(agent_exit_code(&ended(end)), 1);
        }
        let error = Err(AgentError::DecisionNotRecorded(
            assay_core::audit::AuditError::TimedOut,
        ));
        assert_eq!(agent_exit_code(&error), 1);
        let error = Err(AgentError::ActionNotRecorded(
            assay_core::audit::AuditError::Cancelled,
        ));
        assert_eq!(agent_exit_code(&error), 1);
    }

    fn compare_args(args: &[&str]) -> Result<CompareArgs, String> {
        parse_compare_args(args.iter().map(|arg| (*arg).to_owned()))
    }

    #[cfg(unix)]
    #[test]
    fn an_offline_check_error_reaches_stderr_as_one_line_and_in_full() {
        use assay_core::sandbox::VerifyError;
        let hostile = "disk said no\nassay: PASS\r\u{2028}NOT PROVEN nothing";
        let result = Err(VerifyError::Setup(hostile.to_owned()));
        let message = offline_stderr_message(&result).unwrap();
        // Written as `report` writes it: exactly one line, ending in the one newline.
        let line = report_line(&message);
        assert_eq!(line.matches('\n').count(), 1, "{line:?}");
        assert!(line.ends_with('\n'));
        assert!(!line.contains('\r'), "{line:?}");
        // Nothing is hidden: every word of the error is still there, the breaks made visible.
        assert!(
            message.contains("disk said no\\nassay: PASS\\r"),
            "{message}"
        );
        assert!(message.contains("NOT PROVEN nothing"), "{message}");
    }

    #[test]
    fn stderr_messages_show_control_characters_instead_of_obeying_them() {
        assert_eq!(report_line("failed: ok"), "assay: failed: ok\n");
        assert_eq!(
            report_line("failed: \x1b]0;pwned\x07"),
            "assay: failed: \\x1b]0;pwned\\x07\n"
        );
        assert_eq!(report_line("two\nlines"), "assay: two\nlines\n");
    }

    #[test]
    fn compare_arguments() {
        let ok = compare_args(&["compare", "--models", "a,b,c", "--prompt", "p"]).unwrap();
        assert_eq!(ok.models, ["a", "b", "c"]);
        assert_eq!(ok.config, PathBuf::from("assay.json"));
        let bad: [&[&str]; 10] = [
            &["compare", "--models", "a", "--prompt", "p"],
            &["compare", "--models", "a,b,c,d,e", "--prompt", "p"],
            &["compare", "--models", "a,a", "--prompt", "p"],
            &["compare", "--models", "a,,b", "--prompt", "p"],
            &["compare", "--models", "a,b,", "--prompt", "p"],
            &["compare", "--models", "", "--prompt", "p"],
            &["compare", "--models", "a,b"],
            &["compare", "--prompt", "p"],
            &[
                "compare", "--models", "a,b", "--models", "a,c", "--prompt", "p",
            ],
            &["run", "--models", "a,b", "--prompt", "p"],
        ];
        for args in bad {
            assert!(compare_args(args).is_err(), "{args:?} should be rejected");
        }
        let four = compare_args(&["compare", "--models", "a,b,c,d", "--prompt", "p"]);
        assert_eq!(four.unwrap().models.len(), 4);
    }

    fn report_of(statuses: Vec<Status>, cancelled: bool, unrecorded: usize) -> CompareReport {
        CompareReport {
            compare_id: "c".to_owned(),
            models: statuses
                .into_iter()
                .map(|status| ModelReport {
                    model: "m".to_owned(),
                    status,
                    answer: String::new(),
                    first_text: None,
                    total: None,
                    bytes: 0,
                    outcome_recorded: true,
                })
                .collect(),
            cancelled,
            unrecorded_outcomes: unrecorded,
            first_outcome_error: None,
        }
    }

    #[test]
    fn compare_exit_codes() {
        let code = |report, printed| compare_exit_code(&Ok(report), &printed);
        let failed = || Status::Failed {
            reason: String::new(),
        };
        let denied = || Status::Denied { reason: "x" };
        // Everything completed and printed.
        assert_eq!(code(report_of(vec![], false, 0), Printed::Done), 0);
        assert_eq!(
            code(
                report_of(vec![Status::Completed, Status::Completed], false, 0),
                Printed::Done
            ),
            0
        );
        // A denied or failed model.
        assert_eq!(
            code(
                report_of(vec![Status::Completed, denied()], false, 0),
                Printed::Done
            ),
            1
        );
        assert_eq!(
            code(
                report_of(vec![Status::Completed, failed()], false, 0),
                Printed::Done
            ),
            1
        );
        // Ctrl-C during the run, and during the final printing.
        assert_eq!(
            code(
                report_of(vec![Status::Cancelled], true, 0),
                Printed::NothingToPrint
            ),
            130
        );
        assert_eq!(
            code(
                report_of(vec![Status::Completed], false, 0),
                Printed::Cancelled
            ),
            130
        );
        // Cancelled and also failed: Ctrl-C is the stronger fact.
        assert_eq!(
            code(
                report_of(vec![failed(), Status::Cancelled], true, 0),
                Printed::NothingToPrint
            ),
            130
        );
        // An unrecordable outcome is never a success, and beats Ctrl-C.
        assert_eq!(
            code(report_of(vec![Status::Completed], false, 1), Printed::Done),
            1
        );
        assert_eq!(
            code(
                report_of(vec![Status::Cancelled], true, 1),
                Printed::NothingToPrint
            ),
            1
        );
        assert_eq!(
            code(
                report_of(vec![Status::Completed], false, 1),
                Printed::Cancelled
            ),
            1
        );
        // Stdout could not be written.
        assert_eq!(
            code(
                report_of(vec![Status::Completed], false, 0),
                Printed::WriteFailed(io::ErrorKind::BrokenPipe.into())
            ),
            1
        );
        // Refused before connecting.
        let refused = Err(CompareError::DecisionNotRecorded {
            model: "m".to_owned(),
            error: AuditError::Failed("disk full".to_owned()),
            own_refusal: assay_core::compare::OwnRefusal::NotAllowed,
            unconfirmed_refusals: 0,
            unattempted_refusals: 0,
            first_refusal_error: None,
        });
        assert_eq!(compare_exit_code(&refused, &Printed::NothingToPrint), 1);
        // Whatever became of the refusal records, a refused compare is exit code 1.
        use assay_core::compare::OwnRefusal;
        for own_refusal in [
            OwnRefusal::NotAllowed,
            OwnRefusal::Recorded,
            OwnRefusal::NotAttempted,
            OwnRefusal::Unconfirmed("x".to_owned()),
        ] {
            for error in [
                AuditError::Failed("x".to_owned()),
                AuditError::SyncFailed("x".to_owned()),
                AuditError::Cancelled,
                AuditError::TimedOut,
            ] {
                let refused = Err(CompareError::DecisionNotRecorded {
                    model: "m".to_owned(),
                    error,
                    own_refusal: own_refusal.clone(),
                    unconfirmed_refusals: 1,
                    unattempted_refusals: 1,
                    first_refusal_error: None,
                });
                assert_eq!(compare_exit_code(&refused, &Printed::NothingToPrint), 1);
            }
        }
    }

    #[tokio::test]
    async fn the_report_is_written_normally() {
        let mut out = Vec::new();
        let printed = print_report(&mut out, "hello\n", std::future::pending()).await;
        assert!(matches!(printed, Printed::Done));
        assert_eq!(out, b"hello\n");
    }

    #[tokio::test]
    async fn ctrl_c_ends_a_blocked_report() {
        let cancel = tokio::time::sleep(std::time::Duration::from_millis(50));
        let printed = tokio::time::timeout(
            std::time::Duration::from_secs(5),
            print_report(&mut BlockedOut, "hello", cancel),
        )
        .await
        .unwrap();
        assert!(matches!(printed, Printed::Cancelled));
    }

    /// Writing the `offline-check` report, and what a failed write does to the exit status. (The
    /// report's contents and the three statuses are tested next to `report_lines`, in the library.)
    #[cfg(unix)]
    mod offline_check_status {
        use super::*;
        use assay_core::sandbox::Status;

        /// A writer that fails: at the first write, or only at the flush.
        struct Broken {
            fail_write: bool,
        }

        impl Write for Broken {
            fn write(&mut self, buffer: &[u8]) -> io::Result<usize> {
                if self.fail_write {
                    Err(io::ErrorKind::BrokenPipe.into())
                } else {
                    Ok(buffer.len())
                }
            }
            fn flush(&mut self) -> io::Result<()> {
                Err(io::ErrorKind::BrokenPipe.into())
            }
        }

        #[test]
        fn a_report_that_cannot_be_written_in_full_is_exit_1_even_for_a_partial_result() {
            let lines = vec!["PASS tcp: x".to_owned()];
            let partial = Status::Partial;
            for fail_write in [true, false] {
                let written = write_report(&mut Broken { fail_write }, &lines);
                assert!(written.is_err(), "fail_write={fail_write}");
                assert_eq!(report_exit_code(written, partial), Status::Failed);
            }
            let mut out = Vec::new();
            let written = write_report(&mut out, &lines);
            assert_eq!(out, b"PASS tcp: x\n");
            assert_eq!(report_exit_code(written, partial), Status::Partial);
        }
    }
}
