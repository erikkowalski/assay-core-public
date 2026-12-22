# Assay Core

Assay Core is the Rust engine behind Assay, a local-first AI assistance
project. Its command-line interface runs prompts against a configured model
service and records how requests were authorized and how they ended.

[Assay Core v0.1.0](https://github.com/erikkowalski/assay-core-public/releases/tag/v0.1.0) was published on December 22, 2026 as an
experimental, source-only release. Maintenance is best-effort. The project
has historical verification on macOS.

## Why Assay exists

As AI tools gain access to local files and other resources, it should be
possible to see what authority an operator granted, what a model requested,
and what the program did. Assay explores explicit, narrow permissions and
records that let an operator examine those events after a session.

Core starts with model requests and a small set of workspace operations.
Its agent features are still experimental.

## Current capabilities

| Capability | Status | Behavior |
| --- | --- | --- |
| `assay run` | Implemented | Stream one response from a configured model to the terminal. |
| `assay compare` | Implemented | Send one prompt to two to four configured model entries concurrently, then present their responses and outcomes. |
| `assay agent --dry-run` | Experimental | Run a bounded model conversation and simulate requested actions. |
| Workspace listing | Experimental | Allow one top-level listing with an explicit session grant. The result is displayed locally. |
| Named-file reading | Experimental | Allow one read of an explicitly granted workspace-relative path. The result is displayed locally by default. |
| Model disclosure | Experimental | A separate grant permits the read result to be included in later requests to the configured session model. |
| Write-grant admission | Experimental | Check and open an existing file write-only during admission and record the grant. The agent refuses every proposed write. |
| `assay offline-check` | Experimental diagnostic | Report selected macOS subprocess restriction checks. Exit 3 indicates a partial result. |

### Workspace grants

Use `--workspace DIR --allow list-root` to grant one top-level listing.
Use `--workspace DIR --allow-read FILE` to grant one read of a named file.
Adding `--disclose-read-to NAME` lets eligible read results enter subsequent
requests to that session's named model.

The experimental `--allow-write FILE` option requires a workspace, an
exactly matching `--allow-read FILE`, and explicit disclosure to the session
model. The CLI distinguishes a requested grant, a successful admission,
and a confirmed grant record. **Executable agent-issued writing is
unavailable.** A grant record establishes operator intent and says nothing
about an executed write.

Shell execution, general autonomous coding, and remote-provider modes are
unavailable in this baseline.

## Architecture

1. The CLI loads a JSON configuration and checks the selected model's
   literal loopback address and port.
2. Core records the network authorization decision before opening a
   connection. Tokio coordinates the asynchronous work and cancellation.
   Hyper speaks HTTP/1 over the socket opened by Core.
3. In agent sessions, model replies propose actions. A workspace operation
   requires a matching operator grant and a separate policy decision.
4. The audit log records decisions and outcomes. Local display and later
   disclosure are distinct from the operation itself.

| Area | Source |
| --- | --- |
| Examples, configuration and dispatch | [Example config](assay.example.json), [configuration loader](src/config.rs), [CLI](src/main.rs) |
| Prompt requests and streaming | [Single request](src/run.rs), [comparison](src/compare.rs), [model client](src/model_client.rs) |
| Authorization and records | [Network policy](src/policy.rs), [audit log](src/audit.rs) |
| Agent and workspace operations | [Agent loop](src/agent.rs), [workspace](src/workspace.rs), [filesystem policy](src/fs_policy.rs), [filesystem operations](src/fs_exec.rs), [disclosure](src/disclosure.rs) |
| Subprocess diagnostic | [Sandbox checks](src/sandbox.rs) |

## Build and quickstart

Use a Rust toolchain that supports edition 2024. A build may need registry
access to download the locked dependencies. Development and verification
records cover macOS. The minimum tested Rust version and compatibility with
Linux and Windows remain unverified.

Use a trusted model service that provides an OpenAI-compatible streaming
chat-completions endpoint. The example uses Ollama at `127.0.0.1:11434`,
with `llama3.2` available in the server. Start the service and make the
model available before running the commands.

From the repository root, build the binary and create a local configuration
if you do not already have one.

```sh
cargo build --locked --release
cp -n assay.example.json assay.json
```

In `assay.json`, set the audit log path and the named entries under `models`.
Each entry specifies a literal loopback address and port, an HTTP path, and
the model identifier understood by the service.

```sh
./target/release/assay run --config assay.json --model local \
  --prompt "Explain TCP half-close"

./target/release/assay agent --config assay.json --model local \
  --task "Describe a small refactor" --dry-run
```

To compare models, configure a second entry named `other`, then run:

```sh
./target/release/assay compare --config assay.json --models local,other \
  --prompt "Explain TCP half-close"
```

## Operating assumptions and limitations

- **Trust the model service.** A listener on loopback runs separately from
  Core and can log, retain, or forward requests. Use a service you trust
  with the prompt and any disclosed file text.
- **Treat local output as visible to other local tools.** Shell redirection
  and terminal capture can expose prompts or results. Use a workspace
  under your control and review output and audit logs before sharing them.
- **Read audit records in order.** An allow records a decision. Missing or
  unconfirmed outcomes leave subsequent activity uncertain. A completed
  exchange leaves the model service's handling of the data unknown.
- **Read diagnostics within their scope.** `offline-check` covers selected
  restrictions on child processes on macOS. Unix-domain sockets, POSIX
  shared memory, and System V IPC are reported as `NOT PROVEN`. Core and
  the model service run outside that diagnostic.

See [Security and vulnerability reporting](SECURITY.md) for operating limits
and the private reporting route.

## Verification and research

### Historical independent review

The independent Slice 3C-1 Round 5 review exercised the pre-commit snapshot
recorded in the closeout for `b0de333`. It reported **622 passed, zero failed,
zero ignored, and two approved wildcard-bind exclusions** from 624
inventoried tests on macOS. Clippy and formatting also passed.

### Local release-candidate verification

On December 20, 2026, routine verification of the curated v0.1.0 candidate
ran on macOS 27.2.1 (arm64) with Rust and Cargo 1.98.1. The locked offline
release build passed. The inventory listed **624 tests**. The bounded suite
reported **622 passed, 0 failed, 0 ignored, and 2 approved wildcard-bind
exclusions**. All-target Clippy with warnings denied and formatting passed.

The approved exclusions were:

- `the_probe_refuses_a_socket_of_the_wrong_kind_a_connected_one_or_a_non_loopback_one`
- `run_bare_with_a_wrong_kind_of_socket_or_a_connected_one_the_probe_still_cannot_reach_the_model`

These results apply to the unchanged implementation, tests, and build
metadata. This README update was documentation-only.

### Development checks

The repository includes unit tests, fake model services, and integration
fixtures for request and agent behavior. Development checks for a candidate
revision include:

```sh
cargo test --locked
cargo clippy --locked --all-targets -- -D warnings
cargo fmt --check
```

The research asks whether narrowly scoped authorization and audit records
help an operator understand a model-assisted session. The evidence is tied
to the reviewed implementation and test conditions.

## Project status

v0.1.0 is the first public source release. Prompt streaming and
comparison are implemented. Workspace and agent features are experimental,
and the macOS diagnostic provides partial evidence only. Platform coverage
and published release support remain limited.

## Contributing

Bug reports, questions, and documentation suggestions are welcome. If you
want to implement a change, start with [Contributing](CONTRIBUTING.md).

## License

Copyright 2026 Erik Kowalski

The software selected for the v0.1.0 source distribution is licensed under
[Apache License 2.0](LICENSE). Included third-party material remains subject
to its applicable terms.
