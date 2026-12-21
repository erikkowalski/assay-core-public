# Contributing to Assay Core

## Take part

Questions, ordinary bug reports, and documentation suggestions are welcome.
You can share those without a task number or an approved implementation
plan. For a bug report, include the revision, operating system, expected
behavior, and what happened. Review examples and logs for sensitive details
before sharing them. For suspected vulnerabilities, follow
[Security and vulnerability reporting](SECURITY.md).

## Propose a change

If you want to change files and submit a patch, propose the scope and confirm
the task number with the maintainer before editing. Keep changes small and
pause for review after each working slice. Ask the maintainer for the task
record and applicable implementation and review requirements. Changes to
security boundaries and new capabilities require explicit maintainer
approval.

Use an edition 2024 Rust toolchain and the macOS development environment in
the [README](README.md). The CLI and runtime live under `src/`. Integration
tests and fake model fixtures live under `tests/`. The maintainer records
implementation decisions in the development archive.

Record what changed, why you took that approach, what can go wrong, and how
the maintainer can verify it. Update the affected documentation and test
inventory. Add tests for new or changed observable behavior, use the
existing fake model server where applicable, and bound waits on external
events. The project requires a targeted proof for each new test when
mutation testing is authorized. The Task 9 suspension and its deferred
proofs remain in effect. Unbounded
background work and unauthorized stress workloads are outside the
development workflow.

## Verify and submit

For applicable changes, run:

```sh
cargo fmt --check
cargo test --locked
cargo clippy --locked --all-targets -- -D warnings
```

Report counts for tests that passed, failed, were ignored, or were excluded.
For documentation-only work, report the relevant checks and why Rust
verification was unnecessary. In the pull request, include the task, scope,
user-visible effect, checks, and remaining limitations. Follow the recorded
review rounds agreed with the maintainer. The first round covers the
working slice, and follow-up reviews cover the resulting fixes.
