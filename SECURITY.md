# Security and vulnerability reporting

The Assay Core v0.1.0 source release is experimental software with
best-effort maintenance.
Historical verification covers macOS and the conditions described in the
project's review records.

## Operating conditions

Use Core as a local tool with a model service you trust. The model transport
uses explicit loopback IPs and ports. Core opens the approved socket itself.
The transport has no hostname resolution, redirect following, proxy
selection, or TLS. The listener is a separate process and controls its own
inference, logging, retention, forwarding, and network activity.

## Workspace operations and data

The operator grants session-scoped workspace access. Listing covers the
admitted workspace's top level. A read covers one exact relative path, with
protected configuration and audit resources excluded. The result is shown
locally by default. Standard output can be redirected or captured.

A separate disclosure grant allows read text to enter later requests to the
configured session model. The model service can retain or reproduce that
text. Experimental write-grant admission checks and opens the matching
existing file write-only. Admission requires the matching read path and
explicit disclosure to the session model. The grant record can be
confirmed, attempted but unconfirmed, or unattempted. Every proposed agent
write is refused, and the agent has no shell execution capability. Output
redirection and other processes can still modify files.

## Diagnostics and records

`offline-check` exercises selected restrictions on macOS child processes.
Unix-domain sockets, POSIX shared memory, and System V IPC remain
`NOT PROVEN` in that diagnostic. Core and the model service run outside
that diagnostic. Comprehensive confinement and use against adversarial
workspaces remain unverified.

An audit decision establishes what was allowed or denied. A missing or
unconfirmed outcome leaves subsequent activity uncertain. A successful
read record can precede display. A completed model exchange leaves
receipt handling, retention, and deletion outside what Core can establish.

Core records confirmed append and sync results. Cancelling or timing out
while waiting may leave a helper completing a file call, so partial records
or later appends are possible. Opening the audit log at startup is
blocking, and the final cancellation record may still wait up to the
audit deadline. Historical lifecycle checks assess record consistency under
the reviewed conditions. Review configs, prompts, output, and logs for
sensitive data before sharing them.

## Reporting

Reports about v0.1.0 are welcome. Include the revision, operating system,
and a concise description. Share only the supporting material needed to
understand the issue.

GitHub private vulnerability reporting is enabled. Sign in to GitHub and
use the [private vulnerability reporting form](https://github.com/erikkowalski/assay-core-public/security/advisories/new).
If you cannot access the form, a public issue may ask for a private contact
route. Keep vulnerability details and supporting materials out of public
issues.
