//! The test-side audit classifier (`agent_sessions` in `tests/common`), on logs built in memory:
//! no model, no network, no files. Each lifecycle or schema rule has a valid example and an
//! invalid counterpart. The fixtures have the writer's exact shape
//! (`tests/agent.rs`: `the_classifier_fixtures_have_the_writers_shape`).
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;

use common::*;
use serde_json::Value;

const ID: &str = "s1";

fn allow(turn: u64) -> Value {
    fixture_decision(ID, turn, true)
}
fn deny(turn: u64) -> Value {
    fixture_decision(ID, turn, false)
}
fn completed(turn: u64) -> Value {
    fixture_outcome(ID, turn, "completed", "")
}
fn failed(turn: u64, reason: &str) -> Value {
    fixture_outcome(ID, turn, "failed", reason)
}
fn cancelled(turn: u64) -> Value {
    fixture_outcome(ID, turn, "cancelled", "")
}
fn action(turn: u64, name: &str) -> Value {
    fixture_action(ID, turn, name)
}
fn end(token: &str, requests: u64, actions: u64, rejections: u64) -> Value {
    fixture_end(ID, token, requests, actions, rejections)
}

/// `record` with one field changed (or removed, for `Value::Null`).
fn with(mut record: Value, field: &str, value: Value) -> Value {
    if value.is_null() {
        record.as_object_mut().unwrap().remove(field);
    } else {
        record[field] = value;
    }
    record
}

/// How the classifier reads session `ID` in `records` (which must be a readable log).
fn classify(records: &[Value]) -> SessionEnd {
    let mut sessions = agent_sessions(records)
        .unwrap_or_else(|reason| panic!("a malformed log ({reason}): {records:?}"));
    sessions.remove(ID).expect("the session is in the log")
}

/// `Ended`, with the token and counts of `records`' last record.
fn ended_as_written(records: &[Value]) -> SessionEnd {
    let last = records.last().unwrap();
    SessionEnd::Ended {
        end: last["end"].as_str().unwrap().to_owned(),
        requests: last["requests"].as_u64().unwrap(),
        actions: last["actions"].as_u64().unwrap(),
        rejections: last["rejections"].as_u64().unwrap(),
    }
}

/// One rule: a session that follows it (read as `Ended`, with its own counts) and one that
/// breaks it (read as `Indeterminate(reason)`).
struct Rule {
    rule: &'static str,
    valid: Vec<Value>,
    invalid: Vec<Value>,
    reason: &'static str,
}

fn check(rules: Vec<Rule>) {
    for rule in rules {
        assert_eq!(
            classify(&rule.valid),
            ended_as_written(&rule.valid),
            "valid example of: {}",
            rule.rule
        );
        assert_eq!(
            classify(&rule.invalid),
            SessionEnd::Indeterminate(rule.reason),
            "invalid counterpart of: {}",
            rule.rule
        );
    }
}

/// The real two-turn shape: a rejected reply, then `finish`.
fn rejected_then_finished() -> Vec<Value> {
    vec![
        allow(1),
        completed(1),
        allow(2),
        completed(2),
        action(2, "finish"),
        end("finished", 2, 1, 1),
    ]
}

const CANNOT_LEAD: &str = "an end the records before it cannot lead to";
const OUT_OF_RANGE: &str = "rejections outside what the records allow";

#[test]
fn each_end_follows_only_from_the_records_before_it() {
    check(vec![
        // No request at all: the check before the first request stopped the session.
        Rule {
            rule: "zero requests: deadline",
            valid: vec![end("timed_out", 0, 0, 0)],
            invalid: vec![end("finished", 0, 0, 0)],
            reason: CANNOT_LEAD,
        },
        Rule {
            rule: "zero requests: Ctrl-C",
            valid: vec![end("cancelled", 0, 0, 0)],
            invalid: vec![end("denied", 0, 0, 0)],
            reason: CANNOT_LEAD,
        },
        Rule {
            rule: "zero requests: request limit (limits are not recorded)",
            valid: vec![end("request_limit", 0, 0, 0)],
            invalid: vec![end("request_failed", 0, 0, 0)],
            reason: CANNOT_LEAD,
        },
        Rule {
            rule: "zero requests: history full (limits are not recorded)",
            valid: vec![end("history_full", 0, 0, 0)],
            invalid: vec![end("rejected", 0, 0, 0)],
            reason: CANNOT_LEAD,
        },
        // A denial ends the session `denied`, and only `denied`.
        Rule {
            rule: "a denied request ends `denied`, never `finished`",
            valid: vec![deny(1), end("denied", 1, 0, 0)],
            invalid: vec![deny(1), end("finished", 1, 0, 0)],
            reason: CANNOT_LEAD,
        },
        Rule {
            rule: "a denied request does not end `timed_out`",
            valid: vec![deny(1), end("denied", 1, 0, 0)],
            invalid: vec![deny(1), end("timed_out", 1, 0, 0)],
            reason: CANNOT_LEAD,
        },
        Rule {
            rule: "nothing follows a denied request",
            valid: vec![deny(1), end("denied", 1, 0, 0)],
            invalid: vec![deny(1), allow(2), completed(2), end("timed_out", 2, 0, 0)],
            reason: "a request after a denied request",
        },
        Rule {
            rule: "a denied request has no outcome",
            valid: vec![deny(1), end("denied", 1, 0, 0)],
            invalid: vec![deny(1), completed(1), end("denied", 1, 0, 0)],
            reason: "an outcome for a denied request",
        },
        Rule {
            rule: "a denied request has no action",
            valid: vec![deny(1), end("denied", 1, 0, 0)],
            invalid: vec![deny(1), action(1, "finish"), end("denied", 1, 1, 0)],
            reason: "an action without a completed outcome",
        },
        // A failed request: the deadline (two fixed reasons) or anything else.
        Rule {
            rule: "the deadline during a request ends `timed_out`",
            valid: vec![
                allow(1),
                failed(1, "session time limit reached"),
                end("timed_out", 1, 0, 0),
            ],
            invalid: vec![
                allow(1),
                failed(1, "session time limit reached"),
                end("request_failed", 1, 0, 0),
            ],
            reason: CANNOT_LEAD,
        },
        Rule {
            rule: "the deadline before connecting ends `timed_out`",
            valid: vec![
                allow(1),
                failed(1, "session time limit reached before connecting"),
                end("timed_out", 1, 0, 0),
            ],
            invalid: vec![
                allow(1),
                failed(1, "session time limit reached before connecting"),
                end("cancelled", 1, 0, 0),
            ],
            reason: CANNOT_LEAD,
        },
        Rule {
            rule: "any other failure ends `request_failed`",
            valid: vec![
                allow(1),
                failed(1, "cannot connect (connection refused)"),
                end("request_failed", 1, 0, 0),
            ],
            invalid: vec![
                allow(1),
                failed(1, "cannot connect (connection refused)"),
                end("timed_out", 1, 0, 0),
            ],
            reason: CANNOT_LEAD,
        },
        Rule {
            rule: "nothing follows a failed request",
            valid: vec![
                allow(1),
                failed(1, "server returned status 500"),
                end("request_failed", 1, 0, 0),
            ],
            invalid: vec![
                allow(1),
                failed(1, "server returned status 500"),
                allow(2),
                completed(2),
                action(2, "finish"),
                end("finished", 2, 1, 0),
            ],
            reason: "a request after one that did not complete",
        },
        // A request cancelled by Ctrl-C.
        Rule {
            rule: "a cancelled request ends `cancelled`",
            valid: vec![allow(1), cancelled(1), end("cancelled", 1, 0, 0)],
            invalid: vec![allow(1), cancelled(1), end("timed_out", 1, 0, 0)],
            reason: CANNOT_LEAD,
        },
        Rule {
            // Restored after Codex Round 3: the earlier suite had this case and the table
            // migration dropped it.
            rule: "a cancelled request has no action",
            valid: vec![allow(1), cancelled(1), end("cancelled", 1, 0, 0)],
            invalid: vec![
                allow(1),
                cancelled(1),
                action(1, "finish"),
                end("cancelled", 1, 1, 0),
            ],
            reason: "an action without a completed outcome",
        },
        Rule {
            rule: "an allowed request has an outcome",
            valid: vec![allow(1), cancelled(1), end("cancelled", 1, 0, 0)],
            invalid: vec![allow(1), end("cancelled", 1, 0, 0)],
            reason: "an allowed request with no outcome",
        },
        // A completed reply with no action.
        Rule {
            rule: "a completed reply then the deadline (Erik's example, 1/0/0)",
            valid: vec![allow(1), completed(1), end("timed_out", 1, 0, 0)],
            invalid: vec![allow(1), completed(1), end("finished", 1, 0, 0)],
            reason: CANNOT_LEAD,
        },
        Rule {
            rule: "a completed reply then Ctrl-C (Erik's example, 1/0/0)",
            valid: vec![allow(1), completed(1), end("cancelled", 1, 0, 0)],
            invalid: vec![allow(1), completed(1), end("request_failed", 1, 0, 0)],
            reason: CANNOT_LEAD,
        },
        Rule {
            rule: "a rejected reply that reaches the rejection limit",
            valid: vec![allow(1), completed(1), end("rejected", 1, 0, 1)],
            invalid: vec![allow(1), completed(1), end("denied", 1, 0, 1)],
            reason: CANNOT_LEAD,
        },
        // A recorded action.
        Rule {
            rule: "`finished` needs a recorded `finish`",
            valid: vec![
                allow(1),
                completed(1),
                action(1, "finish"),
                end("finished", 1, 1, 0),
            ],
            invalid: vec![
                allow(1),
                completed(1),
                action(1, "read_file"),
                end("finished", 1, 1, 0),
            ],
            reason: CANNOT_LEAD,
        },
        Rule {
            rule: "a `finish` may still end `timed_out`",
            valid: vec![
                allow(1),
                completed(1),
                action(1, "finish"),
                end("timed_out", 1, 1, 0),
            ],
            invalid: vec![
                allow(1),
                completed(1),
                action(1, "finish"),
                end("request_limit", 1, 1, 0),
            ],
            reason: CANNOT_LEAD,
        },
        Rule {
            rule: "a `finish` may still end `cancelled`",
            valid: vec![
                allow(1),
                completed(1),
                action(1, "finish"),
                end("cancelled", 1, 1, 0),
            ],
            invalid: vec![
                allow(1),
                completed(1),
                action(1, "finish"),
                end("history_full", 1, 1, 0),
            ],
            reason: CANNOT_LEAD,
        },
        Rule {
            rule: "no request follows a recorded `finish`",
            valid: vec![
                allow(1),
                completed(1),
                action(1, "read_file"),
                allow(2),
                completed(2),
                action(2, "finish"),
                end("finished", 2, 2, 0),
            ],
            invalid: vec![
                allow(1),
                completed(1),
                action(1, "finish"),
                allow(2),
                completed(2),
                action(2, "finish"),
                end("finished", 2, 2, 0),
            ],
            reason: "a request after a finish action",
        },
        Rule {
            rule: "another action, then a check before the next request",
            valid: vec![
                allow(1),
                completed(1),
                action(1, "read_file"),
                end("request_limit", 1, 1, 0),
            ],
            invalid: vec![
                allow(1),
                completed(1),
                action(1, "read_file"),
                end("rejected", 1, 1, 0),
            ],
            reason: CANNOT_LEAD,
        },
        Rule {
            rule: "another action, then history full",
            valid: vec![
                allow(1),
                completed(1),
                action(1, "write_file"),
                end("history_full", 1, 1, 0),
            ],
            invalid: vec![
                allow(1),
                completed(1),
                action(1, "write_file"),
                end("denied", 1, 1, 0),
            ],
            reason: CANNOT_LEAD,
        },
    ]);
}

#[test]
fn rejections_lie_between_what_the_records_establish_and_what_they_allow() {
    check(vec![
        Rule {
            rule: "a last completed reply then the deadline: 0 or 1 rejections",
            valid: vec![allow(1), completed(1), end("timed_out", 1, 0, 1)],
            invalid: vec![allow(1), completed(1), end("timed_out", 1, 0, 2)],
            reason: OUT_OF_RANGE,
        },
        Rule {
            rule: "a last completed reply then Ctrl-C: 0 or 1 rejections",
            valid: vec![allow(1), completed(1), end("cancelled", 1, 0, 1)],
            invalid: vec![allow(1), completed(1), end("cancelled", 1, 0, 2)],
            reason: OUT_OF_RANGE,
        },
        Rule {
            rule: "`rejected` establishes that the last reply was rejected",
            valid: vec![allow(1), completed(1), end("rejected", 1, 0, 1)],
            invalid: vec![allow(1), completed(1), end("rejected", 1, 0, 0)],
            reason: OUT_OF_RANGE,
        },
        Rule {
            rule: "`request_limit` after a completed reply establishes a rejection",
            valid: vec![allow(1), completed(1), end("request_limit", 1, 0, 1)],
            invalid: vec![allow(1), completed(1), end("request_limit", 1, 0, 0)],
            reason: OUT_OF_RANGE,
        },
        Rule {
            rule: "`history_full` after a completed reply establishes a rejection",
            valid: vec![allow(1), completed(1), end("history_full", 1, 0, 1)],
            invalid: vec![allow(1), completed(1), end("history_full", 1, 0, 0)],
            reason: OUT_OF_RANGE,
        },
        Rule {
            // Codex Round 2: the earlier positive fixture (this history with 0 rejections) was
            // impossible. A completed reply followed by another request was rejected.
            rule: "a rejected reply then a finish: exactly 1 rejection",
            valid: rejected_then_finished(),
            invalid: {
                let mut records = rejected_then_finished();
                records[5] = end("finished", 2, 1, 0);
                records
            },
            reason: OUT_OF_RANGE,
        },
        Rule {
            rule: "a rejected reply then a finish: not 2 rejections",
            valid: rejected_then_finished(),
            invalid: {
                let mut records = rejected_then_finished();
                records[5] = end("finished", 2, 1, 2);
                records
            },
            reason: OUT_OF_RANGE,
        },
        Rule {
            rule: "two rejections, then a third reply and the deadline: 2 or 3",
            valid: vec![
                allow(1),
                completed(1),
                allow(2),
                completed(2),
                allow(3),
                completed(3),
                end("timed_out", 3, 0, 2),
            ],
            invalid: vec![
                allow(1),
                completed(1),
                allow(2),
                completed(2),
                allow(3),
                completed(3),
                end("timed_out", 3, 0, 1),
            ],
            reason: OUT_OF_RANGE,
        },
        Rule {
            rule: "a valid action is not a rejection",
            valid: vec![
                allow(1),
                completed(1),
                action(1, "list_files"),
                allow(2),
                completed(2),
                action(2, "finish"),
                end("finished", 2, 2, 0),
            ],
            invalid: vec![
                allow(1),
                completed(1),
                action(1, "list_files"),
                allow(2),
                completed(2),
                action(2, "finish"),
                end("finished", 2, 2, 1),
            ],
            reason: OUT_OF_RANGE,
        },
    ]);
}

/// A session from a pattern, one letter per turn: `r` a completed reply with no action, `a` a
/// completed reply with a `read_file` action. The end record carries `token` and the counts the
/// pattern gives (every `r` counted as a rejection).
fn session(pattern: &str, token: &str) -> Vec<Value> {
    let mut records = Vec::new();
    let (mut actions, mut rejections) = (0, 0);
    for (turn, step) in (1..).zip(pattern.chars()) {
        records.extend([allow(turn), completed(turn)]);
        match step {
            'a' => {
                records.push(action(turn, "read_file"));
                actions += 1;
            }
            'r' => rejections += 1,
            other => panic!("unknown step {other}"),
        }
    }
    let requests = pattern.len() as u64;
    records.push(end(token, requests, actions, rejections));
    records
}

const NO_SINGLE_LIMIT: &str = "a rejected end that no single correction limit allows";

#[test]
fn a_rejected_end_fits_one_fixed_correction_limit() {
    // The writer ends `rejected` when the rejections in a row exceed the correction limit, and
    // a recorded action resets that count. So every earlier streak the agent continued past
    // must be strictly shorter than the final one.
    check(vec![
        Rule {
            // Codex Round 3, exactly: r, read_file, r, ending `rejected` with 3/1/2. Going on
            // after turn 1 needs a limit of at least 1; stopping at turn 3 needs a limit of 0.
            rule: "an earlier single rejection, then two in a row at the end (limit 1)",
            valid: session("rarr", "rejected"),
            invalid: session("rar", "rejected"),
            reason: NO_SINGLE_LIMIT,
        },
        Rule {
            rule: "an earlier streak as long as the final one",
            valid: session("rrarrr", "rejected"),
            invalid: session("rrarr", "rejected"),
            reason: NO_SINGLE_LIMIT,
        },
        Rule {
            rule: "an earlier streak longer than the final one",
            valid: session("rrrarrrr", "rejected"),
            invalid: session("rrrarr", "rejected"),
            reason: NO_SINGLE_LIMIT,
        },
        Rule {
            rule: "the longest earlier streak counts, not the last one",
            valid: session("rrarararrr", "rejected"),
            invalid: session("rrararar", "rejected"),
            reason: NO_SINGLE_LIMIT,
        },
    ]);
    // Codex Round 3's exact records, written out, with the counts it gave.
    let codex = vec![
        allow(1),
        completed(1),
        allow(2),
        completed(2),
        action(2, "read_file"),
        allow(3),
        completed(3),
        end("rejected", 3, 1, 2),
    ];
    assert_eq!(codex, session("rar", "rejected"));
    assert_eq!(classify(&codex), SessionEnd::Indeterminate(NO_SINGLE_LIMIT));
    // Valid: a rejection on the first turn ends the session (limit 0), alone or after actions
    // (an action followed by an action is a streak of zero).
    for pattern in ["r", "ar", "aar"] {
        let records = session(pattern, "rejected");
        assert_eq!(classify(&records), ended_as_written(&records), "{pattern}");
    }
    // Valid: the rule applies to `rejected` only. The limit is not recorded, so the same
    // history ending any other way is not checked against it.
    for token in ["request_limit", "history_full"] {
        let records = session("rrarr", token);
        assert_eq!(classify(&records), ended_as_written(&records), "{token}");
    }
}

#[test]
fn request_and_action_fields_follow_the_dry_run_schema() {
    let finished = || {
        vec![
            allow(1),
            completed(1),
            action(1, "finish"),
            end("finished", 1, 1, 0),
        ]
    };
    let changed = |index: usize, field: &str, value: Value| {
        let mut records = finished();
        records[index] = with(records[index].clone(), field, value);
        records
    };
    let mut rules = vec![
        Rule {
            rule: "action names come from the protocol",
            valid: finished(),
            invalid: changed(2, "action", "delete_everything".into()),
            reason: "an unknown action name",
        },
        Rule {
            rule: "an action is only ever parsed, never executed",
            valid: finished(),
            invalid: changed(2, "status", "executed".into()),
            reason: "an action status other than parsed_only",
        },
        Rule {
            rule: "request_id is <agent_id>-<turn>, even when substituted consistently",
            valid: finished(),
            invalid: {
                let mut records = finished();
                for record in &mut records[..3] {
                    *record = with(record.clone(), "request_id", "other-1".into());
                }
                records
            },
            reason: "a request_id that does not match agent_id and turn",
        },
        Rule {
            rule: "request_id and turn agree on every record",
            valid: finished(),
            invalid: changed(1, "turn", 2.into()),
            reason: "a request_id that does not match agent_id and turn",
        },
        Rule {
            rule: "the note is the fixed one",
            valid: finished(),
            invalid: changed(2, "note", "executed".into()),
            reason: "a malformed record",
        },
    ];
    for (index, field, value) in [
        (0, "ts", Value::Null),
        (0, "model", Value::Null),
        (0, "target", 9.into()),
        (0, "reason", Value::Null),
        (0, "decision", "maybe".into()),
        (0, "turn", "1".into()),
        (1, "outcome", "maybe".into()),
        (1, "reason", Value::Null),
        (1, "output_bytes", (-1).into()),
        (2, "action", 1.into()),
        (2, "reply_bytes", "40".into()),
        (2, "request_id", Value::Null),
        (3, "ts", Value::Null),
    ] {
        rules.push(Rule {
            rule: "required fields have their types and values",
            valid: finished(),
            invalid: changed(index, field, value),
            reason: "a malformed record",
        });
    }
    rules.push(Rule {
        rule: "the end carries all three counts",
        valid: finished(),
        invalid: changed(3, "rejections", Value::Null),
        reason: "a count is missing",
    });
    rules.push(Rule {
        rule: "a count is a whole number",
        valid: finished(),
        invalid: changed(3, "actions", (-1).into()),
        reason: "a count is missing",
    });
    rules.push(Rule {
        rule: "the end token is one of eight",
        valid: finished(),
        invalid: changed(3, "end", "succeeded".into()),
        reason: "unknown end token",
    });
    check(rules);
    // Every protocol action name is accepted.
    let mut records = Vec::new();
    for (turn, name) in (1..).zip(ACTION_NAMES) {
        records.extend([allow(turn), completed(turn), action(turn, name)]);
    }
    records.push(end("finished", 5, 5, 0));
    assert_eq!(classify(&records), ended_as_written(&records));
}

#[test]
fn duplicate_orphaned_and_out_of_order_records_are_indeterminate() {
    let base = rejected_then_finished;
    let changed = |change: &dyn Fn(&mut Vec<Value>)| {
        let mut records = base();
        change(&mut records);
        records
    };
    let mut rules = Vec::new();
    // The duplicated-outcome case (Codex Round 1, as reconstructed): request 1's outcome twice,
    // with the true rejection count and an inflated one.
    for rejections in [1, 2] {
        rules.push(Rule {
            rule: "one outcome per request",
            valid: base(),
            invalid: changed(&|r| {
                r.insert(2, completed(1));
                r[6] = end("finished", 2, 1, rejections);
            }),
            reason: "more than one outcome for a request",
        });
    }
    for (rule, invalid, reason) in [
        (
            "one decision per request",
            changed(&|r| r.insert(1, allow(1))),
            "more than one decision for a request",
        ),
        (
            "one action per request",
            changed(&|r| r.insert(5, action(2, "finish"))),
            "more than one action for a request",
        ),
        (
            "an outcome has a decision",
            changed(&|r| r.insert(4, completed(9))),
            "a record with no decision",
        ),
        (
            "an action has a decision",
            changed(&|r| r.insert(5, action(9, "finish"))),
            "a record with no decision",
        ),
        (
            "the decision comes first",
            changed(&|r| r.swap(0, 1)),
            "a record with no decision",
        ),
        (
            "the action comes after its outcome",
            changed(&|r| r.swap(3, 4)),
            "an action without a completed outcome",
        ),
        (
            "a request waits for the previous outcome",
            changed(&|r| r.swap(1, 2)),
            "a request before the previous one's outcome",
        ),
        (
            "records belong to the latest request",
            changed(&|r| r.insert(3, action(1, "read_file"))),
            "a record for an earlier request",
        ),
        (
            "turns count 1, 2, 3",
            changed(&|r| {
                r[2] = fixture_decision(ID, 3, true);
            }),
            "turns out of order",
        ),
        (
            "one end record",
            changed(&|r| r.push(end("finished", 2, 1, 1))),
            "more than one end record",
        ),
        (
            "nothing after the end (a decision)",
            changed(&|r| r.push(allow(1))),
            "a record after the end record",
        ),
        (
            // N9 test (Codex Round 1): a copied actionless outcome after the end, counts unchanged.
            "nothing after the end (a copied outcome)",
            changed(&|r| r.push(completed(1))),
            "a record after the end record",
        ),
        (
            "an end record",
            changed(&|r| {
                r.pop();
            }),
            "no end record",
        ),
        (
            "requests = decisions",
            changed(&|r| r[5] = end("finished", 3, 1, 1)),
            "requests does not match the decision records",
        ),
        (
            "actions = action records",
            changed(&|r| r[5] = end("finished", 2, 0, 1)),
            "actions does not match the action records",
        ),
    ] {
        rules.push(Rule {
            rule,
            valid: base(),
            invalid,
            reason,
        });
    }
    check(rules);
}

#[test]
fn a_known_record_that_cannot_be_placed_makes_the_log_malformed() {
    let finished = || {
        vec![
            allow(1),
            completed(1),
            action(1, "finish"),
            end("finished", 1, 1, 0),
        ]
    };
    let run_decision = serde_json::json!({"ts": "t", "request_id": "r1", "event": "decision",
        "model": "m", "target": "127.0.0.1:9", "decision": "allow", "reason": "loopback address"});
    let compare_outcome = serde_json::json!({"ts": "t", "request_id": "c1-1", "compare_id": "c1",
        "event": "outcome", "outcome": "completed", "reason": "", "output_bytes": 3});
    // Valid: `run` and `compare` records (no agent fields) are not session records, and a
    // well-formed unknown kind is skipped even with agent fields, a bad agent_id included.
    let unknown = serde_json::json!({"ts": "t", "agent_id": 42, "request_id": "s1-1", "turn": 1,
        "event": "future_kind", "decision": "allow", "outcome": "completed", "action": "finish"});
    let mut mixed = vec![run_decision, compare_outcome, unknown];
    mixed.splice(1..1, finished());
    let sessions = agent_sessions(&mixed).unwrap();
    assert_eq!(sessions.len(), 1);
    assert_eq!(sessions[ID], ended_as_written(&finished()));

    // Codex Round 2: a known outcome appended after the end, with its matching request_id and
    // turn, but `agent_id` replaced by the number 42. It must not leave the history `Ended`.
    let mut codex = finished();
    codex.push(with(completed(1), "agent_id", 42.into()));
    assert_eq!(
        agent_sessions(&codex),
        Err("an agent record with no usable agent_id")
    );
    // Codex Round 3: the same trailing outcome with `agent_id` set to the empty string, and a
    // lone zero-request `timed_out` end with an empty `agent_id`. The writer never writes an
    // empty ID, so neither may start a session (the ID's format and uniqueness stay unchecked).
    let mut empty = finished();
    empty.push(with(completed(1), "agent_id", "".into()));
    assert_eq!(
        agent_sessions(&empty),
        Err("an agent record with no usable agent_id")
    );
    assert_eq!(
        agent_sessions(&[fixture_end("", "timed_out", 0, 0, 0)]),
        Err("an agent record with no usable agent_id")
    );
    for (what, record) in [
        (
            "an action with no agent_id",
            with(action(1, "finish"), "agent_id", Value::Null),
        ),
        (
            "an end with no agent_id",
            with(end("finished", 1, 1, 0), "agent_id", Value::Null),
        ),
        (
            "a decision with a turn but no agent_id",
            with(allow(1), "agent_id", Value::Null),
        ),
        ("an outcome with a numeric agent_id", {
            let mut outcome = completed(1);
            outcome["agent_id"] = 42.into();
            outcome
        }),
    ] {
        let mut records = finished();
        records.insert(1, record);
        assert_eq!(
            agent_sessions(&records),
            Err("an agent record with no usable agent_id"),
            "{what}"
        );
    }
    for line in [serde_json::json!({"agent_id": ID, "turn": 1}), 42.into()] {
        let mut records = finished();
        records.insert(1, line.clone());
        assert_eq!(
            agent_sessions(&records),
            Err("a line that is not a record with an event kind"),
            "{line}"
        );
    }
    // A well-formed unknown kind inside the session, carrying a known record's fields,
    // changes nothing.
    let mut inside = finished();
    inside.insert(3, with(action(1, "finish"), "event", "future_kind".into()));
    assert_eq!(classify(&inside), ended_as_written(&finished()));
}
