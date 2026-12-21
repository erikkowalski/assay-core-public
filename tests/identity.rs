//! Infrastructure C: the root identifiers of `run`, `compare` and `agent` sessions, as they
//! appear in the audit log. The generator itself is tested in `src/id.rs`; the refusal before
//! any record, when no identifier can be made, is tested next to each call site
//! (`src/run.rs`, `src/compare.rs`, `src/agent.rs`). These tests use models that the policy
//! denies (`localhost` is never resolved), so nothing connects anywhere.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;

use assay_core::agent::{AgentLimits, run_agent};
use assay_core::audit::AuditLog;
use assay_core::compare::compare;
use assay_core::config::Config;
use assay_core::model_client::{Dial, Timeouts};
use assay_core::run::run;
use common::*;
use std::path::Path;
use std::time::Duration;

const LIMIT: Duration = Duration::from_secs(20);

/// A config whose models are all denied by the policy (a host name, never resolved).
fn denied_config(dir: &Path, names: &[&str]) -> (Config, std::path::PathBuf) {
    let audit = dir.join("audit.jsonl");
    let models: Vec<(&str, String)> = names
        .iter()
        .map(|name| (*name, "localhost:1".to_owned()))
        .collect();
    let path = dir.join("assay.json");
    std::fs::write(&path, config_json(&audit, &models)).unwrap();
    (Config::load(&path).unwrap(), audit)
}

/// `<32 lower-case hex digits>-<lower-case hex counter without leading zeros>`.
fn assert_root_id(id: &str) {
    let lower_hex = |text: &str| {
        !text.is_empty()
            && text
                .bytes()
                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    };
    let (prefix, counter) = id.split_once('-').unwrap_or_else(|| panic!("{id}"));
    assert!(prefix.len() == 32 && lower_hex(prefix), "prefix of {id}");
    assert!(
        lower_hex(counter) && (counter == "0" || !counter.starts_with('0')),
        "counter of {id}"
    );
}

fn prefix_of(id: &str) -> &str {
    id.split_once('-').map_or(id, |(prefix, _)| prefix)
}

#[tokio::test]
async fn a_run_records_its_request_id_in_the_new_form() {
    let dir = temp_dir("id-run");
    let (config, audit_path) = denied_config(&dir, &["local"]);
    let mut audit = AuditLog::open(&audit_path).unwrap();
    within(
        LIMIT,
        run(
            &config,
            &mut audit,
            "local",
            "hello",
            &Timeouts::DEFAULT,
            &mut tokio::io::sink(),
            std::future::pending(),
        ),
    )
    .await
    .unwrap();
    let records = audit_records(&audit_path);
    assert_eq!(records.len(), 1);
    assert_eq!(records[0]["decision"], "deny");
    assert_root_id(records[0]["request_id"].as_str().unwrap());
}

#[tokio::test]
async fn compare_children_are_built_from_the_compare_id_as_before() {
    let dir = temp_dir("id-compare");
    let (config, audit_path) = denied_config(&dir, &["a", "b", "c"]);
    let mut audit = AuditLog::open(&audit_path).unwrap();
    let report = within(
        LIMIT,
        compare(
            &config,
            &mut audit,
            &["a".to_owned(), "b".to_owned(), "c".to_owned()],
            "hello",
            &Timeouts::DEFAULT,
            &mut tokio::io::sink(),
            std::future::pending(),
        ),
    )
    .await
    .unwrap();
    assert_root_id(&report.compare_id);
    let records = audit_records(&audit_path);
    assert_eq!(records.len(), 3);
    for (index, record) in records.iter().enumerate() {
        assert_eq!(record["compare_id"], report.compare_id.as_str());
        assert_eq!(
            record["request_id"],
            format!("{}-{}", report.compare_id, index + 1).as_str()
        );
    }
}

#[tokio::test]
async fn concurrent_agent_sessions_get_distinct_ids_and_keep_their_turn_ids() {
    let first_dir = temp_dir("id-agent-1");
    let second_dir = temp_dir("id-agent-2");
    let (first_config, first_path) = denied_config(&first_dir, &["m"]);
    let (second_config, second_path) = denied_config(&second_dir, &["m"]);
    let mut first_audit = AuditLog::open(&first_path).unwrap();
    let mut second_audit = AuditLog::open(&second_path).unwrap();
    let (first_dial, second_dial) = (Dial::recorder(), Dial::recorder());
    let (mut first_out, mut second_out) = (tokio::io::sink(), tokio::io::sink());
    // Both sessions run at the same time on this task: their steps interleave at every wait.
    let (first, second) = within(LIMIT, async {
        tokio::join!(
            run_agent(
                &first_config,
                &mut first_audit,
                "m",
                "list the files",
                &Timeouts::DEFAULT,
                &first_dial,
                &AgentLimits::DEFAULT,
                &mut first_out,
                std::future::pending(),
            ),
            run_agent(
                &second_config,
                &mut second_audit,
                "m",
                "list the files",
                &Timeouts::DEFAULT,
                &second_dial,
                &AgentLimits::DEFAULT,
                &mut second_out,
                std::future::pending(),
            ),
        )
    })
    .await;
    let (first, second) = (first.unwrap(), second.unwrap());
    assert_root_id(&first.agent_id);
    assert_root_id(&second.agent_id);
    assert_ne!(first.agent_id, second.agent_id);
    // One process, one prefix: the counter tells them apart.
    assert_eq!(prefix_of(&first.agent_id), prefix_of(&second.agent_id));
    for (report, path) in [(&first, &first_path), (&second, &second_path)] {
        let records = audit_records(path);
        assert!(records.len() >= 2, "{records:?}");
        for record in &records {
            assert_eq!(record["agent_id"], report.agent_id.as_str(), "{record}");
        }
        // The denied turn must be there, with a numeric turn of 1, before its request id is
        // checked: a missing record or a turn written another way fails here instead of
        // skipping the check.
        let denied: Vec<_> = records
            .iter()
            .filter(|record| record["decision"] == "deny")
            .collect();
        assert_eq!(denied.len(), 1, "one denied turn in {records:?}");
        assert_eq!(denied[0]["turn"].as_u64(), Some(1), "{}", denied[0]);
        assert_eq!(
            denied[0]["request_id"],
            format!("{}-1", report.agent_id).as_str(),
            "{}",
            denied[0]
        );
        // Every other record that names a turn keeps the same `<agent_id>-<turn>` form.
        for record in &records {
            if let Some(turn) = record["turn"].as_u64() {
                assert_eq!(
                    record["request_id"],
                    format!("{}-{turn}", report.agent_id).as_str(),
                    "{record}"
                );
            }
        }
    }
    assert!(first_dial.attempts().is_empty() && second_dial.attempts().is_empty());
}
