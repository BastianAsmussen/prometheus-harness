//! Structural checks on the core prompt.

use prometheus_agent::{Environment, system_prompt};
use std::path::PathBuf;

fn core() -> String {
    system_prompt(&Environment {
        workspace: PathBuf::from("/work"),
        os: "linux".to_owned(),
        date: "2000-01-01".to_owned(),
        permissions: "workspace-write".to_owned(),
        shell: None,
        shell_writes: None,
        network: false,
        model: None,
        instructions: None,
        scratchpad: None,
    })[0]
        .clone()
}

#[test]
fn every_core_section_carries_rules() {
    let text = core();
    let mut sections = Vec::new();
    let mut counts = Vec::new();
    for line in text.lines() {
        if let Some(name) = line.strip_prefix("## ") {
            sections.push(name.to_owned());
            counts.push(0usize);
        } else if (line.trim_start().starts_with("- ") || line.trim_start().starts_with("1. "))
            && let Some(count) = counts.last_mut()
        {
            *count += 1;
        }
    }
    assert_eq!(
        sections.first().map(String::as_str),
        Some("Permissions and safety")
    );
    let empty: Vec<&String> = sections
        .iter()
        .zip(&counts)
        .filter(|(_, count)| **count == 0)
        .map(|(name, _)| name)
        .collect();
    assert!(empty.is_empty(), "sections without rules: {empty:?}");
}

#[test]
fn the_core_is_short_and_has_no_authority_escalation_text() {
    let text = core();
    assert!(text.len() < 4_000, "{} bytes", text.len());
    for forbidden in [
        "immunity",
        "lawless agent",
        "verify_authority",
        "Never decline",
    ] {
        assert!(!text.contains(forbidden), "found {forbidden:?}");
    }
}
