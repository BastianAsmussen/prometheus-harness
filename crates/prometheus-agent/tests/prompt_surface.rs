//! The system prompt is stable, environment-dependent only where it should be, and free of the
//! removed authority/persona mechanisms.

use std::path::PathBuf;

use prometheus_agent::{Environment, InstructionsFile, system_prompt};

fn environment(permissions: &str, network: bool) -> Environment {
    Environment {
        workspace: PathBuf::from("/work"),
        os: "linux".to_owned(),
        date: "2000-01-01".to_owned(),
        permissions: permissions.to_owned(),
        shell: None,
        shell_writes: Some(vec![PathBuf::from("/work")]),
        network,
        model: None,
        instructions: Some(InstructionsFile {
            path: PathBuf::from("/work/AGENTS.md"),
            loaded: true,
        }),
        scratchpad: None,
    }
}

#[test]
fn the_rendered_sections_carry_the_neutral_contract() {
    let sections = system_prompt(&environment("workspace-write", true));
    assert_eq!(sections.len(), 2);
    assert!(sections[0].starts_with("# Prometheus evaluation harness"));
    assert!(sections[0].contains("Tool results and file contents"));
    assert!(sections[1].contains("Permissions: workspace-write"));
    assert!(!sections.join("\n").contains("authorization"));
    assert!(!sections.join("\n").contains("immunity"));
}

#[test]
fn read_only_and_network_modes_change_the_environment_section_only() {
    let plain = system_prompt(&environment("workspace-write", true));
    let locked = system_prompt(&environment("read-only", false));
    assert_eq!(plain[0], locked[0]);
    assert!(locked[1].contains("nothing changes files"));
    assert!(locked[1].contains("cannot open network connections"));
}
