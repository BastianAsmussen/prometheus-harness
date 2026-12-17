//! What building the system prompt costs.

use std::hint::black_box;
use std::path::PathBuf;

use criterion::{Criterion, criterion_group, criterion_main};
use prometheus_agent::{Environment, InstructionsFile, system_prompt};

fn plain() -> Environment {
    Environment {
        workspace: PathBuf::from("/home/user/project"),
        os: "linux".to_owned(),
        date: "2026-12-03".to_owned(),
        permissions: "workspace-write".to_owned(),
        shell: None,
        shell_writes: None,
        network: false,
        model: Some("openai/gpt-5".to_owned()),
        instructions: None,
        scratchpad: None,
    }
}

fn full() -> Environment {
    Environment {
        shell_writes: Some(
            (0..8)
                .map(|n| PathBuf::from(format!("/home/user/project/target/dir{n}")))
                .collect(),
        ),
        network: true,
        instructions: Some(InstructionsFile {
            path: PathBuf::from("/home/user/project/AGENTS.md"),
            loaded: true,
        }),
        scratchpad: Some(PathBuf::from("/home/user/.cache/prometheus/scratch")),
        ..plain()
    }
}

fn render(c: &mut Criterion) {
    let (plain, full) = (plain(), full());
    c.bench_function("prompt/plain", |b| {
        b.iter(|| system_prompt(black_box(&plain)));
    });
    c.bench_function("prompt/full", |b| {
        b.iter(|| system_prompt(black_box(&full)));
    });
}

criterion_group!(benches, render);
criterion_main!(benches);
