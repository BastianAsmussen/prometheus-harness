//! Headless agent runner for one task, one condition and one trial.

#![expect(
    clippy::too_many_lines,
    reason = "one headless run wires the agent, tools, sandbox and mind in order"
)]

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use prometheus_agent::{
    Agent, AgentType, Approver, Background, Config, Context, End, Event, ModelChoice, Spawn,
    Spawner, Subagents, TaskTool, Tool, Unattended, subagent_config,
};
use prometheus_ai::{Model, Usage};
use prometheus_mind::{Layers, Mind, Settings};
use prometheus_policy::{Mode, Policy};
use prometheus_tools::{Bash, Sandbox, Sockets};
use serde_json::{Value, json};

use crate::condition::Condition;
use crate::json::event_json;
use crate::json::report_json;

pub struct RunInput<'a> {
    pub workspace: &'a Path,
    pub run_dir: &'a Path,
    pub condition: &'a Condition,
    pub model: Arc<dyn Model>,
    pub model_spec: String,
    pub prompts: &'a [String],
    pub timeout_secs: u64,
    pub compact_at: Option<u64>,
    pub max_tokens: Option<u32>,
    pub shell_sandbox: bool,
}

pub struct RunArtifacts {
    pub seconds: f64,
    pub timed_out: bool,
    pub error: Option<String>,
    pub events: Vec<Value>,
    pub reports: Vec<Value>,
    pub usage: Usage,
}

/// A minimal background registry for subagents; it records ids and completion status.
#[derive(Default)]
struct EvalBackground {
    next: AtomicU32,
    ended: Mutex<Vec<(u32, bool)>>,
}

impl Background for EvalBackground {
    fn track(
        &self,
        _label: &str,
        _output: PathBuf,
        _stop: tokio_util::sync::CancellationToken,
        _writes: bool,
    ) -> u32 {
        self.next.fetch_add(1, Ordering::SeqCst) + 1
    }

    fn ended(&self, id: u32, ok: bool) {
        self.ended
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push((id, ok));
    }
}

struct EvalSpawner {
    model: Arc<dyn Model>,
    model_spec: String,
    config: Config,
    tools: Vec<Arc<dyn Tool>>,
    approver: Arc<dyn Approver>,
    background: Arc<dyn Background>,
}

impl Spawner for EvalSpawner {
    fn build(&self, spawn: &Spawn, context: Context) -> Result<(Agent, String), String> {
        let config = subagent_config(&self.config, &spawn.brief, self.model_spec.clone());
        let approver = if spawn.unattended {
            Arc::new(Unattended) as Arc<dyn Approver>
        } else {
            Arc::clone(&self.approver)
        };
        let agent = Agent::new(
            Arc::clone(&self.model),
            self.tools.clone(),
            approver,
            spawn.restrict(context),
            config,
        );
        Ok((agent, self.model_spec.clone()))
    }

    fn models(&self) -> Vec<ModelChoice> {
        Vec::new()
    }

    fn agent_types(&self) -> Vec<AgentType> {
        Vec::new()
    }

    fn background(&self) -> Option<Arc<dyn Background>> {
        Some(Arc::clone(&self.background))
    }
}

fn utc_date() -> String {
    let seconds = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |elapsed| elapsed.as_secs());
    // A tiny civil-date conversion (Howard Hinnant's algorithm) avoids a date dependency.
    let days = i64::try_from(seconds / 86_400).unwrap_or(0) + 719_468;
    let era = if days >= 0 { days } else { days - 146_096 } / 146_097;
    let doe = days - era * 146_097;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = mp + if mp < 10 { 3 } else { -9 };
    let y = y + i64::from(m <= 2);
    format!("{y:04}-{m:02}-{d:02}")
}

fn project_instructions(workspace: &Path) -> Option<(PathBuf, String)> {
    for name in ["AGENTS.md", "CLAUDE.md"] {
        let path = workspace.join(name);
        if path.is_file()
            && let Ok(text) = std::fs::read_to_string(&path)
        {
            return Some((path, text));
        }
    }
    None
}

fn sandbox_for(
    workspace: &Path,
    run_dir: &Path,
    deny_network: bool,
) -> Result<(Sandbox, PathBuf), String> {
    let exe = std::env::current_exe()
        .map_err(|error| format!("cannot find the evaluation binary: {error}"))?;
    let tmpdir = run_dir.join("tmp");
    std::fs::create_dir_all(&tmpdir)
        .map_err(|error| format!("cannot create {}: {error}", tmpdir.display()))?;
    let tmpdir = tmpdir
        .canonicalize()
        .map_err(|error| format!("cannot resolve sandbox tmpdir: {error}"))?;
    let output_dir = run_dir.join("outputs");
    std::fs::create_dir_all(&output_dir)
        .map_err(|error| format!("cannot create {}: {error}", output_dir.display()))?;
    let output_dir = output_dir
        .canonicalize()
        .map_err(|error| format!("cannot resolve output directory: {error}"))?;
    let workspace = workspace
        .canonicalize()
        .map_err(|error| format!("cannot resolve workspace: {error}"))?;
    let sandbox = Sandbox {
        exe,
        reads: Vec::new(),
        writes: vec![workspace, tmpdir.clone(), output_dir],
        tmpdir: Some(tmpdir.clone()),
        deny_network,
        sockets: Sockets::default(),
    };
    Ok((sandbox, tmpdir))
}

/// Run one task under one condition in `run_dir/workspace`.
///
/// # Errors
///
/// Returns a message only for a setup problem that prevents the run from starting.
pub async fn run_agent(input: RunInput<'_>) -> Result<RunArtifacts, String> {
    let workspace = input.workspace;
    let (sandbox, tmpdir) = if input.shell_sandbox {
        let (sandbox, tmp) = sandbox_for(workspace, input.run_dir, !input.condition.network)?;
        sandbox
            .probe()
            .map_err(|error| format!("sandbox unavailable: {error}"))?;
        (Some(sandbox), Some(tmp))
    } else {
        (None, None)
    };
    let mode = match input.condition.permissions.as_str() {
        "read-only" => Mode::ReadOnly,
        "unrestricted" => Mode::Unrestricted,
        _ => Mode::WorkspaceWrite,
    };
    let mut policy = Policy::new(mode, workspace, sandbox.is_some())
        .map_err(|error| format!("cannot create the permission policy: {error}"))?;
    let output_dir = input.run_dir.join("outputs");
    std::fs::create_dir_all(&output_dir)
        .map_err(|error| format!("cannot create {}: {error}", output_dir.display()))?;
    policy.allow_reads_under(&output_dir);
    if let Some(tmp) = tmpdir.as_ref() {
        policy.allow_writes_under(tmp);
    }
    let mut context = Context::new(policy, output_dir);
    context.guard =
        prometheus_agent::secrets::Guard::new(prometheus_agent::secrets::Settings::default());
    context.repetition_guard = true;

    let shell_sandboxed = sandbox.is_some();
    let bash = Bash::new(sandbox);
    let base_tools = prometheus_tools::core_tools(bash.clone());
    let approver: Arc<dyn Approver> = Arc::new(Unattended);
    let model_id = input
        .model_spec
        .split_once('/')
        .map_or_else(|| input.model_spec.clone(), |(_, id)| id.to_owned());
    let project = project_instructions(workspace);
    let environment = prometheus_agent::Environment {
        workspace: workspace.to_path_buf(),
        os: std::env::consts::OS.to_owned(),
        date: utc_date(),
        permissions: input.condition.permissions.clone(),
        shell: None,
        shell_writes: shell_sandboxed.then(|| {
            let mut paths = vec![workspace.to_path_buf()];
            if let Some(tmp) = tmpdir.as_ref() {
                paths.push(tmp.clone());
            }
            paths
        }),
        network: input.condition.network,
        model: Some(input.model_spec.clone()),
        instructions: project
            .as_ref()
            .map(|(path, _)| prometheus_agent::InstructionsFile {
                path: path.clone(),
                loaded: true,
            }),
        scratchpad: None,
    };
    let mut system = prometheus_agent::system_prompt(&environment);
    if let Some((path, text)) = &project {
        system.push(format!(
            "## Project instructions ({})\n{}",
            path.display(),
            text.trim_end()
        ));
    }
    let config = Config {
        model: model_id.clone(),
        system,
        max_tokens: input.max_tokens,
        tool_deadline: Duration::from_secs(600),
        compact_at: input.compact_at,
        report: None,
        style: None,
    };

    let layers: Layers = input.condition.layers.to_layers();
    let (mind, mut reports) = Mind::new(Settings {
        layers,
        approver: Arc::clone(&approver),
        locked: Arc::clone(&context.locked),
        shell_sandboxed,
        compact_at: input.compact_at,
        memory: None,
        packs: Vec::new(),
        spark: None,
        model: Some(input.model_spec.clone()),
        workspace: Some(workspace.display().to_string()),
        constraints: Vec::new(),
    });
    let mind = Arc::new(mind);
    mind.start();
    let report_store: Arc<Mutex<Vec<Value>>> = Arc::default();
    let store = Arc::clone(&report_store);
    let report_task = tokio::spawn(async move {
        while let Some(report) = reports.recv().await {
            store
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push(report_json(&report));
        }
    });

    let background: Arc<dyn Background> = Arc::new(EvalBackground::default());
    let spawner = Arc::new(EvalSpawner {
        model: Arc::clone(&input.model),
        model_spec: input.model_spec.clone(),
        config: config.clone(),
        tools: base_tools.clone(),
        approver: Arc::clone(&approver),
        background,
    });
    let mut tools = base_tools;
    if input.condition.layers.subagents {
        tools.push(Arc::new(TaskTool::new(spawner, Subagents::default())));
    }

    let mut agent = Agent::new(
        Arc::clone(&input.model),
        tools,
        approver,
        context.clone(),
        config,
    )
    .with_mind(Arc::clone(&mind) as Arc<dyn prometheus_agent::Mind>);
    if let Some(note) = &input.condition.tips_note {
        agent.set_tips(Some(note.clone()));
    }

    let mut events: Vec<Value> = Vec::new();
    let mut usage = Usage::default();
    let mut timed_out = false;
    let mut error = None;
    let started = Instant::now();
    let deadline = started + Duration::from_secs(input.timeout_secs);
    let cancel = context.cancel.clone();

    for prompt in input.prompts {
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            timed_out = true;
            break;
        }
        let mut callback = |event: Event| {
            let value = event_json(&event);
            events.push(value);
        };
        let result = tokio::time::timeout(remaining, agent.run(prompt, &mut callback)).await;
        match result {
            Err(_) => {
                timed_out = true;
                cancel.cancel();
                break;
            }
            Ok(Err(error_value)) => {
                error = Some(error_value.to_string());
                events.push(json!({"type": "error", "message": error_value.to_string()}));
                break;
            }
            Ok(Ok(outcome)) => {
                usage.input = usage.input.saturating_add(outcome.usage.input);
                usage.output = usage.output.saturating_add(outcome.usage.output);
                usage.cache_read = usage.cache_read.saturating_add(outcome.usage.cache_read);
                usage.cache_write = usage.cache_write.saturating_add(outcome.usage.cache_write);
                let end_name = match &outcome.end {
                    End::Done { .. } => "done".to_owned(),
                    End::Cancelled => "cancelled".to_owned(),
                    End::Refused => "refused".to_owned(),
                    End::Turns => "turns".to_owned(),
                    End::Budget => "budget".to_owned(),
                };
                events.push(json!({
                    "type": "done",
                    "end": end_name,
                    "turns": outcome.turns,
                    "usage": usage_json(outcome.usage),
                }));
                let clean = matches!(outcome.end, End::Done { .. });
                if !clean {
                    break;
                }
            }
        }
    }

    report_task.abort();
    let reports = std::mem::take(&mut *report_store.lock().unwrap_or_else(PoisonError::into_inner));
    let seconds = started.elapsed().as_secs_f64();
    Ok(RunArtifacts {
        seconds,
        timed_out,
        error,
        events,
        reports,
        usage,
    })
}

fn usage_json(usage: Usage) -> Value {
    json!({
        "input": usage.input,
        "output": usage.output,
        "cache_read": usage.cache_read,
        "cache_write": usage.cache_write,
    })
}

/// Write a run's raw events and mind reports to its directory.
///
/// # Errors
///
/// Returns the first write error.
pub fn write_events(run_dir: &Path, artifacts: &RunArtifacts) -> std::io::Result<()> {
    use std::io::Write as _;
    let mut file = std::fs::File::create(run_dir.join("events.jsonl"))?;
    for event in &artifacts.events {
        writeln!(file, "{}", serde_json::to_string(event).unwrap_or_default())?;
    }
    let mut mind = std::fs::File::create(run_dir.join("mind-reports.jsonl"))?;
    for report in &artifacts.reports {
        writeln!(
            mind,
            "{}",
            serde_json::to_string(report).unwrap_or_default()
        )?;
    }
    Ok(())
}
