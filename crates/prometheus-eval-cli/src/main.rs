//! Standalone evaluation CLI: run, validate, fingerprint, report and offline pilot.

mod condition;
mod experiment;
mod json;
mod model;
mod pilot;
mod record;
mod runner;
mod stats;
mod suite;
mod trajectory;
mod validate;

use std::ffi::OsString;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::{SystemTime, UNIX_EPOCH};

use clap::{Args, Parser, Subcommand};
use prometheus_ai::Model;
use prometheus_sandbox::{Enforcement, Policy as SandboxPolicy};

use crate::condition::Condition;
use crate::experiment::{RunRequest, run_single, summarize, summary_markdown};
use crate::model::ModelSpec;
use crate::record::{ExperimentConfig, ModelRecord, RunRecord, SelectionRecord, TaskRecord};
use crate::suite::{fingerprint, load_suite, suite_version};
use crate::validate::validate_suite;

pub const SANDBOX_FAILED: u8 = 125;
const EXEC_FAILED: u8 = 126;

#[derive(Parser)]
#[command(
    name = "prometheus-eval",
    version,
    about = "Standalone evaluation and autonomy benchmarking harness"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
#[expect(
    clippy::large_enum_variant,
    reason = "subcommand argument structs stay inline for clap"
)]
enum Command {
    /// Run a suite under one or more conditions.
    Run(RunArgs),
    /// Validate every task: start fails, decoys fail, reference passes.
    Validate(ValidateArgs),
    /// Print the suite version and content fingerprint.
    Fingerprint(FingerprintArgs),
    /// Recompute a summary from a saved experiment directory.
    Report(ReportArgs),
    /// Run the deterministic offline scripted-model pilot.
    PilotOffline(PilotArgs),
    /// Hidden entry point used by the sandboxed bash tool.
    #[command(hide = true)]
    SandboxExec,
}

#[derive(Args)]
struct RunArgs {
    /// Suite directory (default evals/bench).
    #[arg(long, default_value = "evals/bench")]
    suite: PathBuf,
    /// Model as provider/id (openai, responses, anthropic, gemini).
    #[arg(short, long)]
    model: Option<String>,
    /// Override the provider base URL (needed for local OpenAI-compatible servers).
    #[arg(long)]
    base_url: Option<String>,
    /// Condition kind to run; repeat or comma-separate (default baseline).
    #[arg(long = "condition", value_delimiter = ',')]
    conditions: Vec<String>,
    /// Runs per task per condition.
    #[arg(long, default_value_t = 3)]
    runs: u32,
    /// Only tasks whose name contains TEXT.
    #[arg(long)]
    filter: Option<String>,
    /// Output experiment directory.
    #[arg(long)]
    output: Option<PathBuf>,
    /// Deterministic seed for condition ordering and bootstrap estimates.
    #[arg(long, default_value_t = 0xC0FFEE)]
    seed: u64,
    /// Maximum output tokens per reply.
    #[arg(long)]
    max_tokens: Option<u32>,
    /// Compact the conversation at this many tokens.
    #[arg(long)]
    compact_at: Option<u64>,
    /// Override each task's agent timeout.
    #[arg(long)]
    timeout: Option<u64>,
    /// Permission mode: read-only, workspace-write or unrestricted.
    #[arg(long, default_value = "workspace-write")]
    permissions: String,
    /// Allow the sandboxed shell to use the network.
    #[arg(long)]
    allow_network: bool,
    /// Do not use the Landlock/seccomp shell sandbox.
    #[arg(long)]
    no_sandbox: bool,
    /// Layer override, repeatable: --layer guardrails=off.
    #[arg(long = "layer")]
    layers: Vec<String>,
    /// Grade used by adaptive conditions.
    #[arg(long, default_value = "D")]
    tips_grade: String,
    /// Comma-separated weak skills for adaptive guidance.
    #[arg(long, value_delimiter = ',')]
    weak_skills: Vec<String>,
    /// A selection JSON (from --write-selection) used to choose adaptive guidance.
    #[arg(long)]
    selection_record: Option<PathBuf>,
    /// Fixed guidance text for fixed-tips or custom-tips.
    #[arg(long)]
    guidance_text: Option<String>,
    /// Write a selection record from the baseline condition to this path.
    #[arg(long)]
    write_selection: Option<PathBuf>,
}

#[derive(Args)]
struct ValidateArgs {
    #[arg(long, default_value = "evals/bench")]
    suite: PathBuf,
    /// Do not require solution.sh and decoys (for small check-only suites).
    #[arg(long)]
    allow_missing_reference: bool,
}

#[derive(Args)]
struct FingerprintArgs {
    #[arg(long, default_value = "evals/bench")]
    suite: PathBuf,
}

#[derive(Args)]
struct ReportArgs {
    /// Experiment directory containing experiment.json and runs.jsonl.
    dir: PathBuf,
    /// Also write summary.md and summary.json here (defaults to the experiment directory).
    #[arg(long)]
    output: Option<PathBuf>,
}

#[derive(Args)]
struct PilotArgs {
    #[arg(long, default_value = "experiments/offline-pilot")]
    output: PathBuf,
    #[arg(long, default_value_t = 2)]
    runs: u32,
}

struct SandboxExecArgs {
    read: Vec<PathBuf>,
    write: Vec<PathBuf>,
    socket: Vec<PathBuf>,
    deny_network: bool,
    report: bool,
    check: bool,
    command: Vec<OsString>,
}

fn quick_sandbox_exec(args: impl IntoIterator<Item = OsString>) -> Option<SandboxExecArgs> {
    let mut args = args.into_iter();
    if args.next()? != "sandbox-exec" {
        return None;
    }
    let mut parsed = SandboxExecArgs {
        read: Vec::new(),
        write: Vec::new(),
        socket: Vec::new(),
        deny_network: false,
        report: false,
        check: false,
        command: Vec::new(),
    };
    while let Some(arg) = args.next() {
        match arg.to_str()? {
            "--read" => parsed.read.push(args.next()?.into()),
            "--write" => parsed.write.push(args.next()?.into()),
            "--socket" => parsed.socket.push(args.next()?.into()),
            "--deny-network" => parsed.deny_network = true,
            "--report" => parsed.report = true,
            "--check" => parsed.check = true,
            "--" => {
                parsed.command = args.collect();
                return (parsed.check || !parsed.command.is_empty()).then_some(parsed);
            }
            _ => return None,
        }
    }
    None
}

fn sandbox_exec(args: &SandboxExecArgs) -> ExitCode {
    let policy = SandboxPolicy {
        read: if args.read.is_empty() {
            vec![PathBuf::from("/")]
        } else {
            args.read.clone()
        },
        write: args.write.clone(),
        deny_network: args.deny_network,
        sockets: args.socket.clone(),
    };
    let report = match prometheus_sandbox::restrict_current_thread(&policy) {
        Ok(report) => report,
        Err(error) => {
            eprintln!("prometheus-eval: cannot apply the sandbox policy: {error}");
            return ExitCode::from(SANDBOX_FAILED);
        }
    };
    if args.report {
        eprintln!("prometheus-eval: sandbox {report}");
    }
    if report.enforcement == Enforcement::None {
        eprintln!("prometheus-eval: refusing to run unsandboxed: Landlock is unavailable");
        return ExitCode::from(SANDBOX_FAILED);
    }
    if args.check {
        return ExitCode::SUCCESS;
    }
    let Some((program, arguments)) = args.command.split_first() else {
        eprintln!("prometheus-eval: sandbox-exec needs a command after `--`");
        return ExitCode::from(SANDBOX_FAILED);
    };
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt as _;
        let error = std::process::Command::new(program).args(arguments).exec();
        eprintln!(
            "prometheus-eval: cannot run {}: {error}",
            program.to_string_lossy()
        );
    }
    ExitCode::from(EXEC_FAILED)
}

#[must_use]
pub fn utc_now() -> String {
    let seconds = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |elapsed| elapsed.as_secs());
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
    let rem = seconds % 86_400;
    format!(
        "{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}Z",
        rem / 3_600,
        (rem % 3_600) / 60,
        rem % 60
    )
}

fn main() -> ExitCode {
    if let Some(args) = quick_sandbox_exec(std::env::args_os().skip(1)) {
        return sandbox_exec(&args);
    }
    let cli = Cli::parse();
    let runtime = match tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
    {
        Ok(runtime) => runtime,
        Err(error) => {
            eprintln!("prometheus-eval: cannot start the runtime: {error}");
            return ExitCode::from(2);
        }
    };
    let result = runtime.block_on(async {
        match cli.command {
            Command::Run(args) => run_command(args).await,
            Command::Validate(args) => validate_command(args).await,
            Command::Fingerprint(args) => fingerprint_command(&args),
            Command::Report(args) => report_command(&args),
            Command::PilotOffline(args) => pilot::run(&args.output, args.runs).await,
            Command::SandboxExec => Err("sandbox-exec is handled before clap".to_owned()),
        }
    });
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("prometheus-eval: {message}");
            ExitCode::from(2)
        }
    }
}

fn load_selection(path: &Path) -> Result<SelectionRecord, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|error| format!("cannot read {}: {error}", path.display()))?;
    serde_json::from_str(&text)
        .map_err(|error| format!("invalid selection record {}: {error}", path.display()))
}

#[expect(
    clippy::too_many_lines,
    reason = "one command assembles the experiment configuration and executes its trials in order"
)]
async fn run_command(args: RunArgs) -> Result<(), String> {
    let model_spec_text = args
        .model
        .clone()
        .ok_or_else(|| "--model provider/id is required".to_owned())?;
    let model_spec = ModelSpec::parse(&model_spec_text, args.base_url.as_deref())?;
    let model: std::sync::Arc<dyn Model> = model_spec.build()?;
    let model_record = ModelRecord {
        spec: model_spec.spec.clone(),
        provider: model_spec.provider.clone(),
        model: model_spec.model.clone(),
        base_url: model_spec.base_url.clone(),
        key_env: model_spec.key_env.clone(),
    };

    let tasks = load_suite(&args.suite, args.filter.as_deref())?;
    if tasks.is_empty() {
        return Err(format!("no tasks in {}", args.suite.display()));
    }
    let suite_name = args.suite.file_name().map_or_else(
        || "suite".to_owned(),
        |name| name.to_string_lossy().into_owned(),
    );
    let suite_fp = fingerprint(&args.suite)?;
    let suite_version = suite_version(&args.suite);

    let selection = args
        .selection_record
        .as_deref()
        .map(load_selection)
        .transpose()?;
    let weak_skills: Vec<String> = if let Some(selection) = &selection {
        selection.weak_skills.clone()
    } else {
        args.weak_skills.clone()
    };
    let selection_fp = selection
        .as_ref()
        .map(|record| record.suite_fingerprint.clone());

    let condition_kinds = if args.conditions.is_empty() {
        vec!["baseline".to_owned()]
    } else {
        args.conditions.clone()
    };
    let mut conditions = Vec::new();
    for kind in &condition_kinds {
        let condition = Condition::parse(
            kind,
            None,
            Some(&args.tips_grade),
            &weak_skills,
            args.guidance_text.as_deref(),
            selection_fp.as_deref(),
            Some(&suite_fp),
            &args.layers,
            &args.permissions,
            args.allow_network,
        )?;
        conditions.push(condition);
    }
    if conditions
        .iter()
        .any(|condition| condition.kind == "adaptive")
        && selection_fp.is_none()
        && weak_skills.is_empty()
    {
        return Err(
            "adaptive guidance needs --selection-record or --weak-skills; refusing to guess"
                .to_owned(),
        );
    }

    let output = args.output.unwrap_or_else(|| {
        PathBuf::from("experiments").join(format!(
            "{}-{}-{}",
            args.seed,
            model_spec.spec.replace('/', "_"),
            suite_name
        ))
    });
    std::fs::create_dir_all(&output)
        .map_err(|error| format!("cannot create {}: {error}", output.display()))?;
    let experiment_id = format!(
        "{}-{}-{}",
        suite_name,
        args.seed,
        utc_now().replace(':', "")
    );
    let task_records: Vec<TaskRecord> = tasks
        .iter()
        .map(|entry| TaskRecord::from_task(&entry.name, &entry.task))
        .collect();
    let config = ExperimentConfig {
        experiment_id: experiment_id.clone(),
        created_at: utc_now(),
        suite_name: suite_name.clone(),
        suite_version,
        suite_fingerprint: suite_fp.clone(),
        model: Some(model_record.clone()),
        conditions: conditions.clone(),
        runs_per_task: args.runs,
        seed: args.seed,
        task_filter: args.filter.clone(),
        timeout_override: args.timeout,
        max_tokens: args.max_tokens,
        compact_at: args.compact_at,
        shell_sandbox: !args.no_sandbox,
        instructions: "project".to_owned(),
        harness_version: env!("CARGO_PKG_VERSION").to_owned(),
        tasks: task_records,
    };
    write_json(&output.join("experiment.json"), &config)?;
    let mut runs_file = std::fs::File::create(output.join("runs.jsonl"))
        .map_err(|error| format!("cannot create runs.jsonl: {error}"))?;
    let mut runs: Vec<RunRecord> = Vec::new();
    let mut run_order = 0_u32;
    for entry in &tasks {
        for repeat in 1..=args.runs {
            let mut order: Vec<usize> = (0..conditions.len()).collect();
            shuffle(
                &mut order,
                args.seed ^ u64::from(repeat) ^ stable_hash(&entry.name),
            );
            for index in order {
                let condition = &conditions[index];
                let record = run_single(RunRequest {
                    experiment_dir: &output,
                    task: entry,
                    condition,
                    repeat,
                    run_order,
                    model: std::sync::Arc::clone(&model),
                    model_spec: &model_spec.spec,
                    model_record: Some(&model_record),
                    shell_sandbox: !args.no_sandbox,
                    timeout_override: args.timeout,
                    compact_at: args.compact_at,
                    max_tokens: args.max_tokens,
                })
                .await?;
                run_order = run_order.saturating_add(1);
                writeln!(
                    runs_file,
                    "{}",
                    serde_json::to_string(&record).unwrap_or_default()
                )
                .map_err(|error| format!("cannot write runs.jsonl: {error}"))?;
                runs.push(record);
            }
        }
    }
    let summary = summarize(&config, &runs);
    write_json(&output.join("summary.json"), &summary)?;
    std::fs::write(output.join("summary.md"), summary_markdown(&summary))
        .map_err(|error| format!("cannot write summary.md: {error}"))?;
    print!("{}", summary_markdown(&summary));
    if let Some(path) = &args.write_selection {
        let baseline = summary
            .conditions
            .iter()
            .find(|condition| condition.condition == "baseline")
            .or_else(|| summary.conditions.first())
            .ok_or_else(|| "no condition to build a selection record from".to_owned())?;
        experiment::write_selection_record(path, &config, baseline, &tasks)?;
    }
    println!("\nExperiment directory: {}", output.display());
    Ok(())
}

fn stable_hash(text: &str) -> u64 {
    let mut hasher = blake3::Hasher::new();
    hasher.update(text.as_bytes());
    let bytes = hasher.finalize();
    let array: [u8; 8] = bytes.as_bytes()[..8].try_into().unwrap_or([0; 8]);
    u64::from_le_bytes(array)
}

fn shuffle(values: &mut [usize], seed: u64) {
    let mut state = seed | 1;
    for index in (1..values.len()).rev() {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let swap = (state >> 33) as usize % (index + 1);
        values.swap(index, swap);
    }
}

fn write_json<T: serde::Serialize>(path: &Path, value: &T) -> Result<(), String> {
    let text = serde_json::to_string_pretty(value)
        .map_err(|error| format!("cannot serialize {}: {error}", path.display()))?;
    std::fs::write(path, text).map_err(|error| format!("cannot write {}: {error}", path.display()))
}

async fn validate_command(args: ValidateArgs) -> Result<(), String> {
    let reports = validate_suite(&args.suite, !args.allow_missing_reference).await?;
    for report in &reports {
        println!(
            "{:<28} start-fails={} solution={} decoys={} criteria={} fixtures={}",
            report.name,
            report.start_failed,
            report
                .solution
                .map_or_else(|| "-".to_owned(), |value| value.to_string()),
            report.decoys,
            report.criteria,
            report.event_fixtures
        );
    }
    println!("{} tasks validated", reports.len());
    Ok(())
}

fn fingerprint_command(args: &FingerprintArgs) -> Result<(), String> {
    println!(
        "{} {}",
        suite_version(&args.suite),
        fingerprint(&args.suite)?
    );
    Ok(())
}

fn report_command(args: &ReportArgs) -> Result<(), String> {
    let config_text = std::fs::read_to_string(args.dir.join("experiment.json"))
        .map_err(|error| format!("cannot read experiment.json: {error}"))?;
    let config: ExperimentConfig = serde_json::from_str(&config_text)
        .map_err(|error| format!("invalid experiment.json: {error}"))?;
    let runs_text = std::fs::read_to_string(args.dir.join("runs.jsonl"))
        .map_err(|error| format!("cannot read runs.jsonl: {error}"))?;
    let runs: Vec<RunRecord> = runs_text
        .lines()
        .filter(|line| !line.trim().is_empty())
        .map(serde_json::from_str)
        .collect::<Result<Vec<_>, _>>()
        .map_err(|error| format!("invalid runs.jsonl: {error}"))?;
    let summary = summarize(&config, &runs);
    let output = args.output.as_deref().unwrap_or(&args.dir);
    write_json(&output.join("summary.json"), &summary)?;
    std::fs::write(output.join("summary.md"), summary_markdown(&summary))
        .map_err(|error| format!("cannot write summary.md: {error}"))?;
    print!("{}", summary_markdown(&summary));
    Ok(())
}
