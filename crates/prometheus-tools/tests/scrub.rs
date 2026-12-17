//! A shell started by the `bash` tool does not inherit the variables the harness scrubs. This is
//! its own test binary: the names are installed once for the whole process, and a variable gone
//! from every `bash` call in it would show in other tests' results.

use prometheus_agent::{Context, Tool};
use prometheus_policy::{Mode, Policy};
use prometheus_tools::Bash;
use serde_json::json;

#[test]
fn a_command_the_model_runs_does_not_see_the_scrubbed_variables() {
    // A variable every environment this test runs in has; the harness's real list is its
    // providers' key variables, installed by the controller.
    let Some(home) = std::env::var_os("HOME").filter(|home| !home.is_empty()) else {
        return;
    };
    assert!(prometheus_policy::scrub::install(vec!["HOME".to_owned()]));
    assert_eq!(prometheus_policy::scrub::names(), ["HOME"]);

    let dir = tempfile::tempdir().expect("temporary directory");
    let policy = Policy::new(Mode::WorkspaceWrite, dir.path(), false).expect("policy");
    let context = Context::new(policy, dir.path().join(".output"));
    let bash = Bash::new(None);
    let run = |command: &str| {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("runtime")
            .block_on(bash.run(json!({"command": command}), &context))
    };

    // The variable is gone from the shell's environment, and from what it starts.
    let shown = run("printenv HOME; env | grep -c '^HOME=' ; echo done");
    assert!(
        !shown.content.contains(&home.to_string_lossy().into_owned()),
        "the shell still had HOME: {}",
        shown.content
    );
    // What the shell sets itself afterwards is its own.
    let own = run("export HOME=mine; printenv HOME");
    assert_eq!(own.content.trim(), "mine", "{}", own.content);
    // And other variables are as they were.
    assert_eq!(run("echo [$PAGER]").content.trim(), "[cat]");
}
