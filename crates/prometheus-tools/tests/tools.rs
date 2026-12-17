//! The built-in tools against a real workspace. `bash` runs unsandboxed here; the sandboxed path
//! is tested end to end in the `prometheus` crate.

use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use prometheus_agent::{Context, Outcome, Tool};
use prometheus_policy::{Mode, Policy};
use prometheus_tools::{Bash, Edit, Glob, Grep, NotebookEdit, Read, Write};
use serde_json::{Value, json};

struct Workspace {
    dir: tempfile::TempDir,
    context: Context,
}

fn workspace() -> Workspace {
    let dir = tempfile::tempdir().expect("temporary directory");
    let policy = Policy::new(Mode::WorkspaceWrite, dir.path(), false).expect("policy");
    let context = Context::new(policy, dir.path().join(".output"));
    Workspace { dir, context }
}

impl Workspace {
    fn file(&self, path: &str, content: &str) {
        let path = self.dir.path().join(path);
        std::fs::create_dir_all(path.parent().expect("parent")).expect("create directories");
        std::fs::write(path, content).expect("write file");
    }

    fn content(&self, path: &str) -> String {
        std::fs::read_to_string(self.dir.path().join(path)).expect("read file")
    }

    fn path(&self) -> &Path {
        self.dir.path()
    }

    fn run(&self, tool: &dyn Tool, input: Value) -> Outcome {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("runtime")
            .block_on(tool.run(input, &self.context))
    }
}

fn ok(outcome: Outcome) -> String {
    assert!(!outcome.is_error, "unexpected error: {}", outcome.content);
    outcome.content
}

fn error(outcome: Outcome) -> String {
    assert!(
        outcome.is_error,
        "expected an error, got: {}",
        outcome.content
    );
    outcome.content
}

#[test]
fn edits_need_a_fresh_read() {
    let ws = workspace();
    ws.file("src/lib.rs", "pub fn answer() -> u32 {\n    41\n}\n");
    let edit = json!({"path": "src/lib.rs", "old_string": "41", "new_string": "42"});

    assert!(ok(ws.run(&Read, json!({"path": "src/lib.rs"}))).contains("2\t    41"));
    // A change inside the text the edit replaces: the words it was written against are gone.
    ws.file("src/lib.rs", "pub fn answer() -> u32 {\n    40\n}\n");
    assert!(error(ws.run(&Edit, edit)).contains("changed since you last read it"));

    ok(ws.run(&Read, json!({"path": "src/lib.rs"})));
    let edit = json!({"path": "src/lib.rs", "old_string": "40", "new_string": "42"});
    assert!(ok(ws.run(&Edit, edit)).contains("replaced 1 occurrence at line 2"));
    assert_eq!(
        ws.content("src/lib.rs"),
        "pub fn answer() -> u32 {\n    42\n}\n"
    );

    // The edit's own write does not make the file stale.
    let again = json!({"path": "src/lib.rs", "old_string": "42", "new_string": "43"});
    ok(ws.run(&Edit, again));
}

#[test]
fn an_edit_half_stale_still_applies_when_the_part_it_touches_is_untouched() {
    let ws = workspace();
    ws.file(
        "src/lib.rs",
        "pub fn answer() -> u32 {\n    41\n}\n\npub fn other() -> u32 {\n    7\n}\n",
    );
    ok(ws.run(&Read, json!({"path": "src/lib.rs"})));
    // A formatter or another agent changed the second function only.
    ws.file(
        "src/lib.rs",
        "pub fn answer() -> u32 {\n    41\n}\n\npub fn other() -> u32 {\n    8\n}\n",
    );
    let edit = json!({"path": "src/lib.rs", "old_string": "    41\n", "new_string": "    42\n"});
    assert!(
        ok(ws.run(&Edit, edit)).contains("replaced 1 occurrence"),
        "the text the edit changes is exactly what was read"
    );
    assert_eq!(
        ws.content("src/lib.rs"),
        "pub fn answer() -> u32 {\n    42\n}\n\npub fn other() -> u32 {\n    8\n}\n",
        "the change underneath is kept"
    );
}

#[test]
fn an_edit_whose_match_was_made_twice_underneath_is_refused() {
    let ws = workspace();
    ws.file("notes.md", "keep\nvalue\nkeep\n");
    ok(ws.run(&Read, json!({"path": "notes.md"})));
    // A second copy appeared: the same text, but one edit would now have two meanings.
    ws.file("notes.md", "keep\nvalue\nkeep\nvalue\n");
    let edit = json!({"path": "notes.md", "old_string": "value", "new_string": "other"});
    assert!(error(ws.run(&Edit, edit)).contains("changed since you last read it"));
}

#[test]
fn an_edit_a_formatter_already_made_is_refused() {
    let ws = workspace();
    ws.file("notes.md", "let  x = 1;\n");
    ok(ws.run(&Read, json!({"path": "notes.md"})));
    // The formatter produced the edit's own new text, so the edit has nothing left to do.
    ws.file("notes.md", "let  x = 1;\nlet x = 1;\n");
    let edit = json!({"path": "notes.md", "old_string": "let  x", "new_string": "let x"});
    assert!(error(ws.run(&Edit, edit)).contains("changed since you last read it"));
}

#[test]
fn a_write_over_a_file_that_changed_underneath_is_refused() {
    let ws = workspace();
    ws.file("notes.md", "one\n");
    ok(ws.run(&Read, json!({"path": "notes.md"})));
    ws.file("notes.md", "one\ntwo\n");
    let write = json!({"path": "notes.md", "content": "three\n"});
    assert!(error(ws.run(&Write, write)).contains("changed since you last read it"));
}

#[test]
fn write_creates_files_but_does_not_overwrite_unread_ones() {
    let ws = workspace();
    let created = ok(ws.run(
        &Write,
        json!({"path": "new/dir/a.txt", "content": "one\ntwo\n"}),
    ));
    assert!(
        created.starts_with("Created new/dir/a.txt (2 lines"),
        "{created}"
    );

    ws.file("existing.txt", "keep me\n");
    let refused = error(ws.run(&Write, json!({"path": "existing.txt", "content": "x"})));
    assert!(refused.contains("has not been read"), "{refused}");
    assert_eq!(ws.content("existing.txt"), "keep me\n");
}

#[test]
fn read_lists_directories_and_suggests_names() {
    let ws = workspace();
    ws.file("src/main.rs", "fn main() {}\n");
    ws.file("src/mainline.rs", "");

    let listing = ok(ws.run(&Read, json!({"path": "src"})));
    assert!(listing.contains("main.rs\nmainline.rs"), "{listing}");

    let missing = error(ws.run(&Read, json!({"path": "src/main.rsx"})));
    assert!(
        missing.contains("does not exist. Similar names in src: main.rs, mainline.rs"),
        "{missing}"
    );
}

#[test]
fn bash_reports_output_and_exit_codes() {
    let ws = workspace();
    let bash = Bash::new(None);

    assert_eq!(
        ok(ws.run(&bash, json!({"command": "echo out; echo err >&2"}))),
        "out\nerr"
    );
    let failed = error(ws.run(&bash, json!({"command": "echo nope; exit 3"})));
    assert_eq!(failed, "nope\n[exit code 3]");
    assert_eq!(
        ok(ws.run(&bash, json!({"command": "true"}))),
        "(no output; exit 0)"
    );

    let cwd = ok(ws.run(&bash, json!({"command": "pwd"})));
    assert_eq!(
        Path::new(&cwd),
        ws.path().canonicalize().expect("canonical")
    );
}

#[test]
fn bash_timeouts_stop_the_whole_process_group() {
    let ws = workspace();
    let started = Instant::now();
    let script = "sleep 60 & echo $! > child.pid; echo started; sleep 60";

    let timed_out = error(ws.run(&Bash::new(None), json!({"command": script, "timeout": 1})));

    assert!(
        timed_out.starts_with("started\n[Timed out after 1 s"),
        "{timed_out}"
    );
    assert!(
        started.elapsed() < Duration::from_secs(5),
        "{:?}",
        started.elapsed()
    );
    let pid = ws.content("child.pid").trim().to_owned();
    std::thread::sleep(Duration::from_millis(100));
    assert!(
        !Path::new(&format!("/proc/{pid}")).exists(),
        "the background process {pid} survived"
    );
}

#[test]
fn bash_cancel_stops_the_whole_group_without_a_grace_wait() {
    let ws = workspace();
    let started = Instant::now();
    let cancel = tokio_util::sync::CancellationToken::new();
    let bash = Arc::new(Bash::new(None));
    let context = Arc::new(Context {
        cancel: cancel.clone(),
        ..ws.context.clone()
    });
    let script = "sleep 60 & echo $! > child.pid; echo started; sleep 60; wait";
    let pid_path = ws.path().join("child.pid");
    let (bash_for_thread, context_for_thread) = (Arc::clone(&bash), Arc::clone(&context));
    let handle = std::thread::spawn(move || {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("runtime");
        runtime.block_on(async {
            let run = bash_for_thread.run(
                json!({"command": script, "timeout": 5}),
                &context_for_thread,
            );
            tokio::pin!(run);
            tokio::select! {
                outcome = &mut run => outcome,
                () = async {
                    while !pid_path.exists() {
                        tokio::time::sleep(Duration::from_millis(10)).await;
                    }
                    cancel.cancel();
                } => run.await,
            }
        })
    });
    let outcome = handle.join().expect("the shell task");
    let outcome_text = error(outcome);
    // The shell's stdout is closed after the group is killed, so the capture can be empty.
    assert_eq!(
        outcome_text, "Cancelled by the user; the command was stopped.",
        "{outcome_text}"
    );
    assert!(
        started.elapsed() < Duration::from_secs(2),
        "cancellation waited for the TERM grace: {:?}",
        started.elapsed()
    );
    let pid = ws.content("child.pid").trim().to_owned();
    std::thread::sleep(Duration::from_millis(100));
    assert!(
        !Path::new(&format!("/proc/{pid}")).exists(),
        "the background process {pid} survived"
    );
}

#[test]
fn bash_returns_while_a_background_process_holds_the_output() {
    let ws = workspace();
    let started = Instant::now();
    let script = "sleep 60 & echo $! > child.pid; echo done";

    assert_eq!(
        ok(ws.run(&Bash::new(None), json!({"command": script}))),
        "done"
    );

    assert!(
        started.elapsed() < Duration::from_secs(5),
        "{:?}",
        started.elapsed()
    );
    let pid = ws.content("child.pid").trim().to_owned();
    std::thread::sleep(Duration::from_millis(100));
    assert!(!Path::new(&format!("/proc/{pid}")).exists());
}

#[test]
fn grep_respects_gitignore_and_reports_in_each_mode() {
    let ws = workspace();
    ws.file(".gitignore", "target/\n");
    ws.file("src/a.rs", "fn alpha() {}\nfn beta() {}\n");
    ws.file("src/b.rs", "// alpha\n");
    ws.file("notes.md", "alpha\n");
    ws.file("target/out.rs", "fn alpha() {}\n");

    let content = ok(ws.run(&Grep, json!({"pattern": "alpha"})));
    assert_eq!(
        content,
        "notes.md:1:alpha\nsrc/a.rs:1:fn alpha() {}\nsrc/b.rs:1:// alpha"
    );

    let files = ok(ws.run(
        &Grep,
        json!({"pattern": "alpha", "glob": "*.rs", "mode": "files"}),
    ));
    assert_eq!(files, "src/a.rs\nsrc/b.rs");

    let count = ok(ws.run(&Grep, json!({"pattern": "fn ", "mode": "count"})));
    assert_eq!(count, "src/a.rs: 2");

    let invalid = error(ws.run(&Grep, json!({"pattern": "fn ("})));
    assert!(invalid.starts_with("Invalid regex `fn (`"), "{invalid}");

    let none = ok(ws.run(&Grep, json!({"pattern": "gamma"})));
    assert!(none.starts_with("No matches"), "{none}");
}

#[test]
fn glob_matches_names_at_any_depth_or_paths_with_a_slash() {
    let ws = workspace();
    ws.file("a.rs", "");
    ws.file("src/b.rs", "");
    ws.file("src/deep/c.rs", "");
    ws.file("src/d.txt", "");

    assert_eq!(
        ok(ws.run(&Glob, json!({"pattern": "*.rs"}))),
        "a.rs\nsrc/b.rs\nsrc/deep/c.rs"
    );
    assert_eq!(
        ok(ws.run(&Glob, json!({"pattern": "src/*.rs"}))),
        "src/b.rs"
    );
    assert_eq!(
        ok(ws.run(&Glob, json!({"pattern": "src/**/*.rs"}))),
        "src/b.rs\nsrc/deep/c.rs"
    );
}

#[test]
fn unknown_arguments_are_rejected_with_the_field_name() {
    let ws = workspace();
    let message = error(ws.run(&Read, json!({"file": "a.rs"})));
    assert!(
        message.starts_with("Invalid arguments for `read`"),
        "{message}"
    );
    assert!(message.contains("file"), "{message}");
    // The word the model meant, from `read`'s own schema, so it is not left to guess.
    assert!(
        message.contains("Perhaps this name is meant: path."),
        "{message}"
    );
}

#[test]
fn read_returns_an_image_with_its_size_and_refuses_one_over_the_limit() {
    let ws = workspace();
    let mut png = b"\x89PNG\r\n\x1a\n\0\0\0\x0dIHDR".to_vec();
    png.extend(320_u32.to_be_bytes());
    png.extend(180_u32.to_be_bytes());
    png.extend([8, 6, 0, 0, 0]);
    std::fs::write(ws.path().join("shot.png"), &png).expect("write image");

    let outcome = ws.run(&Read, json!({"path": "shot.png"}));
    assert!(!outcome.is_error, "{}", outcome.content);
    assert_eq!(
        outcome.content,
        "shot.png is an image (image/png, 320×180 · 29 B); it follows these results."
    );
    assert!(matches!(
        outcome.images.as_slice(),
        [prometheus_ai::ContentBlock::Image { media_type, .. }] if media_type == "image/png"
    ));

    png.resize(prometheus_ai::image::MAX_BYTES + 1, 0);
    std::fs::write(ws.path().join("huge.png"), &png).expect("write huge");
    let refused = error(ws.run(&Read, json!({"path": "huge.png"})));
    assert!(refused.contains("over the 3.6 MB limit"), "{refused}");
}

#[test]
fn background_jobs_keep_running_and_can_be_waited_for_and_stopped() {
    let ws = workspace();
    let bash = Bash::new(None);
    let job = bash.jobs().tool();
    let context = &ws.context;
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime")
        .block_on(async {
            let started = ok(bash
                .run(
                    json!({"command": "sleep 0.3; echo done", "background": true}),
                    context,
                )
                .await);
            assert!(started.starts_with("Started job 1."), "{started}");
            let listed = ok(job.run(json!({"action": "list"}), context).await);
            assert!(listed.starts_with("job 1 running"), "{listed}");
            assert!(listed.contains("no output yet"), "{listed}");

            let waited = ok(job
                .run(json!({"action": "wait", "id": 1, "timeout": 10}), context)
                .await);
            assert!(waited.starts_with("Job 1 exited 0"), "{waited}");
            assert!(waited.ends_with("done"), "{waited}");

            ok(bash
                .run(json!({"command": "sleep 100", "background": true}), context)
                .await);
            let stopped = ok(job.run(json!({"action": "stop", "id": 2}), context).await);
            assert!(stopped.starts_with("Stopped job 2."), "{stopped}");
            let listed = ok(job.run(json!({"action": "list"}), context).await);
            assert!(listed.contains("job 2 stopped"), "{listed}");
            let missing = error(job.run(json!({"action": "output", "id": 9}), context).await);
            assert!(missing.contains("no job 9"), "{missing}");
            assert_eq!(bash.jobs().list().len(), 2);
        });
}

/// Runs `bash` with `background: true` for `command` on a fresh runtime and hands back how long
/// the start took, with the workspace and the shell for what the test checks next.
fn start_in_background(ws: &Workspace, command: &str) -> (Bash, String, std::time::Duration) {
    let bash = Bash::new(None);
    let begun = std::time::Instant::now();
    let started = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime")
        .block_on(async {
            ok(bash
                .run(json!({"command": command, "background": true}), &ws.context)
                .await)
        });
    (bash, started, begun.elapsed())
}

#[test]
fn a_background_start_returns_only_after_the_child_ran_its_first_command() {
    let ws = workspace();
    // The first thing it does is leave a mark and print; a start that returned before it ran
    // would let the next call of the same reply (an edit of a file it reads) go first.
    let (bash, started, took) = start_in_background(&ws, "touch ran; echo first; sleep 30");
    assert!(started.starts_with("Started job 1."), "{started}");
    assert!(ws.dir.path().join("ran").exists(), "the child had not run");
    let (info, text) = bash.jobs().output(1, 10).expect("job 1");
    assert_eq!(info.state, prometheus_tools::JobState::Running);
    assert!(text.contains("first"), "{text}");
    assert!(took < std::time::Duration::from_secs(5), "{took:?}");
}

#[test]
fn a_background_job_that_exits_at_once_is_still_reported_correctly() {
    let ws = workspace();
    let (bash, started, took) = start_in_background(&ws, "echo quick");
    assert!(started.starts_with("Started job 1."), "{started}");
    assert!(took < std::time::Duration::from_secs(5), "{took:?}");
    let (_, text) = bash.jobs().output(1, 10).expect("job 1");
    assert!(text.contains("quick"), "{text}");
}

#[test]
fn a_slow_starting_background_job_does_not_hold_the_start_beyond_the_settle() {
    let ws = workspace();
    // It prints nothing for ten seconds: the start waits for the settle and no longer.
    let (bash, started, took) = start_in_background(&ws, "sleep 10; echo late");
    assert!(started.starts_with("Started job 1."), "{started}");
    assert!(took < std::time::Duration::from_secs(2), "{took:?}");
    let (info, text) = bash.jobs().output(1, 10).expect("job 1");
    assert_eq!(info.state, prometheus_tools::JobState::Running);
    assert!(!text.contains("late"), "{text}");
}

#[test]
fn a_command_that_outlasts_the_default_timeout_moves_to_the_background_instead_of_dying() {
    let ws = workspace();
    let bash = Bash::new(None).with_default_timeout(Duration::from_millis(400));

    let moved = ok(ws.run(
        &bash,
        json!({"command": "echo started; sleep 2; echo finished"}),
    ));

    assert!(
        moved.contains("moved to the background as job"),
        "the model is told where the command went: {moved}"
    );
    assert!(moved.contains("still running"), "{moved}");
}

#[test]
fn a_timeout_the_model_chose_still_stops_the_command() {
    let ws = workspace();
    let bash = Bash::new(None).with_default_timeout(Duration::from_millis(100));

    let stopped = error(ws.run(&bash, json!({"command": "sleep 30", "timeout": 1})));

    assert!(stopped.contains("[Timed out after 1 s"), "{stopped}");
}

#[test]
fn read_refuses_a_pipe_instead_of_blocking_on_it() {
    let ws = workspace();
    let fifo = ws.dir.path().join("pipe");
    let made = std::process::Command::new("mkfifo")
        .arg(&fifo)
        .status()
        .expect("mkfifo runs");
    assert!(made.success());

    let started = Instant::now();
    let refused = error(ws.run(&Read, json!({"path": "pipe"})));

    assert!(refused.contains("not a regular file"), "{refused}");
    assert!(
        started.elapsed() < Duration::from_secs(2),
        "it did not wait for a writer"
    );
}

#[test]
fn grep_walks_past_a_pipe_in_the_workspace() {
    let ws = workspace();
    let fifo = ws.dir.path().join("pipe");
    let made = std::process::Command::new("mkfifo")
        .arg(&fifo)
        .status()
        .expect("mkfifo runs");
    assert!(made.success());
    std::fs::write(ws.dir.path().join("a.txt"), "needle\n").expect("write");

    let started = Instant::now();
    let found = ok(ws.run(&Grep, json!({"pattern": "needle"})));

    assert!(found.contains("a.txt"), "{found}");
    assert!(
        started.elapsed() < Duration::from_secs(5),
        "it did not open the pipe"
    );
}

#[test]
fn read_refuses_a_file_too_large_to_hold_instead_of_loading_it() {
    let ws = workspace();
    let big = std::fs::File::create(ws.dir.path().join("big.bin")).expect("create");
    big.set_len(200 * 1024 * 1024).expect("a sparse file");

    let refused = error(ws.run(&Read, json!({"path": "big.bin"})));

    assert!(refused.contains("too large to read"), "{refused}");
}

const NOTEBOOK: &str = concat!(
    "{\n \"cells\": [\n  {\n   \"cell_type\": \"code\",\n   \"execution_count\": 1,\n",
    "   \"id\": \"one00001\",\n   \"metadata\": {},\n",
    "   \"outputs\": [\n    {\n     \"name\": \"stdout\",\n     \"output_type\": \"stream\",\n",
    "     \"text\": [\n      \"2\\n\"\n     ]\n    }\n   ],\n",
    "   \"source\": [\n    \"print(1 + 1)\"\n   ]\n  }\n ],\n",
    " \"metadata\": {},\n \"nbformat\": 4,\n \"nbformat_minor\": 5\n}\n"
);

#[test]
fn a_notebook_is_read_as_cells_and_changed_through_notebook_edit() {
    let ws = workspace();
    ws.file("work.ipynb", NOTEBOOK);
    let change = json!({
        "path": "work.ipynb", "action": "replace", "cell": "one00001",
        "source": "print(2 + 2)", "why": "the sum"
    });

    assert!(error(ws.run(&NotebookEdit, change.clone())).contains("has not been read"));
    let shown = ok(ws.run(&Read, json!({"path": "work.ipynb"})));
    assert!(
        shown.contains("[cell 0 · code · id=one00001 · run 1]"),
        "{shown}"
    );
    assert!(
        shown.contains("print(1 + 1)") && shown.contains("[output · stdout]"),
        "{shown}"
    );

    // The raw JSON is not what `edit` is for.
    let raw = json!({"path": "work.ipynb", "old_string": "1 + 1", "new_string": "3", "why": "x"});
    assert!(error(ws.run(&Edit, raw)).contains("notebook_edit"));

    // A change made behind the tool's back is a stale read, as for any file.
    ws.file("work.ipynb", &NOTEBOOK.replace("1 + 1", "5"));
    assert!(
        error(ws.run(&NotebookEdit, change.clone())).contains("changed since you last read it")
    );
    ok(ws.run(&Read, json!({"path": "work.ipynb"})));

    let done = ok(ws.run(&NotebookEdit, change));
    assert!(done.contains("Replaced the source of cell 0"), "{done}");
    let written = ws.content("work.ipynb");
    assert!(written.contains("\"print(2 + 2)\""), "{written}");
    assert!(
        !written.contains("\"stdout\""),
        "the stale output is gone: {written}"
    );
    assert!(written.ends_with("}\n"));
    // Written back after the edit, so a second edit needs no new read.
    let more = json!({"path": "work.ipynb", "action": "insert", "cell": "0", "source": "# done", "cell_type": "markdown", "why": "note"});
    assert!(ok(ws.run(&NotebookEdit, more)).contains("2 cells now"));
    let other = json!({"path": "src.rs", "action": "delete", "cell": "0", "why": "x"});
    ws.file("src.rs", "fn main() {}\n");
    assert!(error(ws.run(&NotebookEdit, other)).contains("not a notebook"));
}

#[test]
fn read_says_the_byte_count_and_whether_the_file_ends_with_a_newline() {
    let ws = workspace();
    ws.file("with.txt", "one\ntwo\n");
    ws.file("without.txt", "one\ntwo");
    ws.file("empty.txt", "");
    let with = ok(ws.run(&Read, json!({"path": "with.txt"})));
    assert!(
        with.ends_with("2\ttwo\n[8 bytes, ends with a newline.]"),
        "{with:?}"
    );
    let without = ok(ws.run(&Read, json!({"path": "without.txt"})));
    assert!(
        without.ends_with("2\ttwo\n[7 bytes, no newline at the end.]"),
        "{without:?}"
    );
    // A page of a longer file keeps the paging note and still gives the whole file's size.
    let page = ok(ws.run(&Read, json!({"path": "with.txt", "limit": 1})));
    assert!(
        page.ends_with("[Showing lines 1\u{2013}1 of 2. Continue with offset=2.]\n[8 bytes, ends with a newline.]"),
        "{page:?}"
    );
    assert_eq!(
        ok(ws.run(&Read, json!({"path": "empty.txt"}))),
        "(empty file)"
    );
    // `write` reports what it wrote, so a retyped copy can be compared with the source.
    let wrote = ok(ws.run(
        &Write,
        json!({"path": "copy.txt", "content": "one\ntwo\n", "why": "x"}),
    ));
    assert!(wrote.contains("8 bytes"), "{wrote}");
}

#[test]
fn set_outputs_refreshes_a_code_cell_and_leaves_markdown_and_metadata_alone() {
    let ws = workspace();
    ws.file("work.ipynb", NOTEBOOK);
    ok(ws.run(&Read, json!({"path": "work.ipynb"})));
    let md = json!({
        "path": "work.ipynb", "action": "insert", "source": "# note",
        "cell_type": "markdown", "why": "x"
    });
    ok(ws.run(&NotebookEdit, md));
    let before = ws.content("work.ipynb");
    let refused = error(ws.run(
        &NotebookEdit,
        json!({"path": "work.ipynb", "action": "set_outputs", "cell": "0",
               "outputs": [{"text": "x"}], "execution_count": 1, "why": "x"}),
    ));
    assert!(refused.contains("not a code cell"), "{refused}");
    assert_eq!(
        ws.content("work.ipynb"),
        before,
        "a refusal changes nothing"
    );

    let done = ok(ws.run(
        &NotebookEdit,
        json!({"path": "work.ipynb", "action": "set_outputs", "cell": "1",
               "outputs": [{"text": "4\n"}], "execution_count": 2, "why": "refresh"}),
    ));
    assert!(done.contains("Set the outputs of cell 1"), "{done}");
    let after = ws.content("work.ipynb");
    assert!(
        after.contains("\"execution_count\": 2") && after.contains("\"4\\n\""),
        "{after}"
    );
    // The diff is that cell's outputs and count: the markdown cell and the metadata are the
    // same bytes, and the markdown cell gained no keys.
    let (head, _) = before
        .split_once("\"cell_type\": \"code\"")
        .expect("the code cell");
    assert!(after.starts_with(head), "{after}");
    assert!(after.ends_with(" \"metadata\": {},\n \"nbformat\": 4,\n \"nbformat_minor\": 5\n}\n"));
    assert_eq!(after.matches("\"outputs\"").count(), 1, "{after}");
}

#[test]
fn the_interfaces_search_returns_lines_with_smart_case_and_a_limit() {
    let ws = workspace();
    ws.file("src/a.rs", "fn Alpha() {}\nfn beta() {}\n");
    ws.file("src/b.rs", "// alpha mentioned\n");
    ws.file(
        "src/c.rs",
        "alpha\nalpha\nalpha\nalpha\nalpha\nalpha\nalpha\n",
    );

    let lower = prometheus_tools::search_hits(ws.path(), "alpha", 100).expect("a search");
    let found: Vec<(String, usize)> = lower
        .iter()
        .map(|hit| (hit.path.clone(), hit.line))
        .collect();
    assert!(
        found.contains(&("src/a.rs".to_owned(), 1)),
        "a lowercase pattern ignores case: {found:?}"
    );
    assert!(found.contains(&("src/b.rs".to_owned(), 1)));
    assert_eq!(
        found.iter().filter(|(path, _)| path == "src/c.rs").count(),
        5,
        "a file that says it everywhere gives a few lines, not the list"
    );
    assert_eq!(lower[0].text, "fn Alpha() {}");

    let capital = prometheus_tools::search_hits(ws.path(), "Alpha", 100).expect("a search");
    assert_eq!(capital.len(), 1, "a capital makes it exact: {capital:?}");
    assert_eq!(
        prometheus_tools::search_hits(ws.path(), "alpha", 2)
            .expect("a search")
            .len(),
        2
    );
    prometheus_tools::search_hits(ws.path(), "(", 5).expect_err("not a regular expression");
}

#[test]
fn an_edit_of_an_unread_file_goes_ahead_when_its_text_is_there_exactly_once() {
    let ws = workspace();
    ws.file("src/lib.rs", "pub fn answer() -> u32 {\n    41\n}\n");
    let edit =
        json!({"path": "src/lib.rs", "old_string": "    41", "new_string": "    42", "why": "x"});
    let done = ok(ws.run(&Edit, edit));
    assert!(done.contains("replaced 1 occurrence at line 2"), "{done}");
    assert_eq!(
        ws.content("src/lib.rs"),
        "pub fn answer() -> u32 {\n    42\n}\n"
    );

    // What it proved is its own text, not the file: a write over it still needs a read.
    let write = json!({"path": "src/lib.rs", "content": "x", "why": "x"});
    assert!(error(ws.run(&Write, write)).contains("has not been read"));
}

#[test]
fn an_edit_of_an_unread_file_still_needs_a_read_when_its_text_is_not_one_exact_place() {
    let ws = workspace();
    ws.file("a.txt", "one\ntwo\none\n");
    let ambiguous = json!({"path": "a.txt", "old_string": "one", "new_string": "1", "why": "x"});
    let refused = error(ws.run(&Edit, ambiguous));
    assert!(
        refused.contains("has not been read") && refused.contains("occurs 2 times"),
        "{refused}"
    );

    let all = json!({"path": "a.txt", "old_string": "one", "new_string": "1", "replace_all": true, "why": "x"});
    assert!(error(ws.run(&Edit, all)).contains("replace_all needs a read"));

    // Curly quotes, trailing spaces and CRLF are matched leniently for a file that was read only.
    ws.file("b.txt", "say “hi”\n");
    let loose = json!({"path": "b.txt", "old_string": "say \"hi\"", "new_string": "x", "why": "x"});
    assert!(error(ws.run(&Edit, loose.clone())).contains("not in it exactly as written"));
    ok(ws.run(&Read, json!({"path": "b.txt"})));
    assert!(ok(ws.run(&Edit, loose)).contains("ignored"));
    assert_eq!(
        ws.content("a.txt"),
        "one\ntwo\none\n",
        "nothing was changed by the refusals"
    );
}
