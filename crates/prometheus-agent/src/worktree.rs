//! Git worktrees for subagents that work in isolation.
//!
//! A subagent started with `isolation: "worktree"` works in a checkout of its own, on a branch of
//! its own, so what it does cannot collide with what the main agent or another subagent is doing
//! in the same files. The checkout lives under the repository's git directory
//! (`.git/prometheus-worktrees/`), which keeps it out of the working tree and inside what the
//! shell sandbox lets a session write.
//!
//! Nothing is committed: a rule such as "do not commit" holds for a subagent too. When it ends,
//! a worktree it changed nothing in is removed; one it changed is kept, and its report says where
//! it is and how to take the changes.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

/// A subagent's checkout.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Worktree {
    /// Where it is.
    pub path: PathBuf,
    /// Its branch.
    pub branch: String,
    /// The repository it belongs to, for cleaning up.
    repo: PathBuf,
    /// The commit it was made from: a checkout whose branch has moved past it has work in it,
    /// whatever `git status` says.
    base: String,
}

/// Runs `git -C dir args`, and returns what it printed, or what it complained about.
/// Held while a worktree is added or removed.
///
/// Git reads the administrative directory of every worktree of a repository while it adds one,
/// and a neighbour's is half written for a moment (`failed to read .../commondir`), so two adds,
/// or an add and a removal, at the same time fail now and then. The units of a flow start
/// together, so they do. One lock for the process is enough: each of these takes a few tens of
/// milliseconds, and another process on the same repository is the operator's own git.
static ADMIN: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Runs `step` with [`ADMIN`] held.
fn exclusive<T>(step: impl FnOnce() -> T) -> T {
    let _held = ADMIN
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    step()
}

fn git(dir: &Path, args: &[&str]) -> Result<String, String> {
    let output = Command::new("git")
        .arg("-C")
        .arg(dir)
        .args(args)
        .output()
        .map_err(|error| format!("cannot run git: {error}"))?;
    if output.status.success() {
        Ok(String::from_utf8_lossy(&output.stdout)
            .trim_end()
            .to_owned())
    } else {
        Err(String::from_utf8_lossy(&output.stderr).trim().to_owned())
    }
}

/// Creates a checkout of the repository `workspace` is in, from its current commit, named after
/// `id`.
///
/// # Errors
///
/// Says why when `workspace` is not in a git repository, has no commit yet, or the checkout
/// cannot be made.
pub async fn create(workspace: &Path, id: &str) -> Result<Worktree, String> {
    let workspace = workspace.to_path_buf();
    let id = id.to_owned();
    tokio::task::spawn_blocking(move || create_blocking(&workspace, &id))
        .await
        .map_err(|error| format!("the git task failed: {error}"))?
}

/// [`create`], for a caller that is not inside a runtime, such as the start of a session.
///
/// # Errors
///
/// As for [`create`].
pub fn create_blocking(workspace: &Path, id: &str) -> Result<Worktree, String> {
    let common = git(
        workspace,
        &["rev-parse", "--path-format=absolute", "--git-common-dir"],
    )
    .map_err(|why| format!("a worktree needs a git repository here ({why})"))?;
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |now| now.as_millis() % 1_000_000);
    let name = format!("{id}-{stamp}");
    let path = PathBuf::from(common)
        .join("prometheus-worktrees")
        .join(&name);
    let branch = format!("prometheus/{name}");
    exclusive(|| {
        git(
            workspace,
            &[
                "worktree",
                "add",
                "-q",
                "-b",
                &branch,
                &path.to_string_lossy(),
                "HEAD",
            ],
        )
    })
    .map_err(|why| format!("cannot make the worktree: {why}"))?;
    let base = git(&path, &["rev-parse", "HEAD"])
        .map_err(|why| format!("cannot read the worktree's commit: {why}"))?;
    Ok(Worktree {
        path,
        branch,
        repo: workspace.to_path_buf(),
        base,
    })
}

/// Removes the checkout and its branch.
fn remove(tree: &Worktree) {
    exclusive(|| {
        git(
            &tree.repo,
            &[
                "worktree",
                "remove",
                "--force",
                &tree.path.to_string_lossy(),
            ],
        )
        .ok();
        git(&tree.repo, &["branch", "-D", &tree.branch]).ok();
    });
}

/// Throws away a checkout that was never used, such as when the subagent could not start.
pub async fn discard(tree: Worktree) {
    tokio::task::spawn_blocking(move || remove(&tree))
        .await
        .ok();
}

/// Ends a subagent's checkout, and says in words what became of it, for the end of its report:
/// removed when it is untouched, kept and described when it is not.
pub async fn finish(tree: Worktree) -> String {
    tokio::task::spawn_blocking(move || finish_blocking(&tree))
        .await
        .unwrap_or_else(|error| format!("[isolated: the git task failed: {error}]"))
}

fn finish_blocking(tree: &Worktree) -> String {
    let path = tree.path.display();
    let status = match git(&tree.path, &["status", "--porcelain"]) {
        Ok(status) => status,
        Err(why) => return format!("[isolated: cannot read the worktree at {path}: {why}]"),
    };
    // Commits the subagent made despite being told not to: a clean tree can hold work.
    let commits = git(
        &tree.path,
        &["rev-list", "--count", &format!("{}..HEAD", tree.base)],
    )
    .ok()
    .and_then(|count| count.parse::<usize>().ok())
    .unwrap_or(0);
    if status.is_empty() && commits == 0 {
        remove(tree);
        return "[isolated: the subagent changed nothing, so its worktree was removed]".to_owned();
    }
    let files = status.lines().count();
    let mut text = format!(
        "[isolated: the subagent worked in a git worktree at {path}, on branch {}.",
        tree.branch
    );
    if commits > 0 {
        let _ = write!(
            text,
            " It made {commits} commit{} there, kept on that branch; `git -C {path} log {}..HEAD` \
             shows {}.",
            if commits == 1 { "" } else { "s" },
            tree.base,
            if commits == 1 { "it" } else { "them" },
        );
    } else {
        text.push_str(" Nothing was committed.");
    }
    if files > 0 {
        let _ = write!(
            text,
            " {files} {} changed and not committed: see {} with `git -C {path} add -A` and \
             `git -C {path} diff --cached HEAD`; take {} with `git -C {path} diff --cached HEAD \
             | git apply` run in your workspace.",
            if files == 1 { "file" } else { "files" },
            if files == 1 { "it" } else { "them" },
            if files == 1 { "it" } else { "them" },
        );
    }
    let _ = write!(
        text,
        " None of it is in your workspace. `git worktree remove --force {path}` discards it.]"
    );
    text
}

impl Worktree {
    /// The commit this checkout was made from.
    #[must_use]
    pub fn base(&self) -> &str {
        &self.base
    }

    /// The repository it belongs to.
    #[must_use]
    pub fn repo(&self) -> &Path {
        &self.repo
    }
}

/// The identity a flow's own commits carry. They are scratch commits on branches of its own, made
/// by the harness and not by the model, so a rule such as "do not commit" is not about them.
const IDENTITY: [&str; 6] = [
    "-c",
    "user.name=Prometheus",
    "-c",
    "user.email=prometheus@localhost",
    "-c",
    "commit.gpgsign=false",
];

/// Runs `git -C dir args`, with `input` on its stdin, and returns what it printed exactly, or what
/// it complained about.
fn git_bytes(dir: &Path, args: &[&str], input: Option<&[u8]>) -> Result<Vec<u8>, String> {
    use std::io::Write as _;
    use std::process::Stdio;
    let mut child = Command::new("git")
        .arg("-C")
        .arg(dir)
        .args(args)
        .stdin(if input.is_some() {
            Stdio::piped()
        } else {
            Stdio::null()
        })
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|error| format!("cannot run git: {error}"))?;
    if let (Some(input), Some(mut stdin)) = (input, child.stdin.take()) {
        // A write that fails here shows up as git's own complaint below.
        stdin.write_all(input).ok();
    }
    let output = child
        .wait_with_output()
        .map_err(|error| format!("cannot run git: {error}"))?;
    if output.status.success() {
        Ok(output.stdout)
    } else {
        let said = String::from_utf8_lossy(&output.stderr).trim().to_owned();
        let said = if said.is_empty() {
            String::from_utf8_lossy(&output.stdout).trim().to_owned()
        } else {
            said
        };
        Err(said)
    }
}

/// The paths `dir` has changed since the commit `since`, relative to `dir`: tracked files that
/// differ from it (committed, staged or not) and new files that are not ignored. Sorted.
///
/// # Errors
///
/// Says why when git cannot answer.
pub fn changed_paths(dir: &Path, since: &str) -> Result<Vec<PathBuf>, String> {
    let tracked = git(dir, &["diff", "--name-only", "-z", since])?;
    let new = git(dir, &["ls-files", "--others", "--exclude-standard", "-z"])?;
    let mut paths: Vec<PathBuf> = tracked
        .split('\0')
        .chain(new.split('\0'))
        .filter(|path| !path.is_empty())
        .map(PathBuf::from)
        .collect();
    paths.sort();
    paths.dedup();
    Ok(paths)
}

/// The commit `dir` is at.
///
/// # Errors
///
/// Says why when git cannot answer.
pub fn head(dir: &Path) -> Result<String, String> {
    git(dir, &["rev-parse", "HEAD"])
}

/// Commits everything in `dir` (a scratch commit on the checkout's own branch), returning the new
/// commit, or `None` when there was nothing to commit.
///
/// Repository hooks are skipped: this is the
/// harness keeping its own books, not the operator's commit.
///
/// # Errors
///
/// Says why when git refuses.
pub fn commit_all(dir: &Path, message: &str) -> Result<Option<String>, String> {
    git(dir, &["add", "-A"])?;
    if git(dir, &["diff", "--cached", "--quiet"]).is_ok() && !merging(dir) {
        return Ok(None);
    }
    let args: Vec<&str> = IDENTITY
        .iter()
        .copied()
        .chain(["commit", "-q", "--no-verify", "-m", message])
        .collect();
    git(dir, &args)?;
    head(dir).map(Some)
}

/// Whether a merge is under way in `dir`, so that a commit concludes it.
fn merging(dir: &Path) -> bool {
    git(dir, &["rev-parse", "-q", "--verify", "MERGE_HEAD"]).is_ok()
}

/// How a merge ended.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Merged {
    /// It merged, or there was nothing to merge.
    Clean,
    /// It stopped on these files, which hold conflict markers in `dir`.
    Conflicted(Vec<PathBuf>),
}

/// Merges `branch` into the checkout at `dir`. The checkout must have no uncommitted changes.
///
/// # Errors
///
/// Says why when git fails for a reason other than a conflict.
pub fn merge(dir: &Path, branch: &str) -> Result<Merged, String> {
    let args: Vec<&str> = IDENTITY
        .iter()
        .copied()
        .chain(["merge", "--no-ff", "--no-edit", "-q", branch])
        .collect();
    match git(dir, &args) {
        Ok(_) => Ok(Merged::Clean),
        Err(why) => {
            let files = git(dir, &["diff", "--name-only", "--diff-filter=U"]).unwrap_or_default();
            let files: Vec<PathBuf> = files.lines().map(PathBuf::from).collect();
            if files.is_empty() {
                Err(why)
            } else {
                Ok(Merged::Conflicted(files))
            }
        }
    }
}

/// Gives up a merge that stopped on a conflict, leaving `dir` as it was before it.
pub fn abort_merge(dir: &Path) {
    git(dir, &["merge", "--abort"]).ok();
}

/// The files of `dir` that still hold conflict markers.
///
/// # Errors
///
/// Says why when git cannot search.
pub fn conflict_markers(dir: &Path) -> Result<Vec<PathBuf>, String> {
    // `git grep` exits 1 for no match, which is the good answer.
    match git(
        dir,
        &[
            "grep",
            "--untracked",
            "-lE",
            "^(<<<<<<<|>>>>>>>) ",
            "--",
            ".",
        ],
    ) {
        Ok(files) => Ok(files.lines().map(PathBuf::from).collect()),
        Err(why) if why.is_empty() => Ok(Vec::new()),
        Err(why) => Err(why),
    }
}

/// The patch from `from` to `to`, binary-safe, run in `dir`.
///
/// # Errors
///
/// Says why when git cannot produce it.
pub fn diff_patch(dir: &Path, from: &str, to: &str) -> Result<Vec<u8>, String> {
    git_bytes(dir, &["diff", "--binary", from, to], None)
}

/// A summary of what changed from `from` to `to`, as `git diff --stat` prints it.
///
/// # Errors
///
/// Says why when git cannot produce it.
pub fn diff_stat(dir: &Path, from: &str, to: &str) -> Result<String, String> {
    git(dir, &["diff", "--stat", from, to])
}

/// Whether `patch` would apply to the working tree of `dir`: no `--3way`, so nothing is touched.
///
/// # Errors
///
/// Says why it would not.
pub fn apply_check(dir: &Path, patch: &[u8]) -> Result<(), String> {
    git_bytes(dir, &["apply", "--check", "-"], Some(patch)).map(|_| ())
}

/// Applies `patch` to the working tree of `dir`. It does not stage anything and never leaves
/// conflict markers: it applies whole or not at all.
///
/// # Errors
///
/// Says why when it does not apply.
pub fn apply(dir: &Path, patch: &[u8]) -> Result<(), String> {
    git_bytes(dir, &["apply", "-"], Some(patch)).map(|_| ())
}

/// Removes the checkout's directory and keeps its branch, so the work stays reachable.
pub fn detach(tree: &Worktree) {
    exclusive(|| {
        git(
            &tree.repo,
            &[
                "worktree",
                "remove",
                "--force",
                &tree.path.to_string_lossy(),
            ],
        )
        .ok();
    });
}

/// Removes the checkout and its branch: for work that was merged, or that nobody wants.
pub fn remove_all(tree: &Worktree) {
    remove(tree);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A repository with one commit, in a temporary directory.
    pub(super) fn repository() -> tempfile::TempDir {
        let dir = tempfile::tempdir().expect("temporary directory");
        let run = |args: &[&str]| {
            git(
                dir.path(),
                &[
                    "-c",
                    "user.name=Test",
                    "-c",
                    "user.email=test@example.com",
                    "-c",
                    "commit.gpgsign=false",
                ]
                .iter()
                .chain(args)
                .copied()
                .collect::<Vec<_>>(),
            )
            .expect("git")
        };
        run(&["init", "-q", "-b", "main"]);
        std::fs::write(dir.path().join("a.txt"), "one\n").expect("write");
        run(&["add", "."]);
        run(&["commit", "-q", "-m", "seed"]);
        dir
    }

    #[test]
    fn worktrees_made_and_removed_at_the_same_time_in_one_repository_all_succeed() {
        // Git reads every worktree's admin directory while it adds one, so one being written by a
        // neighbour fails the add ("failed to read .../commondir"): units of a flow start together.
        let repo = repository();
        for round in 0..6 {
            let made: Vec<Result<Worktree, String>> = std::thread::scope(|scope| {
                // All spawned before any is joined, or they would not overlap.
                let mut handles = Vec::new();
                for unit in 0..8 {
                    let path = repo.path();
                    handles.push(
                        scope.spawn(move || create_blocking(path, &format!("r{round}u{unit}"))),
                    );
                }
                let mut made = Vec::new();
                for handle in handles {
                    made.push(handle.join().expect("thread"));
                }
                made
            });
            let errors: Vec<&String> = made.iter().filter_map(|made| made.as_ref().err()).collect();
            assert!(errors.is_empty(), "round {round}: {errors:?}");
            // Half of them go while the other half are still being made in the next round's
            // threads is not needed: removing together is the other racing step.
            std::thread::scope(|scope| {
                for tree in made.iter().flatten() {
                    scope.spawn(move || remove_all(tree));
                }
            });
            assert_eq!(
                git(repo.path(), &["worktree", "list"])
                    .expect("git")
                    .lines()
                    .count(),
                1,
                "round {round}: every checkout was removed"
            );
        }
    }

    #[tokio::test]
    async fn an_untouched_worktree_is_removed_and_a_changed_one_is_kept_and_described() {
        let repo = repository();

        let untouched = create(repo.path(), "call1").await.expect("created");
        assert!(untouched.path.join("a.txt").is_file(), "a full checkout");
        assert!(untouched.branch.starts_with("prometheus/call1-"));
        let note = finish(untouched.clone()).await;
        assert!(note.contains("changed nothing"), "{note}");
        assert!(!untouched.path.exists(), "removed");
        assert!(
            git(repo.path(), &["branch", "--list", &untouched.branch])
                .expect("git")
                .is_empty(),
            "its branch is gone"
        );

        let worked = create(repo.path(), "call2").await.expect("created");
        std::fs::write(worked.path.join("a.txt"), "two\n").expect("write");
        std::fs::write(worked.path.join("new.txt"), "new\n").expect("write");
        let note = finish(worked.clone()).await;
        assert!(note.contains("2 files changed"), "{note}");
        assert!(note.contains(&worked.branch) && note.contains("Nothing was committed"));
        assert!(
            worked.path.join("new.txt").is_file(),
            "kept for the operator"
        );
        // The main workspace is untouched.
        assert_eq!(
            std::fs::read_to_string(repo.path().join("a.txt")).expect("read"),
            "one\n"
        );
        discard(worked).await;
    }

    #[tokio::test]
    async fn a_worktree_with_a_commit_in_it_is_kept_even_though_its_tree_is_clean() {
        let repo = repository();
        let tree = create(repo.path(), "call3").await.expect("created");
        std::fs::write(tree.path.join("made.txt"), "work\n").expect("write");
        // The subagent committed despite being told not to: `git status` is now clean.
        for args in [&["add", "."][..], &["commit", "-q", "-m", "its work"][..]] {
            git(
                &tree.path,
                &[
                    "-c",
                    "user.name=Test",
                    "-c",
                    "user.email=test@example.com",
                    "-c",
                    "commit.gpgsign=false",
                ]
                .iter()
                .chain(args)
                .copied()
                .collect::<Vec<_>>(),
            )
            .expect("git");
        }
        assert_eq!(
            git(&tree.path, &["status", "--porcelain"]).expect("git"),
            ""
        );

        let note = finish(tree.clone()).await;

        assert!(note.contains("made 1 commit"), "{note}");
        assert!(
            tree.path.join("made.txt").is_file(),
            "its work is still there"
        );
        assert!(
            !git(repo.path(), &["branch", "--list", &tree.branch])
                .expect("git")
                .is_empty(),
            "and its branch"
        );
        discard(tree).await;
    }

    /// A temporary directory with no repository above it. `TMPDIR` may point into a checkout, as
    /// this workspace's cargo configuration does, and then a plain `tempdir()` is inside one; a
    /// base that is outside a repository may still be one this process cannot write, so the first
    /// base that can be created wins. A checkout's `TMPDIR` sits under the `.git` it is inside, so
    /// it is passed over before anything is created there.
    fn outside_a_repository() -> tempfile::TempDir {
        [
            std::env::temp_dir(),
            PathBuf::from("/tmp"),
            PathBuf::from("/var/tmp"),
            // A sandbox that refuses `/tmp` still allows the cache directory, which is outside
            // any repository.
            std::env::var_os("HOME").map_or_else(
                || PathBuf::from("/nonexistent"),
                |home| PathBuf::from(home).join(".cache"),
            ),
        ]
        .into_iter()
        .filter(|base| base.ancestors().all(|dir| !dir.join(".git").exists()))
        .find_map(|base| tempfile::tempdir_in(&base).ok())
        .expect("a temporary directory outside a repository")
    }

    #[tokio::test]
    async fn outside_a_repository_it_says_so() {
        let dir = outside_a_repository();
        let error = create(dir.path(), "c").await.expect_err("not a repository");
        assert!(error.contains("needs a git repository"), "{error}");
    }
}

#[cfg(test)]
mod flow_tests {
    use super::tests::repository;
    use super::*;

    fn write(dir: &Path, file: &str, text: &str) {
        let path = dir.join(file);
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).expect("directory");
        }
        std::fs::write(path, text).expect("write");
    }

    fn read(dir: &Path, file: &str) -> String {
        std::fs::read_to_string(dir.join(file)).expect("read")
    }

    #[test]
    fn changed_paths_lists_edits_new_files_and_deletions_since_a_commit() {
        let repo = repository();
        let tree = create_blocking(repo.path(), "paths").expect("created");
        assert_eq!(
            changed_paths(&tree.path, tree.base()).expect("paths"),
            Vec::<PathBuf>::new()
        );
        write(&tree.path, "a.txt", "two\n");
        write(&tree.path, "src/new.rs", "fn f() {}\n");
        assert_eq!(
            changed_paths(&tree.path, tree.base()).expect("paths"),
            [PathBuf::from("a.txt"), PathBuf::from("src/new.rs")]
        );
        // After a scratch commit the work is still "since the base", and nothing is since itself.
        let tip = commit_all(&tree.path, "work")
            .expect("commit")
            .expect("committed");
        assert_eq!(
            changed_paths(&tree.path, tree.base()).expect("paths").len(),
            2
        );
        assert_eq!(
            changed_paths(&tree.path, &tip).expect("paths"),
            Vec::<PathBuf>::new()
        );
        std::fs::remove_file(tree.path.join("a.txt")).expect("remove");
        assert_eq!(
            changed_paths(&tree.path, &tip).expect("paths"),
            [PathBuf::from("a.txt")]
        );
        remove_all(&tree);
    }

    #[test]
    fn commit_all_commits_once_and_says_when_there_was_nothing() {
        let repo = repository();
        let tree = create_blocking(repo.path(), "commit").expect("created");
        assert_eq!(commit_all(&tree.path, "nothing").expect("commit"), None);
        write(&tree.path, "b.txt", "b\n");
        let first = commit_all(&tree.path, "b").expect("commit");
        assert_eq!(
            first.as_deref(),
            Some(head(&tree.path).expect("head").as_str())
        );
        assert_eq!(commit_all(&tree.path, "again").expect("commit"), None);
        remove_all(&tree);
    }

    #[test]
    fn a_merge_that_conflicts_lists_the_files_and_can_be_resolved_or_abandoned() {
        let repo = repository();
        let one = create_blocking(repo.path(), "one").expect("created");
        let two = create_blocking(repo.path(), "two").expect("created");
        write(&one.path, "a.txt", "from one\n");
        write(&two.path, "a.txt", "from two\n");
        write(&two.path, "other.txt", "other\n");
        commit_all(&one.path, "one").expect("commit");
        commit_all(&two.path, "two").expect("commit");

        // Different files merge clean.
        let three = create_blocking(repo.path(), "three").expect("created");
        write(&three.path, "c.txt", "c\n");
        commit_all(&three.path, "three").expect("commit");
        assert_eq!(
            merge(&one.path, &three.branch).expect("merge"),
            Merged::Clean
        );

        // The same line does not.
        let merged = merge(&one.path, &two.branch).expect("merge");
        assert_eq!(merged, Merged::Conflicted(vec![PathBuf::from("a.txt")]));
        assert!(read(&one.path, "a.txt").contains("<<<<<<<"));
        assert_eq!(
            conflict_markers(&one.path).expect("markers"),
            [PathBuf::from("a.txt")]
        );

        // Abandoned, the checkout is as it was.
        abort_merge(&one.path);
        assert_eq!(read(&one.path, "a.txt"), "from one\n");
        assert_eq!(
            conflict_markers(&one.path).expect("markers"),
            Vec::<PathBuf>::new()
        );

        // Resolved, the merge concludes in a commit.
        assert!(matches!(
            merge(&one.path, &two.branch).expect("merge"),
            Merged::Conflicted(_)
        ));
        write(&one.path, "a.txt", "both\n");
        assert_eq!(
            conflict_markers(&one.path).expect("markers"),
            Vec::<PathBuf>::new()
        );
        assert!(commit_all(&one.path, "resolved").expect("commit").is_some());
        assert_eq!(read(&one.path, "a.txt"), "both\n");
        assert_eq!(read(&one.path, "other.txt"), "other\n");
        for tree in [&one, &two, &three] {
            remove_all(tree);
        }
    }

    #[test]
    fn a_patch_applies_to_other_files_without_touching_the_index_and_refuses_the_same_ones() {
        let repo = repository();
        write(repo.path(), "mine.txt", "mine\n");
        let run = |args: &[&str]| {
            let all: Vec<&str> = IDENTITY
                .iter()
                .copied()
                .chain(args.iter().copied())
                .collect();
            git(repo.path(), &all).expect("git");
        };
        run(&["add", "."]);
        run(&["commit", "-q", "-m", "mine"]);
        let tree = create_blocking(repo.path(), "ship").expect("created");
        write(&tree.path, "a.txt", "shipped\n");
        write(&tree.path, "new.txt", "new\n");
        let tip = commit_all(&tree.path, "work")
            .expect("commit")
            .expect("committed");
        let patch = diff_patch(&tree.path, tree.base(), &tip).expect("patch");
        let stat = diff_stat(&tree.path, tree.base(), &tip).expect("stat");
        assert!(stat.contains("a.txt") && stat.contains("new.txt"), "{stat}");

        // The user has a staged edit to one file and an unstaged edit to another.
        write(repo.path(), "mine.txt", "staged edit\n");
        run(&["add", "mine.txt"]);
        write(repo.path(), "mine.txt", "staged edit\nplus unstaged\n");
        let staged_before = git(repo.path(), &["diff", "--cached"]).expect("git");

        apply_check(repo.path(), &patch).expect("it would apply");
        apply(repo.path(), &patch).expect("applies");
        assert_eq!(read(repo.path(), "a.txt"), "shipped\n");
        assert_eq!(read(repo.path(), "new.txt"), "new\n");
        assert_eq!(
            git(repo.path(), &["diff", "--cached"]).expect("git"),
            staged_before,
            "the index is as the user left it"
        );
        assert_eq!(
            read(repo.path(), "mine.txt"),
            "staged edit\nplus unstaged\n"
        );

        // A second apply, now that the files differ, is refused and changes nothing.
        let before = (read(repo.path(), "a.txt"), read(repo.path(), "new.txt"));
        assert!(apply_check(repo.path(), &patch).is_err());
        assert!(apply(repo.path(), &patch).is_err());
        assert_eq!(
            before,
            (read(repo.path(), "a.txt"), read(repo.path(), "new.txt"))
        );
        remove_all(&tree);
    }

    #[test]
    fn detach_removes_the_directory_and_keeps_the_branch() {
        let repo = repository();
        let tree = create_blocking(repo.path(), "keep").expect("created");
        write(&tree.path, "k.txt", "k\n");
        commit_all(&tree.path, "k").expect("commit");
        detach(&tree);
        assert!(!tree.path.exists());
        assert_ne!(
            git(repo.path(), &["branch", "--list", &tree.branch]).expect("git"),
            ""
        );
        remove_all(&tree);
    }
}
