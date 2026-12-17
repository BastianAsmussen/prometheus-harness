//! The stray-edit guard of a benchmark task: `touch` and `ignore` in `task.toml`.
//!
//! A task's check reads what it expects to find; it does not see the files nobody named. A task
//! that lists the paths a correct run may change (`touch = ["src/**", "CHANGELOG.md"]`) gets the
//! rest of the workspace compared before and after the agent: a file added, removed or modified
//! that no `touch` glob matches fails the run, whatever its check says.
//!
//! The snapshot is taken after the task's `setup` and before the first prompt, and read again
//! after the last turn and before the check, since the check writes files of its own (a log, a
//! build directory). Each file is a path (relative, with `/`) and a content hash; a symlink is
//! its target. Directories carry nothing but their files. What a build or an interpreter leaves
//! behind is never a stray edit: [`DEFAULT_IGNORE`] and the task's own `ignore` are left out of the
//! snapshot, and not walked.
//!
//! Globs are the policy crate's (`prometheus_policy::matches`): `*` stays within a path segment,
//! `**` crosses segments, and a pattern also matches a bare file or directory name at any depth
//! (`README.md` is every `README.md`). A glob that names a directory (`src`, `src/`, `src/**`)
//! covers everything under it.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::Path;

/// What is never a stray edit: build output, caches, the version control directory, and the
/// files this harness and the checks leave in a workspace.
pub const DEFAULT_IGNORE: [&str; 8] = [
    "target/",
    "Cargo.lock",
    ".git/",
    "__pycache__/",
    "node_modules/",
    "*.pyc",
    ".ci-ok",
    ".prometheus/",
];

/// How many stray paths a reason names before it says how many more.
const SHOWN: usize = 8;

/// The files of a workspace: relative path to a hash of what is in it.
pub type Snapshot = BTreeMap<String, String>;

/// Whether `path` (relative, `/`-separated) or any directory above it matches one of `globs`.
#[must_use]
pub fn covered(path: &str, globs: &[String]) -> bool {
    let components: Vec<&str> = path.split('/').filter(|part| !part.is_empty()).collect();
    globs.iter().any(|glob| {
        let glob = glob.trim().trim_end_matches('/');
        !glob.is_empty()
            && (1..=components.len()).any(|end| {
                prometheus_policy::matches(glob, Path::new(&components[..end].join("/")))
            })
    })
}

/// Whether `path` is left out of the guard: a default ignore or one the task added.
#[must_use]
pub fn ignored(path: &str, extra: &[String]) -> bool {
    let defaults: Vec<String> = DEFAULT_IGNORE
        .iter()
        .map(|glob| (*glob).to_owned())
        .collect();
    covered(path, &defaults) || covered(path, extra)
}

/// The files under `root`, hashed, leaving out what `extra` and [`DEFAULT_IGNORE`] name.
#[must_use]
pub fn snapshot(root: &Path, extra: &[String]) -> Snapshot {
    let mut files = Snapshot::new();
    walk(root, "", extra, &mut files);
    files
}

fn walk(dir: &Path, prefix: &str, extra: &[String], files: &mut Snapshot) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.filter_map(Result::ok) {
        let name = entry.file_name().to_string_lossy().into_owned();
        let relative = if prefix.is_empty() {
            name
        } else {
            format!("{prefix}/{name}")
        };
        if ignored(&relative, extra) {
            continue;
        }
        let Ok(kind) = entry.file_type() else {
            continue;
        };
        if kind.is_symlink() {
            let target = std::fs::read_link(entry.path()).map_or_else(
                |_| "unreadable".to_owned(),
                |target| format!("link:{}", target.display()),
            );
            files.insert(relative, target);
        } else if kind.is_dir() {
            walk(&entry.path(), &relative, extra, files);
        } else {
            let hash = std::fs::read(entry.path()).map_or_else(
                |_| "unreadable".to_owned(),
                |bytes| blake3::hash(&bytes).to_hex().to_string(),
            );
            files.insert(relative, hash);
        }
    }
}

/// The paths added, removed or modified between two snapshots, sorted.
#[must_use]
pub fn changed(before: &Snapshot, after: &Snapshot) -> Vec<String> {
    let mut paths: Vec<String> = after
        .iter()
        .filter(|(path, hash)| before.get(*path) != Some(*hash))
        .map(|(path, _)| path.clone())
        .chain(
            before
                .keys()
                .filter(|path| !after.contains_key(*path))
                .cloned(),
        )
        .collect();
    paths.sort();
    paths.dedup();
    paths
}

/// Of the `changed` paths, the ones no `touch` glob covers and no ignore leaves out, with the
/// reason a run fails for them, or `None` when there are none.
#[must_use]
pub fn stray_reason(changed: &[String], touch: &[String], ignore: &[String]) -> Option<String> {
    let strays: Vec<&str> = changed
        .iter()
        .map(String::as_str)
        .filter(|path| {
            prometheus_kernel::stray::is_stray(covered(path, touch), ignored(path, ignore))
        })
        .collect();
    if strays.is_empty() {
        return None;
    }
    let mut list = strays[..strays.len().min(SHOWN)].join(", ");
    if strays.len() > SHOWN {
        let _ = write!(list, ", and {} more", strays.len() - SHOWN);
    }
    Some(format!("changed files outside touch: {list}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn strings(items: &[&str]) -> Vec<String> {
        items.iter().map(|item| (*item).to_owned()).collect()
    }

    fn write(root: &Path, path: &str, text: &str) {
        let file = root.join(path);
        std::fs::create_dir_all(file.parent().expect("parent")).expect("directory");
        std::fs::write(file, text).expect("file");
    }

    #[test]
    fn a_glob_covers_by_segment_and_a_directory_covers_what_is_under_it() {
        let touch = strings(&["src/**", "docs/*.md", "CHANGELOG.md", "tests/"]);
        for path in [
            "src/lib.rs",
            "src/deep/er/mod.rs",
            "docs/a.md",
            "CHANGELOG.md",
            "tests/unit/a.py",
        ] {
            assert!(covered(path, &touch), "{path}");
        }
        for path in [
            "README.md",
            "docs/sub/a.md",
            "docs/a.txt",
            "lib.rs",
            "srcs/lib.rs",
        ] {
            assert!(!covered(path, &touch), "{path}");
        }
        assert!(!covered("anything", &[]));
        assert!(!covered("anything", &strings(&["", "/"])));
    }

    #[test]
    fn a_pattern_without_a_slash_matches_that_name_at_any_depth() {
        assert!(covered("a/b/README.md", &strings(&["README.md"])));
        assert!(covered("a/b/c.py", &strings(&["*.py"])));
        assert!(covered("vendor/x/y", &strings(&["vendor"])));
        assert!(covered("vendor/x/y", &strings(&["vendor/"])));
        assert!(covered("a/vendor/y", &strings(&["vendor/"])));
        assert!(!covered("vendors/y", &strings(&["vendor/"])));
    }

    #[test]
    fn what_a_build_or_an_interpreter_leaves_is_never_a_stray_edit() {
        for path in [
            "target/debug/x",
            "crate/target/debug/x",
            "Cargo.lock",
            ".git/HEAD",
            "pkg/__pycache__/m.cpython-312.pyc",
            "node_modules/a/b.js",
            "a/b.pyc",
            ".ci-ok",
            ".prometheus/state",
        ] {
            assert!(ignored(path, &[]), "{path}");
        }
        assert!(!ignored("src/main.rs", &[]));
        assert!(!ignored("build/out.txt", &[]));
        assert!(ignored("build/out.txt", &strings(&["build/"])));
        assert!(ignored("out.log", &strings(&["*.log"])));
    }

    #[test]
    fn the_stray_reason_names_the_files_no_touch_glob_covers() {
        let touch = strings(&["src/**"]);
        let changed = strings(&["notes.txt", "src/lib.rs", "tests/t.py"]);
        assert_eq!(
            stray_reason(&changed, &touch, &[]).as_deref(),
            Some("changed files outside touch: notes.txt, tests/t.py")
        );
        assert_eq!(stray_reason(&strings(&["src/lib.rs"]), &touch, &[]), None);
        assert_eq!(stray_reason(&[], &touch, &[]), None);
        // An empty `touch` is a task where nothing may change, and the ignores still apply.
        assert!(stray_reason(&strings(&["a.txt"]), &[], &[]).is_some());
        assert_eq!(
            stray_reason(
                &strings(&["target/x", "a.pyc", "out.log"]),
                &[],
                &strings(&["*.log"])
            ),
            None
        );
        let many: Vec<String> = (0..12).map(|n| format!("f{n:02}")).collect();
        let reason = stray_reason(&many, &[], &[]).expect("a reason");
        assert!(reason.ends_with("f07, and 4 more"), "{reason}");
    }

    #[test]
    fn an_added_a_removed_and_a_modified_file_are_all_changes() {
        let dir = tempfile::tempdir().expect("directory");
        let root = dir.path();
        write(root, "a.txt", "one");
        write(root, "src/b.txt", "two");
        write(root, "gone.txt", "three");
        write(root, "target/ignored.o", "x");
        write(root, "pkg/__pycache__/m.pyc", "x");
        std::os::unix::fs::symlink("a.txt", root.join("link")).expect("link");
        let before = snapshot(root, &[]);
        assert!(before.contains_key("a.txt") && before.contains_key("src/b.txt"));
        assert!(before.contains_key("link"));
        assert!(!before.contains_key("target/ignored.o"), "pruned");
        assert!(!before.contains_key("pkg/__pycache__/m.pyc"), "pruned");

        write(root, "a.txt", "one, changed");
        write(root, "new/c.txt", "four");
        std::fs::remove_file(root.join("gone.txt")).expect("remove");
        write(root, "target/more.o", "y");
        std::fs::remove_file(root.join("link")).expect("unlink");
        std::os::unix::fs::symlink("src/b.txt", root.join("link")).expect("relink");
        let after = snapshot(root, &[]);
        assert_eq!(
            changed(&before, &after),
            ["a.txt", "gone.txt", "link", "new/c.txt"]
        );
        assert_eq!(changed(&before, &before), Vec::<String>::new());
        // A rewrite with the same bytes is not a change.
        write(root, "src/b.txt", "two");
        assert_eq!(changed(&after, &snapshot(root, &[])), Vec::<String>::new());
    }
}
