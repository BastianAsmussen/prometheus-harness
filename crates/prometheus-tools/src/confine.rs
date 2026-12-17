//! What the sandboxed shell's refusals mean, said where the model and the operator read them.
//!
//! The sandbox refuses with a bare `EACCES` ("Permission denied"), which a model reads as a bug
//! in its own command and tries to get round with `chmod`, `sudo` or another path. Two refusals
//! are recognised in a command's output and explained on its result:
//!
//! - **A sandbox of its own** (`bwrap`, `unshare`, `firejail`, rootless `podman`) failing to
//!   start: Landlock refuses the user-namespace maps and mounts it needs, so it can never start
//!   inside this sandbox. The operator may be asked to run that one command outside the sandbox;
//!   only a person can answer that (see [`rerun_request`]).
//! - **A write outside the writable paths**: named only when the path really is outside them and
//!   the user could write it without the sandbox, so an ordinary permission error is never blamed
//!   on the sandbox. A package manager's cache under the home directory gets its remedy named.

use std::path::{Path, PathBuf};

use prometheus_agent::{Approval, SANDBOX_REQUEST};
use serde_json::json;

use crate::bash::Sandbox;

/// Programs that set up a sandbox or a container of their own with user namespaces.
const NESTED: &[&str] = &[
    "bwrap",
    "bubblewrap",
    "unshare",
    "firejail",
    "nsjail",
    "newuidmap",
    "newgidmap",
    "podman",
    "buildah",
];

/// The words a nested sandbox prints when *the kernel* refused the user namespace or the mount
/// it needs. Each is a refusal of the namespace machinery itself, not of a file or a container;
/// "permission denied" or "namespace" alone is not enough, since a container runtime refused by
/// its own daemon prints those too and running it outside this sandbox would not help.
const NESTED_FAILURES: &[&str] = &[
    "setting up uid map",
    "setting up gid map",
    "uid_map",
    "gid_map",
    "creating new namespace failed",
    "no permissions to creating new namespace",
    "unshare failed",
    "clone: operation not permitted",
    "clone3: operation not permitted",
    "mount: permission denied",
    "pivot_root: permission denied",
    "operation not permitted, while mounting",
    "operation not permitted while mounting",
];

/// The line of `text` where a sandbox of its own failed to set itself up, as printed: one of
/// known programs, saying one of the refusals the namespace machinery produces. Anything else —
/// a container daemon refusing a pull, a missing subuid, a broken image — is that program's own
/// problem, and neither explained as the harness's sandbox nor offered to run outside it.
#[must_use]
pub fn nested_failure(text: &str) -> Option<&str> {
    /// The words a refusal is made of. A line that names one of the failures but says it was
    /// allowed, or explains a missing mapping, is a different problem (a missing subuid, a
    /// container runtime's own refusal), and nothing is offered for it.
    const REFUSAL: &[&str] = &[
        "permission denied",
        "operation not permitted",
        "not permitted",
        "no permissions",
    ];
    text.lines().map(str::trim).find(|line| {
        let lower = line.to_ascii_lowercase();
        let named = NESTED.iter().any(|program| {
            lower.starts_with(&format!("{program}:")) || lower.contains(&format!("/{program}:"))
        });
        named
            && NESTED_FAILURES
                .iter()
                .any(|failure| lower.contains(failure))
            && REFUSAL.iter().any(|word| lower.contains(word))
    })
}

/// Said when a sandbox of its own failed and the command is not run again outside.
pub const NESTED_NOTE: &str = "This looks like a sandbox of its own (bwrap, unshare, firejail, \
     podman) failing to start. The harness already runs the shell in a Landlock sandbox, which \
     refuses the user namespaces and mounts a nested one needs, so it is probably not a problem \
     with the command or with this machine. Do not work around it: tell the operator, who can \
     turn the sandbox off under /permissions.";

/// The request made of the operator to run `command` once outside the sandbox, after `failure`.
#[must_use]
pub fn rerun_request(command: &str, failure: &str) -> Approval {
    let first = command.lines().next().unwrap_or_default();
    Approval {
        tool: SANDBOX_REQUEST.to_owned(),
        summary: format!("run this command once outside the sandbox: {first}"),
        reason: "it starts a sandbox of its own, which cannot start inside the harness's \
                 sandbox. The whole command would run again from the start, outside it: with all \
                 your access (it can write anywhere you can), and without the network filter \
                 and --no-network. Only this command, only this once."
            .to_owned(),
        // Never a rule: nothing answers this for the operator, now or later.
        rule: None,
        input: json!({
            "command": command,
            "what failed": failure,
        }),
    }
}

/// A package manager's directory under the home directory, and whose it is.
const CACHES: &[(&str, &str)] = &[
    (".cargo/registry", "cargo's registry"),
    (".cargo/git", "cargo's git checkouts"),
    (".rustup", "rustup's toolchains"),
    (".npm", "npm's cache"),
    (".yarn", "yarn's cache"),
    (".local/share/pnpm", "pnpm's store"),
    ("go/pkg/mod", "Go's module cache"),
    (".m2", "Maven's repository"),
    (".gradle", "Gradle's cache"),
    (".gem", "RubyGems' directory"),
    (".nuget", "NuGet's packages"),
];

/// The path a refused write in `text` names, when the sandbox is what refused it: a line on
/// which a *write* was denied (the shells' and cargo's own words for it, never a read, and
/// never a compiler's refusal of an input file), naming an absolute path outside the sandbox's
/// writable paths that the user could write without it.
#[must_use]
pub fn refused_write(text: &str, sandbox: &Sandbox) -> Option<PathBuf> {
    /// The denial itself, and the verbs that say it was a write: a line needs both. A compiler
    /// refusing to read an input file says "Permission denied" alone and is not one; `mkdir`,
    /// `touch`, cargo's "failed to create directory" and npm's "cannot write" are.
    const DENIED: &[&str] = &["permission denied", "read-only file system"];
    const WRITES: &[&str] = &[
        "create", "touch", "write", "rename", "mkdir", "copy", "install", "save", "remove",
        "unlink", "open",
    ];
    let lines: Vec<&str> = text.lines().collect();
    lines
        .iter()
        .enumerate()
        .filter(|(index, line)| {
            let lower = line.to_ascii_lowercase();
            if !DENIED.iter().any(|word| lower.contains(word)) {
                return false;
            }
            // A shell's own redirection failure (`sh: line 1: /p: Permission denied`) names no
            // verb; it is always a write. Cargo and npm put the verb on an earlier line ("failed
            // to create directory `…`"), so the few lines above count too.
            let shell = lower.starts_with("sh:")
                || lower.contains("line 1:")
                || lower.contains("cannot open");
            let above = lines[..*index]
                .iter()
                .rev()
                .take(3)
                .map(|line| line.to_ascii_lowercase())
                .collect::<Vec<_>>();
            shell
                || WRITES.iter().any(|verb| {
                    lower.contains(verb) || above.iter().any(|line| line.contains(verb))
                })
        })
        .flat_map(|(index, _)| lines[index.saturating_sub(3)..=index].iter().rev())
        .flat_map(|line| {
            line.split(|c: char| c.is_whitespace() || "'\"`(),;:<>[]=".contains(c))
                .map(|word| word.trim_end_matches(['.', '!']))
                .filter(|word| word.len() > 1 && word.starts_with('/'))
        })
        .map(PathBuf::from)
        .find(|path| refused_by_sandbox(path, sandbox))
}

/// Whether a write to `path` is one the sandbox refuses and the user's own permissions allow.
fn refused_by_sandbox(path: &Path, sandbox: &Sandbox) -> bool {
    use std::os::unix::fs::FileTypeExt as _;
    if ["/proc", "/sys", "/dev"]
        .iter()
        .any(|root| path.starts_with(root))
    {
        return false;
    }
    // A socket is the socket offer's to settle.
    if std::fs::metadata(path).is_ok_and(|meta| meta.file_type().is_socket()) {
        return false;
    }
    let Some((existing, rest)) = nearest_existing(path) else {
        return false;
    };
    let Ok(real) = existing.canonicalize() else {
        return false;
    };
    let target = real.join(rest);
    let writable = sandbox
        .writes
        .iter()
        .chain(&sandbox.tmpdir)
        .any(|root| target.starts_with(root));
    if writable {
        return false;
    }
    // Root passes `access(2)` for anything, so its answer says nothing about the operator's own
    // write permission: the mode bits are what is checked instead, and never for a harness the
    // kernel calls root.
    if rustix::process::geteuid().is_root() {
        return mode_allows_write(&real);
    }
    rustix::fs::access(&real, rustix::fs::Access::WRITE_OK).is_ok()
}

/// Whether the operator's own permission bits (not root's) would let them write `path`.
fn mode_allows_write(path: &Path) -> bool {
    use std::os::unix::fs::MetadataExt as _;
    let Ok(meta) = std::fs::metadata(path) else {
        return false;
    };
    meta.is_dir() && meta.mode() & 0o222 != 0
}

/// The deepest part of `path` that exists, and what is left of it below that.
fn nearest_existing(path: &Path) -> Option<(&Path, PathBuf)> {
    let mut existing = path;
    let mut rest = Vec::new();
    while existing.symlink_metadata().is_err() {
        rest.push(existing.file_name()?);
        existing = existing.parent()?;
    }
    Some((existing, rest.iter().rev().collect()))
}

/// What the model is told about a write the sandbox refused at `path`.
#[must_use]
pub fn write_note(path: &Path, sandbox: &Sandbox, home: Option<&Path>) -> String {
    let roots: Vec<String> = sandbox
        .writes
        .iter()
        .filter(|root| {
            root.as_path() != Path::new("/dev/null") && Some(*root) != sandbox.tmpdir.as_ref()
        })
        .map(|root| root.display().to_string())
        .collect();
    let reads = if sandbox.reads.is_empty() {
        ""
    } else {
        ", and with strict reads it may read only the workspace, the system and the toolchains"
    };
    let cache = home.and_then(|home| {
        CACHES.iter().find_map(|(dir, name)| {
            let dir = home.join(dir);
            path.starts_with(&dir).then_some((dir, *name))
        })
    });
    let remedy = cache.map_or_else(
        || {
            "If the command needs it, the operator can allow it with --allow-write <path>."
                .to_owned()
        },
        |(dir, name)| {
            format!(
                "It is {name}, outside the writable paths on purpose (a sandboxed command must \
                 not change what later builds trust): the operator can allow it with \
                 --allow-write {}.",
                dir.display()
            )
        },
    );
    format!(
        "The shell's sandbox refused {}: commands may write only to {} and $TMPDIR, while /tmp \
         and the rest of the machine are read-only{reads}. This is not a file-permission \
         problem, so chmod, sudo or another path will not help. {remedy}",
        path.display(),
        if roots.is_empty() {
            "nothing but $TMPDIR".to_owned()
        } else {
            roots.join(", ")
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sandbox(writes: Vec<PathBuf>) -> Sandbox {
        Sandbox {
            exe: PathBuf::from("prometheus"),
            reads: Vec::new(),
            writes,
            tmpdir: None,
            deny_network: false,
            sockets: crate::sockets::Sockets::default(),
        }
    }

    #[test]
    fn a_nested_sandbox_failing_to_start_is_recognised_in_the_words_each_prints() {
        for text in [
            "bwrap: setting up uid map: Permission denied",
            "bwrap: Creating new namespace failed: Operation not permitted",
            "bwrap: No permissions to creating new namespace, likely because the kernel does not allow non-privileged user namespaces.",
            "unshare: cannot open /proc/self/uid_map: Permission denied",
            "unshare: unshare failed: Operation not permitted",
            "/usr/bin/bwrap: setting up uid map: Permission denied",
            "make: *** [check] Error 1\nbwrap: setting up gid map: Permission denied\n[exit code 1]",
        ] {
            assert!(nested_failure(text).is_some(), "{text}");
        }
        // A program's own trouble, not a refusal of the namespace machinery: running it outside
        // this sandbox would not help, so nothing is offered.
        for text in [
            "bwrap: execvp foo: No such file or directory",
            "cat: /etc/shadow: Permission denied",
            "the unshare(2) man page says namespace",
            "running bwrap now",
            "podman: cannot start container: Permission denied",
            "podman: setting up uid map: no subuid entry for user",
            "Error: cannot set up namespace using \"/usr/bin/newuidmap\": exit status 1",
            "unshare: setting root directory: No such file or directory",
        ] {
            assert_eq!(nested_failure(text), None, "{text}");
        }
    }

    #[test]
    fn the_rerun_request_is_for_a_person_and_says_what_it_gives_up() {
        let approval = rerun_request("bwrap --ro-bind / / true", "bwrap: setting up uid map");
        assert!(approval.needs_a_person());
        assert_eq!(approval.rule, None, "nothing can save or answer it");
        assert!(approval.reason.contains("--no-network"));
        assert_eq!(approval.input["command"], "bwrap --ro-bind / / true");
    }

    #[test]
    fn a_write_outside_the_writable_paths_is_the_sandbox_and_one_inside_is_not() {
        let workspace = tempfile::tempdir().expect("workspace");
        let elsewhere = tempfile::tempdir().expect("elsewhere");
        let workspace_root = workspace.path().canonicalize().expect("real");
        let sandbox = sandbox(vec![workspace_root.clone()]);
        let outside = elsewhere.path().join("out.txt");
        let text = format!("sh: line 1: {}: Permission denied", outside.display());
        assert_eq!(refused_write(&text, &sandbox), Some(outside));
        // A path that does not exist yet is judged by the directory it would be made in.
        let deep = elsewhere.path().join("new/dir/file");
        let text = format!(
            "mkdir: cannot create directory '{}': Permission denied",
            deep.display()
        );
        assert_eq!(refused_write(&text, &sandbox), Some(deep));
        // Inside the writable paths the sandbox did not refuse it.
        let inside = workspace_root.join("file");
        let text = format!("{}: Permission denied", inside.display());
        assert_eq!(refused_write(&text, &sandbox), None);
    }

    #[test]
    fn a_path_the_user_cannot_write_anyway_is_not_blamed_on_the_sandbox() {
        let sandbox = sandbox(Vec::new());
        for text in [
            "cat: /etc/shadow: Permission denied",
            "touch: cannot touch '/etc/passwd': Permission denied",
            "unshare: cannot open /proc/self/uid_map: Permission denied",
            "no path here: Permission denied",
            "/home/somebody/file written fine",
        ] {
            assert_eq!(refused_write(text, &sandbox), None, "{text}");
        }
    }

    #[test]
    fn cargo_naming_the_path_lines_before_the_refusal_is_still_read() {
        let elsewhere = tempfile::tempdir().expect("elsewhere");
        let registry = elsewhere.path().join(".cargo/registry/cache");
        let text = format!(
            "error: failed to create directory `{}`\n\nCaused by:\n  Permission denied (os error 13)",
            registry.display()
        );
        assert_eq!(refused_write(&text, &sandbox(Vec::new())), Some(registry));
    }

    #[test]
    fn the_note_names_the_writable_paths_and_a_cache_gets_its_remedy() {
        let home = Path::new("/home/u");
        let sandbox = Sandbox {
            tmpdir: Some(PathBuf::from("/tmp/prometheus-1")),
            ..sandbox(vec![
                PathBuf::from("/home/u/proj"),
                PathBuf::from("/dev/null"),
                PathBuf::from("/tmp/prometheus-1"),
            ])
        };
        let note = write_note(
            Path::new("/home/u/.cargo/registry/cache/x"),
            &sandbox,
            Some(home),
        );
        assert!(note.contains("/home/u/proj and $TMPDIR"), "{note}");
        assert!(!note.contains("/dev/null"), "{note}");
        assert!(note.contains("cargo's registry"), "{note}");
        assert!(
            note.contains("--allow-write /home/u/.cargo/registry"),
            "{note}"
        );
        assert!(note.contains("chmod, sudo"), "{note}");
        let plain = write_note(Path::new("/home/u/notes.txt"), &sandbox, Some(home));
        assert!(plain.contains("--allow-write <path>"), "{plain}");
    }
}
