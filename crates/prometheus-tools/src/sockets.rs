//! Unix sockets the sandboxed shell may connect to.
//!
//! On a kernel with Landlock ABI 9 the sandbox refuses a connection to a socket that has a path
//! (the nix daemon's, an agent's, a bus) unless the policy names it. None is named by default.
//! When a command fails against one, the operator is asked, through the same approver the agent
//! uses and in every permission mode, whether to let shell commands connect to it for the rest of
//! the session; what they say is remembered, and nothing here is ever written to a file.
//!
//! What the operator is asked is made of what was checked: the real path, that it is a socket,
//! who owns it, and what such a socket gives. A command's output only nominates a path (any
//! script can print "Permission denied" and a name), so the request is made only for a file the
//! filesystem says is a socket, and a name that is not one is ignored.

use std::os::unix::fs::{FileTypeExt as _, MetadataExt as _};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, PoisonError};

use prometheus_agent::{Approval, Context, Outcome, SANDBOX_REQUEST, Verdict};
use serde_json::json;

/// The nix daemon's socket, which `nix` stands for in the configuration.
pub const NIX_DAEMON: &str = "/nix/var/nix/daemon-socket/socket";

#[derive(Debug, Default)]
struct Set {
    allowed: Vec<PathBuf>,
    declined: Vec<PathBuf>,
    /// Requests a person is answering now, so concurrent agents cannot ask twice or record
    /// opposite answers for the same path.
    pending: Vec<PathBuf>,
}

/// The sockets shell commands may connect to, shared by every clone of the sandbox (the main
/// agent's and its subagents') for the session.
#[derive(Debug, Clone, Default)]
pub struct Sockets(Arc<Mutex<Set>>);

impl PartialEq for Sockets {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0) || self.list() == other.list()
    }
}

impl Eq for Sockets {}

impl Sockets {
    /// The sockets the operator pre-approved on the command line or in their configuration.
    /// Existing paths are canonicalized now, so a later symlink cannot redirect the grant.
    #[must_use]
    pub fn with(paths: Vec<PathBuf>) -> Self {
        let mut allowed = Vec::new();
        for path in paths {
            let path = path.canonicalize().unwrap_or(path);
            if !allowed.contains(&path) {
                allowed.push(path);
            }
        }
        Self(Arc::new(Mutex::new(Set {
            allowed,
            declined: Vec::new(),
            pending: Vec::new(),
        })))
    }

    fn set(&self) -> std::sync::MutexGuard<'_, Set> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The sockets allowed now.
    #[must_use]
    pub fn list(&self) -> Vec<PathBuf> {
        self.set().allowed.clone()
    }

    /// Marks `path` as being asked about, unless it is already settled or another agent is asking.
    /// Returns whether this caller owns the request and must settle or abandon it.
    fn begin(&self, path: &Path) -> bool {
        let mut set = self.set();
        if set
            .allowed
            .iter()
            .chain(&set.declined)
            .chain(&set.pending)
            .any(|known| known == path)
        {
            return false;
        }
        set.pending.push(path.to_owned());
        true
    }

    fn allow(&self, path: PathBuf) {
        let mut set = self.set();
        set.pending.retain(|known| known != &path);
        set.allowed.push(path);
    }

    fn decline(&self, path: PathBuf) {
        let mut set = self.set();
        set.pending.retain(|known| known != &path);
        set.declined.push(path);
    }

    /// Releases an unanswered or cancelled request, so a later command can ask when someone is there.
    fn abandon(&self, path: &Path) {
        self.set().pending.retain(|known| known != path);
    }
}

/// A socket path safe to put in a prompt or a model result, without literal control characters.
fn shown(path: &Path) -> String {
    path.to_string_lossy().escape_debug().to_string()
}

/// The path of a socket file that `text` says was refused: a line that says permission was
/// denied and names an absolute path, which the filesystem confirms is a socket. `None` when no
/// such file is named.
#[must_use]
pub fn refused_socket(text: &str) -> Option<PathBuf> {
    named_refusal(text).or_else(|| ssh_agent_refusal(text, std::env::var_os("SSH_AUTH_SOCK")))
}

/// What `ssh-add` and `ssh` say when they cannot reach the agent: they name no path and do not
/// say "permission denied", though the socket is `$SSH_AUTH_SOCK`. That path is taken from the
/// environment the command ran in, and counts only if the filesystem says it is a socket.
fn ssh_agent_refusal(text: &str, auth_sock: Option<std::ffi::OsString>) -> Option<PathBuf> {
    let lower = text.to_ascii_lowercase();
    if !lower.contains("could not open a connection to your authentication agent") {
        return None;
    }
    let path = PathBuf::from(auth_sock?).canonicalize().ok()?;
    std::fs::metadata(&path)
        .is_ok_and(|meta| meta.file_type().is_socket())
        .then_some(path)
}

fn named_refusal(text: &str) -> Option<PathBuf> {
    text.lines()
        .filter(|line| {
            let line = line.to_ascii_lowercase();
            line.contains("permission denied") || line.contains("eacces")
        })
        .flat_map(|line| {
            line.split(|c: char| c.is_whitespace() || "'\"`(),;:<>[]=".contains(c))
                .filter(|word| word.starts_with('/'))
        })
        .filter_map(|word| Path::new(word).canonicalize().ok())
        .find(|path| std::fs::metadata(path).is_ok_and(|meta| meta.file_type().is_socket()))
}

/// What a socket gives whoever connects to it, in a sentence, for the operator deciding.
#[must_use]
pub fn consequence(path: &Path) -> &'static str {
    let text = path.to_string_lossy();
    let name = path
        .file_name()
        .map(|name| name.to_string_lossy().into_owned());
    let name = name.as_deref().unwrap_or("");
    if text.contains("nix/daemon-socket") {
        "The nix daemon: commands can start builds and downloads as the daemon, which reaches \
         the network even when the shell may not (--no-network)."
    } else if name.contains("docker") || name.contains("podman") || name.contains("containerd") {
        "A container engine: connecting is usually the same as being root on this machine."
    } else if name.contains("ssh") && name.contains("agent") || name.starts_with("agent.") {
        "An SSH agent: commands can use your SSH keys to sign in as you."
    } else if text.contains("gnupg") || name.contains("gpg") {
        "A GPG agent: commands can sign and decrypt with your keys."
    } else if name == "bus" || name.contains("dbus") || text.contains("/run/user/") {
        "A session or system bus: commands can control your desktop session and the services on it."
    } else {
        "A local service this machine runs: what it offers, a command can use as you. Check what \
         it is before allowing it."
    }
}

/// The request made of the operator, from what was checked about `path`.
fn request(path: &Path, command: &str) -> Approval {
    let meta = std::fs::metadata(path).ok();
    Approval {
        tool: SANDBOX_REQUEST.to_owned(),
        summary: format!("let shell commands connect to the socket {}", shown(path)),
        reason: format!(
            "the sandbox refused a command's connection to it. {} Allowed for this session only; \
             commands you did not read can use it too.",
            consequence(path)
        ),
        // Never a rule: nothing answers this for the operator, now or later.
        rule: None,
        input: json!({
            "socket": shown(path),
            "owner_uid": meta.as_ref().map(std::os::unix::fs::MetadataExt::uid),
            "mode": meta.as_ref().map(|meta| format!("{:o}", meta.mode() & 0o7777)),
            "the command that was refused": command,
        }),
    }
}

/// When an `outcome` (of `command`, run in the sandbox) shows the sandbox refusing a connection
/// to a socket nobody has settled yet, asks the operator about it, and says on the result what
/// they answered. A granted socket applies from the next command: this one is not run again,
/// since it may have done other things before it failed.
///
/// Whether the command failed does not decide this: the refusal is read from its output, because
/// a build piped through `tail` or `grep` reports the exit status of the pipe's last command, so
/// the result is a success that still says the sandbox refused the socket. A part of the command
/// that only reads files nominates nothing, since the refusal it printed was already in them.
pub async fn offer(
    sockets: &Sockets,
    mut outcome: Outcome,
    command: &str,
    context: &Context,
) -> Outcome {
    // A command that only reads or searches a file (`cat`, `grep`, `sed -n`) prints refusals it
    // found in a log; it did not connect to anything, so it nominates nothing.
    if crate::habits::peeks(command) {
        return outcome;
    }
    let Some(path) = refused_socket(&outcome.content) else {
        return outcome;
    };
    if !sockets.begin(&path) {
        return outcome;
    }
    let approval = request(&path, command);
    let verdict = tokio::select! {
        verdict = context.asker.ask(&approval) => verdict,
        () = context.cancel.cancelled() => {
            sockets.abandon(&path);
            return outcome;
        }
    };
    let note = match verdict {
        Verdict::Allow => {
            sockets.allow(path.clone());
            format!(
                "The operator allowed shell commands to connect to {} for this session. Run the \
                 command again.",
                shown(&path)
            )
        }
        Verdict::Deny(_) => {
            sockets.decline(path.clone());
            format!(
                "The operator declined letting commands connect to {}. Do not ask again; use \
                 another way.",
                shown(&path)
            )
        }
        Verdict::Unanswered(why) => {
            sockets.abandon(&path);
            format!(
                "The sandbox refused the connection to {}, and nobody could be asked ({why}). The \
                 operator can allow it with `--allow-socket {}` (or `allow_sockets` under [tools]).",
                shown(&path),
                shown(&path)
            )
        }
    };
    outcome.content.push_str("\n[");
    outcome.content.push_str(&note);
    outcome.content.push(']');
    outcome
}

#[cfg(test)]
mod tests {
    use std::os::unix::net::UnixListener;

    use super::*;

    struct Listening {
        dir: PathBuf,
        socket: PathBuf,
        _listener: UnixListener,
    }

    fn listening(_name: &str) -> Listening {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |elapsed| elapsed.as_nanos());
        // Unix socket paths are short (108 bytes on Linux), and the workspace sets a long TMPDIR.
        let dir = std::env::temp_dir().join(format!("s-{}-{nanos}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("directory");
        let socket = dir.join("s");
        let listener = UnixListener::bind(&socket).expect("listen");
        Listening {
            dir,
            socket,
            _listener: listener,
        }
    }

    impl Drop for Listening {
        fn drop(&mut self) {
            std::fs::remove_dir_all(&self.dir).ok();
        }
    }

    #[test]
    fn only_a_real_socket_named_on_a_permission_line_is_nominated() {
        let service = listening("detect");
        let path = service.socket.display();
        let real = service.socket.canonicalize().expect("real path");
        // The shapes of real errors: nix, docker, a plain connect.
        for line in [
            format!("error: cannot connect to socket at '{path}': Permission denied"),
            format!("permission denied while trying to connect to the socket at unix://{path}"),
            format!("connect to {path} failed: Permission denied"),
        ] {
            assert_eq!(refused_socket(&line), Some(real.clone()), "{line}");
        }
        // The same name without the words, a file that is not a socket, a directory, a missing
        // path: output that only looks like a refusal nominates nothing.
        let plain = service.dir.join("plain.txt");
        std::fs::write(&plain, "").expect("file");
        for line in [
            format!("connected to {path} fine"),
            format!("{}: Permission denied", plain.display()),
            format!("{}: Permission denied", service.dir.display()),
            format!("{}/gone.sock: Permission denied", service.dir.display()),
            "/etc/passwd: Permission denied".to_owned(),
            "no path here: Permission denied".to_owned(),
        ] {
            assert_eq!(refused_socket(&line), None, "{line}");
        }
    }

    #[test]
    fn the_ssh_agent_refusal_names_no_path_so_the_environments_socket_is_the_one() {
        let service = listening("ssh");
        let real = service.socket.canonicalize().expect("real path");
        let said = "Could not open a connection to your authentication agent.";
        let auth = Some(service.socket.clone().into_os_string());
        assert_eq!(ssh_agent_refusal(said, auth.clone()), Some(real));
        // Not the words, no variable, or a path that is not a socket: nothing is nominated.
        assert_eq!(ssh_agent_refusal("connected fine", auth), None);
        assert_eq!(ssh_agent_refusal(said, None), None);
        let plain = service.dir.join("plain.txt");
        std::fs::write(&plain, "").expect("file");
        assert_eq!(ssh_agent_refusal(said, Some(plain.into_os_string())), None);
    }

    #[test]
    fn what_a_socket_gives_is_said_for_the_ones_that_matter() {
        let says = |path: &str, word: &str| {
            assert!(
                consequence(Path::new(path)).contains(word),
                "{path}: {word}"
            );
        };
        says(NIX_DAEMON, "nix daemon");
        says("/var/run/docker.sock", "root");
        says("/run/user/1000/ssh-agent.socket", "SSH keys");
        says("/run/user/1000/gnupg/S.gpg-agent", "GPG");
        says("/run/user/1000/bus", "session");
        says("/tmp/odd/thing.sock", "Check what it is");
    }

    #[test]
    fn the_request_is_never_a_rule_and_always_for_a_person() {
        let service = listening("request");
        let approval = request(
            &service.socket.canonicalize().expect("path"),
            "nix-shell -p x",
        );
        assert!(approval.needs_a_person());
        assert_eq!(approval.rule, None, "nothing can save or answer it");
        assert!(
            approval
                .summary
                .contains(&service.socket.to_string_lossy().into_owned())
        );
        assert_eq!(
            approval.input["the command that was refused"],
            "nix-shell -p x"
        );
    }

    fn policy() -> prometheus_policy::Policy {
        prometheus_policy::Policy::new(
            prometheus_policy::Mode::WorkspaceWrite,
            &std::env::temp_dir(),
            true,
        )
        .expect("policy")
    }

    struct Answering(Verdict);

    impl prometheus_agent::Approver for Answering {
        fn approve<'a>(
            &'a self,
            approval: &'a Approval,
        ) -> futures_util::future::BoxFuture<'a, Verdict> {
            assert!(approval.needs_a_person());
            let verdict = self.0.clone();
            Box::pin(async move { verdict })
        }
    }

    fn context_asking(verdict: Verdict) -> Context {
        let mut context = Context::new(policy(), std::env::temp_dir());
        context.asker = prometheus_agent::Asker::new(Arc::new(Answering(verdict)));
        context
    }

    fn refused(socket: &Path) -> Outcome {
        Outcome::error(format!(
            "error: cannot connect to socket at '{}': Permission denied\n[exit code 1]",
            socket.display()
        ))
    }

    #[tokio::test]
    async fn an_allowed_socket_is_allowed_for_the_session_and_the_model_is_told_to_rerun() {
        let service = listening("allow");
        let sockets = Sockets::default();
        let context = context_asking(Verdict::Allow);
        let outcome = offer(&sockets, refused(&service.socket), "nix-shell", &context).await;
        assert!(
            outcome.content.contains("allowed shell commands"),
            "{}",
            outcome.content
        );
        assert!(outcome.content.contains("Run the command again"));
        let real = service.socket.canonicalize().expect("path");
        assert_eq!(sockets.list(), [real]);
        // Settled: a second refusal of it is not asked about.
        let again = offer(&sockets, refused(&service.socket), "nix-shell", &context).await;
        assert!(!again.content.contains("operator"), "{}", again.content);
    }

    #[tokio::test]
    async fn a_declined_socket_is_remembered_and_nothing_is_allowed() {
        let service = listening("decline");
        let sockets = Sockets::default();
        let context = context_asking(Verdict::Deny(None));
        let outcome = offer(&sockets, refused(&service.socket), "x", &context).await;
        assert!(outcome.content.contains("declined"), "{}", outcome.content);
        assert_eq!(sockets.list(), Vec::<PathBuf>::new());
        // Asked once: the second time the approver is not consulted (it would answer Allow).
        let context = context_asking(Verdict::Allow);
        let again = offer(&sockets, refused(&service.socket), "x", &context).await;
        assert_eq!(sockets.list(), Vec::<PathBuf>::new(), "{}", again.content);
    }

    #[tokio::test]
    async fn with_nobody_to_ask_the_answer_is_no_and_the_hint_names_the_flag() {
        let service = listening("nobody");
        let sockets = Sockets::default();
        let context = Context::new(policy(), std::env::temp_dir());
        let outcome = offer(&sockets, refused(&service.socket), "x", &context).await;
        assert!(
            outcome.content.contains("--allow-socket"),
            "{}",
            outcome.content
        );
        assert_eq!(sockets.list(), Vec::<PathBuf>::new());
    }

    #[tokio::test]
    async fn output_that_names_no_socket_is_left_alone() {
        let sockets = Sockets::default();
        let context = context_asking(Verdict::Allow);
        let plain = Outcome::error("cat: /etc/shadow: Permission denied");
        let outcome = offer(&sockets, plain.clone(), "cat /etc/shadow", &context).await;
        assert_eq!(outcome, plain);
        assert_eq!(sockets.list(), Vec::<PathBuf>::new());
    }

    #[tokio::test]
    async fn a_piped_build_that_reports_a_refusal_still_nominates_the_socket() {
        let service = listening("successful");
        let sockets = Sockets::default();
        let context = context_asking(Verdict::Allow);
        // `nix build … | tail` exits 0, so the result is a success that still says the sandbox
        // refused the socket: it is the operator's to settle all the same.
        let successful = Outcome::ok(refused(&service.socket).content);
        let outcome = offer(
            &sockets,
            successful,
            "nix build .#x 2>&1 | tail -5",
            &context,
        )
        .await;
        assert!(
            outcome.content.contains("Run the command again"),
            "{outcome:?}"
        );
        assert_eq!(
            sockets.list(),
            [service.socket.canonicalize().expect("path")]
        );
    }

    #[tokio::test]
    async fn a_reader_printing_a_log_of_a_refusal_nominates_nothing() {
        let service = listening("peek");
        let sockets = Sockets::default();
        let context = context_asking(Verdict::Allow);
        // Reading a log that holds a refusal is not connecting to the socket.
        let printed = Outcome::ok(refused(&service.socket).content);
        for command in [
            "cat build.log",
            "grep -n 'socket' build.log",
            "cd build && cat build.log",
        ] {
            let outcome = offer(&sockets, printed.clone(), command, &context).await;
            assert_eq!(outcome, printed, "{command}");
        }
        assert_eq!(sockets.list(), Vec::<PathBuf>::new());
    }

    #[test]
    fn preapproved_paths_are_canonicalized_and_deduplicated() {
        let service = listening("preapproved");
        let link = service.dir.join("link");
        std::os::unix::fs::symlink(&service.socket, &link).expect("symlink");
        let sockets = Sockets::with(vec![link, service.socket.clone(), service.socket.clone()]);
        assert_eq!(
            sockets.list(),
            [service.socket.canonicalize().expect("path")]
        );
    }

    #[tokio::test]
    async fn a_clone_shares_an_interactive_grant() {
        let service = listening("shared");
        let sockets = Sockets::default();
        let clone = sockets.clone();
        let context = context_asking(Verdict::Allow);
        let outcome = offer(&sockets, refused(&service.socket), "x", &context).await;
        assert!(outcome.content.contains("Run the command again"));
        assert_eq!(clone.list(), sockets.list());
        assert_ne!(clone.list(), Vec::<PathBuf>::new());
    }

    #[test]
    fn only_one_concurrent_request_can_own_a_path() {
        let sockets = Sockets::default();
        let path = Path::new("/run/service.sock");
        assert!(sockets.begin(path));
        assert!(!sockets.begin(path));
        sockets.abandon(path);
        assert!(sockets.begin(path));
        sockets.allow(path.to_owned());
        assert!(!sockets.begin(path));
    }

    #[tokio::test]
    async fn cancelling_the_turn_abandons_the_request_without_granting() {
        struct Never;
        impl prometheus_agent::Approver for Never {
            fn approve<'a>(
                &'a self,
                _approval: &'a Approval,
            ) -> futures_util::future::BoxFuture<'a, Verdict> {
                Box::pin(std::future::pending())
            }
        }

        let service = listening("cancelled");
        let sockets = Sockets::default();
        let mut context = context_asking(Verdict::Allow);
        context.asker = prometheus_agent::Asker::new(Arc::new(Never));
        context.cancel.cancel();
        let refused = refused(&service.socket);
        let outcome = offer(&sockets, refused.clone(), "x", &context).await;
        assert_eq!(outcome, refused);
        assert_eq!(sockets.list(), Vec::<PathBuf>::new());
        assert!(sockets.begin(&service.socket.canonicalize().expect("path")));
    }

    #[test]
    fn displayed_socket_paths_escape_control_characters() {
        assert_eq!(
            shown(Path::new("/tmp/service\nnot-a-note")),
            "/tmp/service\\nnot-a-note"
        );
    }
}
