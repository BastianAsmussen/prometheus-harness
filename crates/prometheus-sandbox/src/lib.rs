//! Linux sandboxing for Prometheus tool processes.
//!
//! The harness never restricts its own multithreaded process. To run a command sandboxed, it
//! re-executes its own binary with the hidden `sandbox-exec` subcommand. That process calls
//! [`restrict_current_thread`] while it is still single-threaded, then `exec`s the command.
//! Landlock rules and the seccomp filter survive `exec` and are inherited by every child process.
//!
//! - **Files:** Landlock limits writes to the policy's write paths.
//! - **Unix sockets:** on Landlock ABI 9 and later, connecting to a socket that has a path is
//!   refused unless the policy names it, as the nix daemon's or an agent's. Only exact socket
//!   files can be named, and a name that is missing or is not a socket is ignored.
//! - **Network:** when denied, Landlock refuses TCP `bind` and `connect` (ABI 4+), and a seccomp
//!   filter refuses to create any socket other than a Unix socket, which also covers UDP, raw
//!   and packet sockets. It refuses `io_uring_setup` too, because `io_uring` can open sockets
//!   without the `socket` system call. Refused calls fail with `EACCES` ("Permission denied").

use std::fmt;
use std::path::PathBuf;

/// What a sandboxed command may touch.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Policy {
    /// Directories (or files) beneath which the command may read and execute.
    pub read: Vec<PathBuf>,
    /// Directories (or files) beneath which the command may also write, create, rename and delete.
    pub write: Vec<PathBuf>,
    /// Deny network access: no TCP, UDP or raw sockets. A Unix socket may still be created, but on
    /// Landlock ABI 9 and later connecting to one with a path needs it in `sockets`.
    pub deny_network: bool,
    /// Unix sockets, by path, that the command may connect to. On a kernel with Landlock ABI 9
    /// or later, connecting to a socket that has a path is refused unless a rule allows it
    /// (`LANDLOCK_ACCESS_FS_RESOLVE_UNIX`), beneath the writable directories or here: the nix
    /// daemon, an agent or a bus are out of reach until named. Each must be the socket file
    /// itself: a directory would open every socket in it, so it is ignored, as is a path that
    /// does not exist (a socket-activated service has none until it is started).
    pub sockets: Vec<PathBuf>,
}

/// How much of a [`Policy`] the running kernel enforces.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Enforcement {
    /// Every requested restriction is in force.
    Full,
    /// Some restrictions are in force; the kernel or architecture lacks the rest.
    Partial,
    /// Nothing is enforced: Landlock is not built into the kernel or not enabled.
    None,
}

/// The outcome of applying a [`Policy`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Report {
    /// How much of the policy is enforced.
    pub enforcement: Enforcement,
    /// The Landlock ABI version in use, or `None` when Landlock is unavailable.
    pub abi: Option<i32>,
    /// Whether the seccomp network filter is installed. Always `false` when network is allowed.
    pub network_filter: bool,
    /// Whether `no_new_privs` is set, so setuid binaries cannot regain privileges.
    pub no_new_privs: bool,
}

impl fmt::Display for Report {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let enforcement = match self.enforcement {
            Enforcement::Full => "full",
            Enforcement::Partial => "partial",
            Enforcement::None => "none",
        };
        write!(f, "enforcement: {enforcement}, landlock abi: ")?;
        match self.abi {
            Some(abi) => write!(f, "{abi}")?,
            None => f.write_str("unavailable")?,
        }
        write!(
            f,
            ", network filter: {}, no_new_privs: {}",
            if self.network_filter { "on" } else { "off" },
            self.no_new_privs
        )
    }
}

impl Report {
    /// The report in its [`Display`](fmt::Display) form, as `sandbox-exec --report` prints it,
    /// anywhere in `text`; `None` when there is none.
    #[must_use]
    pub fn parse(text: &str) -> Option<Self> {
        let rest = &text[text.find("enforcement: ")? + "enforcement: ".len()..];
        let (enforcement, rest) = rest.split_once(", landlock abi: ")?;
        let enforcement = match enforcement {
            "full" => Enforcement::Full,
            "partial" => Enforcement::Partial,
            "none" => Enforcement::None,
            _ => return None,
        };
        let (abi, rest) = rest.split_once(", network filter: ")?;
        let (filter, rest) = rest.split_once(", no_new_privs: ")?;
        Some(Self {
            enforcement,
            abi: abi.parse().ok(),
            network_filter: filter == "on",
            no_new_privs: rest.trim_start().starts_with("true"),
        })
    }

    /// What the kernel's Landlock version cannot enforce, in words, for the operator: nothing
    /// for a kernel with every right this build asks for. Rights come with ABI versions:
    /// truncating files with 3, TCP rules with 4, abstract unix sockets with 6, unix sockets
    /// with a path with 9.
    #[must_use]
    pub fn gaps(&self) -> Vec<&'static str> {
        let Some(abi) = self.abi else {
            return Vec::new();
        };
        let mut gaps = Vec::new();
        if abi < 3 {
            gaps.push("truncating files outside the writable paths is not blocked");
        }
        if abi < 4 {
            gaps.push("TCP rules are not available (the network filter does the work)");
        }
        if abi < 6 {
            gaps.push("abstract unix sockets, such as a desktop bus, are reachable");
        }
        if abi < 9 {
            gaps.push("unix sockets with a path, such as the nix daemon's, are reachable");
        }
        gaps
    }
}

/// Why a [`Policy`] could not be applied.
#[derive(Debug)]
pub struct Error {
    message: String,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for Error {}

#[cfg(target_os = "linux")]
pub use linux::restrict_current_thread;

#[cfg(target_os = "linux")]
mod linux {
    use std::collections::BTreeMap;

    use landlock::{
        ABI, Access, AccessFs, AccessNet, LandlockStatus, Ruleset, RulesetAttr, RulesetCreatedAttr,
        RulesetError, RulesetStatus, Scope, path_beneath_rules,
    };
    use seccompiler::{
        BpfProgram, SeccompAction, SeccompCmpArgLen, SeccompCmpOp, SeccompCondition, SeccompFilter,
        SeccompRule, TargetArch,
    };

    use super::{Enforcement, Error, Policy, Report};

    /// The newest ABI this build understands. Older kernels get a best-effort subset, which the
    /// returned [`Report`] states.
    const TARGET_ABI: ABI = ABI::V9;

    impl From<RulesetError> for Error {
        fn from(error: RulesetError) -> Self {
            Self {
                message: format!("landlock: {error}"),
            }
        }
    }

    /// Restricts the calling thread, and every process it later `exec`s or spawns, to `policy`.
    ///
    /// Call this only from a single-threaded process, immediately before `exec`: Landlock and
    /// seccomp apply to the calling thread, and other threads would stay unrestricted.
    ///
    /// # Errors
    ///
    /// Returns an error when the ruleset cannot be built, for example because a policy path does
    /// not exist, or when the kernel rejects the network filter. A kernel without Landlock is not
    /// an error: the report says [`Enforcement::None`].
    pub fn restrict_current_thread(policy: &Policy) -> Result<Report, Error> {
        // Abstract unix sockets belong to a network namespace, not to a path, so no filesystem
        // rule covers them: without this scope the command could reach a desktop bus or another
        // service that listens on one. (Kernels before Landlock ABI 6 cannot scope them.)
        let mut ruleset = Ruleset::default()
            .handle_access(AccessFs::from_all(TARGET_ABI))?
            .scope(Scope::AbstractUnixSocket)?;
        if policy.deny_network {
            ruleset = ruleset.handle_access(AccessNet::BindTcp | AccessNet::ConnectTcp)?;
        }
        let status = ruleset
            .create()?
            .add_rules(path_beneath_rules(
                &policy.read,
                AccessFs::from_read(TARGET_ABI),
            ))?
            .add_rules(path_beneath_rules(
                &policy.write,
                AccessFs::from_all(TARGET_ABI),
            ))?
            .add_rules(path_beneath_rules(
                &socket_files(&policy.sockets),
                AccessFs::ResolveUnix,
            ))?
            .restrict_self()?;

        let mut enforcement = match status.ruleset {
            RulesetStatus::FullyEnforced => Enforcement::Full,
            RulesetStatus::PartiallyEnforced => Enforcement::Partial,
            RulesetStatus::NotEnforced => Enforcement::None,
        };
        let abi = match status.landlock {
            LandlockStatus::Available { effective_abi, .. } => Some(effective_abi as i32),
            LandlockStatus::NotEnabled | LandlockStatus::NotImplemented => None,
        };
        let network_filter = policy.deny_network && install_network_filter()?;
        if policy.deny_network && !network_filter && enforcement == Enforcement::Full {
            enforcement = Enforcement::Partial;
        }
        Ok(Report {
            enforcement,
            abi,
            network_filter,
            no_new_privs: status.no_new_privs,
        })
    }

    /// The canonical paths in `named` that still name socket files. A directory, a missing path
    /// and a file that is not a socket are left out, so a stale name neither widens what is
    /// allowed nor fails the whole policy (which would leave the shell unsandboxed). A path whose
    /// target changed since it was approved is left out too: otherwise replacing an allowed
    /// socket with a symlink could turn its grant into one for a different socket.
    pub fn socket_files(named: &[std::path::PathBuf]) -> Vec<std::path::PathBuf> {
        use std::os::unix::fs::FileTypeExt as _;
        named
            .iter()
            .filter_map(|path| {
                let real = path.canonicalize().ok()?;
                if &real != path {
                    return None;
                }
                std::fs::metadata(&real)
                    .is_ok_and(|meta| meta.file_type().is_socket())
                    .then_some(real)
            })
            .collect()
    }

    /// Installs the seccomp filter that refuses non-Unix sockets and `io_uring`. Returns `false`
    /// when this architecture has no filter support.
    fn install_network_filter() -> Result<bool, Error> {
        let Ok(arch) = TargetArch::try_from(std::env::consts::ARCH) else {
            return Ok(false);
        };
        let error = |stage: &str, detail: &dyn std::fmt::Display| Error {
            message: format!("seccomp: cannot {stage} the network filter: {detail}"),
        };
        let not_unix = SeccompRule::new(vec![
            SeccompCondition::new(
                0,
                SeccompCmpArgLen::Dword,
                SeccompCmpOp::Ne,
                libc::AF_UNIX as u64,
            )
            .map_err(|detail| error("build", &detail))?,
        ])
        .map_err(|detail| error("build", &detail))?;
        let rules = BTreeMap::from([
            (libc::SYS_socket, vec![not_unix.clone()]),
            (libc::SYS_socketpair, vec![not_unix]),
            // An empty rule list matches every call.
            (libc::SYS_io_uring_setup, Vec::new()),
        ]);
        let filter = SeccompFilter::new(
            rules,
            SeccompAction::Allow,
            SeccompAction::Errno(libc::EACCES as u32),
            arch,
        )
        .map_err(|detail| error("build", &detail))?;
        let program = BpfProgram::try_from(filter).map_err(|detail| error("compile", &detail))?;
        seccompiler::apply_filter(&program).map_err(|detail| error("install", &detail))?;
        Ok(true)
    }
}

/// Landlock and seccomp are Linux-only. Elsewhere nothing is enforced, and the report says so.
///
/// # Errors
///
/// Never fails; the signature matches the Linux implementation.
#[cfg(not(target_os = "linux"))]
pub const fn restrict_current_thread(_policy: &Policy) -> Result<Report, Error> {
    Ok(Report {
        enforcement: Enforcement::None,
        abi: None,
        network_filter: false,
        no_new_privs: false,
    })
}

#[cfg(test)]
mod report_tests {
    use super::*;

    #[test]
    fn a_report_parses_back_from_what_sandbox_exec_prints() {
        for report in [
            Report {
                enforcement: Enforcement::Full,
                abi: Some(9),
                network_filter: true,
                no_new_privs: true,
            },
            Report {
                enforcement: Enforcement::Partial,
                abi: Some(5),
                network_filter: false,
                no_new_privs: true,
            },
            Report {
                enforcement: Enforcement::None,
                abi: None,
                network_filter: false,
                no_new_privs: false,
            },
        ] {
            let printed = format!("prometheus: sandbox {report}\n");
            assert_eq!(Report::parse(&printed), Some(report), "{printed}");
        }
        assert_eq!(Report::parse("sandbox-exec failed"), None);
        assert_eq!(Report::parse("enforcement: odd, landlock abi: 1"), None);
    }

    #[test]
    fn what_an_older_kernel_cannot_enforce_is_named_by_abi() {
        let at = |abi| Report {
            enforcement: Enforcement::Partial,
            abi: Some(abi),
            network_filter: true,
            no_new_privs: true,
        };
        assert_eq!(at(2).gaps().len(), 4);
        assert_eq!(at(5).gaps().len(), 2);
        assert!(at(5).gaps()[0].contains("abstract unix sockets"));
        assert_eq!(at(8).gaps().len(), 1);
        assert!(at(8).gaps()[0].contains("unix sockets with a path"));
        assert_eq!(at(9).gaps(), Vec::<&str>::new());
    }
}

#[cfg(all(test, target_os = "linux"))]
mod kernel_tests {
    use std::os::unix::net::{UnixListener, UnixStream};
    use std::path::PathBuf;

    use super::*;

    /// A directory of the test's own, with a socket in it that something listens on.
    struct Listening {
        dir: PathBuf,
        socket: PathBuf,
        _listener: UnixListener,
    }

    impl Listening {
        fn new(name: &str) -> Self {
            let nanos = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |elapsed| elapsed.as_nanos());
            let dir =
                std::env::temp_dir().join(format!("sandbox-{name}-{}-{nanos}", std::process::id()));
            std::fs::create_dir_all(&dir).expect("directory");
            let socket = dir.join("s");
            let listener = UnixListener::bind(&socket).expect("listen");
            Self {
                dir,
                socket,
                _listener: listener,
            }
        }
    }

    impl Drop for Listening {
        fn drop(&mut self) {
            std::fs::remove_dir_all(&self.dir).ok();
        }
    }

    /// Connects to `socket` from a thread restricted by `policy`: the restriction lasts as long
    /// as that thread, so the test process is left alone. `None` when the kernel's Landlock is
    /// older than ABI 9, which has no right for it, so nothing is refused and nothing is tested.
    fn connect_under(policy: Policy, socket: PathBuf) -> Option<std::io::Result<UnixStream>> {
        std::thread::spawn(move || {
            let report = restrict_current_thread(&policy).expect("the policy applies");
            if report.abi.is_none_or(|abi| abi < 9) {
                eprintln!(
                    "skipped: this kernel's Landlock has no right for unix sockets (ABI {:?})",
                    report.abi
                );
                return None;
            }
            Some(UnixStream::connect(socket))
        })
        .join()
        .expect("thread")
    }

    fn reading_everywhere(sockets: Vec<PathBuf>) -> Policy {
        Policy {
            read: vec![PathBuf::from("/")],
            sockets,
            ..Policy::default()
        }
    }

    #[test]
    fn a_socket_with_a_path_is_refused_until_it_is_named() {
        let listening = Listening::new("named");
        let Some(refused) = connect_under(reading_everywhere(Vec::new()), listening.socket.clone())
        else {
            return;
        };
        assert_eq!(
            refused.expect_err("refused").kind(),
            std::io::ErrorKind::PermissionDenied
        );
        let allowed = connect_under(
            reading_everywhere(vec![listening.socket.clone()]),
            listening.socket.clone(),
        )
        .expect("the same kernel");
        assert!(allowed.is_ok(), "{allowed:?}");
    }

    #[test]
    fn a_directory_or_a_missing_path_allows_nothing_and_breaks_nothing() {
        let listening = Listening::new("ignored");
        // The directory holds the socket, and would open it if it counted; the other path is
        // one a socket-activated service has not created yet.
        let named = vec![listening.dir.clone(), listening.dir.join("not-yet")];
        let Some(refused) = connect_under(reading_everywhere(named), listening.socket.clone())
        else {
            return;
        };
        assert_eq!(
            refused.expect_err("still refused").kind(),
            std::io::ErrorKind::PermissionDenied
        );
    }

    #[test]
    fn only_canonical_socket_files_are_kept() {
        let listening = Listening::new("kept");
        let link = listening.dir.join("link");
        std::os::unix::fs::symlink(&listening.socket, &link).expect("symlink");
        let plain = listening.dir.join("plain");
        std::fs::write(&plain, "").expect("file");
        let kept = linux::socket_files(&[
            listening.socket.clone(),
            link,
            plain,
            listening.dir.clone(),
            listening.dir.join("missing"),
        ]);
        let real = listening.socket.canonicalize().expect("real path");
        assert_eq!(kept, [real]);
    }

    #[test]
    fn a_grant_cannot_be_redirected_to_another_socket() {
        let approved = Listening::new("approved");
        let other = Listening::new("other");
        let path = approved.socket.clone();
        assert_eq!(
            linux::socket_files(std::slice::from_ref(&path)),
            std::slice::from_ref(&path)
        );

        std::fs::remove_file(&path).expect("remove the approved socket");
        std::os::unix::fs::symlink(&other.socket, &path).expect("replace it with a symlink");

        assert_eq!(linux::socket_files(&[path]), Vec::<PathBuf>::new());
    }
}
