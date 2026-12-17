//! Risk lanes: how costly a change is to undo.
//!
//! Work is sorted by what a mistake costs, not by how sure the model is:
//!
//! - [`Lane::Contained`]: reversible and contained. A bad change costs a revert. The default for
//!   everything the operator has not named.
//! - [`Lane::Wide`]: reversible but wide, such as a shared utility or a schema addition that many
//!   callers touch. It opens only on deterministic evidence.
//! - [`Lane::Closed`]: hard to reverse: migrations, deletions, anything that writes to production
//!   data or moves money. It does not open, whatever the evidence. It is not a high threshold: a
//!   threshold can be adjusted, and a closed lane cannot.
//!
//! [`Lanes`] holds the operator's globs. [`Policy::with_lanes`](crate::Policy::with_lanes) installs
//! them and turns the closed lane into a hard [`ConstraintRule`], so it binds every agent of the
//! session, not only a flow that asks about it. The classifier uses the same glob matching as the
//! constraints, so a lane and a constraint written with the same pattern agree.

use std::path::{Path, PathBuf};

use crate::{ConstraintDecision, ConstraintRule, Severity, command_matches, matches};

/// How costly a change is to undo. Ordered: a larger lane is a riskier one.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub enum Lane {
    /// Reversible and contained.
    #[default]
    Contained,
    /// Reversible but wide.
    Wide,
    /// Hard to reverse. Never opens.
    Closed,
}

impl Lane {
    /// `contained`, `wide` or `closed`.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Contained => "contained",
            Self::Wide => "wide",
            Self::Closed => "closed",
        }
    }

    /// The lane called `name`, case-insensitively.
    #[must_use]
    pub fn parse(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "contained" => Some(Self::Contained),
            "wide" => Some(Self::Wide),
            "closed" => Some(Self::Closed),
            _ => None,
        }
    }
}

/// The operator's lanes: which paths are wide, which paths and commands are closed.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Lanes {
    wide: Vec<String>,
    closed: Vec<String>,
    closed_commands: Vec<String>,
}

impl Lanes {
    /// Lanes from glob lists: `wide` and `closed` match paths (as constraint `paths` do), and
    /// `closed_commands` match shell commands (as constraint `commands` do).
    #[must_use]
    pub const fn new(wide: Vec<String>, closed: Vec<String>, closed_commands: Vec<String>) -> Self {
        Self {
            wide,
            closed,
            closed_commands,
        }
    }

    /// The path globs of the wide lane.
    #[must_use]
    pub fn wide_paths(&self) -> &[String] {
        &self.wide
    }

    /// The path globs of the closed lane.
    #[must_use]
    pub fn closed_paths(&self) -> &[String] {
        &self.closed
    }

    /// The shell command patterns of the closed lane.
    #[must_use]
    pub fn closed_commands(&self) -> &[String] {
        &self.closed_commands
    }

    /// Whether no lane is configured: everything is contained.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.wide.is_empty() && self.closed.is_empty() && self.closed_commands.is_empty()
    }

    /// Whether a closed lane is configured.
    #[must_use]
    pub const fn has_closed(&self) -> bool {
        !self.closed.is_empty() || !self.closed_commands.is_empty()
    }

    /// The lane of `path`, which may be absolute or relative to `workspace`. Closed outranks wide.
    #[must_use]
    pub fn classify(&self, path: &Path, workspace: &Path) -> Lane {
        if Self::hits(&self.closed, path, workspace) {
            Lane::Closed
        } else if Self::hits(&self.wide, path, workspace) {
            Lane::Wide
        } else {
            Lane::Contained
        }
    }

    /// The riskiest lane over `paths`: a change is as risky as the riskiest file in it.
    pub fn classify_all<'a>(
        &self,
        paths: impl IntoIterator<Item = &'a Path>,
        workspace: &Path,
    ) -> Lane {
        paths
            .into_iter()
            .map(|path| self.classify(path, workspace))
            .max()
            .unwrap_or_default()
    }

    /// The first of `paths` that lies in a closed lane.
    pub fn closed_path<'a>(
        &self,
        paths: impl IntoIterator<Item = &'a Path>,
        workspace: &Path,
    ) -> Option<PathBuf> {
        paths
            .into_iter()
            .find(|path| self.classify(path, workspace) == Lane::Closed)
            .map(Path::to_path_buf)
    }

    /// Whether `command` is one the closed lane names.
    #[must_use]
    pub fn command_is_closed(&self, command: &str) -> bool {
        self.closed_commands
            .iter()
            .any(|pattern| command_matches(pattern, command))
    }

    /// The closed lane as a hard constraint, which denies a write to a closed path and a closed
    /// command whoever makes the call. Empty when no closed lane is configured.
    #[must_use]
    pub fn closed_rules(&self) -> Vec<ConstraintRule> {
        if !self.has_closed() {
            return Vec::new();
        }
        vec![ConstraintRule {
            id: "lane-closed".to_owned(),
            text: "This is a closed lane: hard to undo, so it stays shut. The operator opens it \
                   by hand, never an agent."
                .to_owned(),
            severity: Severity::Hard,
            decision: ConstraintDecision::Deny,
            paths: self.closed.clone(),
            commands: self.closed_commands.clone(),
        }]
    }

    fn hits(patterns: &[String], path: &Path, workspace: &Path) -> bool {
        let relative = path.strip_prefix(workspace).ok();
        patterns.iter().any(|pattern| {
            matches(pattern, path) || relative.is_some_and(|inside| matches(pattern, inside))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Access, Decision, Mode, Policy};

    fn lanes() -> Lanes {
        Lanes::new(
            vec!["src/shared/**".to_owned(), "schema/**".to_owned()],
            vec!["**/migrations/**".to_owned(), "*.sql".to_owned()],
            vec!["git push".to_owned()],
        )
    }

    #[test]
    fn a_path_is_classified_by_the_riskiest_lane_that_names_it() {
        let lanes = lanes();
        let ws = Path::new("/ws");
        assert_eq!(
            lanes.classify(Path::new("/ws/src/app.rs"), ws),
            Lane::Contained
        );
        assert_eq!(
            lanes.classify(Path::new("/ws/src/shared/util.rs"), ws),
            Lane::Wide
        );
        assert_eq!(
            lanes.classify(Path::new("src/shared/util.rs"), ws),
            Lane::Wide
        );
        assert_eq!(
            lanes.classify(Path::new("/ws/db/migrations/001.sql"), ws),
            Lane::Closed
        );
        assert_eq!(
            lanes.classify(Path::new("/ws/schema/x.sql"), ws),
            Lane::Closed
        );
    }

    #[test]
    fn a_change_is_as_risky_as_its_riskiest_file() {
        let lanes = lanes();
        let ws = Path::new("/ws");
        let paths = [Path::new("src/a.rs"), Path::new("src/shared/b.rs")];
        assert_eq!(lanes.classify_all(paths, ws), Lane::Wide);
        let paths = [Path::new("src/a.rs"), Path::new("db/migrations/1.sql")];
        assert_eq!(lanes.classify_all(paths, ws), Lane::Closed);
        assert_eq!(lanes.classify_all([], ws), Lane::Contained);
        assert_eq!(
            lanes.closed_path(paths, ws),
            Some(PathBuf::from("db/migrations/1.sql"))
        );
    }

    #[test]
    fn no_lanes_means_everything_is_contained_and_no_rule() {
        let none = Lanes::default();
        assert!(none.is_empty() && !none.has_closed());
        assert_eq!(
            none.classify(Path::new("/ws/migrations/1.sql"), Path::new("/ws")),
            Lane::Contained
        );
        assert_eq!(none.closed_rules(), []);
    }

    #[test]
    fn lanes_parse_by_name() {
        assert_eq!(Lane::parse(" Closed "), Some(Lane::Closed));
        assert_eq!(Lane::parse("wide"), Some(Lane::Wide));
        assert_eq!(Lane::parse("huge"), None);
        assert!(Lane::Closed > Lane::Wide && Lane::Wide > Lane::Contained);
    }

    #[test]
    fn a_closed_lane_denies_writes_and_commands_for_every_clone_of_the_policy() {
        let dir = tempfile::tempdir().expect("dir");
        std::fs::create_dir_all(dir.path().join("db/migrations")).expect("tree");
        let policy = Policy::new(Mode::WorkspaceWrite, dir.path(), true)
            .expect("policy")
            .with_lanes(lanes());
        let migration = policy.workspace().join("db/migrations/001.sql");
        assert!(matches!(
            policy.decide(&Access::write(migration)),
            Decision::Deny(reason) if reason.contains("closed lane")
        ));
        assert!(matches!(
            policy.decide(&Access::command("git push origin main".to_owned())),
            Decision::Deny(_)
        ));
        // A subagent's policy, rooted at its own checkout, carries the lane.
        let sub = policy.read_only();
        assert_eq!(sub.lanes(), policy.lanes());
        let wide = policy.workspace().join("src/shared/util.rs");
        assert_eq!(policy.decide(&Access::write(wide)), Decision::Allow);
    }

    fn closed(patterns: &[&str]) -> Lanes {
        Lanes::new(
            Vec::new(),
            patterns
                .iter()
                .map(|pattern| (*pattern).to_owned())
                .collect(),
            Vec::new(),
        )
    }

    #[test]
    fn changing_the_lanes_reaches_every_clone_at_once_and_back() {
        let dir = tempfile::tempdir().expect("dir");
        let policy = Policy::new(Mode::WorkspaceWrite, dir.path(), true).expect("policy");
        let sub = policy.read_only();
        let tree = policy.rooted_at(dir.path()).expect("rooted");
        let file = policy.workspace().join("db/schema.sql");
        let write = || Access::write(file.clone());
        let push = || Access::command("git push origin main");
        for each in [&policy, &tree] {
            assert_eq!(each.decide(&write()), Decision::Allow, "no lane yet");
        }
        assert_eq!(sub.decide(&push()), Decision::Allow);
        // A pattern added on the parent is a denial for the clones from their next call.
        policy.set_lanes(Lanes::new(
            Vec::new(),
            vec!["*.sql".to_owned()],
            vec!["git push".to_owned()],
        ));
        assert!(matches!(
            tree.decide(&write()),
            Decision::Deny(reason) if reason.contains("closed lane")
        ));
        assert!(
            matches!(sub.decide(&push()), Decision::Deny(_)),
            "a read-only subagent's policy has it too"
        );
        assert_eq!(sub.lanes().closed_paths(), ["*.sql"]);
        // And one taken away, from a clone, is allowed again for all of them.
        tree.set_lanes(Lanes::default());
        assert_eq!(policy.decide(&write()), Decision::Allow);
        assert_eq!(sub.decide(&push()), Decision::Allow);
        assert_eq!(sub.lanes(), Lanes::default());
    }

    #[test]
    fn swapping_lanes_keeps_the_operators_constraints_and_lists_both() {
        let dir = tempfile::tempdir().expect("dir");
        let mine = ConstraintRule {
            id: "C1".to_owned(),
            text: "Do not touch the lockfile.".to_owned(),
            severity: crate::Severity::Hard,
            decision: crate::ConstraintDecision::Deny,
            paths: vec!["Cargo.lock".to_owned()],
            commands: Vec::new(),
        };
        let policy = Policy::new(Mode::WorkspaceWrite, dir.path(), true)
            .expect("policy")
            .with_lanes(closed(&["*.sql"]))
            .with_constraints(vec![mine.clone()]);
        let lock = Access::write(policy.workspace().join("Cargo.lock"));
        let sql = Access::write(policy.workspace().join("a.sql"));
        assert!(
            matches!(policy.decide(&lock), Decision::Deny(_)),
            "the order of the builders does not matter"
        );
        assert!(matches!(policy.decide(&sql), Decision::Deny(_)));
        policy.set_lanes(closed(&["*.db"]));
        assert!(
            matches!(policy.decide(&lock), Decision::Deny(_)),
            "the operator's rule stays"
        );
        assert_eq!(
            policy.decide(&sql),
            Decision::Allow,
            "the old lane pattern is gone"
        );
        assert_eq!(policy.constraints(), [mine]);
        let all = policy.effective_constraints();
        assert_eq!(all.len(), 2);
        assert_eq!(
            (all[0].id.as_str(), all[1].id.as_str()),
            ("C1", "lane-closed")
        );
        // Replacing the constraints leaves the lane as it is.
        policy.set_constraints(Vec::new());
        assert_eq!(policy.decide(&lock), Decision::Allow);
        assert!(matches!(
            policy.decide(&Access::write(policy.workspace().join("x.db"))),
            Decision::Deny(_)
        ));
    }

    #[test]
    fn a_write_inside_a_worktree_under_git_is_not_a_write_to_gits_state() {
        let dir = tempfile::tempdir().expect("dir");
        let tree = dir.path().join(".git/prometheus-worktrees/unit-1");
        std::fs::create_dir_all(tree.join("src")).expect("tree");
        let policy = Policy::new(Mode::WorkspaceWrite, dir.path(), true).expect("policy");
        let rooted = policy.rooted_at(&tree).expect("rooted");
        let file = rooted.workspace().join("src/a.rs");
        assert_eq!(rooted.decide(&Access::write(file)), Decision::Allow);
        // The checkout's own `.git` pointer is still git's internal state.
        let pointer = rooted.workspace().join(".git");
        assert!(matches!(
            rooted.decide(&Access::write(pointer)),
            Decision::Ask(_)
        ));
    }
}
