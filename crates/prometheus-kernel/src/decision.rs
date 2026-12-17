//! Permission decision kernels.
//!
//! The write and read decisions depend only on the permission mode and the
//! class of the target path. Constraint effects, allowlist matches and approved
//! rules are then folded in as monotone adjustments: they can tighten a
//! decision or turn an `Ask` into an `Allow`, but never bypass a `Deny`.

/// Permission mode in effect for a call.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Mode {
    /// Only reads are permitted.
    ReadOnly,
    /// Reads are permitted and writes are confined to the workspace.
    WorkspaceWrite,
    /// Reads and writes are permitted everywhere.
    Unrestricted,
}

/// Outcome of a permission decision. Ordered from most to least permissive.
#[derive(Clone, Copy, PartialEq, Eq, Debug, PartialOrd, Ord)]
pub enum Decision {
    /// The call may run without asking.
    Allow,
    /// The call requires operator approval.
    Ask,
    /// The call is refused.
    Deny,
}

/// Class of a write target path.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum PathClass {
    /// Session scratch space, writable in every mode.
    Scratch,
    /// Inside the workspace.
    Inside,
    /// Outside the workspace.
    Outside,
    /// Inside the repository's `.git` directory.
    Git,
    /// A credential or other sensitive path.
    Sensitive,
}

/// Effect a matched permission constraint imposes on a decision.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ConstraintEffect {
    /// Escalate to `Ask`.
    Ask,
    /// Escalate to `Deny`.
    Deny,
}

/// Decide a write to a path of the given class in the given mode.
///
/// Scratch is always allowed. In `ReadOnly` every other class is denied. In
/// `WorkspaceWrite` only `Inside` is allowed and the remaining classes ask. In
/// `Unrestricted` every class is allowed.
#[must_use]
pub fn write_decision(mode: Mode, class: PathClass) -> Decision {
    if class == PathClass::Scratch || mode == Mode::Unrestricted {
        return Decision::Allow;
    }
    match mode {
        Mode::ReadOnly => Decision::Deny,
        Mode::WorkspaceWrite => match class {
            PathClass::Inside => Decision::Allow,
            PathClass::Outside | PathClass::Git | PathClass::Sensitive | PathClass::Scratch => {
                Decision::Ask
            }
        },
        Mode::Unrestricted => Decision::Allow,
    }
}

/// Decide a read of a path, given whether it lies outside the workspace.
///
/// Reads outside the workspace ask for approval in every mode except
/// `Unrestricted`; all other reads are allowed.
#[must_use]
pub fn read_decision(mode: Mode, outside: bool) -> Decision {
    if outside && mode != Mode::Unrestricted {
        Decision::Ask
    } else {
        Decision::Allow
    }
}

/// Fold a slice of constraint effects into a base decision.
///
/// The result is the strictest of the base decision and every effect: `Deny`
/// wins over `Ask`, which wins over `Allow`. Effects can only tighten.
#[must_use]
pub fn tighten_decision(base: Decision, effects: &[ConstraintEffect]) -> Decision {
    let mut result = base;
    for effect in effects {
        let step = match effect {
            ConstraintEffect::Ask => Decision::Ask,
            ConstraintEffect::Deny => Decision::Deny,
        };
        result = stricter(result, step);
    }
    result
}

/// Apply an allowlist mismatch: an `Allow` becomes `Ask`.
///
/// `Ask` and `Deny` are unchanged, and a covered call (not `off_list`) is
/// unchanged entirely.
#[must_use]
pub fn apply_allowlist(base: Decision, off_list: bool) -> Decision {
    if off_list && base == Decision::Allow {
        Decision::Ask
    } else {
        base
    }
}

/// Apply an approved rule: an `Ask` covered by the rule becomes `Allow`.
///
/// `Allow`, `Deny` and uncovered calls are unchanged.
#[must_use]
pub fn apply_approved_rule(base: Decision, covered: bool) -> Decision {
    if covered && base == Decision::Ask {
        Decision::Allow
    } else {
        base
    }
}

/// Return the stricter of two decisions.
#[must_use]
pub fn stricter(a: Decision, b: Decision) -> Decision {
    if a >= b { a } else { b }
}

#[cfg(test)]
mod tests {
    use super::{
        ConstraintEffect, Decision, Mode, PathClass, apply_allowlist, apply_approved_rule,
        read_decision, stricter, tighten_decision, write_decision,
    };

    const CLASSES: [PathClass; 5] = [
        PathClass::Scratch,
        PathClass::Inside,
        PathClass::Outside,
        PathClass::Git,
        PathClass::Sensitive,
    ];

    #[test]
    fn mode_ordering_for_every_path_class() {
        let modes = [Mode::ReadOnly, Mode::WorkspaceWrite, Mode::Unrestricted];
        for class in CLASSES {
            let mut previous = Decision::Deny;
            for mode in modes {
                let current = write_decision(mode, class);
                assert!(current <= previous, "looser mode must not be stricter");
                previous = current;
            }
        }
    }

    #[test]
    fn scratch_is_allowed_in_every_mode() {
        for mode in [Mode::ReadOnly, Mode::WorkspaceWrite, Mode::Unrestricted] {
            assert_eq!(write_decision(mode, PathClass::Scratch), Decision::Allow);
        }
    }

    #[test]
    fn read_only_denies_every_other_class() {
        for class in [
            PathClass::Inside,
            PathClass::Outside,
            PathClass::Git,
            PathClass::Sensitive,
        ] {
            assert_eq!(write_decision(Mode::ReadOnly, class), Decision::Deny);
        }
    }

    #[test]
    fn workspace_write_class_table() {
        assert_eq!(
            write_decision(Mode::WorkspaceWrite, PathClass::Inside),
            Decision::Allow
        );
        for class in [PathClass::Outside, PathClass::Git, PathClass::Sensitive] {
            assert_eq!(write_decision(Mode::WorkspaceWrite, class), Decision::Ask);
        }
    }

    #[test]
    fn unrestricted_allows_every_class() {
        for class in CLASSES {
            assert_eq!(write_decision(Mode::Unrestricted, class), Decision::Allow);
        }
    }

    #[test]
    fn read_outside_asks_except_when_unrestricted() {
        for mode in [Mode::ReadOnly, Mode::WorkspaceWrite] {
            assert_eq!(read_decision(mode, true), Decision::Ask);
        }
        assert_eq!(read_decision(Mode::Unrestricted, true), Decision::Allow);
    }

    #[test]
    fn read_inside_is_always_allowed() {
        for mode in [Mode::ReadOnly, Mode::WorkspaceWrite, Mode::Unrestricted] {
            assert_eq!(read_decision(mode, false), Decision::Allow);
        }
    }

    #[test]
    fn constraints_never_loosen() {
        let all = [Decision::Allow, Decision::Ask, Decision::Deny];
        let effects = [ConstraintEffect::Ask, ConstraintEffect::Deny];
        for base in all {
            assert_eq!(tighten_decision(base, &[]), base);
            for first in effects {
                let once = tighten_decision(base, &[first]);
                assert!(once >= base);
                for second in effects {
                    let twice = tighten_decision(base, &[first, second]);
                    assert!(twice >= once);
                    assert!(twice >= base);
                }
            }
        }
    }

    #[test]
    fn deny_is_preserved() {
        let both = [ConstraintEffect::Ask, ConstraintEffect::Deny];
        assert_eq!(tighten_decision(Decision::Deny, &both), Decision::Deny);
        assert_eq!(tighten_decision(Decision::Allow, &both), Decision::Deny);
    }

    #[test]
    fn ask_effect_wins_over_allow() {
        assert_eq!(
            tighten_decision(Decision::Allow, &[ConstraintEffect::Ask]),
            Decision::Ask
        );
    }

    #[test]
    fn tighten_is_order_independent_and_idempotent() {
        let ab = [ConstraintEffect::Ask, ConstraintEffect::Deny];
        let ba = [ConstraintEffect::Deny, ConstraintEffect::Ask];
        let all = [Decision::Allow, Decision::Ask, Decision::Deny];
        for base in all {
            let one = tighten_decision(base, &ab);
            let two = tighten_decision(base, &ba);
            assert_eq!(one, two);
            assert_eq!(tighten_decision(one, &ab), one);
        }
    }

    #[test]
    fn allowlist_never_bypasses_deny_or_ask() {
        assert_eq!(apply_allowlist(Decision::Deny, true), Decision::Deny);
        assert_eq!(apply_allowlist(Decision::Ask, true), Decision::Ask);
        assert_eq!(apply_allowlist(Decision::Allow, true), Decision::Ask);
        assert_eq!(apply_allowlist(Decision::Allow, false), Decision::Allow);
        assert_eq!(apply_allowlist(Decision::Deny, false), Decision::Deny);
    }

    #[test]
    fn approved_rule_never_bypasses_deny() {
        assert_eq!(apply_approved_rule(Decision::Deny, true), Decision::Deny);
        assert_eq!(apply_approved_rule(Decision::Ask, true), Decision::Allow);
        assert_eq!(apply_approved_rule(Decision::Allow, true), Decision::Allow);
        assert_eq!(apply_approved_rule(Decision::Ask, false), Decision::Ask);
    }

    #[test]
    fn stricter_is_max() {
        let all = [Decision::Allow, Decision::Ask, Decision::Deny];
        for a in all {
            for b in all {
                assert_eq!(stricter(a, b), a.max(b));
                assert_eq!(stricter(a, b), stricter(b, a));
            }
        }
    }
}
