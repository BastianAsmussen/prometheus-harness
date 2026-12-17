//! Stray-path kernels.
//!
//! A path is a stray edit when it is not covered by the task's touch patterns
//! and not ignored by the stray-edit guard.

/// Whether a single path is a stray edit.
///
/// `covered` marks a path matched by a touch pattern; `ignored` marks a path
/// the guard leaves out.
#[must_use]
pub const fn is_stray(covered: bool, ignored: bool) -> bool {
    !covered && !ignored
}

/// Whether any path over the common prefix length is a stray edit.
#[must_use]
pub const fn any_stray(covered: &[bool], ignored: &[bool]) -> bool {
    let len = common_len(covered, ignored);
    let mut index = 0;
    while index < len {
        if is_stray(covered[index], ignored[index]) {
            return true;
        }
        index += 1;
    }
    false
}

/// Count of stray edits over the common prefix length.
#[must_use]
pub const fn stray_count(covered: &[bool], ignored: &[bool]) -> u32 {
    let len = common_len(covered, ignored);
    let mut count: u32 = 0;
    let mut index = 0;
    while index < len {
        if is_stray(covered[index], ignored[index]) {
            count = count.saturating_add(1);
        }
        index += 1;
    }
    count
}

const fn common_len(a: &[bool], b: &[bool]) -> usize {
    if a.len() < b.len() { a.len() } else { b.len() }
}

#[cfg(test)]
mod tests {
    use super::{any_stray, is_stray, stray_count};

    #[test]
    fn covered_or_ignored_is_not_stray() {
        assert!(!is_stray(true, false));
        assert!(!is_stray(false, true));
        assert!(!is_stray(true, true));
        assert!(is_stray(false, false));
    }

    #[test]
    fn empty_is_clean() {
        assert!(!any_stray(&[], &[]));
        assert_eq!(stray_count(&[], &[]), 0);
    }

    #[test]
    fn any_stray_matches_count() {
        let covered = [true, false, false, true];
        let ignored = [false, true, false, false];
        assert!(any_stray(&covered, &ignored));
        assert_eq!(stray_count(&covered, &ignored), 1);
    }

    #[test]
    fn covered_set_is_monotone() {
        for covered in [false, true] {
            for ignored in [false, true] {
                if is_stray(covered, ignored) {
                    assert!(!is_stray(true, ignored));
                }
            }
        }
    }

    #[test]
    fn ignored_set_is_monotone() {
        for covered in [false, true] {
            for ignored in [false, true] {
                if is_stray(covered, ignored) {
                    assert!(!is_stray(covered, true));
                }
            }
        }
    }

    #[test]
    fn common_prefix_is_used() {
        assert!(!any_stray(&[true], &[false, false]));
        assert_eq!(stray_count(&[true], &[false, false]), 0);
    }
}
