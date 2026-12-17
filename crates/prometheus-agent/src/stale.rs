//! Files the model read that changed on disk since: one note before the operator's next prompt.
//!
//! The model's picture of a file is the text it read. A person saving in an editor, `git
//! checkout`, a formatter or a command the model ran all change the file underneath that picture,
//! and the model finds out only when an edit is refused (or never, when it reasons from a file it
//! is not editing). [`changes`] compares what was read with what is on disk and [`note`] words the
//! difference, so the news arrives with the prompt that may depend on it.
//!
//! Only a change to the content counts: a file whose modification time moved but whose hash did
//! not (a `touch`, a checkout of the same text) is unchanged. A large file (over a megabyte) is
//! compared by its modification time first, which costs a stat instead of a read. The agent's own `edit` and `write`
//! record a stamp of what they wrote, so they never show up here. A change already reported is
//! not reported again unless the file changes again.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

use crate::FileStamp;

/// The most files a note names; the rest are counted.
const NAMED: usize = 8;

/// The most files looked at in one pass, so a session that read thousands costs a bounded stat
/// per prompt.
const CHECKED: usize = 400;

/// A file up to this size is always hashed: the time of its last change is too coarse to trust
/// (a rewrite within a few milliseconds of the read keeps the same time), and hashing a source
/// file costs less than the stat.
const SMALL: u64 = 1024 * 1024;

/// A file larger than this is not hashed for a note: a moved modification time is the news.
const HASHED: u64 = 8 * 1024 * 1024;

/// What was recorded of a file when it was read.
#[derive(Debug, Clone)]
pub struct Seen {
    path: PathBuf,
    modified: Option<SystemTime>,
    hash: [u8; 32],
}

/// The recorded state of every file read, for [`changes`] to take to a blocking thread without
/// copying the text each stamp keeps.
#[must_use]
pub fn snapshot(reads: &HashMap<PathBuf, FileStamp>) -> Vec<Seen> {
    let mut seen: Vec<Seen> = reads
        .iter()
        .map(|(path, stamp)| Seen {
            path: path.clone(),
            modified: stamp.modified,
            hash: stamp.hash,
        })
        .collect();
    seen.sort_by(|a, b| a.path.cmp(&b.path));
    seen.truncate(CHECKED);
    seen
}

/// How a file differs from what was read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum State {
    /// Its content is not what was read; the hash is of what is there now.
    Edited([u8; 32]),
    /// It no longer exists (or cannot be read).
    Gone,
}

/// The files in `seen` that differ from disk now and that `told` does not already hold the same
/// news for, in path order. `told` is updated: it keeps what it was told about each file that is
/// still different, and forgets a file that is back as it was read.
pub fn changes(seen: &[Seen], told: &mut HashMap<PathBuf, State>) -> Vec<(PathBuf, State)> {
    let mut found = Vec::new();
    for file in seen {
        match state_of(file) {
            None => {
                told.remove(&file.path);
            }
            Some(state) => {
                if told.get(&file.path) != Some(&state) {
                    told.insert(file.path.clone(), state);
                    found.push((file.path.clone(), state));
                }
            }
        }
    }
    found
}

/// `None` when the file is as it was read.
fn state_of(file: &Seen) -> Option<State> {
    let Ok(metadata) = std::fs::metadata(&file.path) else {
        return Some(State::Gone);
    };
    if !metadata.is_file() {
        return Some(State::Gone);
    }
    if metadata.len() > SMALL
        && file.modified.is_some()
        && metadata.modified().ok() == file.modified
    {
        return None;
    }
    if metadata.len() > HASHED {
        // Too big to hash for a note: the moved time is the news, and the hash is the file's
        // length, so a second pass about the same state stays quiet.
        let mut stand_in = [0_u8; 32];
        stand_in[..8].copy_from_slice(&metadata.len().to_le_bytes());
        return Some(State::Edited(stand_in));
    }
    let Ok(bytes) = std::fs::read(&file.path) else {
        return Some(State::Gone);
    };
    let hash = *blake3::hash(&bytes).as_bytes();
    (hash != file.hash).then_some(State::Edited(hash))
}

/// The note for `found`, with paths shown relative to `workspace`, or `None` for no news.
#[must_use]
pub fn note(found: &[(PathBuf, State)], workspace: &Path) -> Option<String> {
    let show = |path: &Path| {
        path.strip_prefix(workspace)
            .ok()
            .filter(|relative| !relative.as_os_str().is_empty())
            .unwrap_or(path)
            .display()
            .to_string()
    };
    let list = |wanted: fn(&State) -> bool| -> Option<String> {
        let names: Vec<String> = found
            .iter()
            .filter(|(_, state)| wanted(state))
            .map(|(path, _)| show(path))
            .collect();
        let more = names.len().saturating_sub(NAMED);
        (!names.is_empty()).then(|| {
            let shown = names[..names.len() - more].join(", ");
            if more > 0 {
                format!("{shown} and {more} more")
            } else {
                shown
            }
        })
    };
    let edited = list(|state| matches!(state, State::Edited(_)));
    let gone = list(|state| matches!(state, State::Gone));
    let mut parts = Vec::new();
    if let Some(edited) = edited {
        parts.push(format!(
            "changed on disk since you read them (an editor, git or a command): {edited}"
        ));
    }
    if let Some(gone) = gone {
        parts.push(format!("no longer there: {gone}"));
    }
    (!parts.is_empty()).then(|| {
        format!(
            "Files you read have changed. {}. Read one again before relying on what it said or \
             editing it.",
            parts.join("; ")
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stamp_of(path: &Path) -> FileStamp {
        let bytes = std::fs::read(path).expect("read");
        FileStamp {
            modified: std::fs::metadata(path).and_then(|m| m.modified()).ok(),
            hash: *blake3::hash(&bytes).as_bytes(),
            text: None,
        }
    }

    fn none() -> Vec<(PathBuf, State)> {
        Vec::new()
    }

    fn reads(paths: &[&Path]) -> HashMap<PathBuf, FileStamp> {
        paths
            .iter()
            .map(|path| ((*path).to_owned(), stamp_of(path)))
            .collect()
    }

    #[test]
    fn a_file_as_it_was_read_is_not_news() {
        let dir = tempfile::tempdir().expect("dir");
        let a = dir.path().join("a.txt");
        std::fs::write(&a, "one\n").expect("write");
        let seen = snapshot(&reads(&[&a]));
        assert_eq!(changes(&seen, &mut HashMap::new()), none());
    }

    #[test]
    fn a_changed_file_is_reported_once_and_again_only_when_it_changes_again() {
        let dir = tempfile::tempdir().expect("dir");
        let a = dir.path().join("a.txt");
        std::fs::write(&a, "one\n").expect("write");
        let seen = snapshot(&reads(&[&a]));
        let mut told = HashMap::new();

        std::fs::write(&a, "two\n").expect("write");
        let first = changes(&seen, &mut told);
        assert_eq!(first.len(), 1);
        assert!(matches!(first[0].1, State::Edited(_)));
        assert_eq!(changes(&seen, &mut told), none(), "already told");

        std::fs::write(&a, "three\n").expect("write");
        assert_eq!(changes(&seen, &mut told).len(), 1, "a new change is news");

        // Back as it was read: forgotten, so the next change is news again.
        std::fs::write(&a, "one\n").expect("write");
        assert_eq!(changes(&seen, &mut told), none());
        assert!(told.is_empty());
        std::fs::write(&a, "four\n").expect("write");
        assert_eq!(changes(&seen, &mut told).len(), 1);
    }

    #[test]
    fn a_touch_that_keeps_the_text_is_not_a_change() {
        let dir = tempfile::tempdir().expect("dir");
        let a = dir.path().join("a.txt");
        std::fs::write(&a, "same\n").expect("write");
        let mut recorded = reads(&[&a]);
        // The recorded time is not the file's: as after a checkout of the same text.
        recorded.get_mut(&a).expect("stamp").modified = Some(SystemTime::UNIX_EPOCH);
        let seen = snapshot(&recorded);
        assert_eq!(changes(&seen, &mut HashMap::new()), none());
    }

    #[test]
    fn a_deleted_file_is_gone() {
        let dir = tempfile::tempdir().expect("dir");
        let a = dir.path().join("a.txt");
        std::fs::write(&a, "x\n").expect("write");
        let seen = snapshot(&reads(&[&a]));
        std::fs::remove_file(&a).expect("remove");
        let found = changes(&seen, &mut HashMap::new());
        assert_eq!(found, vec![(a, State::Gone)]);
    }

    #[test]
    fn the_note_names_files_from_the_workspace_and_counts_the_rest() {
        let workspace = Path::new("/w");
        let edited = |name: &str| (workspace.join(name), State::Edited([1; 32]));
        let mut found: Vec<_> = (0..11).map(|n| edited(&format!("f{n:02}.rs"))).collect();
        found.push((workspace.join("old.rs"), State::Gone));
        let said = note(&found, workspace).expect("a note");
        assert!(said.contains("f00.rs, f01.rs"), "{said}");
        assert!(said.contains("f07.rs and 3 more"), "{said}");
        assert!(!said.contains("f08.rs"), "{said}");
        assert!(said.contains("no longer there: old.rs"), "{said}");
        assert!(said.contains("Read one again"), "{said}");
        assert_eq!(note(&[], workspace), None);
    }
}
