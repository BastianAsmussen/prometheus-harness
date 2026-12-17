//! File helpers shared by the tools: stamps for staleness checks, display paths, and hints.

use std::borrow::Cow;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, LazyLock, Mutex, PoisonError};
use std::time::SystemTime;

use prometheus_agent::{Context, FileStamp};

/// One lock per file that a tool has changed, so calls the agent runs side by side cannot
/// interleave their read-check-write on the same file.
static MUTATIONS: LazyLock<Mutex<HashMap<PathBuf, Arc<tokio::sync::Mutex<()>>>>> =
    LazyLock::new(Mutex::default);

/// How many files the lock map may hold before the locks nobody holds are dropped.
const LOCKS_KEPT: usize = 256;

/// Waits for the turn to change `path`. Hold the guard from the freshness check to the write, so
/// two edits to one file apply one after the other, each seeing the other's result, instead of
/// the later one overwriting the earlier.
pub async fn lock_for_change(path: &Path) -> tokio::sync::OwnedMutexGuard<()> {
    let lock = {
        let mut locks = MUTATIONS.lock().unwrap_or_else(PoisonError::into_inner);
        if locks.len() >= LOCKS_KEPT {
            // A lock only this map points at is held by no change and awaited by none.
            locks.retain(|_, lock| Arc::strong_count(lock) > 1);
        }
        Arc::clone(locks.entry(path.to_path_buf()).or_default())
    };
    lock.lock_owned().await
}

/// Reads `path` and returns its bytes with a stamp of its current state, its text included while
/// the file is small enough for a later edit to compare a region of it (see
/// [`prometheus_agent::READ_TEXT_KEPT`]).
pub async fn read_stamped(path: &Path) -> std::io::Result<(Vec<u8>, FileStamp)> {
    let bytes = tokio::fs::read(path).await?;
    let modified = tokio::fs::metadata(path)
        .await
        .ok()
        .and_then(|metadata| metadata.modified().ok());
    let text = prometheus_agent::keep_text(Cow::Borrowed(&bytes));
    let stamp = FileStamp {
        modified,
        hash: *blake3::hash(&bytes).as_bytes(),
        text,
    };
    Ok((bytes, stamp))
}

/// Writes `text` to `path` as [`write_atomic`] does and returns the stamp of what is now there,
/// built from the text itself rather than from reading the file back. The hash is taken while
/// the flush to disk is waiting, so it costs the write nothing.
pub async fn write_stamped(path: &Path, text: String) -> std::io::Result<FileStamp> {
    let (modified, hash) = write_atomic_with(path, text.as_bytes(), || {
        *blake3::hash(text.as_bytes()).as_bytes()
    })
    .await?;
    Ok(FileStamp {
        modified,
        hash,
        text: prometheus_agent::keep_text(Cow::Owned(text.into_bytes())),
    })
}

/// Checks that `path` was read in this session and that what the change is about to use has not
/// changed since. `changing` holds the text an edit replaces and the text it puts in its place, or
/// the whole content a write replaces a file with; the count of `changing` occurrences is checked
/// too, so an edit whose match was duplicated underneath is refused rather than guessed at.
///
/// A file that changed elsewhere is not stale for this change: the part the model is editing is
/// the part it read, so the edit it wrote applies to the same words. A change that touched those
/// words — a merge under it, a formatter that rewrapped them — is refused, because the edit may
/// no longer mean what the model meant. Past [`prometheus_agent::READ_TEXT_KEPT`] no text is
/// kept, so any change to the file is refused, as it was before.
pub async fn check_fresh(
    context: &Context,
    path: &Path,
    changing: &Change<'_>,
) -> Result<(), String> {
    if context.read_hash(path).is_none() {
        return Err(not_read(context, path));
    }
    let bytes = tokio::fs::read(path)
        .await
        .map_err(|error| format!("Cannot read {}: {error}.", shown(context, path)))?;
    check_fresh_bytes(context, path, &bytes, changing)
}

fn not_read(context: &Context, path: &Path) -> String {
    format!(
        "{} has not been read in this session. Read it first, so the change is based on its \
         current content.",
        shown(context, path)
    )
}

/// [`check_fresh`] for a caller that has the file's current `bytes` already: no second read.
///
/// # Errors
///
/// Says why the file counts as changed since it was read, or that it was never read.
pub fn check_fresh_bytes(
    context: &Context,
    path: &Path,
    bytes: &[u8],
    changing: &Change<'_>,
) -> Result<(), String> {
    let Some(read_hash) = context.read_hash(path) else {
        return Err(not_read(context, path));
    };
    let current = *blake3::hash(bytes).as_bytes();
    if current == read_hash {
        return Ok(());
    }
    // Only a changed file needs the text kept at the read, which can be a megabyte to copy.
    let Some(read) = context.read_stamp(path) else {
        return Err(not_read(context, path));
    };
    if current == read.hash {
        return Ok(());
    }
    let shown = shown(context, path);
    let rewritten = format!(
        "{shown} changed since you last read it, most likely through a command you ran (sed \
         -i, a formatter, a script) or by the user. Read it again before changing it, and \
         make your own changes with edit, which keeps track of them."
    );
    let (Some(before), Ok(now)) = (read.text, std::str::from_utf8(bytes)) else {
        return Err(rewritten);
    };
    // The count is what the edit will replace; a second copy that appeared underneath would be
    // the same text but a different change. Both the text replaced and the text put in its place
    // are compared, so a formatter that already made the edit's change, or a merge that moved it,
    // is a change to the region and is refused.
    let counted = |text: &str, needle: &str| {
        if needle.is_empty() {
            0
        } else {
            text.matches(needle).count()
        }
    };
    let same_region = changing.before.is_none_or(|old| {
        counted(&before, old) == counted(now, old)
            && counted(&before, changing.after) == counted(now, changing.after)
            && before.contains(changing.after) == now.contains(changing.after)
    });
    // A write replaces the whole file, so it is stale when the file changed at all: dropping what
    // changed underneath is exactly what it would do. Past a re-read it is fresh again.
    let whole_file = changing
        .content
        .is_none_or(|content| content.trim() == before.trim());
    if same_region && whole_file {
        Ok(())
    } else {
        Err(rewritten)
    }
}

/// The text a change to a file uses: what an `edit` replaces and with what, or the content a
/// `write` puts there. Lines outside it are what the staleness check lets slide.
#[derive(Debug, Clone, Copy, Default)]
pub struct Change<'a> {
    /// The text an edit matches; empty or absent for a write.
    pub before: Option<&'a str>,
    /// The text an edit puts in its place.
    pub after: &'a str,
    /// The whole file a write leaves behind.
    pub content: Option<&'a str>,
}

impl<'a> Change<'a> {
    /// An `edit` of `before` to `after`.
    #[must_use]
    pub const fn edit(before: &'a str, after: &'a str) -> Self {
        Change {
            before: Some(before),
            after,
            content: None,
        }
    }

    /// A `write` of `content`.
    #[must_use]
    pub const fn write(content: &'a str) -> Self {
        Change {
            before: None,
            after: content,
            content: Some(content),
        }
    }
}

/// `path` relative to the workspace when it is inside, otherwise absolute.
pub fn shown(context: &Context, path: &Path) -> String {
    shown_in(context.workspace(), path)
}

/// [`shown`] for a caller that holds only the workspace path, as a thread that has no context.
pub fn shown_in(workspace: &Path, path: &Path) -> String {
    path.strip_prefix(workspace)
        .ok()
        .filter(|relative| !relative.as_os_str().is_empty())
        .unwrap_or(path)
        .display()
        .to_string()
}

/// Whether `bytes` look like a binary file: a NUL byte in the first 8 KiB.
pub fn is_binary(bytes: &[u8]) -> bool {
    bytes.iter().take(8 * 1024).any(|&byte| byte == 0)
}

/// Explains that `path` does not exist and suggests similar names next to it.
pub fn missing(context: &Context, path: &Path) -> String {
    let shown = shown(context, path);
    let Some(parent) = path.parent() else {
        return format!("{shown} does not exist.");
    };
    let Ok(entries) = std::fs::read_dir(parent) else {
        return format!(
            "{shown} does not exist, and neither does its directory {}. Use glob to find the file.",
            self::shown(context, parent)
        );
    };
    let wanted = path
        .file_stem()
        .map(|stem| stem.to_string_lossy().to_lowercase())
        .unwrap_or_default();
    let mut similar: Vec<String> = entries
        .filter_map(Result::ok)
        .map(|entry| entry.file_name().to_string_lossy().into_owned())
        .filter(|name| {
            let lower = name.to_lowercase();
            !wanted.is_empty()
                && (lower.contains(&wanted)
                    || wanted.contains(lower.split('.').next().unwrap_or("")))
        })
        .collect();
    similar.sort();
    similar.truncate(5);
    if similar.is_empty() {
        format!("{shown} does not exist. Use glob to find the file.")
    } else {
        format!(
            "{shown} does not exist. Similar names in {}: {}.",
            self::shown(context, parent),
            similar.join(", ")
        )
    }
}

#[cfg(test)]
mod lock_tests {
    use super::*;
    use std::time::Duration;

    /// How many locks the map holds, and whether it holds the one for `path`.
    fn tracked(path: &Path) -> (usize, bool) {
        let locks = MUTATIONS.lock().unwrap_or_else(PoisonError::into_inner);
        (locks.len(), locks.contains_key(path))
    }

    /// Whether the lock on `path` is free within a moment, giving it straight back.
    async fn free(path: &Path) -> bool {
        tokio::time::timeout(Duration::from_millis(50), lock_for_change(path))
            .await
            .map(drop)
            .is_ok()
    }

    #[tokio::test(flavor = "current_thread")]
    async fn a_second_change_to_one_file_waits_for_the_first() {
        let path = Path::new("/lock-test/one.txt");
        let first = lock_for_change(path).await;
        assert!(!free(path).await, "the second change waits");
        assert!(
            free(Path::new("/lock-test/two.txt")).await,
            "another file is not held up"
        );
        drop(first);
        assert!(free(path).await, "released with the first");
    }

    #[tokio::test(flavor = "current_thread")]
    async fn locks_nobody_holds_are_dropped_and_a_held_one_is_kept() {
        let held_path = Path::new("/prune-test/held.txt");
        let held = lock_for_change(held_path).await;
        for n in 0..LOCKS_KEPT + 10 {
            drop(lock_for_change(Path::new(&format!("/prune-test/{n}.txt"))).await);
        }
        let (kept, holds) = tracked(held_path);
        assert!(kept < LOCKS_KEPT + 10, "the map was pruned");
        assert!(holds, "a lock in use stays");
        assert!(!free(held_path).await, "and still excludes");
        drop(held);
    }
}

/// Writes `bytes` to `path` so that a crash or a full disk leaves the old file or the new one,
/// never half of one: written beside it and renamed over it, with the old file's permissions.
/// A file that does not exist yet is just written; so is one whose directory cannot hold a
/// second file, as there is no room to do better.
pub async fn write_atomic(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    write_atomic_with(path, bytes, || ()).await.map(drop)
}

/// [`write_atomic`] that also runs `during` while the new file is being flushed to disk, and
/// returns what it gave with the new file's modification time.
///
/// The flush is where nearly all of a write's time goes and it only waits, so work the caller
/// needs once the file is written (hashing it for a stamp) is free there. The flush itself is
/// not skipped: the file is on disk before the rename that makes it the file.
///
/// # Errors
///
/// Fails as [`write_atomic`] does; `during` has run or not, which does not matter then.
pub async fn write_atomic_with<T>(
    path: &Path,
    bytes: &[u8],
    during: impl FnOnce() -> T,
) -> std::io::Result<(Option<SystemTime>, T)> {
    use tokio::io::AsyncWriteExt as _;
    let Some(old) = tokio::fs::metadata(path)
        .await
        .ok()
        .filter(std::fs::Metadata::is_file)
    else {
        return write_plain(path, bytes, during).await;
    };
    let Some(name) = path.file_name() else {
        return write_plain(path, bytes, during).await;
    };
    let mut partial = std::ffi::OsString::from(".");
    partial.push(name);
    partial.push(format!(".{}.tmp", std::process::id()));
    let partial = path.with_file_name(partial);
    let Ok(mut file) = tokio::fs::File::create(&partial).await else {
        return write_plain(path, bytes, during).await;
    };
    let written = async {
        file.write_all(bytes).await?;
        // The write is only queued until it is flushed: the time read below is the time of the
        // finished write.
        file.flush().await?;
        let (synced, metadata, value) =
            tokio::join!(file.sync_all(), file.metadata(), async { during() });
        synced?;
        tokio::fs::set_permissions(&partial, old.permissions()).await?;
        tokio::fs::rename(&partial, path).await?;
        Ok((metadata.ok().and_then(|data| data.modified().ok()), value))
    }
    .await;
    if written.is_err() {
        tokio::fs::remove_file(&partial).await.ok();
    }
    written
}

/// Writes `bytes` over `path` in place, for the files [`write_atomic_with`] cannot replace.
async fn write_plain<T>(
    path: &Path,
    bytes: &[u8],
    during: impl FnOnce() -> T,
) -> std::io::Result<(Option<SystemTime>, T)> {
    tokio::fs::write(path, bytes).await?;
    let modified = tokio::fs::metadata(path)
        .await
        .ok()
        .and_then(|metadata| metadata.modified().ok());
    Ok((modified, during()))
}

#[cfg(test)]
mod atomic_tests {
    use std::os::unix::fs::PermissionsExt as _;

    use super::*;

    #[tokio::test]
    async fn replacing_a_file_keeps_its_mode_and_leaves_no_partial_file_behind() {
        let dir = tempfile::tempdir().expect("directory");
        let path = dir.path().join("script.sh");
        std::fs::write(&path, "old\n").expect("file");
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o750)).expect("mode");

        write_atomic(&path, b"new\n").await.expect("written");

        assert_eq!(std::fs::read_to_string(&path).expect("read"), "new\n");
        assert_eq!(
            std::fs::metadata(&path)
                .expect("metadata")
                .permissions()
                .mode()
                & 0o777,
            0o750
        );
        let names: Vec<_> = std::fs::read_dir(dir.path())
            .expect("list")
            .map(|entry| entry.expect("entry").file_name())
            .collect();
        assert_eq!(names, ["script.sh"], "no temporary file is left");
        // A new file is simply created.
        let fresh = dir.path().join("fresh.txt");
        write_atomic(&fresh, b"x").await.expect("created");
        assert_eq!(std::fs::read(&fresh).expect("read"), b"x");
    }
}

#[cfg(test)]
mod stamp_tests {
    use super::*;

    /// What a read of the file says, which a write's stamp must say too.
    async fn read_back(path: &Path) -> FileStamp {
        read_stamped(path).await.expect("read").1
    }

    #[tokio::test]
    async fn the_stamp_of_a_write_is_the_stamp_of_reading_the_file() {
        let dir = tempfile::tempdir().expect("directory");
        let path = dir.path().join("a.txt");
        // A file that is new, one that is replaced, text with a NUL, and one too big to keep.
        for text in [
            "first\n".to_owned(),
            "second\n".repeat(100),
            "with\0nul\n".to_owned(),
            "x".repeat(prometheus_agent::READ_TEXT_KEPT + 1),
            String::new(),
        ] {
            let stamp = write_stamped(&path, text.clone()).await.expect("written");
            assert_eq!(std::fs::read_to_string(&path).expect("text"), text);
            assert_eq!(stamp, read_back(&path).await, "{} bytes", text.len());
        }
    }

    #[tokio::test]
    async fn a_failed_write_is_an_error_and_leaves_no_partial_file() {
        let dir = tempfile::tempdir().expect("directory");
        let path = dir.path().join("missing").join("a.txt");
        write_stamped(&path, "x".to_owned()).await.unwrap_err();
        assert_eq!(std::fs::read_dir(dir.path()).expect("list").count(), 0);
    }

    #[test]
    fn kept_text_is_text_small_enough_and_owned_bytes_are_not_copied() {
        let owned = b"text".to_vec();
        let at = owned.as_ptr();
        let kept = prometheus_agent::keep_text(Cow::Owned(owned)).expect("kept");
        assert_eq!(kept.as_ptr(), at, "the buffer became the text");
        assert_eq!(
            prometheus_agent::keep_text(Cow::Borrowed(b"borrowed")).as_deref(),
            Some("borrowed")
        );
        assert_eq!(prometheus_agent::keep_text(Cow::Borrowed(b"nul\0")), None);
        assert_eq!(
            prometheus_agent::keep_text(Cow::Borrowed(&[0xff, 0xfe])),
            None
        );
    }
}
