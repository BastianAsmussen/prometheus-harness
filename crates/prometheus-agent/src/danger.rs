//! A plain-language word of warning on an approval for a command that destroys something.
//!
//! A person asked "may I run `git clean -fdx && make`?" reads the line and decides; a long command
//! line hides the one part that cannot be undone. [`note`] names it: `git reset --hard` may discard
//! uncommitted changes, `rm -r` deletes recursively, `git push --force` can overwrite the remote's
//! history. It is read only: it adds a sentence to the reason an approval already gives, and no
//! permission, rule or lane looks at it.
//!
//! It looks at words, not at a shell parse, so it errs toward saying less: a command it cannot
//! read as one of these gets no note, and a missing note is never a sign that a command is safe.

/// Programs that only wrap another, which the note looks through.
const WRAPPERS: &[&str] = &["sudo", "doas", "time", "nohup", "command", "exec", "nice"];

/// A word of warning for `command`, or `None`: the commands in it that destroy something, each
/// named with what it does, joined with `;`.
#[must_use]
pub fn note(command: &str) -> Option<String> {
    let mut found: Vec<String> = Vec::new();
    let mut add = |what: String| {
        if !found.contains(&what) {
            found.push(what);
        }
    };
    for segment in command.split([';', '|', '&', '\n', '(', ')']) {
        if let Some(what) = segment_note(segment) {
            add(what);
        }
    }
    // Statements in a database client's string, which no split of the shell line finds.
    let lower = command.to_ascii_lowercase();
    for statement in [
        "drop table",
        "drop database",
        "drop schema",
        "truncate table",
    ] {
        if lower.contains(statement) {
            add(format!(
                "`{}` deletes database data",
                statement.to_uppercase()
            ));
        }
    }
    (!found.is_empty()).then(|| found.join("; "))
}

/// `reason`, an approval's own, with a word on what `command` destroys when it does. Read only:
/// it adds to the reason and changes no rule, lane or decision.
#[must_use]
pub fn annotate(reason: String, command: Option<&str>) -> String {
    match command.and_then(note) {
        Some(note) => format!("{reason} · careful: {note}"),
        None => reason,
    }
}

/// What one simple command destroys, when it is one of the known ones.
fn segment_note(segment: &str) -> Option<String> {
    let mut words: Vec<&str> = segment.split_whitespace().collect();
    // Variables set for the command and wrappers in front of it are not the command.
    while let Some(first) = words.first() {
        let wrapper = WRAPPERS.contains(&base(first));
        if first.contains('=') || wrapper {
            words.remove(0);
            // A wrapper's own flags (`sudo -n`) are not the command either.
            while wrapper && words.first().is_some_and(|word| word.starts_with('-')) {
                words.remove(0);
            }
        } else {
            break;
        }
    }
    let (&program, rest) = words.split_first()?;
    let name = base(program);
    let has = |flag: &str| rest.contains(&flag);
    // A cluster of short flags such as `-rf` or `-fdx`, or the long form.
    let short = |letter: char| {
        rest.iter()
            .any(|word| word.starts_with('-') && !word.starts_with("--") && word.contains(letter))
    };
    match name {
        "git" => git_note(rest),
        "rm" if short('r') || short('R') || has("--recursive") => {
            Some("`rm -r` deletes files and everything under them".to_owned())
        }
        "shred" => Some("`shred` overwrites files beyond recovery".to_owned()),
        "dd" if rest.iter().any(|word| word.starts_with("of=/dev/")) => {
            Some("`dd` writes straight to a device".to_owned())
        }
        other if other.starts_with("mkfs") => Some("`mkfs` formats a filesystem".to_owned()),
        "find" if has("-delete") => Some("`find -delete` deletes every file it finds".to_owned()),
        "terraform" | "tofu" if has("destroy") => {
            Some("`terraform destroy` destroys infrastructure".to_owned())
        }
        "kubectl" if has("delete") => Some("`kubectl delete` deletes cluster resources".to_owned()),
        "docker" if has("prune") => {
            Some("`docker prune` removes unused containers, images and volumes".to_owned())
        }
        _ => None,
    }
}

/// What a `git` command destroys. `rest` is what follows `git`.
fn git_note(rest: &[&str]) -> Option<String> {
    // The subcommand follows the global options, `-C dir` and `-c key=value` among them.
    let mut words = rest.iter().copied();
    let mut sub = None;
    while let Some(word) = words.next() {
        match word {
            "-C" | "-c" => {
                words.next();
            }
            flag if flag.starts_with('-') => {}
            subcommand => {
                sub = Some(subcommand);
                break;
            }
        }
    }
    let args: Vec<&str> = words.collect();
    let has = |flag: &str| args.contains(&flag);
    let short = |letter: char| {
        args.iter()
            .any(|word| word.starts_with('-') && !word.starts_with("--") && word.contains(letter))
    };
    match sub? {
        "reset" if has("--hard") => {
            Some("`git reset --hard` may discard uncommitted changes".to_owned())
        }
        "checkout" if has(".") || has("--force") || short('f') => {
            Some("`git checkout` may discard uncommitted changes".to_owned())
        }
        "restore" if has(".") && !has("--staged") => {
            Some("`git restore .` may discard uncommitted changes".to_owned())
        }
        "clean" if (short('f') || has("--force")) && !short('n') && !has("--dry-run") => {
            Some("`git clean -f` permanently deletes untracked files".to_owned())
        }
        "push" if has("--force") || short('f') => {
            Some("`git push --force` can overwrite history on the remote".to_owned())
        }
        "stash"
            if args
                .first()
                .is_some_and(|word| ["drop", "clear"].contains(word)) =>
        {
            Some("`git stash drop` permanently deletes stashed changes".to_owned())
        }
        "branch" if short('D') => {
            Some("`git branch -D` deletes a branch even if it is not merged".to_owned())
        }
        _ => None,
    }
}

/// A program's file name: `/bin/rm` is `rm`.
fn base(program: &str) -> &str {
    program.rsplit('/').next().unwrap_or(program)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_commands_that_destroy_something_say_what() {
        for (command, expect) in [
            ("git reset --hard HEAD~3", "may discard uncommitted changes"),
            ("git checkout .", "may discard uncommitted changes"),
            ("git checkout -f main", "may discard uncommitted changes"),
            ("git restore .", "may discard uncommitted changes"),
            ("git clean -fdx", "permanently deletes untracked files"),
            ("git push --force origin main", "overwrite history"),
            ("git push -f", "overwrite history"),
            ("git stash drop", "permanently deletes stashed changes"),
            ("git stash clear", "permanently deletes stashed changes"),
            ("git branch -D feature", "even if it is not merged"),
            (
                "git -C ../x reset --hard",
                "may discard uncommitted changes",
            ),
            ("rm -rf build", "deletes files and everything under them"),
            ("rm -r build", "deletes files and everything under them"),
            ("sudo rm --recursive --force /tmp/x", "deletes files"),
            ("/bin/rm -fr x", "deletes files"),
            ("dd if=a.img of=/dev/sda", "writes straight to a device"),
            ("mkfs.ext4 /dev/sdb1", "formats a filesystem"),
            ("find . -name '*.o' -delete", "deletes every file it finds"),
            ("terraform destroy -auto-approve", "destroys infrastructure"),
            ("kubectl delete pod x", "deletes cluster resources"),
            ("docker system prune -af", "removes unused containers"),
            ("psql -c 'DROP TABLE users'", "deletes database data"),
            ("shred -u secret", "beyond recovery"),
        ] {
            let said = note(command).unwrap_or_default();
            assert!(said.contains(expect), "{command}: {said:?}");
        }
    }

    #[test]
    fn what_destroys_nothing_gets_no_note() {
        for command in [
            "ls -la",
            "git status",
            "git reset --soft HEAD~1",
            "git reset HEAD file",
            "git checkout main",
            "git restore --staged .",
            "git clean -n",
            "git clean -fdn",
            "git push origin main",
            "git push --force-with-lease",
            "git stash",
            "git stash pop",
            "git branch -d merged",
            "rm file.txt",
            "rm -f file.txt",
            "find . -name x",
            "cargo build --release",
            "echo rm -rf is dangerous",
            "docker ps",
            "kubectl get pods",
        ] {
            assert_eq!(note(command), None, "{command}");
        }
    }

    #[test]
    fn each_destructive_part_of_a_chain_is_named_once() {
        let said =
            note("cargo build && git clean -fdx && rm -rf target && rm -rf dist").expect("a note");
        assert!(said.contains("git clean"), "{said}");
        assert_eq!(said.matches("`rm -r`").count(), 1, "named once: {said}");
        assert!(said.contains("; "), "{said}");
        // The chain's own words do not hide it, nor do wrappers or variables in front.
        assert!(note("FOO=1 sudo -n rm -rf x").is_some());
        assert!(note("nohup git reset --hard &").is_some());
    }
}
