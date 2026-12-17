//! Shell-command classification used by the sandbox failure diagnostics.
//!
//! A command that only reads or searches files (`cat`, `grep`, `sed -n`) prints refusals it found
//! in a log; it did not connect to a socket or write outside the sandbox. [`peeks`] recognises
//! that narrow shape so diagnostics do not turn a read-only command into a permission request.

/// The words of `part`, unquoted.
fn words(part: &str) -> Vec<String> {
    let mut words = Vec::new();
    let mut word = String::new();
    let mut quote: Option<char> = None;
    for c in part.chars() {
        match (quote, c) {
            (Some(open), _) if c == open => quote = None,
            (Some(_), _) => word.push(c),
            (None, '\'' | '"') => quote = Some(c),
            (None, c) if c.is_whitespace() => {
                if !word.is_empty() {
                    words.push(std::mem::take(&mut word));
                }
            }
            (None, c) => word.push(c),
        }
    }
    if !word.is_empty() {
        words.push(word);
    }
    words
}

/// The parts of a shell command, split where one program ends and the next begins.
fn parts(command: &str) -> Vec<Vec<String>> {
    let mut parts = Vec::new();
    let mut current = String::new();
    let mut quote: Option<char> = None;
    let mut chars = command.chars().peekable();
    while let Some(c) = chars.next() {
        match (quote, c) {
            (Some(open), _) if c == open => {
                quote = None;
                current.push(c);
            }
            (Some(_), _) => current.push(c),
            (None, '\'' | '"') => {
                quote = Some(c);
                current.push(c);
            }
            (None, ';' | '|' | '&' | '\n') => {
                // `&&`, `||` and `|&` are one separator.
                if matches!(chars.peek(), Some('&' | '|')) {
                    chars.next();
                }
                parts.push(words(&std::mem::take(&mut current)));
            }
            (None, c) => current.push(c),
        }
    }
    parts.push(words(&current));
    parts.retain(|part| !part.is_empty());
    parts
}

/// The program a part runs, past `sudo`, `env`, `xargs` and their flags, and assignments.
fn program(part: &[String]) -> Option<(&str, &[String])> {
    let mut rest = part;
    let mut wrapped = false;
    while let Some((first, tail)) = rest.split_first() {
        let skip = matches!(
            first.as_str(),
            "sudo" | "env" | "command" | "exec" | "nice" | "time" | "xargs"
        ) || (first.contains('=') && !first.starts_with('-'))
            || (wrapped && first.starts_with('-'));
        wrapped = wrapped || matches!(first.as_str(), "sudo" | "xargs" | "nice" | "env");
        if !skip {
            let name = first.rsplit('/').next().unwrap_or(first);
            return Some((name, tail));
        }
        rest = tail;
    }
    None
}

/// Whether `command` only reads or searches files. A `cd` before the reader
/// (`cd build && cat log`) does not stop it counting; a `cd` alone is not a peek.
#[must_use]
pub fn peeks(command: &str) -> bool {
    let parts = parts(command);
    let moves = |part: &Vec<String>| {
        program(part).is_some_and(|(name, _)| matches!(name, "cd" | "pushd" | "popd"))
    };
    parts.iter().any(|part| !moves(part))
        && parts.iter().all(|part| {
            moves(part)
                || program(part).is_some_and(|(name, args)| match name {
                    "cat" | "head" | "tail" | "less" | "more" | "grep" | "egrep" | "rg" | "ag"
                    | "find" | "fd" | "nl" | "wc" | "jq" => true,
                    "sed" => args.iter().any(|arg| arg == "-n"),
                    "awk" => !args.iter().any(|arg| arg.contains('>')),
                    _ => false,
                })
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn read_only_commands_are_peeks_and_writers_are_not() {
        assert!(peeks("cat log.txt"));
        assert!(peeks("cd build && tail -n 20 log.txt"));
        assert!(!peeks("cat a; rm b"));
        assert!(!peeks("cd build"));
        assert!(!peeks("sed -i s/a/b/ x"));
        assert!(peeks("sed -n '1,20p' x"));
    }
}
