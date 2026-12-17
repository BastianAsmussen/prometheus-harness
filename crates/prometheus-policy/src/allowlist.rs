//! The command allowlist: which shell commands may run without anyone being asked.
//!
//! An entry is a program and, optionally, the words that must follow it (`git status`,
//! `cargo test`, `ls`): a command matches an entry when its words begin with the entry's, whole
//! words only, so `git status` allows `git status -s` and not `git statusx`. A trailing `*` is
//! allowed and means nothing more than that.
//!
//! A command line is allowed only when **every** simple command in it matches an entry, so
//! `git status && rm -rf x` is not allowed by `git status`. The line is read the way a shell
//! would split it (quotes, `;`, `&&`, `||`, `|`, `&` and newlines), and anything the check
//! cannot vouch for makes the whole line off the list: command substitution, a subshell, a
//! comment, a heredoc, a redirection to a file, a leading `VAR=value`, and a program that runs
//! other programs from a string (`eval`, `exec`, `source`). It fails closed on a line it cannot
//! parse, such as an unterminated quote.
//!
//! The only redirections it lets through are the ones that cannot write a file: `2>&1`, `>&2`
//! and `>/dev/null` (also `2>/dev/null`, `>>/dev/null`).

/// What a command's words are matched against; see the module docs for what an entry is.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Allowlist {
    entries: Vec<Vec<String>>,
}

/// Programs that run a string as commands, so no entry can vouch for what follows.
const NEVER: [&str; 4] = ["eval", "exec", "source", "."];

impl Allowlist {
    /// The list `entries` make. Blank entries are dropped.
    #[must_use]
    pub fn new<S: AsRef<str>>(entries: &[S]) -> Self {
        let entries = entries
            .iter()
            .filter_map(|entry| {
                let entry = entry.as_ref().trim().trim_end_matches('*');
                let words: Vec<String> = entry.split_whitespace().map(str::to_owned).collect();
                (!words.is_empty()).then_some(words)
            })
            .collect();
        Self { entries }
    }

    /// Whether the line may run unasked: every simple command in `command` is on the list.
    #[must_use]
    pub fn allows(&self, command: &str) -> bool {
        let Some(commands) = simple_commands(command) else {
            return false;
        };
        !commands.is_empty()
            && commands
                .iter()
                .all(|words| self.entries.iter().any(|entry| begins_with(words, entry)))
    }
}

/// Whether `words` begin with all of `entry`, and the program is one an entry can vouch for.
fn begins_with(words: &[String], entry: &[String]) -> bool {
    let Some(program) = words.first() else {
        return false;
    };
    !NEVER.contains(&program.as_str())
        && !program.contains('=')
        && words.len() >= entry.len()
        && words.iter().zip(entry).all(|(word, wanted)| word == wanted)
}

/// A line being split: the commands so far, the words of the current one, and the word being read.
#[derive(Default)]
struct Scan {
    commands: Vec<Vec<String>>,
    words: Vec<String>,
    word: String,
    in_word: bool,
}

impl Scan {
    /// Closes the word being read, if there is one.
    fn end_word(&mut self) {
        if self.in_word {
            self.words.push(std::mem::take(&mut self.word));
            self.in_word = false;
        }
    }

    /// Closes the word and the simple command it belongs to.
    fn end_command(&mut self) {
        self.end_word();
        if !self.words.is_empty() {
            self.commands.push(std::mem::take(&mut self.words));
        }
    }

    /// Adds `c` to the word being read.
    fn push(&mut self, c: char) {
        self.in_word = true;
        self.word.push(c);
    }
}

/// The simple commands of `line`, each as its words with quotes removed; `None` when something
/// in it cannot be vouched for (see the module docs).
fn simple_commands(line: &str) -> Option<Vec<Vec<String>>> {
    let mut scan = Scan::default();
    let mut chars = line.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '\'' => {
                scan.in_word = true;
                loop {
                    match chars.next()? {
                        '\'' => break,
                        other => scan.word.push(other),
                    }
                }
            }
            '"' => {
                scan.in_word = true;
                loop {
                    match chars.next()? {
                        '"' => break,
                        '`' => return None,
                        '$' if chars.peek() == Some(&'(') => return None,
                        '\\' => match chars.next()? {
                            // Inside double quotes a backslash only escapes these.
                            escaped @ ('"' | '\\' | '$' | '`') => scan.word.push(escaped),
                            '\n' => {}
                            other => {
                                scan.word.push('\\');
                                scan.word.push(other);
                            }
                        },
                        other => scan.word.push(other),
                    }
                }
            }
            '\\' => match chars.next()? {
                '\n' => {}
                escaped => scan.push(escaped),
            },
            '`' | '(' | ')' | '<' => return None,
            '$' => {
                if chars.peek() == Some(&'(') {
                    return None;
                }
                // An expansion as the program is not a program anyone vetted.
                if scan.words.is_empty() && !scan.in_word {
                    return None;
                }
                scan.push('$');
            }
            '#' if !scan.in_word => return None,
            '>' => redirect(&mut scan, &mut chars)?,
            ';' | '\n' => scan.end_command(),
            '|' => {
                if matches!(chars.peek(), Some('|' | '&')) {
                    chars.next();
                }
                scan.end_command();
            }
            '&' => {
                if chars.peek() == Some(&'&') {
                    chars.next();
                }
                scan.end_command();
            }
            _ if c.is_whitespace() => scan.end_word(),
            other => scan.push(other),
        }
    }
    scan.end_command();
    Some(scan.commands)
}

/// Reads a redirection after its `>`: `None` unless it writes no file (`>&2`, `>/dev/null`).
fn redirect(scan: &mut Scan, chars: &mut std::iter::Peekable<std::str::Chars<'_>>) -> Option<()> {
    // `2>&1` and `2>/dev/null`: the number belongs to the redirection, not to the words.
    if scan.in_word && !scan.word.is_empty() && scan.word.chars().all(|d| d.is_ascii_digit()) {
        scan.word.clear();
        scan.in_word = false;
    }
    if chars.peek() == Some(&'>') {
        chars.next();
    }
    scan.end_word();
    if chars.peek() == Some(&'&') {
        chars.next();
        let mut target = String::new();
        while let Some(&next) = chars.peek() {
            if !(next.is_ascii_digit() || next == '-') {
                break;
            }
            target.push(next);
            chars.next();
        }
        return (!target.is_empty()).then_some(());
    }
    while chars
        .peek()
        .is_some_and(|next| *next == ' ' || *next == '\t')
    {
        chars.next();
    }
    let mut target = String::new();
    while let Some(&next) = chars.peek() {
        if next.is_whitespace() || matches!(next, ';' | '&' | '|') {
            break;
        }
        target.push(next);
        chars.next();
    }
    (target == "/dev/null").then_some(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn list() -> Allowlist {
        Allowlist::new(&[
            "git status",
            "git diff",
            "cargo *",
            "ls",
            "cd",
            "grep",
            "tail",
        ])
    }

    #[test]
    fn a_command_matches_by_whole_words() {
        let list = list();
        assert!(list.allows("git status"));
        assert!(list.allows("git status -s"));
        assert!(list.allows("cargo test -p prometheus-policy"));
        assert!(list.allows("ls"));
        assert!(!list.allows("git push"));
        assert!(!list.allows("git"));
        assert!(!list.allows("lsof"));
        assert!(!list.allows("git statusx"));
        assert!(!list.allows(""));
        assert!(!list.allows("   "));
    }

    #[test]
    fn every_command_in_a_chain_must_be_on_the_list() {
        let list = list();
        assert!(list.allows("cd src && ls"));
        assert!(list.allows("git status; git diff"));
        assert!(list.allows("cargo test | tail -5"));
        assert!(list.allows("git status\ngit diff"));
        assert!(!list.allows("git status && rm -rf x"));
        assert!(!list.allows("git status ; rm -rf x"));
        assert!(!list.allows("ls | sh"));
        assert!(!list.allows("ls || rm x"));
        assert!(!list.allows("ls & rm x"));
        assert!(!list.allows("ls\nrm x"));
        assert!(!list.allows("rm x && ls"));
    }

    #[test]
    fn quoting_keeps_separators_inside_a_word() {
        let list = list();
        assert!(list.allows("grep 'a; rm -rf x' file"));
        assert!(list.allows("grep \"a && b\" file"));
        assert!(list.allows("grep a\\;b file"));
        assert!(!list.allows("grep 'unterminated"));
        assert!(!list.allows("grep \"unterminated"));
    }

    #[test]
    fn what_cannot_be_vouched_for_is_off_the_list() {
        let list = list();
        assert!(!list.allows("ls $(rm -rf x)"));
        assert!(!list.allows("ls `rm -rf x`"));
        assert!(!list.allows("ls \"$(rm -rf x)\""));
        assert!(!list.allows("ls \"`rm -rf x`\""));
        assert!(!list.allows("(ls)"));
        assert!(!list.allows("ls <(echo hi)"));
        assert!(!list.allows("ls # why"));
        assert!(!list.allows("$SHELL -c ls"));
        assert!(!list.allows("FOO=1 ls"));
        assert!(!list.allows("ls > out.txt"));
        assert!(!list.allows("ls >> out.txt"));
        assert!(!list.allows("grep a < in.txt"));
        assert!(!list.allows("grep a <<EOF"));
        assert!(!list.allows("ls >&"));
    }

    #[test]
    fn redirections_that_write_no_file_are_fine() {
        let list = list();
        assert!(list.allows("cargo test 2>&1 | tail"));
        assert!(list.allows("cargo test >/dev/null"));
        assert!(list.allows("cargo test 2> /dev/null"));
        assert!(list.allows("cargo test >> /dev/null"));
        assert!(list.allows("ls >&2"));
        assert!(!list.allows("ls 2>/tmp/log"));
    }

    #[test]
    fn a_variable_in_an_argument_is_fine_as_the_program_it_is_not() {
        let list = list();
        assert!(list.allows("ls $HOME"));
        assert!(list.allows("ls \"$HOME/x\""));
        assert!(!list.allows("$HOME/bin/tool"));
    }

    #[test]
    fn interpreters_of_strings_are_never_matched() {
        let list = Allowlist::new(&["eval", "exec", "source", ".", "ls"]);
        assert!(!list.allows("eval ls"));
        assert!(!list.allows("exec ls"));
        assert!(!list.allows("source x"));
        assert!(!list.allows(". x"));
        assert!(list.allows("ls"));
    }

    #[test]
    fn a_list_without_entries_allows_nothing() {
        let none: [&str; 0] = [];
        assert!(!Allowlist::new(&none).allows("ls"));
        assert!(!Allowlist::new(&["", "  ", "*"]).allows("ls"));
    }
}
