//! Spelling and vocabulary hints for misspelt tool argument names.
//!
//! This is a small, self-contained name resolution helper. It is advisory only: it never
//! changes a permission decision.

/// The words a name is compared by: lower case, split on anything that is not a letter or a
/// digit, so `file_path`, `file-path` and `file path` compare alike.
fn words(field: &str) -> String {
    let spaced: String = field
        .chars()
        .map(|c| if c.is_alphanumeric() { c } else { ' ' })
        .collect();
    spaced
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase()
}

/// Words a model commonly uses for the same argument.
const AFFORDANCES: &[&[&str]] = &[
    &[
        "path",
        "file",
        "filename",
        "file_path",
        "filepath",
        "dir",
        "directory",
        "location",
    ],
    &["command", "cmd", "script", "shell"],
    &["pattern", "regex", "regexp", "search", "query"],
    &["content", "body", "text", "data"],
    &["limit", "max", "count", "lines"],
    &["input", "args", "arguments", "params", "parameters"],
    &["name", "id", "identifier", "key"],
    &["items", "list", "todos", "steps", "tasks"],
    &["why", "reason", "description"],
    &["timeout", "time_limit", "wait"],
    &["url", "uri", "link", "href"],
];

fn affordance(asked: &str, name: &str) -> bool {
    AFFORDANCES
        .iter()
        .any(|row| row.contains(&asked) && row.contains(&name))
}

fn alike(a: &str, b: &str) -> bool {
    let (left, right) = (words(a), words(b));
    if left.is_empty() || right.is_empty() {
        return false;
    }
    if left == right || left.starts_with(&right) || right.starts_with(&left) {
        return true;
    }
    let left_chars: Vec<char> = left.chars().collect();
    let right_chars: Vec<char> = right.chars().collect();
    if left_chars.len() == right_chars.len() {
        let differences: Vec<usize> = left_chars
            .iter()
            .zip(&right_chars)
            .enumerate()
            .filter(|(_, (a, b))| a != b)
            .map(|(index, _)| index)
            .collect();
        if differences.len() == 1 {
            return true;
        }
        if differences.len() == 2
            && differences[1] == differences[0] + 1
            && left_chars[differences[0]] == right_chars[differences[1]]
            && left_chars[differences[1]] == right_chars[differences[0]]
        {
            return true;
        }
    }
    let first = |text: &str| text.split(' ').next().unwrap_or_default().to_owned();
    if first(&left) == first(&right) {
        let longest = left.chars().count().max(right.chars().count());
        let shared = left
            .chars()
            .zip(right.chars())
            .take_while(|(x, y)| x == y)
            .count();
        return shared * 10 >= longest * 6;
    }
    left.split(' ')
        .filter(|word| word.chars().count() >= 4)
        .any(|word| right.contains(word) && word != right.as_str())
        || right
            .split(' ')
            .filter(|word| word.chars().count() >= 4)
            .any(|word| left.contains(word) && word != left.as_str())
}

/// The names `asked` may be a misspelling or a common synonym of, nearest first.
#[must_use]
pub fn nearest<'a>(asked: &str, names: impl IntoIterator<Item = &'a str>) -> Vec<&'a str> {
    let wanted = words(asked);
    if wanted.is_empty() {
        return Vec::new();
    }
    let wanted_words: Vec<&str> = wanted.split(' ').collect();
    let mut scored: Vec<(usize, &'a str)> = names
        .into_iter()
        .filter(|name| !name.eq_ignore_ascii_case(asked))
        .filter_map(|name| {
            let name_words = words(name);
            let mut score = 0;
            for word in name_words.split(' ') {
                if wanted_words.contains(&word) {
                    score += 2;
                } else if word.chars().count() >= 4
                    && wanted_words
                        .iter()
                        .any(|candidate| candidate.contains(word) || word.contains(candidate))
                {
                    score += 1;
                }
            }
            if alike(&name_words, &wanted) {
                score += 1;
            }
            if score == 0 && affordance(&wanted, &name_words) {
                score += 1;
            }
            (score > 0).then_some((score, name))
        })
        .collect();
    scored.sort_by(|(a, left), (b, right)| b.cmp(a).then_with(|| left.cmp(right)));
    scored.into_iter().map(|(_, name)| name).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_common_synonym_and_a_misspelling_are_both_found() {
        assert_eq!(nearest("file", ["path", "content"]), ["path"]);
        assert_eq!(nearest("contnet", ["content", "path"]), ["content"]);
        assert_eq!(nearest("path", ["path"]), Vec::<&str>::new());
    }
}
