//! Memory: facts the agent was asked to keep, recalled when a request matches them.
//!
//! Facts are short sentences in one of three scopes: the session, the project, or the user
//! (every project). Recall is lexical, with no embeddings: the request's words are matched
//! against each fact's, rarer words counting more, and facts that share rare words with a strong
//! match are pulled in one hop further. Recall is gated (a fact must match more than one common
//! word) and at most [`RECALLED`] facts are attached to a request, as one note.

use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;
use std::io::{Read as _, Seek as _, Write as _};
use std::path::Path;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{SystemTime, UNIX_EPOCH};

use futures_util::future::BoxFuture;
use prometheus_agent::{Context, Outcome, Tool};
use prometheus_ai::ToolSpec;
use prometheus_policy::Access;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::packs::{Pack, PackTools};
use crate::{MemoryFiles, Report, Shared};

/// The most facts attached to one request.
pub const RECALLED: usize = 4;
/// The weakest match that is recalled.
const MIN_SCORE: f64 = 1.5;
/// The longest fact, in characters.
const MAX_FACT: usize = 400;
/// How much of a strong match's score a neighbor inherits, for ranking.
const HOP: f64 = 0.5;

const STOPWORDS: &[&str] = &[
    "the", "and", "for", "are", "but", "not", "you", "all", "any", "can", "had", "her", "was",
    "one", "our", "out", "has", "have", "this", "that", "with", "from", "they", "will", "would",
    "there", "their", "what", "when", "where", "which", "who", "why", "how", "into", "than",
    "then", "them", "these", "those", "use", "uses", "used", "using", "make", "does", "did",
    "should", "could", "about", "also", "just", "like", "please", "need", "want", "some", "more",
    "only", "its", "it's", "been", "being", "were", "your", "yours", "very", "here", "each",
];

/// Where a fact holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Scope {
    /// This session only; never written down.
    Session,
    /// This project.
    Project,
    /// Every project of this user.
    User,
}

impl Scope {
    const fn prefix(self) -> char {
        match self {
            Self::Session => 's',
            Self::Project => 'p',
            Self::User => 'u',
        }
    }

    const fn label(self) -> &'static str {
        match self {
            Self::Session => "session",
            Self::Project => "project",
            Self::User => "user",
        }
    }
}

/// A remembered fact.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Fact {
    /// A short id, such as `p3`, by which it is forgotten.
    pub id: String,
    /// The fact.
    pub text: String,
    /// Where it holds.
    pub scope: Scope,
    /// When it was remembered, in milliseconds since the epoch.
    pub created: u64,
}

/// The facts of this session, project and user.
#[derive(Debug, Default)]
pub struct Memory {
    facts: Vec<Fact>,
    files: Option<MemoryFiles>,
}

impl Memory {
    /// The facts kept in `files`. Unreadable lines are skipped.
    pub fn open(files: MemoryFiles) -> Self {
        let mut facts = load(&files.user);
        facts.extend(load(&files.project));
        Self {
            facts,
            files: Some(files),
        }
    }

    pub fn facts(&self) -> Vec<Fact> {
        self.facts.clone()
    }

    /// Keeps `text` in `scope`.
    pub fn remember(&mut self, text: &str, scope: Scope) -> Result<Fact, String> {
        let text = text.split_whitespace().collect::<Vec<_>>().join(" ");
        if text.is_empty() {
            return Err("Give the fact to remember as `fact`.".to_owned());
        }
        if text.chars().count() > MAX_FACT {
            return Err(format!(
                "The fact is over {MAX_FACT} characters; keep one short sentence per fact."
            ));
        }
        let _writing = self.files.as_ref().map(|_| writing());
        self.reload();
        if let Some(known) = self
            .facts
            .iter()
            .find(|fact| fact.scope == scope && fact.text.eq_ignore_ascii_case(&text))
        {
            return Ok(known.clone());
        }
        let fact = Fact {
            id: format!("{}{}", scope.prefix(), next_number(&self.facts, scope)),
            text,
            scope,
            created: now(),
        };
        if let Some(path) = self.path(scope) {
            append(path, &fact)
                .map_err(|error| format!("Cannot save the fact to {}: {error}.", path.display()))?;
        }
        self.facts.push(fact.clone());
        Ok(fact)
    }

    /// Removes the fact with `id`.
    pub fn forget(&mut self, id: &str) -> Result<Fact, String> {
        let _writing = self.files.as_ref().map(|_| writing());
        self.reload();
        let position = self
            .facts
            .iter()
            .position(|fact| fact.id == id)
            .ok_or_else(|| format!("No fact has the id `{id}`."))?;
        let fact = self.facts.remove(position);
        if let Some(path) = self.path(fact.scope) {
            let kept: Vec<&Fact> = self
                .facts
                .iter()
                .filter(|other| other.scope == fact.scope)
                .collect();
            rewrite(path, &kept)
                .map_err(|error| format!("Cannot update {}: {error}.", path.display()))?;
        }
        Ok(fact)
    }

    /// Reads the shared files again so this mind sees what another one wrote since it opened;
    /// the session's own facts stay.
    pub fn reload(&mut self) {
        let Some(files) = self.files.as_ref() else {
            return;
        };
        let session: Vec<Fact> = self
            .facts
            .iter()
            .filter(|fact| fact.scope == Scope::Session)
            .cloned()
            .collect();
        self.facts = load(&files.user);
        self.facts.extend(load(&files.project));
        self.facts.extend(session);
    }

    /// The file a fact in `scope` lives in, when it is written down.
    fn path(&self, scope: Scope) -> Option<&Path> {
        let files = self.files.as_ref()?;
        match scope {
            Scope::Session => None,
            Scope::Project => Some(&files.project),
            Scope::User => Some(&files.user),
        }
    }

    /// The facts that match `request`, as a note, if any match well enough.
    pub fn recall(&self, request: &str) -> Option<String> {
        let recalled = self.matches(request);
        if recalled.is_empty() {
            return None;
        }
        let mut text = "Facts you were asked to remember that may bear on this request (they \
                        can be outdated; `forget` takes the id):"
            .to_owned();
        for fact in recalled {
            let _ = write!(text, "\n- [{}] {}", fact.id, fact.text);
        }
        Some(text)
    }

    /// The best-matching facts, strongest first.
    fn matches(&self, request: &str) -> Vec<&Fact> {
        let query: HashSet<String> = terms(request).into_iter().collect();
        if query.is_empty() || self.facts.is_empty() {
            return Vec::new();
        }
        let fact_terms: Vec<HashSet<String>> = self
            .facts
            .iter()
            .map(|fact| terms(&fact.text).into_iter().collect())
            .collect();
        let mut frequency: HashMap<&str, usize> = HashMap::new();
        for set in &fact_terms {
            for term in set {
                *frequency.entry(term.as_str()).or_default() += 1;
            }
        }
        let total = float(self.facts.len());
        let idf = |term: &str| {
            let frequency = float(frequency.get(term).copied().unwrap_or(0));
            // ln(1 + N/df): rarer words weigh more, and a word stays worth something in a
            // store of a few facts, where BM25's weight falls to nearly nothing.
            (total / frequency.max(1.0)).ln_1p()
        };
        let mut scores: Vec<(usize, f64)> = Vec::new();
        for (index, set) in fact_terms.iter().enumerate() {
            let matched: Vec<&String> = set.intersection(&query).collect();
            let score: f64 = matched.iter().map(|term| idf(term)).sum();
            // Gate: one shared word recalls only a short fact, and only a rare word.
            let gated = matched.len() >= 2 || (matched.len() == 1 && set.len() <= 3);
            if gated && score >= MIN_SCORE {
                scores.push((index, score));
            }
        }
        // One hop: facts sharing rare words with a strong match.
        let strong: Vec<(usize, f64)> = scores.clone();
        for (index, score) in strong {
            for (other, set) in fact_terms.iter().enumerate() {
                if other == index || scores.iter().any(|(known, _)| *known == other) {
                    continue;
                }
                let shared = set
                    .intersection(&fact_terms[index])
                    .filter(|term| frequency.get(term.as_str()).copied().unwrap_or(0) <= 3)
                    .count();
                // Two rare words in common is the gate; the neighbor ranks below its match.
                if shared >= 2 {
                    scores.push((other, score * HOP));
                }
            }
        }
        scores.sort_by(|a, b| b.1.total_cmp(&a.1));
        scores
            .into_iter()
            .take(RECALLED)
            .map(|(index, _)| &self.facts[index])
            .collect()
    }
}

fn float(count: usize) -> f64 {
    f64::from(u32::try_from(count).unwrap_or(u32::MAX))
}

/// The words of `text` that carry meaning: lowercased, without stopwords, roughly stemmed.
fn terms(text: &str) -> Vec<String> {
    text.split(|c: char| !c.is_alphanumeric() && c != '_')
        .map(str::to_lowercase)
        .filter(|word| word.chars().count() >= 3 && !STOPWORDS.contains(&word.as_str()))
        .map(|word| stem(&word))
        .collect()
}

fn stem(word: &str) -> String {
    for suffix in ["ing", "ed", "es", "s"] {
        if let Some(root) = word.strip_suffix(suffix)
            && root.chars().count() >= 4
        {
            return root.to_owned();
        }
    }
    word.to_owned()
}

/// The process's write lock on the memory files. Sessions that share them all run here, so one
/// write at a time keeps a `forget` from rewriting the file under another session's `remember`.
fn writing() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    LOCK.get_or_init(|| Mutex::new(()))
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// The number the next fact in `scope` gets: one past the highest there, so ids are never reused.
fn next_number(facts: &[Fact], scope: Scope) -> u32 {
    facts
        .iter()
        .filter(|fact| fact.scope == scope)
        // `get`, not a slice: an id from a damaged or newer file may be empty, or start with a
        // multibyte character, and slicing there would panic on the next `remember`.
        .filter_map(|fact| fact.id.get(1..)?.parse::<u32>().ok())
        .max()
        .unwrap_or(0)
        + 1
}

/// The current time in milliseconds since the epoch.
fn now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |since| u64::try_from(since.as_millis()).unwrap_or(0))
}

fn load(path: &Path) -> Vec<Fact> {
    std::fs::read_to_string(path)
        .map(|text| {
            text.lines()
                .filter_map(|line| serde_json::from_str(line).ok())
                .collect()
        })
        .unwrap_or_default()
}

fn append(path: &Path, fact: &Fact) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let mut line = serde_json::to_string(fact).map_err(std::io::Error::other)?;
    line.push('\n');
    let mut file = std::fs::OpenOptions::new()
        .create(true)
        .read(true)
        .append(true)
        .open(path)?;
    // A crash can leave the last line unterminated; the new fact would be glued to it, and both
    // lost on the next load.
    if file.metadata()?.len() > 0 {
        file.seek(std::io::SeekFrom::End(-1))?;
        let mut last = [0_u8; 1];
        file.read_exact(&mut last)?;
        if last[0] != b'\n' {
            line.insert(0, '\n');
        }
    }
    file.write_all(line.as_bytes())
}

fn rewrite(path: &Path, facts: &[&Fact]) -> std::io::Result<()> {
    let mut text = String::new();
    for fact in facts {
        text.push_str(&serde_json::to_string(fact).map_err(std::io::Error::other)?);
        text.push('\n');
    }
    // Lines this version cannot read (a newer one's, or damaged) are not ours to delete: `load`
    // skipped them, so a rewrite from what it kept would drop them for good.
    for kept in std::fs::read_to_string(path)
        .unwrap_or_default()
        .lines()
        .filter(|line| !line.trim().is_empty() && serde_json::from_str::<Fact>(line).is_err())
    {
        text.push_str(kept);
        text.push('\n');
    }
    let temporary = path.with_extension("jsonl.tmp");
    std::fs::write(&temporary, text)?;
    std::fs::rename(temporary, path)
}

/// The memory pack: `remember` and `forget`.
pub fn pack(shared: &Arc<Shared>) -> Pack {
    Pack {
        name: "memory".to_owned(),
        summary: "remember facts across sessions, and forget them".to_owned(),
        instructions: "Remember only what the user asks you to, or a lasting fact about the \
                       project or their preferences that will matter again; one short sentence \
                       each. Facts that match a later request are shown to you then."
            .to_owned(),
        tools: PackTools::Ready(vec![
            Arc::new(Remember {
                shared: Arc::clone(shared),
            }),
            Arc::new(Forget {
                shared: Arc::clone(shared),
            }),
        ]),
    }
}

struct Remember {
    shared: Arc<Shared>,
}

impl Tool for Remember {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "remember".to_owned(),
            description: "Keep a fact for later sessions: `project` (default), `user` (every \
                          project) or `session`. Remember only what the user asks you to, or a \
                          lasting fact about the project or their preferences that will matter \
                          again; one short sentence each."
                .to_owned(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "fact": {"type": "string"},
                    "scope": {"type": "string", "enum": ["project", "user", "session"]}
                },
                "required": ["fact"],
                "additionalProperties": false
            }),
        }
    }

    fn is_read_only(&self, _input: &Value) -> bool {
        true
    }

    fn access(&self, _input: &Value, _context: &Context) -> Result<Access, String> {
        Ok(Access::default())
    }

    fn summary(&self, input: &Value) -> String {
        input
            .get("fact")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_owned()
    }

    fn run<'a>(&'a self, input: Value, _context: &'a Context) -> BoxFuture<'a, Outcome> {
        Box::pin(async move {
            let scope = match input.get("scope").and_then(Value::as_str) {
                None | Some("project") => Scope::Project,
                Some("user") => Scope::User,
                Some("session") => Scope::Session,
                Some(other) => {
                    return Outcome::error(format!(
                        "`{other}` is not a scope; use `project`, `user` or `session`."
                    ));
                }
            };
            let text = input.get("fact").and_then(Value::as_str).unwrap_or("");
            let result = self.shared.state().memory.remember(text, scope);
            match result {
                Ok(fact) => {
                    self.shared.report(Report::Memory(format!(
                        "remembered [{}] {} ({})",
                        fact.id,
                        fact.text,
                        fact.scope.label()
                    )));
                    Outcome::ok(format!(
                        "Remembered as [{}] ({}).",
                        fact.id,
                        fact.scope.label()
                    ))
                }
                Err(message) => Outcome::error(message),
            }
        })
    }
}

struct Forget {
    shared: Arc<Shared>,
}

impl Tool for Forget {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "forget".to_owned(),
            description: "Forget a remembered fact by its id, such as `p3`.".to_owned(),
            input_schema: json!({
                "type": "object",
                "properties": {"id": {"type": "string"}},
                "required": ["id"],
                "additionalProperties": false
            }),
        }
    }

    fn is_read_only(&self, _input: &Value) -> bool {
        true
    }

    fn access(&self, _input: &Value, _context: &Context) -> Result<Access, String> {
        Ok(Access::default())
    }

    fn summary(&self, input: &Value) -> String {
        input
            .get("id")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_owned()
    }

    fn run<'a>(&'a self, input: Value, _context: &'a Context) -> BoxFuture<'a, Outcome> {
        Box::pin(async move {
            let id = input.get("id").and_then(Value::as_str).unwrap_or("");
            let result = self.shared.state().memory.forget(id);
            match result {
                Ok(fact) => {
                    self.shared.report(Report::Memory(format!(
                        "forgot [{}] {}",
                        fact.id, fact.text
                    )));
                    Outcome::ok(format!("Forgot [{}].", fact.id))
                }
                Err(message) => Outcome::error(message),
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn memory(facts: &[&str]) -> Memory {
        let mut memory = Memory::default();
        for fact in facts {
            memory.remember(fact, Scope::Project).expect("remembered");
        }
        memory
    }

    #[test]
    fn damaged_lines_survive_a_forget_and_an_append_starts_on_its_own_line() {
        let dir = tempfile::tempdir().expect("temporary directory");
        let path = dir.path().join("memory.jsonl");
        let fact = |id: &str, text: &str| Fact {
            id: id.to_owned(),
            text: text.to_owned(),
            scope: Scope::Project,
            created: 1,
        };
        let newer = r#"{"id":"p9","text":"from a newer version","scope":"team","created":2}"#;
        // A newer line this version cannot read, and a last line a crash cut short.
        std::fs::write(&path, format!("{newer}\n{{\"id\":\"p1")).expect("write");

        append(&path, &fact("p2", "kept")).expect("append");
        let loaded = load(&path);
        assert_eq!(
            loaded,
            [fact("p2", "kept")],
            "the new fact was not glued to the cut line"
        );

        rewrite(&path, &[&fact("p2", "kept")]).expect("rewrite");
        let text = std::fs::read_to_string(&path).expect("read");
        assert!(
            text.contains(newer),
            "a line this version cannot read is not deleted: {text}"
        );
    }

    #[test]
    fn an_id_that_is_empty_or_multibyte_does_not_panic_the_next_remember() {
        let dir = tempfile::tempdir().expect("temporary directory");
        let mut memory = Memory::default();
        memory.facts.push(Fact {
            id: String::new(),
            text: "odd".to_owned(),
            scope: Scope::Project,
            created: 1,
        });
        memory.facts.push(Fact {
            id: "é1".to_owned(),
            text: "odder".to_owned(),
            scope: Scope::Project,
            created: 1,
        });
        drop(dir);
        memory.remember("new", Scope::Project).expect("remembered");
    }

    #[test]
    fn a_matching_request_recalls_its_facts_and_others_recall_nothing() {
        let memory = memory(&[
            "The release script lives in scripts/release.sh and needs GPG signing.",
            "Integration tests need a running Postgres on port 5433.",
            "The user prefers tabs for indentation in Go files.",
        ]);
        let note = memory
            .recall("Run the integration tests against Postgres")
            .expect("recalled");
        assert!(note.contains("[p2]"), "{note}");
        assert!(!note.contains("[p1]"), "{note}");
        assert_eq!(memory.recall("What does this function return?"), None);
    }

    #[test]
    fn neighbors_of_a_strong_match_come_along_and_at_most_four_are_recalled() {
        let memory = memory(&[
            "Deploys go through the staging cluster kestrel first.",
            "The kestrel cluster needs VPN access via wireguard profile ops.",
            "Wireguard profile ops expires monthly; renew it in the portal.",
            "Unrelated: the logo is blue.",
        ]);
        let recalled = memory.matches("deploy to staging");
        let ids: Vec<&str> = recalled.iter().map(|fact| fact.id.as_str()).collect();
        assert_eq!(ids.first(), Some(&"p1"));
        assert!(
            ids.contains(&"p2"),
            "{ids:?}: a neighbor via kestrel and cluster"
        );

        let mut many = self::memory(&[
            "alpha build uses ninja",
            "alpha build caches in target",
            "alpha build needs clang",
            "alpha build runs in nix",
            "alpha build is slow",
        ]);
        for topic in 0..15 {
            many.remember(
                &format!("unrelated fact about topic{topic}"),
                Scope::Project,
            )
            .expect("remembered");
        }
        assert_eq!(many.matches("alpha build").len(), RECALLED);
    }

    #[test]
    fn facts_are_kept_per_scope_and_forgotten_on_disk() {
        let dir = tempfile::tempdir().expect("temporary directory");
        let files = MemoryFiles {
            user: dir.path().join("user.jsonl"),
            project: dir.path().join("project.jsonl"),
        };
        let mut memory = Memory::open(files.clone());
        let tabs = memory.remember("Prefers tabs.", Scope::User).expect("kept");
        let port = memory
            .remember("Postgres runs on 5433.", Scope::Project)
            .expect("kept");
        memory
            .remember("Scratch note.", Scope::Session)
            .expect("kept");
        assert_eq!((tabs.id.as_str(), port.id.as_str()), ("u1", "p1"));
        assert_eq!(
            memory
                .remember("prefers TABS.", Scope::User)
                .map(|fact| fact.id),
            Ok("u1".to_owned()),
            "the same fact is not kept twice"
        );

        let mut reopened = Memory::open(files.clone());
        assert_eq!(reopened.facts().len(), 2, "session facts are not written");

        reopened.forget("p1").expect("forgotten");
        assert_eq!(Memory::open(files).facts().len(), 1);
        reopened.forget("p9").unwrap_err();
    }

    #[test]
    fn a_second_session_shares_the_facts_it_was_not_open_for() {
        let dir = tempfile::tempdir().expect("temporary directory");
        let files = MemoryFiles {
            user: dir.path().join("user.jsonl"),
            project: dir.path().join("project.jsonl"),
        };
        let mut room = Memory::open(files.clone());
        let mut thread = Memory::open(files.clone());
        room.remember("Master likes green tea.", Scope::Project)
            .expect("kept");
        let kept = thread
            .remember("The guild runs on Fridays.", Scope::Project)
            .expect("kept");
        assert_eq!(kept.id, "p2", "the second fact is numbered after the first");
        thread
            .remember("Scratch note.", Scope::Session)
            .expect("kept");
        room.reload();
        assert_eq!(Memory::open(files.clone()).facts().len(), 2);
        thread.forget("p1").expect("forgotten");
        room.reload();
        assert_eq!(
            room.facts()
                .iter()
                .map(|fact| fact.id.as_str())
                .collect::<Vec<_>>(),
            vec!["p2"],
            "a forget in one chat is seen by the other"
        );
        thread.reload();
        assert_eq!(
            thread
                .facts()
                .iter()
                .map(|fact| fact.id.as_str())
                .collect::<Vec<_>>(),
            vec!["p2", "s1"],
            "the chat's own session note is not touched by the shared file"
        );
        assert_eq!(Memory::open(files).facts().len(), 1);
    }
}
