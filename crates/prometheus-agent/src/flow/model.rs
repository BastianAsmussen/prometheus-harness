//! A flow as data: its nodes, their edges, and the rules that make it a graph worth running.
//!
//! Nothing here runs anything. A [`Flow`] is what a flow file says; [`Flow::validate`] holds it to
//! the method's rules before a model is called:
//!
//! - **An edge is a variable that crosses.** A node may read only the outputs of the nodes it
//!   `needs`, and an edge that nothing crosses is a wait for nothing, reported as a lint.
//! - **The vocabulary is four kinds of node and two more.** A splitter cuts the work into units, a
//!   worker does one unit in its own context, a code node is a shell command and never a model, a
//!   gate decides which units open, and `merge` and `ship` bring the opened ones home.
//! - **Bounds are explicit**: units per split, parallel units, attempts per unit.

use std::collections::{BTreeMap, BTreeSet};

use prometheus_policy::Lane;
use serde::Deserialize;
use serde_json::{Map, Value};

use crate::goal::{Check, Expect};
use crate::task::Mode;

/// The most units a split may return unless the flow says otherwise.
pub const DEFAULT_MAX_UNITS: usize = 12;
/// How many units run at once unless the flow says otherwise.
pub const DEFAULT_MAX_PARALLEL: usize = 4;
/// How many times a unit may be tried: the first attempt and two returns.
pub const DEFAULT_MAX_ATTEMPTS: u8 = 3;

/// The kind of a node.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Kind {
    /// A read-only model whose reply is the list of units: it decides more than any other node.
    Split,
    /// A model that does one unit in a checkout of its own, with its own check.
    Work,
    /// A shell command, never a model.
    Code,
    /// Brings the units the gate opened together in one integration checkout.
    Merge,
    /// Decides, per unit, whether it opens, goes back, waits for a person or is blocked.
    Gate,
    /// The one step a person approves: applies the integration to the workspace.
    Ship,
}

impl Kind {
    /// `split`, `work`, `code`, `merge`, `gate` or `ship`.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Split => "split",
            Self::Work => "work",
            Self::Code => "code",
            Self::Merge => "merge",
            Self::Gate => "gate",
            Self::Ship => "ship",
        }
    }
}

/// One declared input of a flow: `/flow run name key=value`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InputSpec {
    /// What it is when not given.
    #[serde(default)]
    pub default: Option<String>,
    /// Whether the run must be given it.
    #[serde(default)]
    pub required: bool,
    /// What it is for.
    #[serde(default)]
    pub description: String,
}

/// What a whole flow may spend.
#[derive(Debug, Clone, Copy, Default, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FlowBudget {
    /// Dollars, when the models' prices are known.
    #[serde(default)]
    pub usd: Option<f64>,
    /// Input plus output tokens.
    #[serde(default)]
    pub tokens: Option<u64>,
}

/// A check a node's work must pass: a command and what its result must show.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NodeCheck {
    /// The command, which may use templates.
    pub command: String,
    /// What its result must show: `exit:0` (the default), `exit:N`, `contains:S`,
    /// `not-contains:S`; `exit_zero` also reads as `exit:0`.
    #[serde(default)]
    pub expect: Option<String>,
    /// How long it may run, in seconds.
    #[serde(default = "default_timeout")]
    pub timeout: u64,
}

const fn default_timeout() -> u64 {
    600
}

impl NodeCheck {
    /// The check as the goal machinery runs it, with `command` already rendered.
    ///
    /// # Errors
    ///
    /// Says why `expect` is not one of the forms above.
    pub fn render(&self, command: String) -> Result<Check, String> {
        Ok(Check {
            command,
            expect: parse_expect(self.expect.as_deref().unwrap_or("exit:0"))?,
            timeout: self.timeout,
        })
    }
}

/// `exit:0`, `exit:5`, `exit_zero`, `contains:text`, `not-contains:text`.
pub(crate) fn parse_expect(value: &str) -> Result<Expect, String> {
    let value = value.trim();
    if value == "exit_zero" {
        return Ok(Expect::ExitZero);
    }
    let (kind, rest) = value.split_once(':').ok_or_else(|| {
        format!("`expect = {value:?}` is not exit:N, contains:S or not-contains:S")
    })?;
    let text = rest.trim().trim_matches('"').to_owned();
    match kind.trim() {
        "exit" => match rest.trim().parse::<u8>() {
            Ok(0) => Ok(Expect::ExitZero),
            Ok(code) => Ok(Expect::ExitCode(code)),
            Err(_) => Err(format!(
                "`exit:{}` is no exit code between 0 and 255",
                rest.trim()
            )),
        },
        "contains" | "not-contains" if text.is_empty() => {
            Err(format!("`expect = {value:?}` needs the text to look for"))
        }
        "contains" => Ok(Expect::Contains(text)),
        "not-contains" => Ok(Expect::NotContains(text)),
        other => Err(format!(
            "`expect = {other}:…` is not exit:N, contains:S or not-contains:S"
        )),
    }
}

/// One node of a flow.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Node {
    /// Its name, which the file gives as the table's key.
    #[serde(skip)]
    pub id: String,
    /// What it is.
    pub kind: Kind,
    /// The nodes whose output it reads, or whose units it consumes.
    #[serde(default)]
    pub needs: Vec<String>,
    /// For a worker: the split whose units it fans out over, one instance each.
    #[serde(default)]
    pub each: Option<String>,
    /// What a model node is told. May use templates.
    #[serde(default)]
    pub prompt: String,
    /// What a code node runs. May use templates.
    #[serde(default)]
    pub command: String,
    /// Where a code node runs: `workspace` for the user's checkout, else the integration
    /// checkout when it is downstream of a merge.
    #[serde(default)]
    pub cwd: Option<String>,
    /// The check a worker's output must pass, or an extra per-unit check on a gate.
    #[serde(default)]
    pub check: Option<NodeCheck>,
    /// How many times a unit may be tried, across every way it can be sent back.
    #[serde(default = "default_attempts")]
    pub max_attempts: u8,
    /// An agent type to use.
    #[serde(default)]
    pub agent: Option<String>,
    /// A model, as `provider/id`.
    #[serde(default)]
    pub model: Option<String>,
    /// An effort level.
    #[serde(default)]
    pub effort: Option<String>,
    /// `read` or `write`; a split reads, a worker writes, unless it says otherwise.
    #[serde(default)]
    pub mode: Option<String>,
    /// A lane to hold the node's units to at least: `contained`, `wide` or `closed`.
    #[serde(default)]
    pub lane: Option<String>,
    /// Environment for the node's `check` and `command`; worker shells keep their own.
    #[serde(default)]
    pub env: BTreeMap<String, String>,
}

const fn default_attempts() -> u8 {
    DEFAULT_MAX_ATTEMPTS
}

impl Node {
    /// The mode a model node runs in.
    #[must_use]
    pub fn run_mode(&self) -> Mode {
        self.mode
            .as_deref()
            .and_then(Mode::parse)
            .unwrap_or(match self.kind {
                Kind::Split => Mode::Read,
                _ => Mode::Write,
            })
    }

    /// The lane the node asks its units to be held to at least.
    #[must_use]
    pub fn floor_lane(&self) -> Lane {
        self.lane
            .as_deref()
            .and_then(Lane::parse)
            .unwrap_or_default()
    }

    /// Every template text the node holds.
    fn texts(&self) -> Vec<&str> {
        let mut texts = vec![self.prompt.as_str(), self.command.as_str()];
        if let Some(cwd) = &self.cwd {
            texts.push(cwd);
        }
        if let Some(check) = &self.check {
            texts.push(&check.command);
        }
        texts
    }
}

/// A flow: nodes and the edges between them.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Flow {
    /// Its name; the file's stem when the file does not say.
    #[serde(default)]
    pub name: String,
    /// What it is for.
    #[serde(default)]
    pub description: String,
    /// The inputs a run may be given.
    #[serde(default)]
    pub inputs: BTreeMap<String, InputSpec>,
    /// How many units run at once.
    #[serde(default = "default_parallel")]
    pub max_parallel: usize,
    /// How many units a split may return.
    #[serde(default = "default_units")]
    pub max_units: usize,
    /// Whether merge and ship go ahead with the units that are green when others fail.
    #[serde(default)]
    pub partial: bool,
    /// What the whole flow may spend.
    #[serde(default)]
    pub budget: Option<FlowBudget>,
    /// The nodes, by name.
    #[serde(default)]
    pub nodes: BTreeMap<String, Node>,
}

const fn default_parallel() -> usize {
    DEFAULT_MAX_PARALLEL
}

const fn default_units() -> usize {
    DEFAULT_MAX_UNITS
}

/// What validation found: `errors` stop a run, `lints` are advice.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Findings {
    /// Faults that make the flow unrunnable.
    pub errors: Vec<String>,
    /// Edges and shapes that work but waste time or hide a human in the middle.
    pub lints: Vec<String>,
}

impl Findings {
    /// Whether the flow may run.
    #[must_use]
    pub const fn ok(&self) -> bool {
        self.errors.is_empty()
    }
}

impl Flow {
    /// The flow with each node named by its key and the flow named `fallback` when it has no name.
    #[must_use]
    pub fn named(mut self, fallback: &str) -> Self {
        if self.name.is_empty() {
            fallback.clone_into(&mut self.name);
        }
        for (id, node) in &mut self.nodes {
            id.clone_into(&mut node.id);
        }
        self
    }

    /// The node called `id`.
    #[must_use]
    pub fn node(&self, id: &str) -> Option<&Node> {
        self.nodes.get(id)
    }

    /// The nodes that consume `id`'s output or units.
    pub fn dependents<'a>(&'a self, id: &'a str) -> impl Iterator<Item = &'a Node> {
        self.nodes
            .values()
            .filter(move |node| node.needs.iter().any(|need| need == id))
    }

    /// Whether `id` is `kind` or has an ancestor that is.
    #[must_use]
    pub fn has_ancestor(&self, id: &str, kind: Kind) -> bool {
        let mut seen = BTreeSet::new();
        let mut stack = vec![id.to_owned()];
        while let Some(at) = stack.pop() {
            let Some(node) = self.node(&at) else {
                continue;
            };
            for need in &node.needs {
                if !seen.insert(need.clone()) {
                    continue;
                }
                if self.node(need).is_some_and(|need| need.kind == kind) {
                    return true;
                }
                stack.push(need.clone());
            }
        }
        false
    }

    /// The nodes in layers: each layer's nodes depend only on earlier layers, so the nodes of a
    /// layer can run together. Empty when the graph has a cycle.
    #[must_use]
    pub fn waves(&self) -> Vec<Vec<String>> {
        let mut placed: BTreeSet<&str> = BTreeSet::new();
        let mut waves = Vec::new();
        while placed.len() < self.nodes.len() {
            let layer: Vec<&str> = self
                .nodes
                .values()
                .filter(|node| !placed.contains(node.id.as_str()))
                .filter(|node| node.needs.iter().all(|need| placed.contains(need.as_str())))
                .map(|node| node.id.as_str())
                .collect();
            if layer.is_empty() {
                return Vec::new();
            }
            placed.extend(layer.iter().copied());
            waves.push(layer.into_iter().map(str::to_owned).collect());
        }
        waves
    }

    /// Every shell command the flow would run, as written: what a person trusts a flow file for.
    #[must_use]
    pub fn commands(&self) -> Vec<String> {
        let mut commands = Vec::new();
        for node in self.nodes.values() {
            if !node.command.is_empty() {
                commands.push(format!("{}: {}", node.id, node.command));
            }
            if let Some(check) = &node.check {
                commands.push(format!("{} (check): {}", node.id, check.command));
            }
        }
        commands
    }

    /// The inputs a run uses: what was given over the defaults.
    ///
    /// # Errors
    ///
    /// Says which input is unknown or missing.
    pub fn resolve_inputs(
        &self,
        given: &BTreeMap<String, String>,
    ) -> Result<BTreeMap<String, String>, String> {
        if let Some(unknown) = given.keys().find(|key| !self.inputs.contains_key(*key)) {
            let known: Vec<&str> = self.inputs.keys().map(String::as_str).collect();
            return Err(format!(
                "flow `{}` has no input `{unknown}`; its inputs are {}",
                self.name,
                if known.is_empty() {
                    "none".to_owned()
                } else {
                    known.join(", ")
                }
            ));
        }
        let mut inputs = BTreeMap::new();
        for (name, spec) in &self.inputs {
            match given.get(name).cloned().or_else(|| spec.default.clone()) {
                Some(value) => {
                    inputs.insert(name.clone(), value);
                }
                None if spec.required => {
                    return Err(format!(
                        "flow `{}` needs `{name}`{}: pass {name}=…",
                        self.name,
                        if spec.description.is_empty() {
                            String::new()
                        } else {
                            format!(" ({})", spec.description)
                        }
                    ));
                }
                None => {}
            }
        }
        Ok(inputs)
    }

    /// Holds the flow to the method's rules. Nothing is run or called.
    #[must_use]
    pub fn validate(&self) -> Findings {
        let mut found = Findings::default();
        if self.nodes.is_empty() {
            found.errors.push("the flow has no nodes".to_owned());
            return found;
        }
        self.validate_bounds(&mut found);
        for node in self.nodes.values() {
            self.validate_node(node, &mut found);
        }
        if self.nodes.values().filter(|n| n.kind == Kind::Ship).count() > 1 {
            found
                .errors
                .push("a flow has one `ship`: a person approves one step".to_owned());
        }
        if found.ok() && self.waves().is_empty() {
            found
                .errors
                .push("the nodes' `needs` form a cycle".to_owned());
        }
        if found.ok() {
            for node in self.nodes.values() {
                self.lint_edges(node, &mut found);
            }
        }
        found
    }

    fn validate_bounds(&self, found: &mut Findings) {
        if !(1..=16).contains(&self.max_parallel) {
            found.errors.push("`max_parallel` is 1 to 16".to_owned());
        }
        if !(1..=64).contains(&self.max_units) {
            found.errors.push("`max_units` is 1 to 64".to_owned());
        }
    }

    fn validate_node(&self, node: &Node, found: &mut Findings) {
        let id = &node.id;
        for need in &node.needs {
            if need == id {
                found.errors.push(format!("`{id}` needs itself"));
            } else if !self.nodes.contains_key(need) {
                found
                    .errors
                    .push(format!("`{id}` needs `{need}`, which is not a node"));
            }
        }
        if !(1..=5).contains(&node.max_attempts) {
            found
                .errors
                .push(format!("`{id}`: `max_attempts` is 1 to 5"));
        }
        if let Some(mode) = &node.mode
            && Mode::parse(mode).is_none()
        {
            found
                .errors
                .push(format!("`{id}`: `mode` is read or write, not `{mode}`"));
        }
        if let Some(lane) = &node.lane
            && Lane::parse(lane).is_none()
        {
            found.errors.push(format!(
                "`{id}`: `lane` is contained, wide or closed, not `{lane}`"
            ));
        }
        if let Some(check) = &node.check {
            if check.command.trim().is_empty() {
                found
                    .errors
                    .push(format!("`{id}`: the check has no command"));
            }
            if let Err(why) = parse_expect(check.expect.as_deref().unwrap_or("exit:0")) {
                found.errors.push(format!("`{id}`: {why}"));
            }
        }
        self.validate_kind(node, found);
        self.validate_references(node, found);
    }

    fn validate_kind(&self, node: &Node, found: &mut Findings) {
        let id = &node.id;
        match node.kind {
            Kind::Split | Kind::Work if node.prompt.trim().is_empty() => {
                found.errors.push(format!(
                    "`{id}` is a {} and needs a `prompt`",
                    node.kind.name()
                ));
            }
            Kind::Code if node.command.trim().is_empty() => {
                found
                    .errors
                    .push(format!("`{id}` is a code node and needs a `command`"));
            }
            Kind::Gate | Kind::Merge | Kind::Ship if node.needs.is_empty() => {
                found.errors.push(format!(
                    "`{id}` is a {} and must need the nodes whose units it takes",
                    node.kind.name()
                ));
            }
            _ => {}
        }
        if matches!(node.kind, Kind::Gate | Kind::Merge) && node.needs.len() > 1 {
            found.errors.push(format!(
                "`{id}` is a {} and takes the units of exactly one node, not {}",
                node.kind.name(),
                node.needs.len()
            ));
        }
        if matches!(node.kind, Kind::Work | Kind::Gate) {
            let after = if node.kind == Kind::Work {
                Kind::Gate
            } else {
                Kind::Merge
            };
            if self
                .dependents(id)
                .filter(|next| next.kind == after)
                .count()
                > 1
            {
                found.errors.push(format!(
                    "`{id}` has more than one {} after it: units go down one chain",
                    after.name()
                ));
            }
        }
        if node.kind != Kind::Work && node.each.is_some() {
            found
                .errors
                .push(format!("`{id}`: only a `work` node has `each`"));
        }
        if let Some(each) = &node.each {
            match self.node(each) {
                Some(split) if split.kind == Kind::Split => {
                    if !node.needs.contains(each) {
                        found.errors.push(format!(
                            "`{id}` is `each` over `{each}` and must also need it"
                        ));
                    }
                }
                Some(_) => found
                    .errors
                    .push(format!("`{id}`: `each` must name a split, `{each}` is not")),
                None => found.errors.push(format!(
                    "`{id}`: `each` names `{each}`, which is not a node"
                )),
            }
        }
        if node.kind == Kind::Merge
            && !node.needs.iter().any(|need| {
                self.node(need)
                    .is_some_and(|need| matches!(need.kind, Kind::Work | Kind::Gate))
            })
        {
            found.errors.push(format!(
                "`{id}` merges units: it must need a `work` or `gate` node"
            ));
        }
        if node.kind == Kind::Ship && !self.has_ancestor(id, Kind::Merge) {
            found.errors.push(format!(
                "`{id}` ships what a `merge` made: a `merge` must come before it"
            ));
        }
        if matches!(node.kind, Kind::Gate) && !self.has_ancestor(id, Kind::Work) {
            found.errors.push(format!(
                "`{id}` is a gate and needs a `work` node before it"
            ));
        }
        if node.kind == Kind::Code
            && node
                .cwd
                .as_deref()
                .is_some_and(|cwd| cwd != "workspace" && cwd != "integration")
        {
            found
                .errors
                .push(format!("`{id}`: `cwd` is `workspace` or `integration`"));
        }
    }

    fn validate_references(&self, node: &Node, found: &mut Findings) {
        for text in node.texts() {
            for reference in references(text) {
                match reference {
                    Reference::Input(name) if !self.inputs.contains_key(&name) => {
                        found.errors.push(format!(
                            "`{}` uses `{{{{input.{name}}}}}`, which the flow does not declare",
                            node.id
                        ));
                    }
                    Reference::Node(name) => {
                        if !self.nodes.contains_key(&name) {
                            found.errors.push(format!(
                                "`{}` uses `{{{{{name}}}}}`, which is not a node",
                                node.id
                            ));
                        } else if !node.needs.contains(&name) {
                            found.errors.push(format!(
                                "`{}` reads `{{{{{name}}}}}` but does not need `{name}`: add it to `needs`, or it reads nothing",
                                node.id
                            ));
                        }
                    }
                    Reference::Unit | Reference::UnitField(_) if node.kind != Kind::Work => {
                        found.errors.push(format!(
                            "`{}` uses `{{{{unit}}}}`, which only a `work` node has",
                            node.id
                        ));
                    }
                    _ => {}
                }
            }
        }
    }

    /// An edge is a crossing when the node reads its predecessor's output, fans out over it, takes
    /// its units as a gate, merge or ship, or (for a code node) runs in the integration checkout
    /// a merge made. Any other edge is a wait for nothing.
    fn lint_edges(&self, node: &Node, found: &mut Findings) {
        if matches!(node.kind, Kind::Gate | Kind::Merge | Kind::Ship) {
            return;
        }
        let read: BTreeSet<String> = node
            .texts()
            .into_iter()
            .flat_map(references)
            .filter_map(|reference| match reference {
                Reference::Node(name) => Some(name),
                _ => None,
            })
            .collect();
        let integration = node.kind == Kind::Code
            && node.cwd.as_deref() != Some("workspace")
            && self.has_ancestor(&node.id, Kind::Merge);
        for need in &node.needs {
            let crossing = read.contains(need)
                || node.each.as_ref() == Some(need)
                || (integration
                    && self.node(need).is_some_and(|need| {
                        need.kind == Kind::Merge || self.has_ancestor(&need.id, Kind::Merge)
                    }));
            if !crossing {
                found.lints.push(format!(
                    "`{}` waits for `{need}` but reads nothing from it: no variable crosses that edge, so it is a wait for nothing. Drop it, or use `{{{{{need}}}}}`",
                    node.id
                ));
            }
        }
    }
}

/// What a `{{…}}` in a template names.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Reference {
    /// `{{input.name}}`
    Input(String),
    /// `{{brief}}`
    Brief,
    /// `{{unit}}`: the unit's id.
    Unit,
    /// `{{unit.field}}`
    UnitField(String),
    /// `{{node}}`: the output of a node.
    Node(String),
}

/// The references in `text`, in order.
#[must_use]
pub fn references(text: &str) -> Vec<Reference> {
    let mut found = Vec::new();
    let mut rest = text;
    while let Some(start) = rest.find("{{") {
        let after = &rest[start + 2..];
        let Some(end) = after.find("}}") else {
            break;
        };
        found.push(classify(after[..end].trim()));
        rest = &after[end + 2..];
    }
    found
}

fn classify(path: &str) -> Reference {
    match path {
        "brief" => Reference::Brief,
        "unit" => Reference::Unit,
        _ => path
            .strip_prefix("input.")
            .map(|name| Reference::Input(name.to_owned()))
            .or_else(|| {
                path.strip_prefix("unit.")
                    .map(|field| Reference::UnitField(field.to_owned()))
            })
            .unwrap_or_else(|| Reference::Node(path.to_owned())),
    }
}

/// One unit of work a split cut.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Unit {
    /// Its id: lowercase letters, digits, `.`, `-`, `_`; it names a checkout and a branch.
    pub id: String,
    /// The paths it may change, as globs; empty means no limit is checked.
    pub files: Vec<String>,
    /// What it may touch, in words, for the worker and for a return.
    pub scope: String,
    /// Every field the split gave it, for `{{unit.field}}`.
    pub fields: Map<String, Value>,
}

impl Unit {
    /// A unit with just an id, for a worker with no split before it.
    #[must_use]
    pub fn single(id: &str) -> Self {
        Self {
            id: id.to_owned(),
            files: Vec::new(),
            scope: String::new(),
            fields: Map::new(),
        }
    }
}

/// What a template can name while it renders.
#[derive(Debug, Clone, Default)]
pub struct Scope<'a> {
    /// The run's inputs.
    pub inputs: BTreeMap<String, String>,
    /// The flow's learned brief.
    pub brief: String,
    /// The unit a worker is on.
    pub unit: Option<&'a Unit>,
    /// The output of each node that has finished.
    pub nodes: BTreeMap<String, String>,
    /// Whether the text is a shell command: what a model produced (a unit's fields, a node's
    /// output, the brief) is then quoted as one word, so it cannot become a command. The run's
    /// inputs are the operator's own and stay as they are.
    pub shell: bool,
}

/// `template` with each `{{…}}` replaced.
///
/// # Errors
///
/// Names what could not be filled in: an unknown input, a node with no output yet, a unit field
/// the unit lacks.
pub fn render(template: &str, scope: &Scope<'_>) -> Result<String, String> {
    let mut out = String::new();
    let mut rest = template;
    while let Some(start) = rest.find("{{") {
        out.push_str(&rest[..start]);
        let after = &rest[start + 2..];
        let Some(end) = after.find("}}") else {
            out.push_str(&rest[start..]);
            return Ok(out);
        };
        out.push_str(&value(&classify(after[..end].trim()), scope)?);
        rest = &after[end + 2..];
    }
    out.push_str(rest);
    Ok(out)
}

fn value(reference: &Reference, scope: &Scope<'_>) -> Result<String, String> {
    let quoted = scope.shell
        && match reference {
            Reference::Brief | Reference::Node(_) => true,
            Reference::UnitField(field) => field != "id",
            Reference::Input(_) | Reference::Unit => false,
        };
    let text = raw(reference, scope)?;
    Ok(if quoted { shell_quote(&text) } else { text })
}

/// `text` as one shell word.
fn shell_quote(text: &str) -> String {
    format!("'{}'", text.replace('\'', "'\\''"))
}

fn raw(reference: &Reference, scope: &Scope<'_>) -> Result<String, String> {
    match reference {
        Reference::Input(name) => scope
            .inputs
            .get(name)
            .cloned()
            .ok_or_else(|| format!("the input `{name}` has no value")),
        Reference::Brief => Ok(scope.brief.clone()),
        Reference::Unit => scope
            .unit
            .map(|unit| unit.id.clone())
            .ok_or_else(|| "`{{unit}}` is used where there is no unit".to_owned()),
        Reference::UnitField(field) => {
            let unit = scope
                .unit
                .ok_or_else(|| format!("`{{{{unit.{field}}}}}` is used where there is no unit"))?;
            match field.as_str() {
                "id" => Ok(unit.id.clone()),
                "files" => Ok(unit.files.join(", ")),
                "scope" => Ok(unit.scope.clone()),
                other => unit
                    .fields
                    .get(other)
                    .map(plain)
                    .ok_or_else(|| format!("unit `{}` has no field `{other}`", unit.id)),
            }
        }
        Reference::Node(name) => scope
            .nodes
            .get(name)
            .cloned()
            .ok_or_else(|| format!("`{{{{{name}}}}}` has no output yet")),
    }
}

/// A JSON value as text a prompt can carry: strings bare, lists joined, the rest as JSON.
fn plain(value: &Value) -> String {
    match value {
        Value::String(text) => text.clone(),
        Value::Array(items) => items.iter().map(plain).collect::<Vec<_>>().join(", "),
        other => other.to_string(),
    }
}

/// The units a split's reply holds: a JSON array of objects, each with a `unit` (or `id`) name,
/// optionally `files` (globs) and `scope` (words). The array may be in a fenced block or bare.
///
/// # Errors
///
/// Says what is wrong with the reply: no array, not objects, a missing or repeated name, none at
/// all, or more than `max`.
pub fn parse_units(reply: &str, max: usize) -> Result<Vec<Unit>, String> {
    let array =
        json_array(reply).ok_or_else(|| "the reply holds no JSON array of units".to_owned())?;
    let Value::Array(items) = serde_json::from_str::<Value>(array)
        .map_err(|error| format!("the units are not valid JSON: {error}"))?
    else {
        return Err("the units are not a JSON array".to_owned());
    };
    if items.is_empty() {
        return Err("the split returned no units".to_owned());
    }
    if items.len() > max {
        return Err(format!(
            "the split returned {} units and this flow allows {max}: cut coarser",
            items.len()
        ));
    }
    let mut units: Vec<Unit> = Vec::new();
    for (index, item) in items.into_iter().enumerate() {
        let Value::Object(fields) = item else {
            return Err(format!("unit {} is not an object", index + 1));
        };
        let name = fields
            .get("unit")
            .or_else(|| fields.get("id"))
            .and_then(Value::as_str)
            .ok_or_else(|| format!("unit {} has no `unit` name", index + 1))?;
        let id = sanitize(name);
        if id.is_empty() {
            return Err(format!(
                "unit {} has a name with no usable characters",
                index + 1
            ));
        }
        if units.iter().any(|unit| unit.id == id) {
            return Err(format!("two units are called `{id}`"));
        }
        let files = match fields.get("files") {
            Some(Value::Array(globs)) => globs
                .iter()
                .filter_map(Value::as_str)
                .map(str::to_owned)
                .collect(),
            Some(Value::String(glob)) => vec![glob.clone()],
            _ => Vec::new(),
        };
        let scope = fields
            .get("scope")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned();
        units.push(Unit {
            id,
            files,
            scope,
            fields,
        });
    }
    Ok(units)
}

/// A unit name made safe for a branch and a directory.
fn sanitize(name: &str) -> String {
    let mapped: String = name
        .trim()
        .to_ascii_lowercase()
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '.' | '_') {
                c
            } else {
                '-'
            }
        })
        .collect();
    mapped.trim_matches(|c| c == '-' || c == '.').to_owned()
}

/// The first JSON array in `text`: from a fenced json block if there is one, else the first balanced
/// `[...]`.
fn json_array(text: &str) -> Option<&str> {
    let fenced = text.split("```").skip(1).step_by(2).find_map(|block| {
        let body = block.strip_prefix("json").unwrap_or(block).trim();
        body.starts_with('[').then_some(body)
    });
    if fenced.is_some() {
        return fenced;
    }
    let start = text.find('[')?;
    let (mut depth, mut in_string, mut escaped) = (0_usize, false, false);
    for (offset, c) in text[start..].char_indices() {
        if in_string {
            match (escaped, c) {
                (true, _) => escaped = false,
                (false, '\\') => escaped = true,
                (false, '"') => in_string = false,
                _ => {}
            }
            continue;
        }
        match c {
            '"' => in_string = true,
            '[' => depth += 1,
            ']' => {
                depth -= 1;
                if depth == 0 {
                    return Some(&text[start..=start + offset]);
                }
            }
            _ => {}
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn flow(toml_like: Vec<Node>) -> Flow {
        Flow {
            name: "t".to_owned(),
            description: String::new(),
            inputs: BTreeMap::from([(
                "check".to_owned(),
                InputSpec {
                    default: Some("true".to_owned()),
                    ..InputSpec::default()
                },
            )]),
            max_parallel: 4,
            max_units: 12,
            partial: false,
            budget: None,
            nodes: toml_like
                .into_iter()
                .map(|node| (node.id.clone(), node))
                .collect(),
        }
    }

    fn node(id: &str, kind: Kind, needs: &[&str]) -> Node {
        Node {
            id: id.to_owned(),
            kind,
            needs: needs.iter().map(|need| (*need).to_owned()).collect(),
            each: None,
            prompt: match kind {
                Kind::Split | Kind::Work => "do it".to_owned(),
                _ => String::new(),
            },
            command: match kind {
                Kind::Code => "true".to_owned(),
                _ => String::new(),
            },
            cwd: None,
            check: None,
            max_attempts: 3,
            agent: None,
            model: None,
            effort: None,
            mode: None,
            lane: None,
            env: BTreeMap::new(),
        }
    }

    /// split → work(each) → gate → merge → code → ship, the shape of the `port` flow.
    fn port() -> Flow {
        let mut work = node("work", Kind::Work, &["split"]);
        work.each = Some("split".to_owned());
        work.prompt = "port {{unit}} in {{unit.files}}".to_owned();
        let mut verify = node("verify", Kind::Code, &["merge"]);
        verify.command = "{{input.check}}".to_owned();
        flow(vec![
            node("split", Kind::Split, &[]),
            work,
            node("gate", Kind::Gate, &["work"]),
            node("merge", Kind::Merge, &["gate"]),
            verify,
            node("ship", Kind::Ship, &["verify"]),
        ])
    }

    #[test]
    fn a_well_formed_flow_validates_with_no_findings() {
        let found = port().validate();
        assert!(found.errors.is_empty(), "{:?}", found.errors);
        assert!(found.lints.is_empty(), "{:?}", found.lints);
    }

    #[test]
    fn the_waves_run_independent_nodes_together_and_dependents_after() {
        let flow = flow(vec![
            node("a", Kind::Code, &[]),
            node("b", Kind::Code, &[]),
            node("c", Kind::Code, &["a", "b"]),
        ]);
        assert_eq!(flow.waves(), [vec!["a", "b"], vec!["c"]]);
    }

    #[test]
    fn a_cycle_and_a_missing_need_are_errors() {
        let cyclic = flow(vec![
            node("a", Kind::Code, &["b"]),
            node("b", Kind::Code, &["a"]),
        ]);
        assert!(cyclic.validate().errors.iter().any(|e| e.contains("cycle")));
        let missing = flow(vec![node("a", Kind::Code, &["ghost"])]);
        assert!(
            missing
                .validate()
                .errors
                .iter()
                .any(|e| e.contains("ghost"))
        );
        let own = flow(vec![node("a", Kind::Code, &["a"])]);
        assert!(own.validate().errors.iter().any(|e| e.contains("itself")));
    }

    #[test]
    fn a_node_may_read_only_what_it_needs() {
        let mut reader = node("reader", Kind::Code, &[]);
        reader.command = "echo {{writer}}".to_owned();
        let found = flow(vec![node("writer", Kind::Code, &[]), reader]).validate();
        assert!(
            found
                .errors
                .iter()
                .any(|e| e.contains("does not need `writer`")),
            "{:?}",
            found.errors
        );
        let mut unknown = node("x", Kind::Code, &[]);
        unknown.command = "{{input.nope}}".to_owned();
        assert!(
            flow(vec![unknown])
                .validate()
                .errors
                .iter()
                .any(|e| e.contains("nope"))
        );
    }

    #[test]
    fn an_edge_nothing_crosses_is_a_lint_and_a_crossing_is_not() {
        let mut after = node("after", Kind::Code, &["first"]);
        after.command = "echo hi".to_owned();
        let found = flow(vec![node("first", Kind::Code, &[]), after.clone()]).validate();
        assert!(found.ok());
        assert_eq!(found.lints.len(), 1, "{:?}", found.lints);
        assert!(found.lints[0].contains("wait for nothing"));
        after.command = "echo {{first}}".to_owned();
        assert_eq!(
            flow(vec![node("first", Kind::Code, &[]), after])
                .validate()
                .lints,
            Vec::<String>::new()
        );
    }

    #[test]
    fn code_downstream_of_a_merge_crosses_the_integration_tree_unless_it_opts_out() {
        let mut flow = port();
        flow.nodes.get_mut("verify").expect("verify").command = "true".to_owned();
        assert!(
            flow.validate().lints.is_empty(),
            "{:?}",
            flow.validate().lints
        );
        flow.nodes.get_mut("verify").expect("verify").cwd = Some("workspace".to_owned());
        assert_eq!(flow.validate().lints.len(), 1);
    }

    #[test]
    fn the_kinds_hold_their_own_rules() {
        let mut flow = port();
        flow.nodes.get_mut("work").expect("work").each = None;
        assert!(
            flow.validate().ok(),
            "a work node without `each` is one unit"
        );
        flow.nodes.get_mut("work").expect("work").each = Some("gate".to_owned());
        assert!(
            flow.validate()
                .errors
                .iter()
                .any(|e| e.contains("must name a split"))
        );
        let mut flow = port();
        flow.nodes.get_mut("ship").expect("ship").needs = vec!["split".to_owned()];
        assert!(
            flow.validate()
                .errors
                .iter()
                .any(|e| e.contains("`merge` must come before"))
        );
        let mut flow = port();
        flow.nodes
            .insert("ship2".to_owned(), node("ship2", Kind::Ship, &["verify"]));
        assert!(
            flow.validate()
                .errors
                .iter()
                .any(|e| e.contains("one `ship`"))
        );
        let mut flow = port();
        flow.nodes.get_mut("work").expect("work").max_attempts = 9;
        assert!(
            flow.validate()
                .errors
                .iter()
                .any(|e| e.contains("max_attempts"))
        );
        let mut flow = port();
        flow.nodes.get_mut("work").expect("work").lane = Some("huge".to_owned());
        assert!(flow.validate().errors.iter().any(|e| e.contains("lane")));
    }

    #[test]
    fn inputs_resolve_over_defaults_and_say_what_is_wrong() {
        let mut flow = port();
        flow.inputs.insert(
            "target".to_owned(),
            InputSpec {
                required: true,
                description: "what to port".to_owned(),
                ..InputSpec::default()
            },
        );
        let given = BTreeMap::from([("target".to_owned(), "src".to_owned())]);
        let inputs = flow.resolve_inputs(&given).expect("resolved");
        assert_eq!(inputs["target"], "src");
        assert_eq!(inputs["check"], "true");
        assert!(
            flow.resolve_inputs(&BTreeMap::new())
                .expect_err("missing")
                .contains("what to port")
        );
        let extra = BTreeMap::from([("nope".to_owned(), "x".to_owned())]);
        assert!(
            flow.resolve_inputs(&extra)
                .expect_err("unknown")
                .contains("check, target")
        );
    }

    #[test]
    fn templates_fill_inputs_units_and_node_outputs() {
        let unit = Unit {
            id: "utils".to_owned(),
            files: vec!["src/utils/**".to_owned(), "tests/utils/**".to_owned()],
            scope: "the utils slice".to_owned(),
            fields: Map::from_iter([("crate".to_owned(), Value::String("utils".to_owned()))]),
        };
        let scope = Scope {
            inputs: BTreeMap::from([("check".to_owned(), "just test".to_owned())]),
            brief: "keep kwargs".to_owned(),
            unit: Some(&unit),
            nodes: BTreeMap::from([("split".to_owned(), "[...]".to_owned())]),
            shell: false,
        };
        let text = "{{ input.check }} {{unit}} {{unit.files}} {{unit.scope}} {{unit.crate}} {{brief}} {{split}}";
        assert_eq!(
            render(text, &scope).expect("rendered"),
            "just test utils src/utils/**, tests/utils/** the utils slice utils keep kwargs [...]"
        );
        assert!(
            render("{{input.x}}", &scope)
                .expect_err("unknown")
                .contains("`x`")
        );
        assert!(
            render("{{unit.nope}}", &scope)
                .expect_err("field")
                .contains("nope")
        );
        assert!(
            render("{{later}}", &scope)
                .expect_err("no output")
                .contains("no output yet")
        );
        assert!(
            render("{{unit}}", &Scope::default())
                .expect_err("no unit")
                .contains("no unit")
        );
        assert_eq!(
            render("no braces {", &scope).expect("literal"),
            "no braces {"
        );
    }

    #[test]
    fn in_a_command_what_a_model_produced_is_quoted_and_what_the_operator_gave_is_not() {
        let unit = Unit {
            id: "u".to_owned(),
            files: Vec::new(),
            scope: String::new(),
            fields: Map::from_iter([(
                "name".to_owned(),
                Value::String("x; rm -rf /; 'y'".to_owned()),
            )]),
        };
        let scope = Scope {
            inputs: BTreeMap::from([("check".to_owned(), "just test".to_owned())]),
            brief: String::new(),
            unit: Some(&unit),
            nodes: BTreeMap::from([("split".to_owned(), "a b".to_owned())]),
            shell: true,
        };
        assert_eq!(
            render("{{input.check}} {{unit}} {{unit.name}} {{split}}", &scope).expect("rendered"),
            "just test u 'x; rm -rf /; '\\''y'\\''' 'a b'"
        );
        let plain = Scope {
            shell: false,
            ..scope
        };
        assert_eq!(
            render("{{unit.name}}", &plain).expect("rendered"),
            "x; rm -rf /; 'y'",
            "a prompt is not a command"
        );
    }

    #[test]
    fn references_are_found_in_order() {
        assert_eq!(
            references("a {{input.x}} b {{ brief }} {{unit.f}} {{n}} {{unit}}"),
            [
                Reference::Input("x".to_owned()),
                Reference::Brief,
                Reference::UnitField("f".to_owned()),
                Reference::Node("n".to_owned()),
                Reference::Unit,
            ]
        );
    }

    #[test]
    fn units_are_read_from_a_fenced_or_a_bare_array() {
        let fenced = "Here you go:\n```json\n[{\"unit\":\"Utils\",\"files\":[\"src/utils/**\"],\"scope\":\"utils\",\"crate\":\"u\"}, {\"id\":\"api v2\"}]\n```\nDone.";
        let units = parse_units(fenced, 12).expect("units");
        assert_eq!(units[0].id, "utils");
        assert_eq!(units[0].files, ["src/utils/**"]);
        assert_eq!(units[0].fields["crate"], "u");
        assert_eq!(units[1].id, "api-v2");
        let bare = "I would cut it so: [{\"unit\":\"a\"},{\"unit\":\"b\"}] and then stop";
        assert_eq!(parse_units(bare, 12).expect("units").len(), 2);
        let tricky = r#"[{"unit":"a","scope":"has ] and [ inside"}]"#;
        assert_eq!(
            parse_units(tricky, 12).expect("units")[0].scope,
            "has ] and [ inside"
        );
    }

    #[test]
    fn bad_units_say_what_is_wrong() {
        assert!(
            parse_units("no array here", 12)
                .expect_err("none")
                .contains("no JSON array")
        );
        assert!(
            parse_units("[]", 12)
                .expect_err("empty")
                .contains("no units")
        );
        assert!(
            parse_units("[1]", 12)
                .expect_err("scalar")
                .contains("not an object")
        );
        assert!(
            parse_units("[{\"files\":[]}]", 12)
                .expect_err("name")
                .contains("no `unit` name")
        );
        assert!(
            parse_units("[{\"unit\":\"a\"},{\"unit\":\"A\"}]", 12)
                .expect_err("repeat")
                .contains("two units are called `a`")
        );
        assert!(
            parse_units("[{\"unit\":\"a\"},{\"unit\":\"b\"}]", 1)
                .expect_err("many")
                .contains("allows 1")
        );
        assert!(
            parse_units("[{\"unit\":\"---\"}]", 12)
                .expect_err("name")
                .contains("no usable")
        );
    }

    #[test]
    fn a_check_renders_with_its_expectation() {
        let check = NodeCheck {
            command: "x".to_owned(),
            expect: Some("contains:\"ok\"".to_owned()),
            timeout: 5,
        };
        let rendered = check.render("just test".to_owned()).expect("rendered");
        assert_eq!(rendered.command, "just test");
        assert_eq!(rendered.expect, Expect::Contains("ok".to_owned()));
        assert_eq!(rendered.timeout, 5);
        for (text, want) in [
            ("exit_zero", Expect::ExitZero),
            ("exit:0", Expect::ExitZero),
            ("exit:3", Expect::ExitCode(3)),
            ("not-contains:bad", Expect::NotContains("bad".to_owned())),
        ] {
            assert_eq!(parse_expect(text).expect("parsed"), want, "{text}");
        }
        parse_expect("exit:300").unwrap_err();
        parse_expect("contains:").unwrap_err();
        parse_expect("sometimes").unwrap_err();
    }

    #[test]
    fn a_gate_or_merge_takes_one_node_and_a_node_has_one_of_each_after_it() {
        let mut flow = port();
        flow.nodes.get_mut("merge").expect("merge").needs =
            vec!["gate".to_owned(), "work".to_owned()];
        assert!(
            flow.validate()
                .errors
                .iter()
                .any(|e| e.contains("exactly one node")),
            "{:?}",
            flow.validate().errors
        );
        let mut flow = port();
        flow.nodes
            .insert("gate2".to_owned(), node("gate2", Kind::Gate, &["work"]));
        assert!(
            flow.validate()
                .errors
                .iter()
                .any(|e| e.contains("more than one gate")),
            "{:?}",
            flow.validate().errors
        );
    }

    #[test]
    fn the_commands_a_flow_would_run_are_listed_for_trust() {
        let mut flow = port();
        flow.nodes.get_mut("work").expect("work").check = Some(NodeCheck {
            command: "just test".to_owned(),
            expect: None,
            timeout: 60,
        });
        let commands = flow.commands();
        assert!(commands.contains(&"verify: {{input.check}}".to_owned()));
        assert!(commands.contains(&"work (check): just test".to_owned()));
    }
}
