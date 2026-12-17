//! Flows: a graph of agents with a check on every unit and a person at the last step.
//!
//! A flow is the shape of work the method calls a graph: a *split* cuts it into units, a *worker*
//! does each unit in a checkout of its own, a *gate* decides which units open, a *merge* brings
//! the opened ones together, code nodes check the whole, and one *ship* asks a person. The loop
//! lives inside a unit (produce, check, correct, repeat until green); the graph lives between.
//!
//! The pieces:
//!
//! - [`model`]: a flow as data, and the rules that make it worth running.
//!
//! Nothing here asks a person anything but `ship`, and `ship` is the only prompt in a run.

pub mod chain;
pub mod event;
pub mod model;
pub mod report;
pub mod run;
#[cfg(test)]
mod run_tests;
pub mod shared;
pub mod ship;
pub mod stage;
pub mod store;
#[cfg(test)]
mod testing;
pub mod tool;
pub mod unit;
pub mod verify;

/// Where a run's events go: shared by every unit's task, so it is cheap to clone and safe to call
/// from any of them.
pub type Sink = std::sync::Arc<dyn Fn(crate::Event) + Send + Sync>;

pub use event::{FlowEvent, NodeState, RunStatus};
pub use model::{
    DEFAULT_MAX_ATTEMPTS, DEFAULT_MAX_PARALLEL, DEFAULT_MAX_UNITS, Findings, Flow, FlowBudget,
    InputSpec, Kind, Node, NodeCheck, Reference, Scope, Unit, parse_units, references, render,
};
pub use prometheus_policy::Lane;
pub use run::{Finished, Runner};
pub use shared::{Options, Trust, UnitResult};
pub use store::{
    FlowStore, Learn, Lesson, MemoryStore, ReturnRecord, RunRecord, UnitHistory, UnitRecord,
};
pub use tool::{FlowHost, FlowInfo, FlowTool, Loaded, plan};
