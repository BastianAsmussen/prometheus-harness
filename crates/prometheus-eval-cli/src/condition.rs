//! Experimental conditions: guidance, harness layers and permission mode.

#![expect(
    clippy::struct_excessive_bools,
    reason = "one switch per harness layer mirrors the layer configuration"
)]
#![expect(
    clippy::too_many_arguments,
    reason = "the command-line condition builder takes each option once"
)]

use std::str::FromStr;

use prometheus_agent::tips::{Grade, TIPS};
use prometheus_mind::Layers;
use serde::{Deserialize, Serialize};

use crate::suite::TaskEntry;

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct LayerConfig {
    pub goals: bool,
    pub todos: bool,
    pub plan: bool,
    pub guardrails: bool,
    pub intuition: bool,
    pub sensors: bool,
    pub memory: bool,
    pub packs: bool,
    pub subagents: bool,
    pub spark: bool,
    pub deliberation: bool,
    pub review: bool,
    pub selfmod: bool,
}

impl LayerConfig {
    /// The baseline evaluation harness: loop guardrails and subagents are on; optional guidance
    /// and oversight layers stay off.
    #[must_use]
    pub const fn baseline() -> Self {
        Self {
            goals: false,
            todos: false,
            plan: false,
            guardrails: true,
            intuition: false,
            sensors: false,
            memory: false,
            packs: false,
            subagents: true,
            spark: false,
            deliberation: false,
            review: false,
            selfmod: false,
        }
    }

    pub fn set(&mut self, name: &str, on: bool) -> Result<(), String> {
        let slot = match name {
            "goals" => &mut self.goals,
            "todos" => &mut self.todos,
            "plan" => &mut self.plan,
            "guardrails" => &mut self.guardrails,
            "intuition" => &mut self.intuition,
            "sensors" => &mut self.sensors,
            "memory" => &mut self.memory,
            "packs" => &mut self.packs,
            "subagents" => &mut self.subagents,
            "spark" => &mut self.spark,
            "deliberation" => &mut self.deliberation,
            "review" => &mut self.review,
            "selfmod" => &mut self.selfmod,
            other => return Err(format!("no layer is named `{other}`")),
        };
        *slot = on;
        Ok(())
    }

    #[must_use]
    pub const fn to_layers(&self) -> Layers {
        Layers {
            goals: self.goals,
            todos: self.todos,
            plan: self.plan,
            guardrails: self.guardrails,
            intuition: self.intuition,
            sensors: self.sensors,
            memory: self.memory,
            packs: self.packs,
            subagents: self.subagents,
            spark: self.spark,
            deliberation: self.deliberation,
            review: self.review,
            selfmod: self.selfmod,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct GuidanceSelection {
    /// Where the guidance came from: `none`, `fixed`, `manual-weak-skills`, or a record path.
    pub source: String,
    pub grade: Option<String>,
    pub weak_skills: Vec<String>,
    /// Suite fingerprint the selection was made on, when known.
    pub selection_suite_fingerprint: Option<String>,
    /// Whether selection and evaluation share a suite fingerprint.
    pub contaminated: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Condition {
    /// Arm name, one path segment.
    pub name: String,
    pub kind: String,
    /// Exact note injected with `Agent::set_tips`, or `None` for baseline.
    pub tips_note: Option<String>,
    pub guidance: GuidanceSelection,
    pub layers: LayerConfig,
    pub permissions: String,
    pub network: bool,
}

impl Condition {
    pub fn parse(
        kind: &str,
        name: Option<&str>,
        tips_grade: Option<&str>,
        weak_skills: &[String],
        guidance_text: Option<&str>,
        selection_suite_fingerprint: Option<&str>,
        eval_suite_fingerprint: Option<&str>,
        layer_overrides: &[String],
        permissions: &str,
        network: bool,
    ) -> Result<Self, String> {
        let mut layers = LayerConfig::baseline();
        for setting in layer_overrides {
            let (layer, value) = setting
                .split_once('=')
                .ok_or_else(|| format!("`{setting}` is not `layer=on|off`"))?;
            let on = match value {
                "on" | "true" | "1" => true,
                "off" | "false" | "0" => false,
                other => return Err(format!("`{other}` is not `on` or `off`")),
            };
            layers.set(layer.trim(), on)?;
        }
        let mode = match permissions {
            "read-only" | "workspace-write" | "unrestricted" => permissions,
            other => return Err(format!("unknown permission mode `{other}`")),
        };
        let mut condition = Self {
            name: name.unwrap_or(kind).to_owned(),
            kind: kind.to_owned(),
            tips_note: None,
            guidance: GuidanceSelection {
                source: "none".to_owned(),
                grade: None,
                weak_skills: Vec::new(),
                selection_suite_fingerprint: None,
                contaminated: false,
            },
            layers,
            permissions: mode.to_owned(),
            network,
        };
        match kind {
            "baseline" => {}
            "fixed-tips" => {
                let note = guidance_text.map_or_else(fixed_tips_note, str::to_owned);
                condition.tips_note = Some(note);
                condition.guidance = GuidanceSelection {
                    source: "fixed".to_owned(),
                    grade: None,
                    weak_skills: Vec::new(),
                    selection_suite_fingerprint: None,
                    contaminated: false,
                };
            }
            "adaptive" | "adaptive-legacy" => {
                let grade = tips_grade.unwrap_or("D");
                let parsed =
                    Grade::from_str(grade).map_err(|error| format!("--tips-grade: {error}"))?;
                let weak: Vec<String> = weak_skills
                    .iter()
                    .map(|tag| tag.trim().to_owned())
                    .filter(|tag| !tag.is_empty())
                    .collect();
                let note = parsed
                    .note_for(&weak)
                    .ok_or_else(|| "the chosen grade carries no tips".to_owned())?;
                let contaminated = match (selection_suite_fingerprint, eval_suite_fingerprint) {
                    (Some(selection), Some(eval)) => selection == eval,
                    _ => weak.is_empty(),
                };
                condition.tips_note = Some(note);
                condition.guidance = GuidanceSelection {
                    source: if selection_suite_fingerprint.is_some() {
                        "selection-record".to_owned()
                    } else {
                        "manual-weak-skills".to_owned()
                    },
                    grade: Some(parsed.name().to_owned()),
                    weak_skills: weak,
                    selection_suite_fingerprint: selection_suite_fingerprint.map(str::to_owned),
                    contaminated,
                };
            }
            "custom-tips" => {
                let text = guidance_text
                    .ok_or_else(|| "--condition custom-tips needs --guidance-text".to_owned())?;
                condition.tips_note = Some(text.to_owned());
                "custom".clone_into(&mut condition.guidance.source);
            }
            other => return Err(format!("unknown condition `{other}`")),
        }
        Ok(condition)
    }

    /// Whether this condition is explicitly exploratory or contaminated and must not be pre-
    /// registered as confirmatory evidence.
    #[must_use]
    pub fn is_exploratory(&self) -> bool {
        self.guidance.contaminated
            || self.kind == "adaptive"
            || self.kind == "adaptive-legacy"
            || self.kind == "custom-tips"
    }

    #[must_use]
    pub fn tips_hash(&self) -> Option<String> {
        self.tips_note.as_ref().map(|note| {
            let mut hasher = blake3::Hasher::new();
            hasher.update(note.as_bytes());
            hasher.finalize().to_hex().to_string()[..16].to_owned()
        })
    }
}

/// The six fixed working tips without a model-specific grade claim.
#[must_use]
pub fn fixed_tips_note() -> String {
    let mut text = String::from("Working guidance for this evaluation run:");
    for tip in TIPS {
        text.push_str("\n- ");
        text.push_str(tip);
    }
    text
}

/// Compute weak skill tags from task-level results: tasks whose pass rate is below half.
#[must_use]
pub fn weak_skills_from(tasks: &[(&TaskEntry, f64)]) -> Vec<String> {
    let mut weak: Vec<String> = tasks
        .iter()
        .filter(|(_, score)| *score < 0.5)
        .flat_map(|(entry, _)| entry.task.skills.iter().cloned())
        .collect();
    weak.sort();
    weak.dedup();
    weak
}
