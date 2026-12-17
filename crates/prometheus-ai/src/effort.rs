//! How hard a model works before it answers: one vocabulary for every API, each spelling it
//! its own way.
//!
//! Anthropic takes `output_config.effort`, Chat Completions `reasoning_effort`, the Responses API
//! `reasoning.effort`, and Gemini a thinking level or budget. Models differ in which levels they
//! take, so [`levels`] says what to offer and [`Effort::spelling`] refuses the rest instead of
//! sending something a server would reject.

use serde::{Deserialize, Serialize};

/// How much a model thinks before answering.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Effort {
    /// Do not think: the fastest, and the least capable at anything that needs a plan.
    Off,
    /// A little; above `Off`, below `Low`.
    Minimal,
    /// Fast; for simple tasks and subagents.
    Low,
    /// The middle.
    Medium,
    /// Thorough; the harness's default for agentic coding.
    High,
    /// Between `High` and `Max`.
    XHigh,
    /// Most thorough, regardless of cost.
    Max,
}

/// The API an effort is spelled for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Api {
    /// The Anthropic Messages API.
    Anthropic,
    /// OpenAI Chat Completions, and servers that speak it.
    Chat,
    /// The OpenAI Responses API.
    Responses,
    /// Google's Gemini API.
    Gemini,
}

impl Effort {
    /// Every level, least work first.
    pub const ALL: &'static [Self] = &[
        Self::Off,
        Self::Minimal,
        Self::Low,
        Self::Medium,
        Self::High,
        Self::XHigh,
        Self::Max,
    ];

    /// How this level is written in the config and on the command line.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Minimal => "minimal",
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
            Self::XHigh => "xhigh",
            Self::Max => "max",
        }
    }

    /// The level `text` names, as the config and the command line spell it. `none` is accepted
    /// for `off`, since that is what Chat Completions calls it.
    #[must_use]
    pub fn parse(text: &str) -> Option<Self> {
        match text.trim().to_ascii_lowercase().as_str() {
            "off" | "none" => Some(Self::Off),
            "minimal" => Some(Self::Minimal),
            "low" => Some(Self::Low),
            "medium" => Some(Self::Medium),
            "high" => Some(Self::High),
            "xhigh" | "x-high" => Some(Self::XHigh),
            "max" => Some(Self::Max),
            _ => None,
        }
    }

    /// The value to send for `api`, as the server spells it; `None` when nothing should be
    /// sent, either because the level is off or because it is not one of this API's.
    ///
    /// The string is what goes into the API's own field: `output_config.effort`,
    /// `reasoning_effort`, `reasoning.effort`, or a Gemini thinking level.
    #[must_use]
    pub const fn spelling(self, api: Api) -> Option<&'static str> {
        match api {
            Api::Anthropic => match self {
                Self::Low => Some("low"),
                Self::Medium => Some("medium"),
                Self::High => Some("high"),
                Self::XHigh => Some("xhigh"),
                Self::Max => Some("max"),
                Self::Off | Self::Minimal => None,
            },
            // Chat Completions and the Responses API name the same levels; only the field they
            // go in differs, and that is set where the body is built.
            Api::Chat | Api::Responses => match self {
                Self::Off => Some("none"),
                Self::Minimal => Some("minimal"),
                Self::Low => Some("low"),
                Self::Medium => Some("medium"),
                Self::High => Some("high"),
                Self::XHigh => Some("xhigh"),
                Self::Max => None,
            },
            Api::Gemini => match self {
                Self::Off | Self::Minimal => Some("minimal"),
                Self::Low => Some("low"),
                Self::Medium => Some("medium"),
                Self::High | Self::XHigh | Self::Max => Some("high"),
            },
        }
    }

    /// How `self` is spelled for `model` on `api`. Kimi K3 and `kimi-for-coding` accept only
    /// `low`, `high` and `max` (and reject `off`/`none` with HTTP 400); `kimi-for-coding-highspeed`
    /// takes no effort parameter at all.
    #[must_use]
    pub fn spelling_for_model(self, api: Api, model: &str) -> Option<&'static str> {
        if is_kimi_highspeed(model) {
            return None;
        }
        if is_kimi_reasoning_model(model) {
            return match self {
                Self::Low => Some("low"),
                Self::Medium | Self::High => Some("high"),
                Self::XHigh | Self::Max => Some("max"),
                Self::Off | Self::Minimal => None,
            };
        }
        // DeepSeek V4 thinks at `low`, `high` or `max` (its API maps the others onto these).
        if is_deepseek_v4(model) {
            return match self {
                Self::Low => Some("low"),
                Self::Medium | Self::High => Some("high"),
                Self::XHigh | Self::Max => Some("max"),
                Self::Off | Self::Minimal => None,
            };
        }
        self.spelling(api)
    }

    /// A Gemini thinking budget, in tokens, for APIs that take a budget rather than a level
    /// (Gemini 2.5). `None` asks the model to decide for itself.
    #[must_use]
    pub const fn thinking_budget(self) -> Option<u32> {
        match self {
            Self::Off => Some(0),
            Self::Minimal => Some(1_024),
            Self::Low => Some(4_096),
            Self::Medium => Some(12_288),
            Self::High => Some(24_576),
            Self::XHigh => Some(49_152),
            Self::Max => Some(0x0001_0000),
        }
    }
}

/// The levels `model`, reached through `api`, takes, least work first. The first is the one to
/// use when nothing says otherwise and the config's default is not among them.
#[must_use]
pub fn levels(api: Api, model: &str) -> Vec<Effort> {
    if is_kimi_highspeed(model) {
        return Vec::new();
    }
    if is_kimi_reasoning_model(model) {
        return vec![Effort::Low, Effort::High, Effort::Max];
    }
    if is_deepseek_v4(model) {
        return vec![Effort::Low, Effort::High, Effort::Max];
    }
    let offered: &[Effort] = match api {
        Api::Anthropic => {
            if anthropic_takes_effort(model) {
                &[
                    Effort::Low,
                    Effort::Medium,
                    Effort::High,
                    Effort::XHigh,
                    Effort::Max,
                ]
            } else {
                // Older models think as much as they think; there is no knob.
                return Vec::new();
            }
        }
        Api::Chat | Api::Responses => &[
            Effort::Off,
            Effort::Minimal,
            Effort::Low,
            Effort::Medium,
            Effort::High,
            Effort::XHigh,
        ],
        Api::Gemini => &[
            Effort::Off,
            Effort::Minimal,
            Effort::Low,
            Effort::Medium,
            Effort::High,
        ],
    };
    offered.to_vec()
}

/// DeepSeek V4, whatever the provider calls it (`deepseek-v4.1-flash-1214`, `deepseek-v41-flash`):
/// its `reasoning_effort` takes `low`, `high` and `max`, not OpenAI's list.
pub(crate) fn is_deepseek_v4(model: &str) -> bool {
    model
        .rsplit('/')
        .next()
        .unwrap_or(model)
        .to_ascii_lowercase()
        .starts_with("deepseek-v4")
}

fn is_kimi_highspeed(model: &str) -> bool {
    let bare = model
        .rsplit('/')
        .next()
        .unwrap_or(model)
        .to_ascii_lowercase();
    bare == "kimi-for-coding-highspeed"
}

fn is_kimi_reasoning_model(model: &str) -> bool {
    let bare = model
        .rsplit('/')
        .next()
        .unwrap_or(model)
        .to_ascii_lowercase();
    bare == "kimi-for-coding"
        || bare == "k3"
        || bare.starts_with("k3-")
        || bare.starts_with("k3.")
        || bare.starts_with("kimi-k")
}

/// Whether `model` takes `output_config.effort`: Claude 5 and later, and the fable and mythos
/// families, which think adaptively.
#[must_use]
pub fn anthropic_takes_effort(model: &str) -> bool {
    let model = model.trim_start_matches("anthropic/").to_ascii_lowercase();
    if ["fable", "mythos"]
        .iter()
        .any(|family| model.contains(family))
    {
        return true;
    }
    let Some(rest) = model.split("claude-").nth(1) else {
        return false;
    };
    ["opus", "sonnet", "haiku"].iter().any(|family| {
        let Some(tail) = rest
            .strip_prefix(family)
            .and_then(|tail| tail.strip_prefix('-').or_else(|| tail.strip_prefix('.')))
        else {
            return false;
        };
        let major: u32 = tail
            .split(|c: char| !c.is_ascii_digit())
            .next()
            .unwrap_or_default()
            .parse()
            .unwrap_or_default();
        major >= 5
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_api_spells_the_levels_it_takes() {
        assert_eq!(Effort::High.spelling(Api::Anthropic), Some("high"));
        assert_eq!(Effort::XHigh.spelling(Api::Anthropic), Some("xhigh"));
        assert_eq!(Effort::Off.spelling(Api::Anthropic), None, "omitted");
        assert_eq!(
            Effort::Minimal.spelling(Api::Anthropic),
            None,
            "not a level"
        );
        assert_eq!(Effort::Off.spelling(Api::Chat), Some("none"));
        assert_eq!(Effort::Max.spelling(Api::Chat), None, "not a level");
        assert_eq!(Effort::Max.spelling(Api::Gemini), Some("high"));
        assert_eq!(Effort::Off.spelling(Api::Gemini), Some("minimal"));
        assert_eq!(Effort::Medium.thinking_budget(), Some(12_288));
    }

    #[test]
    fn deepseek_v4_thinks_at_its_own_three_levels_whoever_serves_it() {
        for model in [
            "deepseek-v4.1-flash-1214",
            "cheap/deepseek-v4-pro",
            "deepseek-v41-flash-1214",
        ] {
            assert_eq!(
                levels(Api::Chat, model),
                [Effort::Low, Effort::High, Effort::Max],
                "{model}"
            );
            assert_eq!(
                Effort::Max.spelling_for_model(Api::Chat, model),
                Some("max")
            );
            assert_eq!(
                Effort::XHigh.spelling_for_model(Api::Chat, model),
                Some("max")
            );
            assert_eq!(
                Effort::Medium.spelling_for_model(Api::Chat, model),
                Some("high")
            );
        }
        // Earlier DeepSeeks keep the chat API's list.
        assert!(!levels(Api::Chat, "deepseek-r1").contains(&Effort::Max));
    }

    #[test]
    fn levels_are_named_and_read_back() {
        for effort in Effort::ALL {
            assert_eq!(Effort::parse(effort.name()), Some(*effort));
        }
        assert_eq!(Effort::parse("NONE"), Some(Effort::Off));
        assert_eq!(Effort::parse("x-high"), Some(Effort::XHigh));
        assert_eq!(Effort::parse("ludicrous"), None);
    }

    #[test]
    fn only_models_with_an_effort_knob_offer_levels() {
        assert!(anthropic_takes_effort("claude-opus-5-5"));
        assert!(anthropic_takes_effort("claude-sonnet-5-5"));
        assert!(anthropic_takes_effort("anthropic/claude-haiku-5-5"));
        assert!(anthropic_takes_effort("claude-fable-5-2"));
        assert!(!anthropic_takes_effort("claude-opus-4-8"));
        assert!(!anthropic_takes_effort("gpt-5"));
        assert_eq!(
            levels(Api::Anthropic, "claude-opus-4-8"),
            Vec::<Effort>::new(),
            "no knob to turn"
        );
        assert_eq!(levels(Api::Anthropic, "claude-opus-5-5").len(), 5);
        assert_eq!(levels(Api::Chat, "anything").first(), Some(&Effort::Off));
    }
}
