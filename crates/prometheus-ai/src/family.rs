//! Which family and weight class a model belongs to, from its id alone.
//!
//! Two questions need an answer that does not depend on which provider serves the model:
//! whether a judge and the model it judges are the same kind of model (a judge that shares its
//! target's family is biased toward the target's own habits), and how sturdy a model is likely to
//! be before anything has been measured (a small, fast model drops a style sooner than a
//! frontier one). [`family_of`] and [`scale_of`] are the one place that matches ids for either, the
//! way `effort` is for reasoning levels. They guess from the name, so an unknown id gets
//! [`Family::Other`] and [`Scale::Mid`]; nothing here is ever a promise about a model.

/// The lineage a model comes from, whoever serves it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Family {
    /// Claude, however it is reached.
    Anthropic,
    /// GPT, the o-series and Codex.
    OpenAi,
    /// Gemini and Gemma.
    Google,
    /// DeepSeek.
    DeepSeek,
    /// Kimi and Moonshot.
    Kimi,
    /// Qwen.
    Qwen,
    /// Llama.
    Llama,
    /// Mistral, Mixtral and Codestral.
    Mistral,
    /// Grok.
    Grok,
    /// GLM, Z.ai's line.
    Glm,
    /// `MiniMax`.
    MiniMax,
    /// Nothing above matched.
    Other,
}

/// How much model there is, as far as the name says.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Scale {
    /// A small or fast model (`flash`, `mini`, `nano`, `haiku`, an 8B): cheap, and quick to drop
    /// a style.
    Small,
    /// Anything the name does not place at either end.
    Mid,
    /// A flagship (`opus`, `pro`, `max`, `ultra`, `fable`): the least likely to drift.
    Frontier,
}

impl Family {
    /// A short lower-case word for the family, for tables and messages.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Anthropic => "anthropic",
            Self::OpenAi => "openai",
            Self::Google => "google",
            Self::DeepSeek => "deepseek",
            Self::Kimi => "kimi",
            Self::Qwen => "qwen",
            Self::Llama => "llama",
            Self::Mistral => "mistral",
            Self::Grok => "grok",
            Self::Glm => "glm",
            Self::MiniMax => "minimax",
            Self::Other => "other",
        }
    }
}

/// The part of `id` after the last `/`, lower-cased: `cheapinf/deepseek-v4.1-flash-1214` is
/// `deepseek-v4.1-flash-1214`, whoever serves it.
fn bare(id: &str) -> String {
    id.rsplit('/').next().unwrap_or(id).to_ascii_lowercase()
}

/// The family of `model`, given as `provider/id` or as the bare id.
///
/// The provider is only a hint (a reseller named for its own brand says nothing about the model),
/// so the id decides first and the provider is consulted only when the id is not recognised.
#[must_use]
pub fn family_of(provider: &str, model: &str) -> Family {
    let id = bare(model);
    let by_id = |id: &str| -> Option<Family> {
        let table: &[(&[&str], Family)] = &[
            (&["claude", "fable", "mythos"], Family::Anthropic),
            (&["deepseek"], Family::DeepSeek),
            (&["kimi", "moonshot"], Family::Kimi),
            (&["qwen", "qwq"], Family::Qwen),
            (&["llama"], Family::Llama),
            (
                &["mistral", "mixtral", "codestral", "ministral", "devstral"],
                Family::Mistral,
            ),
            (&["grok"], Family::Grok),
            (&["glm"], Family::Glm),
            (&["minimax"], Family::MiniMax),
            (&["gemini", "gemma"], Family::Google),
        ];
        for (needles, family) in table {
            if needles.iter().any(|needle| id.contains(needle)) {
                return Some(*family);
            }
        }
        let openai = id.starts_with("gpt")
            || id.starts_with("codex")
            || id.starts_with("chatgpt")
            || id.starts_with("o1")
            || id.starts_with("o3")
            || id.starts_with("o4");
        openai.then_some(Family::OpenAi)
    };
    if let Some(family) = by_id(&id) {
        return family;
    }
    match provider.to_ascii_lowercase().as_str() {
        "anthropic" | "claude-code" => Family::Anthropic,
        "openai" | "codex" => Family::OpenAi,
        "gemini" | "google" | "antigravity" => Family::Google,
        "deepseek" => Family::DeepSeek,
        "kimi" | "kimi-code" | "moonshot" => Family::Kimi,
        "grok" | "xai" => Family::Grok,
        _ => Family::Other,
    }
}

/// How much model `model` is, from its name.
#[must_use]
pub fn scale_of(model: &str) -> Scale {
    let id = bare(model);
    let words: Vec<&str> = id
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|word| !word.is_empty())
        .collect();
    let has = |needle: &str| words.contains(&needle);
    // A parameter count in the name ("8b", "27b") is the strongest sign there is.
    let billions = words.iter().find_map(|word| {
        word.strip_suffix('b')
            .and_then(|digits| digits.parse::<u32>().ok())
    });
    if let Some(billions) = billions {
        return match billions {
            0..=14 => Scale::Small,
            15..=100 => Scale::Mid,
            _ => Scale::Frontier,
        };
    }
    let small = [
        "flash", "mini", "nano", "lite", "small", "haiku", "tiny", "air",
    ];
    let big = [
        "opus", "pro", "max", "ultra", "fable", "mythos", "large", "heavy",
    ];
    // `claude-opus-5-5` is large and `claude-haiku-5-5` small whatever else is in the name; a
    // name with both ("flash" and "pro") is a middle model.
    match (
        small.iter().any(|word| has(word)),
        big.iter().any(|word| has(word)),
    ) {
        (true, false) => Scale::Small,
        (false, true) => Scale::Frontier,
        _ => Scale::Mid,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_id_decides_the_family_whoever_serves_it() {
        assert_eq!(
            family_of("cheapinf", "cheapinf/deepseek-v4.1-flash-1214"),
            Family::DeepSeek
        );
        assert_eq!(
            family_of("openrouter", "anthropic/claude-opus-5-5"),
            Family::Anthropic
        );
        assert_eq!(family_of("openrouter", "qwen3-coder"), Family::Qwen);
        assert_eq!(family_of("openai", "gpt-5"), Family::OpenAi);
        assert_eq!(family_of("openai", "o3-mini"), Family::OpenAi);
        assert_eq!(family_of("x", "gemini-3-pro"), Family::Google);
    }

    #[test]
    fn the_provider_is_only_consulted_when_the_id_says_nothing() {
        assert_eq!(family_of("anthropic", "some-new-name"), Family::Anthropic);
        assert_eq!(family_of("grok", "x1"), Family::Grok);
        assert_eq!(family_of("mystery", "x1"), Family::Other);
        // An id that names a family beats a provider that names another.
        assert_eq!(family_of("anthropic", "deepseek-v4"), Family::DeepSeek);
    }

    #[test]
    fn the_name_places_a_model_on_the_scale() {
        assert_eq!(scale_of("cheapinf/deepseek-v4.1-flash-1214"), Scale::Small);
        assert_eq!(scale_of("claude-haiku-5-5"), Scale::Small);
        assert_eq!(scale_of("gpt-5-mini"), Scale::Small);
        assert_eq!(scale_of("claude-opus-5-5"), Scale::Frontier);
        assert_eq!(scale_of("gemini-3-pro"), Scale::Frontier);
        assert_eq!(scale_of("claude-sonnet-5-5"), Scale::Mid);
        assert_eq!(scale_of("llama-3.1-8b-instruct"), Scale::Small);
        assert_eq!(scale_of("qwen3-32b"), Scale::Mid);
        assert_eq!(scale_of("llama-3.1-405b"), Scale::Frontier);
        assert_eq!(scale_of("nothing-to-go-on"), Scale::Mid);
        assert_eq!(scale_of("flash-pro"), Scale::Mid, "both ends cancel");
    }

    #[test]
    fn scales_order_from_small_to_frontier() {
        assert!(Scale::Small < Scale::Mid && Scale::Mid < Scale::Frontier);
    }
}
