//! GitHub Copilot's Auto mode, the way the official CLI asks for it.
//!
//! Auto is not a model: it is a router. The official client opens a routing session with
//! `POST {base}/auto`, saying which profile (`tier`: `efficiency`, `balance` or `intelligence`)
//! it wants and showing the router the prompt. The router answers with the model it picked
//! (`selected_model`, in full, with its capabilities) and a `session_token`. The turn is then an
//! ordinary request for that model, carrying the token in a `copilot-session-token` header.
//!
//! A request that names no model at all, which is what this client sent before, is answered by
//! whatever the router uses when it has been told nothing: on a Student plan that was
//! `gpt-4o-mini`, while an asked-for route lands on a current reasoning model that takes an
//! effort. The profile changes little on such a plan; the model and the effort are the point.

use std::time::Duration;

use serde_json::{Value, json};

use crate::{ContentBlock, Message, Request};

/// The routing profile asked for when none is configured: the router's own most capable.
pub const DEFAULT_TIER: &str = "intelligence";
/// The profile tried when the account refuses the one asked for (`efficiency` is refused on
/// plans that do not advertise it).
const FALLBACK_TIER: &str = "balance";
/// The API version the router answers.
const API_VERSION: &str = "2026-08-01";
/// How much of the prompt the router is shown.
const PROMPT_CHARS: usize = 4000;
/// How long the router is given.
const TIMEOUT: Duration = Duration::from_secs(15);

/// What the router decided for one prompt.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Route {
    /// The model the turn is sent to.
    pub model: String,
    /// The token that ties the request to the route; sent as `copilot-session-token`.
    pub session_token: String,
    /// The profile the router used.
    pub tier: String,
    /// Whether the model is served on `/responses` (else Chat Completions).
    pub responses: bool,
}

/// The text the router is shown: what the operator last typed, not the tool results that follow
/// it, so one prompt keeps one route through all of its tool calls.
#[must_use]
pub fn prompt_of(request: &Request) -> String {
    let text = request
        .messages
        .iter()
        .rev()
        .find_map(|message| match message {
            Message::User { content } => {
                let text: Vec<&str> = content
                    .iter()
                    .filter_map(|block| match block {
                        ContentBlock::Text { text } => Some(text.as_str()),
                        _ => None,
                    })
                    .collect();
                (!text.is_empty()).then(|| text.join("\n"))
            }
            Message::Assistant { .. } => None,
        })
        .unwrap_or_default();
    text.chars().take(PROMPT_CHARS).collect()
}

/// Asks the router for a route for `prompt`, with `tier` and falling back to `balance` when the
/// account refuses it.
///
/// # Errors
///
/// Returns why no route was given: the request failed, the router refused every profile, or its
/// answer named no model.
pub async fn route(
    http: &reqwest::Client,
    base_url: &str,
    token: Option<&str>,
    headers: &[(String, String)],
    prompt: &str,
    has_image: bool,
    tier: &str,
) -> Result<Route, String> {
    let mut last = String::from("no route was asked for");
    for tier in [tier, FALLBACK_TIER] {
        let mut request = http
            .post(format!("{}/auto", base_url.trim_end_matches('/')))
            .header("content-type", "application/json")
            .header("accept", "application/json")
            .header("x-github-api-version", API_VERSION)
            .header("openai-intent", "conversation-agent")
            .header("x-initiator", "user")
            .timeout(TIMEOUT);
        for (name, value) in headers {
            request = request.header(name.as_str(), value.as_str());
        }
        if let Some(token) = token {
            request = request.bearer_auth(token);
        }
        let body = json!({
            "prompt": prompt,
            "has_image": has_image,
            "multi_turn": {"routing_intent": "anchor", "turns_since_anchor": 0},
            "tier": tier,
            "hydra_rl_multi_turn": {},
            "fusion": true,
        });
        let response = match request.json(&body).send().await {
            Ok(response) => response,
            Err(error) => return Err(format!("Copilot's router is unreachable ({error})")),
        };
        let status = response.status();
        if !status.is_success() {
            last = format!("Copilot's router refused the `{tier}` profile (HTTP {status})");
            continue;
        }
        let data: Value = response
            .json()
            .await
            .map_err(|error| format!("Copilot's router answered no JSON ({error})"))?;
        return parse_route(&data, tier);
    }
    Err(last)
}

/// The route an `/auto` answer holds.
fn parse_route(data: &Value, asked: &str) -> Result<Route, String> {
    let model = data["selected_model"]["id"]
        .as_str()
        .or_else(|| data["selected_model"].as_str())
        .filter(|model| !model.is_empty())
        .ok_or("Copilot's router named no model")?;
    let session_token = data["session_token"]
        .as_str()
        .filter(|token| !token.is_empty())
        .ok_or("Copilot's router gave no session token")?;
    // A model that lists its endpoints is served where it says; one that lists none is a chat
    // model. Responses is preferred when both are offered: it is the one that takes an effort.
    let endpoints = data["selected_model"]["supported_endpoints"].as_array();
    let responses = endpoints.is_some_and(|endpoints| {
        endpoints
            .iter()
            .any(|endpoint| endpoint.as_str() == Some("/responses"))
    });
    Ok(Route {
        model: model.to_owned(),
        session_token: session_token.to_owned(),
        tier: data["tier"].as_str().unwrap_or(asked).to_owned(),
        responses,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn request(messages: Vec<Message>) -> Request {
        Request {
            model: "auto".to_owned(),
            system: Vec::new(),
            messages,
            tools: Vec::new(),
            max_tokens: None,
            default_max_tokens: None,
        }
    }

    #[test]
    fn the_router_is_shown_the_last_thing_the_operator_typed() {
        let request = request(vec![
            Message::user_text("first"),
            Message::Assistant {
                content: vec![ContentBlock::Text {
                    text: "answer".to_owned(),
                }],
            },
            Message::user_text("fix the build"),
            Message::Assistant {
                content: Vec::new(),
            },
            Message::User {
                content: vec![ContentBlock::ToolResult {
                    tool_use_id: "t1".to_owned(),
                    content: "ok".to_owned(),
                    is_error: false,
                }],
            },
        ]);
        assert_eq!(prompt_of(&request), "fix the build");
    }

    #[test]
    fn an_auto_answer_names_the_model_and_where_it_is_served() {
        let data = json!({
            "tier": "intelligence",
            "session_token": "tok",
            "selected_model": {
                "id": "gpt-6-luna",
                "supported_endpoints": ["/responses", "ws:/responses"]
            }
        });
        assert_eq!(
            parse_route(&data, "balance"),
            Ok(Route {
                model: "gpt-6-luna".to_owned(),
                session_token: "tok".to_owned(),
                tier: "intelligence".to_owned(),
                responses: true,
            })
        );
        let chat = json!({"session_token": "t", "selected_model": {"id": "m"}});
        assert!(!parse_route(&chat, "balance").expect("a route").responses);
        parse_route(&json!({"session_token": "t"}), "balance").unwrap_err();
        parse_route(&json!({"selected_model": {"id": "m"}}), "balance").unwrap_err();
    }
}
