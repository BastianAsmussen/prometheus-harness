//! Model selection for live evaluations. Credentials come only from the named environment
//! variables and are never written to experiment records.

use std::sync::Arc;

use prometheus_ai::Model;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelSpec {
    /// `provider/id`, where provider is openai, responses, anthropic or gemini.
    pub spec: String,
    pub provider: String,
    pub model: String,
    pub base_url: Option<String>,
    /// The environment variable that supplied the key, when one did; never the value.
    pub key_env: Option<String>,
}

impl ModelSpec {
    /// Parse `provider/id` and resolve the endpoint and key environment variable.
    ///
    /// # Errors
    ///
    /// Returns a message for a malformed spec or missing key.
    pub fn parse(spec: &str, base_url: Option<&str>) -> Result<Self, String> {
        let (provider, model) = spec
            .split_once('/')
            .ok_or_else(|| format!("--model must be `provider/id`, not `{spec}`"))?;
        if model.trim().is_empty() {
            return Err("--model has an empty model id".to_owned());
        }
        let provider = provider.to_ascii_lowercase();
        let key_env = match provider.as_str() {
            "openai" | "responses" => Some("OPENAI_API_KEY"),
            "anthropic" => Some("ANTHROPIC_API_KEY"),
            "gemini" => Some("GEMINI_API_KEY"),
            other => {
                return Err(format!(
                    "unknown provider `{other}` (openai, responses, anthropic, gemini)"
                ));
            }
        };
        let resolved_base = base_url
            .map(str::to_owned)
            .or_else(|| match provider.as_str() {
                "openai" | "responses" => Some("https://api.openai.com/v1".to_owned()),
                "anthropic" => Some("https://api.anthropic.com".to_owned()),
                _ => None,
            });
        if provider == "anthropic" && std::env::var_os("ANTHROPIC_API_KEY").is_none() {
            return Err("ANTHROPIC_API_KEY is not set".to_owned());
        }
        if provider == "gemini" && std::env::var_os("GEMINI_API_KEY").is_none() {
            return Err("GEMINI_API_KEY is not set".to_owned());
        }
        if provider == "openai" || provider == "responses" {
            let local = resolved_base
                .as_deref()
                .is_some_and(|url| !url.contains("api.openai.com"));
            if !local && std::env::var_os("OPENAI_API_KEY").is_none() {
                return Err(
                    "OPENAI_API_KEY is not set (use --base-url for a local server)".to_owned(),
                );
            }
        }
        Ok(Self {
            spec: spec.to_owned(),
            provider,
            model: model.to_owned(),
            base_url: resolved_base,
            key_env: key_env.map(str::to_owned),
        })
    }

    /// Build the provider client.
    ///
    /// # Errors
    ///
    /// Returns an error when the HTTP client or key is unavailable.
    pub fn build(&self) -> Result<Arc<dyn Model>, String> {
        let http = prometheus_ai::client().map_err(|error| error.to_string())?;
        match self.provider.as_str() {
            "openai" => {
                let key = std::env::var("OPENAI_API_KEY").ok();
                let url = self
                    .base_url
                    .clone()
                    .unwrap_or_else(|| "https://api.openai.com/v1".to_owned());
                let config = prometheus_ai::openai::Config::new(url, key);
                Ok(Arc::new(prometheus_ai::Provider::OpenAi(
                    prometheus_ai::openai::Client::new(http, config),
                )))
            }
            "responses" => {
                let key = std::env::var("OPENAI_API_KEY").ok();
                let url = self
                    .base_url
                    .clone()
                    .unwrap_or_else(|| "https://api.openai.com/v1".to_owned());
                let config = prometheus_ai::openai::Config::new(url, key);
                Ok(Arc::new(prometheus_ai::Provider::Responses(
                    prometheus_ai::responses::Client::new(http, config),
                )))
            }
            "anthropic" => {
                let key = std::env::var("ANTHROPIC_API_KEY")
                    .map_err(|_| "ANTHROPIC_API_KEY is not set".to_owned())?;
                let config = prometheus_ai::anthropic::Config::new(key, self.base_url.clone());
                Ok(Arc::new(prometheus_ai::Provider::Anthropic(
                    prometheus_ai::anthropic::Client::new(http, config),
                )))
            }
            "gemini" => {
                let key = std::env::var("GEMINI_API_KEY")
                    .map_err(|_| "GEMINI_API_KEY is not set".to_owned())?;
                let config = prometheus_ai::gemini::Config::new(key, self.base_url.clone());
                Ok(Arc::new(prometheus_ai::Provider::Gemini(
                    prometheus_ai::gemini::Client::new(http, config),
                )))
            }
            other => Err(format!("unknown provider `{other}`")),
        }
    }
}
