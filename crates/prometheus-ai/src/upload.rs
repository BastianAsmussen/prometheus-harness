//! Temporary image uploads for servers whose request body ceiling is below what base64 images
//! need.
//!
//! cheaperinference refuses a body over 4.5 MB before its API reads it, so the refusal says
//! nothing useful about the cause. Its `POST /uploads` takes one image on its own and returns an
//! `img_` id that stands in for it in the message; ids last an hour. An adapter calls this module
//! when a body would not fit, so the conversation stays small without changing what the model
//! sees.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde_json::Value;
use sha2::{Digest as _, Sha256};

use crate::{ApiError, ContentBlock, Error, Message, Request};

/// The most a provider accepts in one request body, in bytes. cheaperinference's ceiling.
pub const MAX_BODY: usize = 4_500_000;

/// Upload below this: the ceiling is approximate, and the bytes an upload id adds are not
/// counted in [`Uploader::elide`]'s arithmetic.
const ROOM: usize = 100_000;

/// How long an id is reused. An upload lives an hour on the server.
const TTL: Duration = Duration::from_mins(50);

/// Whether `base_url` points at the endpoint whose request body ceiling is 4.5 MB:
/// `api.cheaperinference.com`, whatever path or port follows it.
pub fn capped_endpoint(base_url: &str) -> bool {
    let url = base_url.trim().to_ascii_lowercase();
    let rest = url.split_once("://").map_or(url.as_str(), |(_, rest)| rest);
    let host = rest.split(['/', '?', '#']).next().unwrap_or(rest);
    let host = host.split(':').next().unwrap_or(host);
    host == "api.cheaperinference.com"
}

/// Where `base_url`'s uploads are: `/v1/uploads`, whether `base_url` is the versioned OpenAI
/// base (`…/v1`) or the bare Anthropic one.
pub fn uploads_url(base_url: &str) -> String {
    let base = base_url.trim_end_matches('/');
    if base.ends_with("/v1") {
        format!("{base}/uploads")
    } else {
        format!("{base}/v1/uploads")
    }
}

/// The ids already uploaded in this session, by image digest.
#[derive(Debug, Clone, Default)]
pub struct Cache(Arc<Mutex<HashMap<String, Uploaded>>>);

#[derive(Debug, Clone)]
struct Uploaded {
    /// The `img_` id.
    id: String,
    /// When it was uploaded.
    at: Instant,
}

impl Cache {
    fn get(&self, key: &str) -> Option<String> {
        let mut cached = self
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if cached
            .get(key)
            .is_some_and(|upload| upload.at.elapsed() >= TTL)
        {
            cached.remove(key);
        }
        let id = cached.get(key).map(|upload| upload.id.clone());
        drop(cached);
        id
    }

    fn put(&self, key: String, id: String) {
        let mut cached = self
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        cached.retain(|_, upload| upload.at.elapsed() < TTL);
        cached.insert(
            key,
            Uploaded {
                id,
                at: Instant::now(),
            },
        );
    }
}

/// One server's upload endpoint: where it is, what key opens it, and the ids already made.
pub struct Uploader<'a> {
    /// The shared HTTP client.
    http: &'a reqwest::Client,
    /// The API base URL, including the version path.
    base_url: &'a str,
    /// The bearer token, when the server wants one.
    api_key: Option<&'a str>,
    /// Extra headers the provider's client sends with every request.
    extra_headers: &'a [(String, String)],
    /// The ids already uploaded.
    cache: &'a Cache,
}

impl<'a> Uploader<'a> {
    /// One server's upload endpoint, and the ids already made there.
    #[must_use]
    pub const fn new(
        http: &'a reqwest::Client,
        base_url: &'a str,
        api_key: Option<&'a str>,
        extra_headers: &'a [(String, String)],
        cache: &'a Cache,
    ) -> Self {
        Self {
            http,
            base_url,
            api_key,
            extra_headers,
            cache,
        }
    }

    /// The images to reference by id instead of inline, and their ids: enough of the largest
    /// ones that a body of `bytes` fits the ceiling. Empty when it already fits.
    ///
    /// # Errors
    ///
    /// Returns what the upload failed with: the server's refusal, a lost connection, or a
    /// response that carried no id.
    pub async fn elide(
        &self,
        request: &Request,
        bytes: usize,
    ) -> Result<HashMap<String, String>, Error> {
        if bytes <= MAX_BODY - ROOM {
            return Ok(HashMap::new());
        }
        let mut images: Vec<(&str, &str)> = request
            .messages
            .iter()
            .flat_map(|message| match message {
                Message::User { content } | Message::Assistant { content } => content,
            })
            .filter_map(|block| match block {
                ContentBlock::Image { media_type, data } => {
                    Some((media_type.as_str(), data.as_str()))
                }
                _ => None,
            })
            .collect();
        images.sort_unstable_by_key(|(_, data)| std::cmp::Reverse(data.len()));
        let mut over = bytes.saturating_sub(MAX_BODY - ROOM);
        let mut uploads = HashMap::new();
        for (media_type, data) in images {
            if over == 0 {
                break;
            }
            // An id stands where `data:<type>;base64,<data>` was: the encoded image and its label.
            let saved = data.len() + media_type.len() + 18;
            let id = self.id_for(media_type, data).await?;
            over = over.saturating_sub(saved);
            uploads.insert(data.to_owned(), id);
        }
        Ok(uploads)
    }

    /// The id standing for one image, uploaded now or remembered from earlier.
    async fn id_for(&self, media_type: &str, data: &str) -> Result<String, Error> {
        let key = digest(data);
        if let Some(id) = self.cache.get(&key) {
            return Ok(id);
        }
        let bytes = crate::image::from_base64(data)
            .ok_or_else(|| Error::Encode("an attached image is not base64".to_owned()))?;
        let extension = match media_type {
            "image/png" => "png",
            "image/jpeg" => "jpg",
            "image/gif" => "gif",
            "image/webp" => "webp",
            _ => "img",
        };
        let (boundary, form) = multipart(media_type, extension, &bytes);
        let url = uploads_url(self.base_url);
        let mut builder = self
            .http
            .post(&url)
            .header(
                "content-type",
                format!("multipart/form-data; boundary={boundary}"),
            )
            .body(form);
        for (name, value) in self.extra_headers {
            builder = builder.header(name.as_str(), value.as_str());
        }
        if let Some(key) = self.api_key {
            builder = builder.bearer_auth(key);
        }
        let response = builder.send().await.map_err(Error::Transport)?;
        let status = response.status();
        if !status.is_success() {
            let message = response.text().await.unwrap_or_default();
            return Err(Error::Api(ApiError {
                status: status.as_u16(),
                kind: None,
                message: short(&message),
                request_id: None,
                retry_after: None,
                quota: None,
            }));
        }
        let value: Value = response.json().await.map_err(Error::Transport)?;
        let id = value
            .get("id")
            .and_then(Value::as_str)
            .filter(|id| !id.is_empty())
            .ok_or_else(|| Error::Protocol("the image upload returned no id".to_owned()))?;
        self.cache.put(key, id.to_owned());
        Ok(id.to_owned())
    }
}

/// A one-file multipart body, and the boundary that separates its parts.
fn multipart(media_type: &str, extension: &str, bytes: &[u8]) -> (String, Vec<u8>) {
    use std::sync::atomic::{AtomicU64, Ordering};

    static NEXT: AtomicU64 = AtomicU64::new(0);
    let boundary = format!(
        "----prometheus-{}-{}-{}",
        std::process::id(),
        crate::now_ms(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    );
    let mut form = Vec::with_capacity(bytes.len() + 256);
    let head = format!(
        "--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; \
         filename=\"image.{extension}\"\r\nContent-Type: {media_type}\r\n\r\n"
    );
    form.extend_from_slice(head.as_bytes());
    form.extend_from_slice(bytes);
    form.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());
    (boundary, form)
}

/// A short key for the image, so the cache does not hold megabytes of base64.
fn digest(data: &str) -> String {
    let digest = Sha256::digest(data.as_bytes());
    let mut key = String::with_capacity(64);
    for byte in digest {
        let _ = write!(key, "{byte:02x}");
    }
    key
}

/// A server's error body, cut to a readable length.
fn short(message: &str) -> String {
    const LIMIT: usize = 300;
    let text = message.trim();
    if text.chars().count() <= LIMIT {
        return text.to_owned();
    }
    let mut short: String = text.chars().take(LIMIT).collect();
    short.push('…');
    short
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_gateways_host_is_the_capped_endpoint() {
        assert!(capped_endpoint("https://api.cheaperinference.com/v1"));
        assert!(capped_endpoint("https://api.cheaperinference.com"));
        assert!(capped_endpoint("https://API.CHEAPERINFERENCE.COM:443/v1"));
        assert!(!capped_endpoint(
            "https://api.cheaperinference.com.example/v1"
        ));
        assert!(!capped_endpoint(
            "https://example.com/api.cheaperinference.com/v1"
        ));
        assert!(!capped_endpoint("https://api.openai.com/v1"));
    }

    #[test]
    fn uploads_live_under_v1_whatever_base_url_shape_the_adapter_uses() {
        assert_eq!(
            uploads_url("https://api.cheaperinference.com/v1"),
            "https://api.cheaperinference.com/v1/uploads"
        );
        assert_eq!(
            uploads_url("https://api.cheaperinference.com/"),
            "https://api.cheaperinference.com/v1/uploads"
        );
    }

    #[test]
    fn a_multipart_body_carries_the_file_and_its_type() {
        let (boundary, body) = multipart("image/png", "png", b"bytes");
        let text = String::from_utf8(body).expect("utf-8");
        assert!(text.starts_with(&format!("--{boundary}\r\n")));
        assert!(text.contains("name=\"file\"; filename=\"image.png\""));
        assert!(text.contains("Content-Type: image/png\r\n\r\nbytes"));
        assert!(text.ends_with(&format!("\r\n--{boundary}--\r\n")));
    }
}
