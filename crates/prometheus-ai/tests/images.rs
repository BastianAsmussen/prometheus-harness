//! How each provider is sent an image the operator attached: beside its text, or alone.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::thread;

use prometheus_ai::{ContentBlock, Message, Request, anthropic, gemini, openai, responses};
use serde_json::{Value, json};

fn request(content: Vec<ContentBlock>) -> Request {
    Request {
        model: "model".to_owned(),
        system: vec!["system".to_owned()],
        messages: vec![Message::User { content }],
        tools: Vec::new(),
        max_tokens: None,
        default_max_tokens: None,
    }
}

fn image() -> ContentBlock {
    ContentBlock::Image {
        media_type: "image/png".to_owned(),
        data: "iVBORw0K".to_owned(),
    }
}

fn text(text: &str) -> ContentBlock {
    ContentBlock::Text {
        text: text.to_owned(),
    }
}

/// The last element of the array at `key`: the user's turn.
fn last<'a>(body: &'a Value, key: &str) -> &'a Value {
    body[key]
        .as_array()
        .and_then(|items| items.last())
        .unwrap_or_else(|| panic!("no {key} in {body}"))
}

#[test]
fn anthropic_sends_a_base64_image_block() {
    let client = anthropic::Client::new(
        prometheus_ai::client().expect("client"),
        anthropic::Config::new("key", None),
    );
    let body = client.body(&request(vec![text("What is this?"), image()]));
    assert_eq!(
        last(&body, "messages")["content"],
        json!([
            {"type": "text", "text": "What is this?"},
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "iVBORw0K"}},
        ])
    );
    let alone = client.body(&request(vec![image()]));
    assert_eq!(
        last(&alone, "messages")["content"],
        json!([{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "iVBORw0K"}}])
    );
}

#[test]
fn chat_completions_sends_a_data_url() {
    let body = openai::Client::body(&request(vec![text("What is this?"), image()]), None);
    assert_eq!(
        last(&body, "messages")["content"],
        json!([
            {"type": "text", "text": "What is this?"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0K"}},
        ])
    );
    // Some servers reject a message of images alone, so it gets a word of text.
    let alone = openai::Client::body(&request(vec![image()]), None);
    assert_eq!(
        last(&alone, "messages")["content"][0],
        json!({"type": "text", "text": "Image attached."})
    );
}

#[test]
fn responses_sends_an_input_image() {
    let body = responses::Client::body(&request(vec![text("What is this?"), image()]), None);
    let content = &last(&body, "input")["content"];
    assert_eq!(
        content,
        &json!([
            {"type": "input_text", "text": "What is this?"},
            {"type": "input_image", "image_url": "data:image/png;base64,iVBORw0K"},
        ])
    );
    let alone = responses::Client::body(&request(vec![image()]), None);
    assert_eq!(
        last(&alone, "input")["content"][1],
        json!({"type": "input_image", "image_url": "data:image/png;base64,iVBORw0K"})
    );
}

/// A request body as the test server received it.
struct Captured {
    head: String,
    body: Vec<u8>,
}

/// Answers `responses` in order, one per connection, and returns what each request carried.
fn serve(responses: Vec<String>) -> (String, thread::JoinHandle<Vec<Captured>>) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
    let base = format!("http://{}", listener.local_addr().expect("address"));
    let handle = thread::spawn(move || {
        responses
            .into_iter()
            .map(|response| {
                let (stream, _) = listener.accept().expect("accept");
                let mut reader = BufReader::new(stream);
                let mut head = String::new();
                loop {
                    let mut line = String::new();
                    reader.read_line(&mut line).expect("read header");
                    if line == "\r\n" || line.is_empty() {
                        break;
                    }
                    head.push_str(&line);
                }
                let length = head
                    .lines()
                    .find_map(|line| {
                        line.to_ascii_lowercase()
                            .strip_prefix("content-length:")
                            .map(|value| value.trim().parse::<usize>().expect("length"))
                    })
                    .unwrap_or(0);
                let mut body = vec![0; length];
                reader.read_exact(&mut body).expect("read body");
                reader
                    .into_inner()
                    .write_all(response.as_bytes())
                    .expect("write response");
                Captured { head, body }
            })
            .collect()
    });
    (base, handle)
}

fn answer(content_type: &str, body: &str) -> String {
    format!(
        "HTTP/1.1 200 OK\r\ncontent-type: {content_type}\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
        body.len()
    )
}

#[test]
fn a_body_over_the_ceiling_uploads_the_image_and_references_its_id() {
    let (base, server) = serve(vec![
        answer(
            "application/json",
            r#"{"id":"img_test","object":"vision_upload"}"#,
        ),
        answer(
            "text/event-stream",
            include_str!("fixtures/openai/text_reasoning.sse"),
        ),
    ]);
    let mut config = openai::Config::new(format!("{base}/v1"), Some("ci_live_test".to_owned()));
    config.upload_images = true;
    let client = openai::Client::new(prometheus_ai::client().expect("client"), config);
    let request = Request {
        model: "gpt-5.4".to_owned(),
        messages: vec![Message::User {
            content: vec![
                text("What is this?"),
                ContentBlock::Image {
                    media_type: "image/png".to_owned(),
                    data: "A".repeat(4_600_000),
                },
            ],
        }],
        ..Request::default()
    };

    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime");
    runtime
        .block_on(client.stream(&request, &mut |_| {}))
        .expect("a reply");

    let captured = server.join().expect("server");
    assert_eq!(captured.len(), 2, "the upload, then the reply");
    let upload = &captured[0];
    let head = upload.head.to_ascii_lowercase();
    assert!(head.starts_with("post /v1/uploads "), "{head}");
    assert!(head.contains("content-type: multipart/form-data"), "{head}");
    assert!(
        head.contains("authorization: bearer ci_live_test"),
        "{head}"
    );
    assert!(
        upload.body.len() > 3_400_000,
        "the image's bytes went with the upload, not the conversation"
    );

    let body: Value = serde_json::from_slice(&captured[1].body).expect("JSON chat body");
    assert_eq!(
        body["messages"][0]["content"][1],
        json!({"type": "image_file", "image_file": {"file_id": "img_test"}})
    );
    assert!(
        !captured[1]
            .body
            .windows(7)
            .any(|window| window == b"base64,"),
        "the conversation carries no base64 image any more"
    );
}

#[test]
fn the_body_capped_gateway_is_recognized_by_its_endpoint() {
    let by_url = openai::Config::new("https://api.cheaperinference.com/v1", None);
    assert!(by_url.upload_images);
    // Not another host that merely spells the name, nor a path that does.
    for url in [
        "https://api.cheaperinference.com.example/v1",
        "https://example.com/api.cheaperinference.com/v1",
    ] {
        assert!(!openai::Config::new(url, None).upload_images, "{url}");
    }
}

#[test]
fn gemini_sends_inline_data() {
    let body = gemini::Client::body(&request(vec![text("What is this?"), image()]), None);
    assert_eq!(
        last(&body, "contents")["parts"],
        json!([
            {"text": "What is this?"},
            {"inlineData": {"mimeType": "image/png", "data": "iVBORw0K"}},
        ])
    );
    let alone = gemini::Client::body(&request(vec![image()]), None);
    assert_eq!(
        last(&alone, "contents")["parts"],
        json!([{"inlineData": {"mimeType": "image/png", "data": "iVBORw0K"}}])
    );
}
