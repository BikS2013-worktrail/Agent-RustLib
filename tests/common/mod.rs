//! A stand-in for the providers, and what the tests ask with.
#![allow(dead_code)]

use agent_rustlib::entry::{Raw, ToolCall};
use agent_rustlib::llm::{Message, Model, ModelSettings, ToolSpec};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::io::{AsyncReadExt, AsyncWriteExt};

/// What a request is answered with: a status, and the events or the text of its body.
pub struct Reply {
    pub status: &'static str,
    pub body: String,
    /// Seconds the provider asks to wait.
    pub retry_after: u64,
    /// Between the pieces of the body.
    pub pace: Duration,
}

pub fn ok(events: &[Value]) -> Reply {
    Reply {
        status: "200 OK",
        body: events.iter().map(|e| format!("event: x\r\ndata: {e}\r\n\r\n")).collect(),
        retry_after: 7,
        pace: Duration::ZERO,
    }
}

pub fn status(status: &'static str, body: &str) -> Reply {
    Reply {
        status,
        body: body.into(),
        retry_after: 7,
        pace: Duration::ZERO,
    }
}

#[derive(Clone)]
pub struct Server {
    pub address: String,
    /// The head and the body of every request.
    pub asked: Arc<Mutex<Vec<(String, Value)>>>,
}

pub async fn server(play: impl Fn(usize, &Value) -> Reply + Send + Sync + 'static) -> Server {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let server = Server {
        address: format!("http://{}", listener.local_addr().unwrap()),
        asked: Arc::default(),
    };
    let (asked, play) = (server.asked.clone(), Arc::new(play));
    tokio::spawn(async move {
        while let Ok((mut stream, _)) = listener.accept().await {
            let (asked, play) = (asked.clone(), play.clone());
            tokio::spawn(async move {
                let mut request = Vec::new();
                let (head, body) = loop {
                    let mut buffer = [0; 65536];
                    let n = stream.read(&mut buffer).await.unwrap();
                    request.extend_from_slice(&buffer[..n]);
                    let Some(at) = request.windows(4).position(|w| w == b"\r\n\r\n") else {
                        continue;
                    };
                    let head = String::from_utf8_lossy(&request[..at]).to_lowercase();
                    let length: usize = head
                        .lines()
                        .find_map(|l| l.strip_prefix("content-length: ")?.parse().ok())
                        .unwrap_or(0);
                    if request.len() >= at + 4 + length {
                        break (head, {
                            // A token is asked for with a form, or with nothing.
                            let body = &request[at + 4..];
                            serde_json::from_slice::<Value>(body).unwrap_or_else(|_| json!(String::from_utf8_lossy(body)))
                        });
                    }
                };
                let n = {
                    let mut asked = asked.lock().unwrap();
                    asked.push((head, body.clone()));
                    asked.len() - 1
                };
                let reply = play(n, &body);
                let head = format!(
                    "HTTP/1.1 {}\r\ncontent-type: text/event-stream\r\nretry-after: {}\r\nconnection: close\r\n\r\n",
                    reply.status, reply.retry_after
                );
                stream.write_all(head.as_bytes()).await.unwrap();
                let size = if reply.pace.is_zero() { 7 } else { 60 };
                for piece in reply.body.as_bytes().chunks(size) {
                    if stream.write_all(piece).await.is_err() {
                        return;
                    }
                    if !reply.pace.is_zero() {
                        tokio::time::sleep(reply.pace).await;
                    }
                }
            });
        }
    });
    server
}

pub fn settings(provider: &str, model: &str, address: &str) -> ModelSettings {
    let vars = [
        ("ANTHROPIC_API_KEY", "k"),
        ("ANTHROPIC_BASE_URL", address),
        ("AZURE_AI_INFERENCE_KEY", "k"),
        ("AZURE_AI_INFERENCE_ENDPOINT", address),
        ("OPENAI_API_KEY", "k"),
        ("OPENAI_BASE_URL", address),
        ("AZURE_OPENAI_API_KEY", "k"),
        ("AZURE_OPENAI_ENDPOINT", address),
        ("AZURE_OPENAI_DEPLOYMENT", model),
        ("GOOGLE_API_KEY", "k"),
        ("GOOGLE_GEMINI_BASE_URL", address),
        ("OLLAMA_HOST", address),
        ("LITELLM_PROXY_URL", address),
        ("LITELLM_MASTER_KEY", "k"),
        ("DEEPSEEK_API_KEY", "k"),
        ("DEEPSEEK_BASE_URL", address),
    ];
    let vars: HashMap<String, String> = vars.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect();
    ModelSettings {
        provider: provider.into(),
        model: model.into(),
        thinking: "high".into(),
        max_output_tokens: 1000,
        context_window: 100_000,
        timeout_secs: 10,
        max_retries: 2,
        prices: None,
        vars,
        as_in_catalog: false,
    }
}

pub fn model(provider: &str, name: &str, address: &str) -> Model {
    Model::new(settings(provider, name, address)).unwrap()
}

pub fn one_tool() -> ToolSpec {
    ToolSpec {
        name: "f".into(),
        description: "D".into(),
        parameters: json!({"type": "object", "properties": {"a": {"type": "integer", "description": "x"}}, "required": ["a"]}),
    }
}

pub fn call(id: &str, arguments: Value) -> ToolCall {
    ToolCall {
        id: id.into(),
        name: "f".into(),
        arguments,
    }
}

pub fn answer(text: &str, calls: Vec<ToolCall>, raw: Option<Raw>) -> Message {
    Message::Assistant {
        text: text.into(),
        calls,
        raw,
    }
}

pub fn result(id: &str, text: &str) -> Message {
    Message::Tool {
        call_id: id.into(),
        name: "f".into(),
        text: text.into(),
        is_error: false,
        picture: None,
    }
}
