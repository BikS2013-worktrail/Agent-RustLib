//! The answers of the providers, read as they come.

use super::{Delta, Failure, Got, OnDelta, Reply, explain, is_spent};
use crate::entry::{Raw, ToolCall, Usage};
use serde_json::{Value, json};
use std::sync::atomic::{AtomicU64, Ordering};

/// Server-sent events: gives the `data` of each. Lines end at LF, CR or CR LF and nowhere else: U+2028 is allowed
/// within JSON.
#[derive(Default)]
pub(super) struct Lines {
    line: Vec<u8>,
    data: Option<String>,
    after_cr: bool,
}

impl Lines {
    pub(super) fn push(&mut self, bytes: &[u8]) -> Vec<String> {
        let mut events = Vec::new();
        for byte in bytes {
            let second_half = std::mem::take(&mut self.after_cr) && *byte == b'\n';
            match byte {
                b'\n' if second_half => {}
                b'\n' | b'\r' => {
                    self.after_cr = *byte == b'\r';
                    events.extend(self.end_line());
                }
                byte => self.line.push(*byte),
            }
        }
        events
    }

    fn end_line(&mut self) -> Option<String> {
        let line = std::mem::take(&mut self.line);
        if line.is_empty() {
            return self.data.take().filter(|d| !d.trim().is_empty());
        }
        if let Some(value) = line.strip_prefix(b"data:") {
            let value = String::from_utf8_lossy(value.strip_prefix(b" ").unwrap_or(value)).into_owned();
            self.data = Some(match self.data.take() {
                Some(data) => format!("{data}\n{value}"),
                None => value,
            });
        }
        None
    }
}

fn cut_short() -> Failure {
    Failure::again("the connection closed before the answer was complete")
}

/// An error the provider sent in the middle of its answer.
fn broken(error: &Value) -> Failure {
    let kind = error["type"]
        .as_str()
        .or(error["code"].as_str())
        .or(error["status"].as_str())
        .unwrap_or_default();
    let message = error["message"].as_str().unwrap_or("the provider gave no reason");
    let lasts = is_spent(kind)
        || is_spent(message)
        || ["invalid", "authentication", "permission", "not_found", "too_large", "policy"]
            .iter()
            .any(|w| kind.to_lowercase().contains(w));
    let message = if kind.is_empty() {
        message.to_string()
    } else {
        format!("{kind}: {message}")
    };
    if lasts { Failure::last(message) } else { Failure::again(message) }
}

/// A call's arguments as the model wrote them; what is not JSON is passed on as text, for the tool to refuse.
fn arguments(text: &str) -> Value {
    if text.trim().is_empty() {
        return json!({});
    }
    serde_json::from_str(text).unwrap_or_else(|_| Value::String(text.to_string()))
}

/// An id for a call whose model gave none; another one every time.
fn own_id() -> String {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    format!("own-{}-{}", crate::now_ms(), NEXT.fetch_add(1, Ordering::Relaxed))
}

fn raw(content: Vec<Value>) -> Option<Raw> {
    Some(Raw {
        of: String::new(),
        content: Value::Array(content),
    })
}

fn string(v: &Value, key: &str) -> String {
    v[key].as_str().unwrap_or_default().to_string()
}

pub(super) enum Reader {
    Claude(Claude),
    Responses(Responses),
    Gemini(Gemini),
    Chat(Chat),
}

impl Reader {
    pub(super) fn of(provider: &str) -> Self {
        match provider {
            "anthropic" | "azure-anthropic" | super::VERTEX_ANTHROPIC => Self::Claude(Claude::default()),
            "openai" | "azure-openai" => Self::Responses(Responses::default()),
            "gemini" | super::VERTEX_GEMINI => Self::Gemini(Gemini::default()),
            _ => Self::Chat(Chat {
                keeps: provider == super::DEEPSEEK,
                ..Chat::default()
            }),
        }
    }

    /// Takes an event; false when nothing follows.
    pub(super) fn take(&mut self, data: &str, on: OnDelta<'_>) -> Got<bool> {
        let v: Value = serde_json::from_str(data).map_err(|e| Failure::again(format!("an unreadable event: {e}")))?;
        match self {
            Self::Claude(r) => r.take(v, on).map(|()| !r.complete),
            Self::Responses(r) => r.take(v, on).map(|()| !r.complete),
            // The counts of tokens can follow the reason of the end.
            Self::Gemini(r) => r.take(v, on).map(|()| true),
            Self::Chat(r) => r.take(v, on).map(|()| true),
        }
    }

    pub(super) fn finish(self) -> Got<Reply> {
        match self {
            Self::Claude(r) => r.finish(),
            Self::Responses(r) => r.finish(),
            Self::Gemini(r) => r.finish(),
            Self::Chat(r) => r.finish(),
        }
    }
}

// ---------------------------------------------------------------- Claude

#[derive(Default)]
pub(super) struct Claude {
    blocks: Vec<Value>,
    /// The JSON of a call's arguments, by the position of its block.
    inputs: Vec<String>,
    usage: Usage,
    stop: Option<String>,
    why: Option<String>,
    complete: bool,
}

impl Claude {
    fn count(&mut self, usage: &Value) {
        let put = |key: &str, at: &mut u64| {
            if let Some(n) = usage[key].as_u64() {
                *at = n;
            }
        };
        put("input_tokens", &mut self.usage.input);
        put("output_tokens", &mut self.usage.output);
        put("cache_read_input_tokens", &mut self.usage.cache_read);
        put("cache_creation_input_tokens", &mut self.usage.cache_write);
    }

    fn take(&mut self, event: Value, on: OnDelta<'_>) -> Got<()> {
        let index = event["index"].as_u64().unwrap_or(0) as usize;
        match event["type"].as_str().unwrap_or_default() {
            "message_start" => self.count(&event["message"]["usage"]),
            "content_block_start" => {
                // Blocks come in order; a gap would be a broken stream.
                if index != self.blocks.len() {
                    return Err(cut_short());
                }
                let block = event["content_block"].clone();
                if let Some(text) = block["text"].as_str().filter(|t| !t.is_empty()) {
                    on(Delta::Text(text.into()));
                }
                if block["type"] == "tool_use" {
                    on(Delta::Tool(string(&block, "name")));
                }
                self.blocks.push(block);
                self.inputs.push(String::new());
            }
            "content_block_delta" => {
                let Some(block) = self.blocks.get_mut(index) else {
                    return Err(cut_short());
                };
                let delta = &event["delta"];
                let mut append = |key: &str| {
                    let more = string(delta, key);
                    block[key] = json!(format!("{}{more}", block[key].as_str().unwrap_or_default()));
                    more
                };
                match delta["type"].as_str().unwrap_or_default() {
                    "text_delta" => on(Delta::Text(append("text"))),
                    "thinking_delta" => on(Delta::Thinking(append("thinking"))),
                    "signature_delta" => _ = append("signature"),
                    "input_json_delta" => self.inputs[index].push_str(delta["partial_json"].as_str().unwrap_or_default()),
                    _ => {}
                }
            }
            "message_delta" => {
                self.count(&event["usage"]);
                let delta = &event["delta"];
                if let Some(reason) = delta["stop_reason"].as_str() {
                    self.stop = Some(reason.into());
                }
                if let Some(why) = delta["stop_details"]["explanation"].as_str() {
                    self.why = Some(why.into());
                }
            }
            "message_stop" => self.complete = true,
            "error" => return Err(broken(&event["error"])),
            _ => {}
        }
        Ok(())
    }

    fn finish(self) -> Got<Reply> {
        if !self.complete {
            return Err(cut_short());
        }
        // When another model took over, the thinking and the calls of the one before it are not sent back.
        let taken_over = self.blocks.iter().rposition(|b| b["type"] == "fallback");
        let mut reply = Reply {
            usage: self.usage,
            ..Reply::default()
        };
        let mut content = Vec::new();
        for (index, (mut block, input)) in self.blocks.into_iter().zip(self.inputs).enumerate() {
            let before = taken_over.is_some_and(|at| index < at);
            match block["type"].as_str().unwrap_or_default() {
                "text" => {
                    let words = block["text"].as_str().unwrap_or_default();
                    if words.trim().is_empty() {
                        // Taken back by the API only with text in it.
                        continue;
                    }
                    reply.text.push_str(words);
                }
                "tool_use" if before => continue,
                "tool_use" => {
                    let given = if input.trim().is_empty() {
                        block["input"].clone()
                    } else {
                        arguments(&input)
                    };
                    block["input"] = super::object(&given);
                    reply.calls.push(ToolCall {
                        id: string(&block, "id"),
                        name: string(&block, "name"),
                        arguments: given,
                    });
                }
                "thinking" | "redacted_thinking" if before => continue,
                "thinking" => reply.thinking.push_str(block["thinking"].as_str().unwrap_or_default()),
                _ => {}
            }
            content.push(block);
        }
        reply.stop = match self.stop.as_deref() {
            Some("tool_use") => "toolUse",
            Some("end_turn" | "stop_sequence" | "pause_turn") => "stop",
            Some("max_tokens" | "model_context_window_exceeded") => "length",
            Some("refusal") => "refusal",
            Some(other) => return Err(Failure::last(format!("the model stopped: {other}"))),
            None => return Err(cut_short()),
        }
        .into();
        if reply.stop != "toolUse" {
            // A call that is not run is not sent back either: it would have no answer.
            reply.calls.clear();
            content.retain(|b| b["type"] != "tool_use");
        }
        if reply.stop == "refusal" {
            reply.why = self.why;
        }
        reply.raw = raw(content);
        Ok(reply)
    }
}

// ---------------------------------------------------------------- OpenAI Responses

#[derive(Default)]
pub(super) struct Responses {
    items: Vec<Value>,
    /// The message whose text comes now, to part it from the one before.
    message: Option<u64>,
    has_text: bool,
    refused: bool,
    usage: Usage,
    stop: Option<&'static str>,
    complete: bool,
}

impl Responses {
    fn take(&mut self, event: Value, on: OnDelta<'_>) -> Got<()> {
        match event["type"].as_str().unwrap_or_default() {
            kind @ ("response.output_text.delta" | "response.refusal.delta") => {
                self.refused |= kind == "response.refusal.delta";
                let message = event["output_index"].as_u64();
                if self.has_text && message != self.message {
                    on(Delta::Text("\n\n".into()));
                }
                self.message = message;
                self.has_text = true;
                on(Delta::Text(string(&event, "delta")));
            }
            "response.reasoning_summary_text.delta" => on(Delta::Thinking(string(&event, "delta"))),
            "response.reasoning_summary_part.added" => on(Delta::Thinking("\n\n".into())),
            "response.output_item.added" if event["item"]["type"] == "function_call" => on(Delta::Tool(string(&event["item"], "name"))),
            "response.output_item.done" => self.items.push(event["item"].clone()),
            "response.completed" | "response.incomplete" => {
                let n = |p: &str| event["response"]["usage"].pointer(p).and_then(Value::as_u64).unwrap_or(0);
                let cached = n("/input_tokens_details/cached_tokens");
                self.usage = Usage {
                    input: n("/input_tokens").saturating_sub(cached),
                    output: n("/output_tokens"),
                    cache_read: cached,
                    cache_write: 0,
                };
                self.stop = match event["response"]["incomplete_details"]["reason"].as_str() {
                    None if event["type"] == "response.completed" => None,
                    Some("max_output_tokens") => Some("length"),
                    Some("content_filter") => Some("refusal"),
                    other => {
                        let why = other.unwrap_or("no reason given");
                        return Err(Failure::last(format!("the answer is incomplete: {why}")));
                    }
                };
                self.complete = true;
            }
            "response.failed" => return Err(broken(&event["response"]["error"])),
            "error" => return Err(broken(if event["error"].is_object() { &event["error"] } else { &event })),
            _ => {}
        }
        Ok(())
    }

    fn finish(self) -> Got<Reply> {
        if !self.complete {
            return Err(cut_short());
        }
        // Nothing is stored at the provider: thinking comes back to it only when it was given out (encrypted), and
        // without it no item may name itself as the one that followed it.
        let is_reasoning = |i: &Value| i["type"] == "reasoning";
        let has_all = self
            .items
            .iter()
            .filter(|i| is_reasoning(i))
            .all(|i| i["encrypted_content"].is_string());
        let mut reply = Reply {
            usage: self.usage,
            stop: self.stop.unwrap_or(if self.refused { "refusal" } else { "stop" }).into(),
            ..Reply::default()
        };
        let whole = matches!(reply.stop.as_str(), "stop" | "refusal");
        let (mut texts, mut thoughts, mut content) = (Vec::new(), Vec::new(), Vec::new());
        for mut item in self.items {
            let pieces = |key: &str| {
                let text = |p: &Value| p["text"].as_str().or(p["refusal"].as_str()).unwrap_or_default().to_string();
                item[key].as_array().into_iter().flatten().map(text).collect::<Vec<_>>()
            };
            match item["type"].as_str().unwrap_or_default() {
                "message" => texts.push(pieces("content").concat()),
                "reasoning" => thoughts.extend(pieces("summary")),
                // An answer that reached its limit has no calls to run.
                "function_call" if !whole => continue,
                "function_call" => reply.calls.push(ToolCall {
                    id: string(&item, "call_id"),
                    name: string(&item, "name"),
                    arguments: arguments(item["arguments"].as_str().unwrap_or_default()),
                }),
                _ => {}
            }
            if !has_all {
                if is_reasoning(&item) {
                    continue;
                }
                if let Some(item) = item.as_object_mut() {
                    item.remove("id");
                }
            }
            // Thinking whose answer is missing is not taken back.
            if whole || item["type"] == "message" {
                content.push(item);
            }
        }
        texts.retain(|t| !t.is_empty());
        reply.text = texts.join("\n\n");
        reply.thinking = thoughts.join("\n\n");
        reply.raw = raw(content);
        Ok(reply)
    }
}

// ---------------------------------------------------------------- Gemini

#[derive(Default)]
pub(super) struct Gemini {
    parts: Vec<Value>,
    usage: Usage,
    stop: Option<String>,
    blocked: Option<String>,
}

impl Gemini {
    fn take(&mut self, event: Value, on: OnDelta<'_>) -> Got<()> {
        if event["error"].is_object() {
            return Err(broken(&event["error"]));
        }
        if let Some(u) = event.get("usageMetadata") {
            let n = |k: &str| u[k].as_u64().unwrap_or(0);
            let cached = n("cachedContentTokenCount");
            self.usage = Usage {
                input: (n("promptTokenCount") + n("toolUsePromptTokenCount")).saturating_sub(cached),
                output: n("candidatesTokenCount") + n("thoughtsTokenCount"),
                cache_read: cached,
                cache_write: 0,
            };
        }
        if let Some(reason) = event["promptFeedback"]["blockReason"].as_str() {
            self.blocked = Some(format!("the question was refused: {reason}"));
        }
        let candidate = &event["candidates"][0];
        for part in candidate["content"]["parts"].as_array().into_iter().flatten() {
            let thought = part["thought"] == true;
            if let Some(call) = part.get("functionCall") {
                on(Delta::Tool(string(call, "name")));
            }
            if let Some(text) = part["text"].as_str() {
                if !text.is_empty() {
                    on(if thought {
                        Delta::Thinking(text.into())
                    } else {
                        Delta::Text(text.into())
                    });
                }
                // Pieces of one text, joined until its signature came.
                if let Some(last) = self.parts.last_mut()
                    && last["text"].is_string()
                    && (last["thought"] == true) == thought
                    && last["thoughtSignature"].is_null()
                {
                    last["text"] = json!(format!("{}{text}", last["text"].as_str().unwrap_or_default()));
                    if part["thoughtSignature"].is_string() {
                        last["thoughtSignature"] = part["thoughtSignature"].clone();
                    }
                    continue;
                }
            }
            self.parts.push(part.clone());
        }
        if let Some(reason) = candidate["finishReason"].as_str().filter(|r| *r != "FINISH_REASON_UNSPECIFIED") {
            self.stop = Some(reason.into());
        }
        Ok(())
    }

    fn finish(self) -> Got<Reply> {
        let mut reply = Reply {
            usage: self.usage,
            ..Reply::default()
        };
        if let Some(why) = self.blocked {
            reply.stop = "refusal".into();
            reply.why = Some(why);
            return Ok(reply);
        }
        for part in &self.parts {
            let text = part["text"].as_str().unwrap_or_default();
            if part["thought"] == true {
                reply.thinking.push_str(text);
            } else {
                reply.text.push_str(text);
            }
            if let Some(call) = part.get("functionCall") {
                reply.calls.push(ToolCall {
                    id: call["id"].as_str().map_or_else(own_id, String::from),
                    name: string(call, "name"),
                    arguments: call.get("args").cloned().unwrap_or_else(|| json!({})),
                });
            }
        }
        // An empty part is refused, unless it carries a signature.
        let mut content = self.parts;
        content.retain(|p| p["text"] != "" || p["thoughtSignature"].is_string());
        reply.stop = match self.stop.as_deref() {
            Some("STOP") => "stop",
            Some("MAX_TOKENS") => "length",
            Some(reason @ ("MALFORMED_FUNCTION_CALL" | "OTHER")) => {
                return Err(Failure::again(format!("the model wrote a call that cannot be read ({reason})")));
            }
            Some(reason) => {
                reply.why = Some(format!("the model stopped: {reason}"));
                "refusal"
            }
            None => return Err(cut_short()),
        }
        .into();
        if reply.stop != "stop" {
            reply.calls.clear();
            content.retain(|p| p["functionCall"].is_null());
        }
        reply.raw = raw(content);
        Ok(reply)
    }
}

// ---------------------------------------------------------------- chat completions

#[derive(Default)]
pub(super) struct Chat {
    reply: Reply,
    /// Id, name and arguments, by their index.
    calls: Vec<(String, String, String)>,
    /// The answer goes back later as it was, with its thinking (DeepSeek).
    keeps: bool,
}

impl Chat {
    fn take(&mut self, v: Value, on: OnDelta<'_>) -> Got<()> {
        let reply = &mut self.reply;
        if let Some(e) = v.get("error").filter(|e| !e.is_null()) {
            return Err(Failure::last(explain(&json!({"error": e}).to_string())));
        }
        if let Some(u) = v.get("usage").filter(|u| u.is_object()) {
            let n = |p: &str| u.pointer(p).and_then(Value::as_u64).unwrap_or(0);
            // DeepSeek has a name of its own for it.
            let cached = n("/prompt_tokens_details/cached_tokens").max(n("/prompt_cache_hit_tokens"));
            reply.usage = Usage {
                input: n("/prompt_tokens").saturating_sub(cached),
                output: n("/completion_tokens"),
                cache_read: cached,
                cache_write: 0,
            };
        }
        let choice = &v["choices"][0];
        let delta = &choice["delta"];
        if let Some(t) = delta["content"].as_str().filter(|t| !t.is_empty()) {
            reply.text.push_str(t);
            on(Delta::Text(t.into()));
        }
        let thought = delta["reasoning_content"].as_str().or(delta["reasoning"].as_str());
        if let Some(t) = thought.filter(|t| !t.is_empty()) {
            reply.thinking.push_str(t);
            on(Delta::Thinking(t.into()));
        }
        for c in delta["tool_calls"].as_array().into_iter().flatten() {
            let k = usize::try_from(c["index"].as_u64().unwrap_or(0)).unwrap_or(0).min(63);
            while self.calls.len() <= k {
                self.calls.push(Default::default());
            }
            let call = &mut self.calls[k];
            if let Some(id) = c["id"].as_str() {
                call.0 = id.into();
            }
            if let Some(name) = c["function"]["name"].as_str().filter(|n| !n.is_empty()) {
                if call.1.is_empty() {
                    on(Delta::Tool(name.into()));
                }
                call.1 = name.into();
            }
            call.2.push_str(c["function"]["arguments"].as_str().unwrap_or_default());
        }
        match choice["finish_reason"].as_str() {
            Some("length") => reply.stop = "length".into(),
            Some("content_filter") => reply.stop = "refusal".into(),
            Some("insufficient_system_resource") => return Err(Failure::again("the provider had no room to finish the answer")),
            Some(_) => reply.stop = "stop".into(),
            None => {}
        }
        Ok(())
    }

    fn finish(self) -> Got<Reply> {
        let mut reply = self.reply;
        if reply.stop.is_empty() {
            return Err(cut_short());
        }
        reply.calls = self
            .calls
            .into_iter()
            .filter(|c| !c.1.is_empty())
            .map(|(id, name, args)| ToolCall {
                id: if id.is_empty() { own_id() } else { id },
                name,
                arguments: arguments(&args),
            })
            .collect();
        if self.keeps {
            let mut own = json!({"role": "assistant", "content": reply.text, "reasoning_content": reply.thinking});
            if !reply.calls.is_empty() {
                // Arguments that were not JSON went to the tool as text; the provider is sent an object.
                let calls = reply.calls.iter().map(|c| {
                    json!({"id": c.id, "type": "function",
                        "function": {"name": c.name, "arguments": super::object(&c.arguments).to_string()}})
                });
                own["tool_calls"] = calls.collect();
            }
            reply.raw = raw(vec![own]);
        }
        Ok(reply)
    }
}
