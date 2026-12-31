//! One streamed turn of a model with tools, over the eight standard providers in four wire formats:
//!
//!   openai, azure-openai        OpenAI Responses
//!   anthropic, azure-anthropic  Claude Messages, through Anthropic's SDK
//!   gemini                      Gemini generateContent
//!   ollama, litellm, mlx        OpenAI chat completions
//!
//! The two of Azure are entered with a key or with Microsoft Entra ID (`auth`).
//!
//! Vertex AI (`VERTEX_GEMINI`, `VERTEX_ANTHROPIC`) gives Gemini and Claude in the forms above, entered with Google's
//! credentials. And DeepSeek (`DEEPSEEK`), in the form of chat completions with its own rules for thinking. These are not in
//! `PROVIDERS`, which applications offer to their users as the standard ones; who names them can use them.
//!
//! Nothing has a default: a missing setting is an error that names it. What a provider sends for its own later use
//! (sealed thinking, signatures) is kept in `Raw` and sent back only to the same model. A model of the catalogue is
//! asked as the catalogue says; any other in the general form of its provider.

mod auth;
mod read;

pub use auth::needs_with;

use crate::catalog::{self, Profile};
use crate::entry::{Picture, Raw, ToolCall, Usage};
use crate::{Error, Result};
use futures_util::StreamExt;
use read::Reader;
use serde::Deserialize;
use serde_json::{Map, Value, json};
use std::collections::HashMap;
use std::time::Duration;

pub const PROVIDERS: [&str; 8] = [
    "openai",
    "anthropic",
    "gemini",
    "azure-openai",
    "azure-anthropic",
    "ollama",
    "litellm",
    "mlx",
];
/// Beside the standard ones, for an application that names it.
pub const DEEPSEEK: &str = "deepseek";
pub const VERTEX_GEMINI: &str = "vertex-gemini";
pub const VERTEX_ANTHROPIC: &str = "vertex-anthropic";
pub const THINKING: [&str; 7] = ["off", "minimal", "low", "medium", "high", "xhigh", "max"];

/// The variables a provider cannot do without; for Azure, when it is entered with its key (see `needs_with`).
pub fn needs(provider: &str) -> &'static [&'static str] {
    match provider {
        "openai" => &["OPENAI_API_KEY"],
        "anthropic" => &["ANTHROPIC_API_KEY"],
        "gemini" => &["GOOGLE_API_KEY"],
        "azure-openai" => &["AZURE_OPENAI_API_KEY", "AZURE_OPENAI_ENDPOINT", "AZURE_OPENAI_DEPLOYMENT"],
        "azure-anthropic" => &["AZURE_AI_INFERENCE_KEY", "AZURE_AI_INFERENCE_ENDPOINT"],
        "ollama" => &["OLLAMA_HOST"],
        "litellm" => &["LITELLM_PROXY_URL", "LITELLM_MASTER_KEY"],
        "mlx" => &["OPENAI_BASE_URL"],
        DEEPSEEK => &["DEEPSEEK_API_KEY"],
        VERTEX_GEMINI | VERTEX_ANTHROPIC => &["GOOGLE_AUTH", "GOOGLE_CLOUD_PROJECT", "GOOGLE_CLOUD_LOCATION"],
        _ => &[],
    }
}

/// Dollars per million tokens, when the user gave them.
#[derive(Clone, Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Prices {
    pub input: f64,
    pub output: f64,
    pub cache_read: f64,
    pub cache_write: f64,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelSettings {
    pub provider: String,
    pub model: String,
    pub thinking: String,
    pub max_output_tokens: u64,
    pub context_window: u64,
    /// The longest wait for the next piece of an answer.
    pub timeout_secs: u64,
    pub max_retries: u32,
    pub prices: Option<Prices>,
    /// The vendor's variables under their canonical names.
    pub vars: HashMap<String, String>,
    /// Asks a model of the catalogue for the thinking the catalogue gives it, whatever `thinking` says.
    #[serde(default)]
    pub as_in_catalog: bool,
}

pub enum Message {
    User(String),
    Assistant {
        text: String,
        calls: Vec<ToolCall>,
        raw: Option<Raw>,
    },
    Tool {
        call_id: String,
        name: String,
        text: String,
        is_error: bool,
        picture: Option<Picture>,
    },
}

pub struct ToolSpec {
    pub name: String,
    pub description: String,
    /// A JSON Schema of an object.
    pub parameters: Value,
}

pub struct Request {
    pub system: String,
    pub messages: Vec<Message>,
    pub tools: Vec<ToolSpec>,
    /// Keeps the requests of one conversation on one prompt cache.
    pub cache_key: String,
    /// Fewer tokens for the answer than the settings allow, when the window has no room for them.
    pub max_output: Option<u64>,
}

/// The form an answer must have.
pub struct Form {
    /// Letters, digits, `_` and `-`.
    pub name: String,
    /// A JSON Schema of an object. For all providers to take it, every object names all its properties as `required` and
    /// says `additionalProperties: false`; what may be missing is of type `["string", "null"]`.
    pub schema: Value,
}

pub enum Delta {
    Text(String),
    Thinking(String),
    /// The model has begun to write a call of this tool.
    Tool(String),
}

#[derive(Default, Debug)]
pub struct Reply {
    pub text: String,
    pub thinking: String,
    pub calls: Vec<ToolCall>,
    pub raw: Option<Raw>,
    pub usage: Usage,
    /// stop, toolUse, length or refusal.
    pub stop: String,
    /// Why it was refused, when the provider said so.
    pub why: Option<String>,
    pub http_status: u16,
}

impl Reply {
    /// The answer to a request with a `Form`. An error when it was cut, refused, or is not JSON after all.
    pub fn value(&self) -> std::result::Result<Value, String> {
        match self.stop.as_str() {
            "stop" => serde_json::from_str(&self.text).map_err(|e| format!("The answer is not in the form that was asked: {e}")),
            "length" => Err("The answer was cut at the longest output.".into()),
            "refusal" => Err(self.why.clone().unwrap_or_else(|| "The model refused to answer.".into())),
            other => Err(format!("The model ended with '{other}' and not with an answer.")),
        }
    }
}

#[derive(Debug)]
pub struct Failure {
    pub message: String,
    pub http_status: Option<u16>,
    /// Worth another try, after this long when the provider said so.
    pub retry: Option<Option<Duration>>,
}

impl Failure {
    pub(crate) fn last(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            http_status: None,
            retry: None,
        }
    }
    pub(crate) fn again(message: impl Into<String>) -> Self {
        Self {
            retry: Some(None),
            ..Self::last(message)
        }
    }
    fn status(status: u16, message: String, wait: Option<Duration>) -> Self {
        let passes = matches!(status, 408 | 409 | 429 | 500..) && !is_spent(&message);
        Self {
            message,
            http_status: Some(status),
            retry: passes.then_some(wait),
        }
    }
}

/// Spent money or quota does not come back in a minute.
pub(crate) fn is_spent(message: &str) -> bool {
    let message = message.to_lowercase();
    [
        "insufficient_quota",
        "out of budget",
        "quota exceeded",
        "exceeded your current quota",
        "billing",
    ]
    .iter()
    .any(|words| message.contains(words))
}

pub(crate) type Got<T> = std::result::Result<T, Failure>;
pub type OnDelta<'a> = &'a mut (dyn FnMut(Delta) + Send);

pub struct Model {
    pub settings: ModelSettings,
    http: reqwest::Client,
    claude: Option<anthropic::Client>,
    profile: Option<Profile>,
    tokens: Option<auth::Tokens>,
}

/// A request ready to be sent, and to be written to the call log.
pub struct Prepared {
    pub body: Value,
    url: String,
    headers: Vec<(&'static str, String)>,
}

impl Prepared {
    pub fn url(&self) -> &str {
        &self.url
    }

    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers.iter().find(|(n, _)| *n == name).map(|(_, v)| v.as_str())
    }
}

fn base(url: &str) -> &str {
    url.trim().trim_end_matches('/')
}

impl Model {
    pub fn new(settings: ModelSettings) -> Result<Self> {
        let mut problems = Vec::new();
        if !PROVIDERS.contains(&settings.provider.as_str())
            && ![DEEPSEEK, VERTEX_GEMINI, VERTEX_ANTHROPIC].contains(&settings.provider.as_str())
        {
            problems.push(format!(
                "The provider '{}' is not one of: {}.",
                settings.provider,
                PROVIDERS.join(", ")
            ));
        }
        if !THINKING.contains(&settings.thinking.as_str()) {
            problems.push(format!(
                "The thinking level '{}' is not one of: {}.",
                settings.thinking,
                THINKING.join(", ")
            ));
        }
        if settings.model.trim().is_empty() {
            problems.push("The model is not set.".into());
        }
        for (what, n) in [
            ("maximum output", settings.max_output_tokens),
            ("context window", settings.context_window),
            ("timeout", settings.timeout_secs),
        ] {
            if n == 0 {
                problems.push(format!("The {what} is not set."));
            }
        }
        for name in needs_with(&settings.provider, &settings.vars) {
            if settings.vars.get(name).is_none_or(|v| v.trim().is_empty()) {
                problems.push(format!("{name} is not set; the provider {} needs it.", settings.provider));
            }
        }
        if settings.provider.starts_with("vertex-") {
            // They become parts of the address the token is sent to.
            for name in ["GOOGLE_CLOUD_PROJECT", "GOOGLE_CLOUD_LOCATION"] {
                let value = settings.vars.get(name).map_or("", String::as_str);
                if !value.chars().all(|c| c.is_ascii_alphanumeric() || "-.:".contains(c)) {
                    problems.push(format!("{name} '{value}' is not a name of Google Cloud."));
                }
            }
        }
        if !problems.is_empty() {
            return Err(Error::Config(problems));
        }
        let wait = Duration::from_secs(settings.timeout_secs);
        let http = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(30).min(wait))
            .read_timeout(wait)
            // A redirect would take the key to another place.
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .map_err(Error::other)?;
        let tokens = auth::Tokens::of(&settings.provider, &settings.vars, &http).map_err(Error::config)?;
        let var = |name: &str| settings.vars.get(name).cloned().unwrap_or_default();
        let claude = match settings.provider.as_str() {
            "anthropic" => {
                let mut b = anthropic::Client::builder()
                    .api_key(var("ANTHROPIC_API_KEY"))
                    .timeout(wait)
                    .max_redirects(0)
                    .max_retries(0);
                if let Some(url) = settings.vars.get("ANTHROPIC_BASE_URL").filter(|u| !u.is_empty()) {
                    b = b.base_url(base(url).to_string());
                }
                Some(b.build().map_err(|e| Error::config(format!("anthropic: {e}")))?)
            }
            "azure-anthropic" => {
                use anthropic::platforms::foundry;
                let url = var("AZURE_AI_INFERENCE_ENDPOINT");
                let url = base(&url).trim_end_matches("/v1/messages").trim_end_matches("/v1").to_string();
                let c = foundry::Client::builder()
                    .base_url(url)
                    .auth(match tokens {
                        // Put on each request by `send`.
                        Some(_) => foundry::Auth::None,
                        None => foundry::Auth::ApiKey(var("AZURE_AI_INFERENCE_KEY")),
                    })
                    .timeout(wait)
                    .max_redirects(0)
                    .max_retries(0)
                    .build()
                    .map_err(|e| Error::config(format!("azure-anthropic: {e}")))?;
                let inner: &anthropic::Client = c.as_ref();
                Some(inner.clone())
            }
            VERTEX_ANTHROPIC => {
                use anthropic::platforms::vertex;
                let mut b = vertex::Client::builder()
                    .project(var("GOOGLE_CLOUD_PROJECT"))
                    .region(var("GOOGLE_CLOUD_LOCATION"))
                    .auth(vertex::Auth::None)
                    .timeout(wait)
                    .max_redirects(0)
                    .max_retries(0);
                if let Some(url) = settings.vars.get("ANTHROPIC_VERTEX_BASE_URL").filter(|u| !u.is_empty()) {
                    b = b.base_url(base(url).to_string());
                }
                let c = b.build().map_err(|e| Error::config(format!("{VERTEX_ANTHROPIC}: {e}")))?;
                let inner: &anthropic::Client = c.as_ref();
                Some(inner.clone())
            }
            _ => None,
        };
        let profile = catalog::find(&settings.provider, &settings.model);
        if settings.as_in_catalog && profile.is_none() {
            return Err(Error::config(format!(
                "The catalogue has no model {}/{}.",
                settings.provider, settings.model
            )));
        }
        // A fallback answers with another model than the one that was chosen: only for who takes the catalogue as it is.
        let profile = profile.map(|p| if settings.as_in_catalog { p.clone() } else { p.without_fallbacks() });
        Ok(Self {
            settings,
            http,
            claude,
            profile,
            tokens,
        })
    }

    pub fn name(&self) -> String {
        format!("{}/{}", self.settings.provider, self.settings.model)
    }

    pub fn cost(&self, u: &Usage) -> Option<f64> {
        let p = self.settings.prices.as_ref()?;
        let sum = u.input as f64 * p.input
            + u.output as f64 * p.output
            + u.cache_read as f64 * p.cache_read
            + u.cache_write as f64 * p.cache_write;
        Some(sum / 1e6)
    }

    fn var(&self, name: &str) -> &str {
        self.settings.vars.get(name).map_or("", String::as_str)
    }

    /// What the catalogue knows of the model.
    pub fn profile(&self) -> Option<&Profile> {
        self.profile.as_ref()
    }

    /// The effort to ask for, when thinking is on.
    fn effort(&self) -> Option<&str> {
        (self.settings.thinking != "off").then_some(self.settings.thinking.as_str())
    }

    /// What the catalogue sends for thinking, with the effort of the settings in the place of its own; none for a
    /// model that is not in it.
    fn thinking(&self) -> Option<Map<String, Value>> {
        let mut own = self.profile.as_ref()?.settings.clone();
        if self.settings.as_in_catalog {
            return Some(own);
        }
        let Some(effort) = self.effort() else {
            return Some(Map::new());
        };
        if let Some(e) = own.get_mut("output_config").and_then(|c| c.get_mut("effort")) {
            *e = json!(if effort == "minimal" { "low" } else { effort });
        }
        if let Some(e) = own.get_mut("reasoning").and_then(|r| r.get_mut("effort")) {
            *e = json!(effort);
        }
        if let Some(e) = own.get_mut("thinkingConfig").and_then(|c| c.get_mut("thinkingLevel")) {
            *e = json!(gemini_level(effort));
        }
        Some(own)
    }

    fn max_output(&self, r: &Request) -> u64 {
        r.max_output
            .map_or(self.settings.max_output_tokens, |m| m.min(self.settings.max_output_tokens))
    }

    fn sees_pictures(&self) -> bool {
        self.profile.as_ref().is_none_or(|p| p.images)
    }

    /// The text of a tool's answer, and its picture where the model can look at it.
    fn answer<'a>(&self, text: &'a str, picture: &'a Option<Picture>) -> (std::borrow::Cow<'a, str>, Option<&'a Picture>) {
        match picture {
            Some(p) if self.sees_pictures() => (text.into(), Some(p)),
            Some(_) => (format!("{text}\n{NO_PICTURE}").into(), None),
            None => (text.into(), None),
        }
    }

    pub fn prepare(&self, r: &Request) -> Prepared {
        let bearer = |key: &str| ("authorization", format!("Bearer {key}"));
        match self.settings.provider.as_str() {
            "openai" => {
                let url = self
                    .settings
                    .vars
                    .get("OPENAI_BASE_URL")
                    .map_or("https://api.openai.com/v1", |u| base(u));
                let mut headers = vec![bearer(self.var("OPENAI_API_KEY"))];
                if !self.var("OPENAI_ORG_ID").is_empty() {
                    headers.push(("openai-organization", self.var("OPENAI_ORG_ID").to_string()));
                }
                Prepared {
                    body: self.responses_body(r, &self.settings.model),
                    url: format!("{url}/responses"),
                    headers,
                }
            }
            "azure-openai" => Prepared {
                body: self.responses_body(r, self.var("AZURE_OPENAI_DEPLOYMENT")),
                // The whole address, for a gateway of one's own; otherwise the resource's.
                url: match self.var("AZURE_OPENAI_BASE_URL") {
                    "" => format!(
                        "{}/openai/v1/responses",
                        base(self.var("AZURE_OPENAI_ENDPOINT")).trim_end_matches("/openai/v1")
                    ),
                    url => format!("{}/responses", base(url)),
                },
                headers: match self.tokens {
                    Some(_) => Vec::new(),
                    None => vec![("api-key", self.var("AZURE_OPENAI_API_KEY").to_string())],
                },
            },
            "gemini" => Prepared {
                body: self.gemini_body(r),
                url: format!(
                    "{}/models/{}:streamGenerateContent?alt=sse",
                    match self.var("GOOGLE_GEMINI_BASE_URL") {
                        "" => "https://generativelanguage.googleapis.com/v1beta",
                        url => base(url),
                    },
                    self.settings.model
                ),
                headers: vec![("x-goog-api-key", self.var("GOOGLE_API_KEY").to_string())],
            },
            VERTEX_GEMINI => {
                let place = self.var("GOOGLE_CLOUD_LOCATION");
                let host = match (self.var("GOOGLE_VERTEX_BASE_URL"), place) {
                    ("", "global") => "https://aiplatform.googleapis.com".to_string(),
                    ("", "us" | "eu") => format!("https://aiplatform.{place}.rep.googleapis.com"),
                    ("", _) => format!("https://{place}-aiplatform.googleapis.com"),
                    (url, _) => base(url).to_string(),
                };
                Prepared {
                    body: self.gemini_body(r),
                    url: format!(
                        "{host}/v1/projects/{}/locations/{place}/publishers/google/models/{}:streamGenerateContent?alt=sse",
                        self.var("GOOGLE_CLOUD_PROJECT"),
                        self.settings.model
                    ),
                    headers: Vec::new(),
                }
            }
            "anthropic" | "azure-anthropic" | VERTEX_ANTHROPIC => Prepared {
                body: self.claude_body(r),
                url: String::new(),
                headers: match &self.profile {
                    Some(p) if !p.betas.is_empty() => vec![("anthropic-beta", p.betas.join(","))],
                    _ => Vec::new(),
                },
            },
            DEEPSEEK => Prepared {
                body: self.deepseek_body(r),
                url: format!(
                    "{}/chat/completions",
                    match self.var("DEEPSEEK_BASE_URL") {
                        "" => "https://api.deepseek.com",
                        url => base(url),
                    }
                ),
                headers: vec![bearer(self.var("DEEPSEEK_API_KEY"))],
            },
            local => {
                let (url, headers) = match local {
                    "ollama" => {
                        let host = base(self.var("OLLAMA_HOST"));
                        let host = if host.contains("://") {
                            host.to_string()
                        } else {
                            format!("http://{host}")
                        };
                        (format!("{host}/v1"), vec![])
                    }
                    "litellm" => (
                        base(self.var("LITELLM_PROXY_URL")).to_string(),
                        vec![bearer(self.var("LITELLM_MASTER_KEY"))],
                    ),
                    _ => (base(self.var("OPENAI_BASE_URL")).to_string(), vec![]),
                };
                Prepared {
                    body: self.chat_body(r),
                    url: format!("{url}/chat/completions"),
                    headers,
                }
            }
        }
    }

    /// The same request, with an answer that must have this form: the provider holds the model to it. Read the answer
    /// with `Reply::value`. An error where the provider has no such thing.
    pub fn prepare_as(&self, r: &Request, form: &Form) -> Result<Prepared> {
        let mut p = self.prepare(r);
        let (name, schema) = (&form.name, &form.schema);
        match self.settings.provider.as_str() {
            "openai" | "azure-openai" => {
                p.body["text"]["format"] = json!({"type": "json_schema", "name": name, "schema": schema, "strict": true});
            }
            "anthropic" | "azure-anthropic" | VERTEX_ANTHROPIC => {
                p.body["output_config"]["format"] = json!({"type": "json_schema", "schema": schema});
            }
            "gemini" | VERTEX_GEMINI => {
                p.body["generationConfig"]["responseMimeType"] = json!("application/json");
                p.body["generationConfig"]["responseJsonSchema"] = schema.clone();
            }
            "ollama" | "litellm" => {
                p.body["response_format"] = json!({"type": "json_schema", "json_schema": {"name": name, "schema": schema, "strict": true}});
            }
            other => return Err(Error::bad(format!("The provider {other} does not hold an answer to a form."))),
        }
        Ok(p)
    }

    /// Sends a request once and reads its answer to the end.
    pub async fn send(&self, p: &Prepared, on: OnDelta<'_>) -> Got<Reply> {
        let mut reader = Reader::of(&self.settings.provider);
        let token = match &self.tokens {
            Some(t) => Some(format!("Bearer {}", t.token().await?)),
            None => None,
        };
        let status = match self.settings.provider.as_str() {
            "anthropic" | "azure-anthropic" | VERTEX_ANTHROPIC => self.claude(p, token, &mut reader, on).await?,
            _ => stream(self.post(p, token).await?, &mut reader, on).await?,
        };
        let mut reply = reader.finish()?;
        reply.http_status = status;
        if let Some(raw) = &mut reply.raw {
            raw.of = self.name();
        }
        if !reply.calls.is_empty() && reply.stop == "stop" {
            reply.stop = "toolUse".into();
        }
        Ok(reply)
    }

    /// The body goes as it was prepared, and so as it is logged; the SDK carries it.
    async fn claude(&self, p: &Prepared, token: Option<String>, reader: &mut Reader, on: OnDelta<'_>) -> Got<u16> {
        let client = self.claude.as_ref().expect("built for the Claude providers");
        let nothing = anthropic::types::messages::MessageCreateParams::new(self.settings.model.as_str(), Vec::new(), 1);
        let mut call = client.messages().create_stream(nothing).json_body(&p.body);
        for (name, value) in &p.headers {
            call = call.header(*name, value.as_str());
        }
        if let Some(token) = token {
            call = call.header("authorization", token);
        }
        let mut events = call.unvalidated().await.map_err(|e| claude_failure(&e.into()))?;
        let status = events.status().as_u16();
        while let Some(event) = events.try_next().await.map_err(|e| claude_failure(&e.into()))? {
            if !reader.take(event.as_json_str(), on)? {
                break;
            }
        }
        Ok(status)
    }

    async fn post(&self, p: &Prepared, token: Option<String>) -> Got<reqwest::Response> {
        let mut q = self.http.post(&p.url).header("accept", "text/event-stream").json(&p.body);
        for (name, value) in &p.headers {
            q = q.header(*name, value);
        }
        if let Some(token) = token {
            q = q.header("authorization", token);
        }
        let res = q.send().await.map_err(network)?;
        let status = res.status().as_u16();
        if res.status().is_success() {
            return Ok(res);
        }
        let wait = res
            .headers()
            .get("retry-after")
            .and_then(|v| v.to_str().ok()?.parse().ok())
            .map(Duration::from_secs);
        let text = res.text().await.unwrap_or_default();
        Err(Failure::status(status, format!("HTTP {status}: {}", explain(&text)), wait))
    }

    /// The provider's own form of an earlier answer, when it is this model's.
    fn raw<'a>(&self, raw: &'a Option<Raw>) -> Option<&'a Value> {
        raw.as_ref().filter(|r| r.of == self.name()).map(|r| &r.content)
    }

    // ---------------------------------------------------------------- OpenAI Responses

    fn responses_body(&self, r: &Request, model: &str) -> Value {
        let role = if self.profile.as_ref().is_some_and(|p| p.developer) {
            "developer"
        } else {
            "system"
        };
        let mut input = vec![json!({"role": role, "content": r.system})];
        for m in &r.messages {
            match m {
                Message::User(t) => input.push(json!({"role": "user", "content": [{"type": "input_text", "text": t}]})),
                Message::Assistant { text, calls, raw } => match self.raw(raw).and_then(Value::as_array) {
                    Some(items) => input.extend(items.iter().cloned()),
                    None => {
                        if !text.trim().is_empty() {
                            input.push(json!({"role": "assistant", "content": text}));
                        }
                        input.extend(calls.iter().map(
                            |c| json!({"type": "function_call", "call_id": c.id, "name": c.name, "arguments": object(&c.arguments).to_string()}),
                        ));
                    }
                },
                Message::Tool {
                    call_id, text, picture, ..
                } => {
                    let output = match self.answer(text, picture) {
                        (text, None) => json!(text),
                        (text, Some(p)) => json!([
                            {"type": "input_text", "text": text},
                            {"type": "input_image", "detail": "auto", "image_url": format!("data:{};base64,{}", p.media_type, p.data)},
                        ]),
                    };
                    input.push(json!({"type": "function_call_output", "call_id": call_id, "output": output}));
                }
            }
        }
        let mut body = json!({
            "model": model, "input": input, "stream": true,
            // Nothing of the conversation is kept by the provider.
            "store": false,
            "max_output_tokens": self.max_output(r), "prompt_cache_key": r.cache_key,
        });
        if !r.tools.is_empty() {
            body["tools"] = r
                .tools
                .iter()
                .map(|t| json!({"type": "function", "name": t.name, "description": t.description, "parameters": t.parameters, "strict": false}))
                .collect();
        }
        match (self.thinking(), self.effort()) {
            (Some(own), _) => add(&mut body, own),
            (None, Some(effort)) => {
                body["reasoning"] = json!({"effort": effort, "summary": "auto"});
                body["include"] = json!(["reasoning.encrypted_content"]);
            }
            (None, None) => {}
        }
        body
    }

    // ---------------------------------------------------------------- chat completions

    fn chat_body(&self, r: &Request) -> Value {
        let mut messages = vec![json!({"role": "system", "content": r.system})];
        for m in &r.messages {
            messages.push(match m {
                Message::User(t) => json!({"role": "user", "content": t}),
                Message::Assistant { text, calls, .. } if calls.is_empty() => json!({"role": "assistant", "content": text}),
                Message::Assistant { text, calls, .. } => json!({
                    "role": "assistant", "content": text,
                    "tool_calls": calls.iter().map(|c| json!({"id": c.id, "type": "function",
                        "function": {"name": c.name, "arguments": object(&c.arguments).to_string()}})).collect::<Vec<_>>(),
                }),
                Message::Tool {
                    call_id, text, picture, ..
                } => {
                    // The answer of a tool is text in this format.
                    let note = if picture.is_some() {
                        format!("{text}\n{NO_PICTURE}")
                    } else {
                        text.clone()
                    };
                    json!({"role": "tool", "tool_call_id": call_id, "content": note})
                }
            });
        }
        let mut body = json!({
            "model": self.settings.model, "messages": messages, "stream": true, "stream_options": {"include_usage": true},
            "max_tokens": self.max_output(r),
        });
        if !r.tools.is_empty() {
            body["tools"] = r
                .tools
                .iter()
                .map(
                    |t| json!({"type": "function", "function": {"name": t.name, "description": t.description, "parameters": t.parameters}}),
                )
                .collect();
        }
        if let Some(effort) = self.effort() {
            body["reasoning_effort"] = json!(effort);
        }
        body
    }

    // ---------------------------------------------------------------- DeepSeek

    /// Chat completions, with what DeepSeek asks for beside it (api-docs.deepseek.com/guides/thinking_mode): thinking is
    /// switched on or off by its own setting, and in a request with tools every earlier answer goes back with its
    /// `reasoning_content`, or the request is refused (400).
    fn deepseek_body(&self, r: &Request) -> Value {
        let mut body = self.chat_body(r);
        let mut messages = vec![body["messages"][0].take()];
        // A tool's answer is text; its pictures follow the answers of the round, in a message of the user's.
        let mut pictures: Vec<Value> = Vec::new();
        let sees = self.deepseek_sees();
        for (m, plain) in r.messages.iter().zip(body["messages"].as_array_mut().into_iter().flatten().skip(1)) {
            if !matches!(m, Message::Tool { .. }) {
                show(&mut messages, &mut pictures);
            }
            messages.push(match m {
                Message::Assistant { raw, .. } => match self.raw(raw) {
                    Some(own) => own[0].clone(),
                    None => {
                        plain["reasoning_content"] = json!("");
                        plain.take()
                    }
                },
                Message::Tool {
                    call_id,
                    text,
                    picture: Some(p),
                    ..
                } if sees => {
                    let url = format!("data:{};base64,{}", p.media_type, p.data);
                    pictures.push(json!({"type": "image_url", "image_url": {"url": url}}));
                    json!({"role": "tool", "tool_call_id": call_id, "content": text})
                }
                _ => plain.take(),
            });
        }
        show(&mut messages, &mut pictures);
        body["messages"] = json!(messages);
        body["thinking"] = json!({"type": if self.effort().is_some() { "enabled" } else { "disabled" }});
        if let Some(effort) = self.effort() {
            // It knows three efforts; these are the ones it takes the others for.
            body["reasoning_effort"] = json!(match effort {
                "minimal" | "low" => "low",
                "max" => "max",
                _ => "high",
            });
        }
        body
    }

    /// Of DeepSeek's models Flash looks at pictures.
    fn deepseek_sees(&self) -> bool {
        self.settings.model.contains("flash")
    }

    // ---------------------------------------------------------------- Gemini

    fn gemini_body(&self, r: &Request) -> Value {
        // Only Gemini 3 and later match a call by its id; of a model that is not known it is not known either.
        let ids = self.profile.as_ref().is_none_or(|p| p.call_ids);
        let (signs, pictures_inside) = self.profile.as_ref().map_or((false, false), |p| (p.call_ids, p.images_in_results));
        let id_of = |id: &str| (ids && !is_own_id(id)).then(|| json!(id));
        let mut contents: Vec<Value> = Vec::new();
        // For a model whose results hold none: shown in a turn of their own, after the results of the round.
        let mut pictures: Vec<Value> = Vec::new();
        for m in &r.messages {
            if !matches!(m, Message::Tool { .. }) && !pictures.is_empty() {
                contents.push(json!({"role": "user", "parts": std::mem::take(&mut pictures)}));
            }
            let (role, parts) = match m {
                Message::User(t) => ("user", vec![json!({"text": t})]),
                Message::Assistant { text, calls, raw } => (
                    "model",
                    match self.raw(raw).and_then(Value::as_array) {
                        Some(parts) => parts.clone(),
                        None => {
                            let words = (!text.trim().is_empty()).then(|| json!({"text": text}));
                            let calls = calls.iter().enumerate().map(|(k, c)| {
                                let mut call = json!({"name": c.name, "args": object(&c.arguments)});
                                if let Some(id) = id_of(&c.id) {
                                    call["id"] = id;
                                }
                                let mut part = json!({"functionCall": call});
                                if k == 0 && signs {
                                    // Gemini 3 asks for a signature; this is Google's word for a call that another
                                    // model made.
                                    part["thoughtSignature"] = json!("skip_thought_signature_validator");
                                }
                                part
                            });
                            words.into_iter().chain(calls).collect()
                        }
                    },
                ),
                Message::Tool {
                    call_id,
                    name,
                    text,
                    is_error,
                    picture,
                } => {
                    let key = if *is_error { "error" } else { "output" };
                    let (text, picture) = self.answer(text, picture);
                    let mut answer = json!({"name": name, "response": {key: text}});
                    if let Some(id) = id_of(call_id) {
                        answer["id"] = id;
                    }
                    if let Some(p) = picture {
                        let data = json!({"inlineData": {"mimeType": p.media_type, "data": p.data}});
                        if pictures_inside {
                            answer["parts"] = json!([data]);
                        } else {
                            pictures.extend([json!({"text": "Tool result image:"}), data]);
                        }
                    }
                    ("user", vec![json!({"functionResponse": answer})])
                }
            };
            if parts.is_empty() {
                continue;
            }
            match contents.last_mut() {
                // Turns alternate, and the results of one round belong in one turn.
                Some(last) if last["role"] == role => last["parts"].as_array_mut().expect("made above").extend(parts),
                _ => contents.push(json!({"role": role, "parts": parts})),
            }
        }
        if !pictures.is_empty() {
            contents.push(json!({"role": "user", "parts": pictures}));
        }
        let mut generation = json!({"maxOutputTokens": self.max_output(r)});
        match (self.thinking(), self.effort()) {
            (Some(own), _) => add(&mut generation, own),
            (None, Some(effort)) => {
                generation["thinkingConfig"] = json!({"includeThoughts": true});
                // Gemini 2 takes a budget of tokens instead of a level; it is left to choose its own.
                if !self.settings.model.starts_with("gemini-2") {
                    generation["thinkingConfig"]["thinkingLevel"] = json!(gemini_level(effort));
                }
            }
            (None, None) => {}
        }
        let mut body = json!({
            "systemInstruction": {"role": "user", "parts": [{"text": r.system}]}, "contents": contents, "generationConfig": generation,
        });
        if !r.tools.is_empty() {
            let list: Vec<Value> = r
                .tools
                .iter()
                .map(|t| json!({"name": t.name, "description": t.description, "parametersJsonSchema": t.parameters}))
                .collect();
            body["tools"] = json!([{"functionDeclarations": list}]);
        }
        body
    }

    // ---------------------------------------------------------------- Claude

    fn claude_body(&self, r: &Request) -> Value {
        let cached = json!({"type": "ephemeral"});
        let mut messages: Vec<Value> = Vec::new();
        for m in &r.messages {
            let (role, blocks) = match m {
                Message::User(t) => ("user", vec![json!({"type": "text", "text": t})]),
                Message::Assistant { text, calls, raw } => (
                    "assistant",
                    match self.raw(raw).and_then(Value::as_array) {
                        Some(blocks) => blocks.clone(),
                        None => {
                            let words = (!text.trim().is_empty()).then(|| json!({"type": "text", "text": text}));
                            let calls = calls
                                .iter()
                                .map(|c| json!({"type": "tool_use", "id": c.id, "name": c.name, "input": object(&c.arguments)}));
                            words.into_iter().chain(calls).collect()
                        }
                    },
                ),
                Message::Tool {
                    call_id,
                    text,
                    is_error,
                    picture,
                    ..
                } => {
                    let content = match self.answer(text, picture) {
                        (text, None) => json!(text),
                        (text, Some(p)) => json!([
                            {"type": "text", "text": text},
                            {"type": "image", "source": {"type": "base64", "media_type": p.media_type, "data": p.data}},
                        ]),
                    };
                    (
                        "user",
                        vec![json!({"type": "tool_result", "tool_use_id": call_id, "content": content, "is_error": is_error})],
                    )
                }
            };
            if blocks.is_empty() {
                continue;
            }
            match messages.last_mut() {
                // The results of one round belong in one turn; a question asked meanwhile is one of its own.
                Some(last) if matches!(m, Message::Tool { .. }) && last["content"][0]["type"] == "tool_result" => {
                    last["content"].as_array_mut().expect("made above").extend(blocks);
                }
                _ => messages.push(json!({"role": role, "content": blocks})),
            }
        }
        // The next request of the conversation reads all this from the cache.
        if let Some(block) = messages.last_mut().and_then(|m| m["content"].as_array_mut()?.last_mut()) {
            block["cache_control"] = cached.clone();
        }
        let max_tokens = self.max_output(r);
        let mut body = json!({
            "model": self.settings.model, "max_tokens": max_tokens, "stream": true,
            "messages": messages,
        });
        // Behind the tools, so that its mark covers them too. Claude refuses the mark on an empty text, so a request
        // without instructions has no system block at all.
        if !r.system.is_empty() {
            body["system"] = json!([{"type": "text", "text": r.system, "cache_control": cached}]);
        }
        if !r.tools.is_empty() {
            body["tools"] = r
                .tools
                .iter()
                .map(|t| json!({"name": t.name, "description": t.description, "eager_input_streaming": true, "input_schema": t.parameters}))
                .collect();
        }
        match (self.thinking(), self.effort()) {
            (Some(own), _) => add(&mut body, own),
            (None, Some(effort)) => {
                body["thinking"] = json!({"type": "adaptive", "display": "summarized"});
                body["output_config"] = json!({"effort": if effort == "minimal" { "low" } else { effort }});
            }
            (None, None) => {}
        }
        if let Some(budget) = body["thinking"]["budget_tokens"].as_u64().filter(|b| *b >= max_tokens) {
            // The budget is a part of the answer's tokens.
            body["thinking"]["budget_tokens"] = json!((max_tokens / 2).max(1024).min(budget));
        }
        body
    }
}

/// Puts the pictures of a round of tools behind its answers.
fn show(messages: &mut Vec<Value>, pictures: &mut Vec<Value>) {
    if !pictures.is_empty() {
        let mut content = vec![json!({"type": "text", "text": "Attached image(s) from tool result:"})];
        content.append(pictures);
        messages.push(json!({"role": "user", "content": content}));
    }
}

const NO_PICTURE: &str = "(tool image omitted: model does not support images)";

fn add(body: &mut Value, settings: Map<String, Value>) {
    for (key, value) in settings {
        body[key] = value;
    }
}

fn gemini_level(effort: &str) -> &str {
    if matches!(effort, "xhigh" | "max") { "high" } else { effort }
}

/// The arguments of a call as the providers take them back: an object. What the model wrote wrong is told by the
/// call's answer.
fn object(arguments: &Value) -> Value {
    if arguments.is_object() { arguments.clone() } else { json!({}) }
}

/// An id of our own making means the model gave none.
fn is_own_id(id: &str) -> bool {
    id.starts_with("own-") || id.starts_with("own_")
}

fn claude_failure(e: &anthropic::Error) -> Failure {
    let status = e.status().map(|s| s.as_u16());
    match status {
        Some(s) => Failure::status(s, e.to_string(), None),
        None => Failure::again(e.to_string()),
    }
}

fn network(e: reqwest::Error) -> Failure {
    let e = e.without_url();
    let mut message = e.to_string();
    let mut inner: Option<&dyn std::error::Error> = std::error::Error::source(&e);
    while let Some(i) = inner {
        message = format!("{message}: {i}");
        inner = i.source();
    }
    if e.is_builder() {
        Failure::last(message)
    } else {
        Failure::again(message)
    }
}

/// The message inside a provider's error, or the beginning of whatever it sent.
pub(crate) fn explain(text: &str) -> String {
    let v: Value = serde_json::from_str(text).unwrap_or(Value::Null);
    let v = if v.is_array() { v[0].clone() } else { v };
    ["/error/message", "/message", "/error"]
        .iter()
        .find_map(|p| v.pointer(p).and_then(Value::as_str))
        .map_or_else(|| crate::cut(text.trim(), 400).0.to_string(), String::from)
}

/// Hands the answer to the reader as it comes.
async fn stream(res: reqwest::Response, reader: &mut Reader, on: OnDelta<'_>) -> Got<u16> {
    let status = res.status().as_u16();
    let mut stream = res.bytes_stream();
    let mut lines = read::Lines::default();
    while let Some(chunk) = stream.next().await {
        for data in lines.push(&chunk.map_err(network)?) {
            if data == "[DONE]" || !reader.take(&data, on)? {
                return Ok(status);
            }
        }
    }
    Ok(status)
}
