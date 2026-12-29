//! What a conversation is made of.

use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct Usage {
    /// Tokens read at the full price: not from the cache, not written to it.
    pub input: u64,
    pub output: u64,
    pub cache_read: u64,
    pub cache_write: u64,
}

impl Usage {
    /// Everything the request and its answer took of the model's window.
    pub fn context(&self) -> u64 {
        self.input + self.output + self.cache_read + self.cache_write
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    /// An object; a text when the model wrote what is not JSON.
    pub arguments: Value,
}

/// What the provider itself sent, kept to be sent back as it was (it holds the model's signed or sealed thinking).
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Raw {
    /// The provider and model it belongs to: it is never shown to another.
    pub of: String,
    pub content: Value,
}

/// A picture a tool answers with.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Picture {
    pub media_type: String,
    /// base64
    pub data: String,
}

/// What ends the wait of a call.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "lowercase")]
pub enum Wake {
    /// What it waited for came: the user's answer, the end of other work.
    Answer(Value),
    /// Its time ran out.
    Expired,
    /// The user asked something else instead.
    Question,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(tag = "kind", rename_all = "lowercase", rename_all_fields = "camelCase")]
pub enum Body {
    User {
        /// What the user wrote.
        text: String,
        /// What the model is sent in its place, when the application adds to it.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        sent: Option<String>,
        /// The application's own name of the question: the same one is not taken twice.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        key: Option<String>,
    },
    Assistant {
        text: String,
        thinking: String,
        tool_calls: Vec<ToolCall>,
        model: String,
        usage: Option<Usage>,
        /// stop, toolUse, length, refusal, error, aborted or turnLimit.
        stop_reason: String,
        error: Option<String>,
        duration_ms: Option<i64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        raw: Option<Raw>,
    },
    Tool {
        call_id: String,
        name: String,
        is_error: bool,
        text: String,
        details: Value,
        duration_ms: Option<i64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        picture: Option<Picture>,
    },
    /// The summary that stands, for the model, in the place of every entry before it up to `up_to`.
    Note { text: String, summary: String, up_to: i64 },
    /// What no longer fits the model: the answers of tools before the entry `results_before` are left out, and all
    /// entries before `from`.
    Shortened { results_before: i64, from: i64 },
    /// A call that cannot answer yet (`tools::Wait`). It waits until an entry `Woken` and then a `Tool` of the same call;
    /// an answer of the model after it means that nobody waits any more.
    Waiting {
        call_id: String,
        name: String,
        /// What it waits for, in the application's own terms.
        memo: Value,
        until: Option<i64>,
        yields: bool,
    },
    /// What ended the wait of a call. The call's result follows; where it does not, the program ended first.
    Woken { call_id: String, by: Wake },
}

impl Body {
    pub fn user(text: impl Into<String>) -> Self {
        Body::User {
            text: text.into(),
            sent: None,
            key: None,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Entry {
    /// Grows within a conversation.
    pub id: i64,
    pub at: i64,
    #[serde(flatten)]
    pub body: Body,
}

impl Entry {
    /// The entry as an interface shows it: without what only the model is sent.
    pub fn view(&self) -> Value {
        let mut v = serde_json::to_value(self).unwrap_or(Value::Null);
        if let Some(o) = v.as_object_mut() {
            for hidden in ["raw", "summary", "sent", "picture"] {
                o.remove(hidden);
            }
        }
        v
    }
}
