//! What an agent keeps: conversations and their entries, and, where the store has them, memories and the log of every
//! call to a model or a tool.
//!
//! |  | `SqliteStore` | `JsonlStore` |
//! |---|---|---|
//! | where | one file | a folder, a file of JSON lines for each conversation |
//! | conversations, entries, memories | yes | yes |
//! | the log of calls | yes | no |
//! | two programs at once | yes | no |
//!
//! Every step is written before it is shown.

// An application can bring a store of its own and take neither.
#![cfg_attr(not(any(feature = "sqlite", feature = "jsonl")), allow(dead_code))]

#[cfg(feature = "jsonl")]
mod jsonl;
#[cfg(feature = "sqlite")]
mod sqlite;

#[cfg(feature = "jsonl")]
pub use jsonl::{JsonlOptions, JsonlStore};
#[cfg(feature = "sqlite")]
pub use sqlite::{CallFilter, SqliteOptions, SqliteStore};

use crate::entry::{Body, Entry, Usage};
use crate::{Error, Result, cut, now_ms};
use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct Conversation {
    pub id: i64,
    /// What it is about, in the application's own terms (a book, a meeting).
    pub subject: Option<String>,
    pub title: String,
    pub created_at: i64,
    pub updated_at: i64,
    /// An answer is under way, or was when the program ended.
    pub running: bool,
}

pub trait Store: Send + Sync {
    /// In the user's order; those of one subject when it is given.
    fn conversations(&self, subject: Option<&str>) -> Result<Vec<Conversation>>;
    fn conversation(&self, id: i64) -> Result<Conversation>;
    fn create(&self, subject: Option<&str>, title: &str) -> Result<i64>;
    fn rename(&self, id: i64, title: &str) -> Result<()>;
    /// It was used now.
    fn touch(&self, id: i64) -> Result<()>;
    fn set_running(&self, id: i64, running: bool) -> Result<()>;
    /// Erases a conversation with all that belongs to it.
    fn delete(&self, id: i64) -> Result<()>;
    /// Sets the order; it must name every conversation once.
    fn reorder(&self, order: &[i64]) -> Result<()>;
    fn append_at(&self, conversation: i64, at: i64, body: Body) -> Result<Entry>;
    fn append(&self, conversation: i64, body: Body) -> Result<Entry> {
        self.append_at(conversation, now_ms(), body)
    }
    fn entries(&self, conversation: i64) -> Result<Vec<Entry>>;
    /// Those behind the entry `after`.
    fn entries_after(&self, conversation: i64, after: i64) -> Result<Vec<Entry>> {
        let mut entries = self.entries(conversation)?;
        entries.retain(|e| e.id > after);
        Ok(entries)
    }
    fn memories(&self) -> Option<&dyn Memories> {
        None
    }
    fn call_log(&self) -> Option<&dyn CallLog> {
        None
    }
}

/// What a store says to the user.
#[derive(Clone, Debug)]
pub struct Words {
    /// `{id}` is the conversation's number.
    pub no_conversation: &'static str,
    pub empty_title: &'static str,
    pub wrong_order: &'static str,
    pub no_call: &'static str,
}

impl Words {
    pub const ENGLISH: Self = Self {
        no_conversation: "There is no conversation {id}.",
        empty_title: "The title cannot be empty.",
        wrong_order: "The order must have every conversation once.",
        no_call: "There is no such call.",
    };

    fn no_conversation(&self, id: i64) -> Error {
        Error::NotFound(self.no_conversation.replace("{id}", &id.to_string()))
    }

    fn title(&self, title: &str) -> Result<String> {
        match cut(title.trim(), 200).0 {
            "" => Err(Error::bad(self.empty_title)),
            title => Ok(title.to_string()),
        }
    }

    fn order(&self, mut have: Vec<i64>, order: &[i64]) -> Result<()> {
        let mut given = order.to_vec();
        have.sort_unstable();
        given.sort_unstable();
        if have == given { Ok(()) } else { Err(Error::bad(self.wrong_order)) }
    }
}

// ---------------------------------------------------------------- memories

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct Memory {
    pub id: String,
    pub text: String,
    pub category: String,
    pub pinned: bool,
    pub enabled: bool,
    pub source: String,
    pub created_at: i64,
    pub updated_at: i64,
}

#[derive(Default, Deserialize)]
pub struct MemoryChange {
    pub text: Option<String>,
    pub category: Option<String>,
    pub pinned: Option<bool>,
    pub enabled: Option<bool>,
}

impl Memory {
    fn change(&mut self, change: &MemoryChange, categories: &[&str]) -> Result<()> {
        if let Some(t) = &change.text {
            self.text = memory_text(t)?;
        }
        if let Some(c) = &change.category {
            self.category = known(c, categories)?.to_string();
        }
        if change.text.is_some() || change.category.is_some() {
            self.updated_at = now_ms();
        }
        self.pinned = change.pinned.unwrap_or(self.pinned);
        self.enabled = change.enabled.unwrap_or(self.enabled);
        Ok(())
    }
}

pub trait Memories: Send + Sync {
    /// Pinned first, then the newest.
    fn all(&self) -> Result<Vec<Memory>>;
    fn add(&self, text: &str, category: &str, source: &str) -> Result<Memory>;
    fn change(&self, id: &str, change: &MemoryChange) -> Result<Memory>;
    fn delete(&self, id: &str) -> Result<()>;
    fn get(&self, id: &str) -> Result<Memory> {
        self.all()?.into_iter().find(|m| m.id == id).ok_or_else(|| no_memory(id))
    }
    /// The switched-on memories that fit in `budget` characters, and how many did not.
    fn that_fit(&self, budget: usize) -> Result<(Vec<Memory>, usize)> {
        let (mut used, mut left, mut chars) = (Vec::new(), 0, 0);
        for m in self.all()?.into_iter().filter(|m| m.enabled) {
            let n = m.text.chars().count();
            if chars + n > budget {
                left += 1;
            } else {
                chars += n;
                used.push(m);
            }
        }
        Ok((used, left))
    }
}

fn no_memory(id: &str) -> Error {
    Error::bad(format!("There is no memory {id}."))
}

fn memory_id(id: &str) -> Result<i64> {
    id.strip_prefix('m').and_then(|n| n.parse().ok()).ok_or_else(|| no_memory(id))
}

fn memory_text(t: &str) -> Result<String> {
    let t = t.trim();
    match t.chars().count() {
        0 => Err(Error::bad("A memory cannot be empty.")),
        n if n > 4000 => Err(Error::bad("A memory holds up to 4000 characters.")),
        _ => Ok(t.to_string()),
    }
}

fn known<'a>(category: &'a str, categories: &[&str]) -> Result<&'a str> {
    if categories.contains(&category) {
        return Ok(category);
    }
    Err(Error::bad(format!("A memory's category is one of: {}.", categories.join(", "))))
}

// ---------------------------------------------------------------- calls

/// How a call to a model or a tool ended.
pub struct CallEnd<'a> {
    pub status: &'a str,
    pub error: Option<String>,
    pub http_status: Option<u16>,
    pub usage: Option<&'a Usage>,
    pub cost: Option<f64>,
    pub response: Value,
}

impl CallEnd<'_> {
    pub fn aborted() -> Self {
        CallEnd {
            status: "aborted",
            error: None,
            http_status: None,
            usage: None,
            cost: None,
            response: Value::Null,
        }
    }
}

/// The log of every call, with its whole request and response. It holds what was said: an application that must not
/// keep that takes a store without one.
pub trait CallLog: Send + Sync {
    /// `kind`: llm or tool.
    fn started(&self, kind: &str, conversation: Option<i64>, call_id: Option<&str>, name: &str, request: &Value) -> Result<i64>;
    fn ended(&self, id: i64, end: CallEnd<'_>) -> Result<()>;
    /// Ends as aborted every call of a conversation that has not ended.
    fn abort(&self, conversation: i64) -> Result<()>;
}
