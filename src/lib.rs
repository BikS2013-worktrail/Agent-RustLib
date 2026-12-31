//! The core of an agent, shared by the applications that carry one.
//!
//! - `llm`: one streamed turn of a model with tools, over eight providers and Vertex AI. `catalog`: the models that are known, with
//!   what each is sent.
//! - `agent`: the loop of model and tools over a conversation, with retries, stopping, resuming and long conversations.
//! - `tools`: a tool, its arguments and its answer.
//! - `store`: what an agent keeps. Two are made: `store::SqliteStore` and `store::JsonlStore`.
//!
//! Nothing here knows an application: its instructions, tools, texts and settings are given by it (`agent::App`).

pub mod agent;
pub mod catalog;
pub mod entry;
pub mod llm;
pub mod store;
pub mod tools;

use std::fmt;

/// What went wrong, by who can do something about it.
#[derive(Debug, Clone)]
pub enum Error {
    /// A setting is missing or wrong; every problem found is listed.
    Config(Vec<String>),
    NotFound(String),
    /// The request itself is wrong.
    Bad(String),
    Other(String),
}

pub type Result<T> = std::result::Result<T, Error>;

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Config(problems) => f.write_str(&problems.join("\n")),
            Error::NotFound(m) | Error::Bad(m) | Error::Other(m) => f.write_str(m),
        }
    }
}

impl std::error::Error for Error {}

impl Error {
    pub fn config(m: impl Into<String>) -> Self {
        Error::Config(vec![m.into()])
    }
    pub fn bad(m: impl Into<String>) -> Self {
        Error::Bad(m.into())
    }
    pub fn other(m: impl fmt::Display) -> Self {
        Error::Other(m.to_string())
    }
}

/// Milliseconds since 1970.
pub fn now_ms() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| i64::try_from(d.as_millis()).unwrap_or(i64::MAX))
        .unwrap_or(0)
}

/// The first `max` characters of `s`, and whether anything was left out.
pub fn cut(s: &str, max: usize) -> (&str, bool) {
    match s.char_indices().nth(max) {
        Some((at, _)) => (&s[..at], true),
        None => (s, false),
    }
}
