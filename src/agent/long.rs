//! What the model is sent of a conversation, and what is done with one that no longer fits it.

use super::{Agent, App, Channel, Settings, Turn, ended};
use crate::Result;
use crate::entry::{Body, Entry, Picture};
use crate::llm::{Message, Model, Request};
use std::collections::HashMap;

/// What to do with a conversation that no longer fits the model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Long {
    /// The model writes a summary, which stands in the place of everything before the last question.
    Summarize,
    /// The answers of old tool calls are left out (the model can ask again), then the oldest questions. For tools that
    /// only read, and for conversations with pictures.
    LeaveOut,
}

const LEFT_OUT: &str = "[left out to save space: call the tool again if you need this]";
const CUT_OFF: &str = "The call was cut off before it had a result.";
/// Below the smallest limit of a request among the providers: Google's 20 MB (Anthropic 32 MB, OpenAI 512 MB). Every
/// picture goes with every question.
const MAX_REQUEST_BYTES: usize = 18_000_000;
/// Below the smallest number of pictures a request may have (100).
const MAX_PICTURES: usize = 90;
/// The pictures one round of tools may bring; the newest are never left out, so they must leave room for the rest.
const MAX_NEW_PICTURE_BYTES: usize = 8_000_000;
const MAX_NEW_PICTURES: usize = 20;
/// What a picture costs at most, in tokens.
const PICTURE_TOKENS: u64 = 5_000;

/// Where a shortened conversation begins, and up to where the answers of tools are left out.
#[derive(Clone, Copy, PartialEq, Eq, Default)]
struct Cut {
    results_before: i64,
    from: i64,
}

fn cut_of(entries: &[Entry]) -> Cut {
    let last = entries.iter().rev().find_map(|e| match e.body {
        Body::Shortened { results_before, from } => Some(Cut { results_before, from }),
        _ => None,
    });
    last.unwrap_or_default()
}

/// The entries as the model sees them: from the last summary on, every call with its result. `cut_answers`: with the
/// beginnings of answers that were stopped or failed.
pub fn messages(entries: &[Entry], cut_answers: bool) -> Vec<Message> {
    messages_from(entries, cut_answers, cut_of(entries))
}

fn messages_from(entries: &[Entry], cut_answers: bool, cut: Cut) -> Vec<Message> {
    let mut out = Vec::new();
    let mut from = cut.from;
    for e in entries.iter().rev() {
        if let Body::Note { summary, up_to, .. } = &e.body {
            out.push(Message::User(format!("Summary of our conversation so far:\n{summary}")));
            from = from.max(*up_to + 1);
            break;
        }
    }
    let results: HashMap<&str, &Entry> = entries
        .iter()
        .filter_map(|e| match &e.body {
            Body::Tool { call_id, .. } => Some((call_id.as_str(), e)),
            _ => None,
        })
        .collect();
    for e in entries.iter().filter(|e| e.id >= from) {
        match &e.body {
            Body::User { text, sent, .. } => out.push(Message::User(sent.as_ref().unwrap_or(text).clone())),
            Body::Assistant { text, tool_calls, .. } if text.trim().is_empty() && tool_calls.is_empty() => {}
            Body::Assistant { stop_reason, .. } if !cut_answers && matches!(stop_reason.as_str(), "aborted" | "error" | "refusal") => {}
            Body::Assistant { text, tool_calls, raw, .. } => {
                out.push(Message::Assistant {
                    text: text.clone(),
                    calls: tool_calls.clone(),
                    raw: raw.clone(),
                });
                let mut pictures = Pictures::default();
                for c in tool_calls {
                    let (text, is_error, picture) = match results.get(c.id.as_str()).map(|e| (e.id, &e.body)) {
                        Some((id, Body::Tool { is_error, .. })) if id < cut.results_before => (LEFT_OUT.to_string(), *is_error, None),
                        Some((
                            _,
                            Body::Tool {
                                text, is_error, picture, ..
                            },
                        )) => {
                            let (text, picture) = pictures.take(text, picture.as_ref());
                            (text, *is_error, picture)
                        }
                        _ => (CUT_OFF.to_string(), true, None),
                    };
                    out.push(Message::Tool {
                        call_id: c.id.clone(),
                        name: c.name.clone(),
                        text,
                        is_error,
                        picture,
                    });
                }
            }
            Body::Tool { .. } | Body::Note { .. } | Body::Shortened { .. } | Body::Waiting { .. } | Body::Woken { .. } => {}
        }
    }
    out
}

/// Leaves out the pictures of one round that would make every later request too large, and says so to the model.
#[derive(Default)]
struct Pictures {
    bytes: usize,
    count: usize,
}

impl Pictures {
    fn take(&mut self, text: &str, picture: Option<&Picture>) -> (String, Option<Picture>) {
        let Some(p) = picture else {
            return (text.to_string(), None);
        };
        if self.count == MAX_NEW_PICTURES || self.bytes + p.data.len() > MAX_NEW_PICTURE_BYTES {
            let note = "[the picture is left out: too many at once; look at fewer at a time]";
            return (format!("{text}\n{note}"), None);
        }
        self.bytes += p.data.len();
        self.count += 1;
        (text.to_string(), Some(p.clone()))
    }
}

struct Size {
    tokens: u64,
    bytes: usize,
    pictures: usize,
}

/// On the safe side: three bytes of UTF-8 to a token (Greek has two bytes a letter).
fn size(messages: &[Message]) -> Size {
    let mut s = Size {
        tokens: 0,
        bytes: 0,
        pictures: 0,
    };
    for m in messages {
        let text = match m {
            Message::User(t) => t.len(),
            Message::Assistant { text, calls, raw } => match raw {
                Some(raw) => raw.content.to_string().len(),
                None => text.len() + calls.iter().map(|c| c.arguments.to_string().len() + c.name.len()).sum::<usize>(),
            },
            Message::Tool { text, picture, .. } => {
                if let Some(p) = picture {
                    s.pictures += 1;
                    s.bytes += p.data.len();
                }
                text.len()
            }
        };
        s.tokens += text as u64 / 3;
        // The names and brackets around it.
        s.bytes += text + 200;
    }
    s.tokens += s.pictures as u64 * PICTURE_TOKENS;
    s
}

/// About the tokens of a request's messages, on the safe side.
pub fn estimated_tokens(messages: &[Message]) -> u64 {
    size(messages).tokens
}

/// The tokens left for the answer, when they are fewer than the settings allow.
pub(super) fn room(messages: &[Message], model: &Model) -> Option<u64> {
    let left = model
        .settings
        .context_window
        .saturating_sub(estimated_tokens(messages) + 1024)
        .max(1024);
    (left < model.settings.max_output_tokens).then_some(left)
}

/// Where to cut so that the conversation fits with room to spare, so that it does not happen every time; none when it
/// fits as it is, or no cut helps.
fn shorten(entries: &[Entry], cut_answers: bool, model: &Model) -> Option<Cut> {
    let s = &model.settings;
    let limit = s.context_window.saturating_sub(s.max_output_tokens.min(s.context_window / 4));
    let old = cut_of(entries);
    let fits = |cut: Cut, part: u64| {
        let size = size(&messages_from(entries, cut_answers, cut));
        size.tokens <= limit * part / 5
            && size.pictures <= MAX_PICTURES * part as usize / 5
            && size.bytes <= MAX_REQUEST_BYTES * part as usize / 5
    };
    if fits(old, 5) {
        return None;
    }
    let mut cut = old;
    // The newest results stay: the model is about to use them. They belong to the last answer that has calls.
    let newest = entries
        .iter()
        .rev()
        .find(|e| matches!(&e.body, Body::Assistant { tool_calls, .. } if !tool_calls.is_empty()))
        .map_or(0, |e| e.id);
    for e in entries.iter().filter(|e| matches!(e.body, Body::Tool { .. }) && e.id < newest) {
        if fits(cut, 3) {
            break;
        }
        cut.results_before = cut.results_before.max(e.id + 1);
    }
    for e in entries.iter().filter(|e| matches!(e.body, Body::User { .. })) {
        if fits(cut, 3) {
            break;
        }
        cut.from = cut.from.max(e.id);
    }
    (cut != old).then_some(cut)
}

impl<A: App> Agent<A> {
    /// Makes room in a conversation that no longer fits the model. False when the run must end.
    pub(super) async fn make_room(&self, id: i64, settings: &Settings, model: &Model, channel: &Channel<A::Place>) -> Result<bool> {
        match settings.long {
            Long::LeaveOut => {
                if let Some(cut) = shorten(&self.store().entries(id)?, settings.cut_answers_count, model) {
                    let Cut { results_before, from } = cut;
                    self.store().append(id, Body::Shortened { results_before, from })?;
                }
                Ok(true)
            }
            Long::Summarize if self.too_long(id, model)? => {
                channel.change(|l| l.compacting = true);
                let done = self.compact(id, settings, model, channel).await;
                channel.change(|l| l.compacting = false);
                done
            }
            Long::Summarize => Ok(true),
        }
    }

    /// Whether the last request came near the model's window.
    fn too_long(&self, id: i64, model: &Model) -> Result<bool> {
        let entries = self.store().entries(id)?;
        let last = entries.iter().rev().find_map(|e| match &e.body {
            Body::Note { .. } => Some(0),
            Body::Assistant { usage: Some(u), .. } => Some(u.context()),
            _ => None,
        });
        let room = model
            .settings
            .context_window
            .saturating_sub(model.settings.max_output_tokens.min(model.settings.context_window / 4));
        Ok(last.unwrap_or(0) > room * 9 / 10)
    }

    /// Puts a summary in the place of everything before the user's last message. False when the run must end.
    async fn compact(&self, id: i64, settings: &Settings, model: &Model, channel: &Channel<A::Place>) -> Result<bool> {
        let store = self.store();
        let entries = store.entries(id)?;
        let cut_at = entries.iter().rposition(|e| matches!(e.body, Body::User { .. })).unwrap_or(0);
        let Some(up_to) = cut_at.checked_sub(1).map(|n| entries[n].id) else {
            return Ok(true); // one long answer: there is nothing before it to shorten
        };
        let mut older = messages(&entries[..cut_at], settings.cut_answers_count);
        if older.is_empty() {
            return Ok(true);
        }
        older.push(Message::User(
            "Summarize this conversation for yourself, so that you can go on without it: what the user wants and prefers, what was \
             asked and answered, the facts found with the ids of the passages they rest on, and what is still open. Write only the summary."
                .into(),
        ));
        let request = Request {
            system: "You summarize a conversation faithfully and briefly, in its own language.".into(),
            messages: older,
            tools: vec![],
            cache_key: format!("summary-{id}"),
            max_output: None,
        };
        let turn = self.turn(model, &request, id, channel).await;
        channel.change(|l| {
            l.partial_text.clear();
            l.partial_thinking.clear();
        });
        let body = match turn {
            Turn::Reply(r) if r.stop == "stop" && !r.text.trim().is_empty() => Body::Note {
                text: self.app().words().summarized.into(),
                summary: r.text,
                up_to,
            },
            Turn::Reply(r) => ended("error", Some(format!("the conversation could not be summarized ({})", r.stop))),
            Turn::Failed(e) => ended("error", Some(e)),
            Turn::Stopped => ended("aborted", None),
        };
        let done = matches!(body, Body::Note { .. });
        store.append(id, body)?;
        Ok(done)
    }
}
