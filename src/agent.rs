//! The agent: a loop of model and tools over a conversation that is kept entry by entry. Whoever shows a conversation
//! reads its entries from the store and what is under way from `Live`; `changed` says when to look again, so nothing is
//! lost when it looks late.

mod long;

use crate::entry::{Body, Entry, ToolCall};
use crate::llm::{Delta, Failure, Message, Model, Reply, Request};
use crate::store::{CallEnd, CallLog, Conversation, Store};
use crate::tools::{Cx, Output, Tool};
use crate::{Error, Result, cut, now_ms};
use futures_util::FutureExt as _;
pub use long::{Long, estimated_tokens, messages};
use serde::Serialize;
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet};
use std::panic::AssertUnwindSafe;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, RwLock};
use std::time::Duration;
use tokio::sync::watch;

/// The longest wait a provider may ask for before another try.
const LONGEST_WAIT: Duration = Duration::from_secs(60);

/// What an application gives its agent.
pub trait App: Send + Sync + Sized + 'static {
    /// What comes with a question: where the user is, what they look at. `()` when nothing does.
    type Place: Clone + Send + Sync + 'static;

    /// The instructions of a conversation. The memories are added behind them.
    fn instructions(&self, conversation: &Conversation, place: Option<&Self::Place>) -> String;

    /// Whether a conversation is given a tool now.
    fn offers(&self, _tool: &str, _conversation: &Conversation) -> bool {
        true
    }

    /// What the agent itself says to the user.
    fn words(&self) -> Words {
        Words::ENGLISH
    }
}

#[derive(Clone, Debug)]
pub struct Words {
    /// The title of a conversation until its first question gives it one.
    pub new_title: &'static str,
    pub empty_question: &'static str,
    /// The answer before has not ended.
    pub busy: &'static str,
    pub nothing_to_resume: &'static str,
    /// Older messages were summarized.
    pub summarized: &'static str,
}

impl Words {
    pub const ENGLISH: Self = Self {
        new_title: "New conversation",
        empty_question: "The question is empty.",
        busy: "The previous answer has not ended.",
        nothing_to_resume: "There is nothing to go on with.",
        summarized: "Older messages were summarized, so that the conversation fits the model.",
    };
}

/// What a run works with. A change holds from the next request to the model.
pub struct Settings {
    /// The model, or why there is none.
    pub model: std::result::Result<Arc<Model>, String>,
    pub max_turns: u32,
    /// Characters of memories in the instructions.
    pub memory_chars: usize,
    /// Characters of a tool's answer (`Cx::clip`).
    pub result_chars: usize,
    /// Tools that are switched off.
    pub disabled: HashSet<String>,
    /// What to do with a conversation that no longer fits the model.
    pub long: Long,
    /// A question asked during an answer waits for it, and is taken up after what the model does now. Otherwise it is
    /// refused.
    pub questions_wait: bool,
    /// The beginning of an answer that was stopped or failed is told to the model later.
    pub cut_answers_count: bool,
    /// Names the conversations of this application to the provider's cache.
    pub cache_prefix: String,
}

/// A question, with what the application adds to it.
pub struct Question<P> {
    pub text: String,
    /// What the model is sent in the place of `text`.
    pub sent: Option<String>,
    /// The application's own name for it: the same question is not taken twice.
    pub key: Option<String>,
    pub place: Option<P>,
}

impl<P> Question<P> {
    pub fn new(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            sent: None,
            key: None,
            place: None,
        }
    }
}

#[derive(Clone, Default, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct LiveTool {
    pub call_id: String,
    pub name: String,
    pub status: String,
}

/// What is under way in a conversation.
#[derive(Clone, Default, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Live {
    pub busy: bool,
    pub partial_text: String,
    pub partial_thinking: String,
    pub tools: Vec<LiveTool>,
    /// Why a request is being tried again.
    pub retry: Option<Value>,
    pub compacting: bool,
}

struct Channel<P> {
    live: Mutex<Live>,
    /// Asked during the answer under way.
    waiting: Mutex<Vec<Question<P>>>,
    version: watch::Sender<u64>,
    cancel: watch::Sender<bool>,
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

impl<P> Channel<P> {
    fn change(&self, f: impl FnOnce(&mut Live)) {
        f(&mut lock(&self.live));
        self.tell();
    }

    /// Writes an entry down and takes it out of what is under way, in one step for who looks.
    fn keep(&self, store: &dyn Store, id: i64, body: Body, f: impl FnOnce(&mut Live)) -> Result<()> {
        let mut live = lock(&self.live);
        store.append(id, body)?;
        f(&mut live);
        drop(live);
        self.tell();
        Ok(())
    }

    fn tell(&self) {
        self.version.send_modify(|v| *v += 1);
    }
}

/// What the loop, the tools and the interfaces share.
pub struct Shared<A: App> {
    pub store: Arc<dyn Store>,
    pub app: A,
    settings: RwLock<Arc<Settings>>,
}

impl<A: App> Shared<A> {
    pub fn settings(&self) -> Arc<Settings> {
        self.settings.read().unwrap_or_else(PoisonError::into_inner).clone()
    }
}

pub struct Agent<A: App> {
    pub shared: Arc<Shared<A>>,
    pub tools: Vec<Tool<A>>,
    channels: Mutex<HashMap<i64, Arc<Channel<A::Place>>>>,
    runtime: tokio::runtime::Handle,
}

/// How a request to the model ended for the run.
enum Turn {
    Reply(Box<Reply>),
    Failed(String),
    Stopped,
}

impl<A: App> Agent<A> {
    pub fn new(store: Arc<dyn Store>, app: A, settings: Settings, tools: Vec<Tool<A>>, runtime: tokio::runtime::Handle) -> Arc<Self> {
        Arc::new(Self {
            shared: Arc::new(Shared {
                store,
                app,
                settings: RwLock::new(Arc::new(settings)),
            }),
            tools,
            channels: Mutex::default(),
            runtime,
        })
    }

    pub fn store(&self) -> &dyn Store {
        &*self.shared.store
    }

    pub fn app(&self) -> &A {
        &self.shared.app
    }

    pub fn configure(&self, settings: Settings) {
        *self.shared.settings.write().unwrap_or_else(PoisonError::into_inner) = Arc::new(settings);
    }

    fn channel(&self, id: i64) -> Arc<Channel<A::Place>> {
        lock(&self.channels)
            .entry(id)
            .or_insert_with(|| {
                Arc::new(Channel {
                    live: Mutex::default(),
                    waiting: Mutex::default(),
                    version: watch::channel(0).0,
                    cancel: watch::channel(false).0,
                })
            })
            .clone()
    }

    pub fn live(&self, id: i64) -> Live {
        lock(&self.channel(id).live).clone()
    }

    /// The entries behind `after` and what is under way, as they were at one moment: a text is in one of the two, never
    /// in both and never in none.
    pub fn look(&self, id: i64, after: i64) -> Result<(Vec<Entry>, Live)> {
        let channel = self.channel(id);
        let live = lock(&channel.live);
        Ok((self.store().entries_after(id, after)?, live.clone()))
    }

    /// Tells of every change in a conversation from now on.
    pub fn changed(&self, id: i64) -> watch::Receiver<u64> {
        self.channel(id).version.subscribe()
    }

    /// Adds a question and starts its answer, or lets it wait for the one under way.
    pub fn ask(self: &Arc<Self>, id: i64, question: Question<A::Place>) -> Result<()> {
        let mut question = question;
        question.text = question.text.trim().to_string();
        if question.text.is_empty() {
            return Err(Error::bad(self.app().words().empty_question));
        }
        self.store().conversation(id)?;
        if let Some(key) = &question.key {
            let known = |b: &Body| matches!(b, Body::User { key: Some(k), .. } if k == key);
            let waits = lock(&self.channel(id).waiting).iter().any(|q| q.key.as_ref() == Some(key));
            if waits || self.store().entries(id)?.iter().any(|e| known(&e.body)) {
                return Ok(());
            }
        }
        self.start(id, Some(question), None)
    }

    /// Goes on with a conversation whose last answer was cut off.
    pub fn resume(self: &Arc<Self>, id: i64, place: Option<A::Place>) -> Result<()> {
        let answered = |b: &Body| matches!(b, Body::Assistant { stop_reason, .. } if stop_reason == "stop");
        if self.store().entries(id)?.last().is_none_or(|e| answered(&e.body)) {
            return Err(Error::bad(self.app().words().nothing_to_resume));
        }
        self.start(id, None, place)
    }

    /// Goes on with every conversation the last process left in the middle of an answer.
    pub fn resume_all(self: &Arc<Self>) -> Result<()> {
        for c in self.store().conversations(None)?.into_iter().filter(|c| c.running) {
            if self.resume(c.id, None).is_err() {
                self.store().set_running(c.id, false)?;
            }
        }
        Ok(())
    }

    /// Writes a question down and gives where the user was.
    fn take(&self, id: i64, q: Question<A::Place>) -> Result<Option<A::Place>> {
        let store = self.store();
        let conversation = store.conversation(id)?;
        if conversation.title == self.app().words().new_title {
            let words = q.text.split_whitespace().collect::<Vec<_>>().join(" ");
            store.rename(id, cut(&words, 70).0)?;
        }
        store.append(
            id,
            Body::User {
                text: q.text,
                sent: q.sent,
                key: q.key,
            },
        )?;
        store.touch(id)?;
        Ok(q.place)
    }

    /// Writes down the questions that waited. The place of the last one, when there was any.
    fn take_waiting(&self, id: i64, channel: &Channel<A::Place>) -> Result<Option<Option<A::Place>>> {
        let mut last = None;
        for q in std::mem::take(&mut *lock(&channel.waiting)) {
            last = Some(self.take(id, q)?);
        }
        Ok(last)
    }

    fn start(self: &Arc<Self>, id: i64, question: Option<Question<A::Place>>, place: Option<A::Place>) -> Result<()> {
        let settings = self.shared.settings();
        if let Err(why) = &settings.model {
            return Err(Error::config(why.clone()));
        }
        let channel = self.channel(id);
        let place = {
            let mut live = lock(&channel.live);
            if live.busy {
                return match question {
                    Some(q) if settings.questions_wait => {
                        lock(&channel.waiting).push(q);
                        Ok(())
                    }
                    _ => Err(Error::bad(self.app().words().busy)),
                };
            }
            let place = match question {
                Some(q) => self.take(id, q)?,
                None => place,
            };
            self.store().set_running(id, true)?;
            *live = Live {
                busy: true,
                ..Live::default()
            };
            place
        };
        channel.cancel.send_replace(false);
        channel.tell();
        let agent = self.clone();
        self.runtime.spawn(async move {
            let mut place = place;
            loop {
                // A panic in the run ends it instead of leaving it busy for ever.
                let work = AssertUnwindSafe(agent.run(id, place.take(), &channel)).catch_unwind().await;
                let failure = match work {
                    Ok(Ok(())) => None,
                    Ok(Err(e)) => Some(e.to_string()),
                    Err(_) => Some("the run ended unexpectedly".to_string()),
                };
                // The conversation may have been deleted meanwhile; then there is nothing to write to.
                let failed = failure.is_some();
                if let Some(error) = failure {
                    let _ = agent.store().append(id, ended("error", Some(error)));
                }
                // Under the lock that a new question needs: none is lost between the last look and the end.
                let mut live = lock(&channel.live);
                let waited = agent.take_waiting(id, &channel).ok().flatten();
                let ended_well = !failed && !*channel.cancel.borrow() && agent.ended_well(id);
                if let Some(next) = waited.filter(|_| ended_well) {
                    place = next;
                    *live = Live {
                        busy: true,
                        ..Live::default()
                    };
                    drop(live);
                    channel.tell();
                    continue;
                }
                let _ = agent.store().set_running(id, false);
                *live = Live::default();
                drop(live);
                channel.tell();
                return;
            }
        });
        Ok(())
    }

    /// Whether the last answer ended by itself: after one that failed or was stopped, what waited is written down and
    /// not answered.
    fn ended_well(&self, id: i64) -> bool {
        let last = |entries: Vec<Entry>| {
            entries.into_iter().rev().find_map(|e| match e.body {
                Body::Assistant { stop_reason, .. } => Some(!matches!(stop_reason.as_str(), "error" | "aborted" | "refusal" | "turnLimit")),
                _ => None,
            })
        };
        self.store().entries(id).ok().and_then(last).unwrap_or(false)
    }

    /// Stops the answer under way and waits until it has stopped.
    pub async fn stop(&self, id: i64) {
        let channel = self.channel(id);
        let mut version = channel.version.subscribe();
        channel.cancel.send_replace(true);
        while lock(&channel.live).busy {
            if version.changed().await.is_err() {
                return;
            }
        }
    }

    pub async fn delete(&self, id: i64) -> Result<()> {
        self.store().conversation(id)?;
        self.stop(id).await;
        self.store().delete(id)?;
        lock(&self.channels).remove(&id);
        Ok(())
    }

    /// One short request with the settings in force, to see that they work.
    pub async fn test(&self) -> std::result::Result<(String, i64), String> {
        let model = self.shared.settings().model.clone()?;
        let request = Request {
            system: "Answer with one word.".into(),
            messages: vec![Message::User("Reply with the single word: ok".into())],
            tools: vec![],
            cache_key: "test".into(),
            max_output: None,
        };
        let start = now_ms();
        let reply = self.call(&model, &request, None, &mut |_| {}).await.map_err(|f| f.message)?;
        Ok((reply.text, now_ms() - start))
    }

    // ---------------------------------------------------------------- the loop

    async fn run(&self, id: i64, place: Option<A::Place>, channel: &Channel<A::Place>) -> Result<()> {
        let store = self.store();
        let mut place = place;
        for turn in 0.. {
            let conversation = store.conversation(id)?;
            let settings = self.shared.settings();
            let model = settings.model.clone().map_err(Error::config)?;
            if turn >= settings.max_turns {
                store.append(id, ended("turnLimit", None))?;
                return Ok(());
            }
            let system = self.system(&settings, &conversation, place.as_ref())?;
            if !self.make_room(id, &settings, &model, channel).await? {
                return Ok(());
            }
            let tools = self.offered(&settings, &conversation);
            let messages = messages(&store.entries(id)?, settings.cut_answers_count);
            let request = Request {
                system,
                max_output: long::room(&messages, &model),
                messages,
                tools: tools.iter().map(|t| t.spec()).collect(),
                cache_key: format!("{}-{}-{id}", settings.cache_prefix, conversation.created_at),
            };
            let start = now_ms();
            let body = match self.turn(&model, &request, id, channel).await {
                Turn::Reply(r) => Body::Assistant {
                    // A turn cut at the length limit may hold half a call: none of its calls is run.
                    tool_calls: if r.stop == "toolUse" { r.calls } else { vec![] },
                    raw: if r.stop == "toolUse" || r.stop == "stop" { r.raw } else { None },
                    text: r.text,
                    thinking: r.thinking,
                    model: model.name(),
                    usage: Some(r.usage),
                    stop_reason: r.stop,
                    error: r.why,
                    duration_ms: Some(now_ms() - start),
                },
                Turn::Failed(error) => partial(channel, &model, "error", Some(error)),
                Turn::Stopped => partial(channel, &model, "aborted", None),
            };
            let calls = match &body {
                Body::Assistant { tool_calls, .. } => tool_calls.clone(),
                _ => vec![],
            };
            channel.keep(store, id, body, |l| {
                l.partial_text.clear();
                l.partial_thinking.clear();
                l.retry = None;
                l.tools = calls
                    .iter()
                    .map(|c| LiveTool {
                        call_id: c.id.clone(),
                        name: c.name.clone(),
                        status: "running".into(),
                    })
                    .collect();
            })?;
            if calls.is_empty() {
                return Ok(());
            }
            let cx = Cx {
                agent: self.shared.clone(),
                conversation,
                place: place.clone(),
            };
            let offered: HashSet<&str> = tools.iter().map(|t| t.name).collect();
            let all = futures_util::future::join_all(calls.iter().map(|c| self.tool(c, &offered, cx.clone(), id)));
            let mut cancel = channel.cancel.subscribe();
            tokio::select! {
                results = all => {
                    results.into_iter().collect::<Result<Vec<()>>>()?;
                }
                _ = cancel.wait_for(|c| *c) => {
                    if let Some(log) = store.call_log() {
                        log.abort(id)?;
                    }
                    store.append(id, ended("aborted", None))?;
                    return Ok(());
                }
            }
            // Asked meanwhile: the model sees it with the answers of its tools.
            if let Some(next) = self.take_waiting(id, channel)? {
                place = next.or(place);
            }
        }
        Ok(())
    }

    fn system(&self, settings: &Settings, c: &Conversation, place: Option<&A::Place>) -> Result<String> {
        let mut system = self.app().instructions(c, place);
        let Some(memories) = self.store().memories() else {
            return Ok(system);
        };
        let (used, left) = memories.that_fit(settings.memory_chars)?;
        if !used.is_empty() || left > 0 {
            system.push_str("\n\n<memories>\nWhat you remember from earlier conversations (id, kind, text):\n");
            for m in used {
                system.push_str(&format!("{} [{}] {}\n", m.id, m.category, m.text));
            }
            if left > 0 {
                system.push_str(&format!("{left} more did not fit: memory_list shows them.\n"));
            }
            system.push_str("</memories>");
        }
        Ok(system)
    }

    /// The tools a conversation is given now.
    fn offered(&self, settings: &Settings, c: &Conversation) -> Vec<&Tool<A>> {
        self.tools
            .iter()
            .filter(|t| !settings.disabled.contains(t.name) && self.app().offers(t.name, c))
            .collect()
    }

    /// A request with its retries, its partial answer shown as it comes, cut off when the user stops it.
    async fn turn(&self, model: &Model, request: &Request, id: i64, channel: &Channel<A::Place>) -> Turn {
        let mut cancel = channel.cancel.subscribe();
        let work = async {
            let mut attempt = 0;
            loop {
                let mut on = |d: Delta| {
                    channel.change(|l| match d {
                        Delta::Text(t) => l.partial_text.push_str(&t),
                        Delta::Thinking(t) => l.partial_thinking.push_str(&t),
                        Delta::Tool(name) => l.tools.push(LiveTool {
                            call_id: String::new(),
                            name,
                            status: "writing".into(),
                        }),
                    });
                };
                match self.call(model, request, Some(id), &mut on).await {
                    Ok(reply) => return Turn::Reply(Box::new(reply)),
                    Err(Failure {
                        message,
                        retry: Some(wait),
                        ..
                    }) if attempt < model.settings.max_retries && wait.is_none_or(|w| w <= LONGEST_WAIT) => {
                        attempt += 1;
                        let wait = wait.unwrap_or(Duration::from_secs(1 << attempt.min(5)));
                        channel.change(|l| {
                            *l = Live {
                                busy: true,
                                retry: Some(json!({"error": message, "attempt": attempt})),
                                ..Live::default()
                            }
                        });
                        tokio::time::sleep(wait).await;
                        channel.change(|l| l.retry = None);
                    }
                    Err(f) => return Turn::Failed(f.message),
                }
            }
        };
        tokio::select! {
            turn = work => turn,
            _ = cancel.wait_for(|c| *c) => Turn::Stopped,
        }
    }

    /// One request to the model, written to the call log whatever becomes of it.
    async fn call(
        &self,
        model: &Model,
        request: &Request,
        conversation: Option<i64>,
        on: crate::llm::OnDelta<'_>,
    ) -> std::result::Result<Reply, Failure> {
        let prepared = model.prepare(request);
        let Some(log) = self.store().call_log() else {
            return model.send(&prepared, on).await;
        };
        let row = log.started("llm", conversation, None, &model.name(), &prepared.body).ok();
        // When the run is stopped this future is dropped where it stands, and the row must still be ended.
        let mut guard = Ending { log, row };
        let result = model.send(&prepared, on).await;
        if let Some(row) = guard.row.take() {
            let end = match &result {
                Ok(r) => CallEnd {
                    status: if r.stop == "refusal" { "error" } else { "ok" },
                    error: (r.stop == "refusal").then(|| "refusal".into()),
                    http_status: Some(r.http_status),
                    usage: Some(&r.usage),
                    cost: model.cost(&r.usage),
                    response: json!({
                        "stop": r.stop, "text": r.text, "thinking": r.thinking, "toolCalls": r.calls, "usage": r.usage,
                        "content": r.raw.as_ref().map(|x| &x.content),
                    }),
                },
                Err(f) => CallEnd {
                    status: "error",
                    error: Some(f.message.clone()),
                    http_status: f.http_status,
                    usage: None,
                    cost: None,
                    response: json!({"error": f.message}),
                },
            };
            // A log that cannot be written does not cost the user the answer.
            let _ = log.ended(row, end);
        }
        result
    }

    async fn tool(&self, c: &ToolCall, offered: &HashSet<&str>, cx: Cx<A>, id: i64) -> Result<()> {
        let store = self.store();
        let channel = self.channel(id);
        let log = store.call_log();
        let row = log
            .map(|l| l.started("tool", Some(id), Some(&c.id), &c.name, &c.arguments))
            .transpose()?;
        let start = now_ms();
        let result = match self.tools.iter().find(|t| t.name == c.name) {
            Some(t) if offered.contains(t.name) => {
                // One tool that fails unexpectedly is an answer to the model, not the end of the run.
                AssertUnwindSafe(t.run(&c.arguments, cx))
                    .catch_unwind()
                    .await
                    .unwrap_or_else(|_| Err(Error::other("the tool had an internal error")))
            }
            Some(t) => Err(Error::bad(format!("The tool {} is switched off in the settings.", t.name))),
            None => Err(Error::bad(format!("There is no tool {}.", c.name))),
        };
        let out = result.unwrap_or_else(|e| Output {
            text: e.to_string(),
            details: Value::Null,
            is_error: true,
            picture: None,
        });
        if let (Some(log), Some(row)) = (log, row) {
            log.ended(
                row,
                CallEnd {
                    status: if out.is_error { "error" } else { "ok" },
                    error: out.is_error.then(|| cut(&out.text, 500).0.to_string()),
                    http_status: None,
                    usage: None,
                    cost: None,
                    response: json!({"output": out.text, "details": out.details, "isError": out.is_error}),
                },
            )?;
        }
        let body = Body::Tool {
            call_id: c.id.clone(),
            name: c.name.clone(),
            is_error: out.is_error,
            text: out.text,
            details: out.details,
            duration_ms: Some(now_ms() - start),
            picture: out.picture,
        };
        channel.keep(store, id, body, |l| l.tools.retain(|t| t.call_id != c.id))
    }
}

/// Ends a call's row when its request is dropped half-way.
struct Ending<'a> {
    log: &'a dyn CallLog,
    row: Option<i64>,
}

impl Drop for Ending<'_> {
    fn drop(&mut self) {
        if let Some(row) = self.row {
            let _ = self.log.ended(row, CallEnd::aborted());
        }
    }
}

/// An answer that ended without text.
fn ended(stop: &str, error: Option<String>) -> Body {
    Body::Assistant {
        text: String::new(),
        thinking: String::new(),
        tool_calls: vec![],
        model: String::new(),
        usage: None,
        stop_reason: stop.into(),
        error,
        duration_ms: None,
        raw: None,
    }
}

/// The answer as far as it had come.
fn partial<P>(channel: &Channel<P>, model: &Model, stop: &str, error: Option<String>) -> Body {
    let live = lock(&channel.live);
    Body::Assistant {
        text: live.partial_text.clone(),
        thinking: live.partial_thinking.clone(),
        tool_calls: vec![],
        model: model.name(),
        usage: None,
        stop_reason: stop.into(),
        error,
        duration_ms: None,
        raw: None,
    }
}
