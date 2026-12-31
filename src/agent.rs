//! The agent: a loop of model and tools over a conversation that is kept entry by entry. Whoever shows a conversation
//! reads its entries from the store and what is under way from `Live`; `changed` says when to look again, so nothing is
//! lost when it looks late.

mod long;

use crate::entry::{Body, Entry, ToolCall, Wake};
use crate::llm::{Delta, Failure, Message, Model, Reply, Request, ToolSpec};
use crate::store::{CallEnd, CallLog, Conversation, Store};
use crate::tools::{Call, Cx, Output, Step, Tool, Woken};
use crate::{Error, Result, cut, now_ms};
use futures_util::FutureExt as _;
pub use long::{Long, estimated_tokens, messages};
use serde::Serialize;
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet};
use std::panic::AssertUnwindSafe;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, RwLock, Weak};
use std::time::Duration;
use tokio::sync::watch;

/// The longest wait a provider may ask for before another try.
const LONGEST_WAIT: Duration = Duration::from_secs(60);
/// How often a call that waits for a time looks at the clock: the machine may have slept meanwhile, and a sleep of the
/// program does not count the time the machine was asleep.
const CLOCK_LOOK: Duration = Duration::from_secs(20);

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

    /// The same by the tool's category too, for an application that has two tools of one name for two kinds of
    /// conversation.
    fn gives(&self, _category: &str, tool: &str, conversation: &Conversation) -> bool {
        self.offers(tool, conversation)
    }

    /// The model a conversation runs on, when it is not the one of the settings: an application whose conversations
    /// differ in it.
    fn model(&self, _conversation: &Conversation) -> Option<Arc<Model>> {
        None
    }

    /// The calls of an answer run one after the other, in the model's order, and those after a call that waits begin
    /// when it has its result: for tools that change one shared thing. Otherwise they run together.
    fn in_turn(&self) -> bool {
        false
    }

    /// The description the model is given of a tool, when it is not the tool's own.
    fn describes(&self, _tool: &str) -> Option<String> {
        None
    }

    /// What asks the model for the summary of a conversation (`Long::Summarize`).
    fn summary(&self) -> Summary {
        Summary::default()
    }

    /// What the agent itself says to the user.
    fn words(&self) -> Words {
        Words::ENGLISH
    }
}

/// What the model is told when it is to write a summary.
#[derive(Clone, Debug)]
pub struct Summary {
    pub system: String,
    /// Asked behind the conversation.
    pub request: String,
}

impl Summary {
    pub const SYSTEM: &str = "You summarize a conversation faithfully and briefly, in its own language.";
    pub const REQUEST: &str = "Summarize this conversation for yourself, so that you can go on without it: what the user wants and \
         prefers, what was asked and answered, the facts found with the ids of the passages they rest on, and what is still open. \
         Write only the summary.";
}

impl Default for Summary {
    fn default() -> Self {
        Self {
            system: Self::SYSTEM.into(),
            request: Self::REQUEST.into(),
        }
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

/// A call that waits (`tools::Wait`).
#[derive(Clone, Debug, Serialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct LiveWait {
    /// The entry that says it waits: one number for the wait, the same after a restart.
    pub id: i64,
    pub call_id: String,
    pub name: String,
    pub memo: Value,
    pub since: i64,
    pub until: Option<i64>,
    pub yields: bool,
}

/// What is under way in a conversation.
#[derive(Clone, Default, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Live {
    /// The model or a tool works now. A conversation whose calls only wait is not busy.
    pub busy: bool,
    /// The calls that wait. They are kept in the store: they are here again after the program was opened again.
    pub waits: Vec<LiveWait>,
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
    /// The waits that ended and whose tools are still to be asked again. Taken with `live` held.
    wakes: Mutex<Vec<(LiveWait, Wake)>>,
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
    fn keep(&self, store: &dyn Store, id: i64, body: Body, f: impl FnOnce(&mut Live, &Entry)) -> Result<()> {
        let mut live = lock(&self.live);
        let entry = store.append(id, body)?;
        f(&mut live, &entry);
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
    /// The tools it was made with.
    pub tools: Vec<Tool<A>>,
    /// Those that change while it runs (`replace_tools`).
    more: RwLock<Arc<Vec<Tool<A>>>>,
    channels: Mutex<HashMap<i64, Arc<Channel<A::Place>>>>,
    runtime: tokio::runtime::Handle,
}

/// How a run ended.
enum RunEnd {
    Done,
    /// Its calls wait: the conversation is neither busy nor over.
    Parked,
}

/// What became of the calls that waited.
enum Settled {
    /// All have their results: the model is asked again.
    Go,
    Parked,
    Stopped,
}

/// The calls of the last answer that still wait, as the entries say.
fn open_waits(entries: &[Entry]) -> Vec<LiveWait> {
    let Some(last) = entries.iter().rposition(|e| matches!(e.body, Body::Assistant { .. })) else {
        return vec![];
    };
    let mut waits: Vec<LiveWait> = Vec::new();
    for e in &entries[last + 1..] {
        match &e.body {
            Body::Waiting {
                call_id,
                name,
                memo,
                until,
                yields,
            } => {
                waits.retain(|w| &w.call_id != call_id);
                waits.push(LiveWait {
                    id: e.id,
                    call_id: call_id.clone(),
                    name: name.clone(),
                    memo: memo.clone(),
                    since: e.at,
                    until: *until,
                    yields: *yields,
                });
            }
            // Woken without a result: the program ended while the tool worked. It is not asked a second time.
            Body::Tool { call_id, .. } | Body::Woken { call_id, .. } => waits.retain(|w| &w.call_id != call_id),
            _ => {}
        }
    }
    waits
}

/// The calls of the last answer that have not begun: no result, no wait, and none that ended (a call that was woken
/// and has no result was cut off, and is not run a second time).
fn not_begun(entries: &[Entry]) -> Vec<ToolCall> {
    let Some(last) = entries.iter().rposition(|e| matches!(e.body, Body::Assistant { .. })) else {
        return vec![];
    };
    let Body::Assistant { tool_calls, .. } = &entries[last].body else {
        return vec![];
    };
    let begun: HashSet<&str> = entries[last + 1..]
        .iter()
        .filter_map(|e| match &e.body {
            Body::Tool { call_id, .. } | Body::Waiting { call_id, .. } | Body::Woken { call_id, .. } => Some(call_id.as_str()),
            _ => None,
        })
        .collect();
    tool_calls.iter().filter(|c| !begun.contains(c.id.as_str())).cloned().collect()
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
            more: RwLock::default(),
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

    /// Puts these tools in the place of those given the last time, beside the tools it was made with. It holds from the
    /// next request to the model; a call under way ends with the tool it began with.
    pub fn replace_tools(&self, tools: Vec<Tool<A>>) {
        *self.more.write().unwrap_or_else(PoisonError::into_inner) = Arc::new(tools);
    }

    /// The tools that change, as they are now.
    pub fn more_tools(&self) -> Arc<Vec<Tool<A>>> {
        self.more.read().unwrap_or_else(PoisonError::into_inner).clone()
    }

    pub fn configure(&self, settings: Settings) {
        *self.shared.settings.write().unwrap_or_else(PoisonError::into_inner) = Arc::new(settings);
    }

    fn channel(&self, id: i64) -> Arc<Channel<A::Place>> {
        let mut channels = lock(&self.channels);
        if let Some(channel) = channels.get(&id) {
            return channel.clone();
        }
        // What waited when the program ended waits again. Only a conversation left under way can have any.
        let left = |c: Conversation| c.running.then(|| self.store().entries(id).ok()).flatten();
        let waits = self.store().conversation(id).ok().and_then(left).map(|e| open_waits(&e));
        let channel = Arc::new(Channel {
            live: Mutex::new(Live {
                waits: waits.unwrap_or_default(),
                ..Live::default()
            }),
            waiting: Mutex::default(),
            wakes: Mutex::default(),
            version: watch::channel(0).0,
            cancel: watch::channel(false).0,
        });
        channels.insert(id, channel.clone());
        channel
    }

    /// Every call that waits, with its conversation.
    pub fn waiting(&self) -> Result<Vec<(i64, LiveWait)>> {
        let mut all = Vec::new();
        for c in self.store().conversations(None)?.into_iter().filter(|c| c.running) {
            all.extend(lock(&self.channel(c.id).live).waits.iter().map(|w| (c.id, w.clone())));
        }
        Ok(all)
    }

    /// Ends the wait of a call: its tool is asked again with `by`, and when no call of the answer waits any more the
    /// model is asked again. What woke it is written down first.
    pub fn wake(self: &Arc<Self>, id: i64, call_id: &str, by: Wake) -> Result<()> {
        self.wake_from(id, call_id, by, None)
    }

    /// `since`: only the wait that began then.
    fn wake_from(self: &Arc<Self>, id: i64, call_id: &str, by: Wake, since: Option<i64>) -> Result<()> {
        let channel = self.channel(id);
        let mut live = lock(&channel.live);
        let is = |w: &&LiveWait| w.call_id == call_id && since.is_none_or(|s| s == w.since);
        let Some(wait) = live.waits.iter().find(is).cloned() else {
            return Err(Error::NotFound(format!("No call {call_id} waits in conversation {id}.")));
        };
        self.note_wake(id, &channel, &mut live, wait, by)?;
        let idle = !live.busy;
        live.busy = true;
        drop(live);
        channel.tell();
        if idle {
            channel.cancel.send_replace(false);
            self.spawn(id, channel, None, true);
        }
        Ok(())
    }

    /// Writes down what ended a wait and leaves it for the run to take up. With `live` held.
    fn note_wake(&self, id: i64, channel: &Channel<A::Place>, live: &mut Live, wait: LiveWait, by: Wake) -> Result<()> {
        let call_id = wait.call_id.clone();
        self.store().append(id, Body::Woken { call_id, by: by.clone() })?;
        live.waits.retain(|w| w.call_id != wait.call_id);
        lock(&channel.wakes).push((wait, by));
        Ok(())
    }

    /// Ends a wait when its time has run out.
    fn watch(self: &Arc<Self>, id: i64, wait: &LiveWait) {
        let Some(until) = wait.until else { return };
        let (agent, call_id, since): (Weak<Self>, _, _) = (Arc::downgrade(self), wait.call_id.clone(), wait.since);
        self.runtime.spawn(async move {
            loop {
                let left = until - now_ms();
                if left <= 0 {
                    break;
                }
                tokio::time::sleep(CLOCK_LOOK.min(Duration::from_millis(left.unsigned_abs()))).await;
                let Some(agent) = agent.upgrade() else { return };
                let waits = |w: &LiveWait| w.call_id == call_id && w.since == since;
                if !lock(&agent.channel(id).live).waits.iter().any(waits) {
                    return;
                }
            }
            if let Some(agent) = agent.upgrade() {
                let _ = agent.wake_from(id, &call_id, Wake::Expired, Some(since));
            }
        });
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

    /// Goes on with every conversation the last process left in the middle of an answer. Those whose calls wait go on
    /// waiting. An application calls it once, when it starts.
    pub fn resume_all(self: &Arc<Self>) -> Result<()> {
        for c in self.store().conversations(None)?.into_iter().filter(|c| c.running) {
            let waits = lock(&self.channel(c.id).live).waits.clone();
            if !waits.is_empty() {
                waits.iter().for_each(|w| self.watch(c.id, w));
                continue;
            }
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
        if let Err(why) = &settings.model
            && self.app().model(&self.store().conversation(id)?).is_none()
        {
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
            if !live.waits.is_empty() {
                let Some(q) = question else {
                    return Err(Error::bad(self.app().words().nothing_to_resume));
                };
                if !live.waits.iter().all(|w| w.yields) {
                    return if settings.questions_wait {
                        lock(&channel.waiting).push(q);
                        Ok(())
                    } else {
                        Err(Error::bad(self.app().words().busy))
                    };
                }
                // The calls that waited are told that the user asked something else; the question follows their results.
                for wait in live.waits.clone() {
                    self.note_wake(id, &channel, &mut live, wait, Wake::Question)?;
                }
                lock(&channel.waiting).push(q);
                live.busy = true;
                drop(live);
                channel.cancel.send_replace(false);
                channel.tell();
                self.spawn(id, channel, None, true);
                return Ok(());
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
        self.spawn(id, channel, place, false);
        Ok(())
    }

    /// Runs a conversation until it has its answer or its calls wait. `woken`: it begins with calls that waited.
    fn spawn(self: &Arc<Self>, id: i64, channel: Arc<Channel<A::Place>>, place: Option<A::Place>, woken: bool) {
        let agent = self.clone();
        self.runtime.spawn(async move {
            let (mut place, mut woken) = (place, woken);
            loop {
                // A panic in the run ends it instead of leaving it busy for ever.
                let work = AssertUnwindSafe(agent.run(id, place.take(), &channel, woken)).catch_unwind().await;
                woken = false;
                let failure = match work {
                    // Left as it is: the conversation stays under way in the store, so its calls are found again.
                    Ok(Ok(RunEnd::Parked)) => return,
                    Ok(Ok(RunEnd::Done)) => None,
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
                lock(&channel.wakes).clear();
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

    /// Stops the answer under way and waits until it has stopped. Calls that wait are given up.
    pub async fn stop(&self, id: i64) {
        let channel = self.channel(id);
        let mut version = channel.version.subscribe();
        {
            let mut live = lock(&channel.live);
            if !live.busy && !live.waits.is_empty() {
                // The conversation may have been deleted meanwhile; then there is nothing to write to.
                let _ = self.store().append(id, ended("aborted", None));
                let _ = self.take_waiting(id, &channel);
                let _ = self.store().set_running(id, false);
                *live = Live::default();
                drop(live);
                channel.tell();
                return;
            }
        }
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

    async fn run(self: &Arc<Self>, id: i64, place: Option<A::Place>, channel: &Channel<A::Place>, woken: bool) -> Result<RunEnd> {
        let mut place = place;
        let mut woken = woken;
        for turn in 0.. {
            if !std::mem::take(&mut woken) && !self.round(id, turn, place.as_ref(), channel).await? {
                return Ok(RunEnd::Done);
            }
            match self.settle(id, place.as_ref(), channel).await? {
                Settled::Go => {}
                Settled::Parked => return Ok(RunEnd::Parked),
                Settled::Stopped => return Ok(RunEnd::Done),
            }
            // Asked meanwhile: the model sees it with the answers of its tools.
            if let Some(next) = self.take_waiting(id, channel)? {
                place = next.or(place);
            }
        }
        Ok(RunEnd::Done)
    }

    /// Asks the model and runs the tools it calls. False when the run is over.
    async fn round(self: &Arc<Self>, id: i64, turn: u32, place: Option<&A::Place>, channel: &Channel<A::Place>) -> Result<bool> {
        let store = self.store();
        {
            let conversation = store.conversation(id)?;
            let settings = self.shared.settings();
            let model = match self.app().model(&conversation) {
                Some(own) => own,
                None => settings.model.clone().map_err(Error::config)?,
            };
            if turn >= settings.max_turns {
                store.append(id, ended("turnLimit", None))?;
                return Ok(false);
            }
            let system = self.system(&settings, &conversation, place)?;
            if !self.make_room(id, &settings, &model, channel).await? {
                return Ok(false);
            }
            let more = self.more_tools();
            let tools = self.offered(&settings, &conversation, &more);
            let messages = messages(&store.entries(id)?, settings.cut_answers_count);
            let request = Request {
                system,
                max_output: long::room(&messages, &model),
                messages,
                tools: tools.iter().map(|t| self.spec(t)).collect(),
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
            channel.keep(store, id, body, |l, _| {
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
                return Ok(false);
            }
            let calls = calls.into_iter().map(|c| (c, None)).collect();
            self.tools(id, calls, &settings, conversation, place, channel).await
        }
    }

    /// Runs calls together. False when the user stopped them.
    async fn tools(
        self: &Arc<Self>,
        id: i64,
        calls: Vec<(ToolCall, Option<Woken>)>,
        settings: &Settings,
        conversation: Conversation,
        place: Option<&A::Place>,
        channel: &Channel<A::Place>,
    ) -> Result<bool> {
        let store = self.store();
        let more = self.more_tools();
        let given = self.offered(settings, &conversation, &more);
        let offered: HashSet<&str> = given.iter().map(|t| t.name).collect();
        let cx = Cx {
            agent: self.shared.clone(),
            conversation,
            place: place.cloned(),
        };
        let all = async {
            if !self.app().in_turn() {
                let all = calls
                    .into_iter()
                    .map(|(c, woken)| self.tool(c, woken, &given, &offered, cx.clone(), id));
                return futures_util::future::join_all(all).await.into_iter().collect::<Result<Vec<()>>>();
            }
            for (c, woken) in calls {
                let call_id = c.id.clone();
                self.tool(c, woken, &given, &offered, cx.clone(), id).await?;
                // The calls after one that waits begin when it has its result (`settle`).
                if lock(&channel.live).waits.iter().any(|w| w.call_id == call_id) {
                    break;
                }
            }
            Ok(vec![])
        };
        let mut cancel = channel.cancel.subscribe();
        tokio::select! {
            results = all => {
                results?;
                Ok(true)
            }
            _ = cancel.wait_for(|c| *c) => {
                if let Some(log) = store.call_log() {
                    log.abort(id)?;
                }
                store.append(id, ended("aborted", None))?;
                Ok(false)
            }
        }
    }

    /// Asks again the tools whose wait ended, until every call of the answer has its result or the rest only wait.
    async fn settle(self: &Arc<Self>, id: i64, place: Option<&A::Place>, channel: &Channel<A::Place>) -> Result<Settled> {
        let store = self.store();
        loop {
            let wakes = {
                // Under the lock that waking and asking need: no wake and no question is lost between this look and the rest.
                let mut live = lock(&channel.live);
                let wakes = std::mem::take(&mut *lock(&channel.wakes));
                if !wakes.is_empty() {
                    live.tools.extend(wakes.iter().map(|(w, _)| LiveTool {
                        call_id: w.call_id.clone(),
                        name: w.name.clone(),
                        status: "running".into(),
                    }));
                } else if live.waits.is_empty() {
                    // Nothing waits: below, the calls that have not begun, or the model.
                } else if lock(&channel.waiting).is_empty() || !live.waits.iter().all(|w| w.yields) {
                    live.busy = false;
                    live.tools.clear();
                    drop(live);
                    channel.tell();
                    return Ok(Settled::Parked);
                } else {
                    // Asked meanwhile, and every call that waits gives way to a question.
                    for wait in live.waits.clone() {
                        self.note_wake(id, channel, &mut live, wait, Wake::Question)?;
                    }
                    continue;
                }
                wakes
            };
            channel.tell();
            let entries = store.entries(id)?;
            let calls: Vec<(ToolCall, Option<Woken>)> = if wakes.is_empty() {
                // In turn: the calls behind the one that waited have not begun.
                let next = if self.app().in_turn() { not_begun(&entries) } else { vec![] };
                if next.is_empty() {
                    return Ok(Settled::Go);
                }
                next.into_iter().map(|c| (c, None)).collect()
            } else {
                // The arguments are those of the call, as the model wrote them.
                let asked = entries.iter().rev().find_map(|e| match &e.body {
                    Body::Assistant { tool_calls, .. } => Some(tool_calls.clone()),
                    _ => None,
                });
                let asked = asked.unwrap_or_default();
                let woken = |(w, by): (LiveWait, Wake)| {
                    let call = asked.iter().find(|c| c.id == w.call_id)?.clone();
                    let woken = Woken {
                        memo: w.memo,
                        since: w.since,
                        by,
                    };
                    Some((call, Some(woken)))
                };
                wakes.into_iter().filter_map(woken).collect()
            };
            let settings = self.shared.settings();
            if !self.tools(id, calls, &settings, store.conversation(id)?, place, channel).await? {
                return Ok(Settled::Stopped);
            }
        }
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

    fn spec(&self, tool: &Tool<A>) -> ToolSpec {
        let mut spec = tool.spec();
        if let Some(own) = self.app().describes(tool.name) {
            spec.description = own;
        }
        spec
    }

    /// The tools a conversation is given now.
    fn offered<'a>(&'a self, settings: &Settings, c: &Conversation, more: &'a [Tool<A>]) -> Vec<&'a Tool<A>> {
        self.tools
            .iter()
            .chain(more)
            .filter(|t| !settings.disabled.contains(t.name) && self.app().gives(t.category, t.name, c))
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

    async fn tool(
        self: &Arc<Self>,
        c: ToolCall,
        woken: Option<Woken>,
        given: &[&Tool<A>],
        offered: &HashSet<&str>,
        cx: Cx<A>,
        id: i64,
    ) -> Result<()> {
        let store = self.store();
        let channel = self.channel(id);
        let log = store.call_log();
        let row = log
            .map(|l| l.started("tool", Some(id), Some(&c.id), &c.name, &c.arguments))
            .transpose()?;
        let start = now_ms();
        let more = self.more_tools();
        let known = || self.tools.iter().chain(more.iter()).find(|t| t.name == c.name);
        let result = match given.iter().copied().find(|t| t.name == c.name).or_else(known) {
            Some(t) if offered.contains(t.name) => {
                // One tool that fails unexpectedly is an answer to the model, not the end of the run.
                let call = Call { id: c.id.clone(), woken };
                AssertUnwindSafe(t.step(&c.arguments, cx, call))
                    .catch_unwind()
                    .await
                    .unwrap_or_else(|_| Err(Error::other("the tool had an internal error")))
            }
            Some(t) => Err(Error::bad(format!("The tool {} is switched off in the settings.", t.name))),
            None => Err(Error::bad(format!("There is no tool {}.", c.name))),
        };
        let out = match result {
            Ok(Step::Done(out)) => out,
            Ok(Step::Wait(wait)) => {
                if let (Some(log), Some(row)) = (log, row) {
                    let end = CallEnd {
                        status: "waiting",
                        error: None,
                        http_status: None,
                        usage: None,
                        cost: None,
                        response: json!({"waits": wait.memo, "until": wait.until}),
                    };
                    log.ended(row, end)?;
                }
                let body = Body::Waiting {
                    call_id: c.id.clone(),
                    name: c.name.clone(),
                    memo: wait.memo.clone(),
                    until: wait.until,
                    yields: wait.yields,
                };
                let mut waits = None;
                channel.keep(store, id, body, |l, e| {
                    l.tools.retain(|t| t.call_id != c.id);
                    let wait = LiveWait {
                        id: e.id,
                        call_id: c.id.clone(),
                        name: c.name.clone(),
                        memo: wait.memo,
                        since: e.at,
                        until: wait.until,
                        yields: wait.yields,
                    };
                    l.waits.push(wait.clone());
                    waits = Some(wait);
                })?;
                if let Some(wait) = waits {
                    self.watch(id, &wait);
                }
                return Ok(());
            }
            Err(e) => Output {
                text: e.to_string(),
                details: Value::Null,
                is_error: true,
                picture: None,
            },
        };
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
        channel.keep(store, id, body, |l, _| l.tools.retain(|t| t.call_id != c.id))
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
