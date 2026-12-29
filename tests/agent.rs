//! Whole conversations with a stand-in for the provider, on both stores.

mod common;

use agent_rustlib::agent::{Agent, App, Long, Question, Settings, messages};
use agent_rustlib::entry::{Body, Picture};
use agent_rustlib::llm::{Message, Model};
use agent_rustlib::store::{CallFilter, Conversation, JsonlOptions, JsonlStore, SqliteOptions, SqliteStore, Store, Words};
use agent_rustlib::tools::{Output, Tool, memory_tools, text};
use common::*;
use serde_json::{Value, json};
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

struct Helper;

impl App for Helper {
    type Place = String;

    fn instructions(&self, c: &Conversation, place: Option<&String>) -> String {
        format!(
            "You help with {}. The user is at {}.",
            c.subject.as_deref().unwrap_or("nothing"),
            place.map_or("-", String::as_str)
        )
    }
    fn offers(&self, tool: &str, c: &Conversation) -> bool {
        tool != "only_books" || c.subject.is_some()
    }
}

const KINDS: &[&str] = &["fact"];

fn sqlite(folder: &Path) -> Arc<SqliteStore> {
    let options = SqliteOptions {
        subject_column: "subject",
        categories: KINDS,
        words: Words::ENGLISH,
    };
    Arc::new(SqliteStore::open(&folder.join("a.sqlite"), options).unwrap())
}

fn jsonl(folder: &Path) -> Arc<JsonlStore> {
    let options = JsonlOptions {
        one_for_each_subject: false,
        categories: KINDS,
        words: Words::ENGLISH,
    };
    Arc::new(JsonlStore::open(&folder.join("talks"), options).unwrap())
}

fn tools() -> Vec<Tool<Helper>> {
    let mut all = memory_tools(KINDS);
    all.extend([
        Tool::new("t", "look", "Looks.", json!({"at": text("What")}), &["at"], |a, cx| async move {
            let mut out = Output::new(
                cx.clip(format!("{} {}", a.need("at")?, "x".repeat(50)), "Ask less."),
                json!({"kind": "look"}),
            );
            out.picture = (a.need("at")? == "picture").then(|| Picture {
                media_type: "image/png".into(),
                data: "PNG".into(),
            });
            Ok(out)
        }),
        Tool::new("t", "slow", "Is slow.", json!({}), &[], |_, _| async move {
            tokio::time::sleep(Duration::from_millis(400)).await;
            Ok(Output::new("done", Value::Null))
        }),
        Tool::new("t", "breaks", "Breaks.", json!({}), &[], |_, _| async move { panic!("on purpose") }),
        Tool::new("t", "only_books", "x", json!({}), &[], |_, _| async move {
            Ok(Output::new("", Value::Null))
        }),
    ]);
    all
}

fn configured(address: &str, change: impl FnOnce(&mut Settings, &mut agent_rustlib::llm::ModelSettings)) -> Settings {
    let mut model = settings("ollama", "any", address);
    let mut s = Settings {
        model: Err(String::new()),
        max_turns: 5,
        memory_chars: 100,
        result_chars: 30,
        disabled: Default::default(),
        long: Long::Summarize,
        questions_wait: false,
        cut_answers_count: true,
        cache_prefix: "test".into(),
    };
    change(&mut s, &mut model);
    s.model = Ok(Arc::new(Model::new(model).unwrap()));
    s
}

fn agent(store: Arc<dyn Store>, s: Settings) -> Arc<Agent<Helper>> {
    Agent::new(store, Helper, s, tools(), tokio::runtime::Handle::current())
}

/// "call NAME {json}; NAME {json}" makes the model call those tools; anything else is answered with what was said.
fn play(_: usize, body: &Value) -> common::Reply {
    let last = body["messages"].as_array().unwrap().last().unwrap();
    let said = last["content"].as_str().unwrap();
    let mut events = Vec::new();
    if let Some(calls) = said.strip_prefix("call ").filter(|_| last["role"] == "user") {
        for (k, c) in calls.split("; ").enumerate() {
            let (name, arguments) = c.split_once(' ').unwrap();
            events.push(json!({"choices": [{"delta": {"tool_calls": [{"index": k, "id": format!("c{k}-{}", body["messages"].as_array().unwrap().len()), "function": {"name": name, "arguments": arguments}}]}}]}));
        }
    } else {
        events.push(json!({"choices": [{"delta": {"content": format!("{}: {said}", last["role"].as_str().unwrap())}}]}));
    }
    events.push(json!({"choices": [{"delta": {}, "finish_reason": "stop"}]}));
    events.push(json!({"choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": 2}}));
    ok(&events)
}

/// Waits until the answer under way is like this.
async fn until(agent: &Agent<Helper>, id: i64, is: impl Fn(&agent_rustlib::agent::Live) -> bool) {
    let wait = async {
        while !is(&agent.live(id)) {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    };
    tokio::time::timeout(Duration::from_secs(10), wait)
        .await
        .expect("the answer comes that far");
}

async fn settle(agent: &Agent<Helper>, id: i64) {
    let mut changed = agent.changed(id);
    let wait = async {
        while agent.live(id).busy {
            changed.changed().await.unwrap();
        }
    };
    tokio::time::timeout(Duration::from_secs(20), wait).await.expect("the answer ends");
}

/// The conversation as kind and text.
fn said(store: &dyn Store, id: i64) -> Vec<String> {
    let entry = |b: Body| match b {
        Body::User { text, .. } => format!("user {text}"),
        Body::Assistant {
            text,
            stop_reason,
            tool_calls,
            ..
        } => format!(
            "{stop_reason} {text}{}",
            tool_calls.iter().map(|c| c.name.as_str()).collect::<Vec<_>>().join("+")
        ),
        Body::Tool { name, text, is_error, .. } => format!("{name}{} {text}", if is_error { "!" } else { "" }),
        Body::Note { summary, .. } => format!("note {summary}"),
        Body::Shortened { .. } => "shortened".into(),
    };
    store.entries(id).unwrap().into_iter().map(|e| entry(e.body)).collect()
}

fn system(server: &Server) -> String {
    server.asked.lock().unwrap().last().unwrap().1["messages"][0]["content"]
        .as_str()
        .unwrap()
        .to_string()
}

#[tokio::test]
async fn a_question_its_tools_and_its_answer_on_both_stores() {
    for which in ["sqlite", "jsonl"] {
        let (folder, server) = (tempfile::tempdir().unwrap(), server(play).await);
        let log = (which == "sqlite").then(|| sqlite(folder.path()));
        let store: Arc<dyn Store> = match &log {
            Some(s) => s.clone(),
            None => jsonl(folder.path()),
        };
        let agent = agent(store.clone(), configured(&server.address, |_, _| {}));
        let id = store.create(Some("Gibson"), "New conversation").unwrap();
        assert!(agent.ask(id, Question::new("  ")).is_err());
        let question = Question {
            place: Some("scene 3".into()),
            ..Question::new(
                r#"call look {"at": "here"}; breaks {}; nope {}; look {}; memory_save {"text": "Likes tea", "category": "fact"}"#,
            )
        };
        agent.ask(id, question).unwrap();
        settle(&agent, id).await;
        let talk = said(&*store, id);
        assert!(talk[1].ends_with("look+breaks+nope+look+memory_save"), "{talk:?}");
        let mut answers = talk[2..7].to_vec();
        answers.sort();
        assert_eq!(
            answers[0], "breaks! the tool had an internal error",
            "one tool that fails is not the end"
        );
        assert!(
            answers[1].starts_with("look here xxx") && answers[1].contains("25 of 55 characters left out. Ask less."),
            "{}",
            answers[1]
        );
        assert_eq!(
            answers[2..],
            [
                "look! `at` is missing.",
                "memory_save Saved memory m1.",
                "nope! There is no tool nope."
            ]
        );
        assert!(talk[7].starts_with("stop tool: "));
        assert!(store.conversation(id).unwrap().title.starts_with("call look") && !store.conversation(id).unwrap().running);
        let told = system(&server);
        assert!(
            told.starts_with("You help with Gibson. The user is at scene 3.") && told.contains("m1 [fact] Likes tea"),
            "{told}"
        );
        if let Some(log) = log {
            let calls = log
                .calls(&CallFilter {
                    conversation: Some(id),
                    limit: 50,
                    ..Default::default()
                })
                .unwrap();
            assert_eq!(calls.len(), 7);
            assert!(calls.iter().all(|c| c["status"] == "ok" || c["status"] == "error"));
        }
        // Tools are offered by the application.
        let other = store.create(None, "t").unwrap();
        agent.ask(other, Question::new("hello")).unwrap();
        settle(&agent, other).await;
        let names = server.asked.lock().unwrap().last().unwrap().1["tools"].to_string();
        assert!(names.contains("\"look\"") && !names.contains("only_books"));
        assert_eq!(agent.test().await.unwrap().0, "user: Reply with the single word: ok");
    }
}

#[tokio::test]
async fn a_passing_failure_is_tried_again_and_another_is_told() {
    let folder = tempfile::tempdir().unwrap();
    let store = jsonl(folder.path());
    let server = server(|n, body| match n {
        0 => common::Reply {
            retry_after: 0,
            ..status("503 x", "busy")
        },
        2 => status("400 x", r#"{"error": {"message": "wrong"}}"#),
        _ => play(n, body),
    })
    .await;
    let agent = agent(store.clone(), configured(&server.address, |_, _| {}));
    let id = store.create(None, "t").unwrap();
    agent.ask(id, Question::new("one")).unwrap();
    settle(&agent, id).await;
    agent.ask(id, Question::new("two")).unwrap();
    settle(&agent, id).await;
    assert_eq!(said(&*store, id), ["user one", "stop user: one", "user two", "error "]);
    let Body::Assistant { error, .. } = store.entries(id).unwrap().pop().unwrap().body else {
        panic!()
    };
    assert_eq!(error.unwrap(), "HTTP 400: wrong");
    // It can be asked for again.
    agent.resume(id, None).unwrap();
    settle(&agent, id).await;
    assert_eq!(said(&*store, id).last().unwrap(), "stop user: two");
    assert!(agent.resume(id, None).is_err());
}

#[tokio::test]
async fn an_answer_is_stopped_where_it_stands() {
    let folder = tempfile::tempdir().unwrap();
    let store = sqlite(folder.path());
    let slow = |n: usize, body: &Value| {
        let mut reply = play(n, body);
        if !body["messages"].as_array().unwrap().last().unwrap()["content"]
            .as_str()
            .unwrap()
            .starts_with("call")
        {
            reply.pace = Duration::from_millis(150);
        }
        reply
    };
    let server = server(slow).await;
    let agent = agent(store.clone(), configured(&server.address, |_, _| {}));
    let id = store.create(None, "t").unwrap();
    agent.ask(id, Question::new("a long question for a long answer")).unwrap();
    assert!(
        agent
            .ask(id, Question::new("another"))
            .unwrap_err()
            .to_string()
            .contains("has not ended")
    );
    until(&agent, id, |l| !l.partial_text.is_empty()).await;
    agent.stop(id).await;
    assert!(said(&*store, id)[1].starts_with("aborted user: a long"));
    // While a tool works.
    agent.ask(id, Question::new("call slow {}")).unwrap();
    until(&agent, id, |l| l.tools.iter().any(|t| t.status == "running")).await;
    agent.stop(id).await;
    assert_eq!(said(&*store, id)[3..], ["toolUse slow", "aborted "]);
    let calls = store
        .calls(&CallFilter {
            conversation: Some(id),
            limit: 9,
            ..Default::default()
        })
        .unwrap();
    assert!(calls.iter().all(|c| c["status"] != "running"));
    // The call has an answer for the model all the same.
    let sent = messages(&store.entries(id).unwrap(), true);
    assert!(matches!(sent.last(), Some(Message::Tool { is_error: true, text, .. }) if text.contains("cut off")));
    let without = messages(&store.entries(id).unwrap(), false);
    assert_eq!(sent.len(), without.len() + 1, "the beginning of a stopped answer can be left out");
}

#[tokio::test]
async fn a_question_asked_meanwhile_waits_and_none_is_lost() {
    let folder = tempfile::tempdir().unwrap();
    let store = jsonl(folder.path());
    let server = server(play).await;
    let agent = agent(store.clone(), configured(&server.address, |s, _| s.questions_wait = true));
    let id = store.create(None, "t").unwrap();
    let ask = |text: &str, key: &str| {
        agent
            .ask(
                id,
                Question {
                    sent: (!text.starts_with("call")).then(|| format!("{text} now")),
                    key: Some(key.into()),
                    ..Question::new(text)
                },
            )
            .unwrap()
    };
    ask("call slow {}", "k1");
    until(&agent, id, |l| l.tools.iter().any(|t| t.status == "running")).await;
    ask("and this", "k2");
    ask("and this", "k2");
    ask("call slow {}", "k1");
    settle(&agent, id).await;
    assert_eq!(
        said(&*store, id),
        [
            "user call slow {}",
            "toolUse slow",
            "slow done",
            "user and this",
            "stop user: and this now"
        ]
    );
    // Many, at any moment: each is written once and the last is answered.
    for n in 0..60 {
        ask(&format!("q{n}"), &format!("n{n}"));
        tokio::time::sleep(Duration::from_micros(n * 97 % 1500)).await;
    }
    settle(&agent, id).await;
    let talk = said(&*store, id);
    assert_eq!(talk.iter().filter(|t| t.starts_with("user q")).count(), 60);
    assert_eq!(talk.last().unwrap(), "stop user: q59 now");
}

#[tokio::test]
async fn what_a_program_left_half_done_goes_on() {
    let folder = tempfile::tempdir().unwrap();
    let server = server(play).await;
    let id = {
        let store = jsonl(folder.path());
        let id = store.create(None, "t").unwrap();
        store.append(id, Body::user("left alone")).unwrap();
        store.set_running(id, true).unwrap();
        id
    };
    let store = jsonl(folder.path());
    let agent = agent(store.clone(), configured(&server.address, |_, _| {}));
    agent.resume_all().unwrap();
    settle(&agent, id).await;
    assert_eq!(said(&*store, id), ["user left alone", "stop user: left alone"]);
    assert!(!store.conversation(id).unwrap().running);
    agent.delete(id).await.unwrap();
    assert!(store.conversation(id).is_err());
}

#[tokio::test]
async fn a_run_has_an_end_and_settings_change_under_it() {
    let folder = tempfile::tempdir().unwrap();
    let store = jsonl(folder.path());
    let endless = |_: usize, _: &Value| {
        ok(&[
            json!({"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"name": "look", "arguments": "{\"at\": \"x\"}"}}]}}]}),
            json!({"choices": [{"delta": {}, "finish_reason": "stop"}]}),
        ])
    };
    let server = server(endless).await;
    let agent = agent(store.clone(), configured(&server.address, |_, _| {}));
    let id = store.create(None, "t").unwrap();
    agent.ask(id, Question::new("go")).unwrap();
    settle(&agent, id).await;
    let talk = said(&*store, id);
    assert_eq!((talk.len(), talk.last().unwrap().as_str()), (12, "turnLimit "));
    let mut s = configured(&server.address, |s, _| s.disabled = ["look".to_string()].into());
    agent.configure(s);
    agent.ask(id, Question::new("go")).unwrap();
    settle(&agent, id).await;
    assert!(said(&*store, id)[14].starts_with("look! The tool look is switched off"));
    s = configured(&server.address, |_, _| {});
    s.model = Err("The model is not set.".into());
    agent.configure(s);
    assert_eq!(agent.ask(id, Question::new("go")).unwrap_err().to_string(), "The model is not set.");
}

// ---------------------------------------------------------------- long conversations

#[tokio::test]
async fn a_long_conversation_is_summarized() {
    let folder = tempfile::tempdir().unwrap();
    let store = jsonl(folder.path());
    let server = server(|_, body| {
        let last = body["messages"].as_array().unwrap().last().unwrap()["content"]
            .as_str()
            .unwrap()
            .to_string();
        let text = if last.starts_with("Summarize this") {
            "SUMMARY".to_string()
        } else {
            format!("re {last}")
        };
        ok(&[
            json!({"choices": [{"delta": {"content": text}, "finish_reason": "stop"}]}),
            json!({"choices": [], "usage": {"prompt_tokens": 95_000, "completion_tokens": 2}}),
        ])
    })
    .await;
    let agent = agent(store.clone(), configured(&server.address, |_, _| {}));
    let id = store.create(None, "t").unwrap();
    for q in ["one", "two"] {
        agent.ask(id, Question::new(q)).unwrap();
        settle(&agent, id).await;
    }
    assert_eq!(
        said(&*store, id),
        ["user one", "stop re one", "user two", "note SUMMARY", "stop re two"]
    );
    let sent = server.asked.lock().unwrap().last().unwrap().1["messages"].clone();
    assert_eq!(sent.as_array().unwrap().len(), 3);
    assert_eq!(sent[1]["content"], "Summary of our conversation so far:\nSUMMARY");
}

/// Six rounds of a question, a tool with a long answer, and an answer.
fn long_talk(store: &dyn Store, id: i64, picture: usize) {
    for n in 0..6 {
        let call = agent_rustlib::entry::ToolCall {
            id: format!("c{n}"),
            name: "look".into(),
            arguments: json!({}),
        };
        let answer = |text: String, calls: Vec<_>| Body::Assistant {
            stop_reason: if calls.is_empty() { "stop" } else { "toolUse" }.into(),
            text,
            thinking: String::new(),
            tool_calls: calls,
            model: "m".into(),
            usage: None,
            error: None,
            duration_ms: None,
            raw: None,
        };
        store.append(id, Body::user("Q")).unwrap();
        store.append(id, answer(String::new(), vec![call])).unwrap();
        let picture = (picture > 0).then(|| Picture {
            media_type: "image/png".into(),
            data: "A".repeat(picture),
        });
        store
            .append(
                id,
                Body::Tool {
                    call_id: format!("c{n}"),
                    name: "look".into(),
                    is_error: false,
                    text: "x".repeat(30_000),
                    details: Value::Null,
                    duration_ms: None,
                    picture,
                },
            )
            .unwrap();
        store.append(id, answer("y".repeat(3000), vec![])).unwrap();
    }
}

#[tokio::test]
async fn a_long_conversation_is_shortened_and_stays_whole() {
    let server = server(play).await;
    for (window, picture, cut) in [
        (200_000, 0, false),
        (48_000, 0, true),
        (16_000, 0, true),
        (1_000_000, 4_700_000, true),
    ] {
        let folder = tempfile::tempdir().unwrap();
        let store = jsonl(folder.path());
        let id = store.create(None, "t").unwrap();
        long_talk(&*store, id, picture);
        let agent = agent(
            store.clone(),
            configured(&server.address, |s, m| {
                s.long = Long::LeaveOut;
                m.context_window = window;
            }),
        );
        agent.ask(id, Question::new("last")).unwrap();
        settle(&agent, id).await;
        let entries = store.entries(id).unwrap();
        assert_eq!(entries.iter().any(|e| matches!(e.body, Body::Shortened { .. })), cut, "{window}");
        let sent = messages(&entries, true);
        assert!(matches!(sent[0], Message::User(_)), "it begins with a question");
        // Every call has its answer right behind it.
        for pair in sent.windows(2) {
            if let Message::Assistant { calls, .. } = &pair[0]
                && let Some(call) = calls.first()
            {
                assert!(matches!(&pair[1], Message::Tool { call_id, .. } if *call_id == call.id));
            }
        }
        let bytes: usize = sent
            .iter()
            .map(|m| {
                if let Message::Tool { picture: Some(p), .. } = m {
                    p.data.len()
                } else {
                    0
                }
            })
            .sum();
        assert!(bytes < 18_000_000);
        let newest = sent.iter().rev().find_map(|m| {
            if let Message::Tool { text, picture, .. } = m {
                Some((text.len(), picture.is_some()))
            } else {
                None
            }
        });
        if window != 16_000 {
            assert_eq!(newest, Some((30_000, picture > 0)), "the newest answer of a tool stays");
        }
        assert!(agent_rustlib::agent::estimated_tokens(&sent) < window);
        assert_eq!(entries.len(), 24 + 2 + usize::from(cut), "all of it is still kept");
    }
}

#[tokio::test]
async fn too_many_pictures_at_once_are_left_out_with_a_word() {
    let folder = tempfile::tempdir().unwrap();
    let store = jsonl(folder.path());
    for (count, bytes, kept) in [(6, 4_700_000, 1), (50, 1_000, 20)] {
        let id = store.create(None, "t").unwrap();
        let calls = (0..count)
            .map(|n| agent_rustlib::entry::ToolCall {
                id: format!("c{n}"),
                name: "look".into(),
                arguments: json!({}),
            })
            .collect();
        store
            .append(
                id,
                Body::Assistant {
                    text: String::new(),
                    thinking: String::new(),
                    tool_calls: calls,
                    model: "m".into(),
                    usage: None,
                    stop_reason: "toolUse".into(),
                    error: None,
                    duration_ms: None,
                    raw: None,
                },
            )
            .unwrap();
        for n in 0..count {
            let picture = Some(Picture {
                media_type: "image/png".into(),
                data: "A".repeat(bytes),
            });
            store
                .append(
                    id,
                    Body::Tool {
                        call_id: format!("c{n}"),
                        name: "look".into(),
                        is_error: false,
                        text: "R".into(),
                        details: Value::Null,
                        duration_ms: None,
                        picture,
                    },
                )
                .unwrap();
        }
        let sent = messages(&store.entries(id).unwrap(), true);
        assert_eq!(
            sent.iter().filter(|m| matches!(m, Message::Tool { picture: Some(_), .. })).count(),
            kept
        );
        assert!(matches!(sent.last(), Some(Message::Tool { text, .. }) if text.contains("look at fewer at a time")));
    }
}

/// An interface puts together what it shows from the entries and from what is under way.
#[tokio::test(flavor = "multi_thread")]
async fn who_looks_sees_every_text_once() {
    let (folder, server) = (tempfile::tempdir().unwrap(), server(play).await);
    let agent = agent(jsonl(folder.path()), configured(&server.address, |_, _| {}));
    let id = agent.store().create(None, "t").unwrap();
    let (mut kept, mut last, mut shown) = (String::new(), 0, String::new());
    for n in 0..40 {
        agent.ask(id, Question::new(format!("q{n}."))).unwrap();
        loop {
            let (entries, live) = agent.look(id, last).unwrap();
            for e in entries {
                last = e.id;
                if let Body::Assistant { text, .. } = e.body {
                    kept.push_str(&text);
                }
            }
            let now = format!("{kept}{}", live.partial_text);
            assert!(now.starts_with(&shown), "{shown} became {now}");
            shown = now;
            if !live.busy {
                break;
            }
            tokio::task::yield_now().await;
        }
    }
    assert_eq!(shown, (0..40).map(|n| format!("user: q{n}.")).collect::<String>());
}
