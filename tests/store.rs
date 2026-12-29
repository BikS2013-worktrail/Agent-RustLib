//! Both stores keep the same things in the same way.

use agent_rustlib::entry::{Body, Entry, Raw, ToolCall};
use agent_rustlib::store::{CallEnd, CallFilter, JsonlOptions, JsonlStore, MemoryChange, SqliteOptions, SqliteStore, Store, Words};
use serde_json::{Value, json};
use std::path::Path;

const KINDS: &[&str] = &["fact", "preference"];

fn sqlite(folder: &Path) -> SqliteStore {
    let options = SqliteOptions {
        subject_column: "subject",
        categories: KINDS,
        words: Words::ENGLISH,
    };
    SqliteStore::open(&folder.join("a.sqlite"), options).unwrap()
}

fn jsonl(folder: &Path, one_for_each_subject: bool) -> JsonlStore {
    let options = JsonlOptions {
        one_for_each_subject,
        categories: KINDS,
        words: Words::ENGLISH,
    };
    JsonlStore::open(&folder.join("talks"), options).unwrap()
}

/// The same work on each store, and again on what it finds when it is opened anew.
fn each(work: impl Fn(&dyn Fn() -> Box<dyn Store>)) {
    let folder = tempfile::tempdir().unwrap();
    work(&|| Box::new(sqlite(folder.path())));
    work(&|| Box::new(jsonl(folder.path(), false)));
}

fn assistant(text: &str) -> Body {
    Body::Assistant {
        text: text.into(),
        thinking: "σκέψη".into(),
        tool_calls: vec![ToolCall {
            id: "c".into(),
            name: "f".into(),
            arguments: json!({"a": [1, null]}),
        }],
        model: "p/m".into(),
        usage: None,
        stop_reason: "toolUse".into(),
        error: None,
        duration_ms: Some(5),
        raw: Some(Raw {
            of: "p/m".into(),
            content: json!([{"signature": "S"}]),
        }),
    }
}

#[test]
fn conversations_are_found_again_as_they_were() {
    each(|open| {
        let store = open();
        let a = store.create(Some("Α"), "New").unwrap();
        let b = store.create(None, "New").unwrap();
        let c = store.create(Some("Α"), "New").unwrap();
        let written: Vec<Entry> = [
            Body::User {
                text: "Καλημέρα\n\u{2028}".into(),
                sent: Some("more".into()),
                key: Some("k1".into()),
            },
            assistant("ναι"),
            Body::Tool {
                call_id: "c".into(),
                name: "f".into(),
                is_error: false,
                text: "R".into(),
                details: json!({"kind": "x"}),
                duration_ms: None,
                picture: None,
            },
            Body::Note {
                text: "t".into(),
                summary: "s".into(),
                up_to: 1,
            },
            Body::Shortened {
                results_before: 2,
                from: 1,
            },
        ]
        .into_iter()
        .map(|b| store.append(a, b).unwrap())
        .collect();
        assert!(written.windows(2).all(|w| w[0].id < w[1].id));
        store.append(c, Body::user("άλλη")).unwrap();
        store.rename(a, "  Τίτλος  ").unwrap();
        store.set_running(a, true).unwrap();
        let ids = |s: &dyn Store, subject| s.conversations(subject).unwrap().iter().map(|c| c.id).collect::<Vec<_>>();
        assert_eq!(ids(&*store, None), [c, b, a], "the newest first");
        store.reorder(&[b, a, c]).unwrap();
        assert!(store.reorder(&[b, a]).is_err() && store.reorder(&[b, a, a]).is_err());
        assert!(store.rename(a, "  ").is_err());
        drop(store);

        let store = open();
        assert_eq!(store.entries(a).unwrap(), written);
        assert_eq!(store.entries_after(a, written[2].id).unwrap(), written[3..]);
        assert!(store.entries_after(a, written[4].id).unwrap().is_empty());
        let about = store.conversation(a).unwrap();
        assert_eq!(
            (about.title.as_str(), about.subject.as_deref(), about.running),
            ("Τίτλος", Some("Α"), true)
        );
        assert_eq!((ids(&*store, None), ids(&*store, Some("Α"))), (vec![b, a, c], vec![a, c]));
        store.delete(a).unwrap();
        for gone in [
            store.entries(a).map(|e| e.len()),
            store.conversation(a).map(|_| 0),
            store.delete(a).map(|()| 0),
        ] {
            assert!(matches!(gone, Ok(0) | Err(agent_rustlib::Error::NotFound(_))));
        }
        let d = store.create(None, "New").unwrap();
        assert_eq!(ids(&*store, None), [d, b, c], "a new one stands before the order");
        // What an interface shows has nothing that only the model is sent.
        let shown = written[1].view().to_string() + &written[0].view().to_string();
        assert!(!shown.contains("signature") && !shown.contains("more") && shown.contains("Καλημέρα"));
        for id in ids(&*store, None) {
            store.delete(id).unwrap();
        }
    });
}

#[test]
fn memories_are_kept_and_changed() {
    each(|open| {
        let store = open();
        let m = store.memories().unwrap();
        let first = m.add(" Μιλά ελληνικά ", "fact", "agent").unwrap();
        let second = m.add("short answers", "preference", "user").unwrap();
        assert_ne!(first.id, second.id);
        assert!(m.add("x", "nope", "user").is_err() && m.add(" ", "fact", "user").is_err());
        let pin = MemoryChange {
            pinned: Some(true),
            ..Default::default()
        };
        assert_eq!(m.change(&first.id, &pin).unwrap().updated_at, first.updated_at);
        assert!(
            m.change(
                &first.id,
                &MemoryChange {
                    category: Some("nope".into()),
                    ..Default::default()
                }
            )
            .is_err()
        );
        drop(store);
        let store = open();
        let m = store.memories().unwrap();
        let texts = |list: Vec<agent_rustlib::store::Memory>| list.into_iter().map(|m| m.text).collect::<Vec<_>>();
        assert_eq!(texts(m.all().unwrap()), ["Μιλά ελληνικά", "short answers"], "the pinned one first");
        let (fit, left) = m.that_fit(15).unwrap();
        assert_eq!((texts(fit).len(), left), (1, 1));
        m.change(
            &second.id,
            &MemoryChange {
                enabled: Some(false),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(m.that_fit(1000).unwrap().1, 0);
        assert!(m.delete("m99").is_err() && m.delete("x").is_err() && m.get("m99").is_err());
        m.delete(&first.id).unwrap();
        m.delete(&second.id).unwrap();
        assert!(m.all().unwrap().is_empty());
    });
}

#[test]
fn sqlite_logs_the_calls_and_takes_a_column_of_an_older_file() {
    let folder = tempfile::tempdir().unwrap();
    let store = sqlite(folder.path());
    let id = store.create(None, "t").unwrap();
    let log = store.call_log().unwrap();
    let one = log.started("llm", Some(id), None, "p/m", &json!({"q": "ερώτηση"})).unwrap();
    let two = log.started("tool", Some(id), Some("c"), "f", &json!({})).unwrap();
    let end = CallEnd {
        status: "ok",
        error: None,
        http_status: Some(200),
        usage: None,
        cost: Some(0.5),
        response: json!({"r": 1}),
    };
    log.ended(one, end).unwrap();
    log.abort(id).unwrap();
    let all = CallFilter {
        conversation: Some(id),
        limit: 10,
        ..Default::default()
    };
    let states: Vec<Value> = store.calls(&all).unwrap().iter().map(|c| c["status"].clone()).collect();
    assert_eq!(states, ["aborted", "ok"]);
    assert_eq!(store.call(one).unwrap()["request"]["q"], "ερώτηση");
    assert!(store.call(two).unwrap()["response"].is_null());
    assert_eq!(
        store
            .calls(&CallFilter {
                text: Some("ερώτηση".into()),
                limit: 10,
                ..Default::default()
            })
            .unwrap()
            .len(),
        1
    );

    let options = |subject_column| SqliteOptions {
        subject_column,
        categories: KINDS,
        words: Words::ENGLISH,
    };
    let older = SqliteStore::in_memory(options("book")).unwrap();
    older.create(Some("b"), "t").unwrap();
    assert_eq!(older.conversations(Some("b")).unwrap()[0].subject.as_deref(), Some("b"));
    assert!(SqliteStore::in_memory(options("a; DROP")).is_err());
}

#[test]
fn a_file_of_lines_survives_a_half_written_one_and_is_private() {
    let folder = tempfile::tempdir().unwrap();
    let store = jsonl(folder.path(), true);
    let id = store.create(Some("recording-1"), "t").unwrap();
    store.append(id, Body::user("ένα")).unwrap();
    let file = store.file_of("recording-1");
    assert_eq!(file.file_name().unwrap(), "recording-1.jsonl");
    assert!(store.create(Some("recording-1"), "t").is_err(), "a subject has one conversation");
    drop(store);
    let mut text = std::fs::read_to_string(&file).unwrap();
    text.push_str("{\"id\": 2, \"at\": 5, \"kind\": \"us");
    std::fs::write(&file, text).unwrap();
    let store = jsonl(folder.path(), true);
    let added = store.append(id, Body::user("δύο")).unwrap();
    drop(store);
    let entries = jsonl(folder.path(), true).entries(id).unwrap();
    assert_eq!((entries.len(), entries[1].id), (2, added.id));

    // Any subject has a file of its own, inside the folder.
    let store = jsonl(folder.path(), true);
    let long = "μ".repeat(300);
    for subject in ["../x", "a/b", ".hidden", "", long.as_str()] {
        store.create(Some(subject), "t").unwrap();
        let file = store.file_of(subject);
        assert!(file.exists() && file.parent().unwrap().ends_with("talks"), "{subject}");
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        assert_eq!(file.metadata().unwrap().permissions().mode() & 0o777, 0o600);
        assert_eq!(file.parent().unwrap().metadata().unwrap().permissions().mode() & 0o777, 0o700);
    }
    // One brought from elsewhere under the number of another has its place too.
    let copy = folder.path().join("talks/copy.jsonl");
    std::fs::copy(&file, &copy).unwrap();
    let store = jsonl(folder.path(), true);
    let list = store.conversations(Some("recording-1")).unwrap();
    assert!(list.len() == 2 && list[0].id != list[1].id);
    assert!(list.iter().all(|c| store.entries(c.id).unwrap().len() == 2));
    std::fs::remove_file(copy).unwrap();
    // A file of something else is left alone; one of a newer version is not written over.
    std::fs::write(folder.path().join("talks/other.jsonl"), "{\"type\":\"x\"}\n").unwrap();
    assert_eq!(jsonl(folder.path(), true).conversations(None).unwrap().len(), 6);
    let newer = json!({"kind": "conversation", "version": 9, "id": 90, "subject": null, "title": "t", "at": 1});
    std::fs::write(folder.path().join("talks/newer.jsonl"), format!("{newer}\n")).unwrap();
    let store = jsonl(folder.path(), true);
    for refused in [
        store.entries(90).err(),
        store.append(90, Body::user("x")).err(),
        store.conversations(None).err(),
    ] {
        assert!(refused.unwrap().to_string().contains("newer version"));
    }
    assert_eq!(store.entries(id).unwrap().len(), 2, "the others are not held up by it");
}
