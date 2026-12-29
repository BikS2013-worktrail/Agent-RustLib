//! Everything in one SQLite file. Deleting erases: the rows go, and their bytes are overwritten.

use super::{CallEnd, CallLog, Conversation, Memories, Memory, MemoryChange, Store, Words, known, memory_id, memory_text, no_memory};
use crate::entry::{Body, Entry, Usage};
use crate::{Error, Result, now_ms};
use rusqlite::{Connection, OptionalExtension, Row, ToSql, params, params_from_iter};
use serde_json::{Value, json};
use std::path::Path;
use std::sync::{Mutex, MutexGuard};

#[derive(Clone, Debug)]
pub struct SqliteOptions {
    /// The column that holds what a conversation is about.
    pub subject_column: &'static str,
    /// The kinds a memory can have.
    pub categories: &'static [&'static str],
    pub words: Words,
}

pub struct SqliteStore {
    db: Mutex<Connection>,
    options: SqliteOptions,
}

/// Which calls of the log to give.
#[derive(Default)]
pub struct CallFilter {
    pub conversation: Option<i64>,
    pub kind: Option<String>,
    pub name: Option<String>,
    pub status: Option<String>,
    pub text: Option<String>,
    pub before: Option<i64>,
    pub limit: i64,
}

impl From<rusqlite::Error> for Error {
    fn from(e: rusqlite::Error) -> Self {
        Error::Other(format!("the agent's store: {e}"))
    }
}

const CALL: &str = "id, kind, conversationId, callId, name, startedAt, endedAt, status, error, httpStatus, inputTokens, outputTokens, \
    cacheRead, cacheWrite, cost, length(cast(request AS BLOB)), coalesce(length(cast(response AS BLOB)), 0)";

fn call_row(r: &Row<'_>) -> rusqlite::Result<Value> {
    Ok(json!({
        "id": r.get::<_, i64>(0)?, "kind": r.get::<_, String>(1)?, "conversationId": r.get::<_, Option<i64>>(2)?,
        "callId": r.get::<_, Option<String>>(3)?, "name": r.get::<_, String>(4)?, "startedAt": r.get::<_, i64>(5)?,
        "endedAt": r.get::<_, Option<i64>>(6)?, "status": r.get::<_, String>(7)?, "error": r.get::<_, Option<String>>(8)?,
        "httpStatus": r.get::<_, Option<i64>>(9)?, "inputTokens": r.get::<_, Option<i64>>(10)?, "outputTokens": r.get::<_, Option<i64>>(11)?,
        "cacheRead": r.get::<_, Option<i64>>(12)?, "cacheWrite": r.get::<_, Option<i64>>(13)?, "cost": r.get::<_, Option<f64>>(14)?,
        "requestBytes": r.get::<_, i64>(15)?, "responseBytes": r.get::<_, i64>(16)?,
    }))
}

fn conversation_row(r: &Row<'_>) -> rusqlite::Result<Conversation> {
    Ok(Conversation {
        id: r.get(0)?,
        subject: r.get(1)?,
        title: r.get(2)?,
        created_at: r.get(3)?,
        updated_at: r.get(4)?,
        running: r.get(5)?,
    })
}

fn memory_row(r: &Row<'_>) -> rusqlite::Result<Memory> {
    Ok(Memory {
        id: format!("m{}", r.get::<_, i64>(0)?),
        text: r.get(1)?,
        category: r.get(2)?,
        pinned: r.get(3)?,
        enabled: r.get(4)?,
        source: r.get(5)?,
        created_at: r.get(6)?,
        updated_at: r.get(7)?,
    })
}

impl SqliteStore {
    pub fn open(file: &Path, options: SqliteOptions) -> Result<Self> {
        Self::on(Connection::open(file)?, options)
    }

    pub fn in_memory(options: SqliteOptions) -> Result<Self> {
        Self::on(Connection::open_in_memory()?, options)
    }

    fn on(db: Connection, options: SqliteOptions) -> Result<Self> {
        let subject = options.subject_column;
        if subject.is_empty() || !subject.bytes().all(|b| b.is_ascii_alphabetic()) {
            return Err(Error::config(format!("'{subject}' cannot be the name of a column.")));
        }
        db.execute_batch(&format!(
            "PRAGMA journal_mode = WAL; PRAGMA secure_delete = ON; PRAGMA foreign_keys = ON; PRAGMA busy_timeout = 5000;
             CREATE TABLE IF NOT EXISTS Conversation (
               id INTEGER PRIMARY KEY AUTOINCREMENT, {subject} TEXT, title TEXT NOT NULL, position INTEGER NOT NULL,
               createdAt INTEGER NOT NULL, updatedAt INTEGER NOT NULL, running INTEGER NOT NULL DEFAULT 0);
             CREATE TABLE IF NOT EXISTS Entry (
               id INTEGER PRIMARY KEY AUTOINCREMENT, conversationId INTEGER NOT NULL REFERENCES Conversation (id) ON DELETE CASCADE,
               at INTEGER NOT NULL, body TEXT NOT NULL);
             CREATE INDEX IF NOT EXISTS EntryByConversation ON Entry (conversationId, id);
             CREATE TABLE IF NOT EXISTS Memory (
               id INTEGER PRIMARY KEY AUTOINCREMENT, text TEXT NOT NULL, category TEXT NOT NULL, pinned INTEGER NOT NULL,
               enabled INTEGER NOT NULL, source TEXT NOT NULL, createdAt INTEGER NOT NULL, updatedAt INTEGER NOT NULL);
             CREATE TABLE IF NOT EXISTS Call (
               id INTEGER PRIMARY KEY AUTOINCREMENT, kind TEXT NOT NULL,
               conversationId INTEGER REFERENCES Conversation (id) ON DELETE CASCADE, callId TEXT, name TEXT NOT NULL,
               startedAt INTEGER NOT NULL, endedAt INTEGER, status TEXT NOT NULL, error TEXT, httpStatus INTEGER,
               inputTokens INTEGER, outputTokens INTEGER, cacheRead INTEGER, cacheWrite INTEGER, cost REAL,
               request TEXT NOT NULL, response TEXT);
             CREATE INDEX IF NOT EXISTS CallByConversation ON Call (conversationId, id);
             UPDATE Call SET status = 'interrupted' WHERE status = 'running';",
        ))?;
        Ok(Self {
            db: Mutex::new(db),
            options,
        })
    }

    fn db(&self) -> MutexGuard<'_, Connection> {
        // A panic while the lock was held cannot leave SQLite half-written.
        self.db.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn columns(&self) -> String {
        format!("id, {}, title, createdAt, updatedAt, running", self.options.subject_column)
    }

    // ---------------------------------------------------------------- the log of calls

    pub fn calls(&self, f: &CallFilter) -> Result<Vec<Value>> {
        let mut sql = format!("SELECT {CALL} FROM Call WHERE 1");
        let mut args: Vec<Box<dyn ToSql>> = Vec::new();
        let mut and = |part: &str, v: Box<dyn ToSql>| {
            args.push(v);
            sql.push_str(&part.replace("?N", &format!("?{}", args.len())));
        };
        if let Some(v) = f.conversation {
            and(" AND conversationId = ?N", Box::new(v));
        }
        if let Some(v) = &f.kind {
            and(" AND kind = ?N", Box::new(v.clone()));
        }
        if let Some(v) = &f.name {
            and(" AND name = ?N", Box::new(v.clone()));
        }
        if let Some(v) = &f.status {
            and(" AND status = ?N", Box::new(v.clone()));
        }
        if let Some(v) = &f.text {
            and(" AND (instr(request, ?N) > 0 OR instr(response, ?N) > 0)", Box::new(v.clone()));
        }
        if let Some(v) = f.before {
            and(" AND id < ?N", Box::new(v));
        }
        and(" ORDER BY id DESC LIMIT ?N", Box::new(f.limit));
        let db = self.db();
        let mut q = db.prepare(&sql)?;
        Ok(q.query_map(params_from_iter(args), call_row)?.collect::<rusqlite::Result<_>>()?)
    }

    /// One call with its whole request and response.
    pub fn call(&self, id: i64) -> Result<Value> {
        let db = self.db();
        let found = db
            .query_row(&format!("SELECT {CALL}, request, response FROM Call WHERE id = ?"), [id], |r| {
                Ok((call_row(r)?, r.get::<_, String>(17)?, r.get::<_, Option<String>>(18)?))
            })
            .optional()?;
        let (mut row, request, response) = found.ok_or_else(|| Error::NotFound(self.options.words.no_call.into()))?;
        row["request"] = serde_json::from_str(&request).map_err(Error::other)?;
        row["response"] = response
            .map_or(Ok(Value::Null), |r| serde_json::from_str(&r))
            .map_err(Error::other)?;
        Ok(row)
    }

    /// Totals by model and by tool, over everything or one conversation.
    pub fn call_stats(&self, conversation: Option<i64>) -> Result<Vec<Value>> {
        let db = self.db();
        let mut q = db.prepare(
            "SELECT kind, name, count(*), sum(status = 'error'), sum(coalesce(inputTokens, 0)), sum(coalesce(outputTokens, 0)),
               sum(coalesce(cacheRead, 0)), sum(coalesce(cacheWrite, 0)), sum(cost), avg(endedAt - startedAt)
             FROM Call WHERE ?1 IS NULL OR conversationId = ?1 GROUP BY kind, name ORDER BY kind, count(*) DESC",
        )?;
        let rows = q.query_map([conversation], |r| {
            Ok(json!({
                "kind": r.get::<_, String>(0)?, "name": r.get::<_, String>(1)?, "calls": r.get::<_, i64>(2)?, "errors": r.get::<_, i64>(3)?,
                "inputTokens": r.get::<_, i64>(4)?, "outputTokens": r.get::<_, i64>(5)?, "cacheRead": r.get::<_, i64>(6)?,
                "cacheWrite": r.get::<_, i64>(7)?, "cost": r.get::<_, Option<f64>>(8)?, "avgMs": r.get::<_, Option<f64>>(9)?,
            }))
        })?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }
}

impl Store for SqliteStore {
    fn conversations(&self, subject: Option<&str>) -> Result<Vec<Conversation>> {
        let db = self.db();
        let mut q = db.prepare(&format!(
            "SELECT {} FROM Conversation WHERE ?1 IS NULL OR {} = ?1 ORDER BY position, id DESC",
            self.columns(),
            self.options.subject_column
        ))?;
        Ok(q.query_map([subject], conversation_row)?.collect::<rusqlite::Result<_>>()?)
    }

    fn conversation(&self, id: i64) -> Result<Conversation> {
        self.db()
            .query_row(
                &format!("SELECT {} FROM Conversation WHERE id = ?", self.columns()),
                [id],
                conversation_row,
            )
            .optional()?
            .ok_or_else(|| self.options.words.no_conversation(id))
    }

    fn create(&self, subject: Option<&str>, title: &str) -> Result<i64> {
        let db = self.db();
        let now = now_ms();
        db.execute(
            &format!(
                "INSERT INTO Conversation ({}, title, position, createdAt, updatedAt)
                 VALUES (?1, ?2, coalesce((SELECT min(position) FROM Conversation), 0) - 1, ?3, ?3)",
                self.options.subject_column
            ),
            params![subject, title, now],
        )?;
        Ok(db.last_insert_rowid())
    }

    fn rename(&self, id: i64, title: &str) -> Result<()> {
        let title = self.options.words.title(title)?;
        self.conversation(id)?;
        self.db()
            .execute("UPDATE Conversation SET title = ? WHERE id = ?", params![title, id])?;
        Ok(())
    }

    fn touch(&self, id: i64) -> Result<()> {
        self.db()
            .execute("UPDATE Conversation SET updatedAt = ? WHERE id = ?", params![now_ms(), id])?;
        Ok(())
    }

    fn set_running(&self, id: i64, running: bool) -> Result<()> {
        self.db()
            .execute("UPDATE Conversation SET running = ? WHERE id = ?", params![running, id])?;
        Ok(())
    }

    fn delete(&self, id: i64) -> Result<()> {
        self.conversation(id)?;
        let db = self.db();
        db.execute("DELETE FROM Conversation WHERE id = ?", [id])?;
        // The write-ahead log still holds the old pages until it is emptied.
        db.query_row("PRAGMA wal_checkpoint(TRUNCATE)", [], |_| Ok(()))?;
        Ok(())
    }

    fn reorder(&self, order: &[i64]) -> Result<()> {
        let mut db = self.db();
        let tx = db.transaction()?;
        let have: Vec<i64> = tx
            .prepare("SELECT id FROM Conversation")?
            .query_map([], |r| r.get(0))?
            .collect::<rusqlite::Result<_>>()?;
        self.options.words.order(have, order)?;
        for (k, id) in order.iter().enumerate() {
            tx.execute(
                "UPDATE Conversation SET position = ? WHERE id = ?",
                params![i64::try_from(k).unwrap_or(i64::MAX), id],
            )?;
        }
        tx.commit()?;
        Ok(())
    }

    fn append_at(&self, conversation: i64, at: i64, body: Body) -> Result<Entry> {
        let db = self.db();
        db.execute(
            "INSERT INTO Entry (conversationId, at, body) VALUES (?, ?, ?)",
            params![conversation, at, serde_json::to_string(&body).map_err(Error::other)?],
        )?;
        Ok(Entry {
            id: db.last_insert_rowid(),
            at,
            body,
        })
    }

    fn entries(&self, conversation: i64) -> Result<Vec<Entry>> {
        self.entries_after(conversation, 0)
    }

    fn entries_after(&self, conversation: i64, after: i64) -> Result<Vec<Entry>> {
        let db = self.db();
        let mut q = db.prepare("SELECT id, at, body FROM Entry WHERE conversationId = ? AND id > ? ORDER BY id")?;
        let rows = q.query_map([conversation, after], |r| Ok((r.get(0)?, r.get(1)?, r.get::<_, String>(2)?)))?;
        rows.map(|r| {
            let (id, at, body) = r?;
            Ok(Entry {
                id,
                at,
                body: serde_json::from_str(&body).map_err(Error::other)?,
            })
        })
        .collect()
    }

    fn memories(&self) -> Option<&dyn Memories> {
        Some(self)
    }

    fn call_log(&self) -> Option<&dyn CallLog> {
        Some(self)
    }
}

impl Memories for SqliteStore {
    fn all(&self) -> Result<Vec<Memory>> {
        let db = self.db();
        let mut q = db.prepare(
            "SELECT id, text, category, pinned, enabled, source, createdAt, updatedAt FROM Memory ORDER BY pinned DESC, updatedAt DESC, id DESC",
        )?;
        Ok(q.query_map([], memory_row)?.collect::<rusqlite::Result<_>>()?)
    }

    fn add(&self, text: &str, category: &str, source: &str) -> Result<Memory> {
        let (text, category, now) = (memory_text(text)?, known(category, self.options.categories)?, now_ms());
        let id = {
            let db = self.db();
            db.execute(
                "INSERT INTO Memory (text, category, pinned, enabled, source, createdAt, updatedAt) VALUES (?1, ?2, 0, 1, ?3, ?4, ?4)",
                params![text, category, source, now],
            )?;
            db.last_insert_rowid()
        };
        self.get(&format!("m{id}"))
    }

    fn change(&self, id: &str, change: &MemoryChange) -> Result<Memory> {
        let mut m = self.get(id)?;
        m.change(change, self.options.categories)?;
        self.db().execute(
            "UPDATE Memory SET text = ?, category = ?, pinned = ?, enabled = ?, updatedAt = ? WHERE id = ?",
            params![m.text, m.category, m.pinned, m.enabled, m.updated_at, memory_id(id)?],
        )?;
        Ok(m)
    }

    fn delete(&self, id: &str) -> Result<()> {
        match self.db().execute("DELETE FROM Memory WHERE id = ?", [memory_id(id)?])? {
            0 => Err(no_memory(id)),
            _ => Ok(()),
        }
    }
}

impl CallLog for SqliteStore {
    fn started(&self, kind: &str, conversation: Option<i64>, call_id: Option<&str>, name: &str, request: &Value) -> Result<i64> {
        let db = self.db();
        db.execute(
            "INSERT INTO Call (kind, conversationId, callId, name, startedAt, status, request) VALUES (?, ?, ?, ?, ?, 'running', ?)",
            params![kind, conversation, call_id, name, now_ms(), request.to_string()],
        )?;
        Ok(db.last_insert_rowid())
    }

    fn ended(&self, id: i64, end: CallEnd<'_>) -> Result<()> {
        let n = |f: fn(&Usage) -> u64| end.usage.map(|u| i64::try_from(f(u)).unwrap_or(i64::MAX));
        self.db().execute(
            "UPDATE Call SET endedAt = ?, status = ?, error = ?, httpStatus = ?, inputTokens = ?, outputTokens = ?, cacheRead = ?,
             cacheWrite = ?, cost = ?, response = ? WHERE id = ?",
            params![
                now_ms(),
                end.status,
                end.error,
                end.http_status,
                n(|u| u.input),
                n(|u| u.output),
                n(|u| u.cache_read),
                n(|u| u.cache_write),
                end.cost,
                end.response.to_string(),
                id
            ],
        )?;
        Ok(())
    }

    fn abort(&self, conversation: i64) -> Result<()> {
        self.db().execute(
            "UPDATE Call SET endedAt = ?, status = 'aborted', response = 'null' WHERE conversationId = ? AND status = 'running'",
            params![now_ms(), conversation],
        )?;
        Ok(())
    }
}
