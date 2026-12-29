//! A folder with a file of JSON lines for each conversation, only ever added to: a file can be read, searched and
//! copied with any tool, and what a program that ended half-way had written stays good.
//!
//! The first line says what the file is; each line after it is an entry, a new title, or the start or end of an answer.
//! `order.json` holds the user's order, `memories.json` the memories. One program at a time.

use super::{Conversation, Memories, Memory, MemoryChange, Store, Words, known, memory_id, memory_text, no_memory};
use crate::entry::{Body, Entry};
use crate::{Error, Result, now_ms};
use serde::{Deserialize, Serialize};
use sha2::{Digest as _, Sha256};
use std::collections::{BTreeMap, btree_map};
use std::fmt::Write as _;
use std::io::{BufRead as _, Read as _, Write as _};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard, PoisonError};

const VERSION: u32 = 2;

#[derive(Clone, Debug)]
pub struct JsonlOptions {
    /// The file is named after its subject, and a subject has one conversation. Otherwise after its number.
    pub one_for_each_subject: bool,
    /// The kinds a memory can have.
    pub categories: &'static [&'static str],
    pub words: Words,
}

pub struct JsonlStore {
    folder: PathBuf,
    options: JsonlOptions,
    all: Mutex<BTreeMap<i64, Kept>>,
}

struct Kept {
    path: PathBuf,
    version: u32,
    about: Conversation,
    /// `about` has only what the first line says: the rest is read when it is first asked for.
    is_glanced: bool,
    /// Read when they are first asked for: a folder can hold many conversations.
    entries: Option<Vec<Entry>>,
}

#[allow(clippy::large_enum_variant, reason = "made to be written or taken apart at once, never kept")]
#[derive(Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "lowercase", rename_all_fields = "camelCase")]
enum Line {
    Conversation {
        version: u32,
        id: i64,
        subject: Option<String>,
        title: String,
        at: i64,
    },
    Title {
        title: String,
        at: i64,
    },
    Running {
        running: bool,
        at: i64,
    },
    #[serde(untagged)]
    Entry(Entry),
}

fn failure(what: &str, path: &Path, e: impl std::fmt::Display) -> Error {
    Error::Other(format!("{what} {}: {e}", path.display()))
}

/// A file only its owner can read.
fn private(path: &Path) -> std::io::Result<std::fs::File> {
    let mut options = std::fs::OpenOptions::new();
    options.create(true).read(true).append(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
    options.open(path)
}

/// Puts `value` in the place of a file, whole or not at all.
fn replace(path: &Path, value: &impl Serialize) -> Result<()> {
    let fresh = path.with_extension("new");
    let write = || {
        let _ = std::fs::remove_file(&fresh);
        private(&fresh)?.write_all(serde_json::to_string_pretty(value)?.as_bytes())?;
        std::fs::rename(&fresh, path)
    };
    write().map_err(|e| failure("cannot write", path, e))
}

/// What `replace` wrote; the empty value when there is no file.
fn read<T: Default + serde::de::DeserializeOwned>(path: &Path) -> Result<T> {
    match std::fs::read(path) {
        Ok(bytes) => serde_json::from_slice(&bytes).map_err(|e| failure("cannot read", path, e)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(T::default()),
        Err(e) => Err(failure("cannot read", path, e)),
    }
}

/// The lines of a file that can be read. A half line at its end (the program ended while it wrote) is closed, so that
/// what is added next stands on its own.
fn lines(path: &Path) -> Result<Vec<Line>> {
    let mut bytes = Vec::new();
    let mut work = || {
        let mut file = private(path)?;
        file.read_to_end(&mut bytes)?;
        if bytes.last().is_some_and(|b| *b != b'\n') {
            file.write_all(b"\n")?;
        }
        std::io::Result::Ok(())
    };
    work().map_err(|e| failure("cannot read", path, e))?;
    Ok(bytes
        .split(|b| *b == b'\n')
        .filter_map(|l| serde_json::from_slice(l).ok())
        .collect())
}

/// What the list of conversations needs of a line: the rest, which can be long, is passed over.
#[derive(Deserialize)]
struct Glance {
    kind: String,
    at: i64,
    title: Option<String>,
    running: Option<bool>,
}

impl Kept {
    /// None for a file that is not a conversation of this store. Only its first line is read.
    fn open(path: PathBuf) -> Result<Option<Self>> {
        let mut first = Vec::new();
        std::fs::File::open(&path)
            .and_then(|f| std::io::BufReader::new(f).read_until(b'\n', &mut first))
            .map_err(|e| failure("cannot read", &path, e))?;
        let first = serde_json::from_slice(&first).ok();
        let Some(Line::Conversation {
            version,
            id,
            subject,
            title,
            at,
        }) = first
        else {
            return Ok(None);
        };
        let about = Conversation {
            id,
            subject,
            title,
            created_at: at,
            updated_at: at,
            running: false,
        };
        Ok(Some(Self {
            path,
            version,
            about,
            is_glanced: false,
            entries: None,
        }))
    }

    /// Reads what the lines after the first say of the conversation. A file of a newer version is refused, and with it
    /// only its own conversation.
    fn glance(&mut self) -> Result<&mut Self> {
        if self.version > VERSION {
            return Err(Error::Other(format!("{} was written by a newer version.", self.path.display())));
        }
        if !self.is_glanced {
            let bytes = std::fs::read(&self.path).map_err(|e| failure("cannot read", &self.path, e))?;
            let about = &mut self.about;
            for line in bytes
                .split(|b| *b == b'\n')
                .skip(1)
                .filter_map(|l| serde_json::from_slice::<Glance>(l).ok())
            {
                match (line.kind.as_str(), line.title, line.running) {
                    ("title", Some(title), _) => about.title = title,
                    ("running", _, Some(running)) => about.running = running,
                    _ => about.updated_at = about.updated_at.max(line.at),
                }
            }
            self.is_glanced = true;
        }
        Ok(self)
    }

    fn entries(&mut self) -> Result<&mut Vec<Entry>> {
        if self.entries.is_none() {
            let entry = |l| if let Line::Entry(e) = l { Some(e) } else { None };
            self.entries = Some(lines(&self.path)?.into_iter().filter_map(entry).collect());
        }
        Ok(self.entries.as_mut().expect("read above"))
    }

    fn add(&self, line: &Line) -> Result<()> {
        let mut text = serde_json::to_string(line).map_err(Error::other)?;
        text.push('\n');
        private(&self.path)
            .and_then(|mut f| f.write_all(text.as_bytes()))
            .map_err(|e| failure("cannot write", &self.path, e))
    }
}

/// A subject can hold any character and be too long for the name of a file.
fn file_name(subject: &str) -> String {
    let plain = |c: char| c.is_alphanumeric() || " -_.()".contains(c);
    if subject.len() <= 200 && !subject.is_empty() && !subject.starts_with('.') && subject.chars().all(plain) {
        return format!("{subject}.jsonl");
    }
    let mut name = String::from("~");
    for byte in Sha256::digest(subject.as_bytes()) {
        let _ = write!(name, "{byte:02x}");
    }
    name + ".jsonl"
}

fn next_id(all: &BTreeMap<i64, Kept>) -> i64 {
    all.keys().next_back().map_or(1, |last| last + 1)
}

impl JsonlStore {
    pub fn open(folder: &Path, options: JsonlOptions) -> Result<Self> {
        let mut builder = std::fs::DirBuilder::new();
        builder.recursive(true);
        #[cfg(unix)]
        std::os::unix::fs::DirBuilderExt::mode(&mut builder, 0o700);
        builder.create(folder).map_err(|e| failure("cannot make", folder, e))?;
        let mut all: BTreeMap<i64, Kept> = BTreeMap::new();
        let mut paths = Vec::new();
        for item in std::fs::read_dir(folder).map_err(|e| failure("cannot read", folder, e))? {
            let path = item.map_err(|e| failure("cannot read", folder, e))?.path();
            if path.extension().is_some_and(|e| e == "jsonl") {
                paths.push(path);
            }
        }
        paths.sort();
        // A file brought from elsewhere can have the number of another: it goes by a number of its own while the store
        // is open.
        let mut twice = Vec::new();
        for path in paths {
            if let Some(kept) = Kept::open(path)? {
                match all.entry(kept.about.id) {
                    btree_map::Entry::Vacant(place) => {
                        place.insert(kept);
                    }
                    btree_map::Entry::Occupied(_) => twice.push(kept),
                }
            }
        }
        for mut kept in twice {
            kept.about.id = next_id(&all);
            all.insert(kept.about.id, kept);
        }
        Ok(Self {
            folder: folder.to_path_buf(),
            options,
            all: Mutex::new(all),
        })
    }

    /// The file of a subject, where a subject has one conversation.
    pub fn file_of(&self, subject: &str) -> PathBuf {
        self.folder.join(file_name(subject))
    }

    fn all(&self) -> MutexGuard<'_, BTreeMap<i64, Kept>> {
        self.all.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn with<T>(&self, id: i64, f: impl FnOnce(&mut Kept) -> Result<T>) -> Result<T> {
        f(self
            .all()
            .get_mut(&id)
            .ok_or_else(|| self.options.words.no_conversation(id))?
            .glance()?)
    }

    fn order_file(&self) -> PathBuf {
        self.folder.join("order.json")
    }

    fn memory_file(&self) -> PathBuf {
        self.folder.join("memories.json")
    }
}

impl Store for JsonlStore {
    fn conversations(&self, subject: Option<&str>) -> Result<Vec<Conversation>> {
        let mut all = self.all();
        let order: Vec<i64> = read(&self.order_file())?;
        let mut list = all
            .values_mut()
            .filter(|k| subject.is_none() || k.about.subject.as_deref() == subject)
            .map(|k| Ok(k.glance()?.about.clone()))
            .collect::<Result<Vec<_>>>()?;
        // What is newer than the order stands before it, the newest first.
        list.sort_by_key(|c| (order.iter().position(|id| *id == c.id).map_or(-1, |at| at as i64), -c.id));
        Ok(list)
    }

    fn conversation(&self, id: i64) -> Result<Conversation> {
        self.with(id, |k| Ok(k.about.clone()))
    }

    fn create(&self, subject: Option<&str>, title: &str) -> Result<i64> {
        let mut all = self.all();
        let id = next_id(&all);
        let path = match subject {
            Some(subject) if self.options.one_for_each_subject => self.file_of(subject),
            _ => self.folder.join(format!("{id}.jsonl")),
        };
        if path.metadata().is_ok_and(|m| m.len() > 0) {
            return Err(failure("cannot begin a conversation in", &path, "the file is there"));
        }
        let at = now_ms();
        let kept = Kept {
            path,
            version: VERSION,
            is_glanced: true,
            about: Conversation {
                id,
                subject: subject.map(String::from),
                title: title.into(),
                created_at: at,
                updated_at: at,
                running: false,
            },
            entries: Some(Vec::new()),
        };
        kept.add(&Line::Conversation {
            version: VERSION,
            id,
            subject: subject.map(String::from),
            title: title.into(),
            at,
        })?;
        all.insert(id, kept);
        Ok(id)
    }

    fn rename(&self, id: i64, title: &str) -> Result<()> {
        let title = self.options.words.title(title)?;
        self.with(id, |k| {
            k.add(&Line::Title {
                title: title.clone(),
                at: now_ms(),
            })?;
            k.about.title = title;
            Ok(())
        })
    }

    /// The time of the last entry says it.
    fn touch(&self, _: i64) -> Result<()> {
        Ok(())
    }

    fn set_running(&self, id: i64, running: bool) -> Result<()> {
        self.with(id, |k| {
            if k.about.running != running {
                k.add(&Line::Running { running, at: now_ms() })?;
                k.about.running = running;
            }
            Ok(())
        })
    }

    fn delete(&self, id: i64) -> Result<()> {
        let mut all = self.all();
        let kept = all.get(&id).ok_or_else(|| self.options.words.no_conversation(id))?;
        std::fs::remove_file(&kept.path).map_err(|e| failure("cannot delete", &kept.path, e))?;
        all.remove(&id);
        Ok(())
    }

    fn reorder(&self, order: &[i64]) -> Result<()> {
        self.options.words.order(self.all().keys().copied().collect(), order)?;
        replace(&self.order_file(), &order)
    }

    fn append_at(&self, conversation: i64, at: i64, body: Body) -> Result<Entry> {
        self.with(conversation, |k| {
            let id = k.entries()?.last().map_or(1, |e| e.id + 1);
            let entry = Entry { id, at, body };
            k.add(&Line::Entry(entry.clone()))?;
            k.entries()?.push(entry.clone());
            k.about.updated_at = k.about.updated_at.max(at);
            Ok(entry)
        })
    }

    fn entries(&self, conversation: i64) -> Result<Vec<Entry>> {
        self.with(conversation, |k| k.entries().cloned())
    }

    fn entries_after(&self, conversation: i64, after: i64) -> Result<Vec<Entry>> {
        self.with(conversation, |k| {
            let entries = k.entries()?;
            Ok(entries[entries.partition_point(|e| e.id <= after)..].to_vec())
        })
    }

    fn memories(&self) -> Option<&dyn Memories> {
        Some(self)
    }
}

impl JsonlStore {
    /// Reads the memories, changes them and writes them back, with nobody between.
    fn change_memories<T>(&self, f: impl FnOnce(&mut Vec<Memory>) -> Result<T>) -> Result<T> {
        let _alone = self.all();
        let mut list: Vec<Memory> = read(&self.memory_file())?;
        let result = f(&mut list)?;
        replace(&self.memory_file(), &list)?;
        Ok(result)
    }
}

impl Memories for JsonlStore {
    fn all(&self) -> Result<Vec<Memory>> {
        let mut list: Vec<Memory> = read(&self.memory_file())?;
        list.sort_by_key(|m| (!m.pinned, -m.updated_at, -memory_id(&m.id).unwrap_or(0)));
        Ok(list)
    }

    fn add(&self, text: &str, category: &str, source: &str) -> Result<Memory> {
        let (text, category, now) = (memory_text(text)?, known(category, self.options.categories)?, now_ms());
        self.change_memories(|list| {
            let last = list.iter().filter_map(|m| memory_id(&m.id).ok()).max().unwrap_or(0);
            let memory = Memory {
                id: format!("m{}", last + 1),
                text,
                category: category.into(),
                pinned: false,
                enabled: true,
                source: source.into(),
                created_at: now,
                updated_at: now,
            };
            list.push(memory.clone());
            Ok(memory)
        })
    }

    fn change(&self, id: &str, change: &MemoryChange) -> Result<Memory> {
        self.change_memories(|list| {
            let memory = list.iter_mut().find(|m| m.id == id).ok_or_else(|| no_memory(id))?;
            memory.change(change, self.options.categories)?;
            Ok(memory.clone())
        })
    }

    fn delete(&self, id: &str) -> Result<()> {
        self.change_memories(|list| {
            let before = list.len();
            list.retain(|m| m.id != id);
            if list.len() == before { Err(no_memory(id)) } else { Ok(()) }
        })
    }
}
