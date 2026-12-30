# Agent-RustLib

The core of an agent in Rust: it asks a model, runs the tools the model calls, asks again until there is an answer, and
keeps every step. An application brings its tools, its instructions and its window. Started on 2026-12-29 from the
translator's agent, with the catalogue of models of untype.

| Module | What it gives |
|---|---|
| `agent` | `Agent<A>`: `ask`, `resume`, `resume_all`, `stop`, `delete`, `test`, `configure`, `wake`, `waiting`; `look` and `changed` for who shows a conversation. `replace_tools`. `App` is what the application implements (instructions; which tools a conversation is given; its own model for a conversation; calls in turn); `Settings`, `Question`, `Words`, `Long` |
| `llm` | Eight providers in four wire formats, streamed: `openai`, `azure-openai` (Responses), `anthropic`, `azure-anthropic` (Anthropic's SDK), `gemini`, `ollama`, `litellm`, `mlx` (Chat Completions). And `deepseek` (`llm::DEEPSEEK`), not in the list `PROVIDERS` that applications offer |
| `catalog` | 147 known models: window, longest answer, pictures, and what each is sent for thinking (`catalog.json`) |
| `tools` | `Tool`, `Args`, `Cx`, `Output` (text, details, a picture); `memory_tools`. `Tool::waiting` with `Step`, `Wait`, `Call`, `Woken`: a call that waits for the user, for other work or for a time, also across a restart; `Agent::wake` ends it and `Agent::waiting` lists them |
| `store` | The trait `Store` with the optional `Memories` and `CallLog`, and two stores ready to use |
| `entry` | What a conversation is made of |

## The two stores

| | `SqliteStore` (feature `sqlite`) | `JsonlStore` (feature `jsonl`) |
|---|---|---|
| Where | one file | a folder, a file of JSON lines for each conversation |
| Conversations, entries, memories | yes | yes |
| Log of every call, with what was sent | yes | no |
| Two programs at once | yes | no |
| Used by | translator's agent, the Reader app | untype-2's meeting assistant |

## Using it

```toml
agent-rustlib = { path = "../Agent-RustLib", default-features = false, features = ["sqlite", "rustls"] }
```

```rust
struct Helper;
impl App for Helper {
    type Place = ();
    fn instructions(&self, _: &Conversation, _: Option<&()>) -> String { "You help with …".into() }
}
let store = Arc::new(SqliteStore::open(file, SqliteOptions { subject_column: "subject", categories: &["fact"], words: store::Words::ENGLISH })?);
let agent = Agent::new(store, Helper, settings, tools, tokio::runtime::Handle::current());
let id = agent.store().create(None, "New conversation")?;
agent.ask(id, Question::new("…"))?;
```

A window waits on `agent.changed(id)` and then calls `agent.look(id, last_entry)`: the new entries and what is under way,
as they were at one moment. It may look as late as it likes and misses nothing.

What an application decides in `Settings`: what to do with a conversation too long for the model (`Long::Summarize` or
`Long::LeaveOut`), whether a question asked during an answer waits or is refused (`questions_wait`), whether the beginning
of a stopped answer is told to the model later (`cut_answers_count`), which tools are off, how many turns, memories and
characters. In `ModelSettings`: `as_in_catalog` asks a model exactly as the catalogue says; otherwise its thinking follows
`thinking`. Nothing has a default: a setting that is missing is an error that names it.

## Build and test

```sh
cargo fmt && cargo clippy --all-targets && cargo test     # offline
cargo check --no-default-features --features jsonl,rustls  # each store alone
cargo audit
```

The target folder is `~/Library/Caches/agent-rustlib/target`. After a change also run the tests of the applications
that use it (`CLAUDE.md`).

## Licence

MIT (`LICENSE`).
