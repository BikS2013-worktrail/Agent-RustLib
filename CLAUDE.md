# Agent-RustLib

The user's library for agents in Rust: loop, providers, catalogue of models, stores. Asked for on 2026-12-29: from the
translator's agent, with untype's catalogue, with two stores ready to use (SQLite and JSON lines); first the translator,
then Untype-2; Trail is to be discussed after that.

**Start here:** `README.md`, `docs/design/project-design.md`, `docs/plans/plan-001-agent-library.md`, `Issues - Pending Items.md`.

## Rules

- Nothing here knows an application: no book, meeting, path, or text in the user's language. What differs is a setting, a
  method of `App`, or `Words` given by the application.
- No configuration defaults: a missing setting is an error that names it. The public address of a vendor's API is a
  constant, not a setting. Vendors' variables keep the vendors' names.
- The files the stores write are read by programs in use. `SqliteStore` opens the translator's `agent.sqlite` unchanged;
  a change of `JsonlStore`'s lines needs a new version number and the reading of the old one.
- Every step is written before it is shown. What ends a wait is written before the tool is asked again, and a tool that was
  woken is never asked twice.
- A provider's own form of an answer (`Raw`) goes back only to the model that made it, unchanged.
- What is said in a conversation is never logged, but for the call log an application asks for by its store.
- `tests/fixtures/requests.json` is a recording of how each model is asked: a difference is a decision, not an accident.
- A new dependency needs the vetting procedure, and a line in `Issues - Pending Items.md`.
- No version-control operation unless the user asks.

## Who uses it: run their tests after a change

| Application | Tests |
|---|---|
| `../translator/agent` (sqlite) | `cargo test`; `cargo check --lib --no-default-features --target aarch64-apple-ios` |
| `~/aiwork/tools/untype`, `crates/untype-mac/src/meeting_agent` (jsonl) | `cargo test -p untype-mac --test meeting_agent_tests`; `cargo test -p untype --test meeting_agent_process` |
| `~/coding-agents/agent-daily-rs` (sqlite, `deepseek`) | `cargo test` |
