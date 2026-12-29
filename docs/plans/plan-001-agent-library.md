# Plan 001: one library for the agents

2026-12-29, at the user's request.

1. **The library** from the translator's agent (loop, eight providers, SQLite) and untype's meeting assistant (catalogue of
   models, pictures, shortening without a summary, questions that wait, files of JSON lines). Done.
2. **The translator's agent** on it: `agent/src/llm.rs` and `store.rs` go, `agent.rs` keeps the books' part. Its files and its
   web interface do not change. Done; the Reader app needs new builds.
3. **Untype-2's meeting assistant** on it: `model_client.rs`, `catalog.json` and most of `conversation.rs` go. The JSON lines to
   the window stay; the conversations of builds 124 and 125 are taken over. Done; not installed.
4. **Trail**: to be discussed with the user.
