# Issues - Pending Items

## Pending

- **Claude was not asked for real through this library** (2026-12-29): the key in the shell is refused by Foundry (401). The form of the
  requests is compared with the recording for every model, and the answers with a stand-in. OpenAI, Gemini and Azure OpenAI were asked
  for real, with tools; from untype-2 also with a picture.
- `ollama`, `litellm` and `mlx` were tried against a stand-in only.
- The catalogue is kept by hand; it has no Claude Opus 5.6 or Sonnet 5.6, and has models no longer offered (`gpt-5-mini`,
  `gemini-2.5-flash`). A model outside it can be used where `as_in_catalog` is off.
- Not in version control: no repository was made, since it was not asked for.
- `JsonlStore` is for one program at a time; nothing stops a second one.

## Dependency vetting log

- 2026-12-29: `anthropic 0.5.0`, `reqwest 0.13.5`, `rusqlite 0.44.0`, `tokio 1.55`, `futures-util 0.3.34`, `serde 1.0.230`,
  `serde_json 1.0.157`, `sha2 0.11.3`, `tempfile 3.27.0` (tests): versions already in use in translator and Untype-2. `cargo audit`: 0
  vulnerabilities in 219 crates.

## Completed

- 2026-12-29: a text could be shown twice or missed while an answer became an entry: `look`.
