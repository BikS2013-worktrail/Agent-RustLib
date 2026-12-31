# Issues - Pending Items

## Pending

- **Entra ID, Vertex AI and answers of a fixed form were not tried for real** (2026-12-31): only with stand-ins. To be tried: `az login` with
  Azure OpenAI and with Claude on Foundry; `gcloud` with Gemini and with Claude on Vertex AI, whose betas (`thinking-binding-controls`) may be refused.
- Claude on Vertex AI gives answers of a fixed form only if the organisation's policy allows it
  (`constraints/vertexai.allowedPartnerModelFeatures`, feature `structured_outputs`); by Google's page it is off at first.
- The tests of translator, Untype-2 and agent-daily-rs were not run after the change of 2026-12-31. Nothing public was changed or removed.
- An application that offers Entra ID must check its settings with `needs_with`, not `needs`, and pass the new variables on.
- Managed identity is asked at the service of virtual machines; App Service, Functions, Container Apps and workload identity on Kubernetes have others.

- **Claude was not asked for real through this library** (2026-12-29): the key in the shell is refused by Foundry (401). The form of the
  requests is compared with the recording for every model, and the answers with a stand-in. OpenAI, Gemini and Azure OpenAI were asked
  for real, with tools; from untype-2 also with a picture.
- `ollama`, `litellm` and `mlx` were tried against a stand-in only.
- The catalogue is kept by hand and lacks Claude Opus 5.6 and Sonnet 5.6 (pi-ai 1.11.0 asks them as their 5.5
  versions). Adding them was tried on 2026-12-29 and taken back: Untype-2's test `every_model_of_the_settings_can_be_asked`
  counts the models (147), so the addition is made together with that project. It has models no longer offered (`gpt-5-mini`,
  `gemini-2.5-flash`). A model outside it can be used where `as_in_catalog` is off.
- `JsonlStore` is for one program at a time; nothing stops a second one.
- **Calls that wait** (2026-12-29, for Finn; tried with a stand-in for the model on both stores, used by no application yet):
  - a question asked while a call waits that does not give way is kept in memory only, and is lost if the program is closed;
  - the files of `JsonlStore` kept their version (2) though `Waiting` and `Woken` are new kinds of line: a decision, see the design;
  - `resume_all` must be called at the start, or the waits with a time are not ended when it passes.

## Dependency vetting log

- 2026-12-29: `anthropic 0.5.0`, `reqwest 0.13.5`, `rusqlite 0.44.0`, `tokio 1.55`, `futures-util 0.3.34`, `serde 1.0.230`,
  `serde_json 1.0.157`, `sha2 0.11.3`, `tempfile 3.27.0` (tests): versions already in use in translator and Untype-2. `cargo audit`: 0
  vulnerabilities in 219 crates.

- 2026-12-31: no new dependency; the feature `vertex-no-google-auth` of `anthropic 0.5.0` was switched on, which brings none.

## Completed

- 2026-12-30: the provider `deepseek`, for agent-daily-rs. Tested with a stand-in, and asked for real with tools over several rounds.
- 2026-12-29: a text could be shown twice or missed while an answer became an entry: `look`.
