# Design

## The loop (`agent.rs`)

A run is: make room, request, answer, tools, again, until an answer without calls. Each step is an entry in the store before the
next begins, so a run cut off by a crash goes on from its last step (`resume`). `Live` holds only what is not yet an entry.

- **Showing.** An entry is written and taken out of `Live` under one lock, and `look` reads both under it. Without that a text could
  be seen twice or not at all between the two.
- **Questions meanwhile.** With `questions_wait` a question goes in after the tools of the round, or starts the next answer. The
  last look at what waits and the end of the run are under the lock a new question needs, so none is lost. After an answer that
  failed or was stopped, what waited is written down and not answered.
- **Stopping** drops the request where it stands; the beginning is kept as an `aborted` answer.
- **Failures.** Tried again after 2, 4, 8 … seconds or when the provider says, up to a minute, if it can pass. Spent quota cannot.
- **Tools** run together. A tool that panics is an answer to the model, not the end. An application whose tools change one
  shared thing says `App::in_turn`: the calls of an answer then run one after the other, in the model's order.
- **What an application may differ in** (methods of `App` with an answer of their own for who does not: added 2026-12-29 for
  Finn). `model(conversation)`: the model of that conversation in the place of the settings' (a conversation on another
  profile, a sub-agent). `gives(category, tool, conversation)`: `offers` by the tool's category too, for two tools of one name for two kinds of
  conversation. `describes(tool)` and `summary()` (added 2026-12-31 for agent-daily-rs): the description of a tool and what asks for
  a summary in other words than the library's, asked before each request. `Agent::replace_tools`: a second list of tools, beside those the agent was made with, put in
  place whole while it runs; it holds from the next request.

## Calls that wait (`tools::Wait`, added 2026-12-29 for Finn)

A tool made with `Tool::waiting` may answer `Step::Wait` in the place of a result: it waits for the user (an approval, an
answer), for other work, or for a time. The wait is an entry (`Waiting`), so it is still there after the program was closed.

- **The state.** When every other call of the answer has its result and some wait, the run ends and the conversation is
  *parked*: not busy (`Live::busy` false, `Live::waits` filled), still `running` in the store. That flag is how the waits are
  found again: the first touch of a running conversation reads its entries (`open_waits`). `Agent::waiting` lists them all.
- **Waking.** `Agent::wake(conversation, call, Wake)` writes a `Woken` entry, then asks the tool again with the same
  arguments and `Call::woken` (the wait's `memo`, since when, and what woke it: `Answer(value)`, `Expired`, `Question`). It may
  wait again. When no call of the answer waits, the model is asked. A wake during the round (another tool still works) is
  taken up after it. A call is known by the model's id for it, which the tool is given (`Call::id`) before it waits.
- **A wait's number** (`LiveWait::id`) is the number of its `Waiting` entry: the same after a restart, for an application
  that lists the waits by number.
- **In turn** (`App::in_turn`). The calls behind one that waits have not begun; they begin when it has its result, also
  after a restart. A call counts as begun when it has a result, a wait or a wake.
- **Once.** A tool that was woken is not asked a second time: if the program ended between `Woken` and the result, the
  model is told that the call was cut off, as for any call a crash interrupted.
- **Time.** A wait with `until` is ended by `Wake::Expired`. The clock is looked at every 20 seconds, because a sleeping
  machine does not count for a timer of the program. `resume_all` sets the clocks again after a start, and ends at once
  the waits whose time passed meanwhile.
- **A question meanwhile.** If every wait `yields`, they are woken with `Wake::Question`, their results are written, and
  the question follows them. If one does not, the question waits or is refused, as during an answer (`questions_wait`); a
  question that waits so is in memory only.
- **Stopping** a parked conversation gives its waits up: an `aborted` answer is written, and the model is later told that
  the calls were cut off. Any answer of the model after a `Waiting` entry means nobody waits.
- **What the tool cannot rely on.** `Cx::place` is not kept: after a wake that began a new run it is none. What the tool
  did before it waited it finds in its `memo`.
- **JSON lines.** The two new kinds of entry did not change the version of the files (2): only an application whose
  tools wait writes them, and neither application of 2026-12-29 has such tools. A program built before this day cannot
  read a conversation that holds them.

## Too long for the model (`agent/long.rs`)

`Summarize`: the model writes a summary that stands in the place of everything before the last question. `LeaveOut`: old results of
tools, then the oldest questions, are left out of the request (a `Shortened` entry says from where), down to three fifths of the
limit; also by bytes (18 MB) and pictures (90). Entries are never deleted; the window shows everything. An estimate on the safe
side: three bytes of UTF-8 a token.

## Providers (`llm.rs`, `llm/read.rs`)

The body of a request is made here for all; Claude's is carried by Anthropic's SDK as it was made, so that what is logged is what
was sent. A redirect is never followed: it would take the key elsewhere. Silence, not length, ends a request (`timeout_secs`).
A model outside the catalogue is asked in the general form of its provider.

DeepSeek (2026-12-30, for agent-daily-rs) is asked by chat completions with its own rules
(`api-docs.deepseek.com/guides/thinking_mode`): `thinking.type` switches thinking, three efforts are known, and in a request with
tools every earlier answer goes back with its `reasoning_content`, or the request is refused (400). So its answers are kept whole
as `Raw`; one without (cut off, or of another model) goes with an empty one. Pictures follow the answers of the round, for Flash.
It is not in `PROVIDERS`, which the translator shows its user as the choices.

**Tokens** (2026-12-31, `llm/auth.rs`; asked for with the project intake). The user wants Entra ID beside the keys, and Vertex AI beside
Azure, OpenAI, Anthropic and Gemini. How to enter is one variable and not a chain that tries what it finds, so that it is known which
identity asks. No `AZURE_AUTH` means the key: every application in use goes on unchanged. The token is put on the request in `send`, for
Claude too (the SDK is built without credentials), so `Prepared` and the log never hold it. The scope is `https://ai.azure.com/.default`.
gcloud and `az` are run as programs: it costs no dependency (a service account's file would need RSA signing here).

**Vertex AI.** Gemini and Claude in the forms they have; the SDK moves Claude's model into the address. Two more names and not in
`PROVIDERS`, for the reason of DeepSeek. The catalogue gives Vertex its models by its own names (`claude-haiku-4-5@20251001`), without
fallbacks and without `-latest`.

**A fixed form** is asked with `prepare_as`, beside `prepare`, so that `Request` keeps its fields and the recorded requests stay.

## Stores

The trait has what the loop needs; memories and the call log are asked for (`memories()`, `call_log()`) and may be absent.

- **SQLite.** `Conversation`, `Entry`, `Memory`, `Call`. The name of the subject's column is an option because the translator's file
  calls it `book`.
- **JSON lines.** A file is only added to. Opening the folder reads the first line of each file; the rest is read when it is asked
  for, since a meeting's file can hold megabytes of pictures. A half line at the end is closed. A file of a newer version, or one
  that is damaged, stops its own conversation and no other; two files with one number each get a place.
