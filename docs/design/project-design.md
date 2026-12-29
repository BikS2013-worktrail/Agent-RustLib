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
- **Tools** run together. A tool that panics is an answer to the model, not the end.

## Too long for the model (`agent/long.rs`)

`Summarize`: the model writes a summary that stands in the place of everything before the last question. `LeaveOut`: old results of
tools, then the oldest questions, are left out of the request (a `Shortened` entry says from where), down to three fifths of the
limit; also by bytes (18 MB) and pictures (90). Entries are never deleted; the window shows everything. An estimate on the safe
side: three bytes of UTF-8 a token.

## Providers (`llm.rs`, `llm/read.rs`)

The body of a request is made here for all; Claude's is carried by Anthropic's SDK as it was made, so that what is logged is what
was sent. A redirect is never followed: it would take the key elsewhere. Silence, not length, ends a request (`timeout_secs`).
A model outside the catalogue is asked in the general form of its provider.

## Stores

The trait has what the loop needs; memories and the call log are asked for (`memories()`, `call_log()`) and may be absent.

- **SQLite.** `Conversation`, `Entry`, `Memory`, `Call`. The name of the subject's column is an option because the translator's file
  calls it `book`.
- **JSON lines.** A file is only added to. Opening the folder reads the first line of each file; the rest is read when it is asked
  for, since a meeting's file can hold megabytes of pictures. A half line at the end is closed. A file of a newer version, or one
  that is damaged, stops its own conversation and no other; two files with one number each get a place.
