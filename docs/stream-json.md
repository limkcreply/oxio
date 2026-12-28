# stream-json

`oxio --stream-json` runs the agent without the terminal screen. It reads one JSON object per line on stdin and writes one per line on stdout. The VS Code chat panel uses it, and so can a script, a bot, a CI job or a web UI.

```sh
oxio --stream-json --approval accept
```

| Flag | Values | Meaning |
|---|---|---|
| `--approval` | `prompt` (default), `accept`, `deny` | how writes and commands are approved. Overrides `approval` in `[defaults]` |
| `--mid-turn` | `wrap` (default), `bare` | how a message sent during a turn reaches the model. Overrides `mid_turn` in `[defaults]` |
| `--continue` | | continue the latest conversation in this folder |
| `--resume <id>` | session id | continue that conversation, from any folder. An id is required here |

Both flags apply to this run only and are never written to `config.toml`. They work the same in the terminal UI and in one-shot mode (`oxio "prompt"`).

## Session

1. oxio sends `ready`.
2. You send `prompt`. oxio streams `text`, `thinking`, `notice` and other events, then `turn_end`.
3. Send the next `prompt` at any time. Sent after `turn_end`, it starts a new turn. Sent during a turn, it joins that turn (see below).
4. Close stdin to end the session. A running turn finishes first.

## Input

| Type | Fields | Meaning |
|---|---|---|
| `prompt` | `text`, optional `steer` (bool) | a user message. `steer: true` marks a message your client has not displayed yet: oxio reports it with `user_arrived` even if no turn is running when it lands |
| `approve` | `id`, `decision`: `once` or `deny` | answer an `approval` event. `once` allows that one call, `deny` refuses it. Any other value is an error and the call stays pending |
| `answer` | `id`, `text` (string or null) | answer a `question` event. `null` means no answer |
| `cancel` | none | stop the running turn |
| `stop` | `id` | stop a background task or agent, by the id from `tasks` |
| `mode` | `mode`: `manual` or `auto` | switch approval for the rest of the session, from the next action on. Not available when the session runs with `deny` |
| `effort` | `level`: `off`, `low`, `medium`, `high`, `max` or `default` | how hard the model thinks, from the next model call. `default` goes back to `reasoning_effort` in config.toml. Answered with a `notice`, or an `error` for an unknown level |

## Output

| Type | Fields | Meaning |
|---|---|---|
| `ready` | `provider`, `model`, `approval`, `mode` | the session is up. `approval` is how it started: `prompt`, `accept` or `deny`. `mode` is the live switch: `manual`, `auto`, or `deny` |
| `mode` | `mode` | the Manual/Auto switch changed |
| `text` | `text` | a piece of the answer |
| `thinking` | `text` | a piece of the model's reasoning |
| `notice` | `level` (`progress`, `info`, `warn`), `text` | tool calls and their results, and status messages |
| `agent` | `agent`, `level`, `text` | activity from a named sub-agent |
| `usage` | `input`, `output`, `cache_read` | token counts for one model call |
| `approval` | `id`, `tool`, `summary`, `diff` | a call needs a yes or no. Reply with `approve`. Only sent in `prompt` mode |
| `question` | `id`, `question`, `options` | the model asks you something. Reply with `answer` |
| `user_arrived` | `text` | a message sent during a turn has just reached the model |
| `history` | `messages`: list of `role` (`user`, `assistant`, `notice`), `text` | the earlier conversation, sent once after `ready` when started with `--continue` or `--resume` |
| `tasks` | `running`: list of `id`, `label`, `secs` | the background tasks still running. Sent whenever that list changes, empty when none are left |
| `task_done` | `id`, `label`, `line` | a background task finished. oxio tells the model at its next step, or starts a turn if none is running |
| `turn_end` | `error` (string or null), `stop` | the turn finished. `stop` says why: `done`, `step_limit` (it ran out of model calls, see `max_steps`), `cancelled` or `error` |
| `error` | `message` | a bad input line, or a session that could not start |

## Messages during a turn

A `prompt` sent while a turn runs is held until the agent finishes its current tool call, then added before its next step. `user_arrived` reports that moment. If the turn ends before the next step, the message starts the next turn instead, and `user_arrived` still reports it.

With `--mid-turn wrap` (the default) the model sees:

```
The user sent a new message while you were working:
<your text>

Address the message above as you continue this turn.
```

With `--mid-turn bare` it sees your text exactly as sent.

## Example

Unattended, nothing asks:

```
→ {"type":"prompt","text":"Create hello.txt containing hi, then run cat hello.txt"}
← {"type":"ready","provider":"local","model":"…","approval":"accept"}
← {"type":"notice","level":"progress","text":"→ Write hello.txt"}
← {"type":"notice","level":"progress","text":"  ✓ Write hello.txt"}
← {"type":"text","text":"Created hello.txt …"}
← {"type":"turn_end","error":null}
```

Prompt mode, answering an approval:

```
← {"type":"approval","id":1,"tool":"write_file","summary":"Write hello.txt","diff":[…]}
→ {"type":"approve","id":1,"decision":"once"}
```
