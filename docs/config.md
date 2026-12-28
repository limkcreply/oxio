# Config

One file, `config.toml`, in oxio's config dir. Print its path: `oxio config path`. Print the effective config: `oxio config show`.

| OS | Config dir |
|---|---|
| Linux | `~/.config/oxio/` |
| macOS | `~/Library/Application Support/oxio/` |
| Windows | `%APPDATA%\oxio\` |

`oxio provider`, `oxio model`, `oxio profile`, `/model` and `/mcp` edit the same file.

Running sessions follow it. A change to the primary provider, its settings or the fallbacks applies within a second, from the next model call on, in the terminal UI and the VS Code chat, whoever made the edit. A call already running finishes on the old endpoint. `[mcp]` changes apply at the next turn.

## Secrets

Never in `config.toml`. A provider's API key is read from `OXIO_<PROVIDER>_API_KEY` (provider name upper-cased, `-` → `_`). `.env` files are loaded without overriding variables already set, first hit per key wins: `<config dir>/PRIVATE/.env`, `<config dir>/.env`, `./PRIVATE/.env`, `./.env`.

## `[defaults]`

| Key | Meaning |
|---|---|
| `primary` | provider used for the session |
| `fallback` | providers tried in order when the primary fails |
| `profile` | active profile |
| `approval` | `prompt` (default), `accept`, `deny`: see permissions |
| `max_steps` | model calls one turn may make, default 16. When it runs out oxio says so and the task may be unfinished |
| `mid_turn` | `wrap` (default) or `bare`: how a message sent during a turn reaches the model, see stream-json |
| `agent_provider` | provider for sub-agents (default: primary) |
| `agent_tools` | `all` (default) or `read` for sub-agents |
| `agent_concurrency` | how many sub-agents run at once, for `swarm` and for background agents (default 2) |
| `vision_provider` | provider for images (default: primary) |
| `auto_memory` | extract memory from a session on exit (default false) |
| `tool_hints` | append a usage hint to a tool's error output (default true) |
| `suggestions` | ghost next-prompt suggestion after each turn (default false) |

## `[providers.<name>]`

| Key | Meaning |
|---|---|
| `wire_api` | `chat_completions`, `responses` or `anthropic` |
| `base_url` | endpoint, e.g. `http://localhost:11434/v1` |
| `model` | model id |
| `auth` | `none`, `api_key` or `oauth` |
| `temperature`, `top_p`, `max_tokens`, `reasoning_effort` | sampling; omitted = model default. `/effort` in the terminal, or Effort in the VS Code `/` menu, changes `reasoning_effort` for the running session |
| `context_window` | tokens; compaction triggers at 90% |
| `connect_timeout` | seconds to wait for the endpoint to accept a connection, default 8 for this machine and the LAN, 30 for anything else. A failed connect is retried once. Never limits how long a reply takes |
| `send_reasoning` | `true` / `false`: send the model's reasoning back with its earlier replies (as `reasoning_content`), so it keeps its own thinking between tool calls. Default on for this machine and the LAN, off for anything else, since some hosted APIs reject the field. `chat_completions` only |
| `thinking_token_budget` | whole number: the most tokens a model may spend thinking in one reply. When it is reached the server ends the thinking and the model answers or calls a tool. Unset: no limit is sent. Supported by vLLM for models it serves with a reasoning parser. `chat_completions` only |
| `vision` | `true`, `false`, or unset (try inline, fall back) |

```toml
[defaults]
primary = "local"

[providers.local]
wire_api = "chat_completions"
base_url = "http://localhost:11434/v1"
model = "qwen2.5-coder:14b"
auth = "none"
```

## Other sections

| Section | Keys |
|---|---|
| `[models.<id>]` | `context_window`, `vision`, `thinking` (`auto`/`on`/`off`); overrides the provider for that model id |
| `[profiles.<name>]` | `prompt` (system prompt), `tools` (allowlist), `context_ceiling` |
| `[mcp.<name>]` | see mcp |
| `[agents.<name>]` | see agents |
| `[skills.<name>]` | `description`, `instructions`; see skills |
| `[lsp.<ext>]` | `command`, `args`: language server for that file extension |
| `[[hooks]]` | `on` (`pre_turn`, `post_turn`, `pre_model`, `post_model`, `pre_tool`, `post_tool`, `on_error`), `run` (shell command; env `OXIO_HOOK_EVENT`, `OXIO_MODEL`) |
| `[[hooks]]` with `on = "before_tool"` | can refuse a call before it runs, in every approval mode: see permissions |
| `[pricing.<key>]` | USD per 1M tokens: `input`, `output`, `cached_input`, `cache_write`, `long_*`; `<key>` matches a substring of the model name |
| `[hints]` | `<tool> = "text"`: overrides that tool's error hint |
| `statusline` | template with `{time} {model} {provider} {profile} {cwd} {ctx_pct} {ctx_bar} {in} {out} {cost} {cost_label}` |

## Instructions files

`AGENTS.md` and `OXIO.md` are added to the system prompt at startup, least specific first: the config dir, `~/.oxio/`, then the git root down to the working directory.
