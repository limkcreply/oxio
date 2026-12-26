# Commands

## CLI

| Command | Does |
|---|---|
| `oxio` | interactive session |
| `oxio "prompt"` | one-shot |
| `oxio --continue` | resume the latest session |
| `oxio --resume [id]` | pick a past session, or load one by id |
| `oxio --stream-json` | JSON lines on stdin/stdout (used by the VS Code chat) |
| `oxio doctor` | check config, the primary endpoint, MCP servers, skills, agents |
| `oxio update` | update to the latest release |
| `oxio config path` / `show` | config file path / effective config |
| `oxio provider add` / `list` / `use` / `remove` | manage providers |
| `oxio model <model>` | set the primary provider's model |
| `oxio profile list` / `use` | manage profiles |
| `oxio session list` / `rm` | saved sessions |
| `oxio login <name>` | OAuth sign-in for `[mcp.<name>]` with `auth = "oauth"` |
| `oxio repl` | line REPL |

## In a session

| Command | Does |
|---|---|
| `/model` | pick a model; `list`, `add <name> <url> [model]`, `remove <name>`, `cloud [vendor]`, `scan`, `models`, `ctx <tokens>` |
| `/mcp` | list servers; `add <name> <url \| command…>`, `connect <name>`, `remove <name>` |
| `/think on\|off\|auto` | model reasoning |
| `/remember <fact>` | save to project memory; `/remember global <fact>` for all projects |
| `/compact` | summarize the session to free context |
| `/undo` | revert the last file write a tool made |
| `/stop <task>` | stop a background task or agent, by the number shown under the input |
| Shift+Tab | switch between Manual and Auto approval, see permissions |
| `/open [title]` | reopen the last rendered page |
| `/suggest` | toggle next-prompt suggestions (Tab accepts) |
| `/imageQ low\|medium\|high` | generated-image quality |
| `/clear` | clear the screen |
| `/help`, `/quit` | command list, exit |

Slash commands work in the terminal UI, not in the VS Code chat.
