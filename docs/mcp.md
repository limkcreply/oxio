# MCP

oxio connects to MCP servers declared in `config.toml`, one table per server. The name is yours.

```toml
[mcp.docs]
url = "http://192.168.1.10:8000/mcp"     # remote, streamable HTTP

[mcp.files]
command = "npx"                           # local process oxio starts (stdio)
args = ["-y", "@modelcontextprotocol/server-filesystem", "/home/me/notes"]
```

| Key | Transport | Meaning |
|---|---|---|
| `url` | remote | streamable-HTTP endpoint |
| `command`, `args` | stdio | process to start |
| `env` | stdio | `[mcp.<name>.env]` variables for that process |
| `headers` | remote | `[mcp.<name>.headers]` static HTTP headers |
| `env_headers` | remote | header name → env var holding its value, for tokens |
| `auth` | remote | `none` (default) or `oauth`; sign in once with `oxio login <name>` |
| `oauth` | remote | `[mcp.<name>.oauth]`: `scopes`, `client_id`, `callback_port` |

Set exactly one of `url` or `command`.

## Adding a server

- Edit `config.toml`. A running session applies `[mcp]` changes at once, also when the AI made the edit: new and changed servers connect and their tools are usable in the same reply, removed ones disconnect. No restart needed.
- Or in the terminal UI: `/mcp add <name> <url | command…>`. It saves and connects.

## Connection states

Servers connect in the background at startup. Each one is:

| State | Meaning |
|---|---|
| connecting | handshake in progress |
| ready | its tools are available |
| failed | the error is shown; not retried until `/mcp connect <name>` or a config change |

The current states are in the model's system prompt every turn, and the `mcp_status` tool returns them. Calling a tool of a server that is not ready returns that server's state.

## Tools

A server's tools are named `<name>__<tool>`, e.g. `docs__search`. Each call asks for approval. A server's `instructions` from the handshake are added to the system prompt.

## Check

`oxio doctor` waits for the connections and prints each server: `● connected - handshake OK, N tool(s) discovered`, `✗ <error>`, or `… still connecting`.
