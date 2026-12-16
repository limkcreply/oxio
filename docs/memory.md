# Memory

Facts that persist across sessions, one per line, added to the context of every session.

| Scope | File |
|---|---|
| project | `<working dir>/.oxio/memory.jsonl` |
| global | `<config dir>/memory.jsonl` |

`OXIO_MEMORY_FILE` and `OXIO_GLOBAL_MEMORY_FILE` override the paths.

## Saving

- `/remember <fact>`: project. `/remember global <fact>`: every project.
- The model saves with the `memory` tool (`action` `save` or `list`, `scope` `project` or `global`).
- `auto_memory = true` in `[defaults]` extracts facts from a session when it ends.

Memory is plain text sent to the model every turn. Keep passwords and keys out of it.
