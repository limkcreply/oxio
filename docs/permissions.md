# Permissions

Read tools run without asking. Every call to a write tool asks: file writes, patches, shell commands, MCP tools. A yes allows that one call only.

Shell commands that only read (for example `ls`, `cat`, `git status`, `git log`) run without asking.

## Answering

| Where | Allow | Deny | Keep typing |
|---|---|---|---|
| terminal UI | `y` | `n` or Esc | Tab moves keys to the input box; Enter queues the message; Tab or Esc returns |
| VS Code chat | `1`, or Enter on Allow | `2` or Esc | type in the chat box; the card does not take focus while you type |
| VS Code editor diff | `cmd+enter` | `escape` | the first answer, editor or terminal, wins |

On a denial the model is told nothing changed and to wait for your instructions.

## Mode

`approval` in `[defaults]`: `prompt` (default), `accept` (allow every write), `deny` (refuse every write).

## Undo

`/undo` restores the files the last write tool changed, from a snapshot taken before the write.
