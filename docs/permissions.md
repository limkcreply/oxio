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

`approval` in `[defaults]`: `prompt` (default), `accept` (allow every write), `deny` (refuse every write). `--approval` sets it for one run. Every front end follows it: the terminal UI, one-shot `oxio "prompt"`, `--stream-json` and the VS Code panel.

`accept` allows everything, including deletes, except what a `before_tool` hook refuses (see below). Use it where that is safe, such as a throwaway container or CI.

## Manual and Auto

Shift+Tab switches while a session runs, in the terminal UI and in the VS Code chat (or click the mode label under the input box).

| Mode | What happens |
|---|---|
| Manual | reads and searches run, every change asks |
| Auto | everything runs without asking |

The switch applies from the next action on, also in the middle of a turn, and to sub-agents that ask through the session. `approval = "accept"` starts in Auto, `prompt` in Manual. A session started with `deny` has no switch.

## Blocking hooks

Things you never want run, in any mode, go in a `before_tool` hook. It runs before every call of a tool that can change something: shell commands (also the read-only ones that skip the approval card), file writes, patches, MCP tools. It applies to the main agent and to every sub-agent, in Manual, in Auto, with `--approval accept`, and for agents running unattended.

```toml
[[hooks]]
on = "before_tool"
run = "~/.oxio/forbid.sh"
```

The hook gets the call as JSON on stdin, for example `{"tool":"bash","input":{"command":"rm -rf ~"},"cwd":"/home/me/app"}`, and `OXIO_TOOL` holds the tool name. Exit 0 lets the call run. Any other exit blocks it, and what the hook printed (stderr first, then stdout) is the reason the model and you see. A hook that cannot start, fails, or takes longer than 10 seconds also blocks, so a broken rule never lets calls through. Several `before_tool` hooks run in order, and the first refusal wins.

```sh
#!/bin/sh
# ~/.oxio/forbid.sh
call=$(cat)
case "$call" in
  *'rm -rf /"'*|*'rm -rf ~"'*|*'rm -rf ~/"'*) echo "recursive deletes of / or home are not allowed" >&2; exit 2 ;;
  *"git push --force"*|*"git push -f"*) echo "force-push is not allowed, push normally" >&2; exit 2 ;;
  *"mkfs"*|*"dd if="*) echo "disk-wide commands are not allowed" >&2; exit 2 ;;
esac
exit 0
```

The model is told the call was blocked by your rule and not to try another way to do the same thing.

## Undo

`/undo` restores the files the last write tool changed, from a snapshot taken before the write.
