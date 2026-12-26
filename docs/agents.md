# Agents

A sub-agent is a separate model run the main agent delegates a task to. Each one is a tool named `agent_<name>`.

## Built in

| Agent | Purpose | Tools |
|---|---|---|
| `explore` | find where things live in the codebase | read-only |
| `research` | external docs, APIs, current facts | read-only |
| `review` | find defects in code | read-only |

## From files

`agents/<name>.md` in any of these, first found wins per name:

1. `<config dir>/agents/`
2. `~/.oxio/agents/`
3. `<working dir>/.oxio/agents/`
4. `<git root>/.oxio/agents/`

```markdown
---
name: builder
description: Implement features and fix bugs.
tools: read_file, grep, glob, bash, apply_patch
permission: prompt
skills: [software]
---
You write code for this project. Run the tests before reporting.
```

| Frontmatter | Meaning |
|---|---|
| `name` | default: file name |
| `description` | shown to the main model |
| `tools` | allowlist; `all` or `read` shorthands; omitted = all |
| `permission` | `prompt` (default), `accept`, `deny`, `read_only` |
| `provider` | provider for this agent (default: primary) |
| `skills` | skills whose instructions are appended to its prompt |

The body is the agent's system prompt. `Read`, `Glob`, `Grep`, `Write`, `Edit`, `Bash`, `WebFetch`, `WebSearch` in `tools` are mapped to oxio's tools.

## From config

`[agents.<name>]` with the same keys plus `prompt`. Config overrides a file agent of the same name; both override a built-in.

## Check

`oxio doctor` lists every agent with its skills, tools and permission, or the dirs it searched when none are found.

## Background

The model can run any agent in the background (`background: true`). It returns at once with a task number, the main agent keeps working and talking with you, and the agent's result reaches the main agent as a notice when it ends. A result longer than the notice is saved to a file the notice names.

- Running agents are listed under the input box with how long they have run.
- Stop one with `/stop <task>` in the terminal UI, the Stop button in VS Code, or let the main agent stop it with `task_stop`.
- At most `agent_concurrency` agents run at once. Others wait their turn.
- A one-shot run (`oxio "prompt"`) ends with its turn, so there it runs the agent in the foreground.
- Messages you send while the main agent works go to the main agent, never to a running agent.

## Approvals

When the main agent starts an agent it picks how that agent's changes are approved (`approvals`). Tell the main agent which you want.

| `approvals` | What happens |
|---|---|
| `ask` (default) | each change the agent wants to make shows you a card, named after the agent, for example `explore: Write hello.txt` |
| `auto` | the agent runs unattended. In Manual mode you confirm that once, before it starts. In Auto mode there is nothing to confirm |

If you decline the unattended run, the agent still runs and its changes ask you. An agent configured with `permission = "read_only"`, `"deny"` or `"accept"` keeps that setting whatever the main agent asks. `before_tool` hooks (see permissions) apply to every agent in every mode.
