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
