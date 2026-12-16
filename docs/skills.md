# Skills

A skill is a set of instructions the model loads only when it needs them. The `skill` tool lists every skill's name and description; calling it with a name returns that skill's instructions.

## Files

`skills/<name>/SKILL.md` in any of these, first found wins per name:

1. `<config dir>/skills/`
2. `~/.oxio/skills/`
3. `<working dir>/.oxio/skills/`
4. `<git root>/.oxio/skills/`

```markdown
---
name: release
description: Cut a release: version bump, changelog, tag.
---
1. Bump the version in Cargo.toml ...
```

`name` defaults to the folder name. Other files in the skill's folder are listed with its instructions; the model reads them with the file tools.

## Config

`[skills.<name>]` with `description` and `instructions`. Overrides a file skill of the same name.

## Binding to agents

An agent's `skills` list appends those skills' instructions to its prompt at startup. An unknown skill name is skipped with a warning on stderr.

## Check

`oxio doctor` lists every skill, or the dirs it searched when none are found.
