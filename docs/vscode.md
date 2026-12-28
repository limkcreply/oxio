# VS Code

## Install

The extension is bundled in the oxio binary. Run `oxio` in VS Code's integrated terminal; it offers to install the extension on first run, then asks you to reload the window. Needs the `code` command on PATH.

If the chat cannot find oxio, set `oxio.path` to the binary.

## Chat panel

The oxio icon in the editor title bar opens the chat. It starts `oxio --stream-json` in the open folder with your config: same providers, MCP servers, skills, agents and memory as the terminal.

- A message typed while oxio works joins that turn before its next step. A message with attached files waits and goes out when the turn ends.
- Attach files with the paperclip, by dragging from Finder, File Explorer or the VS Code sidebar while holding Shift, or by pasting. Images, PDF, Word, spreadsheets and text files, up to 10 per message.
- File changes show as an approval card with the diff. The mode label under the input box, or Shift+Tab, switches between Manual and Auto (see permissions).
- Background tasks and agents are listed under the input box while they run, each with a Stop button.
- Text selected in the editor goes with the next message.
- The welcome screen lists recent conversations in this folder. Pick one to continue it.
- After Developer: Reload Window the chat continues the conversation it had. `+` starts a new chat instead.
- Type `/` in the input box for commands: attach a file, new chat, switch approval mode, thinking effort, open config.toml, help docs, report a problem. Keep typing to filter, arrows to move, Enter or Tab to run, Esc to close.
- `/` commands are not available; use the terminal UI for them.

Changes to the provider or model in `config.toml` apply while the chat runs, from the next model call on, and the model label under the input updates. After `oxio update` the chat shows a Reload button: reloading picks up the new version and the conversation carries on.

## Terminal companion

With the extension active, `oxio` in the integrated terminal:

- sends the editor selection with your prompt, shown as a `Selected N lines from <file>` chip;
- opens file changes as a native diff (`cmd+enter` accept, `escape` reject), alongside the terminal's `y/n`.

The extension serves this over a loopback MCP server on `127.0.0.1`. It never writes files itself.
