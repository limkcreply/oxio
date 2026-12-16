# VS Code

## Install

The extension is bundled in the oxio binary. Run `oxio` in VS Code's integrated terminal; it offers to install the extension on first run, then asks you to reload the window. Needs the `code` command on PATH.

If the chat cannot find oxio, set `oxio.path` to the binary.

## Chat panel

The oxio icon in the editor title bar opens the chat. It starts `oxio --stream-json` in the open folder with your config: same providers, MCP servers, skills, agents and memory as the terminal.

- Messages typed while oxio works are queued.
- File changes show as an approval card with the diff.
- Text selected in the editor goes with the next message.
- `+` starts a new chat.
- `/` commands are not available; use the terminal UI for them.

The chat's oxio process reads the binary and config when it starts. After `oxio update`, run Developer: Reload Window.

## Terminal companion

With the extension active, `oxio` in the integrated terminal:

- sends the editor selection with your prompt, shown as a `Selected N lines from <file>` chip;
- opens file changes as a native diff (`cmd+enter` accept, `escape` reject), alongside the terminal's `y/n`.

The extension serves this over a loopback MCP server on `127.0.0.1`. It never writes files itself.
