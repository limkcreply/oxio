// Chat panel: a webview in the secondary sidebar (the left activity bar before VS Code 1.106)
// that runs `oxio --stream-json` and renders its events. One oxio process per window.

const vscode = require("vscode");
const cp = require("node:child_process");
const crypto = require("node:crypto");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");
const readline = require("node:readline");

const VIEW_IDS = ["oxio.chat", "oxio.chatFallback"];

function supportsSecondarySidebar() {
  const [major, minor] = vscode.version.split(".").map(Number);
  return major > 1 || (major === 1 && minor >= 106);
}

function oxioCommand() {
  const configured = vscode.workspace.getConfiguration("oxio").get("path");
  if (configured) return configured;
  const exe = process.platform === "win32" ? "oxio.exe" : "oxio";
  // VS Code launched from the Dock or Start menu may not carry the shell PATH, so check where
  // the installer puts oxio before relying on PATH.
  const installed = path.join(os.homedir(), ".cargo", "bin", exe);
  return fs.existsSync(installed) ? installed : exe;
}

// Mirrors intake::check in crates/ui/src/intake.rs so a file oxio can't read never gets a
// chip. oxio checks again when the message arrives. Keep the two in step.
const IMAGE_EXTS = ["png", "jpg", "jpeg", "gif", "webp"];
const DOC_EXTS = ["pdf", "docx", "xlsx", "xlsm", "xls", "ods"];
const READABLE = "oxio reads images (png, jpg, gif, webp), PDF, Word, spreadsheets and text files";

function looksLikeImage(head) {
  const at = (i, s) => head.subarray(i, i + s.length).equals(Buffer.from(s, "latin1"));
  return (
    at(0, "\x89PNG\r\n\x1a\n") || at(0, "\xff\xd8\xff") || at(0, "GIF8") || (at(0, "RIFF") && at(8, "WEBP"))
  );
}

function looksLikeText(head) {
  if (head.includes(0)) return false;
  try {
    // stream: the sample can end in the middle of a multi-byte character.
    new TextDecoder("utf-8", { fatal: true }).decode(head, { stream: true });
    return true;
  } catch (_e) {
    return false;
  }
}

function refusal(file) {
  const name = path.basename(file);
  let head;
  try {
    const st = fs.statSync(file);
    if (!st.isFile()) return `${name} is not a file`;
    if (st.size === 0) return `${name} is empty`;
    head = Buffer.alloc(Math.min(8192, st.size));
    const fd = fs.openSync(file, "r");
    try {
      fs.readSync(fd, head, 0, head.length, 0);
    } finally {
      fs.closeSync(fd);
    }
  } catch (e) {
    return `${name} could not be read: ${e.message}`;
  }
  const ext = path.extname(file).slice(1).toLowerCase();
  if (IMAGE_EXTS.includes(ext)) return looksLikeImage(head) ? null : `${name} is named as an image but isn't one`;
  if (DOC_EXTS.includes(ext)) return null;
  return looksLikeText(head) ? null : `${name} can't be attached: ${READABLE}`;
}

function workspaceDir() {
  return vscode.workspace.workspaceFolders?.[0]?.uri.fsPath ?? os.homedir();
}

// oxio keeps each conversation as a .jsonl file under .oxio/sessions in the folder it runs in.
function sessionsDir() {
  const dir = process.env.OXIO_SESSION_DIR;
  return dir ? path.resolve(workspaceDir(), dir) : path.join(workspaceDir(), ".oxio", "sessions");
}

const MID_TURN = "The user sent a new message while you were working:\n";

function firstUserLine(file) {
  let head;
  try {
    const fd = fs.openSync(file, "r");
    try {
      const buf = Buffer.alloc(65536);
      head = buf.subarray(0, fs.readSync(fd, buf, 0, buf.length, 0)).toString("utf8");
    } finally {
      fs.closeSync(fd);
    }
  } catch (_e) {
    return "";
  }
  for (const line of head.split("\n")) {
    let rec;
    try {
      rec = JSON.parse(line);
    } catch (_e) {
      continue;
    }
    const msg = rec.message;
    if (!msg || msg.role !== "user") continue;
    let text = (msg.content || [])
      .filter((c) => c.type === "text")
      .map((c) => c.text)
      .join(" ");
    if (text.startsWith("[Automatic notice from oxio")) continue;
    if (text.startsWith(MID_TURN)) text = text.slice(MID_TURN.length);
    const first = text.split("\n").find((l) => l.trim()) || "";
    if (first) return first.length > 80 ? `${first.slice(0, 79)}…` : first;
  }
  return "";
}

function recentSessions(n = 5) {
  let names;
  try {
    names = fs.readdirSync(sessionsDir()).filter((f) => f.endsWith(".jsonl"));
  } catch (_e) {
    return [];
  }
  return names
    .map((f) => {
      const file = path.join(sessionsDir(), f);
      let at = 0;
      try {
        at = fs.statSync(file).mtimeMs;
      } catch (_e) {
        // vanished between listing and reading
      }
      return { file, id: f.slice(0, -".jsonl".length), at };
    })
    .sort((a, b) => b.at - a.at)
    .map((s) => ({ id: s.id, at: s.at, title: firstUserLine(s.file) }))
    .filter((s) => s.title)
    .slice(0, n);
}

class ChatProvider {
  constructor(context, currentSelection) {
    this.context = context;
    this.currentSelection = currentSelection;
    this.view = null;
    this.proc = null;
    this.log = [];
  }

  resolveWebviewView(view) {
    const media = vscode.Uri.joinPath(this.context.extensionUri, "media");
    view.webview.options = { enableScripts: true, localResourceRoots: [media] };
    view.webview.html = this.html(view.webview, media);
    view.webview.onDidReceiveMessage((m) => this.fromView(m));
    view.onDidDispose(() => {
      if (this.view === view) this.view = null;
    });
    this.view = view;
    if (!this.proc) this.start();
  }

  post(msg) {
    msg.at = msg.at ?? Date.now();
    this.log.push(msg);
    this.view?.webview.postMessage(msg);
  }

  attached(paths) {
    const files = [];
    const refused = [];
    for (const p of paths.filter(Boolean)) {
      const why = refusal(p);
      if (why) refused.push(why);
      else files.push({ path: p, name: path.basename(p) });
    }
    if (files.length || refused.length) this.view?.webview.postMessage({ type: "attached", files, refused });
  }

  // A drop from Finder or File Explorer, or a pasted image, arrives as bytes without a
  // path, so it is saved under the temp dir and attached from there.
  saveDropped(name, base64) {
    const MAX = 20 * 1024 * 1024;
    const bytes = Buffer.from(base64, "base64");
    if (!bytes.length || bytes.length > MAX) {
      this.view?.webview.postMessage({
        type: "error",
        message: `Could not attach ${name}: ${bytes.length ? "larger than 20 MB" : "no data in the drop"}.`,
      });
      return;
    }
    const dir = path.join(os.tmpdir(), "oxio-attachments");
    fs.mkdirSync(dir, { recursive: true });
    const safe = path.basename(name).replace(/[^\w.@-]+/g, "_") || "attachment";
    const file = path.join(dir, `${Date.now()}-${safe}`);
    fs.writeFileSync(file, bytes);
    const why = refusal(file);
    if (why) {
      fs.rmSync(file, { force: true });
      this.view?.webview.postMessage({ type: "attached", files: [], refused: [why.replace(path.basename(file), safe)] });
      return;
    }
    this.attached([file]);
  }

  pushContext() {
    const ed = vscode.window.activeTextEditor;
    const sel = this.currentSelection();
    this.view?.webview.postMessage({
      type: "context",
      file: ed && ed.document.uri.scheme === "file" ? vscode.workspace.asRelativePath(ed.document.uri) : null,
      lines: sel ? (sel.startLine === sel.endLine ? `${sel.startLine}` : `${sel.startLine}-${sel.endLine}`) : null,
    });
  }

  start(args = this.context.workspaceState.get("oxio.continue") && recentSessions(1).length ? ["--continue"] : []) {
    const cwd = workspaceDir();
    const proc = cp.spawn(oxioCommand(), ["--stream-json", ...args], { cwd, env: process.env });
    this.proc = proc;
    let stderr = "";
    proc.stdin.on("error", () => {});
    proc.stderr.on("data", (d) => {
      stderr = (stderr + d).slice(-4000);
    });
    readline.createInterface({ input: proc.stdout }).on("line", (line) => {
      try {
        this.post(JSON.parse(line));
      } catch (_e) {
        // not a protocol line
      }
    });
    proc.on("error", (e) => {
      this.post({
        type: "error",
        message: `Could not start oxio (${e.message}). Install it from limkc.com/oxio, or set "oxio.path".`,
      });
    });
    proc.on("exit", (code) => {
      if (this.proc !== proc) return;
      this.proc = null;
      const tail = stderr.trim().split("\n").slice(-3).join("\n");
      this.post({ type: "exit", code, stderr: tail });
    });
  }

  send(obj) {
    if (!this.proc) this.start();
    this.proc.stdin.write(JSON.stringify(obj) + "\n");
  }

  newChat() {
    this.context.workspaceState.update("oxio.continue", false);
    this.restart([]);
  }

  restart(args) {
    const old = this.proc;
    this.proc = null;
    old?.kill();
    this.log = [];
    this.view?.webview.postMessage({ type: "cleared" });
    this.view?.webview.postMessage({ type: "recent", items: args.length ? [] : recentSessions() });
    this.start(args);
  }

  remember() {
    this.context.workspaceState.update("oxio.continue", true);
  }

  fromView(m) {
    switch (m.type) {
      case "loaded":
        this.view?.webview.postMessage({ type: "replay", items: this.log });
        if (!this.log.some((e) => e.type === "user" || e.type === "history")) {
          this.view?.webview.postMessage({ type: "recent", items: recentSessions() });
        }
        this.pushContext();
        break;
      case "reloadWindow":
        vscode.commands.executeCommand("workbench.action.reloadWindow");
        break;
      case "resume":
        this.remember();
        this.restart(m.id ? ["--resume", String(m.id)] : ["--continue"]);
        break;
      case "prompt": {
        this.remember();
        const sel = this.currentSelection();
        let text = m.text;
        let chip = null;
        if (sel) {
          const n = sel.endLine - sel.startLine + 1;
          chip = `Selected ${n} ${n === 1 ? "line" : "lines"} from ${sel.file}`;
          text = `[selected in editor: ${sel.file} lines ${sel.startLine}-${sel.endLine}]\n${sel.text}\n\n${m.text}`;
        }
        const files = Array.isArray(m.files) ? m.files.map(String) : [];
        this.post({ type: "user", text: m.text, chip, files: files.map((f) => path.basename(f)) });
        this.send({ type: "prompt", text, files });
        break;
      }
      case "pickFiles":
        vscode.window
          .showOpenDialog({ canSelectMany: true, openLabel: "Attach" })
          .then((uris) => this.attached((uris || []).map((u) => u.fsPath)));
        break;
      case "dropUris":
        this.attached(
          (m.uris || [])
            .map((s) => {
              try {
                return vscode.Uri.parse(s);
              } catch (_e) {
                return null;
              }
            })
            .filter((u) => u && u.scheme === "file")
            .map((u) => u.fsPath),
        );
        break;
      case "dropBytes":
        this.saveDropped(String(m.name || "attachment"), String(m.data || ""));
        break;
      case "steer":
        this.send({ type: "prompt", text: String(m.text || ""), steer: true });
        break;
      case "approve":
        this.post({ type: "decided", id: m.id, decision: m.decision });
        this.send({ type: "approve", id: m.id, decision: m.decision });
        break;
      case "answer":
        this.post({ type: "answered", id: m.id, text: m.text });
        this.send({ type: "answer", id: m.id, text: m.text });
        break;
      case "setMode":
        this.send({ type: "mode", mode: m.mode === "auto" ? "auto" : "manual" });
        break;
      case "setEffort":
        this.send({ type: "effort", level: String(m.level || "default") });
        break;
      case "stopTask":
        this.send({ type: "stop", id: Number(m.id) });
        break;
      case "cancel":
        this.send({ type: "cancel" });
        break;
      case "new":
        this.newChat();
        break;
      case "open":
        this.openFile(String(m.path || ""));
        break;
      case "copy":
        vscode.env.clipboard.writeText(String(m.text || ""));
        break;
      case "openMarkdown":
        vscode.workspace
          .openTextDocument({ language: "markdown", content: String(m.text || "") })
          .then((doc) => vscode.window.showTextDocument(doc, { preview: false }));
        break;
      case "openExternal":
        if (/^https?:\/\//.test(m.url || "")) vscode.env.openExternal(vscode.Uri.parse(m.url));
        break;
      case "openConfig":
        cp.execFile(oxioCommand(), ["config", "path"], (err, out) => {
          const file = String(out || "").trim();
          if (err || !file || !fs.existsSync(file)) {
            vscode.window.showInformationMessage("oxio: no config.toml yet. Run oxio once in a terminal to create it.");
            return;
          }
          vscode.window.showTextDocument(vscode.Uri.file(file), { preview: false });
        });
        break;
    }
  }

  async openFile(ref) {
    const match = ref.match(/^(.*?)(?::(\d+))?$/);
    const rel = match[1];
    const line = match[2] ? Math.max(Number(match[2]) - 1, 0) : 0;
    const root = vscode.workspace.workspaceFolders?.[0]?.uri.fsPath;
    let uri = null;
    const direct = path.isAbsolute(rel) ? rel : root ? path.join(root, rel) : null;
    if (direct && fs.existsSync(direct)) {
      uri = vscode.Uri.file(direct);
    } else if (root) {
      const found = await vscode.workspace.findFiles(`**/${rel}`, "**/{node_modules,target,.git}/**", 1);
      uri = found[0] ?? null;
    }
    if (!uri) {
      vscode.window.showInformationMessage(`oxio: ${rel} is not in this workspace`);
      return;
    }
    const pos = new vscode.Position(line, 0);
    await vscode.window.showTextDocument(uri, { selection: new vscode.Range(pos, pos), preview: true });
  }

  html(webview, media) {
    const nonce = crypto.randomBytes(16).toString("base64");
    const css = webview.asWebviewUri(vscode.Uri.joinPath(media, "chat.css"));
    const js = webview.asWebviewUri(vscode.Uri.joinPath(media, "chat-view.js"));
    // The same mark the CLI prints on its welcome screen.
    const logo = ["┌─┐╲ ╱│┌─┐", "│ │ ╳ ││ │", "└─┘╱ ╲│└─┘"].join("\n");
    const version = require("./package.json").version;
    return `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src ${webview.cspSource}; script-src 'nonce-${nonce}'; img-src ${webview.cspSource} data:;">
<meta name="viewport" content="width=device-width, initial-scale=1">
<link rel="stylesheet" href="${css}">
</head>
<body>
<div id="main">
  <div id="welcome">
    <div class="hero">
      <pre class="logo" aria-label="oxio">${logo}</pre>
      <div class="version">oxio ${version}</div>
      <p class="greeting">Ask about this project, or describe a change to make.</p>
      <ul class="hints">
        <li>Select code in the editor to send it with your message</li>
        <li>File changes show a diff and wait for your approval</li>
        <li>Enter sends, Shift+Enter starts a new line</li>
      </ul>
      <div id="recent"></div>
    </div>
  </div>
  <div id="log"></div>
  <div id="running" hidden><span class="spin"></span><span id="running-label"></span><span id="running-time"></span></div>
</div>
<form id="composer">
  <div id="queue"></div>
  <div id="palette" role="listbox" hidden></div>
  <div class="box">
    <div id="attachments"></div>
    <textarea id="input" rows="1" placeholder="Ask oxio…"></textarea>
    <div class="row">
      <button id="attach" class="icon-btn" type="button" title="Attach files (or drop them here, holding Shift)" aria-label="Attach files"><svg width="15" height="15" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round"><path d="M13.5 7.5l-5.6 5.6a3.5 3.5 0 0 1-5-5L8.6 2.4a2.3 2.3 0 0 1 3.3 3.3L6.3 11.3a1.2 1.2 0 0 1-1.7-1.7l5.1-5.1"/></svg></button>
      <span id="ctx" class="chip" hidden></span>
      <span class="grow"></span>
      <button id="send" class="send" type="submit" title="Send" aria-label="Send"></button>
    </div>
  </div>
  <div id="tasks"></div>
  <div id="status-line"><span id="status"></span><span class="mid"><button id="mode" type="button" hidden></button><span id="version">${version}</span></span><span id="model" hidden></span></div>
</form>
<script nonce="${nonce}" src="${js}"></script>
</body>
</html>`;
  }

  dispose() {
    this.proc?.kill();
  }
}

function register(context, currentSelection) {
  const secondary = supportsSecondarySidebar();
  vscode.commands.executeCommand("setContext", "oxio.noSecondarySidebar", !secondary);
  const provider = new ChatProvider(context, currentSelection);
  for (const id of VIEW_IDS) {
    context.subscriptions.push(
      vscode.window.registerWebviewViewProvider(id, provider, {
        webviewOptions: { retainContextWhenHidden: true },
      }),
    );
  }
  context.subscriptions.push(
    provider,
    vscode.window.onDidChangeActiveTextEditor(() => provider.pushContext()),
    vscode.window.onDidChangeTextEditorSelection(() => provider.pushContext()),
    vscode.commands.registerCommand("oxio.chat.open", () =>
      vscode.commands.executeCommand(`${secondary ? VIEW_IDS[0] : VIEW_IDS[1]}.focus`),
    ),
    vscode.commands.registerCommand("oxio.chat.new", () => provider.newChat()),
  );
}

module.exports = { register };
