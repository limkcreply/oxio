// Renders `oxio --stream-json` events relayed by chat.js. Every block (prompt, answer, tool call,
// note, approval) is one element in #log, and spacing between blocks comes from CSS only.

const vscode = acquireVsCodeApi();
const main = document.getElementById("main");
const welcome = document.getElementById("welcome");
const log = document.getElementById("log");
const input = document.getElementById("input");
const send = document.getElementById("send");
const statusEl = document.getElementById("status");
const modelChip = document.getElementById("model");
const ctxChip = document.getElementById("ctx");
const running = document.getElementById("running");
const runningLabel = document.getElementById("running-label");
const runningTime = document.getElementById("running-time");
const tasksEl = document.getElementById("tasks");
const modeEl = document.getElementById("mode");
const queueEl = document.getElementById("queue");
const attachEl = document.getElementById("attachments");

const ICON_SEND =
  '<svg width="14" height="14" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M8 13V3M3.5 7.5L8 3l4.5 4.5"/></svg>';
const ICON_STOP = '<svg width="12" height="12" viewBox="0 0 12 12"><rect x="1" y="1" width="10" height="10" rx="2" fill="currentColor"/></svg>';
const ICON_COPY =
  '<svg width="14" height="14" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.3" stroke-linejoin="round"><rect x="5.5" y="5.5" width="8" height="8" rx="1.5"/><path d="M10.5 5.5V3.5A1.5 1.5 0 0 0 9 2H3.5A1.5 1.5 0 0 0 2 3.5V9a1.5 1.5 0 0 0 1.5 1.5h2"/></svg>';
const ICON_CHECK =
  '<svg width="14" height="14" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M3 8.5l3.2 3L13 4.5"/></svg>';
const ICON_OPEN =
  '<svg width="14" height="14" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.3" stroke-linecap="round" stroke-linejoin="round"><path d="M9 2H4a1.5 1.5 0 0 0-1.5 1.5v9A1.5 1.5 0 0 0 4 14h8a1.5 1.5 0 0 0 1.5-1.5V6.5z"/><path d="M9 2v4.5h4.5"/><path d="M6 11l3.5-3.5M7 7.5h2.5V10"/></svg>';

function iconButton(cls, icon, label, onClick) {
  const b = el("button", cls);
  b.type = "button";
  b.innerHTML = icon;
  b.title = label;
  b.setAttribute("aria-label", label);
  b.addEventListener("click", () => onClick(b));
  return b;
}

function flashCopied(b) {
  b.innerHTML = ICON_CHECK;
  b.title = "Copied";
  setTimeout(() => {
    b.innerHTML = ICON_COPY;
    b.title = "Copy";
  }, 1500);
}
send.innerHTML = ICON_SEND;

const recentEl = document.getElementById("recent");

function ago(at) {
  const m = Math.round((Date.now() - at) / 60000);
  if (m < 1) return "just now";
  if (m < 60) return `${m} min ago`;
  const h = Math.round(m / 60);
  return h < 24 ? `${h} h ago` : `${Math.round(h / 24)} d ago`;
}

function renderRecent(items) {
  recentEl.textContent = "";
  if (!items.length) return;
  recentEl.appendChild(el("div", "recent-title", "Pick up where you left off"));
  for (const s of items) {
    const b = el("button", "recent-item");
    b.type = "button";
    b.appendChild(el("span", "recent-text", s.title));
    b.appendChild(el("span", "recent-when", ago(s.at)));
    b.addEventListener("click", () => vscode.postMessage({ type: "resume", id: s.id }));
    recentEl.appendChild(b);
  }
}

function syncWelcome() {
  welcome.hidden = log.childElementCount > 0;
}

let busy = false;
let prose = null;
let thinking = null;
let tool = null;
let steps = null;
let model = "";
let tokens = { input: 0, output: 0 };
let queued = [];
let turnStart = 0;
let timer = null;
let pendingApproval = null;
let replaying = false;
let turnAnswer = [];
let lastDay = "";

function dayDivider(at) {
  const d = new Date(at || Date.now());
  const day = d.toDateString();
  if (day === lastDay) return;
  lastDay = day;
  const row = el("div", "item day");
  row.appendChild(el("span", "", d.toLocaleDateString([], { weekday: "short", month: "short", day: "numeric" })));
  add(row);
}

function answerActions(text) {
  const row = el("div", "item answer-actions");
  row.appendChild(
    iconButton("action", ICON_COPY, "Copy", (b) => {
      vscode.postMessage({ type: "copy", text });
      flashCopied(b);
    }),
  );
  row.appendChild(iconButton("action", ICON_OPEN, "Open in editor", () => vscode.postMessage({ type: "openMarkdown", text })));
  add(row);
}

function addCodeCopy(node) {
  for (const pre of node.querySelectorAll("pre")) {
    pre.appendChild(
      iconButton("code-copy", ICON_COPY, "Copy", (b) => {
        vscode.postMessage({ type: "copy", text: pre.querySelector("code")?.textContent ?? "" });
        flashCopied(b);
      }),
    );
  }
}

function clock(at) {
  return new Date(at || Date.now()).toLocaleTimeString([], { hour: "numeric", minute: "2-digit" });
}

function secs(ms) {
  const s = Math.max(Math.round(ms / 1000), 0);
  return s < 60 ? `${s}s` : `${Math.floor(s / 60)}m ${String(s % 60).padStart(2, "0")}s`;
}

function el(tag, cls, text) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
}

function add(node) {
  const stick = main.scrollHeight - main.scrollTop - main.clientHeight < 40;
  log.appendChild(node);
  syncWelcome();
  if (stick) main.scrollTop = main.scrollHeight;
  return node;
}

function scroll() {
  if (main.scrollHeight - main.scrollTop - main.clientHeight < 200) main.scrollTop = main.scrollHeight;
}

function finishThinking() {
  if (thinking) {
    thinking.summary.textContent = `Thought for ${secs(thinking.last - thinking.start)}`;
    thinking.node.classList.remove("running");
  }
  thinking = null;
}

function endBlocks() {
  prose = null;
  finishThinking();
  tool = null;
}

function endSteps() {
  endBlocks();
  steps = null;
}

function stepsBox() {
  if (!steps) steps = add(el("div", "item steps"));
  return steps;
}

function addStep(node) {
  node.classList.add("step");
  stepsBox().appendChild(node);
  scroll();
  return node;
}

function esc(s) {
  return s.replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
}

const FILE_REF = /^[\w@./-]+\.[A-Za-z][A-Za-z0-9]{0,7}(?::\d+)?$/;

const BARE_URL = /https?:\/\/[^\s<]+[^\s<.,;:!?)\]'"*]/g;

function shortUrl(url) {
  const plain = url.replace(/^https?:\/\//, "").replace(/\/$/, "");
  if (plain.length <= 48) return plain;
  try {
    const u = new URL(url.replace(/&amp;/g, "&"));
    const host = u.hostname.replace(/^www\./, "");
    const last = u.pathname.split("/").filter(Boolean).pop() || "";
    const tail = last.length > 36 ? `${last.slice(0, 35)}…` : last;
    return tail ? `${host}/…/${tail}` : host;
  } catch (_e) {
    return `${plain.slice(0, 47)}…`;
  }
}

function link(url, text) {
  return `<a href="${url}" title="${url}">${text}</a>`;
}

function inline(s) {
  const kept = [];
  const keep = (html) => `\u0000${kept.push(html) - 1}\u0000`;
  let t = esc(s);
  t = t.replace(/`([^`]+)`/g, (_, code) =>
    keep(FILE_REF.test(code) ? `<code><a class="file" href="#" data-path="${code}">${code}</a></code>` : `<code>${code}</code>`),
  );
  t = t.replace(/\[([^\]]+)\]\((https?:\/\/[^)\s]+)\)/g, (_, title, url) => keep(link(url, title)));
  t = t.replace(BARE_URL, (url) => keep(link(url, shortUrl(url))));
  t = t.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
  t = t.replace(/(^|[^\w*])\*([^*\s][^*]*?)\*(?![\w*])/g, "$1<em>$2</em>");
  t = t.replace(/(^|[^\w])_([^_\s][^_]*?)_(?!\w)/g, "$1<em>$2</em>");
  return t.replace(/\u0000(\d+)\u0000/g, (_, i) => kept[Number(i)]);
}

function linkify(s) {
  return esc(s).replace(BARE_URL, (url) => link(url, url));
}

function listHtml(items, from, depth) {
  let html = "";
  let i = from;
  const ordered = items[from].ordered;
  html += ordered ? "<ol>" : "<ul>";
  while (i < items.length && items[i].depth >= depth) {
    if (items[i].depth > depth) {
      const [inner, next] = listHtml(items, i, items[i].depth);
      html = /<\/li>$/.test(html) ? html.replace(/<\/li>$/, `${inner}</li>`) : html + inner;
      i = next;
      continue;
    }
    html += `<li>${inline(items[i].text)}</li>`;
    i++;
  }
  html += ordered ? "</ol>" : "</ul>";
  return [html, i];
}

function markdown(src) {
  const out = [];
  const lines = src.split("\n");
  let i = 0;
  while (i < lines.length) {
    const line = lines[i];
    if (line.startsWith("```")) {
      const body = [];
      i++;
      while (i < lines.length && !lines[i].startsWith("```")) body.push(lines[i++]);
      i++;
      out.push(`<pre><code>${esc(body.join("\n"))}</code></pre>`);
    } else if (/^\s*([-*]|\d+[.)]) /.test(line)) {
      const items = [];
      while (i < lines.length && /^\s*([-*]|\d+[.)]) /.test(lines[i])) {
        const m = lines[i++].match(/^(\s*)([-*]|\d+[.)]) (.*)$/);
        items.push({ depth: Math.floor(m[1].replace(/\t/g, "  ").length / 2), ordered: /\d/.test(m[2]), text: m[3] });
      }
      const base = Math.min(...items.map((it) => it.depth));
      for (const it of items) it.depth -= base;
      let at = 0;
      while (at < items.length) {
        const [html, next] = listHtml(items, at, 0);
        out.push(html);
        at = next;
      }
    } else if (/^#{1,6} /.test(line)) {
      out.push(`<h4>${inline(line.replace(/^#+ /, ""))}</h4>`);
      i++;
    } else if (line.trim() === "") {
      i++;
    } else {
      const para = [];
      while (
        i < lines.length &&
        lines[i].trim() !== "" &&
        !lines[i].startsWith("```") &&
        !/^\s*([-*]|\d+[.)]) /.test(lines[i]) &&
        !/^#{1,6} /.test(lines[i])
      ) {
        para.push(inline(lines[i++]));
      }
      out.push(`<p>${para.join("<br>")}</p>`);
    }
  }
  return out.join("");
}

let renderQueued = false;
function renderProse() {
  if (renderQueued) return;
  renderQueued = true;
  requestAnimationFrame(() => {
    renderQueued = false;
    if (prose) {
      prose.node.innerHTML = markdown(prose.raw);
      addCodeCopy(prose.node);
      scroll();
    }
  });
}

function setRunning(label) {
  running.hidden = !label;
  runningLabel.textContent = label || "";
  if (label) {
    log.after(running);
    scroll();
  }
}

// Manual: changes ask first, reads run. Auto: everything runs. "deny" has no switch.
let mode = null;

function renderMode() {
  modeEl.hidden = mode !== "manual" && mode !== "auto";
  modeEl.textContent = mode === "auto" ? "Auto" : "Manual";
  modeEl.classList.toggle("auto", mode === "auto");
  modeEl.title =
    mode === "auto"
      ? "Auto: everything runs without asking. Click or Shift+Tab for Manual"
      : "Manual: changes ask first, reads run. Click or Shift+Tab for Auto";
}

function toggleMode() {
  if (mode === "manual" || mode === "auto") {
    vscode.postMessage({ type: "setMode", mode: mode === "auto" ? "manual" : "auto" });
  }
}

modeEl.addEventListener("click", toggleMode);

// Background tasks still running, shown under the input box until they end.
let tasks = [];

function renderTasks() {
  tasksEl.textContent = "";
  for (const t of tasks) {
    const row = el("div", "task");
    row.appendChild(el("span", "task-dot"));
    row.appendChild(el("span", "task-label", t.label));
    row.appendChild(el("span", "task-time", secs(Date.now() - t.since)));
    const stop = el("button", "task-stop", "Stop");
    stop.type = "button";
    stop.title = `Stop task ${t.id}`;
    stop.addEventListener("click", () => vscode.postMessage({ type: "stopTask", id: t.id }));
    row.appendChild(stop);
    tasksEl.appendChild(row);
  }
}

setInterval(() => {
  if (tasks.length) renderTasks();
}, 1000);

function tick() {
  const elapsed = busy && turnStart ? secs(Date.now() - turnStart) : "";
  runningTime.textContent = elapsed ? ` · ${elapsed}` : "";
  updateStatus();
}

function setBusy(b, at) {
  busy = b;
  send.innerHTML = b ? ICON_STOP : ICON_SEND;
  send.title = b ? "Stop" : "Send";
  send.setAttribute("aria-label", send.title);
  send.classList.toggle("stop", b);
  input.placeholder = b ? "Message oxio while it works…" : "Ask oxio…";
  clearInterval(timer);
  timer = null;
  if (b) {
    turnStart = at || Date.now();
    if (!runningLabel.textContent) setRunning("Working…");
    if (!replaying) timer = setInterval(tick, 1000);
  } else {
    turnStart = 0;
    setRunning("");
  }
  tick();
}

function updateStatus() {
  modelChip.hidden = !model;
  modelChip.textContent = model;
  modelChip.title = model;
  const parts = [];
  if (busy && turnStart) parts.push(`⏱ ${secs(Date.now() - turnStart)}`);
  if (tokens.input || tokens.output) parts.push(`↑${tokens.input} ↓${tokens.output} tokens`);
  statusEl.textContent = parts.join(" · ");
}

// Steered messages are with oxio until it reports the model has them. Held ones wait here.
function renderQueue() {
  queueEl.textContent = "";
  queued.forEach((item, i) => {
    const row = el("div", "queued");
    row.appendChild(el("span", "queued-label", item.steered ? "Next step" : "Queued"));
    const names = item.files.map((f) => f.split(/[\\/]/).pop());
    row.appendChild(el("span", "queued-text", [item.text, ...names.map((n) => `📎 ${n}`)].filter(Boolean).join("  ")));
    // A steered message is already with oxio, so only a held one can be taken back.
    if (!item.steered) {
      const x = el("button", "queued-x", "×");
      x.title = "Remove from queue";
      x.type = "button";
      x.addEventListener("click", () => {
        queued.splice(i, 1);
        renderQueue();
      });
      row.appendChild(x);
    }
    queueEl.appendChild(row);
  });
}

// A message with files waits for the turn to end, because files are read when a turn
// starts. It also waits while a steered message has not arrived yet, or it could land in
// the middle of the turn that message starts.
function sendNextQueued() {
  if (busy || replaying || queued.some((q) => q.steered)) return;
  const at = queued.findIndex((q) => !q.steered);
  if (at < 0) return;
  const [item] = queued.splice(at, 1);
  renderQueue();
  vscode.postMessage({ type: "prompt", text: item.text, files: item.files });
}

function steer(text) {
  queued.push({ text, files: [], steered: true });
  renderQueue();
  vscode.postMessage({ type: "steer", text });
}

// oxio also enforces this when the message arrives (intake::MAX_FILES).
const MAX_ATTACH = 10;
let attachments = [];
let attachNotes = [];

// Keeps what still fits under the cap and notes the rest.
function capped(list) {
  const room = Math.max(MAX_ATTACH - attachments.length, 0);
  if (list.length > room) {
    attachNotes.push(`Up to ${MAX_ATTACH} files per message. ${list.length - room} not added.`);
  }
  return list.slice(0, room);
}

function renderAttachments() {
  attachEl.textContent = "";
  for (const n of attachNotes) attachEl.appendChild(el("div", "attachment-note", n));
  attachments.forEach((a, i) => {
    const chip = el("span", "attachment");
    chip.title = a.path;
    chip.appendChild(el("span", "attachment-name", `📎 ${a.name}`));
    const x = el("button", "attachment-x", "×");
    x.type = "button";
    x.title = "Remove";
    x.addEventListener("click", () => {
      attachments.splice(i, 1);
      renderAttachments();
    });
    chip.appendChild(x);
    attachEl.appendChild(chip);
  });
}

function addAttachments(files, refused) {
  attachNotes.push(...(refused || []));
  const fresh = files.filter((f) => !attachments.some((a) => a.path === f.path));
  attachments.push(...capped(fresh));
  renderAttachments();
  input.focus();
}

function sendBytes(files) {
  attachNotes = [];
  const fits = capped(files);
  renderAttachments();
  for (const f of fits) {
    const reader = new FileReader();
    reader.onload = () =>
      vscode.postMessage({ type: "dropBytes", name: f.name || "pasted.png", data: String(reader.result).split(",")[1] || "" });
    reader.readAsDataURL(f);
  }
}

function onContext(m) {
  ctxChip.hidden = !m.file;
  if (!m.file) return;
  const name = m.file.split(/[\\/]/).pop();
  ctxChip.textContent = m.lines ? `${name} : ${m.lines}` : name;
  ctxChip.classList.toggle("on", !!m.lines);
  ctxChip.title = m.lines ? `Lines ${m.lines} of ${m.file} go with your next message` : `${m.file} (select lines to send them)`;
}

function grow() {
  input.style.height = "auto";
  input.style.height = `${Math.min(input.scrollHeight, 200)}px`;
}

function note(text, cls) {
  endSteps();
  add(el("div", `item note ${cls || ""}`, text));
}

function toolStep(summary) {
  const node = el("div", "tool");
  node.dataset.summary = summary;
  const colon = summary.indexOf(": ");
  const space = summary.indexOf(" ");
  const cut = colon > 0 ? colon : space;
  const name = cut > 0 ? summary.slice(0, cut) : summary;
  const arg = cut > 0 ? summary.slice(cut + (colon > 0 ? 2 : 1)) : "";
  const head = el("div", "tool-head");
  head.appendChild(el("span", "tool-name", name));
  if (arg) {
    const a = el("span", "tool-arg");
    a.innerHTML = FILE_REF.test(arg) ? `<a class="file" href="#" data-path="${esc(arg)}">${esc(arg)}</a>` : linkify(arg);
    head.appendChild(a);
  }
  node.appendChild(head);
  return node;
}

function toolOutput(node) {
  let out = node.querySelector(".out-lines");
  if (!out) {
    const box = el("div", "out");
    box.appendChild(el("span", "out-label", "OUT"));
    out = el("div", "out-lines");
    box.appendChild(out);
    box.title = "Click to expand or collapse";
    box.addEventListener("click", (e) => {
      if (!e.target.closest("a")) box.classList.toggle("open");
    });
    node.appendChild(box);
  }
  return out;
}

function onNotice(m) {
  for (const raw of m.text.split("\n")) {
    const t = raw.trimStart();
    if (t.startsWith("→ ")) {
      endBlocks();
      tool = addStep(toolStep(t.slice(2)));
      tool.classList.add("running");
    } else if (t.startsWith("✓ ") || t.startsWith("✗ ")) {
      const ok = t.startsWith("✓");
      const summary = t.slice(2);
      // An approval card between the start and the result ends the timeline block, so the
      // running step is looked up by its summary rather than assumed to be the latest.
      const started = [...log.querySelectorAll(".tool.running")].reverse().find((n) => n.dataset.summary === summary);
      prose = null;
      finishThinking();
      tool = started || addStep(toolStep(summary));
      tool.classList.remove("running");
      tool.classList.add(ok ? "ok" : "failed");
    } else if (t.startsWith("⎿ ")) {
      if (tool) {
        toolOutput(tool).insertAdjacentHTML("beforeend", `<div>${linkify(t.slice(2))}</div>`);
        scroll();
      } else {
        note(t.slice(2));
      }
    } else if (t) {
      note(t, m.level === "warn" ? "warn" : "");
    }
  }
}

function onApproval(m) {
  endSteps();
  setRunning("");
  const card = el("div", "item approval");
  card.dataset.id = m.id;
  card.tabIndex = -1;
  card.appendChild(el("div", "approval-head", `Allow ${m.summary}?`));
  if (m.diff && m.diff.length) {
    const pre = el("pre", "diff");
    for (const [kind, line] of m.diff) {
      const cls = kind === "+" ? "add" : kind === "-" ? "del" : kind === "#" ? "hunk" : "ctx";
      const prefix = kind === "+" || kind === "-" ? kind : " ";
      pre.appendChild(el("div", cls, `${prefix} ${line}`));
    }
    card.appendChild(pre);
  }
  const decide = (decision) => vscode.postMessage({ type: "approve", id: m.id, decision });
  const choices = el("div", "approval-buttons");
  const options = [
    ["Allow", "once"],
    ["Deny", "deny"],
  ].map(([label, decision], i) => {
    const b = el("button", "option");
    b.type = "button";
    b.appendChild(el("span", "option-key", String(i + 1)));
    b.appendChild(el("span", "", label));
    b.addEventListener("click", () => decide(decision));
    choices.appendChild(b);
    return { b, decision };
  });
  const instead = el("input", "own-answer");
  instead.placeholder = "Tell oxio what to do instead, then Enter";
  instead.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && instead.value.trim()) {
      steer(instead.value.trim());
      decide("deny");
    } else if (e.key === "Escape") {
      card.focus();
    }
  });
  choices.appendChild(instead);
  choices.appendChild(el("div", "approval-hint", "1 or 2 to choose · ↑↓ and Enter · Esc denies · typing below queues a message"));
  card.appendChild(choices);
  add(card);
  pendingApproval = { id: m.id, options, sel: 0, decide, card };
  highlight();
  // Taking focus mid-sentence would turn the user's next Enter or "1" into an Allow.
  if (!replaying && !isTyping()) card.focus();
}

function isTyping() {
  return /^(INPUT|TEXTAREA)$/.test(document.activeElement?.tagName || "");
}

function highlight() {
  if (!pendingApproval) return;
  pendingApproval.options.forEach((o, i) => o.b.classList.toggle("selected", i === pendingApproval.sel));
}

function onDecided(m) {
  if (pendingApproval && pendingApproval.id === m.id) pendingApproval = null;
  const card = log.querySelector(`.approval[data-id="${m.id}"]`);
  if (!card) return;
  const choices = card.querySelector(".approval-buttons");
  const allowed = m.decision !== "deny";
  choices?.replaceWith(el("div", allowed ? "decided ok" : "decided fail", allowed ? "Allowed" : "Denied"));
  if (allowed) setRunning("Working…");
  if (!replaying) input.focus();
}

function onQuestion(m) {
  endSteps();
  setRunning("");
  const card = el("div", "item question");
  card.dataset.id = m.id;
  card.appendChild(el("div", "approval-head", m.question));
  const answers = el("div", "approval-buttons");
  const answer = (text) => vscode.postMessage({ type: "answer", id: m.id, text });
  for (const opt of m.options || []) {
    const b = el("button", "secondary", opt);
    b.addEventListener("click", () => answer(opt));
    answers.appendChild(b);
  }
  const own = el("input", "own-answer");
  own.placeholder = "Your answer, then Enter";
  own.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && own.value.trim()) answer(own.value.trim());
  });
  const skip = el("button", "secondary", "Skip");
  skip.addEventListener("click", () => answer(null));
  answers.appendChild(own);
  answers.appendChild(skip);
  card.appendChild(answers);
  add(card);
  if (!replaying) own.focus();
}

function onAnswered(m) {
  const card = log.querySelector(`.question[data-id="${m.id}"]`);
  card?.querySelector(".approval-buttons")?.replaceWith(el("div", "decided", m.text === null ? "Skipped" : `↳ ${m.text}`));
  setRunning("Working…");
}

function handle(m) {
  switch (m.type) {
    case "ready":
      model = m.model || m.provider;
      mode = m.mode || null;
      renderMode();
      updateStatus();
      break;
    case "mode":
      mode = m.mode;
      renderMode();
      break;
    case "model":
      model = m.model || m.provider;
      updateStatus();
      note(`config changed → ${m.provider} · ${m.model}`);
      break;
    case "updated": {
      endSteps();
      const row = el("div", "item note updated", "oxio was updated. Reload to use the new version, this conversation carries on. ");
      const b = el("button", "inline-btn", "Reload");
      b.type = "button";
      b.addEventListener("click", () => vscode.postMessage({ type: "reloadWindow" }));
      row.appendChild(b);
      add(row);
      break;
    }
    case "context":
      onContext(m);
      break;
    case "attached":
      addAttachments(m.files || [], m.refused);
      break;
    case "user":
    case "user_arrived": {
      if (m.type === "user_arrived") {
        const i = queued.findIndex((q) => q.steered && q.text === m.text);
        const first = queued.findIndex((q) => q.steered);
        if (i >= 0 || first >= 0) queued.splice(i >= 0 ? i : first, 1);
        renderQueue();
      }
      endSteps();
      dayDivider(m.at);
      turnAnswer = [];
      const wrap = el("div", "item user-wrap");
      wrap.appendChild(el("div", "stamp", clock(m.at)));
      const node = el("div", "user");
      node.appendChild(el("div", "user-text", m.text));
      if (m.chip) node.appendChild(el("div", "chip", m.chip));
      if (m.files && m.files.length) node.appendChild(el("div", "chip", m.files.map((f) => `📎 ${f}`).join("  ")));
      wrap.appendChild(node);
      add(wrap);
      // A message joining a running turn keeps that turn's clock.
      if (m.type === "user" || !busy) setBusy(true, m.at);
      break;
    }
    case "recent":
      renderRecent(m.items || []);
      break;
    case "history":
      for (const h of m.messages || []) {
        if (h.role === "user") {
          const wrap = el("div", "item user-wrap");
          const node = el("div", "user");
          node.appendChild(el("div", "user-text", h.text));
          wrap.appendChild(node);
          add(wrap);
        } else if (h.role === "assistant") {
          endSteps();
          const node = add(el("div", "item prose"));
          node.innerHTML = markdown(h.text);
          addCodeCopy(node);
        } else {
          note(h.text.split("\n")[0]);
        }
      }
      if ((m.messages || []).length) note("Earlier conversation above. New messages continue it.");
      prose = null;
      syncWelcome();
      break;
    case "tasks":
      tasks = (m.running || []).map((t) => ({ id: t.id, label: t.label, since: (m.at || Date.now()) - t.secs * 1000 }));
      renderTasks();
      break;
    case "task_done":
      endSteps();
      dayDivider(m.at);
      add(el("div", "item note task-done", m.line));
      // A task finishing while idle starts a turn. During one it joins at the next step.
      if (!busy) setBusy(true, m.at);
      break;
    case "text":
      if (!prose) {
        endSteps();
        prose = { raw: "", node: add(el("div", "item prose")) };
        turnAnswer.push(prose);
      }
      prose.raw += m.text;
      renderProse();
      break;
    case "thinking":
      if (!thinking) {
        prose = null;
        tool = null;
        const d = el("details", "thinking");
        const summary = el("summary", "", "Thinking…");
        d.appendChild(summary);
        const text = el("div", "thinking-text");
        d.appendChild(text);
        addStep(d).classList.add("running");
        thinking = { node: d, text, summary, start: m.at || Date.now(), last: m.at || Date.now() };
      }
      thinking.text.textContent += m.text;
      thinking.last = m.at || Date.now();
      break;
    case "notice":
      onNotice(m);
      break;
    case "agent":
      prose = null;
      finishThinking();
      addStep(el("div", "agent-line", `${m.agent}: ${m.text}`));
      break;
    case "usage":
      tokens.input += m.input || 0;
      tokens.output += m.output || 0;
      updateStatus();
      break;
    case "approval":
      onApproval(m);
      break;
    case "decided":
      onDecided(m);
      break;
    case "question":
      onQuestion(m);
      break;
    case "answered":
      onAnswered(m);
      break;
    case "turn_end": {
      const answer = turnAnswer
        .map((p) => p.raw.trim())
        .filter(Boolean)
        .join("\n\n");
      if (prose) {
        prose.node.innerHTML = markdown(prose.raw);
        addCodeCopy(prose.node);
      }
      for (const n of log.querySelectorAll(".step.running")) {
        n.classList.remove("running");
        n.classList.add("stopped");
        const name = n.querySelector(".tool-name");
        if (name) name.textContent += " (stopped)";
      }
      endSteps();
      if (answer) answerActions(answer);
      turnAnswer = [];
      if (m.error) note(m.error, "fail");
      pendingApproval = null;
      setBusy(false);
      sendNextQueued();
      break;
    }
    case "error":
      note(m.message, "fail");
      break;
    case "exit":
      note(`oxio stopped${m.code !== null ? ` (exit ${m.code})` : ""}${m.stderr ? `: ${m.stderr}` : ""}`, "fail");
      setBusy(false);
      break;
    case "cleared":
      log.textContent = "";
      endSteps();
      tokens = { input: 0, output: 0 };
      lastDay = "";
      turnAnswer = [];
      queued = [];
      tasks = [];
      renderTasks();
      pendingApproval = null;
      renderQueue();
      setBusy(false);
      syncWelcome();
      break;
    case "replay":
      log.textContent = "";
      endSteps();
      lastDay = "";
      turnAnswer = [];
      tokens = { input: 0, output: 0 };
      pendingApproval = null;
      replaying = true;
      for (const item of m.items) handle(item);
      replaying = false;
      setBusy(busy, turnStart);
      syncWelcome();
      break;
  }
}

window.addEventListener("message", (e) => handle(e.data));

function submitInput() {
  const text = input.value.trim();
  const files = attachments.map((a) => a.path);
  if (!text && !files.length) return;
  input.value = "";
  grow();
  attachments = [];
  attachNotes = [];
  renderAttachments();
  if (busy) {
    if (files.length) queued.push({ text, files, steered: false });
    else steer(text);
    renderQueue();
  } else {
    vscode.postMessage({ type: "prompt", text, files });
  }
}

document.getElementById("attach").addEventListener("click", () => {
  attachNotes = [];
  vscode.postMessage({ type: "pickFiles" });
});

document.addEventListener("dragover", (e) => {
  e.preventDefault();
  document.body.classList.add("dragging");
});

document.addEventListener("dragleave", (e) => {
  if (!e.relatedTarget) document.body.classList.remove("dragging");
});

document.addEventListener("drop", (e) => {
  e.preventDefault();
  document.body.classList.remove("dragging");
  const dt = e.dataTransfer;
  const uris = (dt.getData("application/vnd.code.uri-list") || dt.getData("text/uri-list") || "")
    .split(/\r?\n/)
    .map((u) => u.trim())
    .filter((u) => u && !u.startsWith("#"));
  if (uris.length) {
    attachNotes = [];
    vscode.postMessage({ type: "dropUris", uris: capped(uris) });
    renderAttachments();
  }
  else if (dt.files && dt.files.length) sendBytes([...dt.files]);
});

input.addEventListener("paste", (e) => {
  const files = [...(e.clipboardData?.files || [])];
  if (files.length) {
    e.preventDefault();
    sendBytes(files);
  }
});

document.getElementById("composer").addEventListener("submit", (e) => {
  e.preventDefault();
  if (busy) vscode.postMessage({ type: "cancel" });
  else submitInput();
});

input.addEventListener("input", grow);

const palette = document.getElementById("palette");
const REPO = "https://github.com/limkcreply/oxio";
const COMMANDS = [
  { name: "attach", label: "Attach file", group: "Context", run: () => vscode.postMessage({ type: "pickFiles" }) },
  { name: "new", label: "New chat", group: "Context", run: () => vscode.postMessage({ type: "new" }) },
  {
    name: "mode",
    label: () => (mode === "auto" ? "Switch to Manual approval" : "Switch to Auto approval"),
    group: "Approval",
    when: () => mode === "manual" || mode === "auto",
    run: toggleMode,
  },
  ...["off", "low", "medium", "high", "max", "default"].map((level) => ({
    name: "effort",
    label: `Effort: ${level}`,
    group: "Effort",
    run: () => vscode.postMessage({ type: "setEffort", level }),
  })),
  { name: "config", label: "Open config.toml", group: "Settings", run: () => vscode.postMessage({ type: "openConfig" }) },
  { name: "help", label: "Help docs", group: "Support", run: () => vscode.postMessage({ type: "openExternal", url: `${REPO}/tree/main/docs` }) },
  { name: "report", label: "Report a problem", group: "Support", run: () => vscode.postMessage({ type: "openExternal", url: `${REPO}/issues/new` }) },
];
let paletteSel = 0;
let paletteClosedOn = null;

function labelOf(c) {
  return typeof c.label === "function" ? c.label() : c.label;
}

function paletteMatches() {
  const v = input.value;
  if (!v.startsWith("/") || /\s/.test(v) || v === paletteClosedOn) return [];
  const q = v.slice(1).toLowerCase();
  const live = COMMANDS.filter((c) => !c.when || c.when());
  const keys = (c) => [c.name, labelOf(c).toLowerCase()];
  const starts = live.filter((c) => keys(c).some((s) => s.startsWith(q)));
  const contains = live.filter((c) => !starts.includes(c) && keys(c).some((s) => s.includes(q)));
  return [...starts, ...contains];
}

function renderPalette() {
  const items = paletteMatches();
  palette.hidden = items.length === 0;
  palette.textContent = "";
  paletteSel = Math.min(paletteSel, Math.max(items.length - 1, 0));
  items.forEach((c, i) => {
    const row = el("div", i === paletteSel ? "cmd selected" : "cmd");
    row.setAttribute("role", "option");
    row.appendChild(el("span", "cmd-label", labelOf(c)));
    row.appendChild(el("span", "cmd-group", c.group));
    row.addEventListener("mousedown", (e) => {
      e.preventDefault();
      runPalette(c);
    });
    palette.appendChild(row);
  });
}

function runPalette(c) {
  input.value = "";
  paletteSel = 0;
  paletteClosedOn = null;
  grow();
  renderPalette();
  c.run();
}

function paletteKey(e) {
  if (palette.hidden) return false;
  const items = paletteMatches();
  if (!items.length) return false;
  if (e.key === "ArrowDown" || e.key === "ArrowUp") {
    paletteSel = (paletteSel + (e.key === "ArrowDown" ? 1 : items.length - 1)) % items.length;
    renderPalette();
  } else if ((e.key === "Enter" && !e.shiftKey && !e.isComposing) || (e.key === "Tab" && !e.shiftKey)) {
    runPalette(items[paletteSel]);
  } else if (e.key === "Escape") {
    paletteClosedOn = input.value;
    renderPalette();
  } else {
    return false;
  }
  e.preventDefault();
  return true;
}

input.addEventListener("input", () => {
  paletteSel = 0;
  renderPalette();
});

input.addEventListener("keydown", (e) => {
  if (paletteKey(e)) return;
  if (e.key === "Tab" && e.shiftKey) {
    e.preventDefault();
    toggleMode();
    return;
  }
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
    e.preventDefault();
    submitInput();
  }
});

// Keys for a pending approval, unless the user is typing in a text field.
document.addEventListener("keydown", (e) => {
  if (!pendingApproval || isTyping()) return;
  const p = pendingApproval;
  if (e.key === "1" || e.key === "2") {
    e.preventDefault();
    p.decide(p.options[Number(e.key) - 1].decision);
  } else if (e.key === "ArrowDown" || e.key === "ArrowUp") {
    e.preventDefault();
    p.sel = (p.sel + (e.key === "ArrowDown" ? 1 : p.options.length - 1)) % p.options.length;
    highlight();
  } else if (e.key === "Enter") {
    e.preventDefault();
    p.decide(p.options[p.sel].decision);
  } else if (e.key === "Escape") {
    e.preventDefault();
    p.decide("deny");
  }
});

log.addEventListener("click", (e) => {
  const a = e.target.closest("a");
  if (!a) return;
  e.preventDefault();
  if (a.classList.contains("file")) vscode.postMessage({ type: "open", path: a.dataset.path });
  else if (a.href) vscode.postMessage({ type: "openExternal", url: a.href });
});

vscode.postMessage({ type: "loaded" });
input.focus();
