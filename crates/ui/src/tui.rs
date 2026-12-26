//! The oxio TUI - a full-screen ratatui frontend (from zero, not the legacy
//! line REPL): an async event loop over
//! (a) crossterm key events, (b) the model stream, and (c) a frame tick that
//! drives the live in-turn indicator. Regions: transcript · indicator · framed
//! composer · persistent bottom status bar.
//!
//! This is Phases 1–2 of `UIUX-BUILD.md`: app shell + turn streaming + the live
//! `working… (elapsed · ↓tokens)` indicator + the status bar (model · ctx% bar ·
//! tokens · cost · cwd). Markdown/diff render, themes, and the composer popups are
//! later phases; nothing here is faked.

use std::io::Stdout;
use std::sync::Arc;
use std::time::{Duration, Instant};

use crossterm::event::{
    DisableBracketedPaste, DisableFocusChange, EnableBracketedPaste, EnableFocusChange, Event,
    EventStream, KeyCode, KeyEventKind, KeyModifiers,
};
use crossterm::terminal::{disable_raw_mode, enable_raw_mode};
use futures::StreamExt;
use ratatui::backend::CrosstermBackend;
use ratatui::buffer::Buffer;
use ratatui::layout::{Constraint, Direction, Layout};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Borders, Paragraph, Widget};
use ratatui::{Terminal, TerminalOptions, Viewport};

use std::collections::BTreeMap;

use tokio_util::sync::CancellationToken;

use oxio_core::{Ctx, Inbound, Kernel, NoticeLevel, StreamEvent, StreamSink};

use crate::{IMAGE_MARKER_CLOSE, IMAGE_MARKER_OPEN};
use config::{Config, RateCfg};
use safety::{ApprovalRequest, Approver, Decision, SnapshotStore};
use tokio::sync::oneshot;

use crate::cost_usd;

/// A pending approval request handed from a tool call to the UI loop.
type ApprovalMsg = (ApprovalRequest, oneshot::Sender<Decision>);

/// Approver that runs inside the tool call but delegates the y/a/N decision to the
/// TUI event loop over a channel - because a raw-mode TUI can't do a blocking
/// `stdin().read_line` like `StdinApprover`. Sends the request, awaits the reply.
struct TuiApprover {
    tx: tokio::sync::mpsc::UnboundedSender<ApprovalMsg>,
}

#[async_trait::async_trait]
impl Approver for TuiApprover {
    async fn approve(&self, req: &ApprovalRequest) -> Decision {
        let (resp_tx, resp_rx) = oneshot::channel();
        if self.tx.send((req.clone(), resp_tx)).is_err() {
            return Decision::Deny; // UI gone
        }
        resp_rx.await.unwrap_or(Decision::Deny)
    }
}

type Term = Terminal<CrosstermBackend<Stdout>>;

/// A finished transcript line with a role-derived style.
struct Row {
    text: String,
    style: Style,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Part {
    Banner,
    Prompt,
    Thinking,
    Prose,
    Tool,
    Approval,
    Question,
    Note,
}

impl Part {
    fn continues(self) -> bool {
        !matches!(self, Part::Prompt | Part::Tool)
    }
}

/// Blank lines between blocks come only from here. A blank line pushed at the start of
/// a block or after another blank is dropped, so pushing one to make space does nothing.
struct Spacer {
    part: Option<Part>,
    gap_due: bool,
    last_blank: bool,
}

impl Spacer {
    fn new() -> Self {
        Spacer {
            part: None,
            gap_due: true,
            last_blank: false,
        }
    }

    fn begin(&mut self, part: Part) {
        if self.part == Some(part) && part.continues() {
            return;
        }
        self.part = Some(part);
        self.gap_due = true;
    }

    fn admit(&mut self, blank: bool) -> Option<bool> {
        if blank {
            if self.last_blank || self.gap_due {
                return None;
            }
            self.last_blank = true;
            return Some(false);
        }
        let gap = self.gap_due && !self.last_blank;
        self.gap_due = false;
        self.last_blank = false;
        Some(gap)
    }
}

fn hanging_indent(text: &str) -> usize {
    let lead = text.chars().take_while(|c| *c == ' ').count();
    let mut rest = text.chars().skip(lead);
    match (rest.next(), rest.next()) {
        (Some('⎿' | '✓' | '✗' | '→' | '↳' | '?' | '❯' | '-' | '*' | '•' | '+'), Some(' ')) => {
            lead + 2
        }
        _ => lead,
    }
}

/// `[title](https://…)` becomes `title (https://…)` before wrapping, so a link split
/// across rows still reads, and the terminal can still detect the URL.
fn unlink(text: &str) -> std::borrow::Cow<'_, str> {
    if !text.contains("](http") {
        return std::borrow::Cow::Borrowed(text);
    }
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(open) = rest.find('[') {
        let after = &rest[open + 1..];
        let link = after.find("](").and_then(|mid| {
            let url_part = &after[mid + 2..];
            let close = url_part.find(')')?;
            let url = &url_part[..close];
            let title = &after[..mid];
            (url.starts_with("http") && !title.contains('['))
                .then(|| (title, url, mid + 2 + close + 1))
        });
        match link {
            Some((title, url, used)) => {
                out.push_str(&rest[..open]);
                out.push_str(&format!("{title} ({url})"));
                rest = &after[used..];
            }
            None => {
                out.push_str(&rest[..=open]);
                rest = after;
            }
        }
    }
    out.push_str(rest);
    std::borrow::Cow::Owned(out)
}

fn wrap_hanging(text: &str, width: usize) -> Vec<String> {
    let first = wrap_text(text, width);
    let indent = hanging_indent(text);
    if first.len() == 1 || indent == 0 || indent * 2 >= width {
        return first;
    }
    let head = first[0].clone();
    let rest: String = text.chars().skip(head.chars().count()).collect();
    let pad = " ".repeat(indent);
    let mut out = vec![head];
    out.extend(
        wrap_text(rest.trim_start(), width - indent)
            .into_iter()
            .map(|r| format!("{pad}{r}")),
    );
    out
}

/// The sink handed to `run_turn`: forwards every stream event to the UI loop.
struct TuiSink {
    tx: tokio::sync::mpsc::UnboundedSender<StreamEvent>,
}

#[async_trait::async_trait]
impl StreamSink for TuiSink {
    async fn send(&self, ev: StreamEvent) {
        let _ = self.tx.send(ev);
    }
}

/// Word-wrap `text` to `width` columns for the transcript: greedy, hard-breaking a
/// word longer than `width`. Char-count based (matches ratatui for the ASCII/BMP
/// content the transcript holds; a wide-char line clips rather than wraps). Wrapping
/// here - instead of Paragraph's own wrap - makes the rendered row count EXACT so the
/// scroll offset never drifts into blank space. Always returns at least one row.
fn wrap_text(text: &str, width: usize) -> Vec<String> {
    if width == 0 {
        return vec![text.to_string()];
    }
    let mut out: Vec<String> = Vec::new();
    let mut line = String::new();
    let mut w = 0usize;
    for word in text.split_inclusive(' ') {
        let wlen = word.chars().count();
        if wlen > width {
            // Hard-break a word longer than the pane: flush, then chunk by width.
            if w > 0 {
                out.push(std::mem::take(&mut line));
                w = 0;
            }
            for ch in word.chars() {
                if w == width {
                    out.push(std::mem::take(&mut line));
                    w = 0;
                }
                line.push(ch);
                w += 1;
            }
        } else {
            if w + wlen > width && w > 0 {
                out.push(std::mem::take(&mut line));
                w = 0;
            }
            line.push_str(word);
            w += wlen;
        }
    }
    out.push(line);
    out
}

/// Elapsed seconds, compact: `0s`, `59s`, `1m 00s`, `1h 02m 03s`.
fn fmt_elapsed(secs: u64) -> String {
    if secs < 60 {
        format!("{secs}s")
    } else if secs < 3600 {
        format!("{}m {:02}s", secs / 60, secs % 60)
    } else {
        format!(
            "{}h {:02}m {:02}s",
            secs / 3600,
            (secs % 3600) / 60,
            secs % 60
        )
    }
}

// A comet tracing a figure-8 (vertical infinity) through one braille cell: each frame is
// the leading dot plus the previous two positions, so a short tail trails along the path.
const SPINNER: [&str; 8] = ["⠣", "⠋", "⠙", "⠜", "⡔", "⣄", "⣠", "⢢"];

/// Height of the inline viewport (the drawn composer block at the bottom). The
/// conversation itself lives in the terminal's native scrollback, so this stays small.
/// Fixed for now - dynamic height would need a custom terminal.
const VIEWPORT_H: u16 = 8;

/// Route attached images through the cloud vision provider: describe them, fold the
/// description into the user's text, and re-run the turn text-only against the local
/// model. Used both proactively (local model declared no vision) and reactively (it
/// errored on the image). Announced via notices, never silent.
async fn vision_route(
    kernel: &Arc<Kernel>,
    sink: &TuiSink,
    vp: &Arc<dyn oxio_core::Provider>,
    vm: &str,
    images: &[String],
    base_text: &str,
    ctx: &Ctx,
) {
    let q = "Describe these image(s) in detail for a coding assistant.";
    match crate::describe_images(vp, vm, images, q, ctx).await {
        Ok(desc) => {
            let folded = format!(
                "{base_text}\n\n[Vision model {vm} description of the attached image(s):]\n{desc}"
            );
            if let Err(e) = kernel.run_turn(folded, ctx, sink).await {
                sink.send(StreamEvent::Notice {
                    level: NoticeLevel::Warn,
                    text: format!("vision fallback re-run failed: {e}"),
                })
                .await;
            }
        }
        Err(e) => {
            sink.send(StreamEvent::Notice {
                level: NoticeLevel::Warn,
                text: format!("vision provider failed: {e}"),
            })
            .await;
        }
    }
}

/// Set the terminal tab/window title (OSC 0). Out-of-band from the ratatui grid so
/// it is safe to emit mid-session; lets the tab show working/idle.
fn set_terminal_title(title: &str) {
    use std::io::Write;
    let mut out = std::io::stdout();
    let _ = write!(out, "\x1b]0;{title}\x07");
    let _ = out.flush();
}

/// Image extensions oxio recognizes when a file is dropped/pasted into the
/// composer. Matches the wire adapters' supported media types.
const IMAGE_EXTS: [&str; 5] = ["png", "jpg", "jpeg", "gif", "webp"];

/// A paste at/above either bound collapses to a `[pasted #N +M lines]` chip; below it the text
/// inserts inline.
const PASTE_COLLAPSE_LINES: usize = 20;
const PASTE_COLLAPSE_BYTES: usize = 2000;

/// Window for the double-Esc "clear the composer" gesture: a second Esc within this of the first
/// clears, so a single stray Esc never wipes a draft.
const ESC_CLEAR_WINDOW: Duration = Duration::from_millis(1000);

/// A slash command: name, argument hint, and one-line description. Kept in sync with `/help` and
/// the command match.
struct SlashCmd {
    name: &'static str,
    args: &'static str,
    #[allow(dead_code)]
    desc: &'static str,
}

const SLASH_CMDS: &[SlashCmd] = &[
    SlashCmd {
        name: "model",
        args: "[model]",
        desc: "Pick or manage the model and endpoints",
    },
    SlashCmd {
        name: "mcp",
        args: "[add|connect|remove]",
        desc: "Manage MCP servers",
    },
    SlashCmd {
        name: "think",
        args: "on|off|auto",
        desc: "Toggle model thinking/reasoning",
    },
    SlashCmd {
        name: "remember",
        args: "[global] <fact>",
        desc: "Save a durable fact to memory",
    },
    SlashCmd {
        name: "compact",
        args: "",
        desc: "Summarize the session to reclaim context",
    },
    SlashCmd {
        name: "undo",
        args: "",
        desc: "Revert the last file write",
    },
    SlashCmd {
        name: "stop",
        args: "<task>",
        desc: "Stop a background task or agent",
    },
    SlashCmd {
        name: "open",
        args: "[title]",
        desc: "Reopen the last rendered page",
    },
    SlashCmd {
        name: "suggest",
        args: "",
        desc: "Toggle ghost next-prompt suggestions",
    },
    SlashCmd {
        name: "imageQ",
        args: "low|medium|high",
        desc: "Set generated-image quality",
    },
    SlashCmd {
        name: "clear",
        args: "",
        desc: "Clear the screen and scrollback",
    },
    SlashCmd {
        name: "help",
        args: "",
        desc: "List commands and keys",
    },
    SlashCmd {
        name: "quit",
        args: "",
        desc: "Exit oxio",
    },
];

/// The registered command whose name exactly equals the composer's first token (no leading '/'),
/// or `None`. Used to highlight a valid command and show its argument hint.
fn slash_exact(first_token: &str) -> Option<&'static SlashCmd> {
    SLASH_CMDS.iter().find(|c| c.name == first_token)
}

/// Visual rows the input occupies when wrapped to `content_w` columns.
fn composer_visual_rows(input: &str, content_w: usize) -> usize {
    let w = content_w.max(1);
    input
        .split('\n')
        .map(|l| l.chars().count().max(1).div_ceil(w))
        .sum::<usize>()
        .max(1)
}

/// Wrap the input into visual rows at the inner width, each prefixed ("❯ " on the first row, "  "
/// after), and locate the caret: returns (rows, caret_row, caret_col) with caret_col including the
/// 2-col prefix.
fn wrap_composer(
    input: &str,
    cursor: usize,
    inner_w: usize,
    accent: Style,
) -> (Vec<Line<'static>>, u16, u16) {
    let content_w = inner_w.saturating_sub(2).max(1); // 2 cols for the prompt/indent
    let mut lines: Vec<Line<'static>> = Vec::new();
    let mut caret = (0u16, 2u16);
    let mut base = 0usize; // byte offset at the start of the current logical line
    for logical in input.split('\n') {
        let chars: Vec<char> = logical.chars().collect();
        let start_byte = base;
        let end_byte = base + logical.len();
        let caret_here = cursor >= start_byte && cursor <= end_byte;
        let caret_off = if caret_here {
            logical[..(cursor - start_byte).min(logical.len())]
                .chars()
                .count()
        } else {
            0
        };
        let mut i = 0usize;
        loop {
            let end = (i + content_w).min(chars.len());
            let chunk: String = chars[i..end].iter().collect();
            let prefix = if lines.is_empty() { "❯ " } else { "  " };
            lines.push(Line::from(vec![
                Span::styled(prefix, accent),
                Span::raw(chunk),
            ]));
            if caret_here && caret_off >= i && (caret_off < end || end == chars.len()) {
                caret = ((lines.len() - 1) as u16, 2 + (caret_off - i) as u16);
            }
            if end >= chars.len() {
                break;
            }
            i = end;
        }
        base = end_byte + 1; // +1 for the '\n'
    }
    (lines, caret.0, caret.1)
}

fn expand_pastes(text: &str, pastes: &[(String, String)]) -> String {
    pastes.iter().fold(text.to_string(), |t, (marker, full)| {
        t.replace(marker, full)
    })
}

/// Whether a paste is large enough to collapse to a chip (vs insert inline).
fn should_collapse_paste(s: &str) -> bool {
    s.lines().count().max(1) >= PASTE_COLLAPSE_LINES || s.len() >= PASTE_COLLAPSE_BYTES
}

/// Normalize a pasted/dropped path the way a terminal delivers it, then confirm it
/// is an image that exists. Strip wrapping quotes,
/// resolve a `file://` URL, and un-escape a single backslash-escaped path (macOS
/// drag-drop escapes spaces as `\ `). Returns the absolute path string if - and only
/// if - the result is one existing file with an image extension; otherwise `None`,
/// so ordinary pasted text falls through untouched.
/// Parse ONE filesystem path out of dropped/pasted/typed text - strips wrapping quotes, a
/// `file://` URL, and shell-escaped spaces. Returns the candidate only if the WHOLE token
/// is a single path (not a phrase); existence + kind are the caller's to check. Shared by
/// the paste-time image capture and the submit-time file intake.
fn parse_dropped_path(pasted: &str) -> Option<String> {
    parse_dropped_path_on(pasted, cfg!(windows))
}

/// `windows`: `\` is the path separator there, not an escape, and terminals quote a
/// path with spaces instead of escaping it.
fn parse_dropped_path_on(pasted: &str, windows: bool) -> Option<String> {
    let s = pasted.trim();
    if s.is_empty() {
        return None;
    }
    // Strip a single pair of wrapping quotes.
    let unquoted = s
        .strip_prefix('"')
        .and_then(|x| x.strip_suffix('"'))
        .or_else(|| s.strip_prefix('\'').and_then(|x| x.strip_suffix('\'')))
        .unwrap_or(s);
    // file:// URL → path (decode %20 → space only; that covers the common case).
    let candidate = if let Some(rest) = unquoted.strip_prefix("file://") {
        // Drop an optional host segment before the leading '/'.
        let path = rest.find('/').map(|i| &rest[i..]).unwrap_or(rest);
        // file:///C:/x on Windows leaves a "/" before the drive letter.
        let path = match path.strip_prefix('/') {
            Some(p) if windows && p.as_bytes().get(1) == Some(&b':') => p,
            _ => path,
        };
        path.replace("%20", " ")
    } else if windows {
        if unquoted == s && s.contains(char::is_whitespace) {
            return None;
        }
        unquoted.to_string()
    } else {
        // A single shell-escaped path: turn "\ " back into " ". Only accept it if the
        // token has no unescaped whitespace (i.e. it really is one path, not a phrase).
        let mut out = String::with_capacity(unquoted.len());
        let mut chars = unquoted.chars().peekable();
        let mut multi_token = false;
        while let Some(c) = chars.next() {
            if c == '\\' {
                if let Some(&n) = chars.peek() {
                    out.push(n);
                    chars.next();
                    continue;
                }
            }
            if c.is_whitespace() {
                multi_token = true;
                break;
            }
            out.push(c);
        }
        if multi_token {
            return None;
        }
        out
    };
    Some(candidate)
}

/// A dropped/pasted single IMAGE file path (paste-time attach). `None` if the token isn't
/// an existing image file.
fn dropped_image_path(pasted: &str) -> Option<String> {
    let candidate = parse_dropped_path(pasted)?;
    let path = std::path::Path::new(&candidate);
    let is_image = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_ascii_lowercase())
        .is_some_and(|e| IMAGE_EXTS.contains(&e.as_str()));
    if is_image && path.is_file() {
        Some(candidate)
    } else {
        None
    }
}

/// Below this, a shared file's full content is inlined directly (convenient one-shot).
/// Above it, we present a MANIFEST instead and let the AI read what it needs - you can't
/// dump a 100MB workbook/pdf into the turn and hope the model digests it.
const INTAKE_MAX_BYTES: usize = 32 * 1024;

/// Build the turn text for a proactively-read file. Small file → inline the whole thing.
/// Large file → a MANIFEST: its structure (spreadsheet sheet list, or line/size counts),
/// a short head preview, and how to read specific parts with `read_file`. The AI then
/// chooses what to pull, instead of drowning in (or truncating) a huge dump.
fn inject_file(path: &str, content: &str, user_msg: &str) -> String {
    if content.len() <= INTAKE_MAX_BYTES {
        return format!(
            "The user shared the file {path}. Its contents:\n\n{content}\n\n---\n\nUser message: {user_msg}"
        );
    }
    let lines = content.lines().count();
    let kb = content.len() / 1024;
    // Spreadsheet structure lines (`# Workbook:` / `# Sheet: X (N rows)`) if present.
    let structure: Vec<&str> = content
        .lines()
        .filter(|l| l.starts_with("# Workbook:") || l.starts_with("# Sheet:"))
        .collect();
    let structure_block = if structure.is_empty() {
        String::new()
    } else {
        format!("Structure:\n{}\n\n", structure.join("\n"))
    };
    let head: String = content.lines().take(30).collect::<Vec<_>>().join("\n");
    format!(
        "The user shared {path} - it is large ({lines} lines, ~{kb} KB), so it is NOT inlined \
in full.\n\n{structure_block}First 30 lines:\n\n{head}\n\n[Read specific parts with read_file \
on {path}: use `offset`/`limit` for a line range, or `sheet=\"<name>\"` for one spreadsheet \
sheet.]\n\n---\n\nUser message: {user_msg}"
    )
}

/// Compact text of the last few user/assistant turns, fed to the ghost-suggestion model.
/// Skips system/tool messages; caps each message so the prompt stays small.
fn recent_convo(msgs: &[oxio_core::Message]) -> String {
    use oxio_core::Role;
    let mut out = String::new();
    for m in msgs
        .iter()
        .rev()
        .take(6)
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
    {
        let who = match m.role {
            Role::User => "User",
            Role::Assistant => "Assistant",
            _ => continue,
        };
        let text = m.as_text();
        let text = text.trim();
        if text.is_empty() {
            continue;
        }
        let capped: String = text.chars().take(500).collect();
        out.push_str(who);
        out.push_str(": ");
        out.push_str(&capped);
        out.push('\n');
    }
    out.trim().to_string()
}

/// Resolve a `/model` selector - a 1-based number or a provider name - to a name.
fn resolve_provider(cfg: &Config, sel: &str) -> Option<String> {
    if let Ok(n) = sel.parse::<usize>() {
        cfg.providers.keys().nth(n.saturating_sub(1)).cloned()
    } else if cfg.providers.contains_key(sel) {
        Some(sel.to_string())
    } else {
        None
    }
}

/// What the `/model` handler must do LIVE after `connect_cmd` has updated config. The config
/// mutation + save already happened synchronously in `connect_cmd`; these variants carry the async
/// follow-up (rebuild the provider chain, probe an endpoint) that needs the run loop.
enum ConnectAction {
    /// Nothing further - just show the lines.
    None,
    /// Switch the live session to this machine (endpoint) - its `model` is the machine default.
    SwitchMachine(String),
    /// Switch the live session's ACTIVE machine to this model id (same base_url).
    SwitchModel(String),
    /// Probe this base_url's `/v1/models` and list what the machine serves.
    ListModels(String),
    /// Refresh: probe known local defaults for NEW servers to add, and re-probe each
    /// configured endpoint to refresh its model + flag stale ones (hint, never auto-remove).
    Scan,
    /// A just-added endpoint (by name) with no model yet: probe it and open the model picker
    /// so the user confirms a real model and the session reloads onto it - no typed guessing.
    /// If the endpoint is unreachable, say so (endpoint stays saved; pick a model later).
    ProbePick(String),
    /// Point the live compaction ceiling at a window the user just set.
    SetCtx(usize),
}

/// Build the in-session connect picker: every model on every CONFIGURED endpoint (probed
/// live) plus any famous local server not yet in config (marked "new"). A configured
/// endpoint's pinned model is always offered even if `/v1/models` omits it - that pin may be
/// a valid router alias (e.g. a router alias), so absence from the list ≠ gone. Unreachable
/// endpoints are skipped (nothing to connect to). `None` if there is nothing to pick.
async fn build_connect_pick(current: &str, current_model: &str) -> Option<PendingPick> {
    let cfg = config::load().ok()?;
    let mut rows: Vec<String> = Vec::new();
    let mut targets: Vec<PickTarget> = Vec::new();
    let mut seen: std::collections::HashSet<String> = std::collections::HashSet::new();

    for (name, pc) in &cfg.providers {
        let Some(url) = pc.base_url.clone() else {
            continue;
        };
        seen.insert(url.trim_end_matches('/').to_string());
        let mut models = crate::served_models(&url).await;
        // Always keep a set pin available (may be a router alias absent from /v1/models).
        if let Some(m) = pc.model.clone() {
            if !m.is_empty() && !models.contains(&m) {
                models.insert(0, m);
            }
        }
        for m in models {
            let live = if name == current && m == current_model {
                "→ "
            } else {
                "  "
            };
            rows.push(format!("{live}{name:<14} {m}"));
            targets.push(PickTarget::Connect {
                name: name.clone(),
                base_url: url.clone(),
                model: m,
                add: false,
            });
        }
    }

    for e in providers::scan_local().await {
        if seen.contains(e.base_url.trim_end_matches('/')) {
            continue;
        }
        let name = crate::provider_key(&e.label);
        for m in e.models {
            rows.push(format!("  {:<14} {m}  (new)", e.label));
            targets.push(PickTarget::Connect {
                name: name.clone(),
                base_url: e.base_url.clone(),
                model: m,
                add: true,
            });
        }
    }

    if targets.is_empty() {
        return None;
    }
    Some(PendingPick {
        title: "connect".to_string(),
        rows,
        targets,
        sel: 0,
        off: 0,
    })
}

/// Probe ONE just-added endpoint and build a model picker scoped to it - the confirm step
/// after `/model add`. `None` if the endpoint is unreachable or serves no models (caller
/// reports that; the endpoint stays saved so a model can be picked once the server is up).
async fn build_endpoint_pick(name: &str) -> Option<PendingPick> {
    let cfg = config::load().ok()?;
    let pc = cfg.providers.get(name)?;
    let url = pc.base_url.clone()?;
    let models = crate::served_models(&url).await;
    if models.is_empty() {
        return None;
    }
    let rows: Vec<String> = models.iter().map(|m| format!("  {name:<14} {m}")).collect();
    let targets: Vec<PickTarget> = models
        .into_iter()
        .map(|m| PickTarget::Connect {
            name: name.to_string(),
            base_url: url.clone(),
            model: m,
            add: false,
        })
        .collect();
    Some(PendingPick {
        title: format!("model on {name}"),
        rows,
        targets,
        sel: 0,
        off: 0,
    })
}

/// `/model` - in-session endpoint manager: list / switch machine / switch model / add / remove /
/// models, mirroring the CLI `provider` verbs over the SAME config (load + save). One machine
/// (endpoint) can serve many models: a bare arg that is NOT a machine name is treated as a model id
/// and applied to the active machine. Config mutation + save happen here; the returned
/// `ConnectAction` carries the async follow-up the run loop performs (rebuild + live swap, or probe).
/// `current` is the machine this running session is on.
fn connect_cmd(rest: &str, current: &str) -> (Vec<String>, ConnectAction) {
    let mut cfg = match config::load() {
        Ok(c) => c,
        Err(e) => {
            return (
                vec![format!("connect: cannot read config: {e}")],
                ConnectAction::None,
            )
        }
    };
    let mut parts = rest.split_whitespace();
    match parts.next() {
        None | Some("list") => {
            if cfg.providers.is_empty() {
                return (
                    vec!["no endpoints - add one with /model add <name> <url> [model]".into()],
                    ConnectAction::None,
                );
            }
            let mut out = vec!["endpoints (* = default at launch, → = active now):".to_string()];
            for (i, (n, pc)) in cfg.providers.iter().enumerate() {
                let star = if *n == cfg.defaults.primary { "*" } else { " " };
                let live = if n == current { "→" } else { " " };
                out.push(format!(
                    "  {star}{live} {}) {n}  {}  {}",
                    i + 1,
                    pc.base_url.clone().unwrap_or_default(),
                    pc.model.clone().unwrap_or_default()
                ));
            }
            out.push(format!("  active now: {current} · /model <endpoint> - switch · /model set <model> - pin a model"));
            out.push("  /model models - list served · /model ctx <tokens> - context window".into());
            out.push("  /model add <name> <url> [model] - add any endpoint · /model remove <name>".into());
            out.push("  /model cloud [vendor] - add a cloud provider · /model scan - find new + refresh".into());
            (out, ConnectAction::None)
        }
        // Probe the ACTIVE machine's /v1/models and list what it serves.
        Some("models") => match cfg.providers.get(current).and_then(|pc| pc.base_url.clone()) {
            Some(url) => (vec![], ConnectAction::ListModels(url)),
            None => (vec![format!("connect: active machine '{current}' has no base_url")], ConnectAction::None),
        },
        // Refresh: discover new famous-default servers + re-probe configured endpoints.
        Some("scan") => (vec![], ConnectAction::Scan),
        // Add a cloud vendor (api-key preset). `/model cloud` lists; `/model cloud <name>`
        // adds it (auth=api_key); the key goes in the env/`.env`, never config.toml. Per-vendor
        // OAuth is staged (only MCP-server OAuth exists today) - key auth is the ready path.
        Some("cloud") => {
            let vendors = crate::cloud_vendors();
            match parts.next() {
                None => {
                    let mut out = vec!["cloud vendors - add with /model cloud <name>:".to_string()];
                    for (k, label, url, _) in &vendors {
                        out.push(format!("  {k} - {label} ({url})"));
                    }
                    out.push("  then set the key: export OXIO_<NAME>_API_KEY=…  (or add it to <config>/.env)".into());
                    (out, ConnectAction::None)
                }
                Some(v) => match vendors.iter().find(|(k, ..)| *k == v) {
                    Some((k, label, url, wire)) => {
                        cfg.providers.insert(
                            k.to_string(),
                            config::ProviderCfg {
                                wire_api: *wire,
                                base_url: Some(url.to_string()),
                                model: None,
                                auth: config::AuthKind::ApiKey,
                                temperature: None,
                                top_p: None,
                                max_tokens: None,
                                reasoning_effort: None,
                                context_window: None,
                                vision: None,
                            },
                        );
                        match config::save(&cfg) {
                            Ok(()) => (cloud_next_steps(k, label), ConnectAction::None),
                            Err(e) => (vec![format!("connect: save failed: {e}")], ConnectAction::None),
                        }
                    }
                    None => (vec![format!("unknown vendor '{v}' - /model cloud to list")], ConnectAction::None),
                },
            }
        }
        // Set the ACTIVE MODEL's context window (context belongs to the model, not the
        // machine - `[models.<id>]`). Applies to the running session as well as being saved.
        Some("ctx") => {
            let arg = parts.next();
            let model = cfg.providers.get(current).and_then(|pc| pc.model.clone()).unwrap_or_default();
            if model.is_empty() {
                return (vec![format!("connect: active machine '{current}' has no model set - /model <model> first")], ConnectAction::None);
            }
            match arg {
                Some(n) => match n.replace('_', "").parse::<usize>() {
                    Ok(tokens) if tokens >= 1024 => {
                        cfg.models.entry(model.clone()).or_default().context_window = Some(tokens);
                        match config::save(&cfg) {
                            Ok(()) => (
                                vec![format!("model '{model}' context_window = {tokens}")],
                                ConnectAction::SetCtx(tokens),
                            ),
                            Err(e) => (vec![format!("connect: save failed: {e}")], ConnectAction::None),
                        }
                    }
                    _ => (vec!["usage: /model ctx <tokens> (e.g. 262144 for 256k)".into()], ConnectAction::None),
                },
                None => {
                    let cur = cfg
                        .models
                        .get(&model)
                        .and_then(|m| m.context_window)
                        .map(|c| c.to_string())
                        .unwrap_or_else(|| "unset - auto-compaction off".into());
                    (vec![format!("model '{model}' context_window = {cur} · /model ctx <tokens>")], ConnectAction::None)
                }
            }
        }
        Some("add") => {
            let (name, url, model) = (parts.next(), parts.next(), parts.next());
            match (name, url) {
                (Some(name), Some(url)) => {
                    let pc = config::ProviderCfg {
                        wire_api: config::WireApi::ChatCompletions,
                        base_url: Some(url.to_string()),
                        model: model.map(String::from),
                        auth: config::AuthKind::None,
                        temperature: None,
                        top_p: None,
                        max_tokens: None,
                        reasoning_effort: None,
                        context_window: None,
                        vision: None,
                    };
                    let has_model = model.is_some();
                    cfg.providers.insert(name.to_string(), pc);
                    // An add that activates has to repoint `primary` too: the chain is rebuilt
                    // from config, so leaving it would report a switch while every request still
                    // went to the previous endpoint.
                    if has_model || cfg.defaults.primary.is_empty() {
                        cfg.defaults.primary = name.to_string();
                    }
                    match config::save(&cfg) {
                        // Model given explicitly → activate + live-reload straight away.
                        // No model → probe the endpoint and open the model picker (confirm a
                        // real model, then reload) instead of leaving a blind, unverified entry.
                        Ok(()) if has_model => (
                            vec![format!("added endpoint '{name}' → {url}")],
                            ConnectAction::SwitchMachine(name.to_string()),
                        ),
                        Ok(()) => (
                            vec![format!("added endpoint '{name}' → {url} · probing for models…")],
                            ConnectAction::ProbePick(name.to_string()),
                        ),
                        Err(e) => (vec![format!("connect: save failed: {e}")], ConnectAction::None),
                    }
                }
                _ => (vec!["usage: /model add <name> <url> [model]".into()], ConnectAction::None),
            }
        }
        Some("remove") => match resolve_provider(&cfg, parts.next().unwrap_or("")) {
            // Refuse to remove the ACTIVE machine - doing so leaves the live session
            // pointing at a machine that no longer exists, and every later /model fails
            // with "no machine '<it>'". Switch away first, then remove.
            Some(n) if n == current => (
                vec![format!("'{n}' is the active machine - switch to another first (/model <machine>), then remove it")],
                ConnectAction::None,
            ),
            Some(n) => {
                cfg.providers.remove(&n);
                if cfg.defaults.primary == n {
                    cfg.defaults.primary.clear();
                }
                let _ = config::save(&cfg);
                (vec![format!("removed endpoint '{n}'")], ConnectAction::None)
            }
            None => (vec!["no such endpoint - /model to list".into()], ConnectAction::None),
        },
        // Pin the ACTIVE machine's model. A separate verb so a bare `/model <arg>` has ONE
        // meaning (an endpoint name) and is never reinterpreted as a model.
        Some("set") => match parts.next() {
            None => (
                vec!["usage: /model set <model> (pin a model on the active machine)".into()],
                ConnectAction::None,
            ),
            Some(model) => match cfg.providers.get_mut(current) {
                Some(pc) => {
                    if pc.model.as_deref() == Some(model) {
                        return (vec![format!("already on model '{model}'")], ConnectAction::None);
                    }
                    pc.model = Some(model.to_string());
                    match config::save(&cfg) {
                        Ok(()) => (vec![], ConnectAction::SwitchModel(model.to_string())),
                        Err(e) => (vec![format!("connect: save failed: {e}")], ConnectAction::None),
                    }
                }
                None => (vec![format!("no machine '{current}' in config - /model to list")], ConnectAction::None),
            },
        },
        // A bare `/model <arg>` resolves ONLY as an endpoint name: one namespace, one result.
        // No endpoint by that name is an error, never a silent model pin - that overload sent
        // bogus model ids (an endpoint name, a typo) to the provider and 404'd.
        Some(sel) => match resolve_provider(&cfg, sel) {
            Some(n) if n == current => (vec![format!("already on machine '{n}'")], ConnectAction::None),
            Some(n) => {
                cfg.defaults.primary = n.clone();
                match config::save(&cfg) {
                    Ok(()) => (vec![], ConnectAction::SwitchMachine(n)),
                    Err(e) => (vec![format!("connect: save failed: {e}")], ConnectAction::None),
                }
            }
            None => (
                vec![format!(
                    "no endpoint named '{sel}' - /model to list · /model set <model> to pin a model"
                )],
                ConnectAction::None,
            ),
        },
    }
}

/// A left→right terracotta shimmer over `text`: a bright band sweeps across the
/// characters (a gentle travelling wave, not a whole-word blink). `tick` advances
/// ~10/s; the band moves ~0.5 char/tick, so it reads as a slow shimmer.
fn shimmer_spans(text: &str, tick: usize) -> Vec<Span<'static>> {
    let chars: Vec<char> = text.chars().collect();
    let span = chars.len() as f32 + 6.0;
    let pos = (tick as f32 * 0.5) % span;
    chars
        .into_iter()
        .enumerate()
        .map(|(i, ch)| {
            let t = (1.0 - ((i as f32 - pos).abs() / 4.0)).clamp(0.0, 1.0);
            let lerp = |a: f32, b: f32| (a + (b - a) * t) as u8;
            let col = Color::Rgb(lerp(92.0, 168.0), lerp(36.0, 80.0), lerp(30.0, 64.0));
            Span::styled(ch.to_string(), Style::default().fg(col))
        })
        .collect()
}

/// Theme accent - terracotta. Used for the logo, the composer prompt, and the base
/// of the working shimmer, so the whole UI shares one signature colour.
// The ONE fixed brand colour. Everything else uses the terminal's own foreground
// (via `Style::default()` / the DIM modifier) so text stays readable in BOTH light
// and dark terminals - hardcoding cream would vanish on a light theme, off-black on
// a dark one. Terracotta #7A3028 is dark enough to read on a light/cream background
// yet saturated enough to show on a dark one, so it works either way.
const THEME: Color = Color::Rgb(122, 48, 40); // akite deep terracotta #7A3028 (accent/logo)
fn theme() -> Style {
    Style::default().fg(THEME)
}

// User-prompt highlight - a SUBTLE terracotta wash, so the user's turn is distinct from
// the AI's plain output. Terminals have no real alpha, so "terracotta transparent ~80%" is
// approximated as the accent #7A3028 blended ~20% over a dark base → a low, warm wash
// rather than an opaque pastel. The bar sets BOTH colours (a bg is the one place the
// "lean on the terminal default fg" rule can't hold): the dark wash + warm-cream text pair
// is self-contained and reads in light and dark terminals. The `❯` gutter stays.
const USER_BG: Color = Color::Rgb(45, 30, 29); // #7A3028 at ~20% over a dark base - subtle wash
const USER_FG: Color = Color::Rgb(232, 222, 214); // warm cream, readable on the wash
fn user_hl() -> Style {
    Style::default().bg(USER_BG).fg(USER_FG)
}

/// An in-session arrow-key connect picker - the `/model` equivalent of onboarding's
/// scrolling list. Rendered as a bordered panel over the composer; ↑/↓ scroll a fixed
/// window (long lists don't flood), Enter connects live, Esc cancels.
/// How many recent action lines each agent pane keeps. Enough to see what an agent is
/// doing, few enough that several panes fit on screen at once.
const AGENT_PANE_LINES: usize = 3;

/// Always offered beneath whatever the model suggested. The model's options are its guess
/// at the answer space and often miss, so answering in your own words is a listed choice.
/// Added here rather than by the model: it is a guarantee of the UI, not of the prompt,
/// so it cannot be forgotten or spent as one of the model's own suggestions.
const OTHER_OPTION: &str = "Other (type my own answer)";

/// One sub-agent's live pane: what it is doing now, and whether it has finished.
struct AgentPane {
    name: String,
    task: String,
    /// Tokens and elapsed once it finishes, or the failure. Belongs in the header, not
    /// the action list, where it would cost a slot that shows live work.
    outcome: String,
    recent: std::collections::VecDeque<String>,
    done: bool,
}

/// An action worth a pane slot: a tool dispatch or its result. Tool OUTPUT (the `⎿`
/// continuation lines) is the bulk of a sub-agent's stream and says nothing about what
/// the agent is doing, so it would fill the ring and push the actions out.
fn is_agent_action(line: &str) -> bool {
    let t = line.trim_start();
    t.starts_with('\u{2192}') || t.starts_with('\u{2713}') || t.starts_with('\u{2717}')
}

impl AgentPane {
    fn note(&mut self, text: &str) {
        if let Some(rest) = text.strip_prefix("started") {
            self.task = rest.trim_start_matches([':', ' ']).to_string();
            return;
        }
        if text.starts_with("done") || text.starts_with("failed") {
            self.done = true;
            self.outcome = text.trim().to_string();
            return;
        }
        for line in text.split('\n').filter(|l| is_agent_action(l)) {
            if self.recent.len() == AGENT_PANE_LINES {
                self.recent.pop_front();
            }
            self.recent.push_back(line.trim_end().to_string());
        }
    }
}

struct PendingPick {
    title: String,
    rows: Vec<String>, // display lines, parallel to `targets`
    targets: Vec<PickTarget>,
    sel: usize,
    off: usize, // index of the first visible row (scroll offset)
}

/// What accepting a picked row does.
enum PickTarget {
    /// Switch the live session to this endpoint + model. `add` carries a provider entry to
    /// insert into config first, for a freshly scanned box not yet registered.
    Connect {
        name: String,
        base_url: String,
        model: String,
        add: bool,
    },
}

struct App {
    rows: Vec<Row>,
    spacer: Spacer,
    // shown on the indicator row: the tool call in flight, or how the last turn ended
    running_tool: Option<String>,
    last_turn: Option<String>,
    input: String,
    cursor: usize,           // byte offset of the caret within `input`
    history: Vec<String>,    // submitted prompts, oldest first
    hist_idx: Option<usize>, // current recall position (None = live input)
    // In-flight turn: streamed answer + thinking, start time, output-char count.
    live: String,
    think: String,
    working: Option<Instant>,
    out_chars: usize,
    tick: usize,
    // pending write-approval: the reply channel + a human summary of the request
    pending: Option<oneshot::Sender<Decision>>,
    pending_summary: String,
    // Tab during an approval hands keys to the composer (type-ahead) until Tab/Esc.
    approval_typing: bool,
    // pending ask_user_question: the reply channel that answers it (Esc = no answer). With
    // options, `pending_ask_sel` is Some and they render as a list over the composer; Tab or
    // any typed character drops the highlight and hands the composer back for free text.
    pending_ask: Option<oneshot::Sender<Option<String>>>,
    pending_ask_options: Vec<String>,
    pending_ask_sel: Option<usize>,
    // when the question went up, so the turn's elapsed clock can skip the time spent waiting
    ask_started: Option<Instant>,
    // live sub-agents, keyed by name in start order: the last few actions each, so N agents
    // read as N panes instead of one interleaved stream. Cleared when the turn settles.
    agents: Vec<AgentPane>,
    // in-session connect picker (`/model` with no args): arrow-select an endpoint+model
    // to switch to live. Rendered as a panel over the composer; None = not picking.
    pending_pick: Option<PendingPick>,
    // images dropped/pasted into the composer, attached to the next submitted turn
    pending_images: Vec<String>,
    // long pastes collapsed to a `[pasted #N +M lines]` chip: (marker, full text). The
    // composer + transcript show the chip; the marker expands to full text at submit.
    pending_pastes: Vec<(String, String)>,
    model: String,
    reasoning: String,
    provider: String,
    profile: String,
    cwd: String,
    git_branch: String,
    project: String,
    host: String,
    session_id: String,
    approval: &'static str,
    // Manual/Auto, flipped by Shift+Tab. `None` in deny mode, which has no switch.
    auto: Option<Arc<std::sync::atomic::AtomicBool>>,
    tz_offset: i64,
    statusline: Option<String>,
    cost_label: &'static str,
    pricing: BTreeMap<String, RateCfg>,
    ctx_used: usize,
    ctx_window: Option<usize>,
    total_in: u64,
    total_out: u64,
    cost: Option<f64>,
    // session-wide stats for the exit summary
    started: Instant,
    turns: u32,
    tool_calls: u32,
    // type-ahead: messages composed while a turn is streaming, latched FIFO to auto-send
    // when the turn finishes. Up recalls the
    // last one into the composer to edit/hold.
    queued: std::collections::VecDeque<String>,
    // The running turn's inbox: messages typed now reach the model at its next step.
    inbox: Option<oxio_core::Inbox>,
    // Background tasks (shell commands, sub-agents), listed under the composer while they run.
    tasks: Option<Arc<tools::Tasks>>,
    // unsent composer text, stashed when browsing history so arrowing back down past
    // the newest entry restores what you were typing (not a blank line).
    draft: Option<String>,
    // ghost next-prompt suggestion (dimmed in the composer, Tab to accept); generated by
    // the primary model after a turn when `suggest` is on. None = nothing to show.
    ghost: Option<String>,
    suggest: bool,
    quit: bool,
}

impl App {
    /// Messages the user sent that the model has not received yet.
    fn waiting(&self) -> usize {
        let in_turn = self.inbox.as_ref().map_or(0, |i| {
            i.lock()
                .unwrap()
                .iter()
                .filter(|x| matches!(x, Inbound::User(_)))
                .count()
        });
        in_turn + self.queued.len()
    }

    fn dim() -> Style {
        Style::default().add_modifier(Modifier::DIM)
    }

    fn begin(&mut self, part: Part) {
        self.spacer.begin(part);
    }

    fn push(&mut self, text: impl Into<String>, style: Style) {
        let text = text.into();
        let Some(gap) = self.spacer.admit(text.trim().is_empty()) else {
            return;
        };
        if gap {
            self.rows.push(Row {
                text: String::new(),
                style: Style::default(),
            });
        }
        self.rows.push(Row { text, style });
    }

    /// Fold the current streamed buffers (thinking + answer) into the transcript.
    /// Called at each model-step boundary; does NOT clear `working` - the turn may
    /// continue with tool calls or further model steps. The turn is settled only when
    /// the spawned task signals completion (done_rx).
    fn commit_stream(&mut self) {
        // `take` moves the buffers out so we don't hold an immutable borrow of
        // `self` while `push` borrows it mutably.
        let think = std::mem::take(&mut self.think);
        if !think.trim().is_empty() {
            self.begin(Part::Thinking);
        }
        for l in think.lines() {
            self.push(l.to_string(), Self::dim());
        }
        let live = std::mem::take(&mut self.live);
        if !live.trim().is_empty() {
            self.begin(Part::Prose);
        }
        for l in live.lines() {
            self.push(l.to_string(), Style::default());
        }
    }
}

/// Persisted prompt-history file (config dir) - cross-session up/down recall, like a
/// shell's history, surviving restarts in the same or a new terminal.
fn prompt_history_path() -> Option<std::path::PathBuf> {
    config::config_path()
        .parent()
        .map(|d| d.join("prompt_history"))
}

/// Load persisted prompts (oldest first), newlines un-escaped, capped to the last 1000.
fn load_prompt_history() -> Vec<String> {
    let Some(p) = prompt_history_path() else {
        return Vec::new();
    };
    let Ok(body) = std::fs::read_to_string(&p) else {
        return Vec::new();
    };
    let mut v: Vec<String> = body
        .lines()
        .filter(|l| !l.is_empty())
        .map(|l| l.replace("\\n", "\n"))
        .collect();
    let n = v.len();
    if n > 1000 {
        v.drain(0..n - 1000);
    }
    v
}

/// Append one submitted prompt to the history file (newlines escaped so each prompt is
/// one line). Best-effort - a failed write never affects the turn.
fn append_prompt_history(text: &str) {
    let Some(p) = prompt_history_path() else {
        return;
    };
    if let Ok(mut f) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&p)
    {
        use std::io::Write;
        let _ = f.write_all(format!("{}\n", text.replace('\n', "\\n")).as_bytes());
    }
}

/// Record a submitted line for up/down recall (in-memory + persisted), skipping an immediate
/// duplicate. EVERY submitted line goes here - model messages, slash commands, and queued
/// type-ahead - so arrow-up recalls them all like a shell history, not just model messages.
fn record_prompt(app: &mut App, text: &str) {
    if app.history.last().map(String::as_str) != Some(text) {
        app.history.push(text.to_string());
        append_prompt_history(text);
    }
    app.hist_idx = None;
}

/// Run the oxio TUI.
pub async fn run_tui(
    cfg: &Config,
    continue_session: bool,
    resume: Option<String>,
) -> anyhow::Result<()> {
    // First run inside VS Code: offer to install the companion extension (consent, pre-TUI so
    // the stdin prompt is safe). No-op elsewhere or once it is installed.
    crate::ide::offer_extension_install();
    // Approval mode is config-driven. Interactive mode uses a TUI modal (not
    // stdin), routed to the event loop over this channel.
    let (appr_tx, appr_rx) = tokio::sync::mpsc::unbounded_channel::<ApprovalMsg>();
    let (approver, auto_switch) = crate::approver_for(cfg, Arc::new(TuiApprover { tx: appr_tx }));
    let approval_mode = approver.mode();
    // Editor connected? Show write approvals on BOTH the editor diff and the CLI prompt at once;
    // `appr_cancel` lets the editor's decision clear the CLI prompt. Otherwise the terminal alone.
    let (appr_cancel_tx, appr_cancel_rx) = tokio::sync::mpsc::unbounded_channel::<()>();
    #[cfg(feature = "mcp")]
    let approver: Arc<dyn Approver> = if crate::ide::ide_mcp_url().is_some() {
        Arc::new(crate::IdeApprover {
            inner: approver,
            cancel: appr_cancel_tx,
        })
    } else {
        // No editor: the cancel signal is never sent, but keep the binding used.
        let _ = appr_cancel_tx;
        approver
    };
    #[cfg(not(feature = "mcp"))]
    let _ = appr_cancel_tx;
    // ask_user_question routes through this channel to the event loop (never a blocking
    // stdin read, which deadlocks against the TUI's raw-mode input).
    let (ask_tx, ask_rx) = tokio::sync::mpsc::unbounded_channel::<crate::AskRequest>();
    // MCP servers connect in the background (input box renders now, not after handshakes);
    // each server's outcome streams over this channel and is shown in place.
    let (mcp_tx, mcp_rx) =
        tokio::sync::mpsc::unbounded_channel::<(String, Result<usize, String>)>();
    let (kernel, session, compactor, snapshots, ctl) =
        crate::build_kernel(cfg, approver, Some(ask_tx), Some(mcp_tx)).await?;
    let kernel = Arc::new(kernel);
    let (task_tx, task_rx) = tokio::sync::mpsc::unbounded_channel::<tools::TaskDone>();
    ctl.tasks.on_finished(task_tx);

    // Cloud/vision fallback: (provider, model, name) when a distinct vision_provider
    // is configured, else None. Used when the local model can't handle an image.
    let vision_fb = crate::vision_fallback(cfg).await;

    // Ghost next-prompt suggestion: reuse the primary model (a separate cheap handle,
    // just an HTTP client - no network). Always resolved so `/suggest` can toggle it at
    // runtime; whether it actually GENERATES is gated by `app.suggest` at turn-end.
    let suggest_provider = crate::primary_provider(cfg).await;

    if let Err(e) = crate::apply_resume(&session, continue_session, &resume) {
        eprintln!("{e}");
    }

    let (pname, pc) = cfg.primary().ok_or_else(|| {
        anyhow::anyhow!("no primary provider configured - see `oxio config show`")
    })?;

    let mut app = App {
        rows: Vec::new(),
        spacer: Spacer::new(),
        running_tool: None,
        last_turn: None,
        input: String::new(),
        cursor: 0,
        history: load_prompt_history(),
        hist_idx: None,
        live: String::new(),
        think: String::new(),
        working: None,
        out_chars: 0,
        tick: 0,
        pending: None,
        approval_typing: false,
        pending_ask: None,
        pending_ask_options: Vec::new(),
        pending_ask_sel: None,
        ask_started: None,
        agents: Vec::new(),
        pending_pick: None,
        pending_summary: String::new(),
        pending_images: Vec::new(),
        pending_pastes: Vec::new(),
        model: pc.model.clone().unwrap_or_default(),
        reasoning: pc.reasoning_effort.clone().unwrap_or_default(),
        provider: pname.to_string(),
        profile: if cfg.defaults.profile.is_empty() {
            "default".to_string()
        } else {
            cfg.defaults.profile.clone()
        },
        cwd: std::env::current_dir()
            .ok()
            .and_then(|p| p.to_str().map(String::from))
            .unwrap_or_default(),
        git_branch: git_branch(),
        project: git_root(),
        host: hostname(),
        approval: approval_mode, // derived from the live approver, not hardcoded
        auto: auto_switch,
        tz_offset: tz_offset_secs(),
        session_id: session
            .transcript_path()
            .and_then(|p| p.file_stem().and_then(|s| s.to_str()).map(String::from))
            .unwrap_or_default(),
        statusline: cfg.statusline.clone(),
        cost_label: if pc.auth == config::AuthKind::None {
            "saved"
        } else {
            "cost"
        },
        pricing: cfg.pricing.clone(),
        ctx_used: 0,
        ctx_window: compactor.context_window(),
        total_in: 0,
        total_out: 0,
        cost: None,
        started: Instant::now(),
        turns: 0,
        tool_calls: 0,
        queued: std::collections::VecDeque::new(),
        inbox: None,
        tasks: Some(ctl.tasks.clone()),
        draft: None,
        ghost: None,
        suggest: cfg.defaults.suggestions.unwrap_or(false),
        quit: false,
    };
    // Resume vs fresh: on --continue/--resume with restored history, REPLAY the prior
    // transcript into the visible history so it reads as if never broken, and skip the
    // big landing. Fresh start → branded logo + info block.
    let restored = session.snapshot();
    if !restored.is_empty() {
        use oxio_core::Role;
        app.begin(Part::Note);
        app.push(
            format!("  oxio · resumed session ({} messages)", restored.len()),
            App::dim(),
        );
        for m in &restored {
            let text = m.as_text();
            let text = text.trim();
            if text.is_empty() {
                continue;
            }
            match m.role {
                Role::User => {
                    app.begin(Part::Prompt);
                    app.push(format!("❯ {}", text.replace('\n', " ")), user_hl());
                }
                Role::Assistant => {
                    app.begin(Part::Prose);
                    for line in text.lines() {
                        app.push(line.to_string(), Style::default());
                    }
                }
                _ => {} // skip system/tool messages in the visual replay
            }
        }
        app.begin(Part::Note);
        app.push("─── resumed; continue below ───".to_string(), App::dim());
        app.ctx_used = context::estimate_tokens(&restored);
    } else {
        // Landing: branded logo + info block so the screen is never a blank void.
        let accent = theme();
        let profile = if cfg.defaults.profile.is_empty() {
            "default"
        } else {
            &cfg.defaults.profile
        };
        let cwd = std::env::current_dir()
            .ok()
            .and_then(|p| p.to_str().map(String::from))
            .unwrap_or_default();
        app.begin(Part::Banner);
        for l in ["  ┌─┐╲ ╱│┌─┐", "  │ │ ╳ ││ │", "  └─┘╱ ╲│└─┘"]
        {
            app.push(l.to_string(), accent);
        }
        app.push(
            format!(
                "  oxio {} · github.com/limkcreply/oxio",
                env!("CARGO_PKG_VERSION")
            ),
            App::dim(),
        );
        app.push("".to_string(), Style::default());
        let info = Style::default(); // terminal default fg - adapts to light/dark, no bold
        app.push(format!("  model  {}", app.model), info);
        app.push(format!("  via    {pname}  ·  profile:{profile}"), info);
        app.push(format!("  cwd    {cwd}"), info);
        // MCP servers connect in the BACKGROUND now (the input box is already usable) - show
        // a connecting line; each server's result lands live below as it resolves (mcp_rx).
        // Count every connection that will report a status line below: the configured servers plus
        // the editor bridge when one is present. Derived, never hardcoded, so it tracks the real
        // total as servers are added.
        let ide_conn = cfg!(feature = "mcp") && crate::ide::ide_mcp_url().is_some();
        let pending_conns = cfg.mcp.len() + usize::from(ide_conn);
        if pending_conns > 0 {
            app.push(
                format!("  mcp    connecting to {pending_conns} server(s) in the background…"),
                App::dim(),
            );
        }
        app.push("".to_string(), Style::default());
        app.push(
            "  /help for commands  ·  Ctrl-C to quit".to_string(),
            App::dim(),
        );
    }

    // Terminal setup. INLINE viewport (NOT alt-screen): the conversation is written to
    // the terminal's NATIVE scrollback via insert_before, so native wheel/two-finger
    // scroll AND text selection work. Only the composer block lives in the drawn viewport.
    let mut stdout = std::io::stdout();
    enable_raw_mode()?;
    crossterm::execute!(stdout, EnableBracketedPaste, EnableFocusChange)?;
    set_terminal_title("oxio");
    let mut term = Terminal::with_options(
        CrosstermBackend::new(stdout),
        TerminalOptions {
            viewport: Viewport::Inline(VIEWPORT_H),
        },
    )?;

    let primary_vision = cfg.primary().and_then(|(_, pc)| pc.vision);
    let res = event_loop(
        &mut term,
        &mut app,
        &kernel,
        &session,
        &compactor,
        &snapshots,
        appr_rx,
        appr_cancel_rx,
        ask_rx,
        mcp_rx,
        task_rx,
        vision_fb,
        primary_vision,
        suggest_provider,
        &ctl,
    )
    .await;

    // Teardown - best-effort: run every step even if one hiccups (a transient inline
    // cursor-position query must never skip cleanup or abort before the summary). Clear
    // the inline viewport BEFORE disabling raw mode so a late DSR reply is still consumed
    // in raw mode rather than leaking `\x1b[..R` into the shell.
    let _ = term.clear(); // drop the inline viewport so the shell prompt returns clean
    let _ = term.show_cursor();
    let _ = crossterm::execute!(
        term.backend_mut(),
        DisableBracketedPaste,
        DisableFocusChange
    );
    // Drain any pending input (e.g. a late cursor-position reply) while STILL in raw mode,
    // so it can't spill into the shell as a literal `\x1b[..R`. EventStream is already
    // dropped, so a plain crossterm poll/read owns stdin here.
    while crossterm::event::poll(std::time::Duration::from_millis(0)).unwrap_or(false) {
        let _ = crossterm::event::read();
    }
    let _ = disable_raw_mode();
    set_terminal_title("");
    print_exit_summary(&app);
    res
}

/// On quit, print a session summary to the normal terminal (alt screen already
/// left): id, model, turns, tool calls, tokens, cost, wall time - drawn from stats
/// oxio already tracks. Uses a
/// raw ANSI escape (ratatui styling no longer applies) and honours NO_COLOR.
fn print_exit_summary(app: &App) {
    if app.turns == 0 {
        return; // nothing happened - no noise on an immediate quit
    }
    let secs = app.started.elapsed().as_secs();
    let cost = app.cost;
    let (c0, c1) = if std::env::var_os("NO_COLOR").is_none() {
        ("\x1b[38;2;122;48;40m", "\x1b[0m") // terracotta #7A3028
    } else {
        ("", "")
    };
    let row = |k: &str, v: String| println!("  {k:<9}{v}");
    println!("\n{c0}  oxio · session summary{c1}");
    if !app.session_id.is_empty() {
        row("session", app.session_id.clone());
    }
    row("model", app.model.clone());
    row(
        "turns",
        format!("{} · {} tool calls", app.turns, app.tool_calls),
    );
    row(
        "tokens",
        format!("↑{} ↓{}", fmt_k(app.total_in), fmt_k(app.total_out)),
    );
    match cost {
        Some(c) => row("cost", format!("${c:.4}")),
        None => row("cost", format!("$0 ({})", app.cost_label)),
    }
    row("time", fmt_elapsed(secs));
    println!();
}

// The interactive loop genuinely needs all of these collaborators (kernel, session,
// compactor, snapshots, approval + vision routing); grouping them into a struct would
// add indirection without clarity.
#[allow(clippy::too_many_arguments)]
async fn event_loop(
    term: &mut Term,
    app: &mut App,
    kernel: &Arc<Kernel>,
    session: &Arc<session::SessionStore>,
    compactor: &Arc<context::Compactor>,
    snapshots: &Arc<SnapshotStore>,
    mut appr_rx: tokio::sync::mpsc::UnboundedReceiver<ApprovalMsg>,
    mut appr_cancel_rx: tokio::sync::mpsc::UnboundedReceiver<()>,
    mut ask_rx: tokio::sync::mpsc::UnboundedReceiver<crate::AskRequest>,
    mut mcp_rx: tokio::sync::mpsc::UnboundedReceiver<(String, Result<usize, String>)>,
    mut task_rx: tokio::sync::mpsc::UnboundedReceiver<tools::TaskDone>,
    vision_fb: Option<(Arc<dyn oxio_core::Provider>, String, String)>,
    primary_vision: Option<bool>,
    suggest_provider: Option<(Arc<dyn oxio_core::Provider>, String)>,
    ctl: &crate::LiveControls,
) -> anyhow::Result<()> {
    let mut keys = EventStream::new();
    let mut ticker = tokio::time::interval(Duration::from_millis(100));
    // First press of the double-Esc composer-clear gesture (None = not armed).
    let mut last_esc: Option<std::time::Instant> = None;
    let mut vp_h = VIEWPORT_H;
    // Per-turn stream channel + cancel token (rebuilt each turn).
    let (_init_tx, mut sink_rx) = tokio::sync::mpsc::unbounded_channel::<StreamEvent>();
    let mut cancel: Option<CancellationToken> = None;
    // Turn-completion signal: the spawned turn task sends `()` once `run_turn` truly
    // returns (after ALL model steps + tool calls). Only then do we settle the working
    // indicator - a per-step `Done` must NOT stop it, or the spinner dies mid-turn
    // (e.g. during a tool call) and the screen looks frozen.
    let (done_tx, mut done_rx) = tokio::sync::mpsc::unbounded_channel::<()>();
    // Ghost next-prompt suggestion: a spawned task after each turn computes it off the UI
    // thread and sends the text here; the loop parks it in `app.ghost` for Tab-to-accept.
    let (ghost_tx, mut ghost_rx) = tokio::sync::mpsc::unbounded_channel::<String>();
    // Terminal focus (for the bell-when-away signal). Assumed focused until the
    // terminal reports otherwise; terminals without focus reporting never beep.
    let mut focused = true;
    // Tab-title state - written via the ratatui backend (single writer) only on
    // transitions, so the OSC never interleaves with insert_before (which leaked a
    // stray '[' in Terminal.app's stricter OSC parser).
    let mut titled_working = false;

    // The single submit path: echo the prompt,
    // attach any dropped images, spawn the turn, and return the new stream receiver +
    // cancel token. Called from Enter (idle) AND from the type-ahead queue flush.
    // `from_user` is false for a turn a finished background task starts: it must not take
    // the user's pending images or pastes, echo as their prompt, or enter their history.
    let start_turn = |app: &mut App,
                      text: String,
                      selection: Option<crate::ide::Selection>,
                      from_user: bool|
     -> (
        tokio::sync::mpsc::UnboundedReceiver<StreamEvent>,
        CancellationToken,
    ) {
        if from_user {
            // History gets the pasted content, not the chip: a recalled chip has nothing behind it.
            let recalled = expand_pastes(&text, &app.pending_pastes);
            record_prompt(app, &recalled); // in-memory + cross-session recall (resets hist_idx)
                                           // Editor selection (VS Code, etc.): pulled at submit by the caller and passed in.
                                           // Shown as a chip and added to the model context. The `❯ {text}` echo stays clean;
                                           // only turn_text carries the code.
            app.begin(Part::Prompt);
            app.push(format!("❯ {text}"), user_hl());
            if let Some(sel) = &selection {
                app.push(format!("  {}", sel.chip()), App::dim());
            }
        }
        let mut images: Vec<String> = if from_user {
            std::mem::take(&mut app.pending_images)
        } else {
            Vec::new()
        };
        let mut turn_text = text.clone();
        if let Some(sel) = &selection {
            turn_text = format!("{}{}", sel.context_block(), turn_text);
        }
        // Expand collapsed-paste chips back to full text for the MODEL; the transcript echo
        // (`❯ {text}`) keeps the compact `[pasted #N +M lines]` chip, so the screen stays clean.
        if from_user {
            turn_text = expand_pastes(&turn_text, &app.pending_pastes);
            app.pending_pastes.clear();
        }
        // Agentic file intake: if the whole message is a file path (drag-drop often arrives
        // as typed text, so it misses the paste-time image capture), ACT on it - don't make
        // the model ask "shall I open this?". Image → vision route (below); pdf/docx/xlsx →
        // extract the text locally and hand it straight to the model.
        if let Some(fpath) = parse_dropped_path(&text).filter(|_| from_user) {
            let p = std::path::Path::new(&fpath);
            if p.is_file() {
                let is_img = p
                    .extension()
                    .and_then(|e| e.to_str())
                    .map(|e| e.to_ascii_lowercase())
                    .is_some_and(|e| IMAGE_EXTS.contains(&e.as_str()));
                if is_img {
                    if !images.contains(&fpath) {
                        images.push(fpath.clone());
                    }
                } else if let Some(kind) = tools::docs::DocKind::from_path(p) {
                    match tools::docs::extract(p, kind) {
                        Ok(ex) if ex.scanned_pdf => {
                            app.push(
                                format!("  ⎿ {fpath} is a scanned PDF (no text layer) - needs a vision model"),
                                App::dim(),
                            );
                        }
                        Ok(ex) => {
                            turn_text = inject_file(&fpath, &ex.text, &text);
                            app.push(format!("  ⎿ read {fpath}"), App::dim());
                        }
                        Err(e) => {
                            app.push(format!("  ⎿ could not read {fpath}: {e}"), App::dim());
                        }
                    }
                } else {
                    // Any other file is plain text (csv, txt, md, json, code) - read and inject
                    // it too, so a dropped text file is acted on, not left for the model to
                    // refuse. Non-UTF-8 (a binary we don't extract) is left to the model.
                    match std::fs::read_to_string(p) {
                        Ok(content) => {
                            turn_text = inject_file(&fpath, &content, &text);
                            app.push(format!("  ⎿ read {fpath}"), App::dim());
                        }
                        Err(_) => {
                            app.push(
                                format!("  ⎿ {fpath} isn't UTF-8 text - leaving it for the model"),
                                App::dim(),
                            );
                        }
                    }
                }
            }
        }
        for path in &images {
            turn_text.push_str(&format!("\n{IMAGE_MARKER_OPEN}{path}{IMAGE_MARKER_CLOSE}"));
        }
        app.working = Some(Instant::now());
        app.tick = 0;
        app.out_chars = 0;
        app.turns += 1;
        // NOTE: title/bell are written via the ratatui backend in the event loop (single
        // writer) - a raw OSC write here would interleave with insert_before in the inline
        // model and leave a stray character.
        let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
        // Attach the UI channel as the turn's progress sink so a spawned sub-agent's
        // activity (tagged by name) forwards here live instead of running silent.
        let inbox = oxio_core::Inbox::default();
        app.inbox = Some(inbox.clone());
        let ctx = Ctx::default()
            .with_progress(Arc::new(TuiSink { tx: tx.clone() }))
            .with_inbox(inbox);
        let cancel_tok = ctx.cancel.clone();
        let k = kernel.clone();
        let vfb = vision_fb.clone();
        let pv = primary_vision;
        let base_text = text;
        let turn_done = done_tx.clone();
        tokio::spawn(async move {
            let sink = TuiSink { tx };
            // Whole turn (every model step + tool call) runs here; `working` stays lit
            // until it finishes, then `turn_done` settles it. `return` exits the block.
            async {
                let has_images = !images.is_empty();
                if has_images && pv == Some(false) {
                    match &vfb {
                        Some((vp, vm, vname)) => {
                            sink.send(StreamEvent::Notice { level: NoticeLevel::Info,
                                text: format!("local model has no vision - reading image via {vname} ({vm})…") }).await;
                            vision_route(&k, &sink, vp, vm, &images, &base_text, &ctx).await;
                        }
                        None => {
                            sink.send(StreamEvent::Notice { level: NoticeLevel::Warn,
                                text: "local model can't see images and no vision_provider is configured - sending text only".into() }).await;
                            if let Err(e) = k.run_turn(base_text.clone(), &ctx, &sink).await {
                                sink.send(StreamEvent::Notice { level: NoticeLevel::Warn, text: format!("turn failed: {e}") }).await;
                            }
                        }
                    }
                    return;
                }
                if let Err(e) = k.run_turn(turn_text, &ctx, &sink).await {
                    match (has_images, &vfb) {
                        (true, Some((vp, vm, vname))) => {
                            sink.send(StreamEvent::Notice { level: NoticeLevel::Warn,
                                text: format!("local model failed on the image ({e}) - routing to {vname} ({vm})…") }).await;
                            vision_route(&k, &sink, vp, vm, &images, &base_text, &ctx).await;
                        }
                        (true, None) => {
                            sink.send(StreamEvent::Notice { level: NoticeLevel::Warn,
                                text: format!("local model failed on the image ({e}); no vision_provider configured to fall back to") }).await;
                        }
                        _ => {
                            sink.send(StreamEvent::Notice { level: NoticeLevel::Warn, text: format!("turn failed: {e}") }).await;
                        }
                    }
                }
            }
            .await;
            let _ = turn_done.send(());
        });
        (rx, cancel_tok)
    };

    loop {
        // Sync the tab title on transition, through the SAME backend writer as the frame
        // (never a separate raw stdout handle - that interleaves and leaks a '['). ASCII
        // only, to avoid any OSC multibyte edge in older terminal parsers.
        let now_working = app.working.is_some();
        if now_working != titled_working {
            let title = if now_working {
                "oxio - working"
            } else {
                "oxio"
            };
            let _ = crossterm::execute!(term.backend_mut(), crossterm::terminal::SetTitle(title));
            titled_working = now_working;
        }
        // Flush committed transcript lines into the terminal's NATIVE scrollback (above
        // the inline viewport). This is the whole point of the model: history lives in
        // real scrollback, so native scroll + selection work. Then clear the buffer.
        if !app.rows.is_empty() {
            let width = term.get_frame().area().width.max(1) as usize;
            let mut wrapped: Vec<Line> = Vec::new();
            for r in &app.rows {
                // A row with a background (the user-prompt bar) is padded to full width
                // so the highlight spans the pane, not just the glyphs. Plain rows aren't.
                let pad = r.style.bg.is_some();
                for mut piece in wrap_hanging(&unlink(&r.text), width) {
                    if pad {
                        let len = piece.chars().count();
                        if len < width {
                            piece.push_str(&" ".repeat(width - len));
                        }
                    }
                    // A padded row is the user-prompt bar: its background has to
                    // span the full width, so it stays one span.
                    if pad {
                        wrapped.push(Line::styled(piece, r.style));
                    } else {
                        wrapped.push(Line::from(md_spans(&piece, r.style)));
                    }
                }
            }
            app.rows.clear();
            let h = wrapped.len().min(u16::MAX as usize) as u16;
            if h > 0 {
                let _ = term.insert_before(h, move |buf: &mut Buffer| {
                    let area = buf.area;
                    Paragraph::new(wrapped).render(area, buf);
                });
            }
        }
        // A transient terminal hiccup - ratatui's inline-viewport cursor-position query
        // (ESC[6n) racing the async EventStream on a resize - must NOT kill the session.
        // Skip the frame; the next tick redraws, and staying in the loop lets EventStream
        // absorb the stray DSR reply instead of it leaking to the shell after teardown.
        // (Propagating it did exactly that: aborted the turn + leaked `7;4R`.)
        let (cols, rows) = crossterm::terminal::size().unwrap_or((80, 24));
        let content_w = (cols as usize).saturating_sub(4).max(1);
        let visual_rows = match &app.pending_pick {
            Some(p) => p.rows.len().clamp(1, 8),
            None => composer_visual_rows(&app.input, content_w),
        };
        let want_h = (visual_rows as u16)
            .saturating_add(6)
            .saturating_add(agent_panel_rows(&app.agents))
            .saturating_add(task_rows(app).len() as u16)
            .clamp(5, rows.saturating_sub(1).max(5));
        if want_h != vp_h {
            let old_top = term.get_frame().area().top();
            let _ = crossterm::execute!(
                term.backend_mut(),
                crossterm::cursor::MoveTo(0, old_top),
                crossterm::terminal::Clear(crossterm::terminal::ClearType::FromCursorDown),
            );
            if let Ok(t) = Terminal::with_options(
                CrosstermBackend::new(std::io::stdout()),
                TerminalOptions {
                    viewport: Viewport::Inline(want_h),
                },
            ) {
                *term = t;
                vp_h = want_h;
            }
        }
        let _ = term.draw(|f| draw(f, app));
        if app.quit {
            return Ok(());
        }

        tokio::select! {
            _ = ticker.tick() => {
                if app.working.is_some() { app.tick = app.tick.wrapping_add(1); }
            }
            maybe_key = keys.next() => {
                if matches!(maybe_key.as_ref(), Some(Ok(Event::FocusGained))) {
                    focused = true;
                } else if matches!(maybe_key.as_ref(), Some(Ok(Event::FocusLost))) {
                    focused = false;
                } else if matches!(maybe_key.as_ref(), Some(Ok(Event::Resize(..)))) {
                    vp_h = 0;
                } else if let Some(Ok(Event::Paste(raw))) = maybe_key.as_ref() {
                    // Terminals (VS Code's especially) deliver pasted line breaks as CR or CRLF,
                    // not LF. Normalize to LF FIRST so the composer splits into real lines and the
                    // collapse check counts them - without this a multiline paste renders as one
                    // flattened, horizontally-scrolling line.
                    let s = raw.replace("\r\n", "\n").replace('\r', "\n");
                    let s = s.as_str();
                    // Paste is allowed while a turn streams, exactly like typing - the text lands in
                    // the composer and submits as type-ahead. Gating it on idle blocked composing a
                    // queued message mid-turn.
                    // A dropped/pasted image path is attached to the next turn, not inserted as
                    // text - this also keeps a leading-'/' path out of the slash-command parser.
                    if let Some(path) = dropped_image_path(s) {
                        let name = std::path::Path::new(&path)
                            .file_name()
                            .and_then(|n| n.to_str())
                            .unwrap_or(&path)
                            .to_string();
                        app.pending_images.push(path);
                        let marker = format!("[image: {name}] ");
                        app.input.insert_str(app.cursor, &marker);
                        app.cursor += marker.len();
                    } else {
                        let lines = s.lines().count().max(1);
                        if should_collapse_paste(s) {
                            // Long paste → collapse to a chip: stash the
                            // full text, show `[pasted #N +M lines]` in the composer, expand
                            // at submit. Keeps the small inline composer from flooding.
                            let n = app.pending_pastes.len() + 1;
                            let marker = format!("[pasted #{n} +{lines} lines]");
                            app.pending_pastes.push((marker.clone(), s.to_string()));
                            let chip = format!("{marker} ");
                            app.input.insert_str(app.cursor, &chip);
                            app.cursor += chip.len();
                        } else {
                            app.input.insert_str(app.cursor, s);
                            app.cursor += s.len();
                        }
                    }
                } else if let Some(Ok(Event::Key(k))) = maybe_key {
                    if k.kind == KeyEventKind::Release { continue; }
                    // Shift+Tab: Manual <-> Auto, from the next action on, sub-agents included.
                    if k.code == KeyCode::BackTab {
                        if let Some(auto) = &app.auto {
                            let now = !auto.load(std::sync::atomic::Ordering::SeqCst);
                            auto.store(now, std::sync::atomic::Ordering::SeqCst);
                            app.begin(Part::Note);
                            app.push(
                                if now {
                                    "Auto: everything runs without asking (Shift+Tab for Manual)"
                                } else {
                                    "Manual: changes ask first, reads run (Shift+Tab for Auto)"
                                },
                                App::dim(),
                            );
                        }
                        continue;
                    }
                    // A pending write-approval: ONLY y / n / Esc decide, Tab hands the keys to
                    // the composer. Stray keys are IGNORED - never an accidental reject (VS Code
                    // turns two-finger scroll into arrow keys). Scrolling itself is native.
                    if app.pending.is_some()
                        && app.approval_typing
                        && matches!(k.code, KeyCode::Tab | KeyCode::Esc)
                    {
                        app.approval_typing = false;
                        continue;
                    }
                    if app.pending.is_some() && !app.approval_typing {
                        match k.code {
                            KeyCode::Tab => app.approval_typing = true,
                            // Every write asks each time - a single yes allows this call only.
                            KeyCode::Char('y') | KeyCode::Char('Y') => {
                                if let Some(r) = app.pending.take() { let _ = r.send(Decision::Once); }
                            }
                            KeyCode::Char('n') | KeyCode::Char('N') | KeyCode::Esc => {
                                if let Some(r) = app.pending.take() { let _ = r.send(Decision::Deny); }
                            }
                            _ => {} // ignore stray input (arrows/scroll) - do not decide
                        }
                        continue;
                    }
                    // An option list is up and the user types: that is a free-text answer, so
                    // drop the highlight and let the character land in the composer below.
                    if app.pending_ask.is_some()
                        && app.pending_ask_sel.is_some()
                        && matches!(k.code, KeyCode::Char(_))
                        && !k.modifiers.contains(KeyModifiers::CONTROL)
                    {
                        app.pending_ask_sel = None;
                    }
                    match (k.code, k.modifiers) {
                        // Connect picker up: navigation keys act, Enter connects, Esc cancels,
                        // everything else is swallowed so stray keys don't leak into the composer.
                        (KeyCode::Up, _) if app.pending_pick.is_some() => {
                            if let Some(p) = app.pending_pick.as_mut() { p.sel = p.sel.saturating_sub(1); }
                        }
                        (KeyCode::Down, _) if app.pending_pick.is_some() => {
                            if let Some(p) = app.pending_pick.as_mut() {
                                if p.sel + 1 < p.rows.len() { p.sel += 1; }
                            }
                        }
                        (KeyCode::Enter, _) if app.pending_pick.is_some() => {
                            let p = app.pending_pick.take().unwrap();
                            if let Some(PickTarget::Connect { name, base_url, model, add }) =
                                p.targets.into_iter().nth(p.sel)
                            {
                                if let Ok(mut cfg) = config::load() {
                                    if add && !cfg.providers.contains_key(&name) {
                                        cfg.providers.insert(name.clone(), crate::local_provider(base_url.clone(), Some(model.clone())));
                                    } else if let Some(pc) = cfg.providers.get_mut(&name) {
                                        pc.model = Some(model.clone());
                                    }
                                    // Picking a row IS the switch, so `primary` moves with it -
                                    // the chain is rebuilt from config, not from the selection.
                                    cfg.defaults.primary = name.clone();
                                    let _ = config::save(&cfg);
                                }
                                match crate::resolve_chain_reload().await {
                                    Ok((chain, _)) => {
                                        ctl.provider.set(chain);
                                        app.provider = name.clone();
                                        app.model = model.clone();
                                        resync_ctx_window(app, compactor).await;
                                        let reachable = !crate::served_models(&base_url).await.is_empty();
                                        if reachable {
                                            app.begin(Part::Note);
                                            app.push(format!("connected → {name} · {model}"), App::dim());
                                        } else {
                                            app.begin(Part::Note);
                                            app.push(
                                                format!("set → {name} · {model} (endpoint {base_url} is not answering)"),
                                                App::dim(),
                                            );
                                        }
                                    }
                                    Err(e) => {
                                        app.begin(Part::Note);
                                        app.push(
                                            format!("connect: cannot connect to '{name}': {e} (config saved; restart to apply)"),
                                            App::dim(),
                                        );
                                    }
                                }
                            }
                            continue;
                        }
                        (KeyCode::Esc, _) if app.pending_pick.is_some() => {
                            app.pending_pick = None;
                            app.begin(Part::Note);
                            app.push("  (connect cancelled)".to_string(), App::dim());
                        }
                        (_, _) if app.pending_pick.is_some() => {}
                        (KeyCode::Char('c'), KeyModifiers::CONTROL) => {
                            if let Some(c) = &cancel { c.cancel(); } else { app.quit = true; }
                        }
                        // Tab leaves an option list for the composer, to answer in your own words.
                        (KeyCode::Tab, _) if app.pending_ask.is_some() && app.pending_ask_sel.is_some() => {
                            app.pending_ask_sel = None;
                        }
                        // Tab accepts the ghost next-prompt suggestion into the composer.
                        (KeyCode::Tab, _) if app.ghost.is_some() && app.input.is_empty() => {
                            app.input = app.ghost.take().unwrap_or_default();
                            app.cursor = app.input.chars().count();
                        }
                        (KeyCode::Esc, _) => {
                            // A pending ask_user_question? Esc declines it (answer = None)
                            // and lets the turn continue on the model's own judgement.
                            if let Some(r) = app.pending_ask.take() {
                                let _ = r.send(None);
                                app.pending_ask_options.clear();
                                app.pending_ask_sel = None;
                                resume_after_ask(app);
                                app.begin(Part::Question);
                                app.push("  (question dismissed)".to_string(), App::dim());
                            } else if app.ghost.is_some() {
                                // A pending ghost? Esc dismisses it first (not the turn).
                                app.ghost = None;
                            } else if !app.input.is_empty() {
                                // Composer has text (typed or pasted): DOUBLE Esc clears the whole
                                // thing (chips + attached images too), so an unwanted prompt is
                                // abandoned at once instead of backspaced char by char. The first
                                // Esc arms it and hints; a second within the window clears.
                                let now = std::time::Instant::now();
                                let armed = last_esc
                                    .map(|t| now.duration_since(t) < ESC_CLEAR_WINDOW)
                                    .unwrap_or(false);
                                if armed {
                                    // Stash the abandoned draft into history BEFORE clearing, so
                                    // ↑ brings it back - a cleared paste/prompt is recoverable,
                                    // never lost (matches Claude). Expand any paste chips so the
                                    // recalled text is the full original, not the `[pasted]` marker.
                                    let draft =
                                        expand_pastes(&std::mem::take(&mut app.input), &app.pending_pastes);
                                    record_prompt(app, draft.trim());
                                    app.cursor = 0;
                                    app.draft = None;
                                    app.pending_pastes.clear();
                                    app.pending_images.clear();
                                    app.ghost = None;
                                    last_esc = None;
                                } else {
                                    last_esc = Some(now);
                                }
                            } else if let Some(c) = &cancel {
                                c.cancel();
                            }
                        }
                        // An option is highlighted: Enter answers with it, whatever the composer
                        // holds, so a half-typed draft never overrides the picked row.
                        (KeyCode::Enter, _)
                            if app.pending_ask.is_some() && app.pending_ask_sel.is_some() =>
                        {
                            let sel = app.pending_ask_sel.take().unwrap_or(0);
                            let answer = app.pending_ask_options.get(sel).cloned();
                            // "Other" is not an answer, it is the way to write one: hand the
                            // composer back with the question still pending.
                            if answer.as_deref() == Some(OTHER_OPTION) {
                                app.begin(Part::Question);
                                app.push("  ↳ answering in your own words".to_string(), App::dim());
                                continue;
                            }
                            let reply = app.pending_ask.take();
                            app.pending_ask_options.clear();
                            resume_after_ask(app);
                            if let Some(r) = reply {
                                match answer {
                                    Some(a) => {
                                        app.begin(Part::Question);
                                        app.push(format!("  ↳ {a}"), App::dim());
                                        let _ = r.send(Some(a));
                                    }
                                    None => {
                                        let _ = r.send(None);
                                    }
                                }
                            }
                            continue;
                        }
                        (KeyCode::Enter, KeyModifiers::ALT) => {
                            app.input.insert(app.cursor, '\n'); // multiline: Alt+Enter = newline
                            app.cursor += 1;
                        }
                        (KeyCode::Enter, _) => {
                            let text = app.input.trim().to_string();
                            // Answering a pending ask_user_question: the composer submit IS
                            // the answer, routed back to the waiting tool - NOT a new turn.
                            if let Some(r) = app.pending_ask.take() {
                                app.input.clear();
                                app.cursor = 0;
                                app.hist_idx = None;
                                app.pending_ask_options.clear();
                                app.pending_ask_sel = None;
                                resume_after_ask(app);
                                if text.is_empty() {
                                    let _ = r.send(None);
                                } else {
                                    app.begin(Part::Question);
                                    app.push(format!("  ↳ {text}"), App::dim());
                                    let _ = r.send(Some(text));
                                }
                                continue;
                            }
                            if text.is_empty() { continue; }
                            // Slash commands run in the TUI, not sent to the model. A
                            // command token never contains '/', so an absolute path like
                            // /Users/…/x.png falls through to the model instead of being
                            // mis-parsed as an unknown command.
                            let is_slash_cmd = text.strip_prefix('/').is_some_and(|c| {
                                !c.split_whitespace().next().unwrap_or("").contains('/')
                            });
                            // While a turn runs, a normal message joins it at the next step. Up
                            // recalls it until then. Slash commands still run immediately.
                            if app.working.is_some() && !is_slash_cmd {
                                // Images are attached when a turn starts, so a message carrying
                                // one waits for the next turn instead of joining this one.
                                match app.inbox.clone().filter(|_| app.pending_images.is_empty()) {
                                    Some(inbox) => {
                                        // The model needs the pasted text, not its chip.
                                        let full = expand_pastes(&text, &app.pending_pastes);
                                        app.pending_pastes.clear();
                                        record_prompt(app, &full);
                                        inbox.lock().unwrap().push(Inbound::User(full));
                                    }
                                    // Recorded on flush by start_turn, not here, to avoid a double entry.
                                    None => app.queued.push_back(text),
                                }
                                app.input.clear();
                                app.cursor = 0;
                                app.hist_idx = None;
                                continue;
                            }
                            if let Some(cmd) = text.strip_prefix('/').filter(|_| is_slash_cmd) {
                                record_prompt(app, &text); // slash commands recall too (resets hist_idx)
                                app.input.clear();
                                app.cursor = 0;
                                app.begin(Part::Note);
                                match cmd.split_whitespace().next().unwrap_or("") {
                                    "quit" | "q" | "exit" => app.quit = true,
                                    "clear" => {
                                        session.clear();
                                        app.rows.clear();
                                        app.spacer = Spacer::new();
                                        app.last_turn = None;
                                        app.begin(Part::Note);
                                        app.push("(session cleared)", App::dim());
                                    }
                                    "imageq" | "imageQ" => {
                                        let arg =
                                            cmd.split_whitespace().nth(1).unwrap_or("").to_lowercase();
                                        match arg.as_str() {
                                            "low" | "medium" | "high" => {
                                                std::env::set_var("OXIO_IMAGE_QUALITY", &arg);
                                                app.push(format!("image quality → {arg}"), App::dim());
                                            }
                                            "" => {
                                                let cur = std::env::var("OXIO_IMAGE_QUALITY")
                                                    .unwrap_or_else(|_| "medium (default)".into());
                                                app.push(
                                                    format!("image quality: {cur} · usage: /imageQ low|medium|high"),
                                                    App::dim(),
                                                );
                                            }
                                            _ => app.push("usage: /imageQ low|medium|high", App::dim()),
                                        }
                                    }
                                    "suggest" => {
                                        app.suggest = !app.suggest;
                                        app.ghost = None;
                                        let note = if suggest_provider.is_none() {
                                            "next-prompt suggestions on, but no primary provider resolved"
                                        } else if app.suggest {
                                            "next-prompt suggestions on (Tab to accept the ghost hint)"
                                        } else {
                                            "next-prompt suggestions off"
                                        };
                                        app.push(note, App::dim());
                                    }
                                    "remember" => {
                                        // /remember [global] <fact> - YOU set the scope, no model
                                        // guessing. First token "global" → user-wide; else project.
                                        let rest = cmd.split_once(char::is_whitespace).map(|(_, r)| r).unwrap_or("").trim();
                                        let (global, fact) = match rest.strip_prefix("global") {
                                            Some(f) if f.is_empty() || f.starts_with(char::is_whitespace) => (true, f.trim()),
                                            _ => (false, rest),
                                        };
                                        if fact.is_empty() {
                                            app.push("usage: /remember [global] <fact>  (global = all projects; default = this project)", App::dim());
                                        } else {
                                            let res = if global {
                                                memory::append_global_memory(fact)
                                            } else {
                                                memory::append_memory(fact)
                                            };
                                            match res {
                                                Ok(()) => app.push(
                                                    format!("remembered ({}): {fact}", if global { "global" } else { "project" }),
                                                    App::dim(),
                                                ),
                                                Err(e) => app.push(format!("remember failed: {e}"), App::dim()),
                                            }
                                        }
                                    }
                                    "model" => {
                                        let rest = cmd.split_once(char::is_whitespace).map(|(_, r)| r).unwrap_or("").trim();
                                        // Bare `/model` → the arrow-key picker (same UX as first-run
                                        // onboarding): scan every configured endpoint + famous locals and
                                        // list every model to arrow-select. Sub-verbs stay text-driven.
                                        if rest.is_empty() {
                                            app.push("scanning endpoints…".to_string(), App::dim());
                                            match build_connect_pick(&app.provider, &app.model).await {
                                                Some(p) => app.pending_pick = Some(p),
                                                None => app.push(
                                                    "no reachable endpoints - /model add <name> <url> [model] or /model cloud".to_string(),
                                                    App::dim(),
                                                ),
                                            }
                                            continue;
                                        }
                                        let (lines, action) = connect_cmd(rest, &app.provider);
                                        for line in lines {
                                            app.push(line, App::dim());
                                        }
                                        // Live rebuilds repoint the session's provider slot from the
                                        // now-saved config; the next turn uses it, transcript untouched.
                                        // (The compactor keeps the boot endpoint's context ceiling for
                                        // its 90% trigger - a minor budgeting imprecision, not a wire
                                        // fault: each adapter carries its own model id, so inference is
                                        // correct against the swapped machine/model immediately.)
                                        match action {
                                            ConnectAction::None => {}
                                            ConnectAction::SetCtx(tokens) => {
                                                compactor.set_context_window(Some(tokens));
                                                app.ctx_window = compactor.context_window();
                                            }
                                            ConnectAction::ListModels(url) => {
                                                app.push(format!("probing {url} …"), App::dim());
                                                let models = crate::served_models(&url).await;
                                                if models.is_empty() {
                                                    app.push(
                                                        "  (no models advertised, or endpoint unreachable)".to_string(),
                                                        App::dim(),
                                                    );
                                                } else {
                                                    app.push(format!("models on {} (→ = current):", app.provider), App::dim());
                                                    for m in &models {
                                                        let live = if *m == app.model { "→" } else { " " };
                                                        app.push(format!("  {live} {m}"), App::dim());
                                                    }
                                                    app.push("  /model <model> to switch".to_string(), App::dim());
                                                }
                                            }
                                            ConnectAction::Scan => {
                                                let cfg2 = config::load().unwrap_or_default();
                                                // 1) New famous-default servers not already in config → offer to add.
                                                app.push("scanning local defaults for new servers…".to_string(), App::dim());
                                                let mut any_new = false;
                                                for (label, base) in providers::KNOWN_LOCAL_ENDPOINTS {
                                                    if cfg2.providers.values().any(|pc| pc.base_url.as_deref() == Some(*base)) {
                                                        continue;
                                                    }
                                                    let models = crate::served_models(base).await;
                                                    if let Some(m) = models.first() {
                                                        any_new = true;
                                                        let sugg = label.to_lowercase().replace([' ', '.'], "-");
                                                        app.push(format!("  + {label} ({base}) serves '{m}' - add: /model add {sugg} {base}"), App::dim());
                                                    }
                                                }
                                                if !any_new {
                                                    app.push("  no new local servers found.".to_string(), App::dim());
                                                }
                                                // 2) Re-probe each configured endpoint; refresh + flag stale.
                                                // Conservative: unreachable is NOT proof of gone - hint, never auto-remove.
                                                app.push("refreshing configured endpoints…".to_string(), App::dim());
                                                for (name, pc) in &cfg2.providers {
                                                    let Some(url) = pc.base_url.clone() else { continue };
                                                    let served = crate::served_models(&url).await;
                                                    let pinned = pc.model.clone().unwrap_or_default();
                                                    if served.is_empty() {
                                                        app.push(format!("  {name} ○ unreachable - transient? if truly gone: /model remove {name}"), App::dim());
                                                    } else if pinned.is_empty() || served.iter().any(|m| m == &pinned) {
                                                        app.push(format!("  {name} ● ok ({} model(s))", served.len()), App::dim());
                                                    } else {
                                                        app.push(format!("  {name} ⚠ pinned '{pinned}' no longer served - /model {name} to adopt, or /model remove {name}"), App::dim());
                                                    }
                                                }
                                            }
                                            ConnectAction::SwitchMachine(name) => {
                                                // Verify the pinned model against what the machine serves
                                                // (probe /v1/models) - but NEVER auto-rewrite a working pin.
                                                // A pin absent from /v1/models may be a valid router ALIAS
                                                // (e.g. a router alias), so absence ≠ stale: only adopt when
                                                // NO model is pinned and the endpoint serves exactly one;
                                                // a list of many is the user's pick, never a guess. Probe empty (server down) → leave the pin alone.
                                                if let Ok(mut cfg2) = config::load() {
                                                    if let Some(url) = cfg2.providers.get(&name).and_then(|pc| pc.base_url.clone()) {
                                                        let served = crate::served_models(&url).await;
                                                        let pinned = cfg2.providers.get(&name).and_then(|pc| pc.model.clone()).unwrap_or_default();
                                                        if served.len() == 1 && pinned.is_empty() {
                                                            if let Some(first) = served.into_iter().next() {
                                                                if let Some(pc) = cfg2.providers.get_mut(&name) {
                                                                    pc.model = Some(first.clone());
                                                                }
                                                                let _ = config::save(&cfg2);
                                                                app.push(format!("no model pinned - using '{first}'"), App::dim());
                                                            }
                                                        } else if !pinned.is_empty() && !served.is_empty() && !served.iter().any(|m| m == &pinned) {
                                                            app.push(format!("note: '{pinned}' isn't in {name}'s model list - may be a valid alias; if wrong, /model set <model>"), App::dim());
                                                        }
                                                    }
                                                }
                                                match crate::resolve_chain_reload().await {
                                                    Ok((chain, cfg2)) => {
                                                        ctl.provider.set(chain);
                                                        app.provider = name.clone();
                                                        if let Some(pc) = cfg2.providers.get(&name) {
                                                            app.model = pc.model.clone().unwrap_or_default();
                                                        }
                                                        resync_ctx_window(app, compactor).await;
                                                        if app.model.is_empty() {
                                                            app.push(
                                                                format!("switched machine → {name} · NO MODEL (set one with /model set <model>)"),
                                                                App::dim(),
                                                            );
                                                        } else {
                                                            app.push(format!("switched machine → {name} · {}", app.model), App::dim());
                                                        }
                                                    }
                                                    Err(e) => app.push(
                                                        format!("connect: cannot build '{name}': {e} (config saved; restart to apply)"),
                                                        App::dim(),
                                                    ),
                                                }
                                            }
                                            ConnectAction::SwitchModel(id) => {
                                                match crate::resolve_chain_reload().await {
                                                    Ok((chain, _cfg2)) => {
                                                        ctl.provider.set(chain);
                                                        app.model = id.clone();
                                                        resync_ctx_window(app, compactor).await;
                                                        app.push(format!("switched model → {id} (on {})", app.provider), App::dim());
                                                    }
                                                    Err(e) => app.push(
                                                        format!("connect: cannot switch to model '{id}': {e} (config saved; restart to apply)"),
                                                        App::dim(),
                                                    ),
                                                }
                                            }
                                            ConnectAction::ProbePick(name) => {
                                                // Confirm step after `/model add`: probe the endpoint and
                                                // open the model picker; Enter connects + reloads live. If it
                                                // can't be reached, say so - the endpoint stays saved.
                                                match build_endpoint_pick(&name).await {
                                                    Some(p) => app.pending_pick = Some(p),
                                                    None => app.push(
                                                        format!("  '{name}' unreachable or serves no models - endpoint saved; run /model once it's up to pick a model"),
                                                        App::dim(),
                                                    ),
                                                }
                                            }
                                        }
                                    }
                                    #[cfg(feature = "mcp")]
                                    "mcp" => {
                                        let rest = cmd.split_once(char::is_whitespace).map(|(_, r)| r.trim()).unwrap_or("");
                                        let mut parts = rest.split_whitespace();
                                        match parts.next() {
                                            None | Some("list") => {
                                                #[cfg(feature = "mcp")]
                                                let ide_ver = mcp::ide_version();
                                                #[cfg(not(feature = "mcp"))]
                                                let ide_ver: Option<String> = None;
                                                // The editor bridge is an MCP connection too: show its LIVE version so the
                                                // user can confirm which extension build is running (a reload can lag the
                                                // installed version), or that no editor is connected.
                                                let ide_line = match ide_ver {
                                                    Some(v) => format!("  ide  editor bridge · oxio-ide {v} ● connected"),
                                                    None => "  ide  editor bridge ○ not connected (run oxio from the editor's terminal)".to_string(),
                                                };
                                                app.push("mcp servers:".to_string(), App::dim());
                                                if let Ok(cfg) = config::load() {
                                                    for (n, sc) in &cfg.mcp {
                                                        let target = sc.url.clone().or_else(|| sc.command.clone()).unwrap_or_default();
                                                        app.push(format!("  {n}  {target}"), App::dim());
                                                    }
                                                }
                                                app.push(ide_line, App::dim());
                                                app.push("  /mcp add <name> <url | command…> · /mcp connect <name> · /mcp remove <name>".to_string(), App::dim());
                                            }
                                            Some("add") => {
                                                let name = parts.next().unwrap_or("").to_string();
                                                let spec: Vec<String> = parts.map(|s| s.to_string()).collect();
                                                if name.is_empty() || spec.is_empty() {
                                                    app.push("usage: /mcp add <name> <url | command [args…]>".to_string(), App::dim());
                                                } else {
                                                    // URL first token = remote; otherwise command + args = stdio.
                                                    let entry = if spec[0].starts_with("http://") || spec[0].starts_with("https://") {
                                                        config::McpServerCfg { url: Some(spec[0].clone()), ..Default::default() }
                                                    } else {
                                                        config::McpServerCfg { command: Some(spec[0].clone()), args: spec[1..].to_vec(), ..Default::default() }
                                                    };
                                                    if let Ok(mut cfg) = config::load() {
                                                        cfg.mcp.insert(name.clone(), entry.clone());
                                                        let _ = config::save(&cfg);
                                                    }
                                                    if let Some(conn) = &ctl.mcp {
                                                        app.push(format!("connecting mcp '{name}'…"), App::dim());
                                                        match conn.connect(&name, &entry).await {
                                                            Ok(n) => app.push(format!("mcp {name} ● connected ({n} tool(s)) · saved"), App::dim()),
                                                            Err(e) => app.push(format!("mcp {name} ○ saved, but connect failed: {e}"), App::dim()),
                                                        }
                                                    }
                                                }
                                            }
                                            Some("connect") => {
                                                let name = parts.next().unwrap_or("").to_string();
                                                match config::load().ok().and_then(|c| c.mcp.get(&name).cloned()) {
                                                    Some(sc) => {
                                                        if let Some(conn) = &ctl.mcp {
                                                            app.push(format!("connecting mcp '{name}'…"), App::dim());
                                                            match conn.connect(&name, &sc).await {
                                                                Ok(n) => app.push(format!("mcp {name} ● connected ({n} tool(s))"), App::dim()),
                                                                Err(e) => app.push(format!("mcp {name} ○ failed: {e}"), App::dim()),
                                                            }
                                                        }
                                                    }
                                                    None => app.push(format!("no mcp '{name}' - /mcp add <name> <url | command…>"), App::dim()),
                                                }
                                            }
                                            Some("remove") | Some("rm") => {
                                                let name = parts.next().unwrap_or("").to_string();
                                                if let Ok(mut cfg) = config::load() {
                                                    if cfg.mcp.remove(&name).is_some() {
                                                        let _ = config::save(&cfg);
                                                        if let Some(conn) = &ctl.mcp {
                                                            conn.disconnect(&name);
                                                        }
                                                        app.push(format!("removed mcp '{name}' (disconnected)"), App::dim());
                                                    } else {
                                                        app.push(format!("no mcp '{name}'"), App::dim());
                                                    }
                                                }
                                            }
                                            Some(other) => app.push(format!("unknown: /mcp {other} - list | add | connect | remove"), App::dim()),
                                        }
                                    }
                                    "think" => {
                                        use std::sync::atomic::Ordering;
                                        let rest = cmd.split_once(char::is_whitespace).map(|(_, r)| r.trim()).unwrap_or("");
                                        let cur = ctl.thinking.load(Ordering::Relaxed);
                                        let label = |v: u8| match v { 1 => "on", 2 => "off", _ => "auto (model default)" };
                                        match rest {
                                            "on" => { ctl.thinking.store(1, Ordering::Relaxed); app.push("thinking → on (sends enable_thinking=true)".to_string(), App::dim()); }
                                            "off" => { ctl.thinking.store(2, Ordering::Relaxed); app.push("thinking → off (sends enable_thinking=false)".to_string(), App::dim()); }
                                            "auto" => { ctl.thinking.store(0, Ordering::Relaxed); app.push("thinking → auto (no flag sent; model decides)".to_string(), App::dim()); }
                                            "" => app.push(format!("thinking is {} · /think on|off|auto", label(cur)), App::dim()),
                                            _ => app.push("usage: /think on|off|auto".to_string(), App::dim()),
                                        }
                                    }
                                    "help" | "h" => {
                                        // Per-command education: each command with a
                                        // one-line "what it delivers". Commands that take arguments print
                                        // their own usage when run with no/invalid args.
                                        for line in [
                                            "commands - type one; those with options print usage when run bare:",
                                            "  /model      arrow-pick a model to connect (bare /model); sub-verbs: list/add/remove/cloud/scan/models/ctx",
                                            "  /mcp        manage MCP servers: /mcp (list) · /mcp add <name> <url|command…> · /mcp connect/remove <name>",
                                            "  /think        toggle model thinking/reasoning: /think on | off | auto",
                                            "  /remember     save a durable fact to memory: /remember <fact>  (·/remember global for user-wide)",
                                            "  /compact      summarize the session now to reclaim context budget",
                                            "  /undo         revert the last file write a tool made",
                                            "  /stop <task>  stop a background task or agent (number from the list under the input)",
                                            "  /open         reopen the last rendered page in the browser: /open [title]",
                                            "  /suggest      toggle ghost next-prompt suggestions (Tab accepts)",
                                            "  /imageQ       set generated-image quality: /imageQ low | medium | high",
                                            "  /clear        clear the screen and scrollback",
                                            "  /help         this list      /quit  exit oxio",
                                        ] {
                                            app.push(line.to_string(), App::dim());
                                        }
                                        app.push(
                                            "keys: Alt+Enter newline · Up/Down history · Ctrl-A/E/U/K/W edit · Esc interrupt · Tab accept suggestion",
                                            App::dim(),
                                        );
                                        app.push("source & issues: github.com/limkcreply/oxio", App::dim());
                                    }
                                    "undo" => {
                                        let m = snapshots.undo().unwrap_or_else(|| "(nothing to undo)".into());
                                        app.push(m, App::dim());
                                    }
                                    "stop" => {
                                        let arg = text.split_whitespace().nth(1).unwrap_or("");
                                        let m = match (arg.parse::<u64>(), &app.tasks) {
                                            (Ok(id), Some(t)) if t.stop(id) => format!("stopped task {id}"),
                                            (Ok(id), _) => format!("no task {id}"),
                                            _ => "usage: /stop <task number>".to_string(),
                                        };
                                        app.push(m, App::dim());
                                    }
                                    "compact" => {
                                        if session.is_empty() {
                                            app.push("(nothing to compact)", App::dim());
                                        } else {
                                            let n = session.len();
                                            match compactor.compact_history(session.snapshot()).await {
                                                Ok(c) => {
                                                    session.replace(c);
                                                    app.push(format!("compacted session ({n} messages)"), App::dim());
                                                }
                                                Err(e) => app.push(format!("[compact failed: {e}]"), App::dim()),
                                            }
                                        }
                                    }
                                    "open" => {
                                        // Local mirror of a reopen-last-artifact keybind: re-open a
                                        // render_page artifact in the browser (no re-render). Bare
                                        // `/open` reopens the most recent; `/open <title>` matches one.
                                        let arg = cmd.split_once(char::is_whitespace).map(|(_, r)| r.trim().to_lowercase()).unwrap_or_default();
                                        let target = if arg.is_empty() {
                                            tools::latest_artifact()
                                        } else {
                                            tools::artifact_list().into_iter().find(|(t, _)| t.contains(&arg))
                                        };
                                        match target {
                                            Some((title, url)) => {
                                                tools::open_url(&url);
                                                app.push(format!("opened {title} → {url}"), App::dim());
                                            }
                                            None => {
                                                let list = tools::artifact_list();
                                                if list.is_empty() {
                                                    app.push("no local page is open - render one first, then /open reopens it", App::dim());
                                                } else {
                                                    let names: Vec<String> = list.iter().map(|(t, _)| t.clone()).collect();
                                                    app.push(format!("open pages: {} · /open <title>", names.join(", ")), App::dim());
                                                }
                                            }
                                        }
                                    }
                                    other => app.push(format!("unknown command: /{other} (try /help)"), App::dim()),
                                }
                                continue;
                            }
                            app.input.clear();
                            app.cursor = 0;
                            let sel = crate::ide::fetch_selection().await;
                            let (rx, tok) = start_turn(app, text, sel, true);
                            sink_rx = rx;
                            cancel = Some(tok);
                        }
                        // ↑/↓ move the highlight only: the choice stays out of the composer,
                        // which belongs to a typed answer. Either key re-enters the list.
                        (KeyCode::Up, _) if app.pending_ask.is_some() && !app.pending_ask_options.is_empty() => {
                            let n = app.pending_ask_options.len();
                            app.pending_ask_sel = Some(match app.pending_ask_sel {
                                None => n - 1,
                                Some(0) => 0,
                                Some(i) => i - 1,
                            });
                        }
                        (KeyCode::Down, _) if app.pending_ask.is_some() && !app.pending_ask_options.is_empty() => {
                            let n = app.pending_ask_options.len();
                            app.pending_ask_sel = Some(match app.pending_ask_sel {
                                None => 0,
                                Some(i) if i + 1 < n => i + 1,
                                Some(i) => i,
                            });
                        }
                        (KeyCode::Up, _) if app.input.is_empty() && app.waiting() > 0 => {
                            // Recall the last message not yet delivered, to edit or hold it back.
                            // Only the user's own messages come back, never an oxio notice.
                            let from_inbox = app.inbox.as_ref().and_then(|i| {
                                let mut items = i.lock().unwrap();
                                let at = items.iter().rposition(|x| matches!(x, Inbound::User(_)))?;
                                match items.remove(at) {
                                    Inbound::User(text) => Some(text),
                                    Inbound::Notice(_) => None,
                                }
                            });
                            if let Some(last) = from_inbox.or_else(|| app.queued.pop_back()) {
                                app.input = last;
                                app.cursor = app.input.len();
                            }
                        }
                        (KeyCode::Up, _) if !app.history.is_empty() => {
                            let i = match app.hist_idx {
                                Some(0) => 0,
                                Some(i) => i - 1,
                                None => {
                                    // Entering history: stash the unsent draft so Down restores it.
                                    app.draft = Some(app.input.clone());
                                    app.history.len() - 1
                                }
                            };
                            app.hist_idx = Some(i);
                            app.input = app.history[i].clone();
                            app.cursor = app.input.len();
                        }
                        (KeyCode::Down, _) => match app.hist_idx {
                            Some(i) if i + 1 < app.history.len() => {
                                app.hist_idx = Some(i + 1);
                                app.input = app.history[i + 1].clone();
                                app.cursor = app.input.len();
                            }
                            Some(_) => {
                                // Past the newest entry → restore the stashed draft, not blank.
                                app.hist_idx = None;
                                app.input = app.draft.take().unwrap_or_default();
                                app.cursor = app.input.len();
                            }
                            None => {}
                        },
                        (KeyCode::Left, _) => { app.cursor = prev_boundary(&app.input, app.cursor); }
                        (KeyCode::Right, _) => { app.cursor = next_boundary(&app.input, app.cursor); }
                        (KeyCode::Home, _) | (KeyCode::Char('a'), KeyModifiers::CONTROL) => {
                            app.cursor = 0;
                        }
                        (KeyCode::End, _) | (KeyCode::Char('e'), KeyModifiers::CONTROL) => {
                            app.cursor = app.input.len();
                        }
                        (KeyCode::Char('u'), KeyModifiers::CONTROL) => {
                            app.input.replace_range(..app.cursor, ""); // clear to line start
                            app.cursor = 0;
                        }
                        (KeyCode::Char('k'), KeyModifiers::CONTROL) => {
                            app.input.truncate(app.cursor); // clear to line end
                        }
                        (KeyCode::Char('w'), KeyModifiers::CONTROL) if app.cursor > 0 => {
                            let p = prev_word(&app.input, app.cursor); // delete previous word
                            app.input.replace_range(p..app.cursor, "");
                            app.cursor = p;
                        }
                        (KeyCode::Backspace, _) if app.cursor > 0 => {
                            app.ghost = None; // editing dismisses the suggestion
                            let prev = prev_boundary(&app.input, app.cursor);
                            app.input.replace_range(prev..app.cursor, "");
                            app.cursor = prev;
                        }
                        (KeyCode::Char(ch), _) => {
                            app.ghost = None; // typing dismisses the suggestion
                            app.input.insert(app.cursor, ch);
                            app.cursor += ch.len_utf8();
                        }
                        _ => {}
                    }
                } else if maybe_key.is_none() {
                    app.quit = true;
                }
            }
            Some(ev) = sink_rx.recv() => {
                match ev {
                    StreamEvent::TextDelta(t) => {
                        app.out_chars += t.len();
                        if !t.trim().is_empty() {
                            app.begin(Part::Prose);
                        }
                        app.live.push_str(&t);
                        // Flush completed lines to scrollback; keep the trailing partial.
                        while let Some(nl) = app.live.find('\n') {
                            let line = app.live[..nl].to_string();
                            app.push(line, Style::default());
                            app.live.replace_range(..=nl, "");
                        }
                    }
                    StreamEvent::ThinkingDelta(t) => {
                        if !t.trim().is_empty() {
                            app.begin(Part::Thinking);
                        }
                        app.think.push_str(&t);
                        while let Some(nl) = app.think.find('\n') {
                            let line = app.think[..nl].to_string();
                            app.push(line, App::dim());
                            app.think.replace_range(..=nl, "");
                        }
                    }
                    StreamEvent::Notice { level, text } => {
                        let t = text.trim_start();
                        // The kernel sends a tool call as "→ x" then "✓ x" or "✗ x". The
                        // dispatch line lives on the indicator row, so scrollback shows the
                        // call once, as its result header.
                        if let Some(running) = text.strip_prefix('\u{2192}') {
                            app.tool_calls += 1;
                            app.running_tool = Some(running.trim().to_string());
                            continue;
                        }
                        let is_result = t.starts_with('\u{2713}') || t.starts_with('\u{2717}');
                        let style = if is_result {
                            app.running_tool = None;
                            app.begin(Part::Tool);
                            Style::default().add_modifier(Modifier::BOLD)
                        } else if matches!(level, NoticeLevel::Warn) {
                            Style::default().fg(Color::Yellow)
                        } else {
                            App::dim()
                        };
                        if !is_result && !t.starts_with('\u{23bf}') {
                            app.begin(Part::Note);
                        }
                        for line in text.split('\n') {
                            let line = if is_result { line.trim_start() } else { line };
                            app.push(line.to_string(), style);
                        }
                    }
                    StreamEvent::UserMessageArrived(text) => {
                        app.begin(Part::Prompt);
                        app.push(format!("❯ {text}"), user_hl());
                    }
                    StreamEvent::AgentActivity { agent, text, .. } => {
                        if text.starts_with('\u{2192}') {
                            app.tool_calls += 1;
                        }
                        match app.agents.iter_mut().find(|p| p.name == agent) {
                            Some(pane) => pane.note(&text),
                            None => {
                                let mut pane = AgentPane {
                                    name: agent,
                                    task: String::new(),
                                    outcome: String::new(),
                                    recent: std::collections::VecDeque::new(),
                                    done: false,
                                };
                                pane.note(&text);
                                app.agents.push(pane);
                                // By name, so the panes read #1, #2, #3 rather than in
                                // whichever order the agents happened to emit first.
                                app.agents.sort_by(|a, b| a.name.cmp(&b.name));
                            }
                        }
                    }
                    StreamEvent::Done { usage, .. } => {
                        // A model STEP finished: bank usage and commit the streamed text
                        // to the transcript, but keep `working` LIT - the turn may still
                        // run tool calls / more model steps. Settling happens on done_rx.
                        app.total_in += usage.input_tokens;
                        app.total_out += usage.output_tokens;
                        if let Some(c) = cost_usd(&usage, &app.pricing, &app.model) {
                            app.cost = Some(app.cost.unwrap_or(0.0) + c);
                        }
                        app.commit_stream();
                    }
                    _ => {}
                }
            }
            Some(()) = done_rx.recv() => {
                // The WHOLE turn finished (all steps + tool calls). Now settle: fold any
                // trailing text, stop the indicator, refresh status, idle the tab, bell.
                app.commit_stream();
                if let Some(t) = app.running_tool.take() {
                    app.begin(Part::Tool);
                    app.push(format!("\u{2192} {t} (stopped)"), App::dim());
                }
                if let Some(started) = app.working {
                    app.last_turn = Some(format!(
                        "worked {} \u{b7} done {}",
                        fmt_elapsed(started.elapsed().as_secs()),
                        clock(app.tz_offset)
                    ));
                }
                app.working = None;
                app.agents.clear();
                app.out_chars = 0;
                cancel = None;
                app.ctx_used = context::estimate_tokens(&session.snapshot());
                app.git_branch = git_branch(); // refresh once per turn (cached, not per-frame)
                app.project = git_root();
                // Title returns to idle via the loop-top sync (working → false). Ring the
                // bell through the backend (single writer) if the user has switched away.
                if !focused {
                    let _ = crossterm::execute!(term.backend_mut(), crossterm::style::Print("\u{7}"));
                }
                // Anything that came in after the turn's last step goes out next: oxio's own
                // notices first, as one turn, then the user's messages in order.
                let mut notices = Vec::new();
                if let Some(inbox) = app.inbox.take() {
                    let left = std::mem::take(&mut *inbox.lock().unwrap());
                    let mut users = 0;
                    for item in left {
                        match item {
                            Inbound::User(text) => {
                                app.queued.insert(users, text);
                                users += 1;
                            }
                            Inbound::Notice(text) => notices.push(text),
                        }
                    }
                }
                if !notices.is_empty() {
                    let (rx, tok) = start_turn(app, notices.join("\n\n"), None, false);
                    sink_rx = rx;
                    cancel = Some(tok);
                } else if let Some(next) = app.queued.pop_front() {
                    let sel = crate::ide::fetch_selection().await;
                    let (rx, tok) = start_turn(app, next, sel, true);
                    sink_rx = rx;
                    cancel = Some(tok);
                } else if app.suggest {
                    // Ghost next-prompt suggestion: predict off the UI thread with the
                    // primary model, then park it in app.ghost via ghost_tx (Tab accepts).
                    if let Some((prov, model)) = &suggest_provider {
                        let convo = recent_convo(&session.snapshot());
                        if !convo.is_empty() {
                            let (prov, model, gtx) = (prov.clone(), model.clone(), ghost_tx.clone());
                            tokio::spawn(async move {
                                let ctx = Ctx::default();
                                if let Some(s) = crate::suggest_next(&prov, &model, &convo, &ctx).await {
                                    let _ = gtx.send(s);
                                }
                            });
                        }
                    }
                }
            }
            Some(td) = task_rx.recv() => {
                let (text, line) = crate::task_notice(&td);
                app.begin(Part::Note);
                app.push(line, App::dim());
                match (&app.working, &app.inbox) {
                    (Some(_), Some(inbox)) => inbox.lock().unwrap().push(Inbound::Notice(text)),
                    _ => {
                        let (rx, tok) = start_turn(app, text, None, false);
                        sink_rx = rx;
                        cancel = Some(tok);
                    }
                }
            }
            Some(g) = ghost_rx.recv() => {
                // Only show the suggestion if the user hasn't started typing in the meantime.
                if app.input.is_empty() && app.working.is_none() {
                    app.ghost = Some(g);
                }
            }
            // One card at a time. Main and background agents can ask together, and taking a
            // second request would drop the first one's reply, which reads as a refusal.
            Some((req, resp)) = appr_rx.recv(), if app.pending.is_none() => {
                // Show a colored diff preview of the pending edit so the user SEES which
                // lines change (red removed, green added) before allowing - not blind.
                let diff = tools::diff_preview(&req.tool, &req.input);
                if !diff.is_empty() {
                    app.begin(Part::Approval);
                    let shown = diff.len().min(60);
                    for (kind, line) in diff.iter().take(shown) {
                        let style = match kind {
                            '-' => Style::default().fg(Color::Red),
                            '+' => Style::default().fg(Color::Green),
                            '#' => Style::default().add_modifier(Modifier::BOLD),
                            _ => App::dim(),
                        };
                        let prefix = match kind {
                            '-' | '+' => *kind,
                            _ => ' ',
                        };
                        app.push(format!("{prefix} {line}"), style);
                    }
                    if diff.len() > shown {
                        app.push(format!("  … {} more lines", diff.len() - shown), App::dim());
                    }
                }
                app.pending = Some(resp);
                app.pending_summary = req.summary;
                app.approval_typing = false;
            }
            // ask_user_question: the tool routes its question here (never a blocking stdin
            // read). The question goes to scrollback; options take over the composer as a
            // highlighted list, so the first row is already armed for Enter.
            Some(req) = ask_rx.recv() => {
                app.begin(Part::Question);
                app.push(format!("  ? {}", req.question), Style::default().add_modifier(Modifier::BOLD));
                if req.options.is_empty() {
                    app.push("  type your answer and press Enter · Esc to skip".to_string(), App::dim());
                    app.pending_ask_sel = None;
                } else {
                    app.pending_ask_sel = Some(0);
                }
                app.pending_ask = Some(req.resp);
                app.pending_ask_options = req.options;
                if !app.pending_ask_options.is_empty() {
                    app.pending_ask_options.push(OTHER_OPTION.to_string());
                }
                app.ask_started = Some(Instant::now());
            }
            // Background MCP connect results - stream in as each server resolves, so the
            // input box was usable immediately and status fills in place.
            Some((name, res)) = mcp_rx.recv() => {
                app.begin(Part::Banner);
                match res {
                    Ok(n) => app.push(format!("  mcp    {name}  ● connected ({n} tool(s))"), App::dim()),
                    Err(e) => app.push(format!("  mcp    {name}  ○ offline - {}", e.lines().next().unwrap_or("unreachable")), App::dim()),
                }
            }
            // The editor diff answered a write approval first: drop the still-open CLI prompt so it
            // does not linger waiting for a keypress that is no longer needed.
            Some(()) = appr_cancel_rx.recv() => {
                if app.pending.take().is_some() {
                    app.pending_summary = String::new();
                    app.begin(Part::Approval);
                    app.push("  ⎿ answered in editor".to_string(), App::dim());
                }
            }
        }
    }
}

/// Re-resolve the context ceiling for whichever model is now live, and point both the
/// compaction trigger and the gauge at it. Without this a mid-session switch leaves both on
/// the boot model's window: unknown at boot means compaction never arms for the rest of the
/// session, and a larger boot window means it arms past the new model's real limit. Follows
/// the same precedence as launch - profile override, then `[models.<id>]`, then the
/// provider entry, then the endpoint - and says why when it still comes up empty.
async fn resync_ctx_window(app: &mut App, compactor: &Arc<context::Compactor>) {
    let Ok(cfg) = config::load() else { return };
    let profile_ceiling = cfg
        .profiles
        .get(&app.profile)
        .and_then(|p| p.context_ceiling)
        .map(|c| c as usize);
    let configured = profile_ceiling
        .or_else(|| cfg.models.get(&app.model).and_then(|m| m.context_window))
        .or_else(|| {
            cfg.providers
                .get(&app.provider)
                .and_then(|p| p.context_window)
        });
    let window = match configured {
        Some(w) => Some(w),
        None => match cfg
            .providers
            .get(&app.provider)
            .and_then(|p| p.base_url.clone())
        {
            Some(base) => {
                let probe = providers::probe_max_context(
                    &base,
                    &app.model,
                    crate::key_for_endpoint(&base).as_deref(),
                )
                .await;
                if let Some(why) = probe.reason() {
                    app.push(
                        format!("  context window unset - {why} · /model ctx <tokens> to set it"),
                        App::dim(),
                    );
                }
                match probe {
                    providers::CtxProbe::Found(n) => Some(n),
                    _ => None,
                }
            }
            None => None,
        },
    };
    compactor.set_context_window(window);
    app.ctx_window = compactor.context_window();
}

/// A question has been answered or dismissed: push the turn's start time forward by however
/// long the user took, so the elapsed figure counts model work and not the wait for a human.
fn resume_after_ask(app: &mut App) {
    if let Some(asked) = app.ask_started.take() {
        if let Some(started) = app.working {
            app.working = Some(started + asked.elapsed());
        }
    }
}

/// Rows the agent panel needs: a header per agent plus its kept action lines, inside a
/// border. Zero when nothing is running, so a normal turn looks exactly as before.
/// One line per running background task, under the composer. Long lists end in a count.
fn task_rows(app: &App) -> Vec<Line<'static>> {
    const SHOWN: usize = 4;
    let running = app.tasks.as_ref().map(|t| t.running()).unwrap_or_default();
    let mut lines: Vec<Line<'static>> = running
        .iter()
        .take(SHOWN)
        .map(|(id, label, secs)| {
            Line::styled(
                format!(
                    "  ⏵ {id} {} · {} · /stop {id}",
                    truncate_to(label, 60),
                    fmt_elapsed(*secs)
                ),
                App::dim(),
            )
        })
        .collect();
    if running.len() > SHOWN {
        lines.push(Line::styled(
            format!("  … {} more running", running.len() - SHOWN),
            App::dim(),
        ));
    }
    lines
}

fn agent_panel_rows(agents: &[AgentPane]) -> u16 {
    if agents.is_empty() {
        return 0;
    }
    let body: usize = agents.iter().map(|a| 1 + a.recent.len()).sum();
    (body + 2).min(16) as u16
}

/// One agent per header line, with its recent actions indented under it.
fn agent_panel_lines(agents: &[AgentPane], width: usize) -> Vec<Line<'static>> {
    let mut lines = Vec::new();
    for a in agents {
        let mark = if a.done { "\u{2713}" } else { "\u{2022}" };
        let mut head = format!("{mark} {} {}", a.name, a.task);
        if !a.outcome.is_empty() {
            head.push_str(&format!("  ({})", a.outcome));
        }
        lines.push(Line::styled(
            truncate_to(&head, width),
            if a.done {
                App::dim()
            } else {
                Style::default().add_modifier(Modifier::BOLD)
            },
        ));
        for r in &a.recent {
            lines.push(Line::styled(
                truncate_to(&format!("    {r}"), width),
                App::dim(),
            ));
        }
    }
    lines
}

/// Clip to the panel width so a long tool line never wraps and pushes panes off screen.
fn truncate_to(s: &str, width: usize) -> String {
    if s.chars().count() <= width {
        return s.to_string();
    }
    let mut out: String = s.chars().take(width.saturating_sub(1)).collect();
    out.push('\u{2026}');
    out
}

/// One frame of the INLINE viewport: in-turn indicator · framed composer · status bar.
/// History is NOT drawn here - it lives in the terminal's native scrollback (flushed
/// via `insert_before` in the event loop), so native scroll + selection work.
fn draw(f: &mut ratatui::Frame, app: &App) {
    let area = f.area(); // the inline viewport (height tracked to content by the event loop)
    let content_w = (area.width as usize).saturating_sub(4).max(1);
    let input_rows = composer_visual_rows(&app.input, content_w) as u16;
    // Spacer + indicator + status are fixed rows the composer cannot grow into.
    let max_input = area.height.saturating_sub(4).max(3);
    // While the connect picker is up, the middle region becomes the list panel (windowed),
    // sized to the visible window + borders, bounded by the viewport.
    let input_h = if let Some(p) = &app.pending_pick {
        let win = p.rows.len().clamp(1, 8) as u16;
        (win + 2).clamp(3, max_input)
    } else if app.pending_ask_sel.is_some() {
        let win = app.pending_ask_options.len().clamp(1, 8) as u16;
        (win + 2).clamp(3, max_input)
    } else {
        (input_rows + 2).clamp(3, max_input)
    };
    let agents_h = agent_panel_rows(&app.agents).min(area.height.saturating_sub(input_h + 4));
    let tasks = task_rows(app);
    let tasks_h = (tasks.len() as u16).min(area.height.saturating_sub(input_h + agents_h + 4));
    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            // Unconditional gap between the last scrollback line and the viewport. The
            // indicator below is blank only when idle, so without this the composer is
            // flush against the transcript exactly when something needs reading.
            Constraint::Length(1),
            Constraint::Length(1), // in-turn indicator / approval / queued
            // The indicator gets air on BOTH sides: it is a line about the work, not part
            // of the transcript above it nor of the composer below it.
            Constraint::Length(1),
            Constraint::Length(agents_h), // live sub-agent panes (0 when none)
            Constraint::Length(input_h),  // framed composer
            Constraint::Length(tasks_h),  // background tasks running (0 when none)
            Constraint::Length(1),        // status bar
        ])
        .split(area);
    if tasks_h > 0 {
        f.render_widget(Paragraph::new(tasks), chunks[5]);
    }
    if agents_h > 0 {
        let running = app.agents.iter().filter(|a| !a.done).count();
        let total = app.agents.len();
        let title = if running == 0 {
            format!(" {total} agents done ")
        } else {
            format!(" {running} of {total} agents running ")
        };
        let inner_w = (chunks[3].width as usize).saturating_sub(2).max(1);
        f.render_widget(
            Paragraph::new(agent_panel_lines(&app.agents, inner_w))
                .block(Block::default().borders(Borders::ALL).title(title)),
            chunks[3],
        );
    }

    // Indicator: approval prompt > working shimmer (+ queued count) > queued count > blank.
    const WORDS: [&str; 6] = [
        "Working",
        "Thinking",
        "Reasoning",
        "Crunching",
        "Cooking",
        "Churning",
    ];
    let indicator = if app.pending.is_some() {
        // Truncate the summary to the viewport width so the options are NEVER clipped off
        // the right edge (a long command must not hide the y/s/a/n choices). Compact opts.
        let prefix = "⚠ allow ";
        let opts = if app.approval_typing {
            "  [typing · Tab: back to y/n]"
        } else {
            "  [y/n · Tab: type]"
        };
        let width = area.width as usize;
        let budget = width.saturating_sub(prefix.chars().count() + 1 + opts.chars().count());
        let full = app.pending_summary.chars().count();
        let mut summary: String = app.pending_summary.chars().take(budget.max(6)).collect();
        if full > summary.chars().count() {
            summary.push('…');
        }
        Line::styled(
            format!("{prefix}{summary}?{opts}"),
            Style::default()
                .fg(Color::Yellow)
                .add_modifier(Modifier::BOLD),
        )
    } else if app.pending_ask.is_some() {
        // Waiting on a person, not on the model: no spinner and no elapsed counter, because
        // nothing is running and there is no reason to make the user feel timed.
        Line::styled(
            "? your turn - answer above, or Esc to skip",
            Style::default().fg(Color::Yellow),
        )
    } else if let Some(started) = app.working {
        let sp = SPINNER[app.tick % SPINNER.len()];
        let secs = started.elapsed().as_secs();
        let word = WORDS[(secs as usize / 6) % WORDS.len()]; // cycle every 6s (calm)
        let toks = app.out_chars / 4;
        let label = match &app.running_tool {
            Some(t) => truncate_to(t, (area.width as usize / 2).max(12)),
            None => format!("{word}…"),
        };
        let mut spans = shimmer_spans(&format!("{sp} {label}"), app.tick);
        spans.push(Span::styled(
            format!(
                " ({} · ↓{toks} tokens · Esc to interrupt)",
                fmt_elapsed(secs)
            ),
            App::dim(),
        ));
        if app.waiting() > 0 {
            spans.push(Span::styled(
                format!(" · {} waiting for the next step", app.waiting()),
                App::dim(),
            ));
        }
        Line::from(spans)
    } else if app.waiting() > 0 {
        Line::styled(format!("⏎ {} queued", app.waiting()), App::dim())
    } else if let Some(t) = &app.last_turn {
        Line::styled(format!("\u{2713} {t}"), App::dim())
    } else {
        Line::raw("")
    };
    f.render_widget(Paragraph::new(indicator), chunks[1]);

    // Framed composer; empty shows a dim placeholder. First line gets the "❯ " prompt,
    // continuation lines a matching 2-space indent.
    let accent = theme();
    let inner_w = (area.width as usize).saturating_sub(2); // inside the composer borders
    let (input_lines, caret_row, caret_col): (Vec<Line>, u16, u16) = if app.input.is_empty() {
        let row = if let Some(g) = &app.ghost {
            // Ghost next-prompt suggestion: dimmed after the prompt, with a Tab hint.
            Line::from(vec![
                Span::styled("❯ ", accent),
                Span::styled(g.clone(), App::dim()),
                Span::styled("  (Tab)", Style::default().fg(Color::DarkGray)),
            ])
        } else {
            Line::from(vec![
                Span::styled("❯ ", accent),
                Span::styled("send a message…", App::dim()),
            ])
        };
        (vec![row], 0, 2)
    } else {
        // Wrap to the width so nothing overflows off the right edge, and follow the caret.
        let (mut lines, cr, cc) = wrap_composer(&app.input, app.cursor, inner_w, accent);
        // First row only: a valid `/command` gets its token painted yellow (it is real) plus a dim
        // argument hint while no argument is typed (e.g. `/model [model]`). Short lines only, so the
        // override never fights the wrap.
        let first = app.input.split('\n').next().unwrap_or("");
        if first.chars().count() <= content_w {
            if let Some(cmd) = first
                .strip_prefix('/')
                .map(|r| r.split_whitespace().next().unwrap_or(""))
                .filter(|t| !t.is_empty())
                .and_then(slash_exact)
            {
                let token = format!("/{}", cmd.name);
                let rest = &first[token.len().min(first.len())..];
                let mut spans = vec![
                    Span::styled("❯ ", accent),
                    Span::styled(
                        token,
                        Style::default()
                            .fg(Color::Yellow)
                            .add_modifier(Modifier::BOLD),
                    ),
                    Span::raw(rest.to_string()),
                ];
                if rest.trim().is_empty() && !cmd.args.is_empty() {
                    spans.push(Span::styled(format!(" {}", cmd.args), App::dim()));
                }
                if let Some(first_line) = lines.first_mut() {
                    *first_line = Line::from(spans);
                }
            }
        }
        (lines, cr, cc)
    };
    let input_area = chunks[4];
    if let Some(p) = &app.pending_pick {
        // Connect picker: a windowed, scrolling, highlighted list in place of the composer.
        let win = (input_area.height.saturating_sub(2) as usize).max(1);
        let off = p.off.min(p.sel);
        let off = if p.sel >= off + win {
            p.sel + 1 - win
        } else {
            off
        };
        let mut lines: Vec<Line> = Vec::new();
        for i in 0..win {
            let idx = off + i;
            if idx >= p.rows.len() {
                break;
            }
            let selected = idx == p.sel;
            let marker = if selected { "▸ " } else { "  " };
            let style = if selected {
                user_hl()
            } else {
                Style::default()
            };
            lines.push(Line::styled(format!("{marker}{}", p.rows[idx]), style));
        }
        let more_up = off > 0;
        let more_dn = off + win < p.rows.len();
        let mut title = format!(" {} - ↑/↓ move · enter connect · esc cancel ", p.title);
        if more_up || more_dn {
            let n = if more_dn {
                p.rows.len() - (off + win)
            } else {
                0
            };
            title = format!(
                " {} - ↑/↓ · enter · esc{}{} ",
                p.title,
                if more_up { " · ↑more" } else { "" },
                if more_dn {
                    format!(" · {n}↓")
                } else {
                    String::new()
                }
            );
        }
        f.render_widget(
            Paragraph::new(lines).block(Block::default().borders(Borders::ALL).title(title)),
            input_area,
        );
    } else if let Some(sel) = app.pending_ask_sel {
        // Answering a question with options: the same highlighted list as the connect picker,
        // in place of the composer, so ↑/↓ visibly move a choice instead of editing text.
        let win = (input_area.height.saturating_sub(2) as usize).max(1);
        let off = if sel >= win { sel + 1 - win } else { 0 };
        let lines: Vec<Line> = app
            .pending_ask_options
            .iter()
            .enumerate()
            .skip(off)
            .take(win)
            .map(|(i, o)| {
                let on = i == sel;
                let style = if on { user_hl() } else { Style::default() };
                Line::styled(
                    format!("{}{}. {o}", if on { "▸ " } else { "  " }, i + 1),
                    style,
                )
            })
            .collect();
        let hidden = app.pending_ask_options.len().saturating_sub(off + win);
        let more = if hidden > 0 {
            format!(" · {hidden}↓")
        } else {
            String::new()
        };
        f.render_widget(
            Paragraph::new(lines).block(Block::default().borders(Borders::ALL).title(format!(
                " answer - ↑/↓ move · enter pick · tab type your own · esc skip{more} "
            ))),
            input_area,
        );
    } else {
        let inner_h = input_area.height.saturating_sub(2);
        let scroll = caret_row.saturating_sub(inner_h.saturating_sub(1));
        f.render_widget(
            Paragraph::new(input_lines)
                .scroll((scroll, 0))
                .block(Block::default().borders(Borders::ALL)),
            input_area,
        );
        // Caret (row/col already in wrapped space; col includes the 2-col prompt).
        let max_x = input_area.x + input_area.width.saturating_sub(2);
        let cx = (input_area.x + 1 + caret_col).min(max_x);
        let cy = input_area.y + 1 + caret_row.saturating_sub(scroll);
        f.set_cursor_position((cx, cy));
    }

    // Status bar.
    f.render_widget(Paragraph::new(status_line(app)), chunks[6]);
}

/// Config-driven status line: expand the user's
/// `[statusline]` template over live telemetry, or a sensible default. NOT hardcoded.
/// Placeholders: {time} {model} {provider} {profile} {cwd} {ctx_pct} {ctx_bar}
/// {in} {out} {cost} {cost_label}.
const DEFAULT_STATUSLINE: &str = "{time} · {model} · {approval} · {ctx_bar} {ctx_pct} · {cost}";

/// The live approval mode for the status line: `manual` or `auto`, or `deny`.
fn approval_label(app: &App) -> &'static str {
    match &app.auto {
        Some(a) if a.load(std::sync::atomic::Ordering::SeqCst) => "auto",
        Some(_) => "manual",
        None => app.approval,
    }
}

fn status_line(app: &App) -> Line<'static> {
    let bar_w = 12usize;
    // Window may be unknown (None): show a fresh bar, "?" percent, and used-only count -
    // never a fabricated ceiling or percentage.
    let known = app.ctx_window.filter(|w| *w > 0);
    let pct = known
        .map(|w| app.ctx_used.saturating_mul(100) / w)
        .unwrap_or(0);
    let pct_str = if known.is_some() {
        format!("{pct}%")
    } else {
        "?".to_string()
    };
    let filled = if known.is_some() {
        (pct * bar_w / 100).min(bar_w)
    } else {
        0
    };
    let bar = format!("[{}{}]", "=".repeat(filled), " ".repeat(bar_w - filled));
    let ctx_num = match known {
        Some(w) => format!("{}/{}", fmt_k(app.ctx_used as u64), fmt_k(w as u64)),
        None => format!("{} tok", fmt_k(app.ctx_used as u64)),
    };
    let window_str = match app.ctx_window {
        Some(w) => fmt_k(w as u64),
        None => "unset".to_string(),
    };
    // {cost} is a ready segment: "saved $x" when priced, else the token count.
    let cost = match app.cost {
        Some(v) => format!("{} ${v:.4}", app.cost_label),
        None => format!("{} tok", fmt_k(app.total_out)),
    };
    // Default (no custom template): per-field colours - time grey, model white, bar
    // green, ctx% cyan, tokens red, cost mustard, project purple.
    if app.statusline.is_none() {
        let mustard = Color::Rgb(200, 160, 60);
        let purple = Color::Rgb(180, 120, 220);
        let sep = || Span::styled(" · ", App::dim());
        let cost_span = match app.cost {
            Some(v) => Span::styled(
                format!("{} ${v:.4}", app.cost_label),
                Style::default().fg(mustard),
            ),
            None => Span::styled(
                format!("{} tok", fmt_k(app.total_out)),
                Style::default().fg(Color::Red),
            ),
        };
        let mut spans = vec![
            Span::raw(" "),
            Span::styled(clock(app.tz_offset), Style::default().fg(Color::DarkGray)),
            sep(),
            Span::styled(app.model.clone(), Style::default().fg(Color::White)),
            sep(),
            Span::styled(bar.clone(), Style::default().fg(Color::Green)),
            Span::raw(" "),
            Span::styled(pct_str.clone(), Style::default().fg(Color::Cyan)),
            sep(),
            Span::styled(
                // Context USED / window - same numerator as the bar/pct above, so they
                // agree. (total_out is output-only and belongs in {cost}, not here.)
                ctx_num.clone(),
                Style::default().fg(Color::Red),
            ),
            sep(),
            cost_span,
        ];
        // Git branch (blue) - only when in a repo; empty otherwise.
        if !app.git_branch.is_empty() {
            spans.push(sep());
            spans.push(Span::styled(
                app.git_branch.clone(),
                Style::default().fg(Color::Blue),
            ));
        }
        spans.push(sep());
        spans.push(Span::styled(
            app.project.clone(),
            Style::default().fg(purple),
        ));
        return Line::from(spans);
    }
    let remaining = if known.is_some() {
        format!("{}%", 100usize.saturating_sub(pct))
    } else {
        "?".to_string()
    };
    let reasoning = if app.reasoning.is_empty() {
        "-"
    } else {
        app.reasoning.as_str()
    };
    let tmpl = app.statusline.as_deref().unwrap_or(DEFAULT_STATUSLINE);
    // Each placeholder is filled from live state; unpriced/absent degrade cleanly.
    let s = tmpl
        .replace("{time}", &clock(app.tz_offset))
        .replace("{model}", &app.model)
        .replace("{reasoning}", reasoning) // reasoning-level
        .replace("{provider}", &app.provider)
        .replace("{profile}", &app.profile) // ≈ permission-profile
        .replace("{cwd}", &app.cwd)
        .replace("{git_branch}", &app.git_branch) // git-branch
        .replace("{project}", &app.project) // project-root
        .replace("{approval}", approval_label(app)) // approval-mode
        .replace("{host}", &app.host) // hostname
        .replace("{session}", &app.session_id) // thread-id
        .replace("{version}", env!("CARGO_PKG_VERSION")) // version
        .replace("{ctx_pct}", &pct_str) // context-used
        .replace("{ctx_remaining}", &remaining) // context-remaining
        .replace("{ctx_window}", &window_str) // context-window
        .replace("{ctx_bar}", &bar)
        .replace("{in}", &fmt_k(app.total_in)) // input-tokens
        .replace("{out}", &fmt_k(app.total_out)) // output-tokens
        .replace("{total}", &fmt_k(app.total_in + app.total_out)) // total-tokens-used
        .replace("{cost}", &cost) // thread dollar cost
        .replace("{cost_label}", app.cost_label);
    Line::styled(format!(" {s} "), App::dim())
}

/// Compact token count: `12k` above 1000, raw below.
fn fmt_k(n: u64) -> String {
    if n >= 1000 {
        format!("{}k", (n + 500) / 1000)
    } else {
        n.to_string()
    }
}

/// Current git branch (cached by the caller - run at startup + on turn-end, never
/// per frame). Empty if not a repo.
fn git_branch() -> String {
    std::process::Command::new("git")
        .args(["branch", "--show-current"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_default()
}

/// Previous UTF-8 char boundary before byte offset `i` (0 if none).
fn prev_boundary(s: &str, i: usize) -> usize {
    s[..i]
        .char_indices()
        .next_back()
        .map(|(b, _)| b)
        .unwrap_or(0)
}

/// Next UTF-8 char boundary after byte offset `i` (unchanged at end).
fn next_boundary(s: &str, i: usize) -> usize {
    s[i..].chars().next().map(|c| i + c.len_utf8()).unwrap_or(i)
}

/// Start of the word before byte offset `i` (skip trailing spaces, then a word).
fn prev_word(s: &str, i: usize) -> usize {
    let trimmed = s[..i].trim_end_matches(' ');
    trimmed.rfind(' ').map(|p| p + 1).unwrap_or(0)
}

/// Git project root (basename), cached by the caller. Empty if not a repo.
fn git_root() -> String {
    std::process::Command::new("git")
        .args(["rev-parse", "--show-toplevel"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| {
            let full = String::from_utf8_lossy(&o.stdout).trim().to_string();
            full.rsplit('/').next().unwrap_or(&full).to_string()
        })
        .unwrap_or_default()
}

/// Machine hostname (env, else the `hostname` command). Cached by the caller.
fn hostname() -> String {
    if let Ok(h) = std::env::var("HOSTNAME") {
        if !h.is_empty() {
            return h;
        }
    }
    std::process::Command::new("hostname")
        .output()
        .ok()
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_default()
}

/// Local timezone offset in seconds, from `date +%z` (e.g. `+1000` → 36000).
/// Computed once at startup; std gives no local offset without a dep.
fn tz_offset_secs() -> i64 {
    let out = std::process::Command::new("date").arg("+%z").output().ok();
    let z = out
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_default();
    // z like "+1000" / "-0530"
    if z.len() == 5 {
        if let (Ok(h), Ok(m)) = (z[1..3].parse::<i64>(), z[3..5].parse::<i64>()) {
            let mag = h * 3600 + m * 60;
            return if z.starts_with('-') { -mag } else { mag };
        }
    }
    0
}

/// Local wall-clock HH:MM (real local time, not UTC), applying the cached offset.
fn clock(offset_secs: i64) -> String {
    use std::time::{SystemTime, UNIX_EPOCH};
    let utc = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    let local = (utc + offset_secs).rem_euclid(86400);
    format!("{:02}:{:02}", local / 3600, (local % 3600) / 60)
}

#[cfg(test)]
mod tests {
    use super::{dropped_image_path, should_collapse_paste, wrap_text};

    #[test]
    fn long_paste_collapses_short_paste_inlines() {
        // Short/moderate paste inserts inline (the composer grows and scrolls to review) - no chip.
        assert!(!should_collapse_paste("one line"));
        assert!(!should_collapse_paste("a\nb\nc\nd\ne\nf"));
        // Genuinely large paste (>= 20 lines OR >= 2000 bytes) collapses to a chip.
        assert!(should_collapse_paste(&"a\n".repeat(20)));
        assert!(should_collapse_paste(&"x".repeat(2000)));
    }

    #[test]
    fn paste_marker_expands_back_to_full_text() {
        // The submit-time expansion is a plain marker→full replace; a chip round-trips.
        let full = "line1\nline2\nline3\nline4\nline5\nline6";
        let marker = "[pasted #1 +6 lines]";
        let composer = format!("check this {marker} please");
        let expanded = super::expand_pastes(&composer, &[(marker.to_string(), full.to_string())]);
        assert!(expanded.contains("line6") && !expanded.contains("[pasted #1"));
    }

    fn lay_out(script: &[(Option<super::Part>, &str)]) -> Vec<String> {
        let mut sp = super::Spacer::new();
        let mut out = Vec::new();
        for (part, text) in script {
            if let Some(p) = part {
                sp.begin(*p);
            }
            if let Some(gap) = sp.admit(text.trim().is_empty()) {
                if gap {
                    out.push(String::new());
                }
                out.push(text.to_string());
            }
        }
        out
    }

    #[test]
    fn one_blank_line_between_sources_and_none_inside_a_block() {
        use super::Part::*;
        let got = lay_out(&[
            (Some(Prompt), "❯ check the news"),
            (Some(Tool), "✓ Search the web: passport"),
            (None, "  ⎿ headline"),
            (None, "  ⎿ … (+121 lines)"),
            (Some(Prose), "Yes, there is recent reporting."),
            (Some(Prose), ""),
            (Some(Prose), "Second paragraph."),
            (Some(Prose), ""),
            (Some(Tool), "✓ Read a.rs"),
            (Some(Tool), "✓ Read b.rs"),
            (Some(Prompt), "❯ ok"),
        ]);
        assert_eq!(
            got,
            vec![
                "",
                "❯ check the news",
                "",
                "✓ Search the web: passport",
                "  ⎿ headline",
                "  ⎿ … (+121 lines)",
                "",
                "Yes, there is recent reporting.",
                "",
                "Second paragraph.",
                "",
                "✓ Read a.rs",
                "",
                "✓ Read b.rs",
                "",
                "❯ ok",
            ]
        );
    }

    #[test]
    fn blank_lines_a_source_sends_never_stack_into_a_double_gap() {
        use super::Part::*;
        let got = lay_out(&[
            (Some(Prose), ""),
            (Some(Prose), ""),
            (Some(Prose), "answer"),
            (Some(Prose), ""),
            (Some(Prose), ""),
            (Some(Prose), ""),
            (Some(Prose), "more"),
            (Some(Prose), ""),
            (Some(Prose), ""),
            (Some(Note), ""),
            (Some(Note), "(session cleared)"),
        ]);
        assert_eq!(got, vec!["", "answer", "", "more", "", "(session cleared)"]);
        assert!(!got.windows(2).any(|w| w[0].is_empty() && w[1].is_empty()));
    }

    #[test]
    fn markdown_links_read_as_title_then_url() {
        assert_eq!(
            super::unlink("- [AA Briefing: Dec. 12](https://aa.com.tr/x) and more"),
            "- AA Briefing: Dec. 12 (https://aa.com.tr/x) and more"
        );
        assert_eq!(super::unlink("see [a](b) and [x]"), "see [a](b) and [x]");
        assert_eq!(super::unlink("no links here"), "no links here");
    }

    #[test]
    fn a_wrapped_line_stays_under_its_gutter() {
        let rows = super::wrap_hanging("  ⎿ Harry and Meghan in London on Friday", 20);
        assert_eq!(rows[0], "  ⎿ Harry and ");
        assert!(rows[1..]
            .iter()
            .all(|r| r.starts_with("    ") && r.chars().count() <= 20));
        assert_eq!(
            super::wrap_hanging("plain prose that wraps around", 10)[1],
            "prose "
        );
    }

    #[test]
    fn wrap_text_produces_exact_bounded_rows() {
        assert_eq!(wrap_text("", 10), vec![""]); // empty → one empty row
        assert_eq!(wrap_text("short", 10), vec!["short"]);
        // greedy word wrap: each row within width
        for row in wrap_text("aa bb cc dd ee", 5) {
            assert!(row.chars().count() <= 5, "row over width: {row:?}");
        }
        // a word longer than width is hard-broken, never dropped
        assert_eq!(wrap_text("abcdefgh", 3), vec!["abc", "def", "gh"]);
    }

    /// Write a real (tiny) file with the given name in a temp dir; return its path.
    fn touch(name: &str) -> std::path::PathBuf {
        let p = std::env::temp_dir().join(format!("oxio_ddtest_{name}"));
        std::fs::write(&p, b"x").unwrap();
        p
    }

    #[test]
    fn plain_text_is_not_a_path() {
        assert_eq!(dropped_image_path("hello world"), None);
        assert_eq!(dropped_image_path("/help"), None); // a slash command, not an image
    }

    #[test]
    fn existing_image_is_detected() {
        let p = touch("a.png");
        let s = p.to_str().unwrap();
        assert_eq!(dropped_image_path(s).as_deref(), Some(s));
        // Quoted and whitespace-wrapped variants normalize to the same path.
        assert_eq!(dropped_image_path(&format!("\"{s}\"")).as_deref(), Some(s));
        assert_eq!(dropped_image_path(&format!("  {s}  ")).as_deref(), Some(s));
        std::fs::remove_file(&p).ok();
    }

    #[test]
    fn file_url_and_escaped_spaces() {
        let p = touch("with space.png");
        let s = p.to_str().unwrap();
        // Dropped the way each platform's terminal sends it: macOS escapes the space,
        // Windows quotes the path.
        let dropped = if cfg!(windows) {
            format!("\"{s}\"")
        } else {
            s.replace(' ', "\\ ")
        };
        assert_eq!(dropped_image_path(&dropped).as_deref(), Some(s));
        // file:// URL with %20-encoded space.
        let url = format!("file://{}", s.replace(' ', "%20"));
        assert_eq!(dropped_image_path(&url).as_deref(), Some(s));
        std::fs::remove_file(&p).ok();
    }

    #[test]
    fn windows_drops_keep_backslashes_and_drive_letters() {
        let w = |p: &str| super::parse_dropped_path_on(p, true);
        assert_eq!(
            w(r"C:\Users\me\a.png").as_deref(),
            Some(r"C:\Users\me\a.png")
        );
        assert_eq!(
            w("\"C:\\my pics\\a.png\"").as_deref(),
            Some(r"C:\my pics\a.png")
        );
        assert_eq!(
            w("file:///C:/my%20pics/a.png").as_deref(),
            Some("C:/my pics/a.png")
        );
        assert_eq!(w("look at this"), None);
        assert_eq!(
            super::parse_dropped_path_on(r"/tmp/my\ a.png", false).as_deref(),
            Some("/tmp/my a.png")
        );
    }

    #[test]
    fn non_image_and_missing_and_multitoken_rejected() {
        let txt = touch("note.txt");
        assert_eq!(dropped_image_path(txt.to_str().unwrap()), None); // wrong extension
        std::fs::remove_file(&txt).ok();
        assert_eq!(dropped_image_path("/no/such/file.png"), None); // does not exist
                                                                   // Two real space-separated tokens is a phrase, not one path.
        let p = touch("b.png");
        let two = format!("{} extra", p.to_str().unwrap());
        assert_eq!(dropped_image_path(&two), None);
        std::fs::remove_file(&p).ok();
    }
}

/// Inline markdown → styled spans, so `**bold**` renders bold instead of
/// printing its asterisks. Hand-rolled rather than pulling a markdown crate:
/// this handles the four things a model actually emits inline, and the
/// transcript is already wrapped to width before it gets here.
///
/// Handles `**bold**`, `*italic*`, `` `code` `` and a leading `#` heading.
/// Anything unmatched is emitted verbatim, so an unclosed marker degrades to
/// the raw text it already was rather than eating the rest of the line.
fn md_spans(text: &str, base: Style) -> Vec<Span<'static>> {
    // A heading styles the whole line and keeps its hashes stripped.
    let trimmed = text.trim_start();
    if trimmed.starts_with('#') {
        let body = trimmed.trim_start_matches('#').trim_start();
        if !body.is_empty() {
            return vec![Span::styled(
                body.to_string(),
                base.add_modifier(Modifier::BOLD),
            )];
        }
    }

    let chars: Vec<char> = text.chars().collect();
    let mut spans: Vec<Span<'static>> = Vec::new();
    let mut plain = String::new();
    let mut i = 0usize;

    // Close `marker` starting at `from`; returns the inner text and the index
    // just past the closing marker, or None when it is never closed.
    let find_close = |from: usize, marker: &[char]| -> Option<(String, usize)> {
        let mut j = from;
        while j + marker.len() <= chars.len() {
            if chars[j..j + marker.len()] == *marker {
                let inner: String = chars[from..j].iter().collect();
                // Empty emphasis (`****`) is not emphasis.
                if inner.is_empty() {
                    return None;
                }
                return Some((inner, j + marker.len()));
            }
            j += 1;
        }
        None
    };

    while i < chars.len() {
        let rest = chars.len() - i;
        let two_star = rest >= 2 && chars[i] == '*' && chars[i + 1] == '*';
        let one_star = chars[i] == '*' && !two_star;
        let tick = chars[i] == '`';

        let hit = if two_star {
            find_close(i + 2, &['*', '*']).map(|(s, n)| (s, n, base.add_modifier(Modifier::BOLD)))
        } else if one_star {
            find_close(i + 1, &['*']).map(|(s, n)| (s, n, base.add_modifier(Modifier::ITALIC)))
        } else if tick {
            // Code keeps the base colour but gains a dim ground so it reads as
            // code without fighting the theme.
            find_close(i + 1, &['`']).map(|(s, n)| (s, n, base.fg(Color::Cyan)))
        } else {
            None
        };

        match hit {
            Some((inner, next, style)) => {
                if !plain.is_empty() {
                    spans.push(Span::styled(std::mem::take(&mut plain), base));
                }
                spans.push(Span::styled(inner, style));
                i = next;
            }
            None => {
                plain.push(chars[i]);
                i += 1;
            }
        }
    }
    if !plain.is_empty() {
        spans.push(Span::styled(plain, base));
    }
    if spans.is_empty() {
        spans.push(Span::styled(String::new(), base));
    }
    spans
}

#[cfg(test)]
mod md_tests {
    use super::*;

    fn rendered(s: &str) -> Vec<(String, bool)> {
        md_spans(s, Style::default())
            .into_iter()
            .map(|sp| {
                (
                    sp.content.to_string(),
                    sp.style.add_modifier.contains(Modifier::BOLD),
                )
            })
            .collect()
    }

    #[test]
    fn bold_markers_are_consumed_not_printed() {
        assert_eq!(
            rendered("a **b** c"),
            vec![
                ("a ".to_string(), false),
                ("b".to_string(), true),
                (" c".to_string(), false)
            ]
        );
    }

    #[test]
    fn unclosed_marker_stays_literal() {
        // Degrading to the raw text is correct; swallowing the rest of the line
        // would lose content.
        assert_eq!(rendered("a **b c"), vec![("a **b c".to_string(), false)]);
    }

    #[test]
    fn empty_emphasis_is_not_emphasis() {
        assert_eq!(rendered("****"), vec![("****".to_string(), false)]);
    }

    #[test]
    fn heading_drops_its_hashes_and_bolds() {
        assert_eq!(rendered("## Scope"), vec![("Scope".to_string(), true)]);
    }

    #[test]
    fn plain_text_is_one_span() {
        assert_eq!(
            rendered("nothing here"),
            vec![("nothing here".to_string(), false)]
        );
    }

    #[test]
    fn inline_code_is_styled_and_unwrapped() {
        let out = md_spans("use `cargo test` now", Style::default());
        let texts: Vec<String> = out.iter().map(|s| s.content.to_string()).collect();
        assert_eq!(texts, vec!["use ", "cargo test", " now"]);
    }
}

#[cfg(test)]
mod ask_other_tests {
    use super::*;

    #[test]
    fn a_free_text_row_is_appended_to_whatever_the_model_suggested() {
        // The model never authors this row and is not told about it, so it cannot be
        // forgotten or spent as one of the model's own suggestions.
        let mut options = vec!["neo2 only".to_string(), "both repos".to_string()];
        if !options.is_empty() {
            options.push(OTHER_OPTION.to_string());
        }
        assert_eq!(options.len(), 3);
        assert_eq!(options[2], OTHER_OPTION);
    }

    #[test]
    fn a_question_with_no_options_stays_free_text_only() {
        // Nothing to pick from means the composer is already the answer: no lone
        // "Other" row that picks between itself.
        let mut options: Vec<String> = Vec::new();
        if !options.is_empty() {
            options.push(OTHER_OPTION.to_string());
        }
        assert!(options.is_empty());
    }
}

#[cfg(test)]
mod agent_pane_tests {
    use super::*;

    fn pane(name: &str) -> AgentPane {
        AgentPane {
            name: name.to_string(),
            task: String::new(),
            outcome: String::new(),
            recent: std::collections::VecDeque::new(),
            done: false,
        }
    }

    #[test]
    fn the_start_line_becomes_the_header_task_not_an_action() {
        let mut p = pane("swarm#1");
        p.note("started: review the parser");
        assert_eq!(p.task, "review the parser");
        assert!(p.recent.is_empty());
    }

    #[test]
    fn only_the_last_few_actions_are_kept() {
        let mut p = pane("swarm#1");
        for i in 1..=6 {
            p.note(&format!("\u{2192} read_file f{i}"));
        }
        assert_eq!(p.recent.len(), AGENT_PANE_LINES);
        assert!(p.recent.back().unwrap().contains("f6"));
        assert!(!p.recent.iter().any(|l| l.contains("f1")));
    }

    #[test]
    fn tool_output_is_not_an_action_and_never_fills_the_ring() {
        let mut p = pane("swarm#1");
        p.note("\u{2192} web_fetch https://example.test");
        p.note("\u{23bf} {\"total_count\":2,\"items\":[...]}");
        p.note("\u{23bf} … (+137 lines)");
        assert_eq!(
            p.recent.len(),
            1,
            "only the dispatch is an action: {:?}",
            p.recent
        );
        assert!(p.recent[0].contains("web_fetch"));
    }

    #[test]
    fn the_outcome_goes_to_the_header_not_the_action_list() {
        let mut p = pane("swarm#1");
        p.note("\u{2192} read_file a.rs");
        p.note("done · 96257 tok · 359.3s");
        assert!(p.done);
        assert_eq!(p.outcome, "done · 96257 tok · 359.3s");
        // The summary must not cost a slot that shows live work.
        assert_eq!(p.recent.len(), 1);
        let head: String = agent_panel_lines(&[p], 200)[0]
            .spans
            .iter()
            .map(|s| s.content.to_string())
            .collect();
        assert!(head.contains("96257 tok"), "got: {head}");
    }

    #[test]
    fn a_done_line_marks_the_pane_finished() {
        let mut p = pane("swarm#1");
        assert!(!p.done);
        p.note("done in 4s");
        assert!(p.done);
    }

    #[test]
    fn no_agents_means_no_panel_rows_so_a_normal_turn_is_unchanged() {
        assert_eq!(agent_panel_rows(&[]), 0);
    }

    #[test]
    fn each_agent_gets_a_header_and_its_own_action_lines() {
        let mut a = pane("swarm#1");
        a.note("started: audit deps");
        a.note("\u{2192} grep Cargo.toml");
        let mut b = pane("swarm#2");
        b.note("started: check tests");
        let panes = vec![a, b];
        let lines = agent_panel_lines(&panes, 80);
        let text: Vec<String> = lines
            .iter()
            .map(|l| l.spans.iter().map(|s| s.content.to_string()).collect())
            .collect();
        assert!(text[0].contains("swarm#1") && text[0].contains("audit deps"));
        assert!(text[1].contains("grep Cargo.toml"));
        assert!(text[2].contains("swarm#2") && text[2].contains("check tests"));
        // 2 headers + 1 action
        assert_eq!(text.len(), 3);
        assert_eq!(agent_panel_rows(&panes), 5); // 3 body + 2 border
    }

    #[test]
    fn a_long_action_is_clipped_so_it_cannot_push_panes_off_screen() {
        assert_eq!(truncate_to("abcdefghij", 5), "abcd\u{2026}");
        assert_eq!(truncate_to("abc", 5), "abc");
    }
}

/// What to do after `/model cloud <vendor>`: the key (unless already set), then the
/// endpoint, then a model from the vendor's own list.
fn cloud_next_steps(name: &str, label: &str) -> Vec<String> {
    let mut lines = vec![format!("added cloud '{name}' ({label}). next:")];
    let mut step = 1;
    if auth::api_key_from_env(name).is_none() {
        let env = config::config_path()
            .parent()
            .map(|d| d.join(".env").display().to_string())
            .unwrap_or_else(|| ".env".into());
        lines.push(format!(
            "  {step}) put OXIO_{}_API_KEY=<key> in {env}, then restart oxio",
            name.to_uppercase().replace('-', "_")
        ));
        step += 1;
    }
    lines.push(format!("  {step}) /model {name}"));
    lines.push(format!("  {}) /model models", step + 1));
    lines.push(format!("  {}) /model set <model>", step + 2));
    lines
}
