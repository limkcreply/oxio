//! oxio frontend: assemble a `Kernel` from config, and render streamed events
//! to the terminal (thinking dimmed, answer normal). The interactive REPL lands
//! here next; for now this powers the one-shot path.

use std::io::{IsTerminal, Write};
use std::path::PathBuf;
use std::sync::Arc;

use async_trait::async_trait;

use auth::{ApiKeyAuth, Auth, NoAuth};
use oxio_core::{
    Content, Ctx, Hook, Kernel, Message, NoticeLevel, NullSink, Observer, Params, Provider,
    Registry, Request, Result as CoreResult, Role, StreamEvent, StreamSink, Tool, ToolKind,
    ToolOutput, ToolSpec, Transformer, TurnState,
};
// ratatui frontend (feature-gated; `--no-default-features` falls back to the line REPL).
#[cfg(feature = "tui")]
mod tui;
#[cfg(feature = "tui")]
pub use tui::run_tui;

/// Editor selection bridge (VS Code and any editor extension that serves the selection).
pub mod ide;

mod intake;

mod headless;
pub use headless::run_stream_json;

mod mcp_state;
mod oxio_help;
pub use mcp_state::{McpState, ServerState};

/// A finished background task as (what the model is told, the one line the user sees).
/// The model text says plainly that it is not from the user, so it is never mistaken for
/// an instruction or an approval.
pub fn task_notice(td: &tools::TaskDone) -> (String, String) {
    const TAIL: usize = 6000;
    let out = td.output.trim();
    let shown = if out.len() > TAIL {
        let cut = out.len() - TAIL;
        let start = (cut..out.len())
            .find(|&i| out.is_char_boundary(i))
            .unwrap_or(0);
        let dir = std::env::temp_dir().join("oxio-tasks");
        let file = dir.join(format!("task-{}-{}.txt", std::process::id(), td.id));
        let saved = std::fs::create_dir_all(&dir)
            .and_then(|_| std::fs::write(&file, out))
            .is_ok();
        let whole = if saved {
            format!(
                "\n\n(The start is cut. The full result is in {}, read it with read_file.)",
                file.display()
            )
        } else {
            String::new()
        };
        format!("…{}{whole}", &out[start..])
    } else {
        out.to_string()
    };
    let text = format!(
        "[Automatic notice from oxio, not a message from the user] Background task {} has \
finished: {}\n\n{}\n\nCarry on with the work that was waiting for this. If nothing needs doing, \
say so in one line.",
        td.id, td.label, shown
    );
    let line = format!("⏱ background task {} finished: {}", td.id, td.label);
    (text, line)
}

#[cfg(test)]
mod task_notice_tests {
    #[test]
    fn the_notice_says_it_is_not_the_user_and_keeps_the_end_of_long_output() {
        let td = tools::TaskDone {
            id: 3,
            label: "cargo build".into(),
            output: format!("{}last line", "é".repeat(5000)),
        };
        let (text, line) = super::task_notice(&td);
        assert!(text.starts_with("[Automatic notice from oxio, not a message from the user]"));
        assert!(text.contains("Background task 3 has finished: cargo build"));
        assert!(text.contains("…") && text.contains("last line"));
        assert_eq!(line, "⏱ background task 3 finished: cargo build");

        let path = text
            .split("The full result is in ")
            .nth(1)
            .and_then(|rest| rest.split(", read it").next())
            .expect("the notice names the file");
        assert_eq!(std::fs::read_to_string(path).unwrap(), td.output);
        std::fs::remove_file(path).ok();
    }
}

/// Interactive entry point: the ratatui TUI when built with `tui` (the default),
/// otherwise the legacy line REPL. `main` calls this and stays feature-agnostic.
pub async fn run_interactive(
    cfg: &Config,
    continue_session: bool,
    resume: Option<String>,
) -> anyhow::Result<()> {
    #[cfg(feature = "tui")]
    {
        run_tui(cfg, continue_session, resume).await
    }
    #[cfg(not(feature = "tui"))]
    {
        repl(cfg, continue_session, resume).await
    }
}

/// Apply the resume selector to the freshly-built session before the loop starts.
/// `--resume <id>` resolves the id through the machine index (so it works from any project)
/// and loads that session's context into this session, logging to the new file so the
/// original is untouched. Bare `--resume` picks one to continue; `--continue` reopens the
/// latest of this folder.
///
/// `Err` says why the requested session could not be loaded. Interactive modes report it and
/// start fresh. One-shot stops, because a script that asked to continue must not silently
/// get a new conversation.
fn apply_resume(
    session: &session::SessionStore,
    continue_session: bool,
    resume: &Option<String>,
) -> Result<(), String> {
    match resume {
        Some(id) if !id.is_empty() => match session::session_path_by_id(id) {
            Some(p) => session.replace(session::load_transcript(&p)),
            None => {
                return Err(format!(
                    "no session '{id}' in the index ({})",
                    session::session_index_path().display()
                ))
            }
        },
        Some(_) => {
            if let Some(p) = pick_session() {
                session.continue_from(&p);
            }
        }
        None if continue_session => match session::latest_session() {
            Some(p) => session.continue_from(&p),
            None => {
                return Err(format!(
                    "no earlier session to continue in {}",
                    session::sessions_dir().display()
                ))
            }
        },
        None => {}
    }
    Ok(())
}

use std::collections::BTreeMap;

use config::{AuthKind, Config, ProviderCfg, RateCfg, WireApi};
use providers::{
    AnthropicAdapter, ChainProvider, ChatCompletionsAdapter, ResponsesAdapter, Sampling,
    SwappableProvider,
};
use safety::{
    AllowAll, ApprovalRequest, Approver, Checkpointing, Decision, DenyAll, Guarded, LoopGuard,
    SnapshotStore,
};
use serde_json::{json, Value};

/// Default system prompt, loaded from `default_system_prompt.md`.
const DEFAULT_SYSTEM_PROMPT: &str = include_str!("default_system_prompt.md");

/// Stock sub-agents shipped with oxio: named read-only specialists the main model can
/// delegate to (`agent_explore` / `agent_research` / `agent_review`), so a fresh install
/// has a roster to pick from instead of only anonymous parallel tasks. Each carries a role
/// prompt with its methodology fused in. A user `[agents.<name>]` of the same name overrides
/// the stock one.
fn default_agents() -> Vec<(String, config::AgentCfg)> {
    let mk = |desc: &str, role: &str, skill: &str| config::AgentCfg {
        description: Some(desc.to_string()),
        tools: Some(vec!["read".to_string()]),
        permission: Some("read_only".to_string()),
        prompt: Some(format!("{role}\n\n{skill}")),
        ..Default::default()
    };
    vec![
        (
            "explore".to_string(),
            mk(
                "Explore the codebase: find where things live, how a feature is wired, which files and symbols are involved. Read-only.",
                include_str!("agents/explore.role.md"),
                include_str!("agents/explore.skill.md"),
            ),
        ),
        (
            "research".to_string(),
            mk(
                "Research external information: docs, APIs, libraries, current facts, with sources. Read-only.",
                include_str!("agents/research.role.md"),
                include_str!("agents/research.skill.md"),
            ),
        ),
        (
            "review".to_string(),
            mk(
                "Review code for defects (bugs, risks, missing tests) with file and line references. Read-only, reports only.",
                include_str!("agents/review.role.md"),
                include_str!("agents/review.skill.md"),
            ),
        ),
    ]
}

/// Markers wrapping an image path in the submitted turn text. The composer emits
/// `⟦img:/abs/path⟧` for each dropped/pasted image; [`ImageExpander`] rewrites these
/// into `Content::Image` blocks at PreTurn. Chosen to never collide with a slash
/// command (starts with '⟦', not '/') or with normal prose.
pub const IMAGE_MARKER_OPEN: &str = "⟦img:";
pub const IMAGE_MARKER_CLOSE: &str = "⟧";

/// PreTurn transformer: expand `⟦img:PATH⟧` markers in the just-submitted user
/// message into base64 `Content::Image` blocks so the primary model sees the image
/// inline.
/// The wire adapters already serialize `Content::Image`; a text-only model ignores
/// it. A read failure is folded in as visible text, never silently dropped.
struct ImageExpander;

#[async_trait]
impl Transformer for ImageExpander {
    async fn transform(&self, _hook: Hook, state: &mut TurnState) -> CoreResult<()> {
        use base64::Engine as _;
        let Some(msg) = state
            .messages
            .iter_mut()
            .rev()
            .find(|m| m.role == Role::User)
        else {
            return Ok(());
        };
        let text = msg.as_text();
        if !text.contains(IMAGE_MARKER_OPEN) {
            return Ok(());
        }
        let mut cleaned = String::new();
        let mut images: Vec<Content> = Vec::new();
        let mut rest = text.as_str();
        while let Some(start) = rest.find(IMAGE_MARKER_OPEN) {
            cleaned.push_str(&rest[..start]);
            let after = &rest[start + IMAGE_MARKER_OPEN.len()..];
            let Some(end) = after.find(IMAGE_MARKER_CLOSE) else {
                cleaned.push_str(&rest[start..]); // unterminated marker: keep literally
                rest = "";
                break;
            };
            let path = &after[..end];
            match std::fs::read(path) {
                Ok(bytes) => images.push(Content::Image {
                    media_type: image_media_type(path).to_string(),
                    data: base64::engine::general_purpose::STANDARD.encode(&bytes),
                }),
                Err(e) => cleaned.push_str(&format!("[image attach failed: {path}: {e}]")),
            }
            rest = &after[end + IMAGE_MARKER_CLOSE.len()..];
        }
        cleaned.push_str(rest);
        let cleaned = cleaned.trim().to_string();

        let mut content: Vec<Content> = Vec::new();
        if !cleaned.is_empty() {
            content.push(Content::Text { text: cleaned });
        }
        content.extend(images);
        if content.is_empty() {
            content.push(Content::Text {
                text: String::new(),
            });
        }
        msg.content = content;
        Ok(())
    }
}

/// Injects the system prompt at the start of a turn (a `Transformer` at PreTurn). The
/// effective prompt is `text` + the current MCP-server brief (`mcp_brief`, filled as
/// servers connect - including in the background), so late-connecting servers' `instructions`
/// still land. Kept as a SINGLE system message (rebuilt each turn) - adapter-safe (some
/// wire formats take only the first system message) and always current.
struct SystemPrompt {
    text: String,
    mcp_brief: Option<Arc<std::sync::Mutex<String>>>,
    mcp_state: McpState,
}

#[async_trait]
impl Transformer for SystemPrompt {
    async fn transform(&self, _hook: Hook, state: &mut TurnState) -> CoreResult<()> {
        let brief = self
            .mcp_brief
            .as_ref()
            .and_then(|b| b.lock().ok().map(|s| s.clone()))
            .unwrap_or_default();
        let mut full = if brief.trim().is_empty() {
            self.text.clone()
        } else {
            format!(
                "{}\n\n# MCP Server Instructions\n\nConnected MCP servers provided these instructions for using their tools:\n{brief}",
                self.text
            )
        };
        let servers = self.mcp_state.summary();
        if !servers.is_empty() {
            full.push_str(&format!("\n\n# MCP servers (live)\n{servers}"));
        }
        // Ensure exactly one system message, at the front, equal to the current `full`.
        match state.messages.iter_mut().find(|m| m.role == Role::System) {
            Some(m) => *m = Message::text(Role::System, full),
            None => state.messages.insert(0, Message::text(Role::System, full)),
        }
        Ok(())
    }
}

/// Session-varying environment the model needs at start: date, timezone/region,
/// working directory, OS/arch, and git branch. Without this the model has no idea
/// what "today" is and must shell out to `date`. Computed once at session start.
fn env_context(loaded: &Loaded) -> String {
    let now = std::process::Command::new("date")
        .arg("+%A, %d %B %Y %H:%M %z (%Z)")
        .output()
        .ok()
        .filter(|o| o.status.success())
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .map(|s| s.trim().to_string())
        .unwrap_or_default();
    let cwd = std::env::current_dir()
        .ok()
        .and_then(|p| p.to_str().map(String::from))
        .unwrap_or_default();
    let branch = std::process::Command::new("git")
        .args(["rev-parse", "--abbrev-ref", "HEAD"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let mut s = String::from("<environment>\n");
    if !now.is_empty() {
        s.push_str(&format!("Current date/time: {now}\n"));
    }
    s.push_str(&format!(
        "Operating system: {} ({})\n",
        std::env::consts::OS,
        std::env::consts::ARCH
    ));
    if !cwd.is_empty() {
        // Where we are AND that it's not a boundary - one clause, not a sermon.
        s.push_str(&format!(
            "Working directory: {cwd} (you can also read and search parent directories and anywhere on this machine, not only here)\n"
        ));
    }
    if let Some(b) = branch {
        s.push_str(&format!("Git branch: {b}\n"));
    }
    if let Some(home) = dirs::home_dir() {
        let user = std::env::var("USER")
            .or_else(|_| std::env::var("USERNAME"))
            .unwrap_or_default();
        s.push_str(&format!(
            "Home directory: {} (user {user}); `~` in tool paths resolves here\n",
            home.display()
        ));
    }
    let user_dirs: Vec<String> = config::user_dirs()
        .iter()
        .map(|d| d.display().to_string())
        .collect();
    s.push_str(&format!(
        "oxio dirs: {} (user), {} (project); each may hold OXIO.md or AGENTS.md, skills/<name>/SKILL.md, agents/<name>.md\n",
        user_dirs.join(", "),
        absolute(PathBuf::from(".oxio")).display()
    ));
    s.push_str(&loaded.line());
    s.push_str("\noxio handbook and this process's status: oxio_help tool\n");
    s.push_str(&format!(
        "Durable memory: {} (project), {} (global) - persists across sessions, auto-loaded above; save/update via the memory tool.\n",
        absolute(memory::memory_path()).display(),
        absolute(memory::global_memory_path()).display()
    ));
    s.push_str("</environment>");
    s
}

/// What startup put in the prompt, so the model is told rather than left to search.
#[derive(Default)]
struct Loaded {
    instructions: Vec<PathBuf>,
    skills: usize,
    agents: usize,
}

impl Loaded {
    fn line(&self) -> String {
        let sources: Vec<String> = self
            .instructions
            .iter()
            .map(|p| p.display().to_string())
            .collect();
        format!(
            "Loaded at startup: instructions [{}]; {} skill(s) (skill tool); {} agent(s) (agent_<name> tools)",
            sources.join(", "),
            self.skills,
            self.agents
        )
    }
}

fn absolute(p: PathBuf) -> PathBuf {
    if p.is_absolute() {
        return p;
    }
    std::env::current_dir().map(|c| c.join(&p)).unwrap_or(p)
}

fn project_oxio_dirs() -> Vec<PathBuf> {
    let Ok(cwd) = std::env::current_dir() else {
        return Vec::new();
    };
    let mut v = vec![cwd.join(".oxio")];
    if let Some(root) = cwd.ancestors().find(|d| d.join(".git").exists()) {
        v.push(root.join(".oxio"));
    }
    v
}

/// Discover project instruction files and concatenate them least-specific first.
/// Sources: user-level `AGENTS.md` / `OXIO.md` ([`config::user_dirs`]), then the same
/// from the git root down to the cwd (nearest = most specific = last, so it wins).
/// Bounded to the git root so we never read unrelated parent files. `AGENTS.md` is the
/// cross-tool convention; `OXIO.md` is oxio's own.
fn load_project_instructions() -> (Option<String>, Vec<PathBuf>) {
    use std::path::Path;
    let Ok(cwd) = std::env::current_dir() else {
        return (None, Vec::new());
    };
    // Directory chain: git root … cwd (root-most first). If no git root, just cwd.
    let git_root = cwd.ancestors().find(|d| d.join(".git").exists());
    let mut chain: Vec<PathBuf> = match git_root {
        Some(root) => {
            let mut v: Vec<PathBuf> = cwd
                .ancestors()
                .take_while(|d| *d != root)
                .map(Path::to_path_buf)
                .collect();
            v.push(root.to_path_buf());
            v.reverse();
            v
        }
        None => vec![cwd.clone()],
    };
    // User-global instructions are least specific → first.
    chain.splice(0..0, config::user_dirs());

    let mut out = String::new();
    let mut sources = Vec::new();
    let mut seen = std::collections::HashSet::new();
    for dir in &chain {
        for name in ["AGENTS.md", "OXIO.md"] {
            let p = dir.join(name);
            if !seen.insert(p.clone()) {
                continue;
            }
            if let Ok(text) = std::fs::read_to_string(&p) {
                let t = text.trim();
                if !t.is_empty() {
                    if !out.is_empty() {
                        out.push_str("\n\n");
                    }
                    out.push_str(&format!("# Project instructions: {}\n{t}", p.display()));
                    sources.push(p);
                }
            }
        }
    }
    ((!out.is_empty()).then_some(out), sources)
}

/// Split a `SKILL.md` into its YAML-ish frontmatter map and its markdown body.
/// Lightweight `key: value` parser (no YAML dep) - SKILL.md frontmatter is flat.
/// Returns (frontmatter, body); body is the whole text when there is no frontmatter.
fn parse_frontmatter(text: &str) -> (std::collections::BTreeMap<String, String>, String) {
    use std::collections::BTreeMap;
    let t = text.strip_prefix('\u{feff}').unwrap_or(text).trim_start();
    if let Some(rest) = t.strip_prefix("---") {
        if let Some(end) = rest.find("\n---") {
            let mut fm = BTreeMap::new();
            for line in rest[..end].lines() {
                if let Some((k, v)) = line.split_once(':') {
                    let v = v.trim().trim_matches('"').trim_matches('\'').trim();
                    fm.insert(k.trim().to_lowercase(), v.to_string());
                }
            }
            let body = rest[end + 4..]
                .trim_start_matches(['\n', '\r'])
                .trim_start();
            return (fm, body.to_string());
        }
    }
    (BTreeMap::new(), text.to_string())
}

/// Discover on-disk skills following the SKILL.md convention (oxio flavour): a
/// `skills/<name>/SKILL.md` under each user dir, and `.oxio/skills/<name>/SKILL.md`
/// in the project (cwd + git root). Each skill's frontmatter gives `name`/`description`
/// (shown always); the body is the instructions (loaded on demand via the `skill` tool).
/// Bundled files in the skill dir are noted so the model can read them progressively.
fn discover_file_skills() -> std::collections::BTreeMap<String, config::SkillCfg> {
    discover_skills_in(&search_dirs("skills"))
}

/// `<dir>/<sub>` for every user dir then every project `.oxio` dir: the places
/// skills and agents are looked for, in precedence order (first wins).
pub fn search_dirs(sub: &str) -> Vec<PathBuf> {
    let mut v: Vec<PathBuf> = Vec::new();
    for d in config::user_dirs().into_iter().chain(project_oxio_dirs()) {
        let p = d.join(sub);
        if !v.contains(&p) {
            v.push(p);
        }
    }
    v
}

/// Agents from `agents/<name>.md`: frontmatter `name`, `description`, `tools`,
/// `permission`, `provider`, `skills`; the body is the agent's prompt.
fn discover_agents_in(bases: &[PathBuf]) -> std::collections::BTreeMap<String, config::AgentCfg> {
    let mut agents = std::collections::BTreeMap::new();
    for base in bases {
        let Ok(entries) = std::fs::read_dir(base) else {
            continue;
        };
        let mut files: Vec<PathBuf> = entries
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.extension().is_some_and(|x| x == "md"))
            .collect();
        files.sort();
        for path in files {
            let Ok(text) = std::fs::read_to_string(&path) else {
                continue;
            };
            let (fm, body) = parse_frontmatter(&text);
            let name = fm.get("name").cloned().unwrap_or_else(|| {
                path.file_stem()
                    .unwrap_or_default()
                    .to_string_lossy()
                    .to_string()
            });
            let list = |k: &str| fm.get(k).map(|v| split_list(v)).filter(|l| !l.is_empty());
            agents.entry(name).or_insert(config::AgentCfg {
                description: fm.get("description").cloned(),
                provider: fm.get("provider").cloned(),
                tools: list("tools").map(|t| map_tool_names(&t)),
                permission: fm.get("permission").cloned(),
                prompt: (!body.trim().is_empty()).then_some(body),
                skills: list("skills"),
            });
        }
    }
    agents
}

fn split_list(v: &str) -> Vec<String> {
    v.trim_start_matches('[')
        .trim_end_matches(']')
        .split(',')
        .map(|x| x.trim().trim_matches('"').trim_matches('\'').to_string())
        .filter(|x| !x.is_empty())
        .collect()
}

/// Agent files written for other CLIs name tools `Read`, `Edit`, `Bash`…; translate
/// those to oxio's tools so the agent is not left with none. Unknown names pass through.
fn map_tool_names(names: &[String]) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for n in names {
        let mapped: &[&str] = match n.as_str() {
            "Read" => &["read_file", "read_many_files"],
            "Glob" => &["glob", "list_dir"],
            "Grep" => &["grep"],
            "Write" => &["write_file"],
            "Edit" | "MultiEdit" => &["apply_patch"],
            "Bash" => &["bash"],
            "WebFetch" => &["web_fetch"],
            "WebSearch" => &["web_search"],
            "NotebookEdit" => &[],
            other => {
                out.push(other.to_string());
                continue;
            }
        };
        out.extend(mapped.iter().map(|s| s.to_string()));
    }
    out.dedup();
    out
}

/// File agents (`agents/<name>.md`) merged with config `[agents.<name>]`; config wins.
pub fn resolve_agents(cfg: &Config) -> std::collections::BTreeMap<String, config::AgentCfg> {
    let mut agents = discover_agents_in(&search_dirs("agents"));
    for (name, a) in &cfg.agents {
        agents.insert(name.clone(), a.clone());
    }
    agents
}

/// SKILL.md discovery over an explicit list of base dirs (testable core of
/// [`discover_file_skills`]).
fn discover_skills_in(bases: &[PathBuf]) -> std::collections::BTreeMap<String, config::SkillCfg> {
    use std::collections::BTreeMap;
    let mut skills: BTreeMap<String, config::SkillCfg> = BTreeMap::new();
    for base in bases {
        let Ok(entries) = std::fs::read_dir(base) else {
            continue;
        };
        for entry in entries.flatten() {
            let dir = entry.path();
            let Ok(text) = std::fs::read_to_string(dir.join("SKILL.md")) else {
                continue;
            };
            let (fm, body) = parse_frontmatter(&text);
            let name = fm.get("name").cloned().unwrap_or_else(|| {
                dir.file_name()
                    .unwrap_or_default()
                    .to_string_lossy()
                    .to_string()
            });
            let mut instructions = body;
            let bundled: Vec<String> = std::fs::read_dir(&dir)
                .map(|rd| {
                    rd.flatten()
                        .map(|e| e.file_name().to_string_lossy().to_string())
                        .filter(|n| n != "SKILL.md")
                        .collect()
                })
                .unwrap_or_default();
            if !bundled.is_empty() {
                instructions.push_str(&format!(
                    "\n\n---\nBundled files in this skill directory ({}): {}. Read any you need with the file tools.",
                    dir.display(),
                    bundled.join(", ")
                ));
            }
            // First base wins per name (user config dir before project); config-inline
            // skills override these later at the registration site.
            skills.entry(name).or_insert(config::SkillCfg {
                description: fm.get("description").cloned(),
                instructions,
            });
        }
    }
    skills
}

/// Where a remote server's OAuth token is persisted: `<config dir>/oauth/<server>.json`.
/// Shared by kernel-build (connect, reads it) and the `login` command (writes it) so
/// both agree on the location.
pub fn oauth_token_path(server_name: &str) -> PathBuf {
    let dir = config::config_path()
        .parent()
        .map(|p| p.to_path_buf())
        .unwrap_or_default();
    dir.join("oauth").join(format!("{server_name}.json"))
}

/// `oxio login <name>`: run the interactive OAuth flow for a configured remote MCP
/// server (`auth = "oauth"`) and persist the token. Errors are actionable.
#[cfg(feature = "mcp")]
pub async fn mcp_login(cfg: &Config, name: &str) -> anyhow::Result<()> {
    let sc = cfg
        .mcp
        .get(name)
        .ok_or_else(|| anyhow::anyhow!("no MCP server '{name}' in config"))?;
    if sc.auth.as_deref() != Some("oauth") {
        anyhow::bail!("MCP server '{name}' is not configured for OAuth (set `auth = \"oauth\"`)");
    }
    let url = sc
        .url
        .clone()
        .ok_or_else(|| anyhow::anyhow!("MCP server '{name}' has no `url`"))?;
    let scopes = sc
        .oauth
        .as_ref()
        .map(|o| o.scopes.clone())
        .unwrap_or_default();
    let client_id = sc.oauth.as_ref().and_then(|o| o.client_id.clone());
    mcp::oauth::login(
        name,
        &url,
        &scopes,
        client_id.as_deref(),
        &oauth_token_path(name),
    )
    .await
    .map_err(|e| anyhow::anyhow!(e))
}

/// Fallback when the binary is built without MCP support.
#[cfg(not(feature = "mcp"))]
pub async fn mcp_login(_cfg: &Config, _name: &str) -> anyhow::Result<()> {
    anyhow::bail!("this build has no MCP support (rebuild with `--features mcp`)")
}

/// The session's effective skills: on-disk SKILL.md skills merged with config-inline
/// `[skills.<name>]` (config-inline overrides a same-named file skill). Shared by the
/// kernel builder and `doctor` so both see the identical set.
pub fn resolve_skills(cfg: &Config) -> std::collections::BTreeMap<String, config::SkillCfg> {
    let mut skills = discover_file_skills();
    for (name, s) in &cfg.skills {
        skills.insert(name.clone(), s.clone());
    }
    skills
}

/// Append each bound skill's instructions to an agent's base system prompt - the oxio
/// form of a sub-agent's `skills: [...]` binding. Unknown names are skipped with a warning
/// (never fatal). `agent` names the agent only for the warning.
fn bind_agent_skills(
    base: String,
    names: &[String],
    skills: &std::collections::BTreeMap<String, config::SkillCfg>,
    agent: &str,
) -> String {
    let mut out = base;
    for n in names {
        match skills.get(n) {
            Some(s) => out.push_str(&format!("\n\n# Skill: {n}\n{}", s.instructions)),
            None => eprintln!("agent '{agent}': skill '{n}' not found - skipped"),
        }
    }
    out
}

/// Runs user-configured shell hooks on lifecycle events (`[[hooks]]` in config).
/// Observational and fire-and-forget: a hook can never block or break a turn.
/// Context is passed via env (`OXIO_HOOK_EVENT`, `OXIO_MODEL`).
struct HookRunner {
    hooks: Vec<config::HookCfg>,
}

impl HookRunner {
    fn event_name(hook: Hook) -> Option<&'static str> {
        Some(match hook {
            Hook::PreTurn => "pre_turn",
            Hook::PostTurn => "post_turn",
            Hook::PreModel => "pre_model",
            Hook::PostModel => "post_model",
            Hook::PreTool => "pre_tool",
            Hook::PostTool => "post_tool",
            Hook::OnError => "on_error",
            _ => return None,
        })
    }
}

#[async_trait]
impl Observer for HookRunner {
    async fn on_event(&self, hook: Hook, state: &TurnState) {
        let Some(event) = Self::event_name(hook) else {
            return;
        };
        for h in &self.hooks {
            if h.on == event {
                let sh = tools::shell();
                let _ = tokio::process::Command::new(&sh.program)
                    .args(sh.flags)
                    .arg(&h.run)
                    .env("OXIO_HOOK_EVENT", event)
                    .env("OXIO_MODEL", &state.model)
                    .spawn();
            }
        }
    }
}

/// The user's `before_tool` hooks. Each gets the call as JSON on stdin. Exit 0 lets it
/// through. Any other exit, or no answer within the timeout, blocks it, and what the hook
/// printed is the reason. A hook that fails therefore blocks instead of waving calls past.
struct BeforeToolHooks {
    runs: Vec<String>,
}

const HOOK_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(10);

impl BeforeToolHooks {
    async fn run_one(run: &str, tool: &str, payload: &str) -> Option<String> {
        use tokio::io::AsyncWriteExt;
        let sh = tools::shell();
        let mut child = match tokio::process::Command::new(&sh.program)
            .args(sh.flags)
            .arg(run)
            .env("OXIO_HOOK_EVENT", "before_tool")
            .env("OXIO_TOOL", tool)
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .kill_on_drop(true)
            .spawn()
        {
            Ok(c) => c,
            Err(e) => return Some(format!("the hook `{run}` could not start: {e}")),
        };
        if let Some(mut stdin) = child.stdin.take() {
            let _ = stdin.write_all(payload.as_bytes()).await;
        }
        let out = match tokio::time::timeout(HOOK_TIMEOUT, child.wait_with_output()).await {
            Ok(Ok(out)) => out,
            Ok(Err(e)) => return Some(format!("the hook `{run}` failed: {e}")),
            Err(_) => return Some(format!("the hook `{run}` did not answer within 10 seconds")),
        };
        if out.status.success() {
            return None;
        }
        let said = [&out.stderr, &out.stdout]
            .iter()
            .map(|b| String::from_utf8_lossy(b).trim().to_string())
            .find(|s| !s.is_empty());
        Some(said.unwrap_or_else(|| format!("the hook `{run}` exited with {}", out.status)))
    }
}

#[async_trait]
impl safety::CallCheck for BeforeToolHooks {
    async fn check(&self, tool: &str, input: &Value) -> Option<String> {
        let cwd = std::env::current_dir()
            .map(|d| d.display().to_string())
            .unwrap_or_default();
        let payload = json!({ "tool": tool, "input": input, "cwd": cwd }).to_string();
        for run in &self.runs {
            if let Some(why) = Self::run_one(run, tool, &payload).await {
                return Some(why);
            }
        }
        None
    }
}

/// Resolve the active provider CHAIN (primary + configured fallbacks) from config,
/// composed into one `Provider`, plus the primary model id (for display / token
/// budget). Reused by `build_kernel` and by live `/model` endpoint swaps.
pub async fn resolve_chain(cfg: &Config) -> anyhow::Result<(Arc<dyn Provider>, String)> {
    let (pname, ppc) = cfg.primary().ok_or_else(|| {
        anyhow::anyhow!("no primary provider configured - see `oxio config show`")
    })?;
    let mut providers: Vec<Arc<dyn Provider>> = vec![provider_from(pname, ppc).await?];
    for name in &cfg.defaults.fallback {
        if let Some(pc) = cfg.providers.get(name) {
            providers.push(provider_from(name, pc).await?);
        }
    }
    let model = ppc.model.clone().unwrap_or_default();
    let chain: Arc<dyn Provider> = if providers.len() == 1 {
        providers.pop().unwrap()
    } else {
        Arc::new(ChainProvider::new(providers))
    };
    Ok((chain, model))
}

/// Session knobs the interactive UI mutates at runtime WITHOUT a kernel rebuild.
/// Held by the run loop; the modules below read them each turn.
pub struct LiveControls {
    /// The session's provider slot - repoint for a live `/model` machine/model switch.
    pub provider: Arc<SwappableProvider>,
    /// Thinking mode, read by `ThinkingToggle` each turn: 0 = auto (model default,
    /// send nothing), 1 = force on, 2 = force off. `/think` writes it.
    pub thinking: Arc<std::sync::atomic::AtomicU8>,
    /// Live per-server MCP state (connecting / ready / failed).
    pub mcp_state: McpState,
    /// Background tasks (`bash background:true`, `swarm`, `wake_after`). A front end that
    /// can start a turn on its own subscribes with `on_finished` to wake the agent.
    pub tasks: Arc<tools::Tasks>,
    /// Runtime MCP control for the `/mcp` command: connect/disconnect servers live.
    #[cfg(feature = "mcp")]
    pub mcp: Option<McpConnector>,
}

/// `PreModel` transformer that applies the runtime thinking toggle to the turn's
/// params. Auto (0) leaves `None` so the model keeps its own default (no flag sent).
struct ThinkingToggle {
    flag: Arc<std::sync::atomic::AtomicU8>,
}

#[async_trait]
impl oxio_core::Transformer for ThinkingToggle {
    async fn transform(
        &self,
        hook: Hook,
        state: &mut oxio_core::TurnState,
    ) -> oxio_core::Result<()> {
        if hook == Hook::PreModel {
            match self.flag.load(std::sync::atomic::Ordering::Relaxed) {
                1 => state.params.thinking = Some(true),
                2 => state.params.thinking = Some(false),
                _ => {}
            }
        }
        Ok(())
    }
}

/// Reload config from disk and resolve the active provider chain - the live
/// `/model` path, run AFTER `connect_cmd` has saved the mutated config. Returns
/// the rebuilt chain plus the freshly-loaded `Config` (so the caller can read the
/// new machine's model for display) so a single disk read serves both.
pub async fn resolve_chain_reload() -> anyhow::Result<(Arc<dyn Provider>, Config)> {
    let cfg = config::load()?;
    let (chain, _model) = resolve_chain(&cfg).await?;
    Ok((chain, cfg))
}

/// Build a `Kernel` from config: primary provider, plus the configured fallback
/// chain (wrapped as a composing `ChainProvider`) when present. Async so each
/// provider's credential can be resolved through the `Auth` seam. `approver`
/// backs the permission gate that fronts write/exec tools. The returned
/// `SwappableProvider` is the session's provider slot - the UI repoints it on
/// `/model` for a live endpoint switch without a kernel rebuild.
/// Reconcile the PRIMARY provider's pinned model against what its server actually serves,
/// at startup - so a stale pin (the box swapped models) self-heals on launch, not only on
/// `/model`. Bounded (3s) and conservative: if the probe times out or returns nothing we
/// can't verify staleness, so we leave the pin untouched (unreachable ≠ gone). Returns
/// `(old, new)` when it changed the pin. Only the primary is probed (one call), never all.
pub async fn reconcile_primary_model(cfg: &mut Config) -> Option<String> {
    let (name, pc) = cfg.primary()?;
    let (name, url, pinned) = (
        name.to_string(),
        pc.base_url.clone()?,
        pc.model.clone().unwrap_or_default(),
    );
    let served = tokio::time::timeout(std::time::Duration::from_secs(3), served_models(&url))
        .await
        .ok()?;
    if served.is_empty() {
        return None; // couldn't verify - leave the pin untouched
    }
    if pinned.is_empty() {
        // No model pinned → adopt the first served (a model is required to chat).
        let new = served.into_iter().next()?;
        if let Some(p) = cfg.providers.get_mut(&name) {
            p.model = Some(new.clone());
        }
        let _ = config::save(cfg);
        return Some(format!("no primary model set - using '{new}'"));
    }
    if served.iter().any(|m| m == &pinned) {
        return None; // pin is served → all good
    }
    // Pin isn't in /v1/models. That is NOT proof it's stale - many routers accept ALIASES
    // (e.g. a router alias) that never appear in the model list. So DO NOT auto-change it:
    // just hint, per the conservative rule. The user picks a real model with /model if wrong.
    Some(format!(
        "primary model '{pinned}' isn't in {name}'s model list - may be a valid alias; if wrong, pick one with /model set <model>"
    ))
}

/// Map a stored MCP config entry to the wire config the `mcp` crate consumes.
#[cfg(feature = "mcp")]
fn mcp_wire_cfg(name: &str, sc: &config::McpServerCfg) -> mcp::McpServerCfg {
    mcp::McpServerCfg {
        command: sc.command.clone().unwrap_or_default(),
        args: sc.args.clone(),
        env: sc.env.clone().into_iter().collect(),
        url: sc.url.clone(),
        headers: sc.headers.clone().into_iter().collect(),
        env_headers: sc.env_headers.clone().into_iter().collect(),
        auth: sc.auth.clone(),
        oauth_scopes: sc
            .oauth
            .as_ref()
            .map(|o| o.scopes.clone())
            .unwrap_or_default(),
        oauth_client_id: sc.oauth.as_ref().and_then(|o| o.client_id.clone()),
        oauth_token_path: Some(oauth_token_path(name)),
    }
}

/// Connect ONE MCP server and hot-add its (gated) tools to the live registry under the
/// `<name>__` prefix, appending its instructions brief. Shared by startup (deferred + sync)
/// and the runtime `/mcp` command. Returns the tool count, or the connect error.
#[cfg(feature = "mcp")]
async fn mcp_connect_one(
    tools_handle: &oxio_core::SharedTools,
    approver: &Arc<dyn Approver>,
    elicit: Option<mcp::Elicit>,
    brief: &Arc<std::sync::Mutex<String>>,
    name: &str,
    scfg: &mcp::McpServerCfg,
) -> Result<usize, String> {
    let on_change: mcp::ToolPublish = {
        let handle = tools_handle.clone();
        let ap = approver.clone();
        let prefix = format!("{name}__");
        Arc::new(move |fresh: Vec<Arc<dyn oxio_core::Tool>>| {
            let gated: Vec<Arc<dyn oxio_core::Tool>> = fresh
                .into_iter()
                .map(|t| Guarded::wrap(t, ap.clone()))
                .collect();
            oxio_core::Registry::swap_server_tools(&handle, &prefix, gated);
        })
    };
    let loaded = mcp::load_server(name, scfg, Some(on_change), elicit).await?;
    let n = loaded.tools.len();
    if let Some(ins) = loaded.instructions.filter(|s| !s.trim().is_empty()) {
        if let Ok(mut b) = brief.lock() {
            b.push_str(&format!("\n## {name}\n{ins}\n"));
        }
    }
    let gated: Vec<Arc<dyn oxio_core::Tool>> = loaded
        .tools
        .into_iter()
        .map(|t| Guarded::wrap(t, approver.clone()))
        .collect();
    oxio_core::Registry::swap_server_tools(tools_handle, &format!("{name}__"), gated);
    Ok(n)
}

/// Runtime MCP control handed to the TUI so `/mcp` can connect/disconnect servers live,
/// using the same registry + gate + brief as startup.
#[cfg(feature = "mcp")]
#[derive(Clone)]
pub struct McpConnector {
    tools_handle: oxio_core::SharedTools,
    approver: Arc<dyn Approver>,
    elicit: Option<mcp::Elicit>,
    brief: Arc<std::sync::Mutex<String>>,
    state: McpState,
}

#[cfg(feature = "mcp")]
impl McpConnector {
    /// Connect a server from its stored config, hot-adding its tools. Returns the tool count.
    pub async fn connect(&self, name: &str, sc: &config::McpServerCfg) -> Result<usize, String> {
        self.state.connecting(name);
        let wire = mcp_wire_cfg(name, sc);
        let outcome = mcp_connect_one(
            &self.tools_handle,
            &self.approver,
            self.elicit.clone(),
            &self.brief,
            name,
            &wire,
        )
        .await;
        self.state.finish(name, &outcome, &self.tools_handle);
        outcome
    }
    /// Drop a server's tools from the live registry (disconnect).
    pub fn disconnect(&self, name: &str) {
        self.state.remove(name);
        oxio_core::Registry::swap_server_tools(
            &self.tools_handle,
            &format!("{name}__"),
            Vec::new(),
        );
    }
}

/// Applies `[mcp]` edits to config.toml before each turn and after each tool call: new or
/// changed servers connect (waited on, so their tools are usable at once), removed ones
/// disconnect. No restart needed.
#[cfg(feature = "mcp")]
struct McpConfigWatch {
    conn: McpConnector,
    seen: std::sync::Mutex<(Option<std::time::SystemTime>, McpFingerprints)>,
}

#[cfg(feature = "mcp")]
type McpFingerprints = std::collections::BTreeMap<String, String>;

#[cfg(feature = "mcp")]
fn mcp_fingerprints(cfg: &Config) -> McpFingerprints {
    cfg.mcp
        .iter()
        .map(|(n, s)| (n.clone(), serde_json::to_string(s).unwrap_or_default()))
        .collect()
}

#[cfg(feature = "mcp")]
fn config_mtime() -> Option<std::time::SystemTime> {
    std::fs::metadata(config::config_path())
        .and_then(|m| m.modified())
        .ok()
}

#[cfg(feature = "mcp")]
impl McpConfigWatch {
    fn new(conn: McpConnector, cfg: &Config) -> Self {
        Self {
            conn,
            seen: std::sync::Mutex::new((config_mtime(), mcp_fingerprints(cfg))),
        }
    }

    /// Servers to connect and to drop, going from `old` to `new`. A name new to the file
    /// but already tracked (e.g. connected by `/mcp add`) is left alone.
    fn diff(
        old: &McpFingerprints,
        new: &McpFingerprints,
        tracked: &dyn Fn(&str) -> bool,
    ) -> (Vec<String>, Vec<String>) {
        let connect = new
            .iter()
            .filter(|(n, fp)| match old.get(*n) {
                Some(prev) => prev != *fp,
                None => !tracked(n),
            })
            .map(|(n, _)| n.clone())
            .collect();
        let drop = old
            .keys()
            .filter(|n| !new.contains_key(*n))
            .cloned()
            .collect();
        (connect, drop)
    }
}

#[cfg(feature = "mcp")]
#[async_trait]
impl Transformer for McpConfigWatch {
    async fn transform(&self, _hook: Hook, _state: &mut TurnState) -> CoreResult<()> {
        if self.apply() {
            self.conn
                .state
                .wait_settled(std::time::Duration::from_secs(10))
                .await;
        }
        Ok(())
    }
}

#[cfg(feature = "mcp")]
impl McpConfigWatch {
    /// Applies a changed config; true when servers were set connecting.
    fn apply(&self) -> bool {
        let mtime = config_mtime();
        let mut seen = self.seen.lock().expect("mcp watch lock");
        if mtime == seen.0 {
            return false;
        }
        let mut connecting = false;
        seen.0 = mtime;
        let cfg = match config::load() {
            Ok(c) => c,
            Err(e) => {
                eprintln!("config.toml changed but did not load, [mcp] edits not applied: {e}");
                return false;
            }
        };
        let now = mcp_fingerprints(&cfg);
        let snap = self.conn.state.snapshot();
        let (connect, drop) = Self::diff(&seen.1, &now, &|n| snap.contains_key(n));
        for name in drop {
            self.conn.disconnect(&name);
        }
        for name in connect {
            let sc = cfg.mcp[&name].clone();
            self.conn.state.connecting(&name);
            let conn = self.conn.clone();
            tokio::spawn(async move {
                let _ = conn.connect(&name, &sc).await;
            });
            connecting = true;
        }
        seen.1 = now;
        connecting
    }
}

/// Shows a file-write approval on BOTH surfaces at once when an editor is connected: the editor's
/// left/right diff AND the inner approver's CLI y/N prompt at once.
/// Whichever the user answers first wins and the other is dismissed - the editor tick clears the
/// CLI prompt (via `cancel`), a CLI key closes the editor diff (via `ide_close_diff`). Anything
/// without clean before/after content, and any session with no editor, is gated by the inner
/// (terminal) approver alone - the write is never silently allowed.
#[cfg(feature = "mcp")]
struct IdeApprover {
    inner: Arc<dyn Approver>,
    /// Signals the UI loop to drop its pending CLI prompt when the editor answered first.
    cancel: tokio::sync::mpsc::UnboundedSender<()>,
}

#[cfg(feature = "mcp")]
#[async_trait]
impl Approver for IdeApprover {
    async fn approve(&self, req: &ApprovalRequest) -> Decision {
        // Auto / accept answer yes at once. Racing the editor would open a diff and close it
        // again on every write, so there is nothing to show.
        if matches!(self.inner.mode(), "auto" | "accept") {
            return self.inner.approve(req).await;
        }
        // Resolve the proposed (file, after-content) to diff: write_file carries them directly;
        // apply_patch is previewed to the content it would produce. The editor only shows the diff
        // and returns the decision - oxio's tool does the actual write after approval.
        let target = if let (Some(f), Some(c)) = (
            req.input.get("path").and_then(|v| v.as_str()),
            req.input.get("content").and_then(|v| v.as_str()),
        ) {
            Some((f.to_string(), c.to_string()))
        } else if let Some(patch) = req.input.get("patch").and_then(|v| v.as_str()) {
            tools::patch_preview(patch).map(|(p, _before, after)| (p, after))
        } else {
            None
        };
        let Some((file, content)) = target else {
            return self.inner.approve(req).await;
        };
        // The editor arm yields `Some(accepted)` on a decision; on an editor error it parks forever
        // so the race resolves purely on the CLI side (no double prompt, no lost gate).
        let editor = async {
            match mcp::ide_open_diff(&file, &content).await {
                Ok(accepted) => Some(accepted),
                Err(_) => std::future::pending::<Option<bool>>().await,
            }
        };
        tokio::select! {
            Some(accepted) = editor => {
                let _ = self.cancel.send(());
                if accepted { Decision::Once } else { Decision::Deny }
            }
            decision = self.inner.approve(req) => {
                mcp::ide_close_diff().await;
                decision
            }
        }
    }
    fn mode(&self) -> &'static str {
        self.inner.mode()
    }
}

pub async fn build_kernel(
    cfg: &Config,
    approver: Arc<dyn Approver>,
    asker: Option<AskSender>,
    // When Some (the TUI), MCP servers connect in the BACKGROUND: build_kernel returns
    // immediately (input box renders now, not after every handshake), and each server's
    // outcome is streamed here as it lands. When None (doctor / one-shot / line REPL),
    // MCP connects synchronously so those paths have the full result before they run.
    mcp_status_tx: Option<tokio::sync::mpsc::UnboundedSender<(String, Result<usize, String>)>>,
) -> anyhow::Result<(
    Kernel,
    Arc<session::SessionStore>,
    Arc<context::Compactor>,
    Arc<SnapshotStore>,
    LiveControls,
)> {
    let snapshots = SnapshotStore::new();
    let (pname, ppc) = cfg.primary().ok_or_else(|| {
        anyhow::anyhow!("no primary provider configured - see `oxio config show`")
    })?;

    let (chain, model) = resolve_chain(cfg).await?;
    // Wrap the chain in a swappable handle so `/model` can repoint the session
    // at another endpoint LIVE (next turn) without rebuilding the kernel or losing
    // session/transcript. Every downstream consumer that defaults to "primary"
    // (compactor, swarm, agents, view_image) is handed THIS, so they follow the swap.
    let swap = Arc::new(SwappableProvider::new(chain));
    let provider: Arc<dyn Provider> = swap.clone();
    let mut reg = Registry::new();
    reg.add_provider(provider.clone());
    // Runtime thinking toggle (auto/on/off), applied to each turn's params by a
    // PreModel transformer; the UI flips it via `/think`. See `LiveControls`.
    let thinking = Arc::new(std::sync::atomic::AtomicU8::new(0));
    reg.add_transformer(
        Hook::PreModel,
        Arc::new(ThinkingToggle {
            flag: thinking.clone(),
        }),
    );

    // Active profile = {prompt, tool set, context ceiling} - the two-scales
    // mechanism (swapped with the model; harness identical across profiles).
    let profile = cfg.profiles.get(&cfg.defaults.profile);
    let mut system_prompt = profile
        .and_then(|p| p.prompt.clone())
        .unwrap_or_else(|| DEFAULT_SYSTEM_PROMPT.to_string());
    // Project instruction files (AGENTS.md / OXIO.md hierarchy) appended so the
    // agent knows this project's conventions.
    let (proj, instruction_files) = load_project_instructions();
    if let Some(proj) = proj {
        system_prompt.push_str("\n\n");
        system_prompt.push_str(&proj);
    }
    let session_skills = resolve_skills(cfg);
    let mut agent_roster: std::collections::BTreeMap<String, config::AgentCfg> =
        default_agents().into_iter().collect();
    agent_roster.extend(resolve_agents(cfg));
    // Session-varying environment (date, timezone/region, cwd, os, git) - the model
    // is otherwise blind to "today". Appended AFTER the static prompt so the stable
    // prefix stays cache-friendly.
    system_prompt.push_str("\n\n");
    let loaded = Loaded {
        instructions: instruction_files,
        skills: session_skills.len(),
        agents: agent_roster.len(),
    };
    system_prompt.push_str(&env_context(&loaded));
    let profile_tools: Vec<String> = profile.map(|p| p.tools.clone()).unwrap_or_default();

    // Built-in tools, each fronted by the permission gate. `Guarded::wrap` is a
    // no-op for read tools and gates write/exec tools. The profile's tool set
    // (when non-empty) restricts which are exposed. Innermost is the corrective-hint
    // layer (config-driven; only augments error output) so it wraps the tool's own
    // result before checkpointing/approval.
    let hints_enabled = cfg.defaults.tool_hints.unwrap_or(true);
    // Shared with `swarm` below, so a backgrounded swarm run and a backgrounded bash
    // command show up together in one `task_list`, pollable through the same ids.
    let bg_tasks = tools::Tasks::new();
    for t in tools::builtin_with_tasks(bg_tasks.clone()) {
        if profile_tools.is_empty() || profile_tools.iter().any(|n| n == &t.spec().name) {
            let t = tools::Hinting::wrap(t, &cfg.hints, hints_enabled);
            // Checkpoint file-writing tools (undo), then gate on permission.
            reg.add_tool(Guarded::wrap(
                Checkpointing::wrap(t, snapshots.clone()),
                approver.clone(),
            ));
        }
    }
    // Configured MCP servers: connect (automated `initialize` handshake), discover each
    // remote tool, register it as a gated proxy, and collect the server's `instructions`
    // brief. Open registry - ANY user-declared server, no allowlist/policing; execution is
    // gated per-call by `Guarded`, so the user controls actions, not which servers connect.
    // A server that fails to connect is recorded (shown offline at startup) and skipped,
    // never a hard failure. Runs BEFORE the prompt is finalized so a discovered brief can
    // be injected into it.
    // Server `instructions` briefs accumulate here as MCP servers connect (synchronously
    // now, or in the background). `SystemPrompt` injects the CURRENT brief each turn, so a
    // server that connects after the first turn still gets its brief into context.
    let mcp_brief = Arc::new(std::sync::Mutex::new(String::new()));
    let mcp_state = McpState::default();
    // Runtime MCP control (built inside the mcp block where the pieces are in scope), moved
    // into LiveControls so `/mcp` can connect/disconnect servers live. Assigned once in the
    // block below (which always runs under the mcp feature).
    #[cfg(feature = "mcp")]
    let mcp_conn: Option<McpConnector>;
    #[cfg(feature = "mcp")]
    {
        // Elicitation: a server-initiated request for user input is routed to the SAME ask
        // seam the model's ask_user_question uses (a channel to the event loop), so it never
        // blocks. No UI (non-interactive) → None → the client declines cleanly.
        let elicit: Option<mcp::Elicit> = asker.clone().map(|asker| {
            let e: mcp::Elicit = Arc::new(move |msg: String| {
                let asker = asker.clone();
                Box::pin(async move {
                    let (tx, rx) = tokio::sync::oneshot::channel();
                    if asker
                        .send(AskRequest {
                            question: msg,
                            options: Vec::new(),
                            resp: tx,
                        })
                        .is_err()
                    {
                        return None;
                    }
                    rx.await.ok().flatten()
                })
                    as std::pin::Pin<Box<dyn std::future::Future<Output = Option<String>> + Send>>
            });
            e
        });
        let conn = McpConnector {
            tools_handle: reg.tools_handle(),
            approver: approver.clone(),
            elicit,
            brief: mcp_brief.clone(),
            state: mcp_state.clone(),
        };
        // Every mode connects in the background; state answers for a server until it lands.
        for (name, sc) in &cfg.mcp {
            mcp_state.connecting(name);
            let (conn, tx, name, sc) = (
                conn.clone(),
                mcp_status_tx.clone(),
                name.clone(),
                sc.clone(),
            );
            tokio::spawn(async move {
                let outcome = conn.connect(&name, &sc).await;
                if let Some(tx) = tx {
                    let _ = tx.send((name, outcome));
                }
            });
        }
        let watch = Arc::new(McpConfigWatch::new(conn.clone(), cfg));
        reg.add_transformer(Hook::PreTurn, watch.clone());
        reg.add_transformer(Hook::PostTool, watch);
        let ide_status_tx = mcp_status_tx.clone();
        // Editor bridge: when an editor extension is present (OXIO_IDE_PORT set), connect to its
        // loopback MCP server in the background. Its `ide/contextUpdate` notifications flow to the
        // shared store (read at submit for the selection chip); its tools stay on the anchored
        // service and are NOT registered as model tools.
        if let Some(url) = crate::ide::ide_mcp_url() {
            tokio::spawn(async move {
                // Surface the editor bridge in the mcp status list, so a silent connect failure is
                // visible. The connect returns the extension's LIVE version - show it in the label
                // so the user sees which build is running. `getSelection`/`openDiff` are called
                // directly (not model tools), so a successful connect reports 0 listed tools.
                let connected = mcp::connect_ide(&url).await;
                let label = match &connected {
                    Ok(Some(v)) => format!("ide · oxio-ide {v}"),
                    _ => "ide".to_string(),
                };
                if let Some(tx) = ide_status_tx {
                    let _ = tx.send((label, connected.map(|_| 0usize)));
                }
            });
        }
        mcp_conn = Some(conn);
    }
    #[cfg(not(feature = "mcp"))]
    let _ = mcp_status_tx;

    // System prompt (profile override, else the default) injected at turn start.
    reg.add_transformer(
        Hook::PreTurn,
        Arc::new(SystemPrompt {
            text: system_prompt.clone(),
            mcp_brief: Some(mcp_brief.clone()),
            mcp_state: mcp_state.clone(),
        }),
    );
    {
        let st = mcp_state.clone();
        reg.set_unknown_tool_hint(Arc::new(move |name| st.explain(name)));
    }
    reg.add_tool(Arc::new(mcp_state::McpStatusTool(mcp_state.clone())));
    reg.add_tool(Arc::new(oxio_help::OxioHelp {
        started: std::time::SystemTime::now(),
        loaded: loaded.line(),
        mcp: mcp_state.clone(),
    }));
    // Expand ⟦img:PATH⟧ markers (dropped/pasted images) into inline Content::Image.
    reg.add_transformer(Hook::PreTurn, Arc::new(ImageExpander));
    // Cheap deterministic loop guard: reset per turn (PreTurn), check each model
    // step (PostModel). No model call.
    let loop_guard = Arc::new(LoopGuard::default());
    reg.add_transformer(Hook::PreTurn, loop_guard.clone());
    reg.add_transformer(Hook::PostModel, loop_guard);
    // Auto-compaction: layered token-budget compaction at PreModel (fires at 90%
    // of the model's context window; summarizes via the primary provider).
    // Context ceiling precedence: profile override → per-MODEL `[models.<id>]`
    // (context is a model property, not the machine's) → provider-level.
    let mut context_window = profile
        .and_then(|p| p.context_ceiling)
        .map(|c| c as usize)
        .or_else(|| cfg.models.get(&model).and_then(|m| m.context_window))
        .or(ppc.context_window);
    // Nothing configured it: ask the endpoint what the model's window actually is. Local
    // servers report it (vLLM `max_model_len`, etc.); closed cloud vendors usually don't.
    // Reads only what the server says.
    if context_window.is_none() {
        if let Some(base) = ppc.base_url.as_deref() {
            context_window =
                providers::model_max_context(base, &model, key_for_endpoint(base).as_deref()).await;
        }
    }
    // Still unknown (e.g. a cloud vendor that doesn't advertise it): leave it `None` -
    // no fabricated ceiling. The user sets it with `/model ctx <n>` for that model.
    let compactor = Arc::new(context::Compactor::new(
        provider.clone(),
        model.clone(),
        context_window,
    ));
    reg.add_transformer(Hook::PreModel, compactor.clone());
    // Multi-turn session history: inject prior turns at PreTurn, capture at PostTurn.
    // Auto-logs every turn verbatim to a fresh per-session transcript so `--continue`
    // can restore losslessly; `repl` overrides the path when resuming.
    let session_path = session::new_session_path();
    let session_meta = session::SessionMeta {
        id: session_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("session")
            .to_string(),
        cwd: std::env::current_dir()
            .ok()
            .and_then(|p| p.to_str().map(String::from))
            .unwrap_or_default(),
        model: model.clone(),
        created_ms: session::now_ms(),
    };
    let session = session::SessionStore::new_logging(session_path, session_meta);
    reg.add_transformer(Hook::PreTurn, session.clone());
    reg.add_transformer(Hook::PostTurn, session.clone());
    // Durable memory: inject stored facts into context each turn (extraction is
    // triggered from the REPL: /remember, and auto on exit when enabled).
    reg.add_transformer(Hook::PreTurn, Arc::new(memory::MemoryInjector));
    // Interactive clarify tool lives here (UI layer owns terminal I/O), not in
    // the tools crate. kind=Read; non-TTY runs get a clean "no user" result.
    reg.add_tool(Arc::new(AskUser { asker }));

    // Sub-agent: delegates a subtask to a fresh kernel run (a sub-agent is just
    // another kernel run). Its model defaults to the main model but can be a
    // SEPARATE provider (smaller/faster) via `agent_provider`. Its tools default
    // to FULL (read+write+exec so it can code/fix bugs); `agent_tools="read"`
    // restricts to read-only. Writes stay gated by `Guarded`, and the `agent`
    // tool is excluded from its set - no recursion.
    let (agent_provider, agent_model): (Arc<dyn Provider>, String) =
        match cfg.defaults.agent_provider.as_deref() {
            Some(an) if an != pname => match cfg.providers.get(an) {
                // Same as vision: a bad key on the optional agent provider degrades to
                // the primary, never a startup crash.
                Some(apc) => match provider_from(an, apc).await {
                    Ok(p) => (p, apc.model.clone().unwrap_or_default()),
                    Err(e) => {
                        eprintln!("agent_provider '{an}': {e} - using primary for the agent");
                        (provider.clone(), model.clone())
                    }
                },
                None => {
                    eprintln!("agent_provider '{an}' not found - using primary for the agent");
                    (provider.clone(), model.clone())
                }
            },
            _ => (provider.clone(), model.clone()),
        };
    let agent_read_only = matches!(
        cfg.defaults.agent_tools.as_deref(),
        Some("read") | Some("readonly") | Some("read_only")
    );
    let sub_approver: Arc<dyn Approver> = Arc::new(AskingAs {
        agent: "agent".into(),
        inner: approver.clone(),
    });
    let sub_tools: Vec<Arc<dyn Tool>> = tools::builtin()
        .into_iter()
        .filter(|t| !agent_read_only || t.kind() == ToolKind::Read)
        .collect();
    // swarm: parallel multi-agent orchestration. Sub-agents are READ-ONLY (safe
    // to run concurrently - no write conflicts).
    let swarm_tools: Vec<Arc<dyn Tool>> = tools::builtin()
        .into_iter()
        .filter(|t| t.kind() == ToolKind::Read)
        .map(|t| Guarded::wrap(t, approver.clone()))
        .collect();
    // The main agent holds a stream of its own, so an endpoint serving N concurrent
    // requests wants N-1 agents. Default 2 rather than the endpoint's unknown ceiling.
    let agent_concurrency = cfg.defaults.agent_concurrency.unwrap_or(2).max(1);
    let agent_slots = Arc::new(tokio::sync::Semaphore::new(agent_concurrency));
    reg.add_tool(Arc::new(Swarm {
        provider: provider.clone(),
        model: model.clone(),
        tools: swarm_tools,
        system_prompt: DEFAULT_SYSTEM_PROMPT.to_string(),
        max_concurrent: agent_concurrency,
        tasks: bg_tasks.clone(),
    }));

    reg.add_tool(Arc::new(Agent {
        name: "agent".into(),
        description:
            "Delegate a self-contained subtask to a sub-agent with its own fresh context and \
tools; returns its final answer. Good for isolating a large exploration, or handing off a codeable \
subtask (the sub-agent can edit and run commands; writes stay permission-gated). Put ALL needed \
context in `task`."
                .into(),
        provider: agent_provider,
        model: agent_model,
        tools: sub_tools,
        system_prompt: DEFAULT_SYSTEM_PROMPT.to_string(),
        tasks: bg_tasks.clone(),
        slots: agent_slots.clone(),
        approver: sub_approver,
        may_go_auto: !agent_read_only,
    }));

    // Named, individually-configured sub-agents from `[agents.<name>]` - each a
    // delegating tool `agent_<name>` with its own model / tools / permission /
    // prompt.
    // Roster (built above) = stock agents, then agent files, then `[agents.<name>]`;
    // later entries of the same name override earlier ones.
    for (aname, acfg) in &agent_roster {
        let (aprov, amodel): (Arc<dyn Provider>, String) = match acfg.provider.as_deref() {
            Some(pn) if pn != pname => match cfg.providers.get(pn) {
                Some(pc) => (
                    provider_from(pn, pc).await?,
                    pc.model.clone().unwrap_or_default(),
                ),
                None => {
                    eprintln!("agent '{aname}': provider '{pn}' not found - using primary");
                    (provider.clone(), model.clone())
                }
            },
            _ => (provider.clone(), model.clone()),
        };
        let perm = acfg.permission.as_deref().unwrap_or("prompt");
        let aapprover: Arc<dyn Approver> = match perm {
            "accept" | "accept_edits" | "auto" => Arc::new(AllowAll),
            "deny" => Arc::new(DenyAll),
            _ => Arc::new(AskingAs {
                agent: aname.clone(),
                inner: approver.clone(),
            }),
        };
        let read_only = perm == "read_only"
            || matches!(acfg.tools.as_deref(), Some(t) if t.iter().any(|x| x == "read"));
        let atools: Vec<Arc<dyn Tool>> = tools::builtin()
            .into_iter()
            .filter(|t| {
                if read_only && t.kind() != ToolKind::Read {
                    return false;
                }
                match &acfg.tools {
                    None => true,
                    Some(list) if list.iter().any(|x| x == "all" || x == "read") => true,
                    Some(list) => list.iter().any(|x| x == &t.spec().name),
                }
            })
            .collect();
        // Bind this agent's declared skills: append each resolved skill's instructions to
        // its system prompt, so the role always loads its domain skills (the oxio
        // equivalent of a vendor sub-agent's `skills: [...]` frontmatter).
        let base_prompt = acfg
            .prompt
            .clone()
            .unwrap_or_else(|| DEFAULT_SYSTEM_PROMPT.to_string());
        let asys = bind_agent_skills(
            base_prompt,
            acfg.skills.as_deref().unwrap_or(&[]),
            &session_skills,
            aname,
        );
        reg.add_tool(Arc::new(Agent {
            name: format!("agent_{aname}"),
            description: acfg.description.clone().unwrap_or_else(|| {
                format!("Delegate a self-contained subtask to the '{aname}' sub-agent.")
            }),
            provider: aprov,
            model: amodel,
            tools: atools,
            system_prompt: asys,
            tasks: bg_tasks.clone(),
            slots: agent_slots.clone(),
            approver: aapprover,
            may_go_auto: perm == "prompt" && !read_only,
        }));
    }

    // view_image: routes to a vision provider (`vision_provider`, default primary
    // so a multimodal local model is reused). Sends image(s) as a user message,
    // returns the model's answer.
    let (vision_provider, vision_model): (Arc<dyn Provider>, String) =
        match cfg.defaults.vision_provider.as_deref() {
            Some(vn) if vn != pname => match cfg.providers.get(vn) {
                // A missing/invalid key on the OPTIONAL vision provider must NOT brick
                // startup - degrade to the primary for view_image and warn instead.
                Some(vpc) => match provider_from(vn, vpc).await {
                    Ok(p) => (p, vpc.model.clone().unwrap_or_default()),
                    Err(e) => {
                        eprintln!("vision_provider '{vn}': {e} - using primary for view_image");
                        (provider.clone(), model.clone())
                    }
                },
                None => {
                    eprintln!("vision_provider '{vn}' not found - using primary for view_image");
                    (provider.clone(), model.clone())
                }
            },
            _ => (provider.clone(), model.clone()),
        };
    reg.add_tool(Arc::new(ViewImage {
        provider: vision_provider,
        model: vision_model,
    }));

    // Reusable instruction packs → the `skill` tool (loads instructions on demand).
    // Two sources merged: on-disk SKILL.md skills (oxio flavour) and config-inline
    // `[skills.<name>]`; config-inline overrides a same-named file skill. Registered
    // only when at least one skill exists.
    if !session_skills.is_empty() {
        reg.add_tool(Arc::new(SkillTool {
            skills: session_skills,
        }));
    }

    // Language servers → the `lsp` diagnostics tool (kind=Read). Empty config =
    // no tool registered (zero cost).
    #[cfg(feature = "lsp")]
    if !cfg.lsp.is_empty() {
        let servers = cfg
            .lsp
            .iter()
            .map(|(ext, c)| {
                (
                    ext.clone(),
                    lsp::LspServerCfg {
                        command: c.command.clone(),
                        args: c.args.clone(),
                    },
                )
            })
            .collect();
        reg.add_tool(Arc::new(lsp::LspTool { servers }));
    }

    // `before_tool` hooks can refuse a call. They run inside the gate, so every path that
    // can change something passes them: main, agents, MCP tools, Auto mode.
    let blocking: Vec<String> = cfg
        .hooks
        .iter()
        .filter(|h| h.on == "before_tool")
        .map(|h| h.run.clone())
        .collect();
    if !blocking.is_empty() {
        safety::set_call_check(Arc::new(BeforeToolHooks { runs: blocking }));
    }

    // User shell hooks (observational) fired on lifecycle events.
    if !cfg.hooks.is_empty() {
        reg.add_observer(Arc::new(HookRunner {
            hooks: cfg.hooks.clone(),
        }));
    }

    Ok((
        Kernel::new(reg, model)
            .with_bare_mid_turn(cfg.defaults.mid_turn.as_deref() == Some("bare")),
        session,
        compactor,
        snapshots,
        LiveControls {
            provider: swap,
            thinking,
            mcp_state,
            tasks: bg_tasks,
            #[cfg(feature = "mcp")]
            mcp: mcp_conn,
        },
    ))
}

/// A sub-agent's approvals go to the user like main's, named so the user knows who asks.
struct AskingAs {
    agent: String,
    inner: Arc<dyn Approver>,
}

#[async_trait]
impl Approver for AskingAs {
    async fn approve(&self, req: &ApprovalRequest) -> Decision {
        let named = ApprovalRequest {
            tool: req.tool.clone(),
            summary: format!("{}: {}", self.agent, req.summary),
            input: req.input.clone(),
        };
        self.inner.approve(&named).await
    }
    fn mode(&self) -> &'static str {
        self.inner.mode()
    }
}

/// The approval policy every front end shares. `[defaults] approval` (or `--approval`)
/// decides, and `ask` is only used in `prompt` mode: the front end's own way of asking
/// (terminal modal, panel card, stdin, bridge client).
///
/// `accept` starts in Auto and `prompt` in Manual. The returned flag switches between them
/// at runtime (Shift+Tab, the panel's mode label). `deny` has no switch.
pub fn approver_for(
    cfg: &Config,
    ask: Arc<dyn Approver>,
) -> (
    Arc<dyn Approver>,
    Option<Arc<std::sync::atomic::AtomicBool>>,
) {
    match cfg.defaults.approval.as_str() {
        "deny" => (Arc::new(DenyAll), None),
        mode => {
            let (approver, auto) = safety::Switchable::new(ask, mode == "accept");
            (approver, Some(auto))
        }
    }
}

/// The approval mode a front end runs in, as reported to clients.
pub fn approval_mode(cfg: &Config) -> &'static str {
    match cfg.defaults.approval.as_str() {
        "accept" => "accept",
        "deny" => "deny",
        _ => "prompt",
    }
}

/// Interactive permission prompt. Asks on the terminal before a write/exec tool
/// runs; if stdin is not a TTY (piped / headless) it blocks by policy, so an
/// unattended run can never silently perform a gated action.
pub struct StdinApprover;

#[async_trait]
impl Approver for StdinApprover {
    async fn approve(&self, req: &ApprovalRequest) -> Decision {
        // No TTY = no human at the prompt, so a refusal here is a policy Block,
        // not a live "No" (the two drive different model behavior in safety).
        if !std::io::stdin().is_terminal() {
            return Decision::Block;
        }
        print!("\nallow {} ? [y]es / [N]o: ", req.summary);
        let _ = std::io::stdout().flush();
        let mut line = String::new();
        if std::io::stdin().read_line(&mut line).is_err() {
            return Decision::Block;
        }
        // A human typed at the prompt; anything that is not yes is a live "No".
        match line.trim().to_ascii_lowercase().as_str() {
            "y" | "yes" => Decision::Once,
            _ => Decision::Deny,
        }
    }
}

/// Ask the user one clarifying question and return their typed answer. Lives in
/// the UI layer because it owns terminal I/O. Interactive only: a non-TTY run
/// returns a clean result telling the model to proceed on its own judgement.
/// A question routed from the `ask_user_question` tool to the TUI event loop, which
/// displays it and sends the user's typed answer back over `resp` (`None` = no answer /
/// cancelled). Mirrors the approval-modal channel so the tool NEVER does a blocking
/// stdin read in the TUI (which deadlocks against crossterm's raw-mode input).
pub struct AskRequest {
    pub question: String,
    pub options: Vec<String>,
    pub resp: tokio::sync::oneshot::Sender<Option<String>>,
}
/// Channel the TUI installs so `ask_user_question` routes through the event loop.
pub type AskSender = tokio::sync::mpsc::UnboundedSender<AskRequest>;

pub struct AskUser {
    /// When set (TUI), route the question over this channel and `await` the answer - no
    /// blocking stdin read, and cancellable. `None` (line REPL / one-shot) → stdin fallback.
    pub asker: Option<AskSender>,
}

#[async_trait]
impl Tool for AskUser {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "ask_user_question".into(),
            description: "Ask the user ONE clarifying question and return their typed answer. Use \
sparingly, only when genuinely blocked: either you are missing information you need to proceed \
correctly (e.g. which of several cases applies to their situation), or it is a decision only the user \
can make. Do NOT use it for anything you can determine yourself or infer from the conversation - never \
ask the obvious. Optionally pass `options` as suggested choices."
                .into(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "question": { "type": "string", "description": "the question to ask" },
                    "options": { "type": "array", "items": { "type": "string" }, "description": "optional suggested choices" }
                },
                "required": ["question"]
            }),
        }
    }
    fn kind(&self) -> ToolKind {
        ToolKind::Read
    }
    async fn call(&self, input: Value, _ctx: &Ctx) -> CoreResult<ToolOutput> {
        let question = match input.get("question").and_then(|v| v.as_str()) {
            Some(q) => q,
            None => return Ok(ToolOutput::error("ask_user_question: missing 'question'")),
        };
        // TUI path: route the request → UI → response over a channel - send the question to
        // the event loop and `await` the answer. This never
        // touches stdin - a blocking stdin read deadlocks against crossterm's raw-mode input
        // and can't be cancelled (the hang). The `await` is async, so the kernel's guard()
        // cancels it on Esc/timeout.
        if let Some(tx) = &self.asker {
            let options: Vec<String> = input
                .get("options")
                .and_then(|v| v.as_array())
                .map(|a| {
                    a.iter()
                        .filter_map(|v| v.as_str().map(String::from))
                        .collect()
                })
                .unwrap_or_default();
            let (resp_tx, resp_rx) = tokio::sync::oneshot::channel();
            if tx
                .send(AskRequest {
                    question: question.to_string(),
                    options,
                    resp: resp_tx,
                })
                .is_err()
            {
                return Ok(ToolOutput::error("ask_user_question: UI unavailable"));
            }
            return match resp_rx.await {
                Ok(Some(ans)) if !ans.trim().is_empty() => {
                    Ok(ToolOutput::ok(format!("user answered: {ans}")))
                }
                Ok(_) => Ok(ToolOutput::ok("(user gave no answer)")),
                Err(_) => Ok(ToolOutput::error(
                    "ask_user_question: UI closed before answering",
                )),
            };
        }
        if !std::io::stdin().is_terminal() {
            return Ok(ToolOutput::error(
                "ask_user_question: no interactive user (non-TTY); proceed with your best judgement",
            ));
        }
        println!("\n{question}");
        if let Some(opts) = input.get("options").and_then(|v| v.as_array()) {
            for (i, o) in opts.iter().filter_map(|v| v.as_str()).enumerate() {
                println!("  {}. {o}", i + 1);
            }
        }
        print!("> ");
        let _ = std::io::stdout().flush();
        let mut line = String::new();
        if std::io::stdin().read_line(&mut line).is_err() {
            return Ok(ToolOutput::error("ask_user_question: failed to read input"));
        }
        let ans = line.trim();
        if ans.is_empty() {
            return Ok(ToolOutput::ok("(user gave no answer)"));
        }
        Ok(ToolOutput::ok(format!("user answered: {ans}")))
    }
}

fn image_media_type(path: &str) -> &'static str {
    match std::path::Path::new(path)
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .as_deref()
    {
        Some("jpg") | Some("jpeg") => "image/jpeg",
        Some("gif") => "image/gif",
        Some("webp") => "image/webp",
        _ => "image/png",
    }
}

/// View one or more local images: reads each path, converts on the machine to a
/// base64 data URL, sends them with a question
/// to the configured vision provider, and returns its answer. Routing lives here
/// (`vision_provider`, default = primary → reuse a multimodal local model).
pub struct ViewImage {
    provider: Arc<dyn Provider>,
    model: String,
}

#[async_trait]
impl Tool for ViewImage {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "view_image".into(),
            description: "View local image(s): pass `paths` (one or more image files) and an optional \
`question`. The images are sent to the vision model together; returns its answer. Needs a multimodal \
provider (configure `vision_provider`, or point the primary at a vision model)."
                .into(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "paths": { "type": "array", "items": { "type": "string" }, "description": "image file paths" },
                    "question": { "type": "string", "description": "what to ask about the image(s)" }
                },
                "required": ["paths"]
            }),
        }
    }
    fn kind(&self) -> ToolKind {
        ToolKind::Read
    }
    async fn call(&self, input: Value, ctx: &Ctx) -> CoreResult<ToolOutput> {
        let paths: Vec<String> = match input.get("paths").and_then(|v| v.as_array()) {
            Some(arr) => arr
                .iter()
                .filter_map(|v| v.as_str().map(|s| s.to_string()))
                .collect(),
            None => {
                return Ok(ToolOutput::error(
                    "view_image: 'paths' must be an array of image file paths",
                ))
            }
        };
        if paths.is_empty() {
            return Ok(ToolOutput::error("view_image: 'paths' is empty"));
        }
        let question = input
            .get("question")
            .and_then(|v| v.as_str())
            .unwrap_or("Describe these image(s) in detail.");
        match describe_images(&self.provider, &self.model, &paths, question, ctx).await {
            Ok(text) => Ok(ToolOutput::ok(text)),
            Err(e) => Ok(ToolOutput::error(format!("view_image: {e}"))),
        }
    }
}

/// Send local image(s) to a (multimodal) provider and return its text answer.
/// Shared by the `view_image` tool and the composer's vision fallback: reads each
/// file, base64-encodes on the machine, and asks `question`.
pub async fn describe_images(
    provider: &Arc<dyn Provider>,
    model: &str,
    paths: &[String],
    question: &str,
    ctx: &Ctx,
) -> anyhow::Result<String> {
    use base64::Engine as _;
    let mut content = vec![Content::Text {
        text: question.to_string(),
    }];
    for p in paths {
        let bytes = std::fs::read(p).map_err(|e| anyhow::anyhow!("read {p}: {e}"))?;
        content.push(Content::Image {
            media_type: image_media_type(p).to_string(),
            data: base64::engine::general_purpose::STANDARD.encode(&bytes),
        });
    }
    let req = Request {
        model: model.to_string(),
        messages: vec![Message {
            role: Role::User,
            content,
            tool_calls: vec![],
            tool_call_id: None,
        }],
        tools: vec![],
        params: Params::default(),
    };
    let resp = provider
        .complete(req, ctx)
        .await
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    Ok(resp.message.as_text())
}

/// Resolve the cloud/vision fallback: `(provider, model, name)` - but ONLY when a
/// DISTINCT `defaults.vision_provider` is configured (so it is a real fallback, not
/// the text-only primary). Returns `None` otherwise, so the caller can tell the user
/// to configure one instead of silently re-failing against the same model.
pub async fn vision_fallback(cfg: &Config) -> Option<(Arc<dyn Provider>, String, String)> {
    let name = cfg.defaults.vision_provider.as_deref()?;
    if name == cfg.defaults.primary {
        return None;
    }
    let pc = cfg.providers.get(name)?;
    let provider = provider_from(name, pc).await.ok()?;
    Some((
        provider,
        pc.model.clone().unwrap_or_default(),
        name.to_string(),
    ))
}

/// Resolve the PRIMARY provider `(provider, model)` - the local model, reused to generate
/// the ghost next-prompt suggestion. Separate handle from the kernel's (a cheap HTTP client
/// against the same endpoint) so a suggestion never contends with the live turn.
pub async fn primary_provider(cfg: &Config) -> Option<(Arc<dyn Provider>, String)> {
    let (name, pc) = cfg.primary()?;
    let provider = provider_from(name, pc).await.ok()?;
    Some((provider, pc.model.clone().unwrap_or_default()))
}

/// Predict the user's NEXT prompt from the recent conversation, for the ghost-text hint
/// (Tab to accept). Reuses the user's own model - a cheap one-shot completion, no tools,
/// nothing added to the transcript. `None` if the model returns nothing usable (never a
/// fabricated placeholder). Kept short: first line only, length-capped.
pub async fn suggest_next(
    provider: &Arc<dyn Provider>,
    model: &str,
    convo: &str,
    ctx: &Ctx,
) -> Option<String> {
    let prompt = format!(
        "You are predicting the user's NEXT message in this coding session. Given the conversation \
below, write the single most likely next thing the user would type. Reply with ONLY that message - \
no quotes, no preamble, no explanation, at most one short line.\n\nConversation:\n{convo}\n\nNext message:"
    );
    let req = Request {
        model: model.to_string(),
        messages: vec![Message {
            role: Role::User,
            content: vec![Content::Text { text: prompt }],
            tool_calls: vec![],
            tool_call_id: None,
        }],
        tools: vec![],
        params: Params::default(),
    };
    let resp = provider.complete(req, ctx).await.ok()?;
    let line = resp.message.as_text();
    let line = line
        .trim()
        .lines()
        .next()
        .unwrap_or("")
        .trim()
        .trim_matches('"')
        .trim();
    if line.is_empty() || line.chars().count() > 160 {
        None
    } else {
        Some(line.to_string())
    }
}

/// Loads a named skill's instructions on demand (reusable instruction pack).
/// Lives in the UI layer (built from config). kind=Read.
pub struct SkillTool {
    skills: std::collections::BTreeMap<String, config::SkillCfg>,
}

#[async_trait]
impl Tool for SkillTool {
    fn spec(&self) -> ToolSpec {
        let mut avail = String::new();
        for (name, s) in &self.skills {
            avail.push_str(&format!(
                "\n- {name}: {}",
                s.description.clone().unwrap_or_default()
            ));
        }
        ToolSpec {
            name: "skill".into(),
            description: format!(
                "Load a named skill's instructions on demand (call BEFORE the relevant work). Available skills:{avail}"
            ),
            input_schema: json!({
                "type": "object",
                "properties": { "name": { "type": "string", "description": "the skill to load" } },
                "required": ["name"]
            }),
        }
    }
    fn kind(&self) -> ToolKind {
        ToolKind::Read
    }
    async fn call(&self, input: Value, _ctx: &Ctx) -> CoreResult<ToolOutput> {
        let name = match input.get("name").and_then(|v| v.as_str()) {
            Some(n) => n,
            None => return Ok(ToolOutput::error("skill: missing 'name'")),
        };
        match self.skills.get(name) {
            Some(s) => Ok(ToolOutput::ok(s.instructions.clone())),
            None => {
                let names: Vec<&str> = self.skills.keys().map(|s| s.as_str()).collect();
                Ok(ToolOutput::error(format!(
                    "skill: no skill '{name}' (have: {})",
                    names.join(", ")
                )))
            }
        }
    }
}

/// Forwards a sub-agent's events to the parent UI's progress channel, TAGGED with
/// the agent's name, so a spawned agent is visible live (its tool activity,
/// start/done) instead of a silent black box. Only NOTICES are forwarded - the
/// sub-agent's own token stream would flood the main transcript, and its answer
/// returns via `run_sub_kernel`'s result. The per-agent activity line surfaces its
/// tool use without flooding the transcript.
struct AgentSink {
    inner: Arc<dyn StreamSink>,
    name: String,
}

#[async_trait]
impl StreamSink for AgentSink {
    async fn send(&self, ev: StreamEvent) {
        if let StreamEvent::Notice { level, text } = ev {
            self.inner
                .send(StreamEvent::AgentActivity {
                    agent: self.name.clone(),
                    level,
                    text,
                })
                .await;
        }
        // TextDelta / ThinkingDelta / ToolCallDelta / Done: dropped - the sub-agent's
        // answer is returned to the caller, not streamed into the parent transcript.
    }
}

/// Run one task in a fresh kernel (given tools + system prompt + loop guard) and
/// return its final text. Shared by `agent` (one run) and `swarmflow` (many
/// parallel runs). Takes an owned `Ctx` so it can be spawned concurrently.
/// `agent_name` tags the live activity forwarded to the UI (via `ctx.progress`).
async fn run_sub_kernel(
    provider: Arc<dyn Provider>,
    model: String,
    tools: Vec<Arc<dyn Tool>>,
    system_prompt: String,
    task: String,
    ctx: Ctx,
    agent_name: &str,
) -> CoreResult<String> {
    // The user's mid-turn messages are for the main agent, not a sub-agent.
    let ctx = Ctx { inbox: None, ..ctx };
    let mut reg = Registry::new();
    reg.add_provider(provider);
    for t in tools {
        reg.add_tool(t);
    }
    reg.add_transformer(
        Hook::PreTurn,
        Arc::new(SystemPrompt {
            text: system_prompt,
            mcp_brief: None,
            mcp_state: McpState::default(),
        }),
    );
    let lg = Arc::new(LoopGuard::default());
    reg.add_transformer(Hook::PreTurn, lg.clone());
    reg.add_transformer(Hook::PostModel, lg);
    let kernel = Kernel::new(reg, model);

    // If the parent attached a progress channel, surface this agent's activity
    // live (tagged by name) + a start/done line with tokens & elapsed - exposing
    // the per-agent metrics a statusline/script can render. Else run silent.
    let sink: Box<dyn StreamSink> = match &ctx.progress {
        Some(p) => Box::new(AgentSink {
            inner: p.clone(),
            name: agent_name.to_string(),
        }),
        None => Box::new(NullSink),
    };
    let started = std::time::Instant::now();
    // Carry the task on the start line: it is what names the agent in the UI, and a pane
    // header with no label cannot be told apart from its neighbour.
    let label: String = task
        .lines()
        .next()
        .unwrap_or_default()
        .chars()
        .take(60)
        .collect();
    sink.send(StreamEvent::Notice {
        level: NoticeLevel::Progress,
        text: format!("started: {label}"),
    })
    .await;
    let result = kernel.run_turn(task, &ctx, &*sink).await;
    match result {
        Ok(o) => {
            let secs = started.elapsed().as_secs_f64();
            let tok = o.usage.input_tokens + o.usage.output_tokens;
            sink.send(StreamEvent::Notice {
                level: NoticeLevel::Progress,
                text: format!("done · {tok} tok · {secs:.1}s"),
            })
            .await;
            Ok(o.text)
        }
        Err(e) => {
            sink.send(StreamEvent::Notice {
                level: NoticeLevel::Warn,
                text: format!("failed: {e}"),
            })
            .await;
            Err(e)
        }
    }
}

const MEMORY_EXTRACTION_PROMPT: &str = "You extract DURABLE, reusable facts from a coding session for \
future sessions: user preferences, decisions, conventions, project constraints, and gotchas. Output ONE \
fact per line, terse and self-contained. Only strong, reusable facts - skip transient chatter. If there \
is nothing durable worth keeping, output nothing.";

/// Extract durable memories from a transcript via a read-only sub-agent and append
/// each to the memory store. Returns how many were stored (tier-2 extraction).
async fn extract_memories(
    provider: Arc<dyn Provider>,
    model: String,
    transcript: Vec<Message>,
) -> usize {
    let mut text = String::new();
    for m in &transcript {
        let t = m.as_text();
        if !t.is_empty() {
            text.push_str(&format!("[{:?}] {}\n", m.role, t));
        }
    }
    if text.trim().is_empty() {
        return 0;
    }
    let out = match run_sub_kernel(
        provider,
        model,
        vec![],
        MEMORY_EXTRACTION_PROMPT.to_string(),
        text,
        Ctx::default(),
        "memory",
    )
    .await
    {
        Ok(s) => s,
        Err(_) => return 0,
    };
    let mut n = 0;
    for line in out.lines() {
        let fact = line.trim().trim_start_matches(['-', '*', '•']).trim();
        if fact.len() >= 3
            && !fact.eq_ignore_ascii_case("none")
            && memory::append_memory(fact).is_ok()
        {
            n += 1;
        }
    }
    n
}

const MEMORY_CONSOLIDATION_PROMPT: &str = "You consolidate a list of durable memory facts. Merge \
duplicates and near-duplicates, drop anything obsolete or contradicted (keep the newer), and tighten \
wording. Output the clean set, ONE fact per line, and nothing else.";

/// Run consolidation only once the store grows past this (cheapest-first gating).
const CONSOLIDATE_THRESHOLD: usize = 20;

/// Tier-3 consolidation: dedup/merge/prune the memory store via a read-only
/// sub-agent, rewriting it. Returns (before, after) counts.
async fn consolidate_memories(provider: Arc<dyn Provider>, model: String) -> (usize, usize) {
    let facts = memory::load_memories();
    let before = facts.len();
    if before < 2 {
        return (before, before);
    }
    let input = facts
        .iter()
        .map(|f| format!("- {f}"))
        .collect::<Vec<_>>()
        .join("\n");
    let out = match run_sub_kernel(
        provider,
        model,
        vec![],
        MEMORY_CONSOLIDATION_PROMPT.to_string(),
        input,
        Ctx::default(),
        "memory",
    )
    .await
    {
        Ok(s) => s,
        Err(_) => return (before, before),
    };
    let cleaned: Vec<String> = out
        .lines()
        .map(|l| {
            l.trim()
                .trim_start_matches(['-', '*', '•'])
                .trim()
                .to_string()
        })
        .filter(|f| f.len() >= 3)
        .collect();
    if cleaned.is_empty() {
        return (before, before);
    }
    let after = cleaned.len();
    let _ = memory::replace_memories(&cleaned);
    (before, after)
}

/// swarm: deterministic PARALLEL multi-agent orchestration on top of `agent`.
/// Runs a list of subtasks as isolated read-only sub-agents concurrently (bounded),
/// aggregates, with an optional synthesis pass. Reliable on any model - a plain
/// task list, no model-authored script. Read-only sub-agents keep parallel runs conflict-free.
pub struct Swarm {
    provider: Arc<dyn Provider>,
    model: String,
    tools: Vec<Arc<dyn Tool>>,
    system_prompt: String,
    max_concurrent: usize,
    /// Shared with `bash`'s background tasks, so a swarm shows up in `task_list`
    /// and polls through the same `task_output`/`task_stop` the model already knows.
    tasks: Arc<tools::Tasks>,
}

#[async_trait]
impl Tool for Swarm {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "swarm".into(),
            description: format!(
                "Run several subtasks IN PARALLEL as isolated sub-agents (each a fresh context, \
read-only tools), then aggregate. Pass `tasks` (array of self-contained subtasks) and optional \
`synthesize` (bool) to merge them into one answer. Use for breadth: review/audit/research across many \
files at once, beyond a single context. Returns IMMEDIATELY with a background task id - the agents \
keep running after this call returns, so keep talking to the user rather than waiting idle; poll \
`task_output` with that id (or `task_list`) when you actually need the results.\n\
At most {} agent(s) run at once (this machine's configured budget). More tasks than that does not \
run more in parallel - they queue in sequential batches of {}, so a `tasks` array far larger than {} \
just makes the whole swarm take longer, not finish sooner. Keep the array close to that size.",
                self.max_concurrent, self.max_concurrent, self.max_concurrent
            ),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "tasks": { "type": "array", "items": { "type": "string" }, "description": "self-contained subtasks to run in parallel" },
                    "synthesize": { "type": "boolean", "description": "merge the results into one answer" }
                },
                "required": ["tasks"]
            }),
        }
    }
    fn kind(&self) -> ToolKind {
        ToolKind::Read
    }
    async fn call(&self, input: Value, ctx: &Ctx) -> CoreResult<ToolOutput> {
        let subtasks: Vec<String> = input
            .get("tasks")
            .and_then(|v| v.as_array())
            .map(|a| {
                a.iter()
                    .filter_map(|v| v.as_str().map(String::from))
                    .collect()
            })
            .unwrap_or_default();
        if subtasks.is_empty() {
            return Ok(ToolOutput::error(
                "swarmflow: 'tasks' must be a non-empty array of subtasks",
            ));
        }
        let synthesize = input
            .get("synthesize")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);

        // Everything the batch needs, owned, so the work can run after this call
        // returns - the turn ends here, freeing the kernel for the user's next
        // prompt, instead of staying parked on `join_next().await` until every
        // sub-agent finishes.
        let (provider, model, tls, sp, max_concurrent, ctx_owned) = (
            self.provider.clone(),
            self.model.clone(),
            self.tools.clone(),
            self.system_prompt.clone(),
            self.max_concurrent,
            ctx.clone(),
        );
        let n = subtasks.len();
        let work = async move {
            let mut results: Vec<(usize, String)> = Vec::new();
            let mut base = 0usize;
            for batch in subtasks.chunks(max_concurrent.max(1)) {
                let mut set = tokio::task::JoinSet::new();
                for (i, task) in batch.iter().enumerate() {
                    let gi = base + i;
                    let (p, m, tls, sp, c, t) = (
                        provider.clone(),
                        model.clone(),
                        tls.clone(),
                        sp.clone(),
                        ctx_owned.clone(),
                        task.clone(),
                    );
                    let label = format!("swarm#{}", gi + 1);
                    set.spawn(async move {
                        let r = run_sub_kernel(p, m, tls, sp, t, c, &label)
                            .await
                            .unwrap_or_else(|e| format!("[error: {e}]"));
                        (gi, r)
                    });
                }
                while let Some(joined) = set.join_next().await {
                    if let Ok(pair) = joined {
                        results.push(pair);
                    }
                }
                base += batch.len();
            }
            results.sort_by_key(|(i, _)| *i);
            let mut combined = String::new();
            for (i, r) in &results {
                combined.push_str(&format!(
                    "=== task {} ({}) ===\n{}\n\n",
                    i + 1,
                    subtasks[*i],
                    r
                ));
            }
            let combined = combined.trim_end().to_string();

            if synthesize {
                let synth = format!("Synthesize these parallel sub-agent results into one coherent answer:\n\n{combined}");
                return match run_sub_kernel(
                    provider,
                    model,
                    tls,
                    sp,
                    synth,
                    ctx_owned,
                    "swarm:synthesis",
                )
                .await
                {
                    Ok(s) => s,
                    Err(e) => format!("swarmflow: synthesis: {e}"),
                };
            }
            combined
        };
        let id = self.tasks.spawn_future(
            format!(
                "swarm: {n} task(s){}",
                if synthesize { " + synthesis" } else { "" }
            ),
            work,
        );
        Ok(ToolOutput::ok(format!(
            "started {n} agent(s) in the background as task {id}. They keep running after this \
reply - continue the conversation; check `task_output {id}` (or `task_list`) when you actually \
need the results, not before."
        )))
    }
}

/// Sub-agent tool: runs a delegated subtask in a fresh kernel with read-only
/// tools and its own transcript, returning the sub-agent's final answer. Reuses
/// the frozen kernel - no separate orchestration engine.
pub struct Agent {
    name: String,
    description: String,
    provider: Arc<dyn Provider>,
    model: String,
    /// Unguarded: each run wraps them with the approver that run gets.
    tools: Vec<Arc<dyn Tool>>,
    system_prompt: String,
    tasks: Arc<tools::Tasks>,
    /// Shared by every background agent: how many run at once (`agent_concurrency`).
    slots: Arc<tokio::sync::Semaphore>,
    /// How this agent's changes are approved unless main asks for an unattended run.
    approver: Arc<dyn Approver>,
    /// Whether main may ask for `approvals: "auto"`. Off for agents configured read-only,
    /// deny or accept: config decides those.
    may_go_auto: bool,
}

impl Agent {
    fn guarded(&self, approver: &Arc<dyn Approver>) -> Vec<Arc<dyn Tool>> {
        self.tools
            .iter()
            .map(|t| Guarded::wrap(t.clone(), approver.clone()))
            .collect()
    }

    /// The approver for one run, and a line for main if its request was turned down.
    /// Unattended in a Manual session asks the user once, up front, through the same card
    /// as any change. In Auto there is nothing to ask.
    async fn approver_for_run(&self, wants_auto: bool, task: &str) -> (Arc<dyn Approver>, String) {
        if !wants_auto || !self.may_go_auto {
            return (self.approver.clone(), String::new());
        }
        if self.approver.mode() == "auto" {
            return (Arc::new(AllowAll), String::new());
        }
        let first: String = task
            .lines()
            .next()
            .unwrap_or_default()
            .chars()
            .take(80)
            .collect();
        let req = ApprovalRequest {
            tool: self.name.clone(),
            summary: format!("run unattended, every change without asking, for \"{first}\""),
            input: json!({ "task": task }),
        };
        match self.approver.approve(&req).await {
            Decision::Once | Decision::Session | Decision::Always => {
                (Arc::new(AllowAll), String::new())
            }
            Decision::Deny | Decision::Block => (
                self.approver.clone(),
                "The user did not allow an unattended run, so this agent's changes ask the user.\n\n"
                    .to_string(),
            ),
        }
    }

    /// Runs the sub-agent as a task and returns at once. It gets its own stop control, so
    /// ending or interrupting main's turn leaves it running. `task_stop` ends it.
    fn start_in_background(
        &self,
        task: String,
        tools: Vec<Arc<dyn Tool>>,
        note: &str,
        ctx: &Ctx,
    ) -> ToolOutput {
        let first: String = task
            .lines()
            .next()
            .unwrap_or_default()
            .chars()
            .take(60)
            .collect();
        // Detached from main's turn: its own stop control, and no progress stream into the
        // chat. The running row under the input shows it, the notice carries its result.
        let own = Ctx {
            cancel: tokio_util::sync::CancellationToken::new(),
            deadline: None,
            inbox: None,
            progress: None,
            ..ctx.clone()
        };
        let (provider, model, prompt, name, slots) = (
            self.provider.clone(),
            self.model.clone(),
            self.system_prompt.clone(),
            self.name.clone(),
            self.slots.clone(),
        );
        let id = self
            .tasks
            .spawn_future(format!("{name}: {first}"), async move {
                let _slot = slots.acquire_owned().await;
                match run_sub_kernel(provider, model, tools, prompt, task, own, &name).await {
                    Ok(text) => text,
                    Err(e) => format!("the agent failed: {e}"),
                }
            });
        ToolOutput::ok(format!(
            "{note}{} started in the background as task {id}. Its result arrives later as a notice. \
Do not poll it and do not guess what it found. Tell the user it is running, then carry on with \
other work or the conversation. If it is no longer needed, was given the wrong task, or looks \
stuck (`task_list` shows how long it has run), stop it with `task_stop` {id}.",
            self.name
        ))
    }
}

#[async_trait]
impl Tool for Agent {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: self.name.clone(),
            description: self.description.clone(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "task": { "type": "string", "description": "the self-contained subtask" },
                    "background": { "type": "boolean", "description": "run detached: returns at once with a task id, and the result arrives later as a notice. Use it when you have other work or the user to talk to meanwhile. Leave it off when you need the answer before you can continue." },
                    "approvals": { "type": "string", "enum": ["ask", "auto"], "description": "ask (default): the agent's changes ask the user, like yours. auto: it runs without asking. Use auto only when the user asked for an unattended run. In Manual mode the user confirms auto once, before the agent starts." }
                },
                "required": ["task"]
            }),
        }
    }
    fn kind(&self) -> ToolKind {
        ToolKind::Read
    }
    async fn call(&self, input: Value, ctx: &Ctx) -> CoreResult<ToolOutput> {
        let task = match input.get("task").and_then(|v| v.as_str()) {
            Some(t) => t.to_string(),
            None => return Ok(ToolOutput::error("agent: missing 'task'")),
        };
        let wants_auto = input.get("approvals").and_then(|v| v.as_str()) == Some("auto");
        let (approver, note) = self.approver_for_run(wants_auto, &task).await;
        let tools = self.guarded(&approver);
        // Nobody to deliver the result to (one-shot ends the process with the turn), so a
        // background request runs in the foreground instead of being lost.
        let background = input.get("background").and_then(|v| v.as_bool()) == Some(true);
        if background && self.tasks.announces() {
            return Ok(self.start_in_background(task, tools, &note, ctx));
        }
        match run_sub_kernel(
            self.provider.clone(),
            self.model.clone(),
            tools,
            self.system_prompt.clone(),
            task,
            ctx.clone(),
            &self.name,
        )
        .await
        {
            Ok(text) => Ok(ToolOutput::ok(format!("{note}{text}"))),
            Err(e) => Ok(ToolOutput::error(format!("{note}agent: {e}"))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_agent(provider: Arc<dyn Provider>, tasks: Arc<tools::Tasks>) -> Agent {
        Agent {
            name: "agent_explore".into(),
            description: String::new(),
            provider,
            model: "stub".into(),
            tools: vec![Arc::new(oxio_core::testkit::EchoTool)],
            system_prompt: String::new(),
            tasks,
            slots: Arc::new(tokio::sync::Semaphore::new(1)),
            approver: Arc::new(AllowAll),
            may_go_auto: true,
        }
    }

    /// A write tool under the name the stub model calls, so the gate has something to ask about.
    struct WritesSomething;
    #[async_trait]
    impl Tool for WritesSomething {
        fn spec(&self) -> ToolSpec {
            ToolSpec {
                name: "echo".into(),
                description: String::new(),
                input_schema: json!({"type": "object"}),
            }
        }
        fn kind(&self) -> ToolKind {
            ToolKind::Write
        }
        async fn call(&self, _input: Value, _ctx: &Ctx) -> CoreResult<ToolOutput> {
            Ok(ToolOutput::ok("wrote it"))
        }
    }

    /// Answers every card the same way and remembers what it was shown.
    struct Cards {
        answer: Decision,
        mode: &'static str,
        shown: std::sync::Mutex<Vec<String>>,
    }
    #[async_trait]
    impl Approver for Cards {
        async fn approve(&self, req: &ApprovalRequest) -> Decision {
            self.shown.lock().unwrap().push(req.summary.clone());
            self.answer
        }
        fn mode(&self) -> &'static str {
            self.mode
        }
    }

    async fn run_with(
        answer: Decision,
        mode: &'static str,
        approvals: &str,
    ) -> (String, Vec<String>) {
        let cards = Arc::new(Cards {
            answer,
            mode,
            shown: std::sync::Mutex::new(Vec::new()),
        });
        let mut agent = test_agent(
            Arc::new(oxio_core::testkit::StubProvider::new("echo")),
            tools::Tasks::new(),
        );
        agent.tools = vec![Arc::new(WritesSomething)];
        agent.approver = cards.clone();
        let out = agent
            .call(
                json!({"task": "build it", "approvals": approvals}),
                &Ctx::default(),
            )
            .await
            .unwrap();
        let shown = cards.shown.lock().unwrap().clone();
        (out.content, shown)
    }

    #[tokio::test]
    async fn main_picks_how_an_agent_is_approved() {
        // Unattended, the user says yes once up front: no card for the write itself.
        let (_, shown) = run_with(Decision::Once, "manual", "auto").await;
        assert_eq!(shown.len(), 1);
        assert!(shown[0].starts_with("run unattended"));

        // Unattended, the user says no: the write asks as usual, and main is told why.
        let (out, shown) = run_with(Decision::Deny, "manual", "auto").await;
        assert_eq!(shown.len(), 2);
        assert!(out.starts_with("The user did not allow an unattended run"));

        // The default asks for each change and nothing up front.
        let (_, shown) = run_with(Decision::Once, "manual", "ask").await;
        assert_eq!(shown, ["echo"]);

        // The session is already in Auto: nothing to ask.
        let (_, shown) = run_with(Decision::Once, "auto", "auto").await;
        assert!(shown.is_empty());
    }

    #[tokio::test]
    async fn a_background_agent_returns_at_once_and_reports_when_done() {
        let tasks = tools::Tasks::new();
        let (tx, mut finished) = tokio::sync::mpsc::unbounded_channel();
        tasks.on_finished(tx);
        let stub = Arc::new(oxio_core::testkit::StubProvider::new("echo"));
        let agent = test_agent(stub, tasks.clone());
        let out = agent
            .call(
                json!({"task": "look around\nmore detail", "background": true}),
                &Ctx::default(),
            )
            .await
            .unwrap();
        assert!(out.content.contains("started in the background as task 1"));
        assert!(out.content.contains("task_stop"));
        let done = tokio::time::timeout(std::time::Duration::from_secs(5), finished.recv())
            .await
            .expect("the agent finishes")
            .unwrap();
        assert_eq!(done.label, "agent_explore: look around");
        assert_eq!(done.output, "done: tool result received");
    }

    #[tokio::test]
    async fn a_stopped_background_agent_ends_without_a_notice() {
        let tasks = tools::Tasks::new();
        let (tx, mut finished) = tokio::sync::mpsc::unbounded_channel();
        tasks.on_finished(tx);
        let slow = Arc::new(oxio_core::testkit::SlowProvider {
            delay: std::time::Duration::from_secs(30),
        });
        let agent = test_agent(slow, tasks.clone());
        agent
            .call(
                json!({"task": "wrong job", "background": true}),
                &Ctx::default(),
            )
            .await
            .unwrap();
        assert!(tasks.stop(1));
        let after =
            tokio::time::timeout(std::time::Duration::from_millis(300), finished.recv()).await;
        assert!(after.is_err(), "a stopped task sends no notice");
        assert!(!tasks.stop(99));
    }

    #[tokio::test]
    async fn without_anyone_to_report_to_a_background_agent_runs_in_the_foreground() {
        let stub = Arc::new(oxio_core::testkit::StubProvider::new("echo"));
        let agent = test_agent(stub, tools::Tasks::new());
        let out = agent
            .call(json!({"task": "look", "background": true}), &Ctx::default())
            .await
            .unwrap();
        assert_eq!(out.content, "done: tool result received");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn a_before_tool_hook_blocks_with_its_own_reason() {
        let rule = "grep -q 'rm -rf' && { echo 'no recursive deletes on this machine' >&2; exit 2; } || exit 0";
        let hooks = BeforeToolHooks {
            runs: vec![rule.into()],
        };
        let check = |cmd: &str| {
            let input = json!({ "command": cmd });
            let hooks = &hooks;
            async move { safety::CallCheck::check(hooks, "bash", &input).await }
        };
        assert_eq!(
            check("rm -rf ~/work").await.as_deref(),
            Some("no recursive deletes on this machine")
        );
        assert_eq!(check("cargo build").await, None);

        let broken = BeforeToolHooks {
            runs: vec!["exit 1".into()],
        };
        let why = safety::CallCheck::check(&broken, "bash", &json!({})).await;
        assert!(
            why.unwrap().contains("exited with"),
            "a failing hook blocks"
        );
        let missing = BeforeToolHooks {
            runs: vec!["/no/such/hook-script".into()],
        };
        assert!(safety::CallCheck::check(&missing, "bash", &json!({}))
            .await
            .is_some());
    }

    #[tokio::test]
    async fn an_agent_asking_is_named_on_the_card() {
        struct Seen(std::sync::Mutex<String>);
        #[async_trait]
        impl Approver for Seen {
            async fn approve(&self, req: &ApprovalRequest) -> Decision {
                *self.0.lock().unwrap() = req.summary.clone();
                Decision::Once
            }
        }
        let seen = Arc::new(Seen(std::sync::Mutex::new(String::new())));
        let asking = AskingAs {
            agent: "explore".into(),
            inner: seen.clone(),
        };
        let req = ApprovalRequest {
            tool: "write_file".into(),
            summary: "Write hello.txt".into(),
            input: json!({}),
        };
        assert_eq!(asking.approve(&req).await, Decision::Once);
        assert_eq!(*seen.0.lock().unwrap(), "explore: Write hello.txt");
    }

    #[tokio::test]
    async fn every_front_end_gets_the_configured_approval_mode() {
        struct Asks;
        #[async_trait]
        impl Approver for Asks {
            async fn approve(&self, _req: &ApprovalRequest) -> Decision {
                Decision::Deny
            }
        }
        let req = ApprovalRequest {
            tool: "write_file".into(),
            summary: "Write hello.txt".into(),
            input: json!({}),
        };
        let mut cfg = Config::seed_local();
        for (mode, expect, reported) in [
            ("", Decision::Deny, "prompt"),
            ("prompt", Decision::Deny, "prompt"),
            ("accept", Decision::Session, "accept"),
            ("deny", Decision::Block, "deny"),
        ] {
            cfg.defaults.approval = mode.into();
            let got = approver_for(&cfg, Arc::new(Asks)).0.approve(&req).await;
            assert_eq!(got, expect, "mode {mode:?}");
            assert_eq!(approval_mode(&cfg), reported);
        }

        cfg.defaults.approval = "prompt".into();
        let (approver, auto) = approver_for(&cfg, Arc::new(Asks));
        let auto = auto.expect("prompt mode can switch");
        assert_eq!(approver.mode(), "manual");
        auto.store(true, std::sync::atomic::Ordering::SeqCst);
        assert_eq!(approver.mode(), "auto");
        assert_eq!(approver.approve(&req).await, Decision::Session);
        auto.store(false, std::sync::atomic::Ordering::SeqCst);
        assert_eq!(approver.approve(&req).await, Decision::Deny);
        cfg.defaults.approval = "deny".into();
        assert!(approver_for(&cfg, Arc::new(Asks)).1.is_none());
    }

    #[test]
    fn default_agents_are_named_read_only_specialists() {
        let roster = default_agents();
        let names: Vec<&str> = roster.iter().map(|(n, _)| n.as_str()).collect();
        assert_eq!(names, ["explore", "research", "review"]);
        for (name, cfg) in &roster {
            assert_eq!(
                cfg.tools,
                Some(vec!["read".to_string()]),
                "{name} not read-only"
            );
            assert_eq!(cfg.permission.as_deref(), Some("read_only"), "{name} perm");
            assert!(
                cfg.prompt.as_deref().unwrap_or("").len() > 100,
                "{name} prompt should carry role + fused skill"
            );
            assert!(cfg.description.is_some(), "{name} needs a description");
        }
    }

    #[test]
    fn ctx_status_formats_percent_and_k_tokens() {
        assert_eq!(ctx_status(13000, Some(32000)), "40% · 13k/32k");
        assert_eq!(ctx_status(0, Some(32000)), "0% · 0/32k");
        assert_eq!(ctx_status(500, Some(4000)), "12% · 500/4k");
        // Unknown window: no fabricated ceiling or percentage, and no divide-by-zero.
        assert_eq!(
            ctx_status(100, None),
            "100 used · window unset (/model ctx <n>)"
        );
        assert_eq!(
            ctx_status(100, Some(0)),
            "100 used · window unset (/model ctx <n>)"
        );
    }

    #[test]
    fn cost_from_config_pricing_or_none() {
        let mut p = BTreeMap::new();
        p.insert(
            "gemma".to_string(),
            RateCfg {
                input: 0.10,
                output: 0.30,
                ..Default::default()
            },
        );
        let u = |i, o| oxio_core::Usage {
            input_tokens: i,
            output_tokens: o,
            ..Default::default()
        };
        // Priced model: 1M in + 1M out at gemma rate = $0.40.
        let c = cost_usd(&u(1_000_000, 1_000_000), &p, "gemma-3-27b").expect("priced");
        assert!((c - 0.40).abs() < 1e-9, "got {c}");
        // Unpriced model → None (no fabricated figure), and empty config → None.
        assert!(cost_usd(&u(1_000_000, 0), &p, "some-unknown-model").is_none());
        assert!(cost_usd(&u(1_000_000, 0), &BTreeMap::new(), "gemma-3").is_none());
    }

    fn priced(key: &str, r: RateCfg) -> BTreeMap<String, RateCfg> {
        BTreeMap::from([(key.to_string(), r)])
    }

    #[test]
    fn cached_input_is_billed_at_the_cache_rate() {
        let p = priced(
            "ergo",
            RateCfg {
                input: 1.0,
                output: 3.0,
                cached_input: Some(0.03),
                ..Default::default()
            },
        );
        let u = oxio_core::Usage {
            input_tokens: 46_000_000,
            output_tokens: 1_000_000,
            cache_read_tokens: 45_000_000,
            ..Default::default()
        };
        let c = cost_usd(&u, &p, "ergo").unwrap();
        assert!((c - 5.35).abs() < 1e-9, "got {c}");
    }

    #[test]
    fn missing_cache_rate_bills_at_input_rate() {
        let p = priced(
            "m",
            RateCfg {
                input: 2.0,
                output: 0.0,
                ..Default::default()
            },
        );
        let u = oxio_core::Usage {
            input_tokens: 1_000_000,
            cache_read_tokens: 600_000,
            cache_write_tokens: 400_000,
            ..Default::default()
        };
        assert!((cost_usd(&u, &p, "m").unwrap() - 2.0).abs() < 1e-9);
    }

    #[test]
    fn cache_writes_have_their_own_rate() {
        let p = priced(
            "m",
            RateCfg {
                input: 3.0,
                output: 0.0,
                cached_input: Some(0.30),
                cache_write: Some(3.75),
                ..Default::default()
            },
        );
        let u = oxio_core::Usage {
            input_tokens: 3_000_000,
            cache_read_tokens: 1_000_000,
            cache_write_tokens: 1_000_000,
            ..Default::default()
        };
        assert!((cost_usd(&u, &p, "m").unwrap() - 7.05).abs() < 1e-9);
    }

    #[test]
    fn long_context_tier_applies_above_the_threshold_only() {
        let p = priced(
            "m",
            RateCfg {
                input: 10.0,
                output: 50.0,
                long_context_threshold: Some(272_000),
                long_input: Some(20.0),
                long_output: Some(75.0),
                ..Default::default()
            },
        );
        let at = |i| oxio_core::Usage {
            input_tokens: i,
            output_tokens: 1_000,
            ..Default::default()
        };
        let short = cost_usd(&at(272_000), &p, "m").unwrap();
        assert!((short - (272_000.0 * 10.0 + 1_000.0 * 50.0) / 1e6).abs() < 1e-9);
        let long = cost_usd(&at(272_001), &p, "m").unwrap();
        assert!((long - (272_001.0 * 20.0 + 1_000.0 * 75.0) / 1e6).abs() < 1e-9);
    }

    #[test]
    fn cache_larger_than_input_is_clamped() {
        let p = priced(
            "m",
            RateCfg {
                input: 1.0,
                output: 0.0,
                cached_input: Some(0.1),
                ..Default::default()
            },
        );
        let u = oxio_core::Usage {
            input_tokens: 100,
            cache_read_tokens: 500,
            ..Default::default()
        };
        let c = cost_usd(&u, &p, "m").unwrap();
        assert!(c >= 0.0 && (c - 100.0 * 0.1 / 1e6).abs() < 1e-12, "got {c}");
    }

    #[tokio::test]
    async fn ask_user_non_tty_returns_clean_result() {
        // Under `cargo test` stdin is not a terminal.
        let out = AskUser { asker: None }
            .call(json!({ "question": "which db?" }), &Ctx::default())
            .await
            .unwrap();
        assert!(
            out.is_error && out.content.contains("no interactive user"),
            "got {:?}",
            out.content
        );
    }

    #[tokio::test]
    async fn ask_user_missing_question_errors() {
        let out = AskUser { asker: None }
            .call(json!({}), &Ctx::default())
            .await
            .unwrap();
        assert!(out.is_error && out.content.contains("missing 'question'"));
    }

    struct StubVision;
    #[async_trait]
    impl Provider for StubVision {
        fn name(&self) -> &str {
            "stub-vision"
        }
        async fn complete(&self, _req: Request, _ctx: &Ctx) -> CoreResult<oxio_core::Response> {
            Ok(oxio_core::Response {
                message: Message::text(Role::Assistant, "SEEN"),
                usage: Default::default(),
                stop_reason: oxio_core::StopReason::EndTurn,
            })
        }
    }

    #[tokio::test]
    async fn view_image_validates_and_sends_to_vision_provider() {
        let vi = ViewImage {
            provider: Arc::new(StubVision),
            model: "m".into(),
        };
        assert!(
            vi.call(json!({}), &Ctx::default()).await.unwrap().is_error,
            "missing paths"
        );
        assert!(
            vi.call(json!({ "paths": [] }), &Ctx::default())
                .await
                .unwrap()
                .is_error,
            "empty paths"
        );

        let f = std::env::temp_dir().join("oxio_vi_test.png");
        std::fs::write(&f, [0u8, 1, 2, 3]).unwrap();
        let out = vi
            .call(
                json!({ "paths": [f.to_string_lossy()], "question": "what?" }),
                &Ctx::default(),
            )
            .await
            .unwrap();
        assert!(
            !out.is_error && out.content.contains("SEEN"),
            "got {:?}",
            out.content
        );
        let _ = std::fs::remove_file(&f);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn swarm_fans_out_tasks_and_aggregates() {
        let bg_tasks = tools::Tasks::new();
        let s = Swarm {
            provider: Arc::new(StubVision),
            model: "m".into(),
            tools: vec![],
            system_prompt: "sp".into(),
            max_concurrent: 2,
            tasks: bg_tasks.clone(),
        };
        assert!(
            s.call(json!({ "tasks": [] }), &Ctx::default())
                .await
                .unwrap()
                .is_error,
            "empty tasks"
        );
        // The call returns immediately with a background id - it must NOT block on
        // the agents finishing, or the whole point of detaching it is lost.
        let reply = s
            .call(json!({ "tasks": ["a", "b", "c"] }), &Ctx::default())
            .await
            .unwrap();
        assert!(!reply.is_error, "got {:?}", reply.content);
        assert!(
            reply.content.contains("background"),
            "the reply has to say this keeps running, not that it finished: {:?}",
            reply.content
        );
        let id: u64 = reply
            .content
            .split("task ")
            .nth(1)
            .and_then(|s| s.split(|c: char| !c.is_ascii_digit()).next())
            .and_then(|s| s.parse().ok())
            .expect("reply must carry a task id to poll");

        // Poll task_output the way the model would, instead of reaching into the
        // registry directly - this is the real contract an agent relies on.
        let poller = tools::TaskOutput::new(bg_tasks);
        let out = async {
            loop {
                let o = poller
                    .call(json!({ "id": id }), &Ctx::default())
                    .await
                    .unwrap();
                if !o.content.contains("still running") {
                    return o;
                }
                tokio::time::sleep(std::time::Duration::from_millis(5)).await;
            }
        }
        .await;
        assert!(!out.is_error, "got {:?}", out.content);
        for label in ["task 1", "task 2", "task 3"] {
            assert!(
                out.content.contains(label),
                "aggregated {label}; got {:?}",
                out.content
            );
        }
        assert!(out.content.contains("SEEN"), "sub-agent result present");
    }

    #[test]
    fn swarm_tells_the_model_its_real_concurrency_budget() {
        // Without this the model has no signal that requesting far more tasks than
        // the configured budget just queues them in slower sequential batches - it
        // can only find out by over-asking and getting it wrong.
        let s = Swarm {
            provider: Arc::new(StubVision),
            model: "m".into(),
            tools: vec![],
            system_prompt: "sp".into(),
            max_concurrent: 3,
            tasks: tools::Tasks::new(),
        };
        let desc = s.spec().description;
        assert!(
            desc.contains('3'),
            "description must state the real configured limit: {desc:?}"
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn bash_and_swarm_background_tasks_share_one_list() {
        // The claim worth proving: they are the SAME registry, not two that happen
        // to both exist. If a bash task and a swarm task land in one task_list call
        // with distinct, non-colliding ids, that claim is real rather than asserted.
        let shared = tools::Tasks::new();
        let bash = tools::BashTool::new(shared.clone());
        let swarm = Swarm {
            provider: Arc::new(StubVision),
            model: "m".into(),
            tools: vec![],
            system_prompt: "sp".into(),
            max_concurrent: 2,
            tasks: shared.clone(),
        };

        let bash_reply = bash
            .call(
                json!({ "command": "echo from-bash", "background": true }),
                &Ctx::default(),
            )
            .await
            .unwrap();
        assert!(!bash_reply.is_error, "got {:?}", bash_reply.content);

        let swarm_reply = swarm
            .call(json!({ "tasks": ["x"] }), &Ctx::default())
            .await
            .unwrap();
        assert!(!swarm_reply.is_error, "got {:?}", swarm_reply.content);

        let listing = tools::TaskList::new(shared)
            .call(json!({}), &Ctx::default())
            .await
            .unwrap();
        assert!(
            listing.content.contains("from-bash") || listing.content.lines().count() >= 2,
            "expected both tasks listed together: {:?}",
            listing.content
        );
        let ids: usize = listing.content.lines().count();
        assert_eq!(
            ids, 2,
            "one shared list, two distinct tasks: {:?}",
            listing.content
        );
    }
}

/// Resolve a provider's credential through the auth seam, then build the wire
/// adapter. Official vendor sign-in is delegated later; today: none / api-key.
/// Compact token count: `12k` above 1000, raw below.
fn fmt_tokens(n: usize) -> String {
    if n >= 1000 {
        format!("{}k", (n + 500) / 1000)
    } else {
        n.to_string()
    }
}

/// Context-used status: `41% · 13k/32k` when the window is known; when it is unknown we
/// show the used count and a hint to set it, never a fabricated ceiling or percentage.
fn ctx_status(used: usize, window: Option<usize>) -> String {
    match window {
        Some(w) if w > 0 => {
            let pct = used.saturating_mul(100) / w;
            format!("{pct}% · {}/{}", fmt_tokens(used), fmt_tokens(w))
        }
        _ => format!("{} used · window unset (/model ctx <n>)", fmt_tokens(used)),
    }
}

/// Whether to emit ANSI color: off when `NO_COLOR` is set or stdout is not a TTY
/// (piped/redirected). Memoized. Honors https://no-color.org.
fn color_enabled() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("NO_COLOR").is_none() && std::io::stdout().is_terminal())
}

/// The landing banner: logo + status, color-gated.
fn print_banner(provider: &str, model: &str, profile: &str, resumed: usize) {
    let c = color_enabled();
    let (accent, dim, rst) = if c {
        ("\x1b[38;5;39m", "\x1b[2m", "\x1b[0m")
    } else {
        ("", "", "")
    };
    let logo = [r"  ┌─┐╲ ╱│┌─┐", r"  │ │ ╳ ││ │", r"  └─┘╱ ╲│└─┘"];
    println!();
    for line in logo {
        println!("{accent}{line}{rst}");
    }
    println!();
    println!("  {dim}model{rst}  {model}");
    println!("  {dim}via{rst}    {provider}  {dim}·{rst}  profile:{profile}");
    if resumed > 0 {
        println!("  {dim}resumed{rst} {resumed} messages restored");
    }
    println!("  {dim}help{rst}   /help  /undo  /compact  /resume  /quit");
    println!();
}

/// (input, output) USD per 1M tokens for `model`, looked up from the user's
/// `[pricing.*]` config (key = a substring of the model name). Pricing is a config
/// layer, NOT hardcoded - models and prices churn, and a stale baked-in number is
/// worse than none. `None` = unpriced → we show no dollar figure, never a fabricated one.
fn model_rate<'a>(pricing: &'a BTreeMap<String, RateCfg>, model: &str) -> Option<&'a RateCfg> {
    let m = model.to_lowercase();
    pricing
        .iter()
        .find(|(k, _)| !k.is_empty() && m.contains(&k.to_lowercase()))
        .map(|(_, r)| r)
}

/// USD for one model call, or `None` if the model has no configured price. Per call
/// because a long-context tier depends on that request's own input size.
pub(crate) fn cost_usd(
    u: &oxio_core::Usage,
    pricing: &BTreeMap<String, RateCfg>,
    model: &str,
) -> Option<f64> {
    let r = model_rate(pricing, model)?;
    let long = r.long_context_threshold.is_some_and(|t| u.input_tokens > t);
    let pick = |long_rate: Option<f64>, base: f64| {
        if long {
            long_rate.unwrap_or(base)
        } else {
            base
        }
    };
    let input = pick(r.long_input, r.input);
    let output = pick(r.long_output, r.output);
    let cached = pick(r.long_cached_input, r.cached_input.unwrap_or(r.input));
    let write = pick(r.long_cache_write, r.cache_write.unwrap_or(r.input));
    let cache = (u.cache_read_tokens + u.cache_write_tokens).min(u.input_tokens);
    let read = u.cache_read_tokens.min(cache);
    let written = cache - read;
    let fresh = u.input_tokens - cache;
    Some(
        (fresh as f64 * input
            + read as f64 * cached
            + written as f64 * write
            + u.output_tokens as f64 * output)
            / 1_000_000.0,
    )
}

async fn provider_from(name: &str, pc: &ProviderCfg) -> anyhow::Result<Arc<dyn Provider>> {
    let auth: Arc<dyn Auth> = match pc.auth {
        AuthKind::None => Arc::new(NoAuth),
        AuthKind::ApiKey => {
            let key = auth::api_key_from_env(name).ok_or_else(|| {
                anyhow::anyhow!(
                    "provider '{name}' needs an API key - set env OXIO_{}_API_KEY",
                    name.to_uppercase().replace('-', "_")
                )
            })?;
            Arc::new(ApiKeyAuth::new(key))
        }
        AuthKind::Oauth => anyhow::bail!(
            "provider '{name}': OAuth sign-in not wired yet - use auth = \"api_key\" or \"none\" for now"
        ),
    };
    let bearer = auth.bearer().await?;

    match pc.wire_api {
        WireApi::ChatCompletions => Ok(Arc::new(
            ChatCompletionsAdapter::new(
                name,
                pc.base_url.clone().unwrap_or_default(),
                pc.model.clone().unwrap_or_default(),
                bearer,
            )
            .with_sampling(Sampling {
                temperature: pc.temperature,
                top_p: pc.top_p,
                max_tokens: pc.max_tokens,
                reasoning_effort: pc.reasoning_effort.clone(),
            }),
        )),
        WireApi::Responses => Ok(Arc::new(
            ResponsesAdapter::new(
                name,
                pc.base_url.clone().unwrap_or_default(),
                pc.model.clone().unwrap_or_default(),
                bearer,
            )
            .with_sampling(Sampling {
                temperature: pc.temperature,
                top_p: pc.top_p,
                max_tokens: pc.max_tokens,
                reasoning_effort: pc.reasoning_effort.clone(),
            }),
        )),
        WireApi::Anthropic => Ok(Arc::new(
            AnthropicAdapter::new(
                name,
                pc.base_url.clone().unwrap_or_default(),
                pc.model.clone().unwrap_or_default(),
                bearer,
            )
            .with_sampling(Sampling {
                temperature: pc.temperature,
                top_p: pc.top_p,
                max_tokens: pc.max_tokens,
                reasoning_effort: pc.reasoning_effort.clone(),
            }),
        )),
    }
}

/// Prices each model call as its `Done` passes through.
struct MeterSink<'a, S: StreamSink> {
    inner: &'a S,
    pricing: &'a BTreeMap<String, RateCfg>,
    model: &'a str,
    cost: std::sync::Mutex<Option<f64>>,
}

#[async_trait]
impl<S: StreamSink> StreamSink for MeterSink<'_, S> {
    async fn send(&self, ev: StreamEvent) {
        if let StreamEvent::Done { usage, .. } = &ev {
            if let Some(c) = cost_usd(usage, self.pricing, self.model) {
                let mut total = self.cost.lock().unwrap();
                *total = Some(total.unwrap_or(0.0) + c);
            }
        }
        self.inner.send(ev).await;
    }
}

/// Streams events to stdout: thinking dimmed, answer normal.
pub struct StdoutSink;

#[async_trait]
impl StreamSink for StdoutSink {
    async fn send(&self, ev: StreamEvent) {
        let c = color_enabled();
        match ev {
            StreamEvent::ThinkingDelta(t) => {
                if c {
                    print!("\x1b[2m{t}\x1b[0m");
                } else {
                    print!("{t}");
                }
                let _ = std::io::stdout().flush();
            }
            StreamEvent::TextDelta(t) => {
                print!("{t}");
                let _ = std::io::stdout().flush();
            }
            // Out-of-band runtime notices (tool dispatch, compaction, fallback) so
            // the terminal never sits dead while work happens. Styled by level.
            StreamEvent::Notice { level, text } => {
                match (c, level) {
                    (true, NoticeLevel::Warn) => println!("\x1b[33m{text}\x1b[0m"),
                    (true, _) => println!("\x1b[2m{text}\x1b[0m"),
                    (false, _) => println!("{text}"),
                }
                let _ = std::io::stdout().flush();
            }
            _ => {}
        }
    }
}

/// One-shot: run a single prompt and stream the answer to stdout.
/// Run one turn inside an EXISTING session and append it to that session's
/// transcript, so the CLI and a companion app read one conversation rather than
/// two copies. `approver` is the caller's policy: a remote client supplies one
/// that routes the prompt to the device, not to this terminal's stdin.
pub async fn run_turn_in_session(
    cfg: &Config,
    session_path: &std::path::Path,
    approver: Arc<dyn Approver>,
    sink: &dyn StreamSink,
    prompt: &str,
) -> anyhow::Result<String> {
    let (kernel, store, _compactor, _snapshots, _ctl) =
        build_kernel(cfg, approver_for(cfg, approver).0, None, None).await?;
    // Load the prior turns so the model has the conversation, then point the
    // store at the same file so the new turns land in it.
    store.continue_from(session_path);
    store.set_transcript(session_path.to_path_buf());
    let ctx = Ctx::default();
    // The caller's sink receives every event, so a remote client sees tool
    // dispatches as they happen rather than only the final text.
    let outcome = kernel.run_turn(prompt, &ctx, sink).await?;
    Ok(outcome.text)
}

pub async fn run_once(
    cfg: &Config,
    prompt: &str,
    continue_session: bool,
    resume: Option<String>,
) -> anyhow::Result<()> {
    if resume.as_deref() == Some("") {
        anyhow::bail!(
            "with a prompt, --resume needs a session id: oxio --resume <id> \"...\". \
--continue picks up the latest session"
        );
    }
    let (kernel, session, _compactor, _snapshots, _ctl) = build_kernel(
        cfg,
        approver_for(cfg, Arc::new(StdinApprover)).0,
        None,
        None,
    )
    .await?;
    apply_resume(&session, continue_session, &resume).map_err(|e| anyhow::anyhow!(e))?;
    let ctx = Ctx::default();
    kernel.run_turn(prompt, &ctx, &StdoutSink).await?;
    println!();
    Ok(())
}

/// Read one trimmed line from stdin (onboarding is pre-TUI, line-based). Empty on error.
fn prompt_line(label: &str) -> String {
    print!("{label}");
    let _ = std::io::stdout().flush();
    let mut line = String::new();
    if std::io::stdin().read_line(&mut line).is_err() {
        return String::new();
    }
    line.trim().to_string()
}

/// Sanitize an endpoint label into a config key (lowercase, no spaces/dots).
fn provider_key(label: &str) -> String {
    label.to_lowercase().replace([' ', '.'], "-")
}

/// A local OpenAI-compatible provider (discovered or custom) - auth=none.
fn local_provider(base_url: String, model: Option<String>) -> ProviderCfg {
    ProviderCfg {
        wire_api: WireApi::ChatCompletions,
        base_url: Some(base_url),
        model,
        auth: AuthKind::None,
        temperature: None,
        top_p: None,
        max_tokens: None,
        reasoning_effort: None,
        context_window: None,
        vision: None,
    }
}

/// Known cloud vendors: (key, label, base_url, wire_api). API-key auth is the ready
/// path; per-vendor OAuth is the staged `auth` work (only MCP-server OAuth exists today).
pub(crate) fn cloud_vendors() -> Vec<(&'static str, &'static str, &'static str, WireApi)> {
    vec![
        (
            "openai",
            "OpenAI",
            "https://api.openai.com/v1",
            WireApi::ChatCompletions,
        ),
        (
            "anthropic",
            "Anthropic",
            "https://api.anthropic.com",
            WireApi::Anthropic,
        ),
        (
            "gemini",
            "Gemini",
            "https://generativelanguage.googleapis.com/v1beta/openai",
            WireApi::ChatCompletions,
        ),
        (
            "grok",
            "Grok (xAI)",
            "https://api.x.ai/v1",
            WireApi::ChatCompletions,
        ),
    ]
}

/// A raw-mode, arrow-key SCROLLING single-select picker. Shows a fixed window of `window`
/// rows; the highlighted row is always kept on screen, so a long list (20 Ollama models +
/// 10 on another box) never floods the terminal - the cursor scrolls the window and a
/// "N more ↓" marker shows there's more. Returns the chosen index, or `None` on Esc/q/Ctrl-C.
/// Used by first-run onboarding (pre-TUI); `/model` uses the TUI's own picker in-session.
fn pick_scroll(prompt: &str, rows: &[String], window: usize) -> Option<usize> {
    use crossterm::{
        cursor,
        event::{self, Event, KeyCode, KeyModifiers},
        execute,
        style::{Attribute, Print, SetAttribute},
        terminal::{self, Clear, ClearType},
    };
    if rows.is_empty() {
        return None;
    }
    let win = window.clamp(1, rows.len());
    let region = win + 1; // list rows + one status line
    let mut sel = 0usize;
    let mut off = 0usize; // index of the first visible row

    let mut out = std::io::stdout();
    if terminal::enable_raw_mode().is_err() {
        return None;
    }
    let _ = execute!(out, cursor::Hide);
    let _ = execute!(out, Print(format!("{prompt}\r\n")));
    for _ in 0..region {
        let _ = execute!(out, Print("\r\n")); // reserve the region so MoveUp lands correctly
    }

    let result = loop {
        if sel < off {
            off = sel;
        }
        if sel >= off + win {
            off = sel + 1 - win;
        }
        let _ = execute!(out, cursor::MoveToColumn(0), cursor::MoveUp(region as u16));
        for i in 0..win {
            let _ = execute!(out, Clear(ClearType::CurrentLine));
            let idx = off + i;
            if idx < rows.len() {
                let marker = if idx == sel { "▸ " } else { "  " };
                if idx == sel {
                    let _ = execute!(out, SetAttribute(Attribute::Reverse));
                }
                let _ = execute!(out, Print(format!("{marker}{}", rows[idx])));
                if idx == sel {
                    let _ = execute!(out, SetAttribute(Attribute::Reset));
                }
            }
            let _ = execute!(out, Print("\r\n"));
        }
        let _ = execute!(out, Clear(ClearType::CurrentLine));
        let up = if off > 0 { " · ↑ more" } else { "" };
        let down = if off + win < rows.len() {
            format!(" · {} more ↓", rows.len() - (off + win))
        } else {
            String::new()
        };
        let _ = execute!(
            out,
            Print(format!(
                "  ↑/↓ move · enter select · esc skip{up}{down}\r\n"
            ))
        );
        let _ = std::io::Write::flush(&mut out);

        match event::read() {
            Ok(Event::Key(k)) => match k.code {
                KeyCode::Up => sel = sel.saturating_sub(1),
                KeyCode::Down if sel + 1 < rows.len() => sel += 1,
                KeyCode::Enter => break Some(sel),
                KeyCode::Esc | KeyCode::Char('q') => break None,
                KeyCode::Char('c') if k.modifiers.contains(KeyModifiers::CONTROL) => break None,
                _ => {}
            },
            Ok(_) => {}
            Err(_) => break None,
        }
    };

    let _ = execute!(out, cursor::Show);
    let _ = terminal::disable_raw_mode();
    let _ = execute!(out, Print("\r\n"));
    result
}

/// One selectable onboarding row: either a concrete (endpoint, model) to connect, or one
/// of the tail actions (add custom / add cloud / skip).
enum OnboardPick {
    /// A scanned model on a scanned endpoint - connect straight to it.
    Model {
        label: String,
        base_url: String,
        model: String,
    },
    AddCustom,
    AddCloud,
    Skip,
}

/// First-run onboarding. Scans the famous local servers and lists EVERY model each one
/// serves (an endpoint like Ollama has no "active" model - it hot-loads per request - so we
/// never guess one; the user arrow-picks). Always appends the real mechanisms - add a custom
/// endpoint (any URL) or a cloud vendor - so it never dead-ends, whether 0, 1, or 30 models
/// are found. Registration stays open forever via `/model`; this is just the first touch.
pub async fn onboard() -> anyhow::Result<Option<Config>> {
    if !std::io::stdin().is_terminal() {
        return Ok(None);
    }
    println!("\n  welcome to oxio. let's get you connected.\n");
    print!("scanning local servers (Ollama, LM Studio, llama.cpp, vLLM, Jan, text-gen-webui)… ");
    let _ = std::io::stdout().flush();
    let found = providers::scan_local().await;
    let total: usize = found.iter().map(|e| e.models.len()).sum();
    println!(
        "{}",
        if total == 0 {
            "none found.".to_string()
        } else {
            format!("found {total} model(s):")
        }
    );

    // Flatten every (endpoint, model) into a selectable row, then the tail actions.
    let mut picks: Vec<OnboardPick> = Vec::new();
    let mut rows: Vec<String> = Vec::new();
    for e in &found {
        for m in &e.models {
            rows.push(format!("{:<14} {}", e.label, m));
            picks.push(OnboardPick::Model {
                label: e.label.clone(),
                base_url: e.base_url.clone(),
                model: m.clone(),
            });
        }
    }
    rows.push("+ add a custom endpoint   (any URL - custom port or remote box)".to_string());
    picks.push(OnboardPick::AddCustom);
    rows.push("+ add a cloud provider    (OpenAI / Anthropic / Gemini / Grok)".to_string());
    picks.push(OnboardPick::AddCloud);
    rows.push("skip for now".to_string());
    picks.push(OnboardPick::Skip);

    let chosen = match pick_scroll("connect to:", &rows, 8) {
        Some(i) => &picks[i],
        None => {
            println!(
                "skipped - add anytime with `/model add <name> <url>` or `oxio provider add`."
            );
            return Ok(None);
        }
    };

    match chosen {
        OnboardPick::Skip => {
            println!(
                "skipped - add anytime with `/model add <name> <url>` or `oxio provider add`."
            );
            Ok(None)
        }
        OnboardPick::AddCustom => onboard_custom().await,
        OnboardPick::AddCloud => onboard_cloud(),
        OnboardPick::Model {
            label,
            base_url,
            model,
        } => {
            let name = provider_key(label);
            // Load the existing config and ADD to it - onboarding never wipes prior setup
            // (mcp, agents, profiles). A true first run has no file and this yields a default.
            let mut cfg = config::load().unwrap_or_default();
            cfg.providers.insert(
                name.clone(),
                local_provider(base_url.clone(), Some(model.clone())),
            );
            cfg.defaults.primary = name.clone();
            offer_mcp_setup(&mut cfg);
            config::save(&cfg)?;
            println!("\nusing '{name}' · {model}. saved. entering oxio…\n");
            Ok(Some(cfg))
        }
    }
}

/// After a model is configured in onboarding, offer to add ONE MCP server. Optional -
/// "no" (default) goes straight to the CLI. Adds to `cfg.mcp`; it connects when oxio starts.
/// More servers are added later with `/mcp add`.
fn offer_mcp_setup(cfg: &mut Config) {
    let ans = prompt_line("\n  connect an MCP server now? [y/N]: ");
    if !matches!(ans.trim().to_lowercase().as_str(), "y" | "yes") {
        return;
    }
    let name = prompt_line("  mcp name (e.g. filesystem): ");
    if name.is_empty() {
        println!("  skipped.");
        return;
    }
    let spec = prompt_line("  url (http…/mcp) OR command (e.g. npx -y @modelcontextprotocol/server-filesystem /path): ");
    if spec.is_empty() {
        println!("  skipped.");
        return;
    }
    let entry = if spec.starts_with("http://") || spec.starts_with("https://") {
        config::McpServerCfg {
            url: Some(spec),
            ..Default::default()
        }
    } else {
        let mut toks = spec.split_whitespace();
        let command = toks.next().unwrap_or_default().to_string();
        let args: Vec<String> = toks.map(|s| s.to_string()).collect();
        config::McpServerCfg {
            command: Some(command),
            args,
            ..Default::default()
        }
    };
    cfg.mcp.insert(name.clone(), entry);
    println!("  added mcp '{name}' - it connects when oxio starts. Add more later with /mcp add.");
}

/// Onboarding branch: add a user-defined endpoint (any OpenAI-compatible URL). The
/// code-free mechanism for custom-port local servers and remote boxes. After the URL, it
/// PROBES the endpoint's `/v1/models` and lets the user arrow-pick a model - no typing a
/// model id from memory. An unreachable endpoint is NOT a failure (the "set up the CLI now,
/// the server later" case): the endpoint is saved with no model pinned, to be chosen via
/// `/model` once the server is up.
async fn onboard_custom() -> anyhow::Result<Option<Config>> {
    let name = prompt_line("  name (e.g. my-local-llm): ");
    if name.is_empty() {
        println!("no name - skipped.");
        return Ok(None);
    }
    let url = prompt_line("  base URL (e.g. http://localhost:9000/v1): ");
    if url.is_empty() {
        println!("no URL - skipped.");
        return Ok(None);
    }
    print!("  probing {url} … ");
    let _ = std::io::stdout().flush();
    let models = served_models(&url).await;
    let model = if models.is_empty() {
        println!("unreachable (or serves no models).");
        println!("  endpoint saved with no model - pick one with /model once the server is up.");
        None
    } else {
        println!("found {} model(s).", models.len());
        match pick_scroll("model:", &models, 8) {
            Some(i) => Some(models[i].clone()),
            None => {
                println!("  no model picked - endpoint saved; pick one later with /model.");
                None
            }
        }
    };
    // Load the existing config and ADD to it - onboarding never wipes prior setup (mcp,
    // agents, profiles). On a true first run there is no file and this yields a default.
    let mut cfg = config::load().unwrap_or_default();
    cfg.providers
        .insert(name.clone(), local_provider(url, model.clone()));
    cfg.defaults.primary = name.clone();
    offer_mcp_setup(&mut cfg);
    config::save(&cfg)?;
    match &model {
        Some(m) => println!("\nadded '{name}' · {m}. saved. entering oxio…\n"),
        None => println!("\nadded '{name}' (no model yet). saved. entering oxio…\n"),
    }
    Ok(Some(cfg))
}

/// Onboarding branch: add a cloud vendor. API-key auth (the ready path); the key is
/// written to `<config>/.env` (0600) as `OXIO_<NAME>_API_KEY`, never into config.toml
/// (secrets stay out of the config file). Per-vendor OAuth lands later per the auth plan.
fn onboard_cloud() -> anyhow::Result<Option<Config>> {
    let vendors = cloud_vendors();
    for (i, (_, label, url, _)) in vendors.iter().enumerate() {
        println!("  [{}] {label}  ({url})", i + 1);
    }
    let pick = prompt_line(&format!("  vendor [1-{}]: ", vendors.len()));
    let Some(idx) = pick
        .parse::<usize>()
        .ok()
        .filter(|n| *n >= 1 && *n <= vendors.len())
    else {
        println!("no vendor - skipped.");
        return Ok(None);
    };
    let (key_name, label, base_url, wire) = vendors[idx - 1];
    let model = prompt_line("  model (e.g. gpt-4.1 / claude-sonnet-4 / blank to set later): ");
    let api_key = prompt_line(&format!(
        "  {label} API key (blank = set env OXIO_{}_API_KEY later): ",
        key_name.to_uppercase()
    ));

    // Load the existing config and ADD to it - onboarding never wipes prior setup (mcp,
    // agents, profiles). On a true first run there is no file and this yields a default.
    let mut cfg = config::load().unwrap_or_default();
    cfg.providers.insert(
        key_name.to_string(),
        ProviderCfg {
            wire_api: wire,
            base_url: Some(base_url.to_string()),
            model: if model.is_empty() { None } else { Some(model) },
            auth: AuthKind::ApiKey,
            temperature: None,
            top_p: None,
            max_tokens: None,
            reasoning_effort: None,
            context_window: None,
            vision: None,
        },
    );
    cfg.defaults.primary = key_name.to_string();
    offer_mcp_setup(&mut cfg);
    config::save(&cfg)?;

    if !api_key.is_empty() {
        // Persist the key to <config>/.env (0600) - loaded at startup, kept out of config.toml.
        let var = format!("OXIO_{}_API_KEY", key_name.to_uppercase());
        // Apply the key to THIS process immediately - startup already ran the .env load,
        // so without this the freshly-onboarded provider would error until a restart.
        std::env::set_var(&var, &api_key);
        if let Some(dir) = config::config_path().parent() {
            let env_path = dir.join(".env");
            let mut body = std::fs::read_to_string(&env_path).unwrap_or_default();
            if !body.ends_with('\n') && !body.is_empty() {
                body.push('\n');
            }
            body.push_str(&format!("{var}={api_key}\n"));
            if std::fs::write(&env_path, body).is_ok() {
                #[cfg(unix)]
                {
                    use std::os::unix::fs::PermissionsExt;
                    let _ =
                        std::fs::set_permissions(&env_path, std::fs::Permissions::from_mode(0o600));
                }
                println!("  key saved to {} (0600).", env_path.display());
            }
        }
    } else {
        println!(
            "  set the key before chatting: export OXIO_{}_API_KEY=…",
            key_name.to_uppercase()
        );
    }
    println!("\nadded '{key_name}'. saved. entering oxio…\n");
    Ok(Some(cfg))
}

/// `--resume`: list past sessions (newest first) and let the user pick one to
/// reload. Returns the chosen transcript path, or `None` to start fresh.
fn pick_session() -> Option<PathBuf> {
    let sessions = session::list_sessions();
    if sessions.is_empty() {
        println!(
            "no past sessions found in {}",
            session::sessions_dir().display()
        );
        return None;
    }
    if !std::io::stdin().is_terminal() {
        return None;
    }
    println!("past sessions:");
    for (i, s) in sessions.iter().enumerate().take(20) {
        let id = s.meta.as_ref().map(|m| m.id.as_str()).unwrap_or("?");
        let model = s.meta.as_ref().map(|m| m.model.as_str()).unwrap_or("?");
        let preview = if s.preview.is_empty() {
            "(empty)"
        } else {
            &s.preview
        };
        println!(
            "  [{}] {} · {} msgs · {} · {}",
            i + 1,
            id,
            s.message_count,
            model,
            preview
        );
    }
    print!("resume which? [1-{}] / [q]uit: ", sessions.len().min(20));
    let _ = std::io::stdout().flush();
    let mut line = String::new();
    if std::io::stdin().read_line(&mut line).is_err() {
        return None;
    }
    let choice = line.trim();
    if choice.eq_ignore_ascii_case("q") {
        return None;
    }
    choice
        .parse::<usize>()
        .ok()
        .filter(|n| *n >= 1 && *n <= sessions.len())
        .map(|n| sessions[n - 1].path.clone())
}

/// Load a user-defined slash command: `.oxio/commands/<name>.md` (project) or
/// `<config-dir>/commands/<name>.md` (global). `$ARGUMENTS` in the file is replaced
/// with the text after the command name; the result becomes the turn's prompt.
fn load_custom_command(name: &str, full: &str) -> Option<String> {
    if name.is_empty() {
        return None;
    }
    let args = full.strip_prefix(name).map(str::trim).unwrap_or("");
    let mut candidates = vec![PathBuf::from(format!(".oxio/commands/{name}.md"))];
    if let Some(dir) = config::config_path().parent() {
        candidates.push(dir.join("commands").join(format!("{name}.md")));
    }
    for p in candidates {
        if let Ok(text) = std::fs::read_to_string(&p) {
            return Some(text.replace("$ARGUMENTS", args));
        }
    }
    None
}

/// Interactive REPL: reedline line editing + history, streaming answers, and
/// Ctrl-C cancels the in-flight turn (Ctrl-C/Ctrl-D at the prompt exits).
pub async fn repl(
    cfg: &Config,
    continue_session: bool,
    resume: Option<String>,
) -> anyhow::Result<()> {
    use reedline::{DefaultPrompt, DefaultPromptSegment, Reedline, Signal};

    let (kernel, session, compactor, snapshots, _ctl) = build_kernel(
        cfg,
        approver_for(cfg, Arc::new(StdinApprover)).0,
        None,
        None,
    )
    .await?;
    if let Err(e) = apply_resume(&session, continue_session, &resume) {
        eprintln!("{e}");
    }
    let resumed = session.len();
    let (pname, pc) = cfg.primary().ok_or_else(|| {
        anyhow::anyhow!("no primary provider configured - see `oxio config show`")
    })?;
    let active_profile = if cfg.defaults.profile.is_empty() {
        "default"
    } else {
        &cfg.defaults.profile
    };
    print_banner(
        pname,
        &pc.model.clone().unwrap_or_default(),
        active_profile,
        resumed,
    );

    let mut editor = Reedline::create();
    let prompt = DefaultPrompt::new(
        DefaultPromptSegment::Basic("oxio".to_string()),
        DefaultPromptSegment::Empty,
    );

    // Running token totals → cost. A provider with no API key is local, so its
    // dollar figure is what running locally SAVED vs a comparable hosted rate.
    let cost_model = pc.model.clone().unwrap_or_default();
    let cost_label = if pc.auth == AuthKind::None {
        "saved"
    } else {
        "cost"
    };
    let mut session_cost: Option<f64> = None;

    loop {
        match editor.read_line(&prompt) {
            Ok(Signal::Success(buffer)) => {
                let input = buffer.trim();
                if input.is_empty() {
                    continue;
                }
                // Resolve this line into the turn's prompt. Builtin slash commands
                // handle themselves (continue/break); a custom command file expands
                // into a prompt; a plain line is the prompt as typed.
                let turn_prompt: String = if let Some(cmd) = input.strip_prefix('/') {
                    match cmd.split_whitespace().next().unwrap_or("") {
                        // Manual compaction of the session history (needs async + the handles).
                        "compact" => {
                            if session.is_empty() {
                                println!("(nothing to compact)");
                            } else {
                                let n = session.len();
                                match compactor.compact_history(session.snapshot()).await {
                                    Ok(c) => {
                                        session.replace(c);
                                        println!("compacted session ({n} messages summarized)");
                                    }
                                    Err(e) => println!("[compact failed: {e}]"),
                                }
                            }
                            continue;
                        }
                        // Undo the most recent file-changing tool call.
                        "undo" => {
                            match snapshots.undo() {
                                Some(msg) => println!("{msg}"),
                                None => println!("(nothing to undo)"),
                            }
                            continue;
                        }
                        // Clear the screen AND the conversation history.
                        "clear" => {
                            session.clear();
                            print!("\x1b[2J\x1b[H");
                            println!("(session cleared)");
                            continue;
                        }
                        // Extract durable memories from this session now (tier 2).
                        "remember" => {
                            match provider_from(pname, pc).await {
                                Ok(prov) => {
                                    let model = pc.model.clone().unwrap_or_default();
                                    let n = extract_memories(
                                        prov.clone(),
                                        model.clone(),
                                        session.snapshot(),
                                    )
                                    .await;
                                    let mut msg = format!("remembered {n} durable fact(s)");
                                    if memory::load_memories().len() >= CONSOLIDATE_THRESHOLD {
                                        let (b, a) = consolidate_memories(prov, model).await;
                                        if a < b {
                                            msg.push_str(&format!("; consolidated {b}→{a}"));
                                        }
                                    }
                                    println!("{msg}");
                                }
                                Err(e) => println!("[remember failed: {e}]"),
                            }
                            continue;
                        }
                        name => {
                            // A user-defined command file expands into a prompt and
                            // runs as a turn; otherwise fall back to builtin slashes.
                            match load_custom_command(name, cmd) {
                                Some(expanded) => expanded,
                                None => {
                                    if handle_slash(cmd, cfg) {
                                        break;
                                    }
                                    continue;
                                }
                            }
                        }
                    }
                } else {
                    input.to_string()
                };
                // Ctrl-C during a turn cancels it (via the frozen core's Ctx).
                let ctx = Ctx::default();
                let token = ctx.cancel.clone();
                let canceller = tokio::spawn(async move {
                    if tokio::signal::ctrl_c().await.is_ok() {
                        token.cancel();
                    }
                });
                let meter = MeterSink {
                    inner: &StdoutSink,
                    pricing: &cfg.pricing,
                    model: &cost_model,
                    cost: std::sync::Mutex::new(None),
                };
                match kernel.run_turn(&turn_prompt, &ctx, &meter).await {
                    Ok(_) => println!(),
                    Err(e) => println!("\n[{e}]"),
                }
                canceller.abort();
                if let Some(c) = meter.cost.into_inner().unwrap() {
                    session_cost = Some(session_cost.unwrap_or(0.0) + c);
                }
                // Live status: window fill, plus running cost when the model is priced
                // in config (unpriced → tokens only, never a fabricated dollar figure).
                let used = context::estimate_tokens(&session.snapshot());
                let ctx_line = ctx_status(used, compactor.context_window());
                let full = match session_cost {
                    Some(usd) => format!("ctx {ctx_line} · {cost_label} ${usd:.4}"),
                    None => format!("ctx {ctx_line}"),
                };
                if color_enabled() {
                    println!("\x1b[2m{full}\x1b[0m");
                } else {
                    println!("{full}");
                }
            }
            Ok(Signal::CtrlC) | Ok(Signal::CtrlD) => {
                println!("bye");
                break;
            }
            Err(e) => {
                eprintln!("input error: {e}");
                break;
            }
        }
    }
    // Auto-memory (off by default): extract durable facts from the session on exit.
    if cfg.defaults.auto_memory && !session.is_empty() {
        if let Ok(prov) = provider_from(pname, pc).await {
            let model = pc.model.clone().unwrap_or_default();
            let n = extract_memories(prov.clone(), model.clone(), session.snapshot()).await;
            if n > 0 {
                println!("[auto-memory: remembered {n} fact(s)]");
            }
            if memory::load_memories().len() >= CONSOLIDATE_THRESHOLD {
                let (b, a) = consolidate_memories(prov, model).await;
                if a < b {
                    println!("[auto-memory: consolidated {b}→{a}]");
                }
            }
        }
    }
    Ok(())
}

/// Handle a `/command`. Returns true to quit. Commands whose backing module is
/// not built yet say so plainly rather than pretend.
/// Names of user-defined slash commands discovered in `.oxio/commands/` and the
/// global commands dir, for `/help` discoverability.
fn list_custom_commands() -> Vec<String> {
    let mut dirs = vec![PathBuf::from(".oxio/commands")];
    if let Some(d) = config::config_path().parent() {
        dirs.push(d.join("commands"));
    }
    let mut names = Vec::new();
    for dir in dirs {
        if let Ok(rd) = std::fs::read_dir(&dir) {
            for e in rd.flatten() {
                let p = e.path();
                if p.extension().is_some_and(|x| x == "md") {
                    if let Some(n) = p.file_stem().and_then(|s| s.to_str()).map(String::from) {
                        if !names.contains(&n) {
                            names.push(n);
                        }
                    }
                }
            }
        }
    }
    names.sort();
    names
}

fn handle_slash(cmd: &str, cfg: &Config) -> bool {
    let mut parts = cmd.split_whitespace();
    match parts.next().unwrap_or("") {
        "quit" | "q" | "exit" => return true,
        "help" | "h" => {
            println!(
                "commands: /help  /quit  /clear  /compact  /remember  /undo  /model  /provider"
            );
            println!("  /compact summarize session · /remember extract memory · /undo revert last file edit · /clear reset");
            let custom = list_custom_commands();
            if !custom.is_empty() {
                let list: Vec<String> = custom.iter().map(|n| format!("/{n}")).collect();
                println!("custom (from .oxio/commands): {}", list.join("  "));
            }
        }
        "clear" => print!("\x1b[2J\x1b[H"),
        "model" => {
            if let Some((n, p)) = cfg.primary() {
                println!(
                    "model: {} (provider {n})",
                    p.model.clone().unwrap_or_default()
                );
            }
        }
        "provider" => {
            println!("primary: {}", cfg.defaults.primary);
            for name in cfg.providers.keys() {
                println!("  - {name}");
            }
        }
        other @ ("login" | "logout" | "compact" | "tools" | "profile") => {
            println!("/{other}: lands with a later step");
        }
        other => println!("unknown command: /{other} (try /help)"),
    }
    false
}

#[cfg(test)]
#[cfg(all(test, feature = "mcp"))]
mod mcp_watch_tests {
    use super::{McpConfigWatch, McpFingerprints};

    fn fp(pairs: &[(&str, &str)]) -> McpFingerprints {
        pairs
            .iter()
            .map(|(n, v)| (n.to_string(), v.to_string()))
            .collect()
    }

    #[test]
    fn diff_connects_new_and_changed_and_drops_removed() {
        let old = fp(&[("keep", "a"), ("change", "b"), ("gone", "c")]);
        let new = fp(&[
            ("keep", "a"),
            ("change", "B"),
            ("added", "d"),
            ("viacmd", "e"),
        ]);
        let (mut connect, drop) = McpConfigWatch::diff(&old, &new, &|n: &str| n == "viacmd");
        connect.sort();
        assert_eq!(connect, ["added", "change"]);
        assert_eq!(drop, ["gone"]);
    }
}

#[cfg(test)]
mod skill_tests {
    use super::{discover_agents_in, discover_skills_in, parse_frontmatter};

    #[test]
    fn agent_skill_binding_appends_known_skips_unknown() {
        use super::bind_agent_skills;
        let mut skills = std::collections::BTreeMap::new();
        skills.insert(
            "mobile".to_string(),
            config::SkillCfg {
                description: None,
                instructions: "USE SWIFTUI".to_string(),
            },
        );
        let out = bind_agent_skills(
            "BASE PROMPT".to_string(),
            &["mobile".to_string(), "ghost".to_string()],
            &skills,
            "builder",
        );
        assert!(out.starts_with("BASE PROMPT"), "base prompt preserved");
        assert!(
            out.contains("# Skill: mobile\nUSE SWIFTUI"),
            "known skill appended"
        );
        assert!(
            !out.contains("ghost"),
            "unknown skill skipped, not injected"
        );
    }

    #[test]
    fn frontmatter_splits_meta_and_body() {
        let (fm, body) = parse_frontmatter("---\nname: x\ndescription: does y\n---\nBODY HERE");
        assert_eq!(fm.get("name").unwrap(), "x");
        assert_eq!(fm.get("description").unwrap(), "does y");
        assert_eq!(body, "BODY HERE");
    }

    #[test]
    fn no_frontmatter_is_all_body() {
        let (fm, body) = parse_frontmatter("just instructions");
        assert!(fm.is_empty());
        assert_eq!(body, "just instructions");
    }

    #[test]
    fn discovers_skill_md_with_bundled_file_note() {
        let tmp = std::env::temp_dir().join(format!("oxio-skilltest-{}", std::process::id()));
        let sdir = tmp.join("greet");
        std::fs::create_dir_all(&sdir).unwrap();
        std::fs::write(
            sdir.join("SKILL.md"),
            "---\nname: greet\ndescription: say hi\n---\nSay hello.",
        )
        .unwrap();
        std::fs::write(sdir.join("template.txt"), "hi").unwrap();
        let found = discover_skills_in(std::slice::from_ref(&tmp));
        let s = found.get("greet").expect("greet skill discovered");
        assert_eq!(s.description.as_deref(), Some("say hi"));
        assert!(s.instructions.contains("Say hello."));
        assert!(
            s.instructions.contains("template.txt"),
            "bundled file noted"
        );
        std::fs::remove_dir_all(&tmp).ok();
    }

    #[test]
    fn discovers_agent_md_and_maps_foreign_tool_names() {
        let tmp = std::env::temp_dir().join(format!("oxio-agenttest-{}", std::process::id()));
        std::fs::create_dir_all(&tmp).unwrap();
        std::fs::write(
            tmp.join("builder.md"),
            "---\nname: builder\ndescription: \"writes code\"\ntools: Read, Edit, Bash, NotebookEdit, git\nskills: [software, devops]\n---\nBuild things.",
        )
        .unwrap();
        std::fs::write(tmp.join("bare.md"), "Just a prompt.").unwrap();
        std::fs::write(tmp.join("notes.txt"), "ignored").unwrap();

        let found = discover_agents_in(std::slice::from_ref(&tmp));
        std::fs::remove_dir_all(&tmp).ok();

        assert_eq!(found.len(), 2);
        let b = &found["builder"];
        assert_eq!(b.description.as_deref(), Some("writes code"));
        assert_eq!(
            b.tools.as_deref().unwrap(),
            ["read_file", "read_many_files", "apply_patch", "bash", "git"]
        );
        assert_eq!(b.skills.as_deref().unwrap(), ["software", "devops"]);
        assert_eq!(b.prompt.as_deref(), Some("Build things."));
        let bare = &found["bare"];
        assert!(bare.tools.is_none());
        assert_eq!(bare.prompt.as_deref(), Some("Just a prompt."));
    }

    #[test]
    fn first_agent_dir_wins_on_a_name_clash() {
        let base = std::env::temp_dir().join(format!("oxio-agentprec-{}", std::process::id()));
        let (a, b) = (base.join("a"), base.join("b"));
        for (d, body) in [(&a, "from a"), (&b, "from b")] {
            std::fs::create_dir_all(d).unwrap();
            std::fs::write(d.join("x.md"), body).unwrap();
        }
        let found = discover_agents_in(&[a, b]);
        std::fs::remove_dir_all(&base).ok();
        assert_eq!(found["x"].prompt.as_deref(), Some("from a"));
    }
}

/// The API key of the configured provider serving `base_url`, for the requests a cloud
/// vendor answers only with it (its model list).
pub(crate) fn key_for_endpoint(base_url: &str) -> Option<String> {
    let cfg = config::load().ok()?;
    let want = base_url.trim_end_matches('/');
    cfg.providers
        .iter()
        .find(|(_, pc)| {
            pc.auth == AuthKind::ApiKey
                && pc.base_url.as_deref().map(|u| u.trim_end_matches('/')) == Some(want)
        })
        .and_then(|(name, _)| auth::api_key_from_env(name))
}

/// The models `base_url` serves, asked with its provider's key when it has one.
pub(crate) async fn served_models(base_url: &str) -> Vec<String> {
    let key = key_for_endpoint(base_url);
    providers::list_models(base_url, key.as_deref()).await
}
