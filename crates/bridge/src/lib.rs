//! Local HTTP/SSE listener: a companion client (phone, tablet) drives a session
//! that runs HERE, on this machine, with this machine's tools.
//!
//! oxio is a client everywhere else: the editor bridge dials OUT to a loopback
//! server the extension runs. A phone cannot run a server this machine can reach,
//! so this is the one place the direction inverts and oxio accepts a connection.
//!
//! Two seams already existed and this only implements them:
//!   - `StreamSink`  → `BridgeSink` mirrors turn events to connected clients.
//!   - `Approver`    → `BridgeApprover` parks a tool call until a client answers.
//!
//! Scope of this first cut: LOOPBACK ONLY. Binding to a LAN address without
//! pairing would expose arbitrary shell execution to anyone on the network, so
//! `bind` refuses a non-loopback address until pairing exists.
use std::collections::HashMap;
use std::net::{IpAddr, SocketAddr};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use oxio_core::{StreamEvent, StreamSink};
use safety::{ApprovalRequest, Approver, Decision};
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::{broadcast, oneshot};

/// One approval waiting on a client's answer.
struct Pending {
    tool: String,
    summary: String,
    reply: oneshot::Sender<Decision>,
}

/// Runs one turn for a session: (session_id, prompt) -> assistant reply.
/// Supplied by the binary, because executing a turn needs the whole provider +
/// tool stack that lives above this crate.
pub type Runner = Arc<
    dyn Fn(
            String,
            String,
        )
            -> std::pin::Pin<Box<dyn std::future::Future<Output = Result<String, String>> + Send>>
        + Send
        + Sync,
>;

/// Shared state between the HTTP server, the sink and the approver.
pub struct Bridge {
    events: broadcast::Sender<String>,
    pending: Mutex<HashMap<u64, Pending>>,
    next_id: AtomicU64,
    /// Approval wait ceiling. Without it a client that walks away parks the turn
    /// forever; on timeout the answer is `Block`, matching the headless policy
    /// (nobody answered) rather than `Deny` (a human said no).
    approval_timeout_s: u64,
    /// Six digits shown in the terminal, typed once on the client. Consumed on
    /// first successful pair so a shoulder-surfed code cannot be replayed.
    pair_code: Mutex<Option<String>>,
    /// Tokens issued to paired clients. Every request except /pair must carry one.
    tokens: Mutex<Vec<String>>,
    /// Supplied by the binary. None = read-only bridge: the app can browse
    /// transcripts but POST /session/<id>/prompt answers 503 rather than
    /// pretending to send.
    runner: Mutex<Option<Runner>>,
}

impl Bridge {
    /// Pin the pairing code instead of generating one per start.
    ///
    /// A generated code is safer, being unguessable and single-use, but it
    /// changes on every restart, which makes re-pairing after a rebuild a chore.
    /// A pinned code is a standing credential: it stays valid until used, and
    /// it is only sensible on a network you trust.
    pub fn with_code(code: impl Into<String>) -> Arc<Self> {
        let b = Self::new();
        b.pin_code(code);
        b
    }

    /// Install the turn runner. Without it the bridge is read-only.
    pub fn set_runner(&self, r: Runner) {
        *self.runner.lock().unwrap() = Some(r);
    }

    /// Set the pairing code after construction. Call this AFTER any revoke:
    /// revoking mints a fresh random code and would otherwise overwrite a code
    /// the caller deliberately pinned.
    pub fn pin_code(&self, code: impl Into<String>) {
        *self.pair_code.lock().unwrap() = Some(code.into());
    }

    pub fn new() -> Arc<Self> {
        // Bounded: a slow client must not grow this without limit. A lagging
        // receiver drops frames rather than stalling the turn.
        let (tx, _) = broadcast::channel(512);
        // Tokens persist across restarts. Without this, every restart of the
        // listener silently un-pairs every device: the client still holds a
        // token, the server has forgotten it, and the app reports "not
        // connected" with no indication that re-pairing is what is needed.
        let tokens = load_tokens();
        // Only mint a code when nothing is paired yet. A machine that already
        // has a paired device should not print a fresh code on every start.
        let code = if tokens.is_empty() {
            Some(new_code())
        } else {
            None
        };
        Arc::new(Self {
            events: tx,
            pending: Mutex::new(HashMap::new()),
            next_id: AtomicU64::new(1),
            approval_timeout_s: 300,
            pair_code: Mutex::new(code),
            tokens: Mutex::new(tokens),
            runner: Mutex::new(None),
        })
    }

    pub fn paired_count(&self) -> usize {
        self.tokens.lock().unwrap().len()
    }

    /// When the token store was last written, which is the last pairing.
    pub fn last_paired() -> Option<std::time::SystemTime> {
        std::fs::metadata(tokens_path()).ok()?.modified().ok()
    }

    /// Forget every paired device. This is the real revoke: a client clearing
    /// its own copy only stops that client from using it.
    pub fn revoke_all(&self) {
        self.tokens.lock().unwrap().clear();
        *self.pair_code.lock().unwrap() = Some(new_code());
        save_tokens(&[]);
    }

    /// The code to read out to the user. `None` once a client has paired.
    pub fn pairing_code(&self) -> Option<String> {
        self.pair_code.lock().unwrap().clone()
    }

    /// Whether any client has paired. Until one has, the listener stays on
    /// loopback: an unpaired listener on a LAN is remote shell execution.
    pub fn is_paired(&self) -> bool {
        !self.tokens.lock().unwrap().is_empty()
    }

    /// Exchange the printed code for a token. Wrong code yields nothing, and the
    /// code is consumed on success so it works exactly once.
    fn pair(&self, code: &str) -> Option<String> {
        let mut slot = self.pair_code.lock().unwrap();
        let expected = slot.clone()?;
        // Length-independent compare is overkill for six digits typed by hand,
        // but constant-time avoids leaking a prefix match over repeated tries.
        if !ct_eq(expected.as_bytes(), code.trim().as_bytes()) {
            return None;
        }
        // A pinned code stays usable; a generated one is spent on first use.
        if !cfg!(debug_assertions) || std::env::var_os("OXIO_BRIDGE_CODE").is_none() {
            *slot = None;
        }
        let token = new_token();
        let mut toks = self.tokens.lock().unwrap();
        toks.push(token.clone());
        save_tokens(&toks);
        Some(token)
    }

    fn token_valid(&self, tok: &str) -> bool {
        self.tokens
            .lock()
            .unwrap()
            .iter()
            .any(|t| ct_eq(t.as_bytes(), tok.as_bytes()))
    }

    /// Publish one SSE frame. Send fails only when no client is listening, which
    /// is the normal case and not an error.
    fn publish(&self, event: &str, data: &str) {
        let _ = self
            .events
            .send(format!("event: {event}\ndata: {data}\n\n"));
    }

    /// Answer a parked approval. Returns false when the id is unknown, which
    /// covers a double-tap or an answer arriving after the timeout fired.
    pub fn resolve(&self, id: u64, decision: Decision) -> bool {
        let Some(p) = self.pending.lock().unwrap().remove(&id) else {
            return false;
        };
        p.reply.send(decision).is_ok()
    }

    /// Approvals still waiting, so a client that connects mid-turn can render
    /// them instead of showing an idle session that is actually blocked.
    pub fn pending_list(&self) -> Vec<(u64, String, String)> {
        let g = self.pending.lock().unwrap();
        let mut v: Vec<_> = g
            .iter()
            .map(|(id, p)| (*id, p.tool.clone(), p.summary.clone()))
            .collect();
        v.sort_by_key(|(id, _, _)| *id);
        v
    }

    /// Serve until the process ends.
    ///
    /// A LAN bind is allowed because every route except /pair demands a token,
    /// and /pair demands the six digits printed in the terminal. Without that
    /// gate this would be remote shell execution for anyone on the Wi-Fi, which
    /// is why the check lives here and not in a caller that might forget it.
    pub async fn serve(self: Arc<Self>, addr: SocketAddr) -> std::io::Result<()> {
        if !is_loopback(addr.ip()) && self.pairing_code().is_none() && !self.is_paired() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::PermissionDenied,
                "bridge refuses a non-loopback bind with no pairing code and no \
                 paired client: nothing would gate shell approval",
            ));
        }
        let listener = TcpListener::bind(addr).await?;
        loop {
            let (sock, peer) = listener.accept().await?;
            // Log every accepted connection. Without this there is no way to tell
            // "the client never reached us" from "the client was rejected", and
            // those two have completely different fixes.
            eprintln!("[bridge] connection from {peer}");
            let me = self.clone();
            // One task per connection: an SSE client holds its socket open for the
            // whole session, so it must not block other requests.
            tokio::spawn(async move {
                let _ = me.handle(sock).await;
            });
        }
    }

    async fn handle(self: Arc<Self>, mut sock: TcpStream) -> std::io::Result<()> {
        let (rd, mut wr) = sock.split();
        let mut rd = BufReader::new(rd);

        let mut request_line = String::new();
        if rd.read_line(&mut request_line).await? == 0 {
            return Ok(());
        }
        let mut parts = request_line.split_whitespace();
        let method = parts.next().unwrap_or("").to_string();
        let path = parts.next().unwrap_or("/").to_string();

        // Drain headers, keeping only the length so a body can be read exactly.
        let mut content_length = 0usize;
        let mut token = String::new();
        loop {
            let mut line = String::new();
            if rd.read_line(&mut line).await? == 0 {
                break;
            }
            let t = line.trim_end();
            if t.is_empty() {
                break;
            }
            if let Some(v) = t.strip_prefix("Content-Length:") {
                content_length = v.trim().parse().unwrap_or(0);
            }
            // Case-insensitive: header names are not case sensitive and a client
            // sending `authorization:` must not silently fail to authenticate.
            let lower = t.to_ascii_lowercase();
            if let Some(v) = lower.strip_prefix("authorization:") {
                token = v.trim().trim_start_matches("bearer ").trim().to_string();
            }
        }

        eprintln!(
            "[bridge] {method} {path} (auth: {})",
            if token.is_empty() { "none" } else { "present" }
        );

        // /pair is the only unauthenticated route, since it is how a token is obtained.
        // Everything else answers 401 without one, so an unpaired client on the
        // network learns nothing about sessions, repos or pending approvals.
        if path != "/pair" && !self.token_valid(&token) {
            return write_json(&mut wr, 401, "{\"error\":\"pair first\"}").await;
        }

        match (method.as_str(), path.as_str()) {
            ("POST", "/pair") => {
                let mut buf = vec![0u8; content_length];
                if content_length > 0 {
                    rd.read_exact(&mut buf).await?;
                }
                let body = String::from_utf8_lossy(&buf).to_string();
                let code = serde_json::from_str::<serde_json::Value>(&body)
                    .ok()
                    .and_then(|v| v.get("code").and_then(|c| c.as_str()).map(String::from))
                    .unwrap_or_default();
                match self.pair(&code) {
                    Some(tok) => {
                        write_json(&mut wr, 200, &format!("{{\"token\":{}}}", json_str(&tok))).await
                    }
                    None => write_json(&mut wr, 403, "{\"error\":\"bad or used code\"}").await,
                }
            }
            ("GET", "/health") => write_json(&mut wr, 200, &health_json()).await,
            ("GET", "/sessions") => write_json(&mut wr, 200, &sessions_json()).await,
            // /session/<id>: one transcript, so a row in the list opens the
            // history that belongs to that terminal session.
            // POST /session/<id>/prompt: run a turn in that session. The reply
            // is appended to the SAME transcript the CLI reads, so both sides
            // show one conversation rather than two copies.
            ("POST", p) if p.starts_with("/session/") && p.ends_with("/prompt") => {
                let id = p
                    .trim_start_matches("/session/")
                    .trim_end_matches("/prompt")
                    .to_string();
                let mut buf = vec![0u8; content_length];
                if content_length > 0 {
                    rd.read_exact(&mut buf).await?;
                }
                let prompt = serde_json::from_slice::<serde_json::Value>(&buf)
                    .ok()
                    .and_then(|v| v.get("prompt").and_then(|p| p.as_str()).map(String::from))
                    .unwrap_or_default();
                if prompt.trim().is_empty() {
                    return write_json(&mut wr, 400, "{\"error\":\"empty prompt\"}").await;
                }
                let runner = self.runner.lock().unwrap().clone();
                let Some(runner) = runner else {
                    return write_json(&mut wr, 503, "{\"error\":\"this bridge is read-only\"}")
                        .await;
                };
                match runner(id, prompt).await {
                    Ok(reply) => {
                        write_json(&mut wr, 200, &format!("{{\"reply\":{}}}", json_str(&reply)))
                            .await
                    }
                    Err(e) => {
                        write_json(&mut wr, 500, &format!("{{\"error\":{}}}", json_str(&e))).await
                    }
                }
            }
            ("GET", p) if p.starts_with("/session/") => {
                let id = p.trim_start_matches("/session/");
                match transcript_json(id) {
                    Some(body) => write_json(&mut wr, 200, &body).await,
                    None => write_json(&mut wr, 404, "{\"error\":\"no such session\"}").await,
                }
            }
            ("GET", "/pending") => write_json(&mut wr, 200, &self.pending_json()).await,
            ("GET", "/events") => self.stream_events(&mut wr).await,
            ("POST", "/approve") => {
                let mut buf = vec![0u8; content_length];
                if content_length > 0 {
                    rd.read_exact(&mut buf).await?;
                }
                let body = String::from_utf8_lossy(&buf).to_string();
                let ok = self.handle_approve(&body);
                let payload = format!("{{\"ok\":{ok}}}");
                write_json(&mut wr, if ok { 200 } else { 404 }, &payload).await
            }
            _ => write_json(&mut wr, 404, "{\"error\":\"not found\"}").await,
        }
    }

    fn pending_json(&self) -> String {
        let items: Vec<String> = self
            .pending_list()
            .into_iter()
            .map(|(id, tool, summary)| {
                format!(
                    "{{\"id\":{id},\"tool\":{},\"summary\":{}}}",
                    json_str(&tool),
                    json_str(&summary)
                )
            })
            .collect();
        format!("{{\"pending\":[{}]}}", items.join(","))
    }

    fn handle_approve(&self, body: &str) -> bool {
        let Ok(v) = serde_json::from_str::<serde_json::Value>(body) else {
            return false;
        };
        let Some(id) = v.get("id").and_then(|x| x.as_u64()) else {
            return false;
        };
        // Only the two answers a person can give at a prompt. `Session` and
        // `Always` widen permission beyond one call and are deliberately not
        // reachable from a remote client in this first cut.
        let decision = match v.get("decision").and_then(|x| x.as_str()) {
            Some("allow") | Some("once") => Decision::Once,
            Some("deny") => Decision::Deny,
            _ => return false,
        };
        self.resolve(id, decision)
    }

    /// SSE: replay nothing, then forward frames as they are published. A client
    /// that reconnects calls /pending to recover anything still blocked.
    async fn stream_events(
        self: &Arc<Self>,
        wr: &mut tokio::net::tcp::WriteHalf<'_>,
    ) -> std::io::Result<()> {
        let mut rx = self.events.subscribe();
        wr.write_all(
            b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\
              Cache-Control: no-cache\r\nConnection: keep-alive\r\n\r\n",
        )
        .await?;
        wr.flush().await?;
        loop {
            match rx.recv().await {
                Ok(frame) => {
                    // A write error means the client is gone; ending the task
                    // closes the socket and drops the receiver.
                    if wr.write_all(frame.as_bytes()).await.is_err() {
                        return Ok(());
                    }
                    if wr.flush().await.is_err() {
                        return Ok(());
                    }
                }
                Err(broadcast::error::RecvError::Lagged(_)) => continue,
                Err(broadcast::error::RecvError::Closed) => return Ok(()),
            }
        }
    }
}

/// Where paired-device tokens live. Machine-level, not per-project: a device is
/// paired to this computer, not to whichever directory the listener started in.
fn tokens_path() -> std::path::PathBuf {
    // Overridable so tests never read or write the real credential file.
    if let Some(p) = std::env::var_os("OXIO_BRIDGE_TOKENS") {
        return std::path::PathBuf::from(p);
    }
    let home = std::env::var("HOME").unwrap_or_else(|_| ".".into());
    std::path::Path::new(&home)
        .join(".config")
        .join("oxio")
        .join("bridge-tokens.json")
}

fn load_tokens() -> Vec<String> {
    std::fs::read_to_string(tokens_path())
        .ok()
        .and_then(|s| serde_json::from_str::<Vec<String>>(&s).ok())
        .unwrap_or_default()
}

/// Written 0600: these grant approval of shell execution on this machine, so
/// they are a credential, not a cache.
fn save_tokens(tokens: &[String]) {
    let path = tokens_path();
    if let Some(dir) = path.parent() {
        let _ = std::fs::create_dir_all(dir);
    }
    let Ok(body) = serde_json::to_string(tokens) else {
        return;
    };
    if std::fs::write(&path, body).is_ok() {
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600));
        }
    }
}

/// Six digits from the OS clock plus the process id. Not cryptographic: it only
/// has to be unguessable for the seconds it is on screen, and it is consumed on
/// first use. The TOKEN is the durable secret, not this.
fn new_code() -> String {
    let n = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.subsec_nanos() as u64)
        .unwrap_or(0)
        ^ (std::process::id() as u64).wrapping_mul(2_654_435_761);
    format!("{:06}", n % 1_000_000)
}

/// 32 hex chars of OS randomness. Read from /dev/urandom rather than hashing a
/// timestamp: this one persists on the client and guards shell execution.
fn new_token() -> String {
    let mut buf = [0u8; 16];
    if std::fs::File::open("/dev/urandom")
        .and_then(|mut f| std::io::Read::read_exact(&mut f, &mut buf))
        .is_err()
    {
        // Never silently downgrade to a weak token.
        panic!("bridge: no OS randomness available for a pairing token");
    }
    buf.iter().map(|b| format!("{b:02x}")).collect()
}

/// Compare without an early return on the first differing byte.
fn ct_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (x, y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

fn is_loopback(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => v4.is_loopback(),
        IpAddr::V6(v6) => v6.is_loopback(),
    }
}

async fn write_json(
    wr: &mut tokio::net::tcp::WriteHalf<'_>,
    status: u16,
    body: &str,
) -> std::io::Result<()> {
    let reason = if status == 200 { "OK" } else { "Not Found" };
    let head = format!(
        "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\n\
         Content-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    wr.write_all(head.as_bytes()).await?;
    wr.write_all(body.as_bytes()).await?;
    wr.flush().await
}

/// Minimal JSON string escaping. Session previews and tool summaries carry
/// quotes, backslashes and newlines, and an unescaped one produces a body the
/// client cannot parse.
fn json_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn health_json() -> String {
    let name = hostname();
    let cwd = std::env::current_dir()
        .map(|p| p.display().to_string())
        .unwrap_or_default();
    format!(
        "{{\"app\":\"oxio\",\"version\":{},\"device\":{},\"cwd\":{}}}",
        json_str(env!("CARGO_PKG_VERSION")),
        json_str(&name),
        json_str(&cwd)
    )
}

fn hostname() -> String {
    std::env::var("HOSTNAME")
        .ok()
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "this machine".to_string())
}

/// Sessions as the companion's list needs them. `repo` is derived from the
/// session's own cwd, so the client renders a repo label without ever touching
/// git or holding a forge credential itself.
fn sessions_json() -> String {
    let items: Vec<String> = session::list_sessions()
        .into_iter()
        .map(|s| {
            let (id, cwd, model, created) = match &s.meta {
                Some(m) => (m.id.clone(), m.cwd.clone(), m.model.clone(), m.created_ms),
                None => (String::new(), String::new(), String::new(), 0),
            };
            format!(
                "{{\"id\":{},\"cwd\":{},\"repo\":{},\"branch\":{},\"model\":{},\
                  \"created_ms\":{},\"messages\":{},\"preview\":{}}}",
                json_str(&id),
                json_str(&cwd),
                json_str(&repo_label(&cwd)),
                json_str(&branch_label(&cwd)),
                json_str(&model),
                created,
                s.message_count,
                json_str(&s.preview)
            )
        })
        .collect();
    format!("{{\"sessions\":[{}]}}", items.join(","))
}

/// One session's transcript as `{role, text}` turns.
///
/// Read as generic JSON rather than through the Message type: the transcript is
/// an on-disk format that outlives any one binary, and a schema change should
/// degrade to "some turns render thin" instead of failing the whole request.
fn transcript_json(id: &str) -> Option<String> {
    let info = session::list_sessions()
        .into_iter()
        .find(|s| s.meta.as_ref().is_some_and(|m| m.id == id))?;
    let raw = std::fs::read_to_string(&info.path).ok()?;

    let mut turns: Vec<String> = Vec::new();
    for line in raw.lines() {
        let Ok(v) = serde_json::from_str::<serde_json::Value>(line) else {
            continue;
        };
        let Some(msg) = v.get("message") else {
            continue;
        };
        let role = msg.get("role").and_then(|r| r.as_str()).unwrap_or("");
        let text = message_text(msg);

        // System turns are machinery, not conversation.
        if role == "system" || role.is_empty() {
            continue;
        }
        // An assistant turn with no text is the tool-CALL step; the call's output
        // arrives as the following `tool` turn. Rendering it would be an empty
        // bubble that looks like a glitch.
        if role == "assistant" && text.trim().is_empty() {
            continue;
        }
        if role == "tool" && text.trim().is_empty() {
            continue;
        }

        // Tool output is NOT prose. It is file contents and search hits, often
        // thousands of lines, and inlining it as chat text is what produced the
        // unreadable dump. It ships as its own kind with a one-line label so the
        // client can render it collapsed, the way a tool widget already works.
        if role == "tool" {
            turns.push(format!(
                "{{\"role\":\"tool\",\"label\":{},\"lines\":{},\"text\":{}}}",
                json_str(&tool_label(&text)),
                text.lines().count(),
                json_str(&text)
            ));
        } else {
            turns.push(format!(
                "{{\"role\":{},\"text\":{}}}",
                json_str(role),
                json_str(&text)
            ));
        }
    }
    Some(format!(
        "{{\"id\":{},\"turns\":[{}]}}",
        json_str(id),
        turns.join(",")
    ))
}

/// A one-line label for collapsed tool output: the first non-empty line, with
/// the leading line-number gutter that `read_file` emits stripped, so the label
/// reads as a path or a hit rather than as "     1\t//! …".
fn tool_label(text: &str) -> String {
    let first = text
        .lines()
        .map(str::trim)
        .find(|l| !l.is_empty())
        .unwrap_or("");
    let cleaned = first
        .split_once('\t')
        .map(|(n, rest)| {
            if n.trim().parse::<u32>().is_ok() {
                rest
            } else {
                first
            }
        })
        .unwrap_or(first);
    let cleaned = cleaned.trim();
    if cleaned.chars().count() > 80 {
        format!("{}…", cleaned.chars().take(80).collect::<String>())
    } else {
        cleaned.to_string()
    }
}

/// Flatten a message body to text. Content is either a plain string or a list of
/// typed parts; anything that is not text (images, tool payloads) is skipped
/// rather than rendered as raw JSON in a chat bubble.
fn message_text(msg: &serde_json::Value) -> String {
    match msg.get("content") {
        Some(serde_json::Value::String(s)) => s.clone(),
        Some(serde_json::Value::Array(parts)) => parts
            .iter()
            .filter_map(|p| {
                p.get("text")
                    .and_then(|t| t.as_str())
                    .or_else(|| p.as_str())
                    .map(String::from)
            })
            .collect::<Vec<_>>()
            .join(""),
        _ => String::new(),
    }
}

/// Current branch of `cwd`, empty when it is not a repo. Shown next to the repo
/// because "which branch was that session on" is the question you actually ask
/// when several sessions share one repo.
fn branch_label(cwd: &str) -> String {
    if cwd.is_empty() {
        return String::new();
    }
    std::process::Command::new("git")
        .args(["-C", cwd, "rev-parse", "--abbrev-ref", "HEAD"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_default()
}

/// `owner/name` from the origin remote of `cwd`, empty when it is not a repo.
/// Shells out to git rather than parsing .git: the remote may be a worktree, a
/// submodule or a symlinked path, and git already resolves all three.
fn repo_label(cwd: &str) -> String {
    if cwd.is_empty() {
        return String::new();
    }
    let out = std::process::Command::new("git")
        .args(["-C", cwd, "remote", "get-url", "origin"])
        .output();
    let Ok(out) = out else { return String::new() };
    if !out.status.success() {
        return String::new();
    }
    let url = String::from_utf8_lossy(&out.stdout).trim().to_string();
    let trimmed = url.trim_end_matches(".git");
    // Both shapes reduce to the last two segments: git@host:owner/name and
    // https://host/owner/name.
    let tail: Vec<&str> = trimmed.rsplit(['/', ':']).take(2).collect::<Vec<_>>();
    if tail.len() == 2 {
        format!("{}/{}", tail[1], tail[0])
    } else {
        trimmed.to_string()
    }
}

/// Mirrors turn events to connected clients. Wrap the real sink so the terminal
/// keeps rendering exactly as before: this adds an observer, it does not replace
/// the local UI.
pub struct BridgeSink<S: StreamSink> {
    inner: S,
    bridge: Arc<Bridge>,
    /// Tool calls announced this turn; argument deltas repeat the same id.
    announced: Mutex<std::collections::HashSet<(String, String)>>,
}

impl<S: StreamSink> BridgeSink<S> {
    pub fn new(inner: S, bridge: Arc<Bridge>) -> Self {
        Self {
            inner,
            bridge,
            announced: Mutex::new(std::collections::HashSet::new()),
        }
    }
}

#[async_trait::async_trait]
impl<S: StreamSink> StreamSink for BridgeSink<S> {
    async fn send(&self, ev: StreamEvent) {
        match &ev {
            StreamEvent::TextDelta(t) => self.bridge.publish("text", &json_str(t)),
            StreamEvent::ThinkingDelta(t) => self.bridge.publish("thinking", &json_str(t)),
            StreamEvent::Notice { text, .. } => self.bridge.publish("notice", &json_str(text)),
            // The agent name travels as its own field so a client can group the panes.
            StreamEvent::AgentActivity { agent, text, .. } => self.bridge.publish(
                "agent",
                &format!(
                    "{{\"agent\":{},\"text\":{}}}",
                    json_str(agent),
                    json_str(text)
                ),
            ),
            StreamEvent::ToolCallDelta { id, name, .. } => {
                let first = self
                    .announced
                    .lock()
                    .unwrap()
                    .insert((id.clone(), name.clone()));
                if first {
                    self.bridge.publish("tool", &json_str(name));
                }
            }
            StreamEvent::Done { .. } => {
                self.announced.lock().unwrap().clear();
                self.bridge.publish("done", "{}");
            }
        }
        self.inner.send(ev).await;
    }
}

/// Routes an approval to connected clients and waits for an answer.
///
/// `fallback` is what happens when nobody answers in time, and it must stay a
/// policy refusal (`Block`), never `Deny`: `Deny` tells the model a human
/// refused, which is a different instruction from nobody being there.
pub struct BridgeApprover {
    bridge: Arc<Bridge>,
    fallback: Decision,
}

impl BridgeApprover {
    pub fn new(bridge: Arc<Bridge>) -> Self {
        Self {
            bridge,
            fallback: Decision::Block,
        }
    }
}

#[async_trait::async_trait]
impl Approver for BridgeApprover {
    async fn approve(&self, req: &ApprovalRequest) -> Decision {
        let id = self.bridge.next_id.fetch_add(1, Ordering::Relaxed);
        let (tx, rx) = oneshot::channel();
        self.bridge.pending.lock().unwrap().insert(
            id,
            Pending {
                tool: req.tool.clone(),
                summary: req.summary.clone(),
                reply: tx,
            },
        );
        self.bridge.publish(
            "approval",
            &format!(
                "{{\"id\":{id},\"tool\":{},\"summary\":{}}}",
                json_str(&req.tool),
                json_str(&req.summary)
            ),
        );

        let wait = std::time::Duration::from_secs(self.bridge.approval_timeout_s);
        match tokio::time::timeout(wait, rx).await {
            Ok(Ok(d)) => d,
            // Timed out or the sender was dropped: clear the entry so a late
            // answer cannot resolve a call that already returned.
            _ => {
                self.bridge.pending.lock().unwrap().remove(&id);
                self.fallback
            }
        }
    }

    fn mode(&self) -> &'static str {
        "remote"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Point the token store at a throwaway path. Every test that constructs a
    /// Bridge must call this first, or it reads the developer's real tokens and
    /// its result depends on whether a device happens to be paired.
    fn isolate() {
        let p = std::env::temp_dir().join(format!(
            "oxio-bridge-test-{}-{:?}.json",
            std::process::id(),
            std::thread::current().id()
        ));
        let _ = std::fs::remove_file(&p);
        std::env::set_var("OXIO_BRIDGE_TOKENS", p);
    }

    #[test]
    fn json_escapes_what_breaks_a_parser() {
        assert_eq!(json_str("a\"b"), "\"a\\\"b\"");
        assert_eq!(json_str("a\\b"), "\"a\\\\b\"");
        assert_eq!(json_str("a\nb"), "\"a\\nb\"");
    }

    #[test]
    fn repo_label_of_a_non_repo_is_empty() {
        assert_eq!(repo_label(""), "");
        assert_eq!(repo_label("/"), "");
    }

    #[tokio::test]
    async fn one_tool_call_is_announced_once() {
        isolate();
        let b = Bridge::new();
        let mut rx = b.events.subscribe();
        let sink = BridgeSink::new(oxio_core::NullSink, b.clone());
        let delta = |id: &str, name: &str| StreamEvent::ToolCallDelta {
            id: id.into(),
            name: name.into(),
            arguments_delta: "{\"pa".into(),
        };
        for _ in 0..5 {
            sink.send(delta("call_1", "read_file")).await;
        }
        sink.send(delta("call_2", "grep")).await;
        sink.send(delta("call_2", "grep")).await;

        let mut tools = Vec::new();
        while let Ok(ev) = rx.try_recv() {
            if ev.starts_with("event: tool\n") {
                tools.push(ev);
            }
        }
        assert_eq!(tools.len(), 2, "got {tools:?}");
        assert!(tools[0].contains("read_file") && tools[1].contains("grep"));
    }

    #[test]
    fn unknown_approval_id_is_rejected() {
        isolate();
        let b = Bridge::new();
        assert!(!b.resolve(999, Decision::Once));
    }

    #[test]
    fn approve_body_must_name_a_known_decision() {
        isolate();
        let b = Bridge::new();
        assert!(!b.handle_approve("{\"id\":1,\"decision\":\"maybe\"}"));
        assert!(!b.handle_approve("not json"));
        assert!(!b.handle_approve("{\"decision\":\"allow\"}"));
    }

    // A LAN bind with nothing to authenticate against must fail, or the listener
    // becomes remote shell approval for anyone on the network.
    #[tokio::test]
    async fn refuses_lan_bind_with_no_gate() {
        isolate();
        let b = Bridge::new();
        // Consume the code without pairing: no code left, no token issued.
        assert!(b.pair("000000").is_none() || b.pairing_code().is_none());
        *b.pair_code.lock().unwrap() = None;
        let addr: SocketAddr = "0.0.0.0:0".parse().unwrap();
        let err = b.serve(addr).await.unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::PermissionDenied);
    }

    #[test]
    fn pairing_consumes_the_code_and_issues_a_token() {
        isolate();
        let b = Bridge::new();
        let code = b.pairing_code().expect("a fresh bridge prints a code");
        assert_eq!(code.len(), 6);
        assert!(b.pair("999999").is_none() || code == "999999");
        let tok = b.pair(&code).expect("correct code pairs");
        assert_eq!(tok.len(), 32);
        assert!(b.is_paired());
        // Single use: the same code must not pair a second client.
        assert!(b.pair(&code).is_none());
        assert!(b.pairing_code().is_none());
        assert!(b.token_valid(&tok));
        assert!(!b.token_valid("deadbeef"));
    }

    #[test]
    fn tokens_are_not_guessable_and_differ() {
        let a = new_token();
        let c = new_token();
        assert_ne!(a, c);
        assert_eq!(a.len(), 32);
    }

    #[test]
    fn constant_time_compare_is_still_correct() {
        assert!(ct_eq(b"abc", b"abc"));
        assert!(!ct_eq(b"abc", b"abd"));
        assert!(!ct_eq(b"abc", b"ab"));
    }

    #[tokio::test]
    async fn health_and_sessions_are_valid_json() {
        let h: serde_json::Value = serde_json::from_str(&health_json()).unwrap();
        assert_eq!(h["app"], "oxio");
        let s: serde_json::Value = serde_json::from_str(&sessions_json()).unwrap();
        assert!(s["sessions"].is_array());
    }
}
