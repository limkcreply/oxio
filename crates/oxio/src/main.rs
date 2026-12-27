//! oxio - local-first agentic CLI entry point. Full command surface declared;
//! the local vertical (one-shot, config, doctor) is filled. Commands whose module
//! hasn't landed report cleanly as unavailable - never faked.

use std::sync::Arc;
use std::time::Duration;

use clap::{Parser, Subcommand};
use config::{AuthKind, Config, ProviderCfg, WireApi};
use oxio_core::{Ctx, NullSink};

#[derive(Parser)]
#[command(
    name = "oxio",
    version,
    about = "Local-first agentic CLI",
    args_conflicts_with_subcommands = true
)]
struct Cli {
    /// One-shot prompt (non-interactive). Omit for the interactive REPL.
    prompt: Vec<String>,
    /// Resume the most recent session, reloading its full transcript losslessly.
    #[arg(long = "continue")]
    continue_session: bool,
    /// Resume a past session. Bare picks from a list, or `--resume <id>` loads one by id.
    #[arg(long = "resume", num_args = 0..=1, default_missing_value = "")]
    resume: Option<String>,
    /// Run without the terminal screen, one JSON object per line on stdin and stdout.
    /// Used by the VS Code chat panel. Protocol: docs/stream-json.md
    #[arg(long = "stream-json")]
    stream_json: bool,
    /// How writes and commands are approved for this run: prompt (ask), accept (run without
    /// asking) or deny. Overrides `[defaults] approval`.
    #[arg(long, value_parser = ["prompt", "accept", "deny"])]
    approval: Option<String>,
    /// How a message sent while a turn runs reaches the model: wrap (with a note saying it
    /// arrived mid-turn) or bare (exactly as typed). Overrides `[defaults] mid_turn`.
    #[arg(long = "mid-turn", value_parser = ["wrap", "bare"])]
    mid_turn: Option<String>,
    #[command(subcommand)]
    cmd: Option<Cmd>,
}

#[derive(Subcommand)]
enum Cmd {
    /// Show or locate configuration
    Config {
        #[command(subcommand)]
        action: ConfigCmd,
    },
    /// Health check: config + provider endpoints
    Doctor,
    /// Interactive REPL
    Repl,
    /// Manage saved sessions: list / rm
    Session {
        #[command(subcommand)]
        action: SessionCmd,
    },
    /// Manage providers: add / list / use / remove
    Provider {
        #[command(subcommand)]
        action: ProviderCmd,
    },
    /// Set the primary provider's model
    Model { model: String },
    /// Serve this machine's sessions and approval prompts to a paired companion
    /// app on the same network. Prints a one-time pairing code.
    #[command(hide = true)]
    Bridge {
        /// Address to bind. Default reaches other devices on your network; use
        /// 127.0.0.1 to keep it to this machine only.
        #[arg(long, default_value = "0.0.0.0:7676")]
        bind: String,
        /// Forget every paired device and print a fresh pairing code.
        #[arg(long)]
        repair: bool,
        /// Pin a permanent pairing code instead of generating one per start.
        /// Developer convenience: it survives restarts and is reusable, so a
        /// rebuild never forces a re-pair. Only sensible on a trusted network.
        #[arg(long)]
        code: Option<String>,
    },
    /// OAuth sign-in to a configured MCP server (`[mcp.<name>]` with `auth = "oauth"`);
    /// opens the browser, then stores the token for future connects.
    Login {
        /// name of the MCP server (the `[mcp.<name>]` key)
        vendor: String,
    },
    /// Manage model profiles: list / use
    Profile {
        #[command(subcommand)]
        action: ProfileCmd,
    },
    /// Update oxio to the latest release
    Update,
}

#[derive(Subcommand)]
enum ProfileCmd {
    /// List configured profiles (* = active)
    List,
    /// Set the active profile
    Use { name: String },
}

#[derive(Subcommand)]
enum SessionCmd {
    /// List saved sessions (newest first)
    List,
    /// Delete a saved session by its list number
    Rm { index: usize },
}

#[derive(Subcommand)]
enum ConfigCmd {
    /// Print the config file path
    Path,
    /// Print the effective config
    Show,
}

#[derive(Subcommand)]
enum ProviderCmd {
    /// Add or update a provider
    Add {
        name: String,
        /// wire_api: chat_completions | responses | anthropic
        #[arg(long, default_value = "chat_completions")]
        wire: String,
        #[arg(long)]
        base_url: Option<String>,
        #[arg(long)]
        model: Option<String>,
        /// auth: none | api_key | oauth
        #[arg(long, default_value = "none")]
        auth: String,
        /// sampling: temperature (standard models)
        #[arg(long)]
        temperature: Option<f32>,
        /// sampling: top_p / nucleus (standard models)
        #[arg(long)]
        top_p: Option<f32>,
        /// sampling: max output tokens
        #[arg(long)]
        max_tokens: Option<u32>,
        /// reasoning models: effort (minimal|low|medium|high) - omits temperature/top_p
        #[arg(long)]
        reasoning_effort: Option<String>,
        /// model context window in tokens (drives compaction's 90% trigger)
        #[arg(long)]
        context_window: Option<usize>,
        /// whether this model can see images (true → inline; false → route images to vision_provider)
        #[arg(long)]
        vision: Option<bool>,
    },
    /// List configured providers (* = primary)
    List,
    /// Set the primary provider
    Use { name: String },
    /// Remove a provider
    Remove { name: String },
}

struct EndProcessesOnExit;

impl Drop for EndProcessesOnExit {
    fn drop(&mut self) {
        ui::stop_all_processes();
    }
}

async fn exit_signal() -> i32 {
    #[cfg(unix)]
    {
        use tokio::signal::unix::{signal, SignalKind};
        let (Ok(mut term), Ok(mut int), Ok(mut hup)) = (
            signal(SignalKind::terminate()),
            signal(SignalKind::interrupt()),
            signal(SignalKind::hangup()),
        ) else {
            return std::future::pending().await;
        };
        tokio::select! {
            _ = term.recv() => 143,
            _ = int.recv() => 130,
            _ = hup.recv() => 129,
        }
    }
    #[cfg(not(unix))]
    {
        let _ = tokio::signal::ctrl_c().await;
        130
    }
}

/// Per-run flags layered over the loaded config. Apply only right before running: the
/// result must never reach `config::save`, or a one-off flag becomes permanent.
fn with_run_flags(cfg: &Config, approval: &Option<String>, mid_turn: &Option<String>) -> Config {
    let mut run = cfg.clone();
    if let Some(a) = approval {
        run.defaults.approval = a.clone();
    }
    if let Some(m) = mid_turn {
        run.defaults.mid_turn = Some(m.clone());
    }
    run
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    // Programs oxio started (background commands and their children) end with it: on a normal
    // return, on Ctrl-C and on SIGTERM. In the terminal UI Ctrl-C is a key, not a signal, and
    // reaches the normal return.
    let _cleanup = EndProcessesOnExit;
    tokio::spawn(async {
        let code = exit_signal().await;
        ui::stop_all_processes();
        std::process::exit(code);
    });
    let cli = Cli::parse();
    load_dotenv();
    let mut cfg = ensure_config()?;

    match cli.cmd {
        Some(Cmd::Config { action }) => match action {
            ConfigCmd::Path => println!("{}", config::config_path().display()),
            ConfigCmd::Show => print!("{}", toml::to_string_pretty(&cfg)?),
        },
        Some(Cmd::Doctor) => doctor(&cfg).await?,
        Some(Cmd::Repl) => {
            ui::run_interactive(
                &with_run_flags(&cfg, &cli.approval, &cli.mid_turn),
                cli.continue_session,
                cli.resume,
            )
            .await?
        }
        Some(Cmd::Session { action }) => {
            let sessions = session::list_sessions();
            match action {
                SessionCmd::List => {
                    if sessions.is_empty() {
                        println!("no saved sessions in {}", session::sessions_dir().display());
                    }
                    for (i, s) in sessions.iter().enumerate() {
                        let model = s.meta.as_ref().map(|m| m.model.as_str()).unwrap_or("?");
                        let preview = if s.preview.is_empty() {
                            "(empty)"
                        } else {
                            &s.preview
                        };
                        println!(
                            "[{}] {} msgs · {} · {}",
                            i + 1,
                            s.message_count,
                            model,
                            preview
                        );
                    }
                }
                SessionCmd::Rm { index } => match sessions.get(index.wrapping_sub(1)) {
                    Some(s) => {
                        std::fs::remove_file(&s.path)?;
                        println!("removed session [{index}] ({})", s.path.display());
                    }
                    None => anyhow::bail!("no session [{index}] - see `oxio session list`"),
                },
            }
        }
        Some(Cmd::Provider { action }) => provider_cmd(&mut cfg, action)?,
        Some(Cmd::Model { model }) => {
            let pname = cfg.defaults.primary.clone();
            match cfg.providers.get_mut(&pname) {
                Some(pc) => {
                    pc.model = Some(model.clone());
                    config::save(&cfg)?;
                    println!("{pname} model = {model}");
                }
                None => anyhow::bail!(
                    "no primary provider - add one with `oxio provider add <name> ...`"
                ),
            }
        }
        Some(Cmd::Profile { action }) => match action {
            ProfileCmd::List => {
                if cfg.profiles.is_empty() {
                    println!("(no profiles - add `[profiles.<name>]` in config: prompt / tools / context_ceiling)");
                }
                for name in cfg.profiles.keys() {
                    let star = if *name == cfg.defaults.profile {
                        "*"
                    } else {
                        " "
                    };
                    println!("{star} {name}");
                }
            }
            ProfileCmd::Use { name } => {
                if !cfg.profiles.contains_key(&name) {
                    anyhow::bail!("no such profile '{name}' - see `oxio profile list`");
                }
                cfg.defaults.profile = name.clone();
                config::save(&cfg)?;
                println!("active profile = {name}");
            }
        },
        Some(Cmd::Bridge { bind, repair, code }) => {
            let addr: std::net::SocketAddr = bind
                .parse()
                .map_err(|_| anyhow::anyhow!("--bind must be host:port, got '{bind}'"))?;
            if !cfg!(debug_assertions) && code.is_some() {
                anyhow::bail!("--code is a development option and is not in release builds");
            }
            let dev_code = code.clone().or_else(|| {
                std::env::var("OXIO_BRIDGE_CODE")
                    .ok()
                    .filter(|s| !s.is_empty())
            });
            let dev_code = dev_code.filter(|_| cfg!(debug_assertions));
            if let Some(c) = &dev_code {
                // Make the pinned code visible to the pairing path so it is not
                // consumed on first use.
                std::env::set_var("OXIO_BRIDGE_CODE", c);
            }
            let b = bridge::Bridge::new();
            if repair {
                b.revoke_all();
                println!("\n  forgot every paired device.");
            }
            // Pin AFTER any revoke: revoke_all mints a fresh random code, which
            // would otherwise silently override the one the user pinned.
            if let Some(c) = &dev_code {
                b.pin_code(c.clone());
            }

            let bb = b.clone();
            let cfg_for_runner = cfg.clone();
            b.set_runner(std::sync::Arc::new(move |sid: String, prompt: String| {
                let bb = bb.clone();
                let cfg = cfg_for_runner.clone();
                Box::pin(async move {
                    let Some(info) = session::list_sessions()
                        .into_iter()
                        .find(|s| s.meta.as_ref().is_some_and(|m| m.id == sid))
                    else {
                        return Err(format!("no session '{sid}' on this machine"));
                    };
                    let approver = std::sync::Arc::new(bridge::BridgeApprover::new(bb.clone()));
                    let sink = bridge::BridgeSink::new(oxio_core::NullSink, bb);
                    ui::run_turn_in_session(&cfg, &info.path, approver, &sink, &prompt)
                        .await
                        .map_err(|e| e.to_string())
                })
            }));
            // Advertise over Bonjour so a client finds this machine by NAME.
            // A DHCP lease moves the address without warning, and an app holding
            // a typed-in IP then reports "nothing listening" when the listener is
            // perfectly healthy. `dns-sd` ships with macOS, so this costs no
            // dependency; the child dies with the process.
            let _advert = std::process::Command::new("dns-sd")
                .args([
                    "-R",
                    "oxio",
                    "_oxio._tcp",
                    "local",
                    &addr.port().to_string(),
                ])
                .stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::null())
                .spawn()
                .ok();

            let address = format!("{}:{}", lan_ip(), addr.port());
            if b.pairing_code().is_none() {
                println!("\n  address:       {address}");
                println!(
                    "  paired:        {} device(s), last paired {}",
                    b.paired_count(),
                    bridge::Bridge::last_paired()
                        .map(ago)
                        .unwrap_or_else(|| "at an unknown time".into())
                );
                if std::io::IsTerminal::is_terminal(&std::io::stdin()) {
                    use std::io::Write as _;
                    print!("\n  Pair a new device instead? It replaces the paired one. [y/N]: ");
                    let _ = std::io::stdout().flush();
                    let mut line = String::new();
                    let _ = std::io::stdin().read_line(&mut line);
                    if line.trim().eq_ignore_ascii_case("y") {
                        b.revoke_all();
                        println!("  forgot the paired device.");
                    } else {
                        println!("  keeping the paired device.\n");
                    }
                }
            }
            if let Some(c) = b.pairing_code() {
                println!("\n  pairing code:  {c}");
                println!("  address:       {address}");
                if _advert.is_some() {
                    println!("  bonjour:       oxio._oxio._tcp.local (address-proof)");
                }
                if dev_code.is_some() {
                    println!("\n  DEVELOPER MODE: this code is pinned and reusable.");
                    println!("  It survives restarts, so a rebuild never forces a re-pair.");
                    println!("  Only use it on a network you trust.\n");
                } else {
                    println!("\n  Enter the code once in the app. It works exactly once.");
                    println!("  Everything but pairing needs the token it returns.\n");
                }
            }
            b.serve(addr).await?;
        }
        Some(Cmd::Login { vendor }) => ui::mcp_login(&cfg, &vendor).await?,
        Some(Cmd::Update) => {
            // Delegate to the cargo-dist self-updater installed alongside oxio.
            let updater = std::env::current_exe()
                .ok()
                .and_then(|p| {
                    let name = format!("oxio-update{}", std::env::consts::EXE_SUFFIX);
                    p.parent().map(|d| d.join(name))
                })
                .filter(|p| p.exists())
                .unwrap_or_else(|| "oxio-update".into());
            // Windows cannot overwrite a running oxio.exe, so hand off and exit at once.
            if cfg!(windows) {
                return match std::process::Command::new(&updater).spawn() {
                    Ok(_) => {
                        println!("updating in the background - run oxio again when it finishes");
                        Ok(())
                    }
                    Err(_) => anyhow::bail!(
                        "self-updater not installed - reinstall: irm https://limkc.com/install.ps1 | iex"
                    ),
                };
            }
            match std::process::Command::new(&updater).status() {
                Ok(s) if s.success() => {}
                Ok(s) => std::process::exit(s.code().unwrap_or(1)),
                Err(_) => anyhow::bail!(
                    "self-updater not installed - reinstall via the one-line installer at limkc.com/oxio"
                ),
            }
        }
        None if cli.stream_json => {
            ui::run_stream_json(
                &with_run_flags(&cfg, &cli.approval, &cli.mid_turn),
                cli.continue_session,
                cli.resume,
            )
            .await?
        }
        None => {
            if cli.prompt.is_empty() {
                // Onboarding fires ONLY on a genuinely empty config (no providers at all) -
                // a true first run. Providers present but no valid primary is NOT a first
                // run (e.g. the active machine was removed, dangling `defaults.primary`);
                // repair it by adopting the first provider, loudly, rather than re-onboarding.
                if cfg.providers.is_empty() {
                    if let Some(c) = ui::onboard().await? {
                        cfg = c;
                    }
                } else if cfg.primary().is_none() {
                    // unreachable given primary()'s fallback, but keep the repair explicit:
                    if let Some(name) = cfg.providers.keys().next().cloned() {
                        eprintln!("primary was unset - using '{name}'");
                        cfg.defaults.primary = name;
                        let _ = config::save(&cfg);
                    }
                }
                // Verify the primary-model pin before launching - bounded, conservative.
                // NEVER auto-rewrite a working pin: a pin absent from /v1/models may be a
                // valid router alias, so this only hints (or fills an unset model).
                if let Some(hint) = ui::reconcile_primary_model(&mut cfg).await {
                    eprintln!("{hint}");
                }
                ui::run_interactive(
                    &with_run_flags(&cfg, &cli.approval, &cli.mid_turn),
                    cli.continue_session,
                    cli.resume,
                )
                .await?;
            } else {
                ui::run_once(
                    &with_run_flags(&cfg, &cli.approval, &cli.mid_turn),
                    &cli.prompt.join(" "),
                    cli.continue_session,
                    cli.resume,
                )
                .await?;
            }
        }
    }
    Ok(())
}

/// This machine's current LAN address, for the banner. Printing the bind address
/// (`0.0.0.0`) is useless to someone typing it into a phone, and a remembered IP
/// goes stale the moment DHCP renews.
fn ago(t: std::time::SystemTime) -> String {
    let secs = t.elapsed().map(|d| d.as_secs()).unwrap_or(0);
    match secs {
        0..=59 => "just now".into(),
        60..=3599 => format!("{} min ago", secs / 60),
        3600..=86_399 => format!("{} h ago", secs / 3600),
        _ => format!("{} days ago", secs / 86_400),
    }
}

fn lan_ip() -> String {
    for iface in ["en0", "en1"] {
        if let Ok(out) = std::process::Command::new("ipconfig")
            .args(["getifaddr", iface])
            .output()
        {
            let ip = String::from_utf8_lossy(&out.stdout).trim().to_string();
            if !ip.is_empty() {
                return ip;
            }
        }
    }
    "127.0.0.1".into()
}

/// Load `.env` into the process environment without overwriting variables already set.
fn load_dotenv() {
    // First hit wins per key, so the config dir (oxio's env home) wins over a cwd .env:
    // config-dir PRIVATE/.env, config-dir .env, cwd PRIVATE/.env, cwd .env.
    let mut files = Vec::new();
    if let Some(dir) = config::config_path().parent() {
        files.push(dir.join("PRIVATE").join(".env"));
        files.push(dir.join(".env"));
    }
    files.push(std::path::PathBuf::from("PRIVATE/.env"));
    files.push(std::path::PathBuf::from(".env"));
    for path in files {
        let Ok(content) = std::fs::read_to_string(&path) else {
            continue;
        };
        for line in content.lines() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let Some((k, v)) = line.split_once('=') else {
                continue;
            };
            // Accept a leading `export ` (common .env style) so it doesn't become part
            // of the variable name and silently fail to load.
            let k = k
                .trim()
                .strip_prefix("export ")
                .map(str::trim)
                .unwrap_or_else(|| k.trim());
            let mut v = v.trim();
            if v.len() >= 2
                && ((v.starts_with('"') && v.ends_with('"'))
                    || (v.starts_with('\'') && v.ends_with('\'')))
            {
                v = &v[1..v.len() - 1];
            }
            if !k.is_empty() && std::env::var_os(k).is_none() {
                std::env::set_var(k, v);
            }
        }
    }
}

fn parse_wire(s: &str) -> anyhow::Result<WireApi> {
    Ok(match s.to_ascii_lowercase().as_str() {
        "chat_completions" | "chat" | "openai" | "oai" => WireApi::ChatCompletions,
        "responses" => WireApi::Responses,
        "anthropic" | "claude" => WireApi::Anthropic,
        other => anyhow::bail!("unknown wire_api '{other}' (chat_completions|responses|anthropic)"),
    })
}

fn parse_auth(s: &str) -> anyhow::Result<AuthKind> {
    Ok(match s.to_ascii_lowercase().as_str() {
        "none" => AuthKind::None,
        "api_key" | "apikey" | "key" => AuthKind::ApiKey,
        "oauth" => AuthKind::Oauth,
        other => anyhow::bail!("unknown auth '{other}' (none|api_key|oauth)"),
    })
}

/// Mutate + persist provider config from the CLI, so the primary provider/model
/// is set by the user, never a hardcode.
fn provider_cmd(cfg: &mut Config, action: ProviderCmd) -> anyhow::Result<()> {
    match action {
        ProviderCmd::Add {
            name,
            wire,
            base_url,
            model,
            auth,
            temperature,
            top_p,
            max_tokens,
            reasoning_effort,
            context_window,
            vision,
        } => {
            let pc = ProviderCfg {
                wire_api: parse_wire(&wire)?,
                base_url,
                model,
                auth: parse_auth(&auth)?,
                temperature,
                top_p,
                max_tokens,
                reasoning_effort,
                context_window,
                vision,
                connect_timeout: None,
                send_reasoning: None,
                thinking_token_budget: None,
            };
            cfg.providers.insert(name.clone(), pc);
            let now_primary = cfg.defaults.primary.is_empty();
            if now_primary {
                cfg.defaults.primary = name.clone();
            }
            config::save(cfg)?;
            println!(
                "added provider '{name}'{}",
                if now_primary { " (set as primary)" } else { "" }
            );
        }
        ProviderCmd::List => {
            if cfg.providers.is_empty() {
                println!("(no providers - add one with `oxio provider add <name> ...`)");
            }
            for (n, pc) in &cfg.providers {
                let star = if *n == cfg.defaults.primary { "*" } else { " " };
                println!(
                    "{star} {n} [{:?}] {} {}",
                    pc.wire_api,
                    pc.base_url.clone().unwrap_or_default(),
                    pc.model.clone().unwrap_or_default()
                );
            }
        }
        ProviderCmd::Use { name } => {
            if !cfg.providers.contains_key(&name) {
                anyhow::bail!("no such provider '{name}' - see `oxio provider list`");
            }
            cfg.defaults.primary = name.clone();
            config::save(cfg)?;
            println!("primary = {name}");
        }
        ProviderCmd::Remove { name } => {
            if cfg.providers.remove(&name).is_none() {
                anyhow::bail!("no such provider '{name}'");
            }
            if cfg.defaults.primary == name {
                cfg.defaults.primary.clear();
            }
            config::save(cfg)?;
            println!("removed '{name}'");
        }
    }
    Ok(())
}

/// Load config. First-run behavior is split by track and MUST NOT leak:
/// - DEV (debug build or `OXIO_DEV` set): seed a working local default so we
///   iterate fast. This uses a hardcoded endpoint and is dev-only.
/// - PRODUCTION (release, no `OXIO_DEV`): NO hardcoded endpoint. First run
///   yields an empty config; onboarding (detect endpoints / wizard) lands later.
fn ensure_config() -> anyhow::Result<Config> {
    let path = config::config_path();
    if path.exists() {
        return config::load();
    }
    let dev = cfg!(debug_assertions) || std::env::var_os("OXIO_DEV").is_some();
    if dev {
        let cfg = Config::seed_local();
        config::save(&cfg)?;
        eprintln!(
            "[dev] seeded default config at {} (primary: local)",
            path.display()
        );
        Ok(cfg)
    } else {
        // Prod first-run: no config, no hardcoded endpoint. Commands needing a
        // provider report cleanly; onboarding wizard is the declared next step.
        Ok(Config::default())
    }
}

/// Health check: report the primary and ping it with a bounded deadline.
async fn doctor(cfg: &Config) -> anyhow::Result<()> {
    println!("config: {}", config::config_path().display());
    match cfg.primary() {
        None => println!("primary: (none configured)"),
        Some((name, pc)) => {
            println!(
                "primary: {name} [{:?}] {}",
                pc.wire_api,
                pc.base_url.clone().unwrap_or_default()
            );
            // MCP servers connect in the background; doctor waits for them below.
            let (kernel, _session, _compactor, _snapshots, ctl) =
                ui::build_kernel(cfg, Arc::new(ui::StdinApprover), None, None).await?;
            let ctx = Ctx::default().with_deadline(Duration::from_secs(20));
            match kernel.run_turn("ping", &ctx, &NullSink).await {
                Ok(o) => println!("  OK - model replied ({} chars)", o.text.len()),
                Err(e) => println!("  FAIL - {e}"),
            }
            // MCP servers: report the handshake result per configured server. Empty =
            // none configured. The connections tear down when this process exits (the
            // kernel - and the clients it holds - drop at end of `doctor`).
            if cfg.mcp.is_empty() {
                println!("mcp: (none configured)");
            } else {
                println!("mcp servers:");
                ctl.mcp_state.wait_settled(Duration::from_secs(30)).await;
                for (name, state) in ctl.mcp_state.snapshot() {
                    match state {
                        ui::ServerState::Ready { tools } => println!(
                            "  {name} ● connected - handshake OK, {} tool(s) discovered",
                            tools.len()
                        ),
                        ui::ServerState::Failed { error } => println!("  {name} ✗ {error}"),
                        ui::ServerState::Connecting { since } => println!(
                            "  {name} … still connecting after {}s",
                            since.elapsed().as_secs()
                        ),
                    }
                }
            }
            // Skills: on-disk SKILL.md (oxio paths) + config-inline, merged.
            let searched = |sub: &str| {
                ui::search_dirs(sub)
                    .iter()
                    .map(|d| d.display().to_string())
                    .collect::<Vec<_>>()
                    .join(", ")
            };
            let skills = ui::resolve_skills(cfg);
            if skills.is_empty() {
                println!("skills: (none) - searched {}", searched("skills"));
            } else {
                println!("skills: {} discovered", skills.len());
                for (name, s) in &skills {
                    let d = s.description.clone().unwrap_or_default();
                    println!("  {name} - {d}");
                }
            }
            // Agents: named `[agents.<name>]` sub-agents, each with its bound skills
            // (the agent->skill map), tool scope, and permission mode.
            let agents = ui::resolve_agents(cfg);
            if agents.is_empty() {
                println!(
                    "agents: (none) - searched {} and [agents] in config",
                    searched("agents")
                );
            } else {
                println!("agents: {} found", agents.len());
                for (name, a) in &agents {
                    let sk = match a.skills.as_ref() {
                        Some(s) if !s.is_empty() => s.join(", "),
                        _ => "-".to_string(),
                    };
                    let tools = match &a.tools {
                        None => "all".to_string(),
                        Some(t) => t.join(", "),
                    };
                    let perm = a.permission.as_deref().unwrap_or("prompt");
                    println!("  {name} - skills: [{sk}] · tools: {tools} · perm: {perm}");
                }
            }
        }
    }
    Ok(())
}
