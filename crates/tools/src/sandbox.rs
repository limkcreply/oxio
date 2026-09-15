//! macOS Seatbelt sandbox for shell execution - first slice of an OS sandbox.
//!
//! The permission gate (`safety::Guarded`) keeps interactive shell safe by asking a
//! human before each command. The sandbox is the complementary mechanism: it is what
//! lets a command run safely WITHOUT that prompt - the precondition for prompt-off
//! subagents and (later) a full-auto mode. The `.sbpl` policies are macOS-specific
//! security work; this module composes them and invokes `/usr/bin/sandbox-exec`.
//!
//! Scope of this slice: macOS only; reads allowed everywhere, writes confined to the
//! workspace + temp, network off by default. Linux (landlock+seccomp) and Windows
//! (WFP) are separate slices; see PROGRESS.md tech-debt.

use std::path::{Path, PathBuf};

const BASE_POLICY: &str = include_str!("seatbelt_base_policy.sbpl");
const NETWORK_POLICY: &str = include_str!("seatbelt_network_policy.sbpl");

/// Only ever the system `sandbox-exec`. Using an absolute path defends against a
/// PATH-injected impostor: if `/usr/bin/sandbox-exec` itself is tampered with, the
/// attacker already has root.
const SANDBOX_EXEC: &str = "/usr/bin/sandbox-exec";

/// What a sandboxed command may touch. Reads are allowed everywhere (a coding shell
/// needs the toolchain, libraries, and headers); writes are confined to
/// `writable_roots`; network is denied unless `allow_network`.
#[derive(Debug, Clone)]
pub struct SandboxPolicy {
    pub writable_roots: Vec<PathBuf>,
    pub allow_network: bool,
}

impl SandboxPolicy {
    /// Workspace-write: writes confined to `cwd` plus the OS temp dirs, network off.
    /// This is the mode a prompt-off subagent should run shell under.
    pub fn workspace_write(cwd: &Path) -> Self {
        let mut writable_roots = vec![cwd.to_path_buf()];
        for p in ["/tmp", "/private/tmp", "/var/tmp", "/private/var/tmp"] {
            writable_roots.push(PathBuf::from(p));
        }
        // The per-user temp dir (TMPDIR, e.g. /var/folders/…) - many tools write here.
        if let Ok(tmp) = std::env::var("TMPDIR") {
            if !tmp.trim().is_empty() {
                writable_roots.push(PathBuf::from(tmp));
            }
        }
        Self {
            writable_roots,
            allow_network: false,
        }
    }
}

/// Whether the macOS Seatbelt sandbox is usable on this machine.
pub fn available() -> bool {
    cfg!(target_os = "macos") && Path::new(SANDBOX_EXEC).exists()
}

/// Read the sandbox policy from the environment, or `None` when disabled. This is the
/// opt-in seam a prompt-off subagent (or a `--sandbox` run) sets; the interactive
/// approval path leaves it unset and shell runs unwrapped as before.
///
/// `OXIO_SANDBOX=workspace-write` (or `1`/`on`) enables; `OXIO_SANDBOX_NET=1`
/// additionally allows network. Anything else (incl. unset/`off`/`0`) → `None`.
pub fn policy_from_env(cwd: &Path) -> Option<SandboxPolicy> {
    match std::env::var("OXIO_SANDBOX").ok()?.trim() {
        "workspace-write" | "1" | "on" => {
            let mut policy = SandboxPolicy::workspace_write(cwd);
            policy.allow_network = matches!(
                std::env::var("OXIO_SANDBOX_NET").as_deref(),
                Ok("1") | Ok("true")
            );
            Some(policy)
        }
        _ => None,
    }
}

/// Compose the full `sandbox-exec` policy string plus the `-D` path parameters.
/// Writable roots are passed as parameters (not inlined) so paths never need quoting
/// or escaping inside the policy body.
fn build_policy(policy: &SandboxPolicy) -> (String, Vec<(String, PathBuf)>) {
    let mut sections = vec![BASE_POLICY.to_string()];
    // Reads: allow everywhere - a coding shell must reach the toolchain and libs.
    sections.push("; allow read-only file operations\n(allow file-read*)".to_string());

    // Writes: confined to the writable roots, each a `-D`-supplied subpath.
    // Canonicalize each root so it matches the path the KERNEL sees: on macOS the temp
    // and cwd paths often traverse a symlink (`/var -> /private/var`, `/tmp ->
    // /private/tmp`), and a literal, un-resolved param would silently fail to match the
    // real write path. Fall back to the given path when it does not yet exist.
    let mut params = Vec::new();
    if !policy.writable_roots.is_empty() {
        let filters: Vec<String> = policy
            .writable_roots
            .iter()
            .enumerate()
            .map(|(i, root)| {
                let key = format!("WRITABLE_ROOT_{i}");
                let resolved = std::fs::canonicalize(root).unwrap_or_else(|_| root.clone());
                params.push((key.clone(), resolved));
                format!("(subpath (param \"{key}\"))")
            })
            .collect();
        sections.push(format!("(allow file-write*\n{}\n)", filters.join(" ")));
    }

    // Network: the base policy's `(deny default)` covers the off case; only widen
    // when explicitly allowed.
    if policy.allow_network {
        sections.push("(allow network-outbound)\n(allow network-inbound)".to_string());
        sections.push(NETWORK_POLICY.to_string());
    }

    (sections.join("\n"), params)
}

/// Wrap `(program, args)` to run under Seatbelt with `policy`, returning the new
/// `(program, args)` to spawn:
/// `sandbox-exec -p <policy> -D<KEY>=<path> … -- <program> <args…>`.
/// Returns `None` when the sandbox isn't available, so the caller runs unwrapped.
pub fn wrap(
    policy: &SandboxPolicy,
    program: &str,
    args: &[String],
) -> Option<(String, Vec<String>)> {
    if !available() {
        return None;
    }
    let (policy_str, params) = build_policy(policy);
    let mut out = vec!["-p".to_string(), policy_str];
    for (key, path) in params {
        out.push(format!("-D{key}={}", path.to_string_lossy()));
    }
    out.push("--".to_string());
    out.push(program.to_string());
    out.extend(args.iter().cloned());
    Some((SANDBOX_EXEC.to_string(), out))
}

