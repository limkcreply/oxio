//! Local-endpoint discovery for first-run onboarding. Probes the well-known
//! OpenAI-compatible local servers (Ollama, LM Studio, and others) so oxio can
//! auto-detect a model instead of making the user hand-edit config.

use std::time::Duration;

/// A detected local model endpoint.
pub struct LocalEndpoint {
    /// Human label, e.g. "Ollama".
    pub label: String,
    /// API root to put in `base_url`, e.g. `http://localhost:11434/v1`.
    pub base_url: String,
    /// EVERY model the server advertises. An endpoint like Ollama can serve many
    /// (all downloaded models) with none "active" - it hot-loads per request - so we
    /// list them all and let the user pick, never guessing one.
    pub models: Vec<String>,
}

/// GET `{base_url}/models` and its HTTP client. A cloud vendor lists its models only to
/// a request carrying the API key, so `key` is sent as a bearer token when given.
fn models_request(base_url: &str, key: Option<&str>) -> Option<reqwest::RequestBuilder> {
    let url = format!("{}/models", base_url.trim_end_matches('/'));
    let wait = if key.is_some() { 5000 } else { 1500 };
    let client = reqwest::Client::builder()
        .dns_resolver(crate::dns::shared())
        .timeout(Duration::from_millis(wait))
        .build()
        .ok()?;
    let req = client.get(url);
    Some(match key {
        Some(k) => req.bearer_auth(k),
        None => req,
    })
}

/// Return EVERY model id `{base_url}/models` advertises (empty if the server is
/// unreachable or advertises none). Used by `/model models` so a user can see all
/// models an endpoint serves and switch between them by id.
pub async fn list_models(base_url: &str, key: Option<&str>) -> Vec<String> {
    let Some(req) = models_request(base_url, key) else {
        return Vec::new();
    };
    let resp = match req.send().await {
        Ok(r) if r.status().is_success() => r,
        _ => return Vec::new(),
    };
    let v: serde_json::Value = match resp.json().await {
        Ok(v) => v,
        Err(_) => return Vec::new(),
    };
    v.get("data")
        .and_then(|d| d.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|m| m.get("id").and_then(|x| x.as_str()).map(model_id))
                .collect()
        })
        .unwrap_or_default()
}

/// A listed id in the form chat requests take: Gemini lists `models/<id>` but is
/// called with `<id>`.
fn model_id(listed: &str) -> String {
    listed.strip_prefix("models/").unwrap_or(listed).to_string()
}

/// The keys a server may advertise a model's window under, in the order they are tried.
const WINDOW_KEYS: [&str; 4] = [
    "max_model_len",
    "context_length",
    "max_context_length",
    "context_window",
];

/// Outcome of a context-window probe. An unknown window disables auto-compaction, so each
/// way of failing stays distinct instead of collapsing into one silent "nothing found".
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CtxProbe {
    Found(usize),
    /// Nothing listening, bad host or port, or slower than the deadline.
    Unreachable,
    Status(u16),
    NoModelList,
    /// Carries the ids the server does serve: the configured id also goes out on every
    /// completions call, so a mismatch has to be visible rather than smoothed over.
    NoSuchModel(Vec<String>),
    NoWindowKey,
}

impl CtxProbe {
    pub fn reason(&self) -> Option<String> {
        match self {
            CtxProbe::Found(_) => None,
            CtxProbe::Unreachable => Some("endpoint did not answer within 1.5s".to_string()),
            CtxProbe::Status(code) => Some(format!("endpoint answered HTTP {code}")),
            CtxProbe::NoModelList => Some("endpoint returned no model list".to_string()),
            CtxProbe::NoSuchModel(ids) if ids.is_empty() => {
                Some("endpoint serves no models".to_string())
            }
            CtxProbe::NoSuchModel(ids) => Some(format!(
                "endpoint serves {} - not the configured model",
                ids.join(", ")
            )),
            CtxProbe::NoWindowKey => Some(format!(
                "model advertises none of {}",
                WINDOW_KEYS.join("/")
            )),
        }
    }
}

/// Probe a model's context window from `/v1/models`, reporting why when it finds nothing.
/// Local servers advertise it; most closed vendors do not. Matches the model by exact id.
pub async fn probe_max_context(base_url: &str, model: &str, key: Option<&str>) -> CtxProbe {
    let Some(req) = models_request(base_url, key) else {
        return CtxProbe::Unreachable;
    };
    let resp = match req.send().await {
        Ok(r) => r,
        Err(_) => return CtxProbe::Unreachable,
    };
    if !resp.status().is_success() {
        return CtxProbe::Status(resp.status().as_u16());
    }
    let v: serde_json::Value = match resp.json().await {
        Ok(v) => v,
        Err(_) => return CtxProbe::NoModelList,
    };
    let Some(arr) = v.get("data").and_then(|d| d.as_array()) else {
        return CtxProbe::NoModelList;
    };
    let entry = arr.iter().find(|m| {
        m.get("id")
            .and_then(|x| x.as_str())
            .map(model_id)
            .as_deref()
            == Some(model)
    });
    let Some(entry) = entry else {
        let served = arr
            .iter()
            .filter_map(|m| m.get("id").and_then(|x| x.as_str()).map(model_id))
            .collect();
        return CtxProbe::NoSuchModel(served);
    };
    for key in WINDOW_KEYS {
        if let Some(n) = entry.get(key).and_then(|x| x.as_u64()) {
            if n > 0 {
                return CtxProbe::Found(n as usize);
            }
        }
    }
    CtxProbe::NoWindowKey
}

/// The probed window, or `None` however it failed. Use `probe_max_context` for the reason.
pub async fn model_max_context(base_url: &str, model: &str, key: Option<&str>) -> Option<usize> {
    match probe_max_context(base_url, model, key).await {
        CtxProbe::Found(n) => Some(n),
        _ => None,
    }
}

/// The well-known local OpenAI-compatible servers oxio probes on first run.
/// Convenience ONLY - it covers the famous defaults so a zero-config user is found
/// without typing. It deliberately does NOT try to find custom-port or remote servers:
/// those are reached by registration (`provider add` / `/connect add`), the real
/// code-free mechanism. Extending discovery is NOT how you add an endpoint - you add it.
pub const KNOWN_LOCAL_ENDPOINTS: &[(&str, &str)] = &[
    ("Ollama", "http://localhost:11434/v1"),
    ("LM Studio", "http://localhost:1234/v1"),
    ("llama.cpp", "http://localhost:8080/v1"),
    ("vLLM", "http://localhost:8000/v1"),
    ("Jan", "http://localhost:1337/v1"),
    ("text-gen-webui", "http://localhost:5000/v1"),
];

/// Scan the well-known local endpoints. Returns those that responded (with ALL the
/// models each advertises), in probe order. Empty if nothing famous is running - which
/// is NOT a dead end: the caller always offers manual add (custom endpoint / cloud).
pub async fn scan_local() -> Vec<LocalEndpoint> {
    // Probe every endpoint concurrently so a wall of dead ports doesn't stall first run
    // (6 × 1.5s sequential → one ~1.5s round). Preserve probe order in the result.
    let probes = KNOWN_LOCAL_ENDPOINTS
        .iter()
        .map(|(label, base)| async move { (*label, *base, list_models(base, None).await) });
    let mut found = Vec::new();
    for (label, base, models) in futures::future::join_all(probes).await {
        if !models.is_empty() {
            found.push(LocalEndpoint {
                label: label.to_string(),
                base_url: base.to_string(),
                models,
            });
        }
    }
    found
}

#[cfg(test)]
mod ctx_probe_tests {
    use super::*;

    #[test]
    fn listed_ids_take_the_form_chat_uses() {
        assert_eq!(model_id("models/gemini-2.5-flash"), "gemini-2.5-flash");
        assert_eq!(model_id("Qwen4-35B-A3B-nvfp4"), "Qwen4-35B-A3B-nvfp4");
        assert_eq!(model_id("org/models/x"), "org/models/x");
    }

    #[test]
    fn a_found_window_has_nothing_to_report() {
        assert_eq!(CtxProbe::Found(262144).reason(), None);
    }

    #[test]
    fn every_failure_names_its_own_cause() {
        let reasons: Vec<String> = [
            CtxProbe::Unreachable,
            CtxProbe::Status(503),
            CtxProbe::NoModelList,
            CtxProbe::NoSuchModel(vec!["served-a".into(), "served-b".into()]),
            CtxProbe::NoWindowKey,
        ]
        .iter()
        .map(|p| p.reason().expect("a failure must explain itself"))
        .collect();
        let unique: std::collections::HashSet<&String> = reasons.iter().collect();
        assert_eq!(
            unique.len(),
            reasons.len(),
            "reasons must be distinguishable"
        );
    }

    #[test]
    fn an_id_mismatch_names_what_the_server_actually_serves() {
        // The configured id also goes out on every completions call, so the mismatch is
        // reported rather than worked around.
        let why = CtxProbe::NoSuchModel(vec!["local-model-v1".into()])
            .reason()
            .unwrap();
        assert!(why.contains("local-model-v1"), "got: {why}");
    }

    #[test]
    fn an_empty_server_is_not_reported_as_a_name_mismatch() {
        let why = CtxProbe::NoSuchModel(vec![]).reason().unwrap();
        assert!(why.contains("no models"), "got: {why}");
    }

    #[test]
    fn a_missing_key_lists_the_keys_that_were_tried() {
        let why = CtxProbe::NoWindowKey.reason().unwrap();
        for key in WINDOW_KEYS {
            assert!(why.contains(key), "{key} missing from: {why}");
        }
    }

    #[tokio::test]
    async fn a_dead_endpoint_reports_unreachable_not_a_missing_key() {
        // Nothing listens on port 1, so this resolves and then refuses.
        let got = probe_max_context("http://127.0.0.1:1/v1", "any-model", None).await;
        assert_eq!(got, CtxProbe::Unreachable);
        assert_eq!(
            model_max_context("http://127.0.0.1:1/v1", "any-model", None).await,
            None
        );
    }
}
