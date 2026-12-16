//! `oxio_help`: the handbook in `docs/`, compiled into this binary so it matches the
//! installed version, plus `status` for facts about the running process.

use std::time::SystemTime;

use async_trait::async_trait;
use oxio_core::{Ctx, Result, Tool, ToolOutput, ToolSpec};
use serde_json::{json, Value};

use crate::McpState;

pub const TOPICS: &[(&str, &str)] = &[
    ("index", include_str!("../../../docs/index.md")),
    ("install", include_str!("../../../docs/install.md")),
    ("update", include_str!("../../../docs/update.md")),
    ("config", include_str!("../../../docs/config.md")),
    ("commands", include_str!("../../../docs/commands.md")),
    ("mcp", include_str!("../../../docs/mcp.md")),
    ("agents", include_str!("../../../docs/agents.md")),
    ("skills", include_str!("../../../docs/skills.md")),
    ("memory", include_str!("../../../docs/memory.md")),
    ("permissions", include_str!("../../../docs/permissions.md")),
    ("vscode", include_str!("../../../docs/vscode.md")),
];

pub struct OxioHelp {
    pub started: SystemTime,
    pub loaded: String,
    pub mcp: McpState,
}

impl OxioHelp {
    fn status(&self) -> String {
        let exe = std::env::current_exe()
            .map(|p| p.display().to_string())
            .unwrap_or_default();
        let cfg = config::config_path();
        let cfg_changed = std::fs::metadata(&cfg)
            .and_then(|m| m.modified())
            .ok()
            .map(|m| {
                if m > self.started {
                    "after this process started"
                } else {
                    "before this process started"
                }
            })
            .unwrap_or("missing");
        let up = self.started.elapsed().map(|d| d.as_secs()).unwrap_or(0);
        let mcp = self.mcp.summary();
        format!(
            "version: {}\nbinary: {exe}\nprocess running for: {up}s\nconfig: {} (last changed {cfg_changed})\n{}\nmcp servers:\n{}",
            env!("CARGO_PKG_VERSION"),
            cfg.display(),
            self.loaded,
            if mcp.is_empty() { "- none configured".into() } else { mcp }
        )
    }
}

#[async_trait]
impl Tool for OxioHelp {
    fn spec(&self) -> ToolSpec {
        let names: Vec<&str> = TOPICS.iter().map(|(n, _)| *n).collect();
        ToolSpec {
            name: "oxio_help".into(),
            description: format!(
                "The oxio handbook for this installed version, and live status of this oxio process. Topics: {}, status.",
                names.join(", ")
            ),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "topic": { "type": "string", "description": "a topic name; omit for the index" }
                }
            }),
        }
    }

    fn summarize(&self, input: &Value) -> String {
        let topic = input
            .get("topic")
            .and_then(|v| v.as_str())
            .unwrap_or("index");
        format!("oxio help: {topic}")
    }

    async fn call(&self, input: Value, _ctx: &Ctx) -> Result<ToolOutput> {
        let topic = input
            .get("topic")
            .and_then(|v| v.as_str())
            .unwrap_or("index")
            .trim()
            .to_lowercase();
        if topic == "status" {
            return Ok(ToolOutput::ok(self.status()));
        }
        Ok(match TOPICS.iter().find(|(n, _)| *n == topic) {
            Some((_, text)) => ToolOutput::ok(text.to_string()),
            None => ToolOutput::error(format!(
                "no topic '{topic}'. Topics: {}, status.",
                TOPICS
                    .iter()
                    .map(|(n, _)| *n)
                    .collect::<Vec<_>>()
                    .join(", ")
            )),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn help() -> OxioHelp {
        OxioHelp {
            started: SystemTime::now(),
            loaded: "loaded: test".into(),
            mcp: McpState::default(),
        }
    }

    #[test]
    fn index_names_every_topic() {
        let index = TOPICS[0].1;
        for (name, _) in &TOPICS[1..] {
            assert!(index.contains(&format!("| {name} |")), "index lacks {name}");
        }
    }

    #[tokio::test]
    async fn returns_a_topic_status_and_rejects_unknown() {
        let h = help();
        let mcp = h
            .call(json!({ "topic": "MCP" }), &Ctx::default())
            .await
            .unwrap();
        assert!(mcp.content.starts_with("# MCP"));
        let st = h
            .call(json!({ "topic": "status" }), &Ctx::default())
            .await
            .unwrap();
        assert!(st.content.contains(env!("CARGO_PKG_VERSION")));
        assert!(st.content.contains("- none configured"));
        let bad = h
            .call(json!({ "topic": "nope" }), &Ctx::default())
            .await
            .unwrap();
        assert!(bad.is_error);
    }
}
