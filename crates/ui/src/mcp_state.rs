//! Per-server MCP connection state, so a configured server is never just absent:
//! it is connecting, ready, or failed, and the model is told which.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use async_trait::async_trait;
use oxio_core::{Ctx, Result, SharedTools, Tool, ToolOutput, ToolSpec};
use serde_json::{json, Value};

#[derive(Clone, Debug, PartialEq)]
pub enum ServerState {
    Connecting { since: Instant },
    Ready { tools: Vec<String> },
    Failed { error: String },
}

#[derive(Clone, Default)]
pub struct McpState(Arc<Mutex<BTreeMap<String, ServerState>>>);

impl McpState {
    pub fn connecting(&self, name: &str) {
        self.put(
            name,
            ServerState::Connecting {
                since: Instant::now(),
            },
        );
    }

    pub fn finish(
        &self,
        name: &str,
        outcome: &std::result::Result<usize, String>,
        tools: &SharedTools,
    ) {
        let state = match outcome {
            Ok(_) => {
                let prefix = format!("{name}__");
                let mut names: Vec<String> = tools
                    .read()
                    .expect("tools lock")
                    .keys()
                    .filter(|k| k.starts_with(&prefix))
                    .cloned()
                    .collect();
                names.sort();
                ServerState::Ready { tools: names }
            }
            Err(e) => ServerState::Failed { error: e.clone() },
        };
        self.put(name, state);
    }

    pub fn remove(&self, name: &str) {
        self.0.lock().expect("mcp state lock").remove(name);
    }

    pub fn snapshot(&self) -> BTreeMap<String, ServerState> {
        self.0.lock().expect("mcp state lock").clone()
    }

    pub fn is_settled(&self) -> bool {
        !self
            .snapshot()
            .values()
            .any(|s| matches!(s, ServerState::Connecting { .. }))
    }

    pub async fn wait_settled(&self, timeout: Duration) {
        let end = Instant::now() + timeout;
        while !self.is_settled() && Instant::now() < end {
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    }

    /// One line per server, for the system prompt and the `mcp_status` tool.
    pub fn summary(&self) -> String {
        self.snapshot()
            .iter()
            .map(|(name, s)| format!("- {name}: {}", describe(s)))
            .collect::<Vec<_>>()
            .join("\n")
    }

    /// Why `tool` is not callable when it belongs to a configured server.
    pub fn explain(&self, tool: &str) -> Option<String> {
        let snap = self.snapshot();
        let (name, state) = snap
            .iter()
            .find(|(name, _)| tool.starts_with(&format!("{name}__")))?;
        Some(match state {
            ServerState::Connecting { since } => format!(
                "MCP server '{name}' is still connecting ({}s). Retry shortly.",
                since.elapsed().as_secs()
            ),
            ServerState::Ready { tools } => format!(
                "MCP server '{name}' is connected but has no tool '{tool}'. Its tools: {}.",
                tools.join(", ")
            ),
            ServerState::Failed { error } => format!(
                "MCP server '{name}' failed to connect: {error}. It is not retried; `/mcp connect {name}` retries."
            ),
        })
    }

    fn put(&self, name: &str, state: ServerState) {
        self.0
            .lock()
            .expect("mcp state lock")
            .insert(name.to_string(), state);
    }
}

fn describe(s: &ServerState) -> String {
    match s {
        ServerState::Connecting { since } => {
            format!("connecting ({}s)", since.elapsed().as_secs())
        }
        ServerState::Ready { tools } if tools.is_empty() => "ready, no tools".into(),
        ServerState::Ready { tools } => format!("ready, tools: {}", tools.join(", ")),
        ServerState::Failed { error } => format!("failed: {error}"),
    }
}

pub struct McpStatusTool(pub McpState);

#[async_trait]
impl Tool for McpStatusTool {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "mcp_status".into(),
            description: "Live state of each configured MCP server: connecting, ready (with its tool names) or failed (with the error).".into(),
            input_schema: json!({ "type": "object", "properties": {} }),
        }
    }

    async fn call(&self, _input: Value, _ctx: &Ctx) -> Result<ToolOutput> {
        let s = self.0.summary();
        Ok(ToolOutput::ok(if s.is_empty() {
            "No MCP servers are configured.".to_string()
        } else {
            s
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use std::sync::RwLock;

    struct Named(&'static str);

    #[async_trait]
    impl Tool for Named {
        fn spec(&self) -> ToolSpec {
            ToolSpec {
                name: self.0.into(),
                description: String::new(),
                input_schema: json!({}),
            }
        }
        async fn call(&self, _: Value, _: &Ctx) -> Result<ToolOutput> {
            Ok(ToolOutput::ok(""))
        }
    }

    fn tools(names: &[&'static str]) -> SharedTools {
        let mut m: HashMap<String, Arc<dyn Tool>> = HashMap::new();
        for n in names {
            m.insert(n.to_string(), Arc::new(Named(n)));
        }
        Arc::new(RwLock::new(m))
    }

    #[test]
    fn explains_each_state_and_ignores_unrelated_names() {
        let st = McpState::default();
        st.connecting("rag");
        assert!(st
            .explain("rag__search")
            .unwrap()
            .contains("still connecting"));
        assert!(!st.is_settled());

        let reg = tools(&["rag__search", "rag__media", "read_file"]);
        st.finish("rag", &Ok(2), &reg);
        assert!(st.is_settled());
        assert_eq!(
            st.snapshot()["rag"],
            ServerState::Ready {
                tools: vec!["rag__media".into(), "rag__search".into()]
            }
        );
        assert!(st
            .explain("rag__nope")
            .unwrap()
            .contains("rag__media, rag__search"));

        st.finish("web", &Err("connection refused".into()), &reg);
        let why = st.explain("web__fetch").unwrap();
        assert!(why.contains("failed to connect: connection refused"));

        assert_eq!(st.explain("read_file"), None);
        assert_eq!(st.explain("ragx__search"), None);
        st.remove("web");
        assert_eq!(st.explain("web__fetch"), None);
    }

    #[tokio::test]
    async fn status_tool_reports_every_server() {
        let st = McpState::default();
        st.connecting("a");
        st.finish("b", &Err("boom".into()), &tools(&[]));
        let out = McpStatusTool(st)
            .call(json!({}), &Ctx::default())
            .await
            .unwrap();
        assert!(out.content.contains("- a: connecting"));
        assert!(out.content.contains("- b: failed: boom"));
    }
}
