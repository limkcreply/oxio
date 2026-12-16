//! The registry holds every installed extension. Populated at startup, read by
//! the kernel during a turn. Modules never see each other - they only add here.

use std::collections::HashMap;
use std::sync::{Arc, RwLock};

use crate::kernel::Hook;
use crate::traits::{Module, Observer, Provider, Tool, Transformer};

/// The live tool map, shared behind a lock so a module can update its own tools at
/// runtime (e.g. an MCP server sending `tools/list_changed`) while the kernel reads
/// the current set at the start of each turn. Registration is still startup-time via
/// `add_tool`; runtime swaps go through [`Registry::swap_server_tools`].
pub type SharedTools = Arc<RwLock<HashMap<String, Arc<dyn Tool>>>>;

/// Explains a call to a tool that is not registered (e.g. its MCP server is still
/// connecting), or `None` for a plain unknown tool.
pub type UnknownToolHint = Arc<dyn Fn(&str) -> Option<String> + Send + Sync>;

#[derive(Default)]
pub struct Registry {
    pub(crate) providers: Vec<Arc<dyn Provider>>,
    pub(crate) tools: SharedTools,
    pub(crate) observers: Vec<Arc<dyn Observer>>,
    pub(crate) transformers: Vec<(Hook, Arc<dyn Transformer>)>,
    pub(crate) unknown_tool_hint: Option<UnknownToolHint>,
}

impl Registry {
    pub fn new() -> Self {
        Self::default()
    }

    /// Providers form the fallback chain in registration order (first = primary).
    pub fn add_provider(&mut self, p: Arc<dyn Provider>) -> &mut Self {
        self.providers.push(p);
        self
    }

    pub fn add_tool(&mut self, t: Arc<dyn Tool>) -> &mut Self {
        self.tools
            .write()
            .expect("tools lock")
            .insert(t.spec().name, t);
        self
    }

    /// A clonable handle to the live tool map, for a module that updates its tools at
    /// runtime. Holding it lets that module call [`Registry::swap_server_tools`].
    pub fn tools_handle(&self) -> SharedTools {
        Arc::clone(&self.tools)
    }

    /// Replace all tools whose name starts with `prefix` with `tools` (used when an MCP
    /// server re-advertises after `tools/list_changed`). Atomic under the write lock; the
    /// kernel's next turn sees the new set. A no-op-safe operation on any handle.
    pub fn swap_server_tools(map: &SharedTools, prefix: &str, tools: Vec<Arc<dyn Tool>>) {
        let mut g = map.write().expect("tools lock");
        g.retain(|name, _| !name.starts_with(prefix));
        for t in tools {
            g.insert(t.spec().name, t);
        }
    }

    pub fn add_observer(&mut self, o: Arc<dyn Observer>) -> &mut Self {
        self.observers.push(o);
        self
    }

    /// Register a transformer to run at a specific [`Hook`].
    pub fn add_transformer(&mut self, hook: Hook, t: Arc<dyn Transformer>) -> &mut Self {
        self.transformers.push((hook, t));
        self
    }

    pub fn set_unknown_tool_hint(&mut self, hint: UnknownToolHint) -> &mut Self {
        self.unknown_tool_hint = Some(hint);
        self
    }

    pub(crate) fn explain_unknown_tool(&self, name: &str) -> String {
        self.unknown_tool_hint
            .as_ref()
            .and_then(|h| h(name))
            .unwrap_or_else(|| format!("unknown tool '{name}'"))
    }

    /// Install a feature module (which adds its own providers/tools/etc.).
    pub fn install(&mut self, module: Box<dyn Module>) -> &mut Self {
        module.register(self);
        self
    }

    pub(crate) fn tool(&self, name: &str) -> Option<Arc<dyn Tool>> {
        self.tools.read().expect("tools lock").get(name).cloned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unknown_tool_uses_the_hint_then_falls_back() {
        let mut reg = Registry::new();
        assert_eq!(reg.explain_unknown_tool("x__y"), "unknown tool 'x__y'");
        reg.set_unknown_tool_hint(Arc::new(|n: &str| {
            n.starts_with("rag__")
                .then(|| "rag is still connecting".to_string())
        }));
        assert_eq!(
            reg.explain_unknown_tool("rag__search"),
            "rag is still connecting"
        );
        assert_eq!(reg.explain_unknown_tool("other"), "unknown tool 'other'");
    }
}
