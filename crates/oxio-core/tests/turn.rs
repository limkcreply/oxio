//! Proof-of-life: one full turn drives Start -> Model -> Tool -> Model -> End,
//! firing hooks in order, through the network-free stub provider + echo tool.

use std::sync::{Arc, Mutex};

use std::time::Duration;

use async_trait::async_trait;
use oxio_core::testkit::{EchoTool, FailTool, SlowProvider, StubProvider};
use oxio_core::traits::{Observer, StreamSink};
use oxio_core::{Ctx, Hook, Kernel, NullSink, OxioError, Registry, StreamEvent, TurnState};

/// Records the order hooks fire in.
struct Recorder(Arc<Mutex<Vec<Hook>>>);

#[async_trait]
impl Observer for Recorder {
    async fn on_event(&self, hook: Hook, _state: &TurnState) {
        self.0.lock().unwrap().push(hook);
    }
}

/// Collects streamed events forwarded by the kernel.
struct CollectSink(Arc<Mutex<Vec<StreamEvent>>>);

#[async_trait]
impl StreamSink for CollectSink {
    async fn send(&self, ev: StreamEvent) {
        self.0.lock().unwrap().push(ev);
    }
}

#[tokio::test]
async fn full_turn_drives_all_phases() {
    let log = Arc::new(Mutex::new(Vec::new()));

    let events = Arc::new(Mutex::new(Vec::new()));

    let mut reg = Registry::new();
    reg.add_provider(Arc::new(StubProvider::new("echo")));
    reg.add_tool(Arc::new(EchoTool));
    reg.add_observer(Arc::new(Recorder(log.clone())));

    let kernel = Kernel::new(reg, "stub-model");
    let ctx = Ctx::default();
    let sink = CollectSink(events.clone());
    let outcome = kernel
        .run_turn("hello", &ctx, &sink)
        .await
        .expect("turn runs");

    // Final assistant text arrives after the tool round-trip.
    assert_eq!(outcome.text, "done: tool result received");
    // Usage accumulates across both model calls (4 + 5).
    assert_eq!(outcome.usage.output_tokens, 9);
    assert_eq!(outcome.usage.input_tokens, 18);

    // The tool result is in the transcript.
    assert!(outcome.messages.iter().any(|m| m.as_text() == "echo: ping"));

    // The streaming path forwarded events to the sink (deltas + a terminal Done).
    let evs = events.lock().unwrap();
    assert!(
        evs.iter().any(|e| matches!(e, StreamEvent::TextDelta(_))),
        "should stream text deltas"
    );
    assert!(
        evs.iter().any(|e| matches!(e, StreamEvent::Done { .. })),
        "should emit a terminal Done"
    );
    // The kernel surfaces tool dispatch as an out-of-band Notice so the terminal is
    // never dead while a tool runs (UI/UX live-surfacing, dim 2/4).
    assert!(
        evs.iter()
            .any(|e| matches!(e, StreamEvent::Notice { text, .. } if text.contains("echo"))),
        "should surface the tool dispatch as a Notice"
    );

    let hooks = log.lock().unwrap().clone();
    for expected in [Hook::PreTurn, Hook::PreTool, Hook::PostTool, Hook::PostTurn] {
        assert!(hooks.contains(&expected), "missing hook {expected:?}");
    }
    // PreModel fires twice: before the tool call, and after the tool result.
    assert!(
        hooks.iter().filter(|h| **h == Hook::PreModel).count() >= 2,
        "model should be called at least twice"
    );
    // PreTurn is first.
    assert_eq!(hooks.first(), Some(&Hook::PreTurn));
}

#[tokio::test]
async fn cancelled_ctx_aborts() {
    let mut reg = Registry::new();
    reg.add_provider(Arc::new(StubProvider::new("echo")));
    reg.add_tool(Arc::new(EchoTool));
    let kernel = Kernel::new(reg, "stub-model");

    let ctx = Ctx::default();
    ctx.cancel.cancel(); // pre-cancel

    let err = kernel.run_turn("hi", &ctx, &NullSink).await.unwrap_err();
    assert!(matches!(err, OxioError::Cancelled));
}

#[tokio::test]
async fn tool_failure_is_fed_back_not_fatal() {
    let mut reg = Registry::new();
    reg.add_provider(Arc::new(StubProvider::new("echo")));
    reg.add_tool(Arc::new(FailTool)); // registered as "echo" - the stub calls it
    let kernel = Kernel::new(reg, "stub-model");

    let outcome = kernel
        .run_turn("hi", &Ctx::default(), &NullSink)
        .await
        .expect("turn survives a tool error");

    // The tool error was fed back into the transcript...
    assert!(outcome
        .messages
        .iter()
        .any(|m| m.as_text().contains("boom")));
    // ...and the model still produced its final answer.
    assert_eq!(outcome.text, "done: tool result received");
}

#[tokio::test]
async fn deadline_times_out_a_slow_provider() {
    let mut reg = Registry::new();
    reg.add_provider(Arc::new(SlowProvider {
        delay: Duration::from_secs(10),
    }));
    let kernel = Kernel::new(reg, "slow");

    let ctx = Ctx::default().with_deadline(Duration::from_millis(50));
    let err = kernel.run_turn("hi", &ctx, &NullSink).await.unwrap_err();
    assert!(matches!(err, OxioError::Timeout));
}

struct SeesTools {
    inner: StubProvider,
    seen: Arc<Mutex<Vec<Vec<String>>>>,
}

#[async_trait]
impl oxio_core::traits::Provider for SeesTools {
    fn name(&self) -> &str {
        "sees-tools"
    }
    async fn complete(
        &self,
        req: oxio_core::Request,
        ctx: &Ctx,
    ) -> oxio_core::Result<oxio_core::Response> {
        let mut names: Vec<String> = req.tools.iter().map(|t| t.name.clone()).collect();
        names.sort();
        self.seen.lock().unwrap().push(names);
        self.inner.complete(req, ctx).await
    }
}

struct Named(&'static str);

#[async_trait]
impl oxio_core::traits::Tool for Named {
    fn spec(&self) -> oxio_core::ToolSpec {
        oxio_core::ToolSpec {
            name: self.0.into(),
            description: String::new(),
            input_schema: serde_json::json!({}),
        }
    }
    async fn call(
        &self,
        _: serde_json::Value,
        _: &Ctx,
    ) -> oxio_core::Result<oxio_core::ToolOutput> {
        Ok(oxio_core::ToolOutput::ok("ok"))
    }
}

/// Stands in for an MCP server that finishes connecting while a turn is running.
struct ConnectsLate(oxio_core::SharedTools);

#[async_trait]
impl oxio_core::traits::Tool for ConnectsLate {
    fn spec(&self) -> oxio_core::ToolSpec {
        Named("echo").spec()
    }
    async fn call(
        &self,
        _: serde_json::Value,
        _: &Ctx,
    ) -> oxio_core::Result<oxio_core::ToolOutput> {
        Registry::swap_server_tools(&self.0, "late__", vec![Arc::new(Named("late__search"))]);
        Ok(oxio_core::ToolOutput::ok("connected"))
    }
}

#[tokio::test]
async fn a_tool_added_mid_turn_is_offered_on_the_next_model_call() {
    let seen = Arc::new(Mutex::new(Vec::new()));
    let mut reg = Registry::new();
    reg.add_provider(Arc::new(SeesTools {
        inner: StubProvider::new("echo"),
        seen: seen.clone(),
    }));
    let handle = reg.tools_handle();
    reg.add_tool(Arc::new(ConnectsLate(handle)));
    let kernel = Kernel::new(reg, "stub-model");

    kernel
        .run_turn("hi", &Ctx::default(), &NullSink)
        .await
        .unwrap();

    let seen = seen.lock().unwrap();
    assert_eq!(seen.len(), 2);
    assert_eq!(seen[0], ["echo"]);
    assert_eq!(seen[1], ["echo", "late__search"]);
}

/// Stands in for the user typing while the stub's tool call runs.
struct TypesWhileRunning;

#[async_trait]
impl oxio_core::Tool for TypesWhileRunning {
    fn spec(&self) -> oxio_core::ToolSpec {
        oxio_core::ToolSpec {
            name: "echo".into(),
            description: "echo".into(),
            input_schema: serde_json::json!({"type": "object"}),
        }
    }

    fn kind(&self) -> oxio_core::ToolKind {
        oxio_core::ToolKind::Read
    }

    async fn call(
        &self,
        _input: serde_json::Value,
        ctx: &Ctx,
    ) -> oxio_core::Result<oxio_core::ToolOutput> {
        if let Some(inbox) = &ctx.inbox {
            inbox
                .lock()
                .unwrap()
                .push(oxio_core::Inbound::User("use tabs, not spaces".into()));
        }
        Ok(oxio_core::ToolOutput::ok("echo: ping"))
    }
}

#[tokio::test]
async fn a_message_sent_mid_turn_reaches_the_model_at_the_next_step() {
    let mut reg = Registry::new();
    reg.add_provider(Arc::new(StubProvider::new("echo")));
    reg.add_tool(Arc::new(TypesWhileRunning));
    let kernel = Kernel::new(reg, "stub-model");
    let inbox = oxio_core::Inbox::default();
    let ctx = Ctx::default().with_inbox(inbox.clone());
    let events = Arc::new(Mutex::new(Vec::new()));

    let outcome = kernel
        .run_turn("hello", &ctx, &CollectSink(events.clone()))
        .await
        .expect("turn runs");

    let wrapped = oxio_core::kernel::mid_turn_message("use tabs, not spaces");
    assert_eq!(
        wrapped,
        "The user sent a new message while you were working:\nuse tabs, not spaces\n\n\
Address the message above as you continue this turn."
    );
    let at = |pred: &dyn Fn(&oxio_core::Message) -> bool| {
        outcome.messages.iter().position(pred).unwrap()
    };
    let tool_result = at(&|m| m.as_text() == "echo: ping");
    let inserted = at(&|m| m.role == oxio_core::Role::User && m.as_text() == wrapped);
    let final_answer = outcome.messages.len() - 1;
    assert!(tool_result < inserted && inserted < final_answer);
    assert!(inbox.lock().unwrap().is_empty());
    assert!(events
        .lock()
        .unwrap()
        .iter()
        .any(|e| matches!(e, StreamEvent::UserMessageArrived(t) if t == "use tabs, not spaces")));
}

#[tokio::test]
async fn no_inbox_means_nothing_is_inserted() {
    let mut reg = Registry::new();
    reg.add_provider(Arc::new(StubProvider::new("echo")));
    reg.add_tool(Arc::new(TypesWhileRunning));
    let kernel = Kernel::new(reg, "stub-model");
    let outcome = kernel
        .run_turn("hello", &Ctx::default(), &NullSink)
        .await
        .expect("turn runs");
    assert_eq!(
        outcome
            .messages
            .iter()
            .filter(|m| m.role == oxio_core::Role::User)
            .count(),
        1
    );
}

#[tokio::test]
async fn bare_mode_delivers_the_mid_turn_message_exactly_as_typed() {
    let mut reg = Registry::new();
    reg.add_provider(Arc::new(StubProvider::new("echo")));
    reg.add_tool(Arc::new(TypesWhileRunning));
    let kernel = Kernel::new(reg, "stub-model").with_bare_mid_turn(true);
    let ctx = Ctx::default().with_inbox(oxio_core::Inbox::default());
    let outcome = kernel
        .run_turn("hello", &ctx, &NullSink)
        .await
        .expect("turn runs");
    let users: Vec<String> = outcome
        .messages
        .iter()
        .filter(|m| m.role == oxio_core::Role::User)
        .map(|m| m.as_text())
        .collect();
    assert_eq!(users, ["hello", "use tabs, not spaces"]);
}
