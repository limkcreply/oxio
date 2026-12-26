//! `oxio --stream-json`: the agent without its terminal screen, for editor panels.
//! One JSON object per line in each direction.
//!
//! In:  `{"type":"prompt","text":..,"files":[path,..]}` (`files` optional),
//!      `{"type":"approve","id":N,"decision":"once|deny"}`,
//!      `{"type":"answer","id":N,"text":..|null}`, `{"type":"cancel"}`
//! Out: `ready`, `text`, `thinking`, `notice`, `agent`, `usage`, `approval`, `question`,
//!      `turn_end`, `error`

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use config::Config;
use oxio_core::{Ctx, NoticeLevel, StreamEvent, StreamSink};
use safety::{ApprovalRequest, Approver, Decision};
use serde_json::{json, Value};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::sync::{mpsc, oneshot};

type Out = mpsc::UnboundedSender<Value>;
type Pending = Arc<Mutex<HashMap<u64, oneshot::Sender<Decision>>>>;

fn level(l: NoticeLevel) -> &'static str {
    match l {
        NoticeLevel::Progress => "progress",
        NoticeLevel::Info => "info",
        NoticeLevel::Warn => "warn",
    }
}

fn event_json(ev: &StreamEvent) -> Option<Value> {
    match ev {
        StreamEvent::TextDelta(t) => Some(json!({"type": "text", "text": t})),
        StreamEvent::ThinkingDelta(t) => Some(json!({"type": "thinking", "text": t})),
        StreamEvent::Notice { level: l, text } => {
            Some(json!({"type": "notice", "level": level(*l), "text": text}))
        }
        StreamEvent::AgentActivity {
            agent,
            level: l,
            text,
        } => Some(json!({"type": "agent", "agent": agent, "level": level(*l), "text": text})),
        StreamEvent::Done { usage, .. } => Some(json!({
            "type": "usage",
            "input": usage.input_tokens,
            "output": usage.output_tokens,
            "cache_read": usage.cache_read_tokens,
        })),
        StreamEvent::ToolCallDelta { .. } => None,
    }
}

// The safety gate lets every yes through for one call only, so a panel offers allow or deny.
fn decision(s: &str) -> Option<Decision> {
    match s {
        "once" => Some(Decision::Once),
        "deny" => Some(Decision::Deny),
        _ => None,
    }
}

struct JsonSink(Out);

#[async_trait]
impl StreamSink for JsonSink {
    async fn send(&self, ev: StreamEvent) {
        if let Some(v) = event_json(&ev) {
            let _ = self.0.send(v);
        }
    }
}

struct PanelApprover {
    out: Out,
    pending: Pending,
    next: AtomicU64,
}

#[async_trait]
impl Approver for PanelApprover {
    async fn approve(&self, req: &ApprovalRequest) -> Decision {
        let id = self.next.fetch_add(1, Ordering::Relaxed) + 1;
        let (tx, rx) = oneshot::channel();
        self.pending.lock().unwrap().insert(id, tx);
        let diff: Vec<Value> = tools::diff_preview(&req.tool, &req.input)
            .into_iter()
            .map(|(kind, line)| json!([kind.to_string(), line]))
            .collect();
        let _ = self.out.send(json!({
            "type": "approval",
            "id": id,
            "tool": req.tool,
            "summary": req.summary,
            "diff": diff,
        }));
        // The panel closing drops the sender, which refuses the call.
        rx.await.unwrap_or(Decision::Deny)
    }

    fn mode(&self) -> &'static str {
        "panel"
    }
}

pub async fn run_stream_json(cfg: &Config) -> anyhow::Result<()> {
    let (out, mut out_rx) = mpsc::unbounded_channel::<Value>();
    let writer = tokio::spawn(async move {
        let mut stdout = tokio::io::stdout();
        while let Some(v) = out_rx.recv().await {
            let line = format!("{v}\n");
            if stdout.write_all(line.as_bytes()).await.is_err() {
                break;
            }
            let _ = stdout.flush().await;
        }
    });

    let pending: Pending = Arc::default();
    let approver = Arc::new(PanelApprover {
        out: out.clone(),
        pending: pending.clone(),
        next: AtomicU64::new(0),
    });
    // Without an ask channel, ask_user_question reads stdin, which here carries the protocol.
    let (ask_tx, mut ask_rx) = mpsc::unbounded_channel::<crate::AskRequest>();
    let mut questions: HashMap<u64, oneshot::Sender<Option<String>>> = HashMap::new();
    let mut next_question = 0u64;
    let kernel = match crate::build_kernel(cfg, approver, Some(ask_tx), None).await {
        Ok((kernel, ..)) => Arc::new(kernel),
        Err(e) => {
            let _ = out.send(json!({"type": "error", "message": e.to_string()}));
            drop(out);
            let _ = writer.await;
            return Ok(());
        }
    };
    let (provider, model) = cfg
        .primary()
        .map(|(name, pc)| (name.to_string(), pc.model.clone().unwrap_or_default()))
        .unwrap_or_default();
    let _ = out.send(json!({"type": "ready", "provider": provider, "model": model}));

    let mut lines = BufReader::new(tokio::io::stdin()).lines();
    let (done_tx, mut done_rx) = mpsc::unbounded_channel::<()>();
    let mut cancel = None;
    let mut input_open = true;
    loop {
        tokio::select! {
            line = lines.next_line(), if input_open => {
                let Ok(Some(line)) = line else {
                    // Input closed: let a running turn finish its answer, then exit.
                    input_open = false;
                    if cancel.is_none() {
                        break;
                    }
                    continue;
                };
                if line.trim().is_empty() {
                    continue;
                }
                let msg: Value = match serde_json::from_str(&line) {
                    Ok(v) => v,
                    Err(e) => {
                        let _ = out.send(json!({"type": "error", "message": format!("bad input line: {e}")}));
                        continue;
                    }
                };
                match msg["type"].as_str().unwrap_or("") {
                    "prompt" => {
                        let mut text = msg["text"].as_str().unwrap_or("").to_string();
                        let files: Vec<String> = msg["files"]
                            .as_array()
                            .map(|a| a.iter().filter_map(|f| f.as_str().map(str::to_string)).collect())
                            .unwrap_or_default();
                        if text.trim().is_empty() && files.is_empty() {
                            continue;
                        }
                        if cancel.is_some() {
                            let _ = out.send(json!({"type": "error", "message": "a turn is already running"}));
                            continue;
                        }
                        if !files.is_empty() {
                            let (with_files, report) = crate::intake::attach(&files, &text);
                            for line in report {
                                let _ = out.send(json!({"type": "notice", "level": "info", "text": line}));
                            }
                            text = with_files;
                        }
                        let ctx = Ctx::default().with_progress(Arc::new(JsonSink(out.clone())));
                        cancel = Some(ctx.cancel.clone());
                        let (k, o, done) = (kernel.clone(), out.clone(), done_tx.clone());
                        tokio::spawn(async move {
                            let sink = JsonSink(o.clone());
                            let result = k.run_turn(text, &ctx, &sink).await;
                            let error = result.err().map(|e| e.to_string());
                            let _ = o.send(json!({"type": "turn_end", "error": error}));
                            let _ = done.send(());
                        });
                    }
                    "approve" => {
                        let id = msg["id"].as_u64().unwrap_or(0);
                        let tx = pending.lock().unwrap().remove(&id);
                        match (tx, msg["decision"].as_str().and_then(decision)) {
                            (Some(tx), Some(d)) => {
                                let _ = tx.send(d);
                            }
                            _ => {
                                let _ = out.send(json!({"type": "error", "message": format!("no pending approval {id} or bad decision")}));
                            }
                        }
                    }
                    "answer" => {
                        let id = msg["id"].as_u64().unwrap_or(0);
                        match questions.remove(&id) {
                            Some(tx) => {
                                let _ = tx.send(msg["text"].as_str().map(str::to_string));
                            }
                            None => {
                                let _ = out.send(json!({"type": "error", "message": format!("no pending question {id}")}));
                            }
                        }
                    }
                    "cancel" => {
                        if let Some(c) = &cancel {
                            c.cancel();
                        }
                    }
                    other => {
                        let _ = out.send(json!({"type": "error", "message": format!("unknown input type '{other}'")}));
                    }
                }
            }
            Some(req) = ask_rx.recv() => {
                next_question += 1;
                questions.insert(next_question, req.resp);
                let _ = out.send(json!({
                    "type": "question",
                    "id": next_question,
                    "question": req.question,
                    "options": req.options,
                }));
            }
            Some(()) = done_rx.recv() => {
                cancel = None;
                if !input_open {
                    break;
                }
            }
        }
    }
    drop(kernel);
    drop(out);
    let _ = tokio::time::timeout(std::time::Duration::from_secs(2), writer).await;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use oxio_core::{Message, Role, StopReason, Usage};

    #[test]
    fn events_map_to_the_documented_line_types() {
        let text = event_json(&StreamEvent::TextDelta("hi".into())).unwrap();
        assert_eq!(text, json!({"type": "text", "text": "hi"}));
        let notice = event_json(&StreamEvent::Notice {
            level: NoticeLevel::Warn,
            text: "  ✗ read a.rs".into(),
        })
        .unwrap();
        assert_eq!(notice["level"], "warn");
        let done = event_json(&StreamEvent::Done {
            stop_reason: StopReason::EndTurn,
            usage: Usage {
                input_tokens: 10,
                output_tokens: 3,
                ..Default::default()
            },
            message: Message::text(Role::Assistant, "full answer"),
        })
        .unwrap();
        assert_eq!(done["type"], "usage");
        assert!(done.get("message").is_none());
        assert!(event_json(&StreamEvent::ToolCallDelta {
            id: "1".into(),
            name: "read_file".into(),
            arguments_delta: "{".into(),
        })
        .is_none());
    }

    #[test]
    fn only_known_decisions_are_accepted() {
        assert!(matches!(decision("once"), Some(Decision::Once)));
        assert!(matches!(decision("deny"), Some(Decision::Deny)));
        assert!(decision("session").is_none());
        assert!(decision("yes").is_none());
    }
}
