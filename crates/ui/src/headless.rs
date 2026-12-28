//! `oxio --stream-json`: the agent without its terminal screen, for editor panels.
//! One JSON object per line in each direction.
//!
//! In:  `{"type":"prompt","text":..,"files":[path,..],"steer":bool}` (`files`, `steer` optional),
//!      `{"type":"approve","id":N,"decision":"once|deny"}`,
//!      `{"type":"answer","id":N,"text":..|null}`, `{"type":"cancel"}`, `{"type":"stop","id":N}`,
//!      `{"type":"mode","mode":"manual|auto"}`
//! Out: `ready`, `text`, `thinking`, `notice`, `agent`, `usage`, `approval`, `question`,
//!      `user_arrived`, `tasks`, `task_done`, `mode`, `history`, `model`, `updated`, `turn_end`,
//!      `error`
//!
//! A prompt sent while a turn runs joins that turn at its next step, and `user_arrived`
//! reports the moment it does. `steer` marks a prompt the panel has not shown yet: if no
//! turn is running by the time it lands, it starts one and `user_arrived` still reports it.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use config::Config;
use oxio_core::{Ctx, Inbound, Inbox, Kernel, NoticeLevel, StreamEvent, StreamSink};
use safety::{ApprovalRequest, Approver, Decision};
use serde_json::{json, Value};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::sync::{mpsc, oneshot};
use tokio_util::sync::CancellationToken;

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
        StreamEvent::UserMessageArrived(t) => Some(json!({"type": "user_arrived", "text": t})),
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

fn mode_name(auto: &Option<Arc<std::sync::atomic::AtomicBool>>) -> &'static str {
    match auto {
        Some(a) if a.load(Ordering::SeqCst) => "auto",
        Some(_) => "manual",
        None => "deny",
    }
}

fn history_json(msgs: &[oxio_core::Message]) -> Vec<Value> {
    use oxio_core::Role;
    const MID_TURN: &str = "The user sent a new message while you were working:\n";
    const MID_TURN_END: &str = "\n\nAddress the message above as you continue this turn.";
    msgs.iter()
        .filter_map(|m| {
            let text = m.as_text();
            if text.trim().is_empty() {
                return None;
            }
            match m.role {
                Role::User if text.starts_with("[Automatic notice from oxio") => {
                    Some(json!({"role": "notice", "text": text}))
                }
                Role::User => {
                    let typed = text
                        .strip_prefix(MID_TURN)
                        .map(|t| t.strip_suffix(MID_TURN_END).unwrap_or(t).to_string())
                        .unwrap_or(text);
                    Some(json!({"role": "user", "text": typed}))
                }
                Role::Assistant => Some(json!({"role": "assistant", "text": text})),
                _ => None,
            }
        })
        .collect()
}

/// Shows the finished task in the panel now and returns the notice for the model.
fn announce(out: &Out, td: &tools::TaskDone) -> String {
    let (text, line) = crate::task_notice(td);
    let _ = out.send(json!({"type": "task_done", "id": td.id, "label": td.label, "line": line}));
    text
}

fn spawn_turn(
    kernel: &Arc<Kernel>,
    out: &Out,
    done: &mpsc::UnboundedSender<()>,
    text: String,
) -> (CancellationToken, Inbox) {
    let inbox = Inbox::default();
    let ctx = Ctx::default()
        .with_progress(Arc::new(JsonSink(out.clone())))
        .with_inbox(inbox.clone());
    let cancel = ctx.cancel.clone();
    let (k, o, done) = (kernel.clone(), out.clone(), done.clone());
    tokio::spawn(async move {
        let sink = JsonSink(o.clone());
        let result = k.run_turn(text, &ctx, &sink).await;
        let stop = match &result {
            Ok(outcome) if outcome.hit_step_limit => "step_limit",
            Ok(_) => "done",
            Err(oxio_core::OxioError::Cancelled) => "cancelled",
            Err(_) => "error",
        };
        let error = result.err().map(|e| e.to_string());
        let _ = o.send(json!({"type": "turn_end", "error": error, "stop": stop}));
        let _ = done.send(());
    });
    (cancel, inbox)
}

pub async fn run_stream_json(
    cfg: &Config,
    continue_session: bool,
    resume: Option<String>,
) -> anyhow::Result<()> {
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
    let (task_tx, mut task_rx) = mpsc::unbounded_channel::<tools::TaskDone>();
    let mut shown_tasks: Vec<u64> = Vec::new();
    let mut tick = tokio::time::interval(std::time::Duration::from_secs(1));
    let mut follow = crate::ConfigFollow::new(cfg);
    let mut binary = crate::BinaryWatch::new();
    let (approver, auto) = crate::approver_for(cfg, approver);
    let (kernel, tasks, session, slot, effort) =
        match crate::build_kernel(cfg, approver, Some(ask_tx), None).await {
            Ok((kernel, session, _, _, ctl)) => {
                ctl.tasks.on_finished(task_tx);
                (
                    Arc::new(kernel),
                    ctl.tasks,
                    session,
                    ctl.provider,
                    ctl.effort,
                )
            }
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
    let _ = out.send(json!({"type": "ready", "provider": provider, "model": model, "approval": crate::approval_mode(cfg), "mode": mode_name(&auto)}));
    if continue_session || resume.is_some() {
        // Bare --resume opens a picker on stdin, which here carries the protocol.
        let loaded = if resume.as_deref() == Some("") {
            Err("--resume needs a session id with --stream-json".to_string())
        } else {
            crate::apply_resume(&session, continue_session, &resume)
        };
        match loaded {
            Ok(()) => {
                let _ = out.send(
                    json!({"type": "history", "messages": history_json(&session.snapshot())}),
                );
            }
            Err(e) => {
                let _ = out.send(json!({"type": "error", "message": format!("{e}, starting a new conversation")}));
            }
        }
    }

    let mut lines = BufReader::new(tokio::io::stdin()).lines();
    let (done_tx, mut done_rx) = mpsc::unbounded_channel::<()>();
    let mut cancel = None;
    let mut inbox: Option<Inbox> = None;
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
                        if let (Some(_), Some(waiting)) = (&cancel, &inbox) {
                            // Files are read and images expanded when a turn starts, so they
                            // cannot join one that is already running.
                            if !files.is_empty() {
                                let _ = out.send(json!({"type": "error", "message": "a message with files cannot join a running turn; send it after turn_end"}));
                                continue;
                            }
                            waiting.lock().unwrap().push(Inbound::User(text));
                            continue;
                        }
                        // A steer message was typed during a turn that has since ended, so the
                        // panel has not shown it yet.
                        if msg["steer"].as_bool().unwrap_or(false) {
                            let _ = out.send(json!({"type": "user_arrived", "text": text}));
                        }
                        if !files.is_empty() {
                            let (with_files, report) = crate::intake::attach(&files, &text);
                            for line in report {
                                let _ = out.send(json!({"type": "notice", "level": "info", "text": line}));
                            }
                            text = with_files;
                        }
                        let (c, i) = spawn_turn(&kernel, &out, &done_tx, text);
                        cancel = Some(c);
                        inbox = Some(i);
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
                    "mode" => match (&auto, msg["mode"].as_str()) {
                        (Some(a), Some(m @ ("manual" | "auto"))) => {
                            a.store(m == "auto", Ordering::SeqCst);
                            let _ = out.send(json!({"type": "mode", "mode": m}));
                        }
                        (None, _) => {
                            let _ = out.send(json!({"type": "error", "message": "approval is deny for this session, there is no Manual/Auto switch"}));
                        }
                        _ => {
                            let _ = out.send(json!({"type": "error", "message": "mode must be manual or auto"}));
                        }
                    },
                    "effort" => {
                        let level = msg["level"].as_str().unwrap_or("default");
                        let _ = out.send(match crate::set_effort(&effort, level) {
                            Ok(text) => json!({"type": "notice", "level": "info", "text": text}),
                            Err(e) => json!({"type": "error", "message": e}),
                        });
                    }
                    "stop" => {
                        let id = msg["id"].as_u64().unwrap_or(0);
                        let outcome = tasks.stop(id);
                        let kind = match outcome {
                            tools::StopOutcome::Stopped | tools::StopOutcome::AlreadyFinished => "notice",
                            _ => "error",
                        };
                        let text = outcome.message(id);
                        let _ = out.send(if kind == "notice" {
                            json!({"type": "notice", "level": "info", "text": text})
                        } else {
                            json!({"type": "error", "message": text})
                        });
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
            _ = tick.tick() => {
                match follow.poll().await {
                    Some(Ok((chain, name, model))) => {
                        slot.set(chain);
                        let _ = out.send(json!({"type": "model", "provider": name, "model": model}));
                    }
                    Some(Err(e)) => {
                        let _ = out.send(json!({"type": "notice", "level": "warn", "text": e}));
                    }
                    None => {}
                }
                if binary.replaced() {
                    let _ = out.send(json!({"type": "updated"}));
                }
                let running = tasks.running();
                let ids: Vec<u64> = running.iter().map(|(id, _, _)| *id).collect();
                if ids != shown_tasks {
                    shown_tasks = ids;
                    let list: Vec<Value> = running
                        .iter()
                        .map(|(id, label, secs)| json!({"id": id, "label": label, "secs": secs}))
                        .collect();
                    let _ = out.send(json!({"type": "tasks", "running": list}));
                }
            }
            Some(td) = task_rx.recv() => {
                let text = announce(&out, &td);
                match (&cancel, &inbox) {
                    (Some(_), Some(waiting)) => waiting.lock().unwrap().push(Inbound::Notice(text)),
                    _ => {
                        let (c, i) = spawn_turn(&kernel, &out, &done_tx, text);
                        cancel = Some(c);
                        inbox = Some(i);
                    }
                }
            }
            Some(()) = done_rx.recv() => {
                cancel = None;
                // Anything that came in after the turn's last step starts the next turn.
                let left = inbox
                    .take()
                    .map(|i| std::mem::take(&mut *i.lock().unwrap()))
                    .unwrap_or_default();
                if !left.is_empty() {
                    let mut parts = Vec::new();
                    for item in left {
                        match item {
                            Inbound::User(text) => {
                                let _ = out.send(json!({"type": "user_arrived", "text": text}));
                                parts.push(text);
                            }
                            Inbound::Notice(text) => parts.push(text),
                        }
                    }
                    let (c, i) = spawn_turn(&kernel, &out, &done_tx, parts.join("\n\n"));
                    cancel = Some(c);
                    inbox = Some(i);
                    continue;
                }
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

