//! OpenAI-compatible Chat Completions wire adapter. Talks to any server speaking
//! `/v1/chat/completions` - local (Ollama, LM Studio, llama.cpp, vLLM) and most
//! vendors. Implements `Provider::complete` (non-stream) and `Provider::stream`
//! (real SSE with text + tool-call deltas).

use async_trait::async_trait;
use futures::stream::BoxStream;
use futures::StreamExt;
use serde_json::{json, Value};

use oxio_core::{
    Content, Ctx, Message, OxioError, Provider, Request, Response, Result, Role, StopReason,
    StreamEvent, ToolCall, ToolSpec, Usage,
};

use crate::thinking::{Seg, ThinkingSplitter};

/// Per-provider sampling defaults. For a reasoning model set `reasoning_effort`
/// and temperature/top_p are omitted (they are ignored/rejected there); for a
/// standard model set temperature/top_p/max_tokens. Per-turn `Params` override.
#[derive(Clone, Default)]
pub struct Sampling {
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub max_tokens: Option<u32>,
    pub reasoning_effort: Option<String>,
}

pub struct ChatCompletionsAdapter {
    name: String,
    base_url: String,
    model: String,
    api_key: Option<String>,
    sampling: Sampling,
    send_reasoning: bool,
    thinking_budget: Option<u32>,
    http: reqwest::Client,
}

impl ChatCompletionsAdapter {
    /// `base_url` is the API root (e.g. `http://localhost:11434/v1`); the
    /// adapter appends `/chat/completions`.
    pub fn new(
        name: impl Into<String>,
        base_url: impl Into<String>,
        model: impl Into<String>,
        api_key: Option<String>,
    ) -> Self {
        let base = base_url.into();
        Self {
            name: name.into(),
            base_url: base.trim_end_matches('/').to_string(),
            model: model.into(),
            api_key,
            sampling: Sampling::default(),
            send_reasoning: crate::dns::is_local(&base),
            thinking_budget: None,
            http: crate::dns::client_with(crate::dns::connect_timeout_for(&base)),
        }
    }

    /// Attach per-provider sampling defaults (model-class-aware).
    pub fn with_connect_timeout(mut self, connect: std::time::Duration) -> Self {
        self.http = crate::dns::client_with(connect);
        self
    }

    pub fn with_sampling(mut self, sampling: Sampling) -> Self {
        self.sampling = sampling;
        self
    }

    pub fn with_send_reasoning(mut self, on: bool) -> Self {
        self.send_reasoning = on;
        self
    }

    pub fn with_thinking_budget(mut self, tokens: u32) -> Self {
        self.thinking_budget = Some(tokens);
        self
    }

    fn endpoint(&self) -> String {
        format!("{}/chat/completions", self.base_url)
    }

    fn build_body(&self, req: &Request, stream: bool) -> Value {
        let messages: Vec<Value> = coalesce_system(&req.messages)
            .iter()
            .map(|m| msg_to_oai(m, self.send_reasoning))
            .collect();
        let mut body = json!({
            "model": self.model,
            "messages": messages,
            "stream": stream,
        });
        if !req.tools.is_empty() {
            body["tools"] = req.tools.iter().map(tool_to_oai).collect::<Vec<_>>().into();
        }
        // Model-class-aware sampling (per-turn Params override provider defaults):
        // reasoning models take `reasoning_effort` and IGNORE temperature/top_p;
        // standard models take temperature/top_p. max_tokens applies to both.
        let s = &self.sampling;
        if let Some(effort) = req
            .params
            .reasoning_effort
            .as_ref()
            .or(s.reasoning_effort.as_ref())
        {
            body["reasoning_effort"] = effort.clone().into();
        } else {
            if let Some(t) = req.params.temperature.or(s.temperature) {
                body["temperature"] = t.into();
            }
            if let Some(p) = req.params.top_p.or(s.top_p) {
                body["top_p"] = p.into();
            }
        }
        if let Some(m) = req.params.max_tokens.or(s.max_tokens) {
            body["max_tokens"] = m.into();
        }
        if !req.params.stop.is_empty() {
            body["stop"] = req.params.stop.clone().into();
        }
        // Thinking/reasoning toggle → `chat_template_kwargs.enable_thinking`, the
        // vLLM / llama.cpp-server / Qwen convention. Sent explicitly for BOTH on and off
        // (the server honours `false` = answer-only); `None` (auto) omits it so the
        // model keeps its own default. Thinking then returns in `reasoning_content`.
        if let Some(on) = req.params.thinking {
            body["chat_template_kwargs"] = json!({ "enable_thinking": on });
        }
        if let Some(n) = self.thinking_budget {
            body["thinking_token_budget"] = n.into();
        }
        if stream {
            body["stream_options"] = json!({ "include_usage": true });
        }
        if self.base_url.contains("bedrock-runtime") {
            mark_system_for_cache(&mut body);
        }
        body
    }
}

/// Bedrock caches only up to an explicit breakpoint for some models, so the system
/// prompt is sent as a text part carrying one.
fn mark_system_for_cache(body: &mut Value) {
    let Some(sys) = body["messages"]
        .as_array_mut()
        .and_then(|m| m.iter_mut().find(|m| m["role"] == "system"))
    else {
        return;
    };
    if let Some(text) = sys["content"].as_str().map(str::to_owned) {
        sys["content"] = json!([{
            "type": "text",
            "text": text,
            "prompt_cache_breakpoint": { "mode": "explicit" }
        }]);
    }
}

#[async_trait]
impl Provider for ChatCompletionsAdapter {
    fn name(&self) -> &str {
        &self.name
    }

    async fn complete(&self, req: Request, _ctx: &Ctx) -> Result<Response> {
        let body = self.build_body(&req, false);
        let mut rb = self.http.post(self.endpoint()).json(&body);
        if let Some(k) = &self.api_key {
            rb = rb.bearer_auth(k);
        }
        let resp = crate::dns::send(rb)
            .await
            .map_err(|e| OxioError::Provider(crate::dns::describe(&e, &self.endpoint())))?;
        if !resp.status().is_success() {
            let st = resp.status();
            let t = resp.text().await.unwrap_or_default();
            return Err(OxioError::Provider(format!("http {st}: {t}")));
        }
        let v: Value = resp
            .json()
            .await
            .map_err(|e| OxioError::Provider(e.to_string()))?;
        parse_response(&v)
    }

    async fn stream(
        &self,
        req: Request,
        _ctx: &Ctx,
    ) -> Result<BoxStream<'static, Result<StreamEvent>>> {
        let client = self.http.clone();
        let endpoint = self.endpoint();
        let api_key = self.api_key.clone();
        let body = self.build_body(&req, true);

        let s = async_stream::try_stream! {
            let mut rb = client.post(&endpoint).json(&body);
            if let Some(k) = &api_key {
                rb = rb.bearer_auth(k);
            }
            let resp = crate::dns::send(rb).await.map_err(|e| OxioError::Provider(crate::dns::describe(&e, &endpoint)))?;
            let status = resp.status();
            // On error, consume the body so the reason surfaces - a single-flight local
            // server (one model loaded at a time) returns its "busy / reloading" or
            // request-rejection detail here. Matches the non-streaming
            // `complete` path, which already includes the body; the stream path dropped it.
            // Rebind `resp` so the success path still owns it (the error arm diverges via `?`).
            let resp = if status.is_success() {
                resp
            } else {
                let body = resp.text().await.unwrap_or_default();
                let detail = body.trim();
                let msg = if detail.is_empty() {
                    format!("http {status}")
                } else {
                    format!("http {status}: {detail}")
                };
                Err(OxioError::Provider(msg))?;
                unreachable!("Err(..)? above diverges");
            };

            let mut bytes = resp.bytes_stream();
            let mut buf = String::new();
            let mut text = String::new();
            let mut think = String::new();
            let mut splitter = ThinkingSplitter::new();
            let mut calls: Vec<(String, String, String, Option<Extra>)> = Vec::new(); // (id, name, args, extra)
            let mut usage = Usage::default();
            let mut stop = StopReason::EndTurn;

            'outer: while let Some(chunk) = bytes.next().await {
                let chunk = chunk.map_err(|e| OxioError::Provider(e.to_string()))?;
                buf.push_str(&String::from_utf8_lossy(&chunk));

                while let Some(pos) = buf.find('\n') {
                    let line = buf[..pos].trim().to_string();
                    buf.drain(..=pos);
                    let data = match line.strip_prefix("data:") {
                        Some(d) => d.trim(),
                        None => continue,
                    };
                    if data == "[DONE]" {
                        break 'outer;
                    }
                    let v: Value = match serde_json::from_str(data) {
                        Ok(v) => v,
                        Err(_) => continue,
                    };
                    if let Some(u) = v.get("usage").filter(|u| u.is_object()) {
                        usage = usage_from(u);
                    }
                    let choice = match v.get("choices").and_then(|c| c.get(0)) {
                        Some(c) => c,
                        None => continue,
                    };
                    if let Some(fr) = choice.get("finish_reason").and_then(|x| x.as_str()) {
                        stop = map_finish(Some(fr));
                    }
                    let delta = match choice.get("delta") {
                        Some(d) => d,
                        None => continue,
                    };
                    if let Some(r) = reasoning_of(delta) {
                        if !r.is_empty() {
                            think.push_str(r);
                            yield StreamEvent::ThinkingDelta(r.to_string());
                        }
                    }
                    if let Some(c) = delta.get("content").and_then(|x| x.as_str()) {
                        if !c.is_empty() {
                            for seg in splitter.push(c) {
                                match seg {
                                    Seg::Thinking(t) => { think.push_str(&t); yield StreamEvent::ThinkingDelta(t); }
                                    Seg::Answer(a) => { text.push_str(&a); yield StreamEvent::TextDelta(a); }
                                }
                            }
                        }
                    }
                    if let Some(tcs) = delta.get("tool_calls").and_then(|x| x.as_array()) {
                        for tc in tcs {
                            let idx = tc.get("index").and_then(|x| x.as_u64()).unwrap_or(0) as usize;
                            while calls.len() <= idx {
                                calls.push((String::new(), String::new(), String::new(), None));
                            }
                            merge_extra(&mut calls[idx].3, tc);
                            if let Some(id) = tc.get("id").and_then(|x| x.as_str()) {
                                if !id.is_empty() {
                                    calls[idx].0 = id.to_string();
                                }
                            }
                            if let Some(f) = tc.get("function") {
                                if let Some(n) = f.get("name").and_then(|x| x.as_str()) {
                                    if !n.is_empty() {
                                        calls[idx].1 = n.to_string();
                                    }
                                }
                                if let Some(a) = f.get("arguments").and_then(|x| x.as_str()) {
                                    calls[idx].2.push_str(a);
                                    yield StreamEvent::ToolCallDelta {
                                        id: calls[idx].0.clone(),
                                        name: calls[idx].1.clone(),
                                        arguments_delta: a.to_string(),
                                    };
                                }
                            }
                        }
                    }
                }
            }

            for seg in splitter.finish() {
                match seg {
                    Seg::Thinking(t) => { think.push_str(&t); yield StreamEvent::ThinkingDelta(t); }
                    Seg::Answer(a) => { text.push_str(&a); yield StreamEvent::TextDelta(a); }
                }
            }

            let mut tool_calls: Vec<ToolCall> = calls
                .into_iter()
                .filter(|(id, name, _, _)| !id.is_empty() || !name.is_empty())
                .map(|(id, name, args, extra)| ToolCall {
                    id,
                    name,
                    arguments: crate::toolcalls::parse_tool_args(&args),
                    extra,
                })
                .collect();
            // Fallback: some local servers emit tool calls as TEXT, not native
            // `tool_calls`. The toolcalls layer parses the common formats.
            if tool_calls.is_empty() {
                let (tc, cleaned) = crate::toolcalls::parse(&text);
                if !tc.is_empty() {
                    tool_calls = tc;
                    text = cleaned;
                }
            }
            if !tool_calls.is_empty() && stop == StopReason::EndTurn {
                stop = StopReason::ToolUse;
            }
            let mut content = Vec::new();
            if !think.is_empty() {
                content.push(Content::Thinking { text: think });
            }
            if !text.is_empty() {
                content.push(Content::Text { text });
            }
            let message = Message { role: Role::Assistant, content, tool_calls, tool_call_id: None };
            yield StreamEvent::Done { stop_reason: stop, usage, message };
        };

        Ok(Box::pin(s))
    }
}

fn map_finish(reason: Option<&str>) -> StopReason {
    match reason {
        Some("tool_calls") => StopReason::ToolUse,
        Some("length") => StopReason::MaxTokens,
        Some("stop") | None => StopReason::EndTurn,
        _ => StopReason::EndTurn,
    }
}

/// Message content for the wire: a plain string, or (when image blocks are
/// present) an OpenAI vision content array `[{type:text},{type:image_url}]`.
fn content_value(m: &Message, text: &str) -> Value {
    if !m.content.iter().any(|c| matches!(c, Content::Image { .. })) {
        return if text.is_empty() {
            Value::Null
        } else {
            json!(text)
        };
    }
    let mut parts = Vec::new();
    if !text.is_empty() {
        parts.push(json!({ "type": "text", "text": text }));
    }
    for c in &m.content {
        if let Content::Image { media_type, data } = c {
            parts.push(json!({
                "type": "image_url",
                "image_url": { "url": format!("data:{media_type};base64,{data}") }
            }));
        }
    }
    json!(parts)
}

/// Merge consecutive `System` messages into one. oxio assembles the system
/// prompt and other system content (memory, env) as SEPARATE system messages via
/// PreTurn transformers; but strict chat templates (Qwen3, gemma) raise
/// "System message must be at the beginning" on any system message past index 0.
/// Coalescing to a single leading system message is model-agnostic - lenient
/// templates are unaffected - and is a widely-accepted shape. Text is joined with a
/// blank line; non-system messages
/// pass through untouched.
fn coalesce_system(msgs: &[Message]) -> Vec<Message> {
    let mut out: Vec<Message> = Vec::with_capacity(msgs.len());
    for m in msgs {
        if m.role == Role::System {
            if let Some(last) = out.last_mut() {
                if last.role == Role::System {
                    let (a, b) = (last.as_text(), m.as_text());
                    let joined = match (a.is_empty(), b.is_empty()) {
                        (false, false) => format!("{a}\n\n{b}"),
                        (true, _) => b.to_string(),
                        (_, true) => a.to_string(),
                    };
                    *last = Message::text(Role::System, joined);
                    continue;
                }
            }
        }
        out.push(m.clone());
    }
    out
}

fn reasoning_of(v: &Value) -> Option<&str> {
    v.get("reasoning_content")
        .or_else(|| v.get("reasoning"))
        .and_then(|x| x.as_str())
}

fn msg_to_oai(m: &Message, send_reasoning: bool) -> Value {
    let role = match m.role {
        Role::System => "system",
        Role::User => "user",
        Role::Assistant => "assistant",
        Role::Tool => "tool",
    };
    let text = m.as_text();
    let mut o = json!({ "role": role });
    if m.role == Role::Tool {
        o["tool_call_id"] = json!(m.tool_call_id.clone().unwrap_or_default());
        o["content"] = json!(text);
    } else if !m.tool_calls.is_empty() {
        o["content"] = content_value(m, &text);
        o["tool_calls"] = m
            .tool_calls
            .iter()
            .map(|tc| {
                let mut call = json!({
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.name,
                        "arguments": serde_json::to_string(&tc.arguments).unwrap_or_else(|_| "{}".into()),
                    }
                });
                if let (Some(extra), Some(obj)) = (&tc.extra, call.as_object_mut()) {
                    for (k, v) in extra {
                        obj.entry(k.clone()).or_insert_with(|| v.clone());
                    }
                }
                call
            })
            .collect::<Vec<_>>()
            .into();
    } else {
        o["content"] = content_value(m, &text);
    }
    if send_reasoning && m.role == Role::Assistant {
        let thinking = m.thinking();
        if !thinking.is_empty() {
            o["reasoning_content"] = json!(thinking);
        }
    }
    o
}

fn tool_to_oai(t: &ToolSpec) -> Value {
    json!({
        "type": "function",
        "function": {
            "name": t.name,
            "description": t.description,
            "parameters": t.input_schema,
        }
    })
}

/// DeepSeek reports cache hits as `prompt_cache_hit_tokens`; Bedrock adds `cache_write_tokens`.
fn usage_from(u: &Value) -> Usage {
    let n = |v: Option<&Value>| v.and_then(|x| x.as_u64()).unwrap_or(0);
    let details = u.get("prompt_tokens_details");
    let cached = details
        .and_then(|d| d.get("cached_tokens"))
        .or_else(|| u.get("prompt_cache_hit_tokens"));
    Usage {
        input_tokens: n(u.get("prompt_tokens")),
        output_tokens: n(u.get("completion_tokens")),
        cache_read_tokens: n(cached),
        cache_write_tokens: n(details.and_then(|d| d.get("cache_write_tokens"))),
        reasoning_tokens: n(u
            .get("completion_tokens_details")
            .and_then(|d| d.get("reasoning_tokens"))),
    }
}

type Extra = serde_json::Map<String, Value>;

/// Keeps every field of a wire tool call that oxio does not read, so it goes back unchanged.
fn merge_extra(extra: &mut Option<Extra>, tc: &Value) {
    let Some(obj) = tc.as_object() else {
        return;
    };
    for (k, v) in obj {
        if !matches!(k.as_str(), "id" | "type" | "function" | "index") {
            extra
                .get_or_insert_with(Extra::new)
                .insert(k.clone(), v.clone());
        }
    }
}

fn parse_response(v: &Value) -> Result<Response> {
    let choice = v
        .get("choices")
        .and_then(|c| c.get(0))
        .ok_or_else(|| OxioError::Provider("response had no choices".into()))?;
    let m = choice
        .get("message")
        .ok_or_else(|| OxioError::Provider("choice had no message".into()))?;
    let raw = m.get("content").and_then(|x| x.as_str()).unwrap_or("");
    let mut think = String::new();
    if let Some(r) = reasoning_of(m) {
        think.push_str(r);
    }
    let mut answer = String::new();
    let mut sp = ThinkingSplitter::new();
    let mut segs = sp.push(raw);
    segs.extend(sp.finish());
    for s in segs {
        match s {
            Seg::Thinking(t) => think.push_str(&t),
            Seg::Answer(a) => answer.push_str(&a),
        }
    }
    let mut tool_calls: Vec<ToolCall> = m
        .get("tool_calls")
        .and_then(|x| x.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|tc| {
                    let id = tc.get("id")?.as_str()?.to_string();
                    let f = tc.get("function")?;
                    let name = f.get("name")?.as_str()?.to_string();
                    let args = f.get("arguments").and_then(|x| x.as_str()).unwrap_or("{}");
                    let mut extra = None;
                    merge_extra(&mut extra, tc);
                    Some(ToolCall {
                        id,
                        name,
                        arguments: serde_json::from_str(args).unwrap_or_else(|_| json!({})),
                        extra,
                    })
                })
                .collect()
        })
        .unwrap_or_default();
    // Fallback: parse text-format tool calls when native ones are absent.
    if tool_calls.is_empty() {
        let (tc, cleaned) = crate::toolcalls::parse(&answer);
        if !tc.is_empty() {
            tool_calls = tc;
            answer = cleaned;
        }
    }
    let mut stop = map_finish(choice.get("finish_reason").and_then(|x| x.as_str()));
    if !tool_calls.is_empty() && stop == StopReason::EndTurn {
        stop = StopReason::ToolUse;
    }
    let usage = v.get("usage").map(usage_from).unwrap_or_default();
    let mut content = Vec::new();
    if !think.is_empty() {
        content.push(Content::Thinking { text: think });
    }
    if !answer.is_empty() {
        content.push(Content::Text { text: answer });
    }
    let message = Message {
        role: Role::Assistant,
        content,
        tool_calls,
        tool_call_id: None,
    };
    Ok(Response {
        message,
        usage,
        stop_reason: stop,
    })
}

