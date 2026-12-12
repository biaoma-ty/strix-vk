use anyhow::{anyhow, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use crate::model::tokenizer::{ChatMessage, ChatToolCall};
use crate::serve::engine::{DualPathEngine, EngineMetrics, IncomingRequest, SamplingParams, StreamEvent};
use crate::serve::tool_parser::{ParsedToolEvent, ToolCallStreamParser};
use crate::vk::{GpuProfiler, VkContext};

const ENGINE_ID: &str = "strix-vk";
const ENGINE_DISPLAY_NAME: &str = "strix-vk (Vulkan Dual-Path)";
const ENGINE_VERSION: &str = env!("CARGO_PKG_VERSION");
const ENGINE_CAPABILITIES_CSV: &str =
    "tools,thinking,kv-cache,prefix-cache,speculative-decoding,dual-path,amd-uma-vulkan";
const MODEL_ID: &str = "qwen4-35b-a3b";

#[derive(Clone)]
struct ServerMeta {
    version: &'static str,
    model_id: String,
    model_name: String,
    parameter_size: String,
    quantization: String,
    max_ctx: usize,
    model_file_bytes: u64,
    vram_bytes: u64,
    tool_call_start_id: u32,
    tool_call_end_id: u32,
}

enum PromptKind {
    Raw(String),
    Chat {
        messages: Vec<ChatMessage>,
        tools: Vec<Value>,
        enable_thinking: bool,
        reasoning_effort: Option<String>,
    },
}

struct ServerSubmit {
    prompt: PromptKind,
    params: SamplingParams,
    tx: mpsc::Sender<StreamEvent>,
}

#[derive(Deserialize)]
struct ApiChatMessage {
    role: String,
    #[serde(default)]
    content: Value,
    #[serde(default)]
    reasoning_content: Option<String>,
    #[serde(default)]
    reasoning: Option<String>,
    #[serde(default)]
    tool_calls: Option<Vec<Value>>,
    #[serde(default)]
    tool_call_id: Option<String>,
}

fn extract_content_text(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Array(arr) => {
            let mut out = String::new();
            for item in arr {
                if let Some(s) = item.as_str() {
                    out.push_str(s);
                } else if let Some(t) = item.get("text").and_then(|x| x.as_str()) {
                    out.push_str(t);
                }
            }
            out
        }
        Value::Null => String::new(),
        other => other.to_string(),
    }
}

fn extract_tool_calls(raw: Option<Vec<Value>>) -> Vec<ChatToolCall> {
    let Some(list) = raw else {
        return Vec::new();
    };
    let mut out = Vec::with_capacity(list.len());
    for item in list {
        let id = item
            .get("id")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string());
        let func = item.get("function").unwrap_or(&item);
        let Some(name) = func.get("name").and_then(|v| v.as_str()) else {
            continue;
        };
        let args_val = match func.get("arguments") {
            Some(Value::String(s)) => serde_json::from_str::<Value>(s).unwrap_or_else(|_| json!({})),
            Some(Value::Object(map)) => Value::Object(map.clone()),
            Some(other) => other.clone(),
            None => json!({}),
        };
        out.push(ChatToolCall {
            id,
            name: name.to_string(),
            arguments: args_val,
        });
    }
    out
}

fn extract_stop_vec(v: &Option<Value>) -> Vec<String> {
    match v {
        Some(Value::String(s)) => vec![s.clone()],
        Some(Value::Array(arr)) => arr
            .iter()
            .filter_map(|x| x.as_str().map(|s| s.to_string()))
            .collect(),
        _ => Vec::new(),
    }
}

#[derive(Deserialize, Default)]
struct ChatTemplateKwargs {
    #[serde(default)]
    enable_thinking: Option<bool>,
}

#[derive(Deserialize)]
struct ChatCompletionReq {
    #[serde(default)]
    model: Option<String>,
    messages: Vec<ApiChatMessage>,
    #[serde(default)]
    max_tokens: Option<i64>,
    #[serde(default)]
    max_completion_tokens: Option<i64>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    top_k: Option<usize>,
    #[serde(default)]
    stream: Option<bool>,
    #[serde(default)]
    stop: Option<Value>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    enable_thinking: Option<bool>,
    #[serde(default)]
    reasoning_effort: Option<String>,
    #[serde(default)]
    chat_template_kwargs: Option<ChatTemplateKwargs>,
    #[serde(default)]
    tools: Option<Vec<Value>>,
    #[serde(default)]
    tool_choice: Option<Value>,
}

#[derive(Deserialize)]
struct CompletionReq {
    #[serde(default)]
    model: Option<String>,
    prompt: Value,
    #[serde(default)]
    max_tokens: Option<i64>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    top_k: Option<usize>,
    #[serde(default)]
    stream: Option<bool>,
    #[serde(default)]
    stop: Option<Value>,
    #[serde(default)]
    seed: Option<u64>,
}

#[derive(Serialize)]
struct HttpErrorBody {
    error: HttpErrorInner,
}

#[derive(Serialize)]
struct HttpErrorInner {
    message: String,
    #[serde(rename = "type")]
    err_type: String,
}

fn unix_timestamp() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn common_engine_headers(ver: &str) -> String {
    format!(
        "Server: {ENGINE_ID}/{ver}\r\n\
         X-Tokenet-Engine: {ENGINE_ID}/{ver}\r\n\
         X-Tokenet-Engine-Id: {ENGINE_ID}\r\n\
         X-Tokenet-Engine-Version: {ver}\r\n\
         X-Tokenet-Protocol: openai-completions\r\n\
         X-Tokenet-Capabilities: {ENGINE_CAPABILITIES_CSV}\r\n\
         X-Tokenet-Warm-Endpoint: /v1/warm-models\r\n"
    )
}

fn write_json_response(stream: &mut TcpStream, status: &str, body: &str) {
    let eng_hdrs = common_engine_headers(ENGINE_VERSION);
    let header = format!(
        "HTTP/1.1 {status}\r\n\
         Content-Type: application/json; charset=utf-8\r\n\
         Content-Length: {}\r\n\
         {eng_hdrs}\
         Access-Control-Allow-Origin: *\r\n\
         Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n\
         Access-Control-Allow-Headers: *\r\n\
         Connection: close\r\n\r\n",
        body.len()
    );
    let _ = stream.write_all(header.as_bytes());
    let _ = stream.write_all(body.as_bytes());
    let _ = stream.flush();
}

fn write_error(stream: &mut TcpStream, status: &str, msg: &str) {
    let body = serde_json::to_string(&HttpErrorBody {
        error: HttpErrorInner {
            message: msg.to_string(),
            err_type: "invalid_request_error".to_string(),
        },
    })
    .unwrap_or_else(|_| r#"{"error":{"message":"internal error"}}"#.to_string());
    write_json_response(stream, status, &body);
}

fn write_sse_headers(stream: &mut TcpStream) -> std::io::Result<()> {
    let eng_hdrs = common_engine_headers(ENGINE_VERSION);
    let header = format!(
        "HTTP/1.1 200 OK\r\n\
         Content-Type: text/event-stream; charset=utf-8\r\n\
         Cache-Control: no-cache\r\n\
         X-Accel-Buffering: no\r\n\
         {eng_hdrs}\
         Access-Control-Allow-Origin: *\r\n\
         Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n\
         Access-Control-Allow-Headers: *\r\n\
         Connection: close\r\n\r\n"
    );
    stream.write_all(header.as_bytes())?;
    stream.flush()
}

fn write_sse_data(stream: &mut TcpStream, payload: &str) -> std::io::Result<()> {
    stream.write_all(b"data: ")?;
    stream.write_all(payload.as_bytes())?;
    stream.write_all(b"\n\n")?;
    stream.flush()
}

fn read_http_request(stream: &mut TcpStream) -> Result<(String, String, Vec<u8>)> {
    let mut reader = BufReader::new(stream.try_clone()?);
    let mut req_line = String::new();
    let n = reader.read_line(&mut req_line)?;
    if n == 0 {
        return Err(anyhow!("Connection closed"));
    }
    let parts: Vec<&str> = req_line.trim_end().split_whitespace().collect();
    if parts.len() < 2 {
        return Err(anyhow!("Malformed HTTP request line: {req_line:?}"));
    }
    let method = parts[0].to_string();
    let path = parts[1].split('?').next().unwrap_or(parts[1]).to_string();

    let mut content_length = 0usize;
    let mut chunked = false;
    let mut expect_100 = false;
    loop {
        let mut line = String::new();
        let m = reader.read_line(&mut line)?;
        if m == 0 || line == "\r\n" || line == "\n" {
            break;
        }
        if let Some((k, v)) = line.split_once(':') {
            let kl = k.trim().to_ascii_lowercase();
            let vl = v.trim();
            if kl == "content-length" {
                content_length = vl.parse::<usize>().unwrap_or(0);
            } else if kl == "transfer-encoding" && vl.to_ascii_lowercase().contains("chunked") {
                chunked = true;
            } else if kl == "expect" && vl.to_ascii_lowercase().contains("100-continue") {
                expect_100 = true;
            }
        }
    }

    if expect_100 {
        let _ = stream.write_all(b"HTTP/1.1 100 Continue\r\n\r\n");
        let _ = stream.flush();
    }

    let mut body = Vec::new();
    if chunked {
        loop {
            let mut sz_line = String::new();
            reader.read_line(&mut sz_line)?;
            let sz_hex = sz_line.trim().split(';').next().unwrap_or("0");
            let sz = usize::from_str_radix(sz_hex, 16).unwrap_or(0);
            if sz == 0 {
                break;
            }
            let start = body.len();
            body.resize(start + sz, 0);
            reader.read_exact(&mut body[start..start + sz])?;
            let mut crlf = [0u8; 2];
            let _ = reader.read_exact(&mut crlf);
        }
    } else if content_length > 0 {
        if content_length > 16 * 1024 * 1024 {
            return Err(anyhow!("Request body too large ({content_length} bytes)"));
        }
        body.resize(content_length, 0);
        reader.read_exact(&mut body)?;
    }

    Ok((method, path, body))
}

/// Filter `tools` according to OpenAI `tool_choice` ("none" -> empty; specific function -> filtered list).
fn resolve_effective_tools(tools: Option<Vec<Value>>, tool_choice: &Option<Value>) -> Vec<Value> {
    let raw = tools.unwrap_or_default();
    if raw.is_empty() {
        return Vec::new();
    }
    match tool_choice {
        Some(Value::String(s)) if s.eq_ignore_ascii_case("none") => Vec::new(),
        Some(Value::Object(obj)) => {
            let forced_name = obj
                .get("function")
                .and_then(|f| f.get("name"))
                .and_then(|n| n.as_str())
                .or_else(|| obj.get("name").and_then(|n| n.as_str()));
            if let Some(fname) = forced_name {
                let filtered: Vec<Value> = raw
                    .iter()
                    .filter(|t| {
                        t.get("function")
                            .and_then(|f| f.get("name"))
                            .and_then(|n| n.as_str())
                            .or_else(|| t.get("name").and_then(|n| n.as_str()))
                            == Some(fname)
                    })
                    .cloned()
                    .collect();
                if !filtered.is_empty() {
                    return filtered;
                }
            }
            raw
        }
        _ => raw,
    }
}

fn handle_client(
    mut stream: TcpStream,
    submit_tx: mpsc::Sender<ServerSubmit>,
    metrics: Arc<Mutex<EngineMetrics>>,
    meta: Arc<ServerMeta>,
    req_counter: Arc<AtomicU64>,
    default_thinking: bool,
) {
    // CRITICAL on Windows Winsock2: accepted sockets inherit nonblocking=true from TcpListener!
    let _ = stream.set_nonblocking(false);
    let _ = stream.set_nodelay(true);
    let _ = stream.set_read_timeout(Some(Duration::from_secs(30)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(120)));

    let (method, path, body) = match read_http_request(&mut stream) {
        Ok(v) => v,
        Err(_) => return,
    };

    if method == "OPTIONS" {
        let eng_hdrs = common_engine_headers(meta.version);
        let resp = format!(
            "HTTP/1.1 204 No Content\r\n\
             {eng_hdrs}\
             Access-Control-Allow-Origin: *\r\n\
             Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n\
             Access-Control-Allow-Headers: *\r\n\
             Connection: close\r\n\r\n"
        );
        let _ = stream.write_all(resp.as_bytes());
        let _ = stream.flush();
        return;
    }

    match (method.as_str(), path.as_str()) {
        ("GET", "/.well-known/tokenet-engine.json") | ("GET", "/.well-known/llm-engine.json") => {
            let body = json!({
                "id": ENGINE_ID,
                "name": ENGINE_ID,
                "displayName": ENGINE_DISPLAY_NAME,
                "version": meta.version,
                "protocol": "openai-completions",
                "endpoints": {
                    "models": "/v1/models",
                    "chat": "/v1/chat/completions",
                    "completions": "/v1/completions",
                    "warmModels": "/v1/warm-models",
                    "health": "/health",
                    "metrics": "/v1/metrics"
                },
                "capabilities": [
                    "tools",
                    "thinking",
                    "kv-cache",
                    "prefix-cache",
                    "speculative-decoding",
                    "dual-path",
                    "amd-uma-vulkan"
                ],
                "features": {
                    "streamUsage": true,
                    "tools": true,
                    "vision": false,
                    "thinking": true
                },
                "quirks": {
                    "supportsStreamUsage": true,
                    "supportsTools": true,
                    "supportsVision": false,
                    "supportsStructuredOutput": true,
                    "supportsChatTemplateKwargs": true,
                    "defaultContextWindow": meta.max_ctx
                },
                "warmMapping": {
                    "listPath": "models",
                    "idField": "id",
                    "sizeBytesField": "size_bytes",
                    "vramBytesField": "vram_bytes"
                }
            })
            .to_string();
            write_json_response(&mut stream, "200 OK", &body);
        }
        ("GET", "/v1/warm-models") => {
            let snap = metrics.lock().map(|g| g.clone()).unwrap_or_default();
            let body = json!({
                "models": [{
                    "id": meta.model_id,
                    "name": meta.model_name,
                    "state": "loaded",
                    "size_bytes": meta.model_file_bytes,
                    "vram_bytes": meta.vram_bytes,
                    "size_vram": meta.vram_bytes,
                    "context_window": meta.max_ctx,
                    "max_slots": snap.max_slots,
                    "free_slots": snap.free_slots,
                    "active_requests": snap.active_requests,
                    "current_path": snap.current_path,
                    "spec_mode": snap.spec_mode,
                }]
            })
            .to_string();
            write_json_response(&mut stream, "200 OK", &body);
        }
        ("GET", "/health") | ("GET", "/") => {
            let snap = metrics.lock().map(|g| g.clone()).unwrap_or_default();
            let body = json!({
                "status": "ok",
                "engine": ENGINE_ID,
                "version": meta.version,
                "model": meta.model_id,
                "context_window": meta.max_ctx,
                "vram_bytes": meta.vram_bytes,
                "current_path": snap.current_path,
                "active_requests": snap.active_requests,
                "free_slots": snap.free_slots,
            })
            .to_string();
            write_json_response(&mut stream, "200 OK", &body);
        }
        ("GET", "/v1/models") => {
            let now = unix_timestamp();
            let body = json!({
                "object": "list",
                "data": [{
                    "id": meta.model_id,
                    "object": "model",
                    "created": now,
                    "owned_by": ENGINE_ID,
                    "name": meta.model_name,
                    "parameter_size": meta.parameter_size,
                    "quantization": meta.quantization,
                    "context_window": meta.max_ctx,
                    "max_model_len": meta.max_ctx,
                    "max_tokens": meta.max_ctx,
                    "size": meta.model_file_bytes,
                    "size_bytes": meta.model_file_bytes,
                    "supports_tools": true,
                    "supports_thinking": true,
                    "supports_vision": false,
                    "supports_json_schema": true,
                    "capabilities": ["completion", "tools", "thinking"],
                }]
            })
            .to_string();
            write_json_response(&mut stream, "200 OK", &body);
        }
        ("GET", "/v1/metrics") => {
            let snap = metrics.lock().map(|g| g.clone()).unwrap_or_default();
            let body = serde_json::to_string_pretty(&snap).unwrap_or_else(|_| "{}".to_string());
            write_json_response(&mut stream, "200 OK", &body);
        }
        ("POST", "/v1/chat/completions") => {
            let req: ChatCompletionReq = match serde_json::from_slice(&body) {
                Ok(r) => r,
                Err(e) => {
                    write_error(&mut stream, "400 Bad Request", &format!("Invalid JSON: {e}"));
                    return;
                }
            };
            let model_name = req.model.unwrap_or_else(|| meta.model_id.clone());
            let kw_thinking = req.chat_template_kwargs.as_ref().and_then(|k| k.enable_thinking);
            let enable_thinking = match (req.enable_thinking.or(kw_thinking), req.reasoning_effort.as_deref()) {
                (Some(b), _) => b,
                (None, Some("off")) | (None, Some("none")) => false,
                (None, Some(_)) => true,
                (None, None) => default_thinking,
            };
            let effective_tools = resolve_effective_tools(req.tools, &req.tool_choice);
            let parse_tools = !effective_tools.is_empty();
            let messages: Vec<ChatMessage> = req
                .messages
                .into_iter()
                .map(|m| ChatMessage {
                    role: m.role,
                    content: extract_content_text(&m.content),
                    reasoning: m.reasoning_content.or(m.reasoning),
                    tool_calls: extract_tool_calls(m.tool_calls),
                    tool_call_id: m.tool_call_id,
                })
                .collect();
            let max_tokens = req
                .max_completion_tokens
                .or(req.max_tokens)
                .and_then(|v| if v > 0 { Some(v as usize) } else { None })
                .unwrap_or(meta.max_ctx)
                .clamp(1, meta.max_ctx);
            let params = SamplingParams {
                max_tokens,
                temperature: req.temperature.unwrap_or(0.0),
                top_k: req.top_k.unwrap_or(40),
                top_p: req.top_p.unwrap_or(0.95),
                stop: extract_stop_vec(&req.stop),
                seed: req.seed.unwrap_or(42),
            };
            let is_stream = req.stream.unwrap_or(false);
            let req_seq = req_counter.fetch_add(1, Ordering::Relaxed) + 1;
            let cid = format!("chatcmpl-strix-{req_seq}");
            let call_id_prefix = format!("call_strix_{req_seq}");
            let created = unix_timestamp();

            let mut tool_parser = if parse_tools {
                Some(ToolCallStreamParser::new(call_id_prefix, &effective_tools))
            } else {
                None
            };

            let (ev_tx, ev_rx) = mpsc::channel();
            if submit_tx
                .send(ServerSubmit {
                    prompt: PromptKind::Chat {
                        messages,
                        tools: effective_tools,
                        enable_thinking,
                        reasoning_effort: req.reasoning_effort,
                    },
                    params,
                    tx: ev_tx,
                })
                .is_err()
            {
                write_error(&mut stream, "503 Service Unavailable", "Engine shutting down");
                return;
            }

            if is_stream {
                if write_sse_headers(&mut stream).is_err() {
                    return;
                }
                let init_chunk = json!({
                    "id": cid,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_name,
                    "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": null}]
                })
                .to_string();
                if write_sse_data(&mut stream, &init_chunk).is_err() {
                    return;
                }

                let emit_sse_parsed = |stream: &mut TcpStream, ev: ParsedToolEvent| -> std::io::Result<()> {
                    let delta = match ev {
                        ParsedToolEvent::Content(s) => {
                            if s.is_empty() {
                                return Ok(());
                            }
                            json!({"content": s})
                        }
                        ParsedToolEvent::ToolCall {
                            index,
                            id,
                            name,
                            arguments,
                        } => json!({
                            "tool_calls": [{
                                "index": index,
                                "id": id,
                                "type": "function",
                                "function": {
                                    "name": name,
                                    "arguments": arguments
                                }
                            }]
                        }),
                    };
                    let chunk = json!({
                        "id": cid,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_name,
                        "choices": [{"index": 0, "delta": delta, "finish_reason": null}]
                    })
                    .to_string();
                    write_sse_data(stream, &chunk)
                };

                for ev in ev_rx {
                    match ev {
                        StreamEvent::Token {
                            token_id,
                            text,
                            is_reasoning,
                            ..
                        } => {
                            if is_reasoning {
                                let chunk = json!({
                                    "id": cid,
                                    "object": "chat.completion.chunk",
                                    "created": created,
                                    "model": model_name,
                                    "choices": [{"index": 0, "delta": {"reasoning_content": text}, "finish_reason": null}]
                                })
                                .to_string();
                                if write_sse_data(&mut stream, &chunk).is_err() {
                                    return;
                                }
                            } else if let Some(ref mut parser) = tool_parser {
                                let is_s = token_id == meta.tool_call_start_id;
                                let is_e = token_id == meta.tool_call_end_id;
                                for pev in parser.push_token(&text, is_s, is_e) {
                                    if emit_sse_parsed(&mut stream, pev).is_err() {
                                        return;
                                    }
                                }
                            } else {
                                let chunk = json!({
                                    "id": cid,
                                    "object": "chat.completion.chunk",
                                    "created": created,
                                    "model": model_name,
                                    "choices": [{"index": 0, "delta": {"content": text}, "finish_reason": null}]
                                })
                                .to_string();
                                if write_sse_data(&mut stream, &chunk).is_err() {
                                    return;
                                }
                            }
                        }
                        StreamEvent::Done {
                            finish_reason,
                            prompt_tokens,
                            completion_tokens,
                            cached_prefix_tokens,
                            ttft_ms,
                            total_ms,
                        } => {
                            let mut has_tools = false;
                            if let Some(ref mut parser) = tool_parser {
                                for pev in parser.finish() {
                                    if emit_sse_parsed(&mut stream, pev).is_err() {
                                        return;
                                    }
                                }
                                has_tools = parser.emitted_call_count() > 0;
                            }
                            let final_finish = if has_tools && finish_reason == "stop" {
                                "tool_calls"
                            } else {
                                finish_reason.as_str()
                            };
                            let prompt_ms = (ttft_ms * 100.0).round() / 100.0;
                            let predicted_ms = ((total_ms - ttft_ms).max(0.0) * 100.0).round() / 100.0;
                            let fin_chunk = json!({
                                "id": cid,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model_name,
                                "choices": [{"index": 0, "delta": {}, "finish_reason": final_finish}],
                                "usage": {
                                    "prompt_tokens": prompt_tokens,
                                    "completion_tokens": completion_tokens,
                                    "total_tokens": prompt_tokens + completion_tokens,
                                    "prompt_tokens_details": { "cached_tokens": cached_prefix_tokens }
                                },
                                "timings": {
                                    "prompt_n": prompt_tokens,
                                    "prompt_ms": prompt_ms,
                                    "predicted_n": completion_tokens,
                                    "predicted_ms": predicted_ms,
                                    "cache_n": cached_prefix_tokens
                                },
                                "strix_metrics": {
                                    "ttft_ms": prompt_ms,
                                    "total_ms": (total_ms * 100.0).round() / 100.0
                                }
                            })
                            .to_string();
                            let _ = write_sse_data(&mut stream, &fin_chunk);
                            let _ = write_sse_data(&mut stream, "[DONE]");
                            break;
                        }
                        StreamEvent::Error(err) => {
                            let err_chunk = json!({"error": {"message": err}}).to_string();
                            let _ = write_sse_data(&mut stream, &err_chunk);
                            let _ = write_sse_data(&mut stream, "[DONE]");
                            break;
                        }
                    }
                }
            } else {
                let mut content = String::new();
                let mut reasoning = String::new();
                let mut tool_calls_out: Vec<Value> = Vec::new();
                let mut used_a = false;
                let mut used_b = false;

                fn push_parsed(content: &mut String, tool_calls_out: &mut Vec<Value>, ev: ParsedToolEvent) {
                    match ev {
                        ParsedToolEvent::Content(s) => content.push_str(&s),
                        ParsedToolEvent::ToolCall {
                            id,
                            name,
                            arguments,
                            ..
                        } => {
                            tool_calls_out.push(json!({
                                "id": id,
                                "type": "function",
                                "function": {
                                    "name": name,
                                    "arguments": arguments
                                }
                            }));
                        }
                    }
                }

                for ev in ev_rx {
                    match ev {
                        StreamEvent::Token {
                            token_id,
                            text,
                            is_reasoning,
                            path,
                        } => {
                            if path == "A" { used_a = true; } else { used_b = true; }
                            if is_reasoning {
                                reasoning.push_str(&text);
                            } else if let Some(ref mut parser) = tool_parser {
                                let is_s = token_id == meta.tool_call_start_id;
                                let is_e = token_id == meta.tool_call_end_id;
                                for pev in parser.push_token(&text, is_s, is_e) {
                                    push_parsed(&mut content, &mut tool_calls_out, pev);
                                }
                            } else {
                                content.push_str(&text);
                            }
                        }
                        StreamEvent::Done {
                            finish_reason,
                            prompt_tokens,
                            completion_tokens,
                            cached_prefix_tokens,
                            ttft_ms,
                            total_ms,
                        } => {
                            if let Some(ref mut parser) = tool_parser {
                                for pev in parser.finish() {
                                    push_parsed(&mut content, &mut tool_calls_out, pev);
                                }
                            }
                            let has_tools = !tool_calls_out.is_empty();
                            let final_finish = if has_tools && finish_reason == "stop" {
                                "tool_calls"
                            } else {
                                finish_reason.as_str()
                            };
                            let msg_content = if has_tools && content.trim().is_empty() {
                                Value::Null
                            } else {
                                Value::String(content)
                            };
                            let mut msg = json!({
                                "role": "assistant",
                                "content": msg_content,
                            });
                            if !reasoning.is_empty() {
                                msg.as_object_mut()
                                    .unwrap()
                                    .insert("reasoning_content".to_string(), json!(reasoning));
                            }
                            if has_tools {
                                msg.as_object_mut()
                                    .unwrap()
                                    .insert("tool_calls".to_string(), json!(tool_calls_out));
                            }
                            let paths = match (used_a, used_b) {
                                (true, true) => "A+B",
                                (true, false) => "A",
                                (false, true) => "B",
                                _ => "none",
                            };
                            let prompt_ms = (ttft_ms * 100.0).round() / 100.0;
                            let predicted_ms = ((total_ms - ttft_ms).max(0.0) * 100.0).round() / 100.0;
                            let resp = json!({
                                "id": cid,
                                "object": "chat.completion",
                                "created": created,
                                "model": model_name,
                                "choices": [{
                                    "index": 0,
                                    "message": msg,
                                    "finish_reason": final_finish,
                                }],
                                "usage": {
                                    "prompt_tokens": prompt_tokens,
                                    "completion_tokens": completion_tokens,
                                    "total_tokens": prompt_tokens + completion_tokens,
                                    "prompt_tokens_details": { "cached_tokens": cached_prefix_tokens }
                                },
                                "timings": {
                                    "prompt_n": prompt_tokens,
                                    "prompt_ms": prompt_ms,
                                    "predicted_n": completion_tokens,
                                    "predicted_ms": predicted_ms,
                                    "cache_n": cached_prefix_tokens
                                },
                                "strix_metrics": {
                                    "paths_used": paths,
                                    "ttft_ms": prompt_ms,
                                    "total_ms": (total_ms * 100.0).round() / 100.0
                                }
                            })
                            .to_string();
                            write_json_response(&mut stream, "200 OK", &resp);
                            break;
                        }
                        StreamEvent::Error(err) => {
                            write_error(&mut stream, "500 Internal Server Error", &err);
                            break;
                        }
                    }
                }
            }
        }
        ("POST", "/v1/completions") => {
            let req: CompletionReq = match serde_json::from_slice(&body) {
                Ok(r) => r,
                Err(e) => {
                    write_error(&mut stream, "400 Bad Request", &format!("Invalid JSON: {e}"));
                    return;
                }
            };
            let model_name = req.model.unwrap_or_else(|| meta.model_id.clone());
            let prompt_str = match req.prompt {
                Value::String(s) => s,
                Value::Array(arr) => arr
                    .first()
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string(),
                other => other.to_string(),
            };
            let max_tokens = req
                .max_tokens
                .and_then(|v| if v > 0 { Some(v as usize) } else { None })
                .unwrap_or(meta.max_ctx)
                .clamp(1, meta.max_ctx);
            let params = SamplingParams {
                max_tokens,
                temperature: req.temperature.unwrap_or(0.0),
                top_k: req.top_k.unwrap_or(40),
                top_p: req.top_p.unwrap_or(0.95),
                stop: extract_stop_vec(&req.stop),
                seed: req.seed.unwrap_or(42),
            };
            let is_stream = req.stream.unwrap_or(false);
            let (ev_tx, ev_rx) = mpsc::channel();
            if submit_tx
                .send(ServerSubmit {
                    prompt: PromptKind::Raw(prompt_str),
                    params,
                    tx: ev_tx,
                })
                .is_err()
            {
                write_error(&mut stream, "503 Service Unavailable", "Engine shutting down");
                return;
            }

            let cid = format!("cmpl-strix-{}", req_counter.fetch_add(1, Ordering::Relaxed) + 1);
            let created = unix_timestamp();

            if is_stream {
                if write_sse_headers(&mut stream).is_err() {
                    return;
                }
                for ev in ev_rx {
                    match ev {
                        StreamEvent::Token { text, .. } => {
                            let chunk = json!({
                                "id": cid,
                                "object": "text_completion",
                                "created": created,
                                "model": model_name,
                                "choices": [{"text": text, "index": 0, "finish_reason": null}]
                            })
                            .to_string();
                            if write_sse_data(&mut stream, &chunk).is_err() {
                                return;
                            }
                        }
                        StreamEvent::Done {
                            finish_reason,
                            prompt_tokens,
                            completion_tokens,
                            cached_prefix_tokens,
                            ttft_ms,
                            total_ms,
                        } => {
                            let prompt_ms = (ttft_ms * 100.0).round() / 100.0;
                            let predicted_ms = ((total_ms - ttft_ms).max(0.0) * 100.0).round() / 100.0;
                            let fin = json!({
                                "id": cid,
                                "object": "text_completion",
                                "created": created,
                                "model": model_name,
                                "choices": [{"text": "", "index": 0, "finish_reason": finish_reason}],
                                "usage": {
                                    "prompt_tokens": prompt_tokens,
                                    "completion_tokens": completion_tokens,
                                    "total_tokens": prompt_tokens + completion_tokens,
                                    "prompt_tokens_details": { "cached_tokens": cached_prefix_tokens }
                                },
                                "timings": {
                                    "prompt_n": prompt_tokens,
                                    "prompt_ms": prompt_ms,
                                    "predicted_n": completion_tokens,
                                    "predicted_ms": predicted_ms,
                                    "cache_n": cached_prefix_tokens
                                },
                                "strix_metrics": {
                                    "ttft_ms": prompt_ms,
                                    "total_ms": (total_ms * 100.0).round() / 100.0
                                }
                            })
                            .to_string();
                            let _ = write_sse_data(&mut stream, &fin);
                            let _ = write_sse_data(&mut stream, "[DONE]");
                            break;
                        }
                        StreamEvent::Error(err) => {
                            let err_chunk = json!({"error": {"message": err}}).to_string();
                            let _ = write_sse_data(&mut stream, &err_chunk);
                            let _ = write_sse_data(&mut stream, "[DONE]");
                            break;
                        }
                    }
                }
            } else {
                let mut text_out = String::new();
                let mut used_a = false;
                let mut used_b = false;
                for ev in ev_rx {
                    match ev {
                        StreamEvent::Token { text, path, .. } => {
                            if path == "A" { used_a = true; } else { used_b = true; }
                            text_out.push_str(&text);
                        }
                        StreamEvent::Done {
                            finish_reason,
                            prompt_tokens,
                            completion_tokens,
                            cached_prefix_tokens,
                            ttft_ms,
                            total_ms,
                        } => {
                            let paths = match (used_a, used_b) {
                                (true, true) => "A+B",
                                (true, false) => "A",
                                (false, true) => "B",
                                _ => "none",
                            };
                            let prompt_ms = (ttft_ms * 100.0).round() / 100.0;
                            let predicted_ms = ((total_ms - ttft_ms).max(0.0) * 100.0).round() / 100.0;
                            let resp = json!({
                                "id": cid,
                                "object": "text_completion",
                                "created": created,
                                "model": model_name,
                                "choices": [{
                                    "text": text_out,
                                    "index": 0,
                                    "finish_reason": finish_reason,
                                }],
                                "usage": {
                                    "prompt_tokens": prompt_tokens,
                                    "completion_tokens": completion_tokens,
                                    "total_tokens": prompt_tokens + completion_tokens,
                                    "prompt_tokens_details": { "cached_tokens": cached_prefix_tokens }
                                },
                                "timings": {
                                    "prompt_n": prompt_tokens,
                                    "prompt_ms": prompt_ms,
                                    "predicted_n": completion_tokens,
                                    "predicted_ms": predicted_ms,
                                    "cache_n": cached_prefix_tokens
                                },
                                "strix_metrics": {
                                    "paths_used": paths,
                                    "ttft_ms": prompt_ms,
                                    "total_ms": (total_ms * 100.0).round() / 100.0
                                }
                            })
                            .to_string();
                            write_json_response(&mut stream, "200 OK", &resp);
                            break;
                        }
                        StreamEvent::Error(err) => {
                            write_error(&mut stream, "500 Internal Server Error", &err);
                            break;
                        }
                    }
                }
            }
        }
        _ => {
            write_error(&mut stream, "404 Not Found", &format!("Unknown endpoint {method} {path}"));
        }
    }
}

/// Run the OpenAI + TOKENET-compatible HTTP/1.1 + SSE server on `bind_addr` (e.g. `"127.0.0.1:8080"`).
/// The calling thread owns the Vulkan GPU engine loop; HTTP accept & client threads stay lock-free!
pub fn run_server(
    engine: &mut DualPathEngine,
    ctx: &VkContext,
    prof: &GpuProfiler,
    bind_addr: &str,
    default_thinking: bool,
) -> Result<()> {
    let listener = TcpListener::bind(bind_addr)?;
    listener.set_nonblocking(true)?;

    let meta = Arc::new(ServerMeta {
        version: ENGINE_VERSION,
        model_id: MODEL_ID.to_string(),
        model_name: "Qwen4-35B-A3B".to_string(),
        parameter_size: "35B".to_string(),
        quantization: engine.path_a.gguf.quantization_label(),
        max_ctx: engine.max_ctx,
        model_file_bytes: engine.path_a.gguf.file_size_bytes(),
        vram_bytes: engine.total_uma_bytes(),
        tool_call_start_id: engine.path_a.tokenizer.tool_call_start_id,
        tool_call_end_id: engine.path_a.tokenizer.tool_call_end_id,
    });

    let (submit_tx, submit_rx) = mpsc::channel::<ServerSubmit>();
    let metrics = engine.shared_metrics_handle();
    let req_counter = Arc::new(AtomicU64::new(0));
    let running = Arc::new(AtomicBool::new(true));

    let running_accept = Arc::clone(&running);
    let meta_accept = Arc::clone(&meta);
    let accept_handle = thread::spawn(move || {
        while running_accept.load(Ordering::Relaxed) {
            match listener.accept() {
                Ok((stream, _peer)) => {
                    let tx = submit_tx.clone();
                    let m = Arc::clone(&metrics);
                    let md = Arc::clone(&meta_accept);
                    let rc = Arc::clone(&req_counter);
                    thread::spawn(move || {
                        handle_client(stream, tx, m, md, rc, default_thinking);
                    });
                }
                Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    thread::sleep(Duration::from_millis(1));
                }
                Err(_) => {
                    thread::sleep(Duration::from_millis(5));
                }
            }
        }
    });

    println!("======================================================================");
    println!("  strix-vk v{} Dual-Path OpenAI + TOKENET HTTP/SSE Server Ready", meta.version);
    println!("======================================================================");
    println!("  Listening on  : http://{bind_addr}");
    println!("  Model / UMA   : {} ({}, ctx={}, UMA={:.2} GiB)",
        meta.model_id,
        meta.quantization,
        meta.max_ctx,
        meta.vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
    );
    println!("  Endpoints     : POST /v1/chat/completions (stream, thinking, native tools)");
    println!("                  POST /v1/completions      (stream: true|false)");
    println!("                  GET  /.well-known/tokenet-engine.json | /v1/warm-models");
    println!("                  GET  /v1/models | /v1/metrics | /health");
    println!("  Auto-Routing  : 1 req -> Path A (100–118+ tok/s) | 2+ reqs -> Path B Continuous Batching");
    println!("  Speculative   : {} | Prefix Cache: {} hybrid DeltaNet+QSA entries",
        engine.metrics.spec_mode, engine.prefix_cache.max_entries
    );
    println!("  Press Ctrl+C to stop.");

    let drain_one = |engine: &mut DualPathEngine, sub: ServerSubmit| {
        let (prompt_tokens, system_prefix_end, is_chat, enable_thinking) = match sub.prompt {
            PromptKind::Raw(s) => (engine.path_a.tokenizer.encode(&s), None, false, false),
            PromptKind::Chat {
                messages,
                tools,
                enable_thinking,
                reasoning_effort,
            } => {
                let (ids, sys_end) = engine.path_a.tokenizer.encode_chat_with_tools(
                    &messages,
                    &tools,
                    enable_thinking,
                    reasoning_effort.as_deref(),
                );
                (ids, sys_end, true, enable_thinking)
            }
        };
        engine.submit(IncomingRequest {
            prompt_tokens,
            system_prefix_end,
            params: sub.params,
            is_chat,
            enable_thinking,
            tx: Some(sub.tx),
        });
    };

    loop {
        if engine.has_work() {
            while let Ok(sub) = submit_rx.try_recv() {
                drain_one(engine, sub);
            }
            if let Err(e) = engine.tick(ctx, prof) {
                eprintln!("[strix-vk serve] engine tick error: {e:#}");
            }
        } else {
            match submit_rx.recv_timeout(Duration::from_millis(20)) {
                Ok(sub) => {
                    drain_one(engine, sub);
                    thread::sleep(Duration::from_millis(1));
                    while let Ok(more) = submit_rx.try_recv() {
                        drain_one(engine, more);
                    }
                }
                Err(mpsc::RecvTimeoutError::Timeout) => {}
                Err(mpsc::RecvTimeoutError::Disconnected) => break,
            }
        }
    }

    running.store(false, Ordering::Relaxed);
    let _ = accept_handle.join();
    Ok(())
}
