use serde_json::{Map, Value};
use std::collections::HashMap;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ParsedToolEvent {
    Content(String),
    ToolCall {
        index: usize,
        id: String,
        name: String,
        arguments: String,
    },
}

/// Extract per-function parameter JSON schema types (`function_name -> param_name -> schema_type`)
/// from OpenAI `tools` definitions so Qwen4 XML `<parameter=k>v</parameter>` strings coerce cleanly
/// to numbers/booleans/arrays/objects when expected, while preserving `"string"` parameters as strings!
pub fn build_param_type_map(tools: &[Value]) -> HashMap<String, HashMap<String, String>> {
    let mut out: HashMap<String, HashMap<String, String>> = HashMap::new();
    for tool in tools {
        let func = tool.get("function").unwrap_or(tool);
        let Some(fname) = func.get("name").and_then(|v| v.as_str()) else {
            continue;
        };
        let mut pmap = HashMap::new();
        if let Some(props) = func
            .get("parameters")
            .and_then(|p| p.get("properties"))
            .and_then(|p| p.as_object())
        {
            for (pname, pschema) in props {
                if let Some(ty) = pschema.get("type").and_then(|v| v.as_str()) {
                    pmap.insert(pname.clone(), ty.to_ascii_lowercase());
                } else if let Some(arr) = pschema.get("type").and_then(|v| v.as_array()) {
                    // e.g. ["integer", "null"] -> pick first non-null type
                    if let Some(ty) = arr
                        .iter()
                        .filter_map(|x| x.as_str())
                        .find(|s| !s.eq_ignore_ascii_case("null"))
                    {
                        pmap.insert(pname.clone(), ty.to_ascii_lowercase());
                    }
                }
            }
        }
        out.insert(fname.to_string(), pmap);
    }
    out
}

fn coerce_param_value(raw: &str, expected_type: Option<&str>) -> Value {
    let trimmed = raw.trim();
    match expected_type {
        Some("string") => Value::String(raw.to_string()),
        Some("integer") => {
            if let Ok(n) = trimmed.parse::<i64>() {
                Value::Number(n.into())
            } else if let Ok(v) = serde_json::from_str::<Value>(trimmed) {
                v
            } else {
                Value::String(raw.to_string())
            }
        }
        Some("number") => {
            if let Ok(n) = trimmed.parse::<i64>() {
                Value::Number(n.into())
            } else if let Ok(f) = trimmed.parse::<f64>() {
                serde_json::Number::from_f64(f)
                    .map(Value::Number)
                    .unwrap_or_else(|| Value::String(raw.to_string()))
            } else {
                Value::String(raw.to_string())
            }
        }
        Some("boolean") => match trimmed.to_ascii_lowercase().as_str() {
            "true" => Value::Bool(true),
            "false" => Value::Bool(false),
            _ => Value::String(raw.to_string()),
        },
        Some("array") | Some("object") => {
            serde_json::from_str::<Value>(trimmed).unwrap_or_else(|_| Value::String(raw.to_string()))
        }
        _ => {
            // Heuristic when schema omits type: parse valid JSON objects/arrays/bools/numbers/null;
            // keep everything else as string (matching Python/Qwen4 parameter conventions).
            if trimmed.eq_ignore_ascii_case("true") {
                Value::Bool(true)
            } else if trimmed.eq_ignore_ascii_case("false") {
                Value::Bool(false)
            } else if trimmed.eq_ignore_ascii_case("null") {
                Value::Null
            } else if (trimmed.starts_with('{') && trimmed.ends_with('}'))
                || (trimmed.starts_with('[') && trimmed.ends_with(']'))
            {
                serde_json::from_str::<Value>(trimmed).unwrap_or_else(|_| Value::String(raw.to_string()))
            } else if let Ok(n) = trimmed.parse::<i64>() {
                Value::Number(n.into())
            } else if let Ok(f) = trimmed.parse::<f64>() {
                if f.is_finite() {
                    serde_json::Number::from_f64(f)
                        .map(Value::Number)
                        .unwrap_or_else(|| Value::String(raw.to_string()))
                } else {
                    Value::String(raw.to_string())
                }
            } else {
                Value::String(raw.to_string())
            }
        }
    }
}

/// Parse the inner body of a `<tool_call> ... </tool_call>` block.
/// Supports BOTH:
///   1. Qwen4 native XML format:
///      `<function=NAME>\n<parameter=KEY>\nVALUE\n</parameter>\n</function>`
///   2. Fallback JSON format:
///      `{"name": "NAME", "arguments": {...}}`
pub fn parse_tool_call_body(
    body: &str,
    param_types: &HashMap<String, HashMap<String, String>>,
) -> Option<(String, String)> {
    let trimmed = body.trim();
    if trimmed.is_empty() {
        return None;
    }

    // 1. Qwen4 native XML format: <function=name> ... </function>
    if let Some(fn_start) = trimmed.find("<function=") {
        let after_eq = &trimmed[fn_start + "<function=".len()..];
        let gt_pos = after_eq.find('>')?;
        let fn_name = after_eq[..gt_pos].trim().to_string();
        if fn_name.is_empty() {
            return None;
        }
        let fn_body_raw = &after_eq[gt_pos + 1..];
        let fn_body = match fn_body_raw.rfind("</function>") {
            Some(end) => &fn_body_raw[..end],
            None => fn_body_raw,
        };

        let expected_map = param_types.get(&fn_name);
        let mut args_obj = Map::new();
        let mut cursor = fn_body;
        while let Some(p_start) = cursor.find("<parameter=") {
            let after_peq = &cursor[p_start + "<parameter=".len()..];
            let Some(pgt) = after_peq.find('>') else {
                break;
            };
            let p_name = after_peq[..pgt].trim().to_string();
            let after_open = &after_peq[pgt + 1..];
            let (raw_val, next_cursor) = match after_open.find("</parameter>") {
                Some(pend) => (&after_open[..pend], &after_open[pend + "</parameter>".len()..]),
                None => (after_open, ""),
            };
            // Strip exactly ONE leading newline and ONE trailing newline added by Qwen4 template
            let val_s = raw_val
                .strip_prefix("\r\n")
                .or_else(|| raw_val.strip_prefix('\n'))
                .unwrap_or(raw_val);
            let val_s = val_s
                .strip_suffix("\r\n")
                .or_else(|| val_s.strip_suffix('\n'))
                .unwrap_or(val_s);
            let exp_ty = expected_map.and_then(|m| m.get(&p_name)).map(|s| s.as_str());
            args_obj.insert(p_name, coerce_param_value(val_s, exp_ty));
            cursor = next_cursor;
        }

        let args_json = serde_json::to_string(&Value::Object(args_obj)).ok()?;
        return Some((fn_name, args_json));
    }

    // 2. Fallback JSON format: {"name": "...", "arguments": ...}
    if let Ok(v) = serde_json::from_str::<Value>(trimmed) {
        let name = v
            .get("name")
            .and_then(|x| x.as_str())
            .or_else(|| {
                v.get("function")
                    .and_then(|f| f.get("name"))
                    .and_then(|x| x.as_str())
            })?
            .trim()
            .to_string();
        if name.is_empty() {
            return None;
        }
        let args_val = v
            .get("arguments")
            .or_else(|| v.get("function").and_then(|f| f.get("arguments")));
        let args_json = match args_val {
            Some(Value::String(s)) => {
                // Keep valid JSON string or re-quote if bare
                if serde_json::from_str::<Value>(s).is_ok() {
                    s.clone()
                } else {
                    serde_json::to_string(s).unwrap_or_else(|_| "{}".to_string())
                }
            }
            Some(other) => serde_json::to_string(other).unwrap_or_else(|_| "{}".to_string()),
            None => "{}".to_string(),
        };
        return Some((name, args_json));
    }

    None
}

/// Zero-latency streaming state machine for Qwen4 `<tool_call>...</tool_call>` blocks.
/// - Streams normal assistant prose immediately without holding back complete sentences.
/// - Only holds a tiny trailing suffix (at most 10 bytes) if text ends with a partial prefix of `"<tool_call>"`.
/// - Recognizes BOTH Qwen4 special control token IDs (`tool_call_start_id` / `tool_call_end_id`)
///   AND literal `"<tool_call>"` / `"</tool_call>"` tag strings split across BPE chunks!
pub struct ToolCallStreamParser {
    call_id_prefix: String,
    param_types: HashMap<String, HashMap<String, String>>,
    in_tool_call: bool,
    pending_text: String,
    tool_buf: String,
    emitted_calls: usize,
}

const OPEN_TAG: &str = "<tool_call>";
const CLOSE_TAG: &str = "</tool_call>";

impl ToolCallStreamParser {
    pub fn new(call_id_prefix: String, tools: &[Value]) -> Self {
        Self {
            call_id_prefix,
            param_types: build_param_type_map(tools),
            in_tool_call: false,
            pending_text: String::new(),
            tool_buf: String::new(),
            emitted_calls: 0,
        }
    }

    pub fn emitted_call_count(&self) -> usize {
        self.emitted_calls
    }

    fn emit_parsed_tool(&mut self, events: &mut Vec<ParsedToolEvent>) {
        let body = std::mem::take(&mut self.tool_buf);
        if let Some((name, arguments)) = parse_tool_call_body(&body, &self.param_types) {
            let index = self.emitted_calls;
            self.emitted_calls += 1;
            events.push(ParsedToolEvent::ToolCall {
                index,
                id: format!("{}_{}", self.call_id_prefix, index),
                name,
                arguments,
            });
        } else if !body.is_empty() {
            // Malformed tool_call fallback: never silently lose model text
            events.push(ParsedToolEvent::Content(format!("{OPEN_TAG}{body}{CLOSE_TAG}")));
        }
    }

    fn flush_safe_pending(&mut self, events: &mut Vec<ParsedToolEvent>) {
        if self.pending_text.is_empty() {
            return;
        }
        // Check longest suffix of `pending_text` that is a non-empty prefix of `<tool_call>`
        let max_keep = self.pending_text.len().min(OPEN_TAG.len() - 1);
        let mut keep = 0usize;
        for k in (1..=max_keep).rev() {
            let start = self.pending_text.len() - k;
            if self.pending_text.is_char_boundary(start)
                && OPEN_TAG.starts_with(&self.pending_text[start..])
            {
                keep = k;
                break;
            }
        }
        let emit_len = self.pending_text.len() - keep;
        if emit_len > 0 {
            let chunk: String = self.pending_text.drain(..emit_len).collect();
            events.push(ParsedToolEvent::Content(chunk));
        }
    }

    pub fn push_token(
        &mut self,
        text: &str,
        is_tool_start: bool,
        is_tool_end: bool,
    ) -> Vec<ParsedToolEvent> {
        let mut events = Vec::new();

        if is_tool_start {
            if !self.in_tool_call {
                if !self.pending_text.is_empty() {
                    events.push(ParsedToolEvent::Content(std::mem::take(&mut self.pending_text)));
                }
                self.in_tool_call = true;
                self.tool_buf.clear();
            }
            return events;
        }

        if is_tool_end {
            if self.in_tool_call {
                self.in_tool_call = false;
                self.emit_parsed_tool(&mut events);
            }
            return events;
        }

        if !self.in_tool_call {
            self.pending_text.push_str(text);
            loop {
                if let Some(pos) = self.pending_text.find(OPEN_TAG) {
                    if pos > 0 {
                        let before: String = self.pending_text.drain(..pos).collect();
                        events.push(ParsedToolEvent::Content(before));
                    }
                    self.pending_text.drain(..OPEN_TAG.len());
                    self.in_tool_call = true;
                    let rest = std::mem::take(&mut self.pending_text);
                    self.tool_buf.push_str(&rest);
                    // Handle case where close tag arrived in the same chunk!
                    if let Some(cpos) = self.tool_buf.find(CLOSE_TAG) {
                        let tail = self.tool_buf.split_off(cpos + CLOSE_TAG.len());
                        self.tool_buf.truncate(cpos);
                        self.in_tool_call = false;
                        self.emit_parsed_tool(&mut events);
                        self.pending_text.push_str(&tail);
                        continue;
                    }
                    break;
                } else {
                    self.flush_safe_pending(&mut events);
                    break;
                }
            }
        } else {
            self.tool_buf.push_str(text);
            if let Some(cpos) = self.tool_buf.find(CLOSE_TAG) {
                let tail = self.tool_buf.split_off(cpos + CLOSE_TAG.len());
                self.tool_buf.truncate(cpos);
                self.in_tool_call = false;
                self.emit_parsed_tool(&mut events);
                if !tail.is_empty() {
                    events.extend(self.push_token(&tail, false, false));
                }
            }
        }

        events
    }

    pub fn finish(&mut self) -> Vec<ParsedToolEvent> {
        let mut events = Vec::new();
        if !self.pending_text.is_empty() {
            events.push(ParsedToolEvent::Content(std::mem::take(&mut self.pending_text)));
        }
        if self.in_tool_call && !self.tool_buf.is_empty() {
            // If truncated before </tool_call> (e.g., max_tokens), try parsing complete </function> first
            if self.tool_buf.contains("</function>") {
                self.in_tool_call = false;
                self.emit_parsed_tool(&mut events);
            } else {
                let raw = std::mem::take(&mut self.tool_buf);
                self.in_tool_call = false;
                events.push(ParsedToolEvent::Content(format!("{OPEN_TAG}{raw}")));
            }
        }
        events
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn parses_qwen4_xml_tool_call_with_schema_coercion() {
        let tools = vec![json!({
            "type": "function",
            "function": {
                "name": "get_weather",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": { "type": "string" },
                        "days": { "type": "integer" },
                        "zip_code": { "type": "string" },
                        "metric": { "type": "boolean" }
                    }
                }
            }
        })];
        let mut p = ToolCallStreamParser::new("call_test".into(), &tools);
        let mut evs = Vec::new();
        evs.extend(p.push_token("Let me check.", false, false));
        evs.extend(p.push_token("<tool_call>", true, false));
        evs.extend(p.push_token("\n<function=get_weather>\n", false, false));
        evs.extend(p.push_token("<parameter=city>\nShanghai\n</parameter>\n", false, false));
        evs.extend(p.push_token("<parameter=days>\n3\n</parameter>\n", false, false));
        evs.extend(p.push_token("<parameter=zip_code>\n200000\n</parameter>\n", false, false));
        evs.extend(p.push_token("<parameter=metric>\ntrue\n</parameter>\n", false, false));
        evs.extend(p.push_token("</function>\n", false, false));
        evs.extend(p.push_token("</tool_call>", false, true));
        evs.extend(p.finish());

        assert_eq!(p.emitted_call_count(), 1);
        assert_eq!(evs[0], ParsedToolEvent::Content("Let me check.".into()));
        match &evs[1] {
            ParsedToolEvent::ToolCall { index, id, name, arguments } => {
                assert_eq!(*index, 0);
                assert_eq!(id, "call_test_0");
                assert_eq!(name, "get_weather");
                let v: Value = serde_json::from_str(arguments).unwrap();
                assert_eq!(v["city"], json!("Shanghai"));
                assert_eq!(v["days"], json!(3));
                assert_eq!(v["zip_code"], json!("200000")); // kept as string per schema!
                assert_eq!(v["metric"], json!(true));
            }
            other => panic!("unexpected: {other:?}"),
        }
    }

    #[test]
    fn parses_parallel_split_tag_tool_calls() {
        let mut p = ToolCallStreamParser::new("call_p".into(), &[]);
        let chunks = [
            "Checking ",
            "<tool",
            "_call>\n<function=add>\n<parameter=a>\n2\n</parameter>\n<parameter=b>\n5\n</parameter>\n</function>\n</tool_call>",
            "<tool_call>\n{\"name\":\"mul\",\"arguments\":{\"x\":3,\"y\":4}}\n</tool_call>",
        ];
        let mut calls = Vec::new();
        let mut text = String::new();
        for c in chunks {
            for ev in p.push_token(c, false, false) {
                match ev {
                    ParsedToolEvent::Content(s) => text.push_str(&s),
                    tc => calls.push(tc),
                }
            }
        }
        for ev in p.finish() {
            if let ParsedToolEvent::Content(s) = ev { text.push_str(&s); }
        }
        assert_eq!(text, "Checking ");
        assert_eq!(calls.len(), 2);
        assert_eq!(p.emitted_call_count(), 2);
    }
}
