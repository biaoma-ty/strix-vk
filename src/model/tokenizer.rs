use anyhow::Result;
use std::collections::HashMap;

use super::gguf::GgufFile;

/// Tool call record attached to an assistant ChatML message.
#[derive(Debug, Clone)]
pub struct ChatToolCall {
    pub id: Option<String>,
    pub name: String,
    pub arguments: serde_json::Value,
}

/// Chat message representation for Qwen4 ChatML formatting (including tools & tool results).
#[derive(Debug, Clone)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
    pub reasoning: Option<String>,
    pub tool_calls: Vec<ChatToolCall>,
    pub tool_call_id: Option<String>,
}

impl ChatMessage {
    pub fn text(role: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: role.into(),
            content: content.into(),
            reasoning: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
        }
    }
}

/// Incremental UTF-8 decoder for streaming BPE tokens that may split multi-byte UTF-8 sequences.
#[derive(Default, Debug, Clone)]
pub struct Utf8StreamDecoder {
    pending: Vec<u8>,
}

impl Utf8StreamDecoder {
    pub fn new() -> Self {
        Self { pending: Vec::new() }
    }

    pub fn push_bytes(&mut self, bytes: &[u8]) -> String {
        self.pending.extend_from_slice(bytes);
        let mut out = String::new();
        loop {
            match std::str::from_utf8(&self.pending) {
                Ok(s) => {
                    out.push_str(s);
                    self.pending.clear();
                    break;
                }
                Err(e) => {
                    let valid = e.valid_up_to();
                    if valid > 0 {
                        out.push_str(unsafe { std::str::from_utf8_unchecked(&self.pending[..valid]) });
                    }
                    if let Some(err_len) = e.error_len() {
                        // Invalid UTF-8 byte sequence: emit replacement char and skip invalid bytes
                        out.push('\u{FFFD}');
                        self.pending.drain(..valid + err_len);
                    } else {
                        // Incomplete trailing UTF-8 sequence: keep waiting for next token
                        self.pending.drain(..valid);
                        break;
                    }
                }
            }
        }
        out
    }

    pub fn flush(&mut self) -> String {
        if self.pending.is_empty() {
            return String::new();
        }
        let s = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        s
    }
}

/// Byte-level GPT2/Qwen4 BPE tokenizer directly loaded from GGUF metadata,
/// with Qwen4 ChatML special-token & streaming UTF-8 support.
pub struct BpeTokenizer {
    tokens: Vec<String>,
    token_to_id: HashMap<String, u32>,
    merges: HashMap<(String, String), usize>,
    byte_to_char: [char; 256],
    char_to_byte: HashMap<char, u8>,
    pub eos_id: u32,
    pub eot_id: u32,
    pub im_start_id: u32,
    pub im_end_id: u32,
    pub think_start_id: u32,
    pub think_end_id: u32,
    pub tool_call_start_id: u32,
    pub tool_call_end_id: u32,
    pub tool_response_start_id: u32,
    pub tool_response_end_id: u32,
}

impl BpeTokenizer {
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self> {
        let tokens = gguf.meta("tokenizer.ggml.tokens")?.as_string_vec()?;
        let merges_raw = gguf.meta("tokenizer.ggml.merges")?.as_string_vec()?;
        let eos_id = gguf
            .meta("tokenizer.ggml.eos_token_id")
            .and_then(|v| v.as_u32())
            .unwrap_or(248046);

        let mut token_to_id = HashMap::with_capacity(tokens.len());
        for (i, t) in tokens.iter().enumerate() {
            token_to_id.insert(t.clone(), i as u32);
        }

        let eot_id = token_to_id.get("<|endoftext|>").copied().unwrap_or(248044);
        let im_start_id = token_to_id.get("<|im_start|>").copied().unwrap_or(248045);
        let im_end_id = token_to_id.get("<|im_end|>").copied().unwrap_or(eos_id);
        let think_start_id = token_to_id.get("<think>").copied().unwrap_or(248068);
        let think_end_id = token_to_id.get("</think>").copied().unwrap_or(248069);
        let tool_call_start_id = token_to_id.get("<tool_call>").copied().unwrap_or(248058);
        let tool_call_end_id = token_to_id.get("</tool_call>").copied().unwrap_or(248059);
        let tool_response_start_id = token_to_id.get("<tool_response>").copied().unwrap_or(248066);
        let tool_response_end_id = token_to_id.get("</tool_response>").copied().unwrap_or(248067);

        let mut merges = HashMap::with_capacity(merges_raw.len());
        for (rank, m) in merges_raw.iter().enumerate() {
            if let Some((a, b)) = m.split_once(' ') {
                merges.insert((a.to_owned(), b.to_owned()), rank);
            }
        }

        // Standard GPT-2 bytes_to_unicode mapping
        let mut bs: Vec<u8> = Vec::with_capacity(256);
        for b in b'!'..=b'~' { bs.push(b); }
        for b in 0xA1u8..=0xACu8 { bs.push(b); }
        for b in 0xAEu8..=0xFFu8 { bs.push(b); }
        let mut cs: Vec<u32> = bs.iter().map(|&b| b as u32).collect();
        let mut n = 0u32;
        for b in 0u8..=255u8 {
            if !bs.contains(&b) {
                bs.push(b);
                cs.push(256 + n);
                n += 1;
            }
        }
        let mut byte_to_char = ['\0'; 256];
        let mut char_to_byte = HashMap::with_capacity(256);
        for (&b, &c) in bs.iter().zip(cs.iter()) {
            let ch = char::from_u32(c).unwrap();
            byte_to_char[b as usize] = ch;
            char_to_byte.insert(ch, b);
        }

        Ok(Self {
            tokens,
            token_to_id,
            merges,
            byte_to_char,
            char_to_byte,
            eos_id,
            eot_id,
            im_start_id,
            im_end_id,
            think_start_id,
            think_end_id,
            tool_call_start_id,
            tool_call_end_id,
            tool_response_start_id,
            tool_response_end_id,
        })
    }

    #[inline]
    pub fn is_stop_token(&self, id: u32) -> bool {
        id == self.eos_id || id == self.eot_id || id == self.im_end_id
    }

    #[inline]
    pub fn is_special_control(&self, id: u32) -> bool {
        id == self.eos_id
            || id == self.eot_id
            || id == self.im_start_id
            || id == self.im_end_id
            || id == self.think_start_id
            || id == self.think_end_id
            || id == self.tool_call_start_id
            || id == self.tool_call_end_id
            || id == self.tool_response_start_id
            || id == self.tool_response_end_id
    }

    /// Encode plain text (no special token injection) using GPT-2/Qwen4 byte-level BPE.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut ids = Vec::new();
        let mut chunks: Vec<&str> = Vec::new();
        let bytes = text.as_bytes();
        let mut i = 0;
        while i < bytes.len() {
            let start = i;
            if bytes[i] == b' ' && i + 1 < bytes.len() && bytes[i + 1].is_ascii_alphabetic() {
                i += 1;
                while i < bytes.len() && bytes[i].is_ascii_alphabetic() {
                    i += 1;
                }
            } else if bytes[i].is_ascii_alphabetic() {
                while i < bytes.len() && bytes[i].is_ascii_alphabetic() {
                    i += 1;
                }
            } else if bytes[i].is_ascii_digit() {
                i += 1; // Qwen splits single digits
            } else {
                let ch = text[i..].chars().next().unwrap();
                i += ch.len_utf8();
            }
            chunks.push(&text[start..i]);
        }

        for chunk in chunks {
            let mut word: Vec<String> = chunk
                .as_bytes()
                .iter()
                .map(|&b| self.byte_to_char[b as usize].to_string())
                .collect();

            loop {
                if word.len() < 2 {
                    break;
                }
                let mut best_rank = usize::MAX;
                let mut best_idx = None;
                for j in 0..word.len() - 1 {
                    if let Some(&rank) = self.merges.get(&(word[j].clone(), word[j + 1].clone())) {
                        if rank < best_rank {
                            best_rank = rank;
                            best_idx = Some(j);
                        }
                    }
                }
                match best_idx {
                    Some(j) => {
                        let merged = format!("{}{}", word[j], word[j + 1]);
                        word[j] = merged;
                        word.remove(j + 1);
                    }
                    None => break,
                }
            }

            for piece in word {
                if let Some(&id) = self.token_to_id.get(&piece) {
                    ids.push(id);
                }
            }
        }
        ids
    }

    /// Apply Qwen4 ChatML template without tools (backward-compatible wrapper).
    pub fn encode_chat(
        &self,
        messages: &[ChatMessage],
        enable_thinking: bool,
    ) -> (Vec<u32>, Option<usize>) {
        self.encode_chat_with_tools(messages, &[], enable_thinking, None)
    }

    /// Apply official Qwen4 ChatML template including native `<tools>` XML schema injection,
    /// `<tool_call>` special token IDs, multi-turn `assistant.tool_calls`, and `tool_call_id`
    /// ordering (exact match with Qwen4 GGUF `tokenizer.chat_template`, immune to injection!).
    /// Returns `(prompt_token_ids, system_prefix_end_len)`.
    pub fn encode_chat_with_tools(
        &self,
        messages: &[ChatMessage],
        tools: &[serde_json::Value],
        enable_thinking: bool,
        reasoning_effort: Option<&str>,
    ) -> (Vec<u32>, Option<usize>) {
        let mut ids = Vec::with_capacity(if tools.is_empty() { 256 } else { 1024 });
        let mut system_end: Option<usize> = None;

        // 1. Official Qwen4 system preamble when tools are supplied (cached as shared Prefix State!)
        if !tools.is_empty() {
            let effort = if !enable_thinking {
                "off"
            } else {
                match reasoning_effort {
                    Some("low") => "low",
                    Some("xhigh") => "xhigh",
                    _ => "high",
                }
            };
            ids.push(self.im_start_id);
            ids.extend(self.encode(&format!(
                "system\nReasoning effort is set to {effort}.\n\n\
                 # Tools\n\n\
                 You may call one or more functions to assist with the user query.\n\n\
                 You are provided with function signatures within <tools></tools> XML tags:\n\
                 <tools>\n"
            )));
            for tool in tools {
                let normalized = if tool.get("type").and_then(|v| v.as_str()) == Some("function")
                    && tool.get("function").is_some()
                {
                    tool.clone()
                } else if let Some(f) = tool.get("function") {
                    serde_json::json!({ "type": "function", "function": f })
                } else {
                    serde_json::json!({ "type": "function", "function": tool })
                };
                if let Ok(s) = serde_json::to_string(&normalized) {
                    ids.extend(self.encode(&s));
                    ids.extend(self.encode("\n"));
                }
            }
            ids.extend(self.encode(
                "</tools>\n\nIf you choose to call a function, use exactly this format:\n",
            ));
            ids.push(self.tool_call_start_id);
            ids.extend(self.encode(
                "\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n",
            ));
            ids.push(self.tool_call_end_id);
            ids.push(self.im_end_id);
            ids.extend(self.encode("\n"));
            system_end = Some(ids.len());
        }

        // 2. Reorder consecutive `role == "tool"` runs to match preceding assistant `tool_calls[].id` order
        let mut ordered: Vec<&ChatMessage> = Vec::with_capacity(messages.len());
        let mut last_call_ids: Vec<String> = Vec::new();
        let mut pending_tools: Vec<(Option<usize>, usize, &ChatMessage)> = Vec::new();
        let mut unresolved = false;
        fn flush_tools<'a>(
            ordered: &mut Vec<&'a ChatMessage>,
            pending: &mut Vec<(Option<usize>, usize, &'a ChatMessage)>,
            unres: &mut bool,
        ) {
            if !pending.is_empty() {
                if !*unres {
                    pending.sort_by_key(|&(pos, orig, _)| (pos.unwrap_or(usize::MAX), orig));
                }
                for (_, _, m) in pending.drain(..) {
                    ordered.push(m);
                }
                *unres = false;
            }
        }
        for (orig_i, m) in messages.iter().enumerate() {
            if m.role == "tool" {
                let matched_pos = m
                    .tool_call_id
                    .as_deref()
                    .and_then(|cid| last_call_ids.iter().position(|x| x == cid));
                if matched_pos.is_none() {
                    unresolved = true;
                }
                pending_tools.push((matched_pos, orig_i, m));
            } else {
                flush_tools(&mut ordered, &mut pending_tools, &mut unresolved);
                if m.role == "assistant" {
                    last_call_ids = m
                        .tool_calls
                        .iter()
                        .filter_map(|tc| tc.id.clone())
                        .collect();
                }
                ordered.push(m);
            }
        }
        flush_tools(&mut ordered, &mut pending_tools, &mut unresolved);

        let last_user_idx = ordered
            .iter()
            .rposition(|m| m.role == "user")
            .map(|i| i as isize)
            .unwrap_or(-1);

        for (idx, msg) in ordered.iter().enumerate() {
            let role = if msg.role == "developer" {
                "system"
            } else {
                msg.role.as_str()
            };
            match role {
                "system" | "user" => {
                    ids.push(self.im_start_id);
                    ids.extend(self.encode(&format!("{role}\n")));
                    ids.extend(self.encode(&msg.content));
                    ids.push(self.im_end_id);
                    ids.extend(self.encode("\n"));
                    if role == "system" && idx == 0 {
                        system_end = Some(ids.len());
                    }
                }
                "assistant" => {
                    ids.push(self.im_start_id);
                    ids.extend(self.encode("assistant\n"));
                    ids.push(self.think_start_id);
                    if (idx as isize) >= last_user_idx {
                        if let Some(ref r) = msg.reasoning {
                            ids.extend(self.encode(r.trim()));
                        }
                    }
                    ids.push(self.think_end_id);
                    ids.extend(self.encode(msg.content.trim()));
                    for tc in &msg.tool_calls {
                        ids.push(self.tool_call_start_id);
                        ids.extend(self.encode(&format!("\n<function={}>\n", tc.name)));
                        if let Some(obj) = tc.arguments.as_object() {
                            for (k, v) in obj {
                                ids.extend(self.encode(&format!("<parameter={k}>\n")));
                                match v {
                                    serde_json::Value::String(s) => ids.extend(self.encode(s)),
                                    other => {
                                        if let Ok(js) = serde_json::to_string(other) {
                                            ids.extend(self.encode(&js));
                                        }
                                    }
                                }
                                ids.extend(self.encode("\n</parameter>\n"));
                            }
                        }
                        ids.extend(self.encode("</function>\n"));
                        ids.push(self.tool_call_end_id);
                    }
                    ids.push(self.im_end_id);
                    ids.extend(self.encode("\n"));
                }
                "tool" => {
                    ids.push(self.im_start_id);
                    ids.extend(self.encode("tool\n"));
                    ids.extend(self.encode(&msg.content));
                    ids.extend(self.encode("\n"));
                    ids.push(self.im_end_id);
                    ids.extend(self.encode("\n"));
                }
                _ => {
                    ids.push(self.im_start_id);
                    ids.extend(self.encode(&format!("{role}\n")));
                    ids.extend(self.encode(&msg.content));
                    ids.push(self.im_end_id);
                    ids.extend(self.encode("\n"));
                }
            }
        }

        // Generation prompt
        ids.push(self.im_start_id);
        ids.extend(self.encode("assistant\n"));
        ids.push(self.think_start_id);
        if !enable_thinking {
            ids.push(self.think_end_id);
        }

        (ids, system_end)
    }

    pub fn decode_token_bytes(&self, id: u32) -> Vec<u8> {
        let Some(tok) = self.tokens.get(id as usize) else {
            return format!("<unk:{id}>").into_bytes();
        };
        if self.is_special_control(id) {
            return tok.as_bytes().to_vec();
        }
        let mut bytes = Vec::with_capacity(tok.len());
        for ch in tok.chars() {
            if let Some(&b) = self.char_to_byte.get(&ch) {
                bytes.push(b);
            } else {
                let mut tmp = [0u8; 4];
                bytes.extend_from_slice(ch.encode_utf8(&mut tmp).as_bytes());
            }
        }
        bytes
    }

    pub fn decode_token(&self, id: u32) -> String {
        let bytes = self.decode_token_bytes(id);
        String::from_utf8_lossy(&bytes).into_owned()
    }
}
