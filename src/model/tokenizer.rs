use anyhow::Result;
use std::collections::HashMap;

use super::gguf::GgufFile;

/// Minimal chat message representation for Qwen4 ChatML formatting.
#[derive(Debug, Clone)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
    pub reasoning: Option<String>,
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

    /// Apply Qwen4 ChatML template (exact token IDs, immune to special-token injection!).
    /// Returns `(prompt_token_ids, system_prefix_end_len)`.
    pub fn encode_chat(
        &self,
        messages: &[ChatMessage],
        enable_thinking: bool,
    ) -> (Vec<u32>, Option<usize>) {
        let mut ids = Vec::with_capacity(256);
        let mut system_end: Option<usize> = None;

        let last_user_idx = messages
            .iter()
            .rposition(|m| m.role == "user")
            .map(|i| i as isize)
            .unwrap_or(-1);

        for (idx, msg) in messages.iter().enumerate() {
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
