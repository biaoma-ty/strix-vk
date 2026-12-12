use anyhow::Result;
use serde::Serialize;
use std::collections::VecDeque;
use std::sync::{mpsc, Arc, Mutex};
use std::time::Instant;

use crate::model::mtp::{SpecMode, SpeculativeEngine, DEFAULT_MTP_SHORTLIST};
use crate::model::path_b::{BatchTokenInput, PathBEngine, KV_PAGE_SIZE};
use crate::model::qwen4::Qwen4Engine;
use crate::model::tokenizer::Utf8StreamDecoder;
use crate::serve::prefix_cache::PrefixStateCache;
use crate::vk::{GpuProfiler, UmaAllocator, VkContext};

pub const DEFAULT_PREFILL_CHUNK: usize = 512;

#[derive(Debug, Clone)]
pub struct SamplingParams {
    pub max_tokens: usize,
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub stop: Vec<String>,
    pub seed: u64,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            max_tokens: 128,
            temperature: 0.0,
            top_k: 40,
            top_p: 0.95,
            stop: Vec::new(),
            seed: 42,
        }
    }
}

#[allow(dead_code)]
#[derive(Debug, Clone)]
pub enum StreamEvent {
    Token {
        token_id: u32,
        text: String,
        is_reasoning: bool,
        path: &'static str, // "A" or "B"
    },
    Done {
        finish_reason: String,
        prompt_tokens: usize,
        completion_tokens: usize,
        cached_prefix_tokens: usize,
        ttft_ms: f64,
        total_ms: f64,
    },
    Error(String),
}

pub struct IncomingRequest {
    pub prompt_tokens: Vec<u32>,
    pub system_prefix_end: Option<usize>,
    pub params: SamplingParams,
    pub is_chat: bool,
    pub enable_thinking: bool,
    pub tx: Option<mpsc::Sender<StreamEvent>>,
}

#[derive(Debug, Clone, Serialize, Default)]
pub struct EngineMetrics {
    pub active_requests: usize,
    pub waiting_requests: usize,
    pub max_slots: usize,
    pub free_slots: usize,
    pub free_kv_pages: usize,
    pub current_path: String,
    pub path_a_steps: u64,
    pub path_b_steps: u64,
    pub path_a_tokens: u64,
    pub path_b_tokens: u64,
    pub path_a_gpu_ms: f64,
    pub path_b_gpu_ms: f64,
    pub path_a_tok_s: f64,
    pub path_b_tok_s: f64,
    pub path_a_to_b_switches: u64,
    pub path_b_to_a_switches: u64,
    pub total_sync_ms: f64,
    pub prefill_chunks: u64,
    pub prefill_tokens: u64,
    pub prefill_gpu_ms: f64,
    pub prefill_tok_s: f64,
    pub prefix_cache_entries: usize,
    pub prefix_cache_max_entries: usize,
    pub prefix_cache_hits: u64,
    pub prefix_cache_misses: u64,
    pub prefix_tokens_saved: u64,
    pub prefix_restore_ms: f64,
    pub spec_mode: String,
    pub spec_draft_proposed: u64,
    pub spec_draft_accepted: u64,
    pub spec_accept_rate: f64,
    pub total_requests_completed: u64,
}

struct PathAOwner {
    req_id: u64,
    slot_id: u32,
    kv_synced_pos: usize,
}

pub struct ManagedSeq {
    pub req_id: u64,
    pub slot_id: u32,
    pub prompt_tokens: Vec<u32>,
    pub system_prefix_end: Option<usize>,
    pub history: Vec<u32>,
    pub pending_tok: Option<u32>,
    pub generated: Vec<u32>,
    pub params: SamplingParams,
    pub is_chat: bool,
    pub in_thinking: bool,
    pub cache_checked: bool,
    pub cached_prefix_tokens: usize,
    pub cached_mtp_entry: Option<usize>,
    pub utf8: Utf8StreamDecoder,
    pub text_tail: String,
    pub created_at: Instant,
    pub first_token_at: Option<Instant>,
    pub tx: Option<mpsc::Sender<StreamEvent>>,
}

#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct CompletedSeqResult {
    pub req_id: u64,
    pub generated: Vec<u32>,
    pub text: String,
    pub finish_reason: String,
    pub prompt_tokens: usize,
    pub cached_prefix_tokens: usize,
    pub ttft_ms: f64,
    pub total_ms: f64,
}

/// Unified Dual-Path Serving Engine combining:
///   - Path A (Single-User Static CB, ~88.4 tok/s GPU / 85.9 tok/s Wall)
///   - Path B (High-Concurrency Continuous Batching + Paged KV + Indirect Grouped WMMA, up to 1,000+ tok/s)
///   - In-Register Chunked Prefill (1,531 tok/s PP512)
///   - Hybrid Prefix State Cache (30L DeltaNet snapshots + zero-copy refcounted 10L QSA KV pages)
///   - Automatic < 0.25 ms GPU State Sync switching seamlessly between Path A and Path B!
pub struct DualPathEngine {
    pub path_a: Qwen4Engine,
    pub path_b: PathBEngine,
    pub prefix_cache: PrefixStateCache,
    pub spec: Option<SpeculativeEngine>,
    pub max_ctx: usize,
    pub prefill_chunk_size: usize,
    pub active: Vec<ManagedSeq>,
    pub waiting: VecDeque<(u64, IncomingRequest)>,
    pub completed_buffer: Vec<CompletedSeqResult>,
    next_req_id: u64,
    path_a_owner: Option<PathAOwner>,
    mtp_owner_req_id: Option<u64>,
    pub metrics: EngineMetrics,
    shared_metrics: Arc<Mutex<EngineMetrics>>,
}

impl DualPathEngine {
    pub fn new(
        path_a: Qwen4Engine,
        ctx: &VkContext,
        alloc: &UmaAllocator,
        max_slots: usize,
        max_ctx: usize,
        prefix_cache_entries: usize,
        deltanet_mode: u32,
    ) -> Result<Self> {
        Self::new_with_spec(
            path_a,
            ctx,
            alloc,
            max_slots,
            max_ctx,
            prefix_cache_entries,
            deltanet_mode,
            SpecMode::Off,
            2,
            DEFAULT_MTP_SHORTLIST,
        )
    }

    pub fn new_with_spec(
        mut path_a: Qwen4Engine,
        ctx: &VkContext,
        alloc: &UmaAllocator,
        max_slots: usize,
        max_ctx: usize,
        prefix_cache_entries: usize,
        deltanet_mode: u32,
        spec_mode: SpecMode,
        mtp_draft_len: usize,
        mtp_shortlist: usize,
    ) -> Result<Self> {
        let scratch_batch = max_slots.max(DEFAULT_PREFILL_CHUNK);
        let path_b = PathBEngine::new_with_slots(
            &path_a,
            ctx,
            alloc,
            max_slots,
            scratch_batch,
            max_ctx,
            deltanet_mode,
        )?;
        let n_dn = path_a.cfg.is_recr.iter().filter(|&&b| b).count();
        let prefix_cache = PrefixStateCache::new(ctx, alloc, n_dn, prefix_cache_entries, deltanet_mode)?;
        let spec = if spec_mode != SpecMode::Off {
            Some(SpeculativeEngine::new_with_shortlist(
                &path_a,
                ctx,
                alloc,
                spec_mode,
                mtp_draft_len,
                mtp_shortlist,
            )?)
        } else {
            None
        };

        // Release dead repacked weight pages (~21.5 GiB) from the full GGUF mmap;
        // retain only `token_embd.weight` + `per_layer_token_embd.weight` for CPU lookup!
        let freed = path_a
            .gguf
            .shrink_to_runtime_tensors(&["token_embd.weight", "per_layer_token_embd.weight"])?;
        if freed > 0 {
            println!(
                "  Trimmed GGUF mmap to runtime tables (freed {:.2} GiB dead weight pages from OS RAM)",
                freed as f64 / (1024.0 * 1024.0 * 1024.0)
            );
        }

        let mut metrics = EngineMetrics::default();
        metrics.max_slots = max_slots;
        metrics.free_slots = path_b.pool.free_slot_count();
        metrics.free_kv_pages = path_b.pool.free_page_count();
        metrics.current_path = "idle".to_string();
        metrics.prefix_cache_max_entries = prefix_cache_entries;
        metrics.spec_mode = format!("{spec_mode:?}").to_ascii_lowercase();

        let shared_metrics = Arc::new(Mutex::new(metrics.clone()));

        Ok(Self {
            path_a,
            path_b,
            prefix_cache,
            spec,
            max_ctx,
            prefill_chunk_size: DEFAULT_PREFILL_CHUNK,
            active: Vec::with_capacity(max_slots),
            waiting: VecDeque::new(),
            completed_buffer: Vec::new(),
            next_req_id: 1,
            path_a_owner: None,
            mtp_owner_req_id: None,
            metrics,
            shared_metrics,
        })
    }

    pub fn shared_metrics_handle(&self) -> Arc<Mutex<EngineMetrics>> {
        Arc::clone(&self.shared_metrics)
    }

    pub fn total_uma_bytes(&self) -> u64 {
        self.path_a.uma_bytes()
            + self.path_b.uma_bytes()
            + self.prefix_cache.total_bytes
            + self.spec.as_ref().map(|s| s.uma_bytes()).unwrap_or(0)
    }

    pub fn submit(&mut self, req: IncomingRequest) -> u64 {
        let id = self.next_req_id;
        self.next_req_id += 1;
        self.waiting.push_back((id, req));
        id
    }

    pub fn has_work(&self) -> bool {
        !self.active.is_empty() || !self.waiting.is_empty()
    }

    pub fn publish_metrics(&mut self) {
        self.metrics.active_requests = self.active.len();
        self.metrics.waiting_requests = self.waiting.len();
        self.metrics.free_slots = self.path_b.pool.free_slot_count();
        self.metrics.free_kv_pages = self.path_b.pool.free_page_count();
        self.metrics.path_a_tok_s = if self.metrics.path_a_gpu_ms > 0.0 {
            self.metrics.path_a_tokens as f64 * 1000.0 / self.metrics.path_a_gpu_ms
        } else {
            0.0
        };
        self.metrics.path_b_tok_s = if self.metrics.path_b_gpu_ms > 0.0 {
            self.metrics.path_b_tokens as f64 * 1000.0 / self.metrics.path_b_gpu_ms
        } else {
            0.0
        };
        self.metrics.prefill_tok_s = if self.metrics.prefill_gpu_ms > 0.0 {
            self.metrics.prefill_tokens as f64 * 1000.0 / self.metrics.prefill_gpu_ms
        } else {
            0.0
        };
        self.metrics.prefix_cache_entries = self.prefix_cache.active_entries();
        self.metrics.prefix_cache_hits = self.prefix_cache.stats.hits;
        self.metrics.prefix_cache_misses = self.prefix_cache.stats.misses;
        self.metrics.prefix_tokens_saved = self.prefix_cache.stats.tokens_saved;
        self.metrics.prefix_restore_ms = self.prefix_cache.stats.total_restore_ms;
        if let Some(ref sp) = self.spec {
            self.metrics.spec_draft_proposed = sp.stats.draft_proposed;
            self.metrics.spec_draft_accepted = sp.stats.draft_accepted;
            self.metrics.spec_accept_rate = sp.stats.accept_rate();
        }
        if self.active.is_empty() && self.waiting.is_empty() {
            self.metrics.current_path = "idle".to_string();
        }
        if let Ok(mut guard) = self.shared_metrics.lock() {
            *guard = self.metrics.clone();
        }
    }

    /// Flush Path A live state back to its `PagedStatePool` slot before transitioning to Path B.
    fn flush_path_a_to_slot(&mut self, ctx: &VkContext, prof: &GpuProfiler) -> Result<()> {
        self.mtp_owner_req_id = None;
        if let Some(ref mut sp) = self.spec {
            sp.flush_opt_to_engine(&self.path_a, ctx, prof)?;
        }
        let Some(owner) = self.path_a_owner.take() else {
            return Ok(());
        };
        if let Some(seq) = self.active.iter().find(|s| s.req_id == owner.req_id) {
            let new_len = seq.history.len();
            let sync_s = self.path_b.sync_path_a_to_slot(
                &self.path_a,
                ctx,
                prof,
                owner.slot_id,
                owner.kv_synced_pos,
                new_len,
            )?;
            self.metrics.path_a_to_b_switches += 1;
            self.metrics.total_sync_ms += sync_s * 1e3;
        }
        Ok(())
    }

    /// Ensure the single active sequence is loaded into Path A state for full-speed 88 tok/s static-CB decode.
    fn ensure_path_a_owner(&mut self, seq_idx: usize, ctx: &VkContext, prof: &GpuProfiler) -> Result<()> {
        let req_id = self.active[seq_idx].req_id;
        if let Some(ref owner) = self.path_a_owner {
            if owner.req_id == req_id {
                return Ok(());
            }
        }
        self.flush_path_a_to_slot(ctx, prof)?;
        let slot_id = self.active[seq_idx].slot_id;
        let seq_len = self.active[seq_idx].history.len();
        let sync_s = self.path_b.sync_slot_to_path_a(
            &mut self.path_a,
            ctx,
            prof,
            slot_id,
            seq_len,
            &self.active[seq_idx].history,
        )?;
        self.path_a_owner = Some(PathAOwner {
            req_id,
            slot_id,
            kv_synced_pos: seq_len,
        });
        self.metrics.path_b_to_a_switches += 1;
        self.metrics.total_sync_ms += sync_s * 1e3;
        Ok(())
    }

    fn admit_waiting(&mut self) {
        while let Some((req_id, mut req)) = self.waiting.pop_front() {
            if req.prompt_tokens.is_empty() {
                if let Some(tx) = req.tx {
                    let _ = tx.send(StreamEvent::Error("Empty prompt".to_string()));
                }
                continue;
            }
            if req.prompt_tokens.len() >= self.max_ctx {
                req.prompt_tokens.truncate(self.max_ctx.saturating_sub(1));
            }
            let Some(slot_id) = self.path_b.pool.alloc_slot() else {
                self.waiting.push_front((req_id, req));
                break;
            };
            self.active.push(ManagedSeq {
                req_id,
                slot_id,
                prompt_tokens: req.prompt_tokens,
                system_prefix_end: req.system_prefix_end,
                history: Vec::new(),
                pending_tok: None,
                generated: Vec::new(),
                params: req.params,
                is_chat: req.is_chat,
                in_thinking: req.is_chat && req.enable_thinking,
                cache_checked: false,
                cached_prefix_tokens: 0,
                cached_mtp_entry: None,
                utf8: Utf8StreamDecoder::new(),
                text_tail: String::new(),
                created_at: Instant::now(),
                first_token_at: None,
                tx: req.tx,
            });
        }
    }

    /// Lazy Prefix State Cache lookup right before a sequence starts prefill.
    /// Running this lazily (instead of eagerly at admit time) solves the multi-Agent thundering herd:
    /// Request #1 prefills & caches the shared system prompt, then Requests #2..#N immediately hit cache!
    fn check_prefix_cache_for_seq(
        &mut self,
        seq_idx: usize,
        ctx: &VkContext,
        prof: &GpuProfiler,
    ) -> Result<()> {
        if self.active[seq_idx].cache_checked || !self.active[seq_idx].history.is_empty() {
            return Ok(());
        }
        self.active[seq_idx].cache_checked = true;

        let matched = self
            .prefix_cache
            .find_longest_match(&self.active[seq_idx].prompt_tokens);
        if let Some((entry_idx, _)) = matched {
            let slot_id = self.active[seq_idx].slot_id;
            let (plen, _gpu_s) = self.prefix_cache.restore_to_slot(
                entry_idx,
                &mut self.path_b.pool,
                ctx,
                prof,
                slot_id,
            )?;
            let prefix_slice = self.active[seq_idx].prompt_tokens[..plen].to_vec();
            self.active[seq_idx].history = prefix_slice;
            self.active[seq_idx].cached_prefix_tokens = plen;
            if self.prefix_cache.entry_has_mtp_kv(entry_idx) {
                self.active[seq_idx].cached_mtp_entry = Some(entry_idx);
            }
        } else {
            self.prefix_cache.record_miss();
        }
        Ok(())
    }

    /// Handle a newly produced output token for `active[idx]`. Returns `true` if sequence finished!
    fn emit_token(&mut self, idx: usize, tok: u32, path: &'static str) -> bool {
        let is_stop_tok = self.path_a.tokenizer.is_stop_token(tok);
        let think_end_id = self.path_a.tokenizer.think_end_id;
        let max_ctx = self.max_ctx;

        let seq = &mut self.active[idx];
        if seq.first_token_at.is_none() {
            seq.first_token_at = Some(Instant::now());
        }

        if is_stop_tok {
            let tail_flush = seq.utf8.flush();
            if !tail_flush.is_empty() {
                if let Some(ref tx) = seq.tx {
                    let _ = tx.send(StreamEvent::Token {
                        token_id: tok,
                        text: tail_flush,
                        is_reasoning: seq.in_thinking,
                        path,
                    });
                }
            }
            self.finish_seq(idx, "stop");
            return true;
        }

        seq.generated.push(tok);
        seq.pending_tok = Some(tok);

        // Handle Qwen4 </think> reasoning transition cleanly in chat mode
        let emit_piece: String;
        let mut emit_is_reasoning = seq.in_thinking;
        if seq.is_chat && seq.in_thinking && tok == think_end_id {
            emit_piece = seq.utf8.flush();
            emit_is_reasoning = true;
            seq.in_thinking = false;
        } else {
            let raw_bytes = self.path_a.tokenizer.decode_token_bytes(tok);
            emit_piece = seq.utf8.push_bytes(&raw_bytes);
        }

        // Check custom stop strings
        let mut hit_stop_str = false;
        if !seq.params.stop.is_empty() && !emit_piece.is_empty() && !emit_is_reasoning {
            seq.text_tail.push_str(&emit_piece);
            if seq.text_tail.len() > 256 {
                let drop_n = seq.text_tail.len() - 256;
                // Keep valid UTF-8 boundary
                let mut cut = drop_n;
                while cut < seq.text_tail.len() && !seq.text_tail.is_char_boundary(cut) {
                    cut += 1;
                }
                seq.text_tail.drain(..cut);
            }
            for s in &seq.params.stop {
                if !s.is_empty() && seq.text_tail.ends_with(s.as_str()) {
                    hit_stop_str = true;
                    break;
                }
            }
        }

        if !emit_piece.is_empty() && !hit_stop_str {
            if let Some(ref tx) = seq.tx {
                let _ = tx.send(StreamEvent::Token {
                    token_id: tok,
                    text: emit_piece,
                    is_reasoning: emit_is_reasoning,
                    path,
                });
            }
        }

        let max_hit = seq.generated.len() >= seq.params.max_tokens
            || seq.history.len() + 1 >= max_ctx;

        if hit_stop_str {
            self.finish_seq(idx, "stop");
            return true;
        }
        if max_hit {
            let tail_flush = seq.utf8.flush();
            if !tail_flush.is_empty() {
                if let Some(ref tx) = seq.tx {
                    let _ = tx.send(StreamEvent::Token {
                        token_id: tok,
                        text: tail_flush,
                        is_reasoning: seq.in_thinking,
                        path,
                    });
                }
            }
            self.finish_seq(idx, "length");
            return true;
        }
        false
    }

    fn finish_seq(&mut self, idx: usize, finish_reason: &str) {
        let seq = self.active.swap_remove(idx);
        if let Some(ref owner) = self.path_a_owner {
            if owner.req_id == seq.req_id {
                self.path_a_owner = None;
            }
        }
        if self.mtp_owner_req_id == Some(seq.req_id) {
            self.mtp_owner_req_id = None;
        }
        self.path_b.pool.free_slot(seq.slot_id);
        self.metrics.total_requests_completed += 1;

        let total_ms = seq.created_at.elapsed().as_secs_f64() * 1e3;
        let ttft_ms = seq
            .first_token_at
            .map(|t| t.duration_since(seq.created_at).as_secs_f64() * 1e3)
            .unwrap_or(total_ms);

        if let Some(tx) = seq.tx {
            let _ = tx.send(StreamEvent::Done {
                finish_reason: finish_reason.to_string(),
                prompt_tokens: seq.prompt_tokens.len(),
                completion_tokens: seq.generated.len(),
                cached_prefix_tokens: seq.cached_prefix_tokens,
                ttft_ms,
                total_ms,
            });
        } else {
            let text: String = seq
                .generated
                .iter()
                .map(|&id| self.path_a.tokenizer.decode_token(id))
                .collect();
            self.completed_buffer.push(CompletedSeqResult {
                req_id: seq.req_id,
                generated: seq.generated,
                text,
                finish_reason: finish_reason.to_string(),
                prompt_tokens: seq.prompt_tokens.len(),
                cached_prefix_tokens: seq.cached_prefix_tokens,
                ttft_ms,
                total_ms,
            });
        }
    }

    /// Execute ONE scheduling tick of the unified Dual-Path Engine:
    ///   1. Admit waiting requests up to `max_slots`.
    ///   2. Run Prefix State Cache + Chunked Prefill (for long prompts) or Path A short prefill.
    ///   3. Auto-route decode:
    ///        - `active == 1` -> Path A Static CB (~88.4 tok/s GPU)
    ///        - `active >= 2` -> Path B Continuous Batching + Grouped WMMA (up to 1,000 tok/s)
    pub fn tick(&mut self, ctx: &VkContext, prof: &GpuProfiler) -> Result<bool> {
        self.admit_waiting();
        if self.active.is_empty() {
            self.publish_metrics();
            return Ok(false);
        }

        // First, perform lazy Prefix State Cache checks on any unchecked sequences about to prefill.
        // - If a sequence has a long uncached prefill (`rem >= 64` or small-batch `rem >= 16`), run ONE
        //   Chunked Prefill immediately (and break early so subsequent sequences sharing the same prefix
        //   hit the newly populated cache entry!).
        // - When many sequences (`active >= 8`) hit a shared prefix and only have short suffixes left
        //   (`rem < 48`), batch-stepping their suffixes together in Path B avoids B redundant full-MoE reads!
        let mut long_prefill_idx: Option<usize> = None;
        for i in 0..self.active.len() {
            if self.active[i].history.len() < self.active[i].prompt_tokens.len() {
                if !self.active[i].cache_checked {
                    self.check_prefix_cache_for_seq(i, ctx, prof)?;
                }
                let rem = self.active[i].prompt_tokens.len() - self.active[i].history.len();
                let mtp_active = self
                    .spec
                    .as_ref()
                    .map(|sp| sp.has_mtp() && matches!(sp.mode, SpecMode::Mtp | SpecMode::Hybrid))
                    .unwrap_or(false);
                let solo_mtp_direct = self.active.len() == 1
                    && self.active[i].params.temperature <= 1e-4
                    && rem <= 256
                    && mtp_active
                    && ((self.active[i].history.is_empty() && self.active[i].cached_prefix_tokens == 0)
                        || self.active[i].cached_mtp_entry.is_some());
                let want_chunk = !solo_mtp_direct
                    && (rem >= 48
                        || (self.active.len() < 8 && rem >= 16)
                        || (self.active.len() == 1 && self.active[i].cached_prefix_tokens > 0 && rem >= 4));
                if want_chunk {
                    long_prefill_idx = Some(i);
                    break;
                }
            }
        }

        // Case A: Run ONE high-throughput Chunked Prefill chunk (interleaves with live decode!)
        if let Some(i) = long_prefill_idx {
            // If Path A currently holds another request's state, flush it cleanly before switching to Path B!
            if self.path_a_owner.is_some() {
                self.flush_path_a_to_slot(ctx, prof)?;
            }
            self.metrics.current_path = "prefill".to_string();

            let start_pos = self.active[i].history.len();
            let total_len = self.active[i].prompt_tokens.len();
            let rem = total_len - start_pos;
            let mut chunk_len = rem.min(self.prefill_chunk_size);

            // Smart Hybrid Prefix Checkpointing: align chunk boundary to system prompt or prompt end (multiple of 16)
            let mut checkpoint_after = false;
            if self.prefix_cache.max_entries > 0 {
                let mut target_ckpts = Vec::with_capacity(2);
                if let Some(sys_end) = self.active[i].system_prefix_end {
                    let sys_aligned = (sys_end / KV_PAGE_SIZE) * KV_PAGE_SIZE;
                    if sys_aligned >= KV_PAGE_SIZE && sys_aligned > start_pos && sys_aligned < total_len {
                        target_ckpts.push(sys_aligned);
                    }
                }
                let prompt_aligned = ((total_len.saturating_sub(1)) / KV_PAGE_SIZE) * KV_PAGE_SIZE;
                if prompt_aligned >= 32 && prompt_aligned > start_pos && prompt_aligned < total_len {
                    if !target_ckpts.contains(&prompt_aligned) {
                        target_ckpts.push(prompt_aligned);
                    }
                }
                target_ckpts.sort_unstable();
                for ckpt in target_ckpts {
                    if ckpt <= start_pos + chunk_len {
                        chunk_len = ckpt - start_pos;
                        checkpoint_after = true;
                        break;
                    }
                }
            }

            let end_pos = start_pos + chunk_len;
            let is_final = end_pos == total_len;
            let slot_id = self.active[i].slot_id;
            let (pred_tok, gpu_s, _) = self.path_b.prefill_chunk(
                &self.path_a,
                ctx,
                prof,
                slot_id,
                &self.active[i].prompt_tokens,
                start_pos,
                chunk_len,
                is_final,
            )?;

            let chunk_slice = self.active[i].prompt_tokens[start_pos..end_pos].to_vec();
            self.active[i].history.extend_from_slice(&chunk_slice);
            self.metrics.prefill_chunks += 1;
            self.metrics.prefill_tokens += chunk_len as u64;
            self.metrics.prefill_gpu_ms += gpu_s * 1e3;

            if checkpoint_after && end_pos % KV_PAGE_SIZE == 0 {
                let prefix_snap = self.active[i].prompt_tokens[..end_pos].to_vec();
                self.prefix_cache.insert_from_slot(
                    &mut self.path_b.pool,
                    ctx,
                    prof,
                    slot_id,
                    &prefix_snap,
                )?;
            }

            if is_final {
                self.emit_token(i, pred_tok, "B");
            }
            self.publish_metrics();
            return Ok(true);
        }

        // Case B: Single Active Sequence -> AUTO PATH A (Static CB 88 tok/s OR Speculative 110-240+ tok/s!)
        if self.active.len() == 1 {
            self.metrics.current_path = "A".to_string();
            let seq_idx = 0usize;

            // Fast-path: brand new uncached prompt directly on Path A (+ optional blk.40 MTP prefill!)
            if self.active[seq_idx].history.is_empty() && self.active[seq_idx].cached_prefix_tokens == 0 {
                self.flush_path_a_to_slot(ctx, prof)?;
                self.path_a.reset_state();
                let req_id = self.active[seq_idx].req_id;
                let slot_id = self.active[seq_idx].slot_id;
                self.path_a_owner = Some(PathAOwner {
                    req_id,
                    slot_id,
                    kv_synced_pos: 0,
                });
                let prompt = self.active[seq_idx].prompt_tokens.clone();
                let greedy = self.active[seq_idx].params.temperature <= 1e-4;
                let use_mtp_pf = greedy
                    && self
                        .spec
                        .as_ref()
                        .map(|sp| matches!(sp.mode, SpecMode::Mtp | SpecMode::Hybrid))
                        .unwrap_or(false);

                if use_mtp_pf {
                    // Optional PrefixStateCache checkpoint (system prompt or aligned prefix) WITH blk.40 MTP KV!
                    let ckpt_pos = if self.prefix_cache.max_entries > 0 {
                        let sys_ckpt = self.active[seq_idx]
                            .system_prefix_end
                            .map(|e| (e / KV_PAGE_SIZE) * KV_PAGE_SIZE)
                            .filter(|&c| c >= KV_PAGE_SIZE && c < prompt.len());
                        sys_ckpt.or_else(|| {
                            let pa = ((prompt.len().saturating_sub(1)) / KV_PAGE_SIZE) * KV_PAGE_SIZE;
                            if pa >= 32 && pa < prompt.len() { Some(pa) } else { None }
                        })
                    } else {
                        None
                    };

                    let (pred, pf_gpu_s) = if let Some(ckpt) = ckpt_pos {
                        let sp = self.spec.as_mut().unwrap();
                        let gs1 = sp.prefill_prefix_only(&mut self.path_a, ctx, prof, &prompt, ckpt)?;
                        // Sync trunk prefix 0..ckpt into slot_id and snapshot BOTH trunk + blk.40 KV into PrefixStateCache!
                        let _ = self.path_b.sync_path_a_to_slot(&self.path_a, ctx, prof, slot_id, 0, ckpt)?;
                        let _ = self.prefix_cache.insert_from_slot_with_mtp(
                            &mut self.path_b.pool,
                            ctx,
                            prof,
                            slot_id,
                            &prompt[..ckpt],
                            sp.mtp_kv_buffers(),
                        )?;
                        if let Some(ref mut owner) = self.path_a_owner {
                            owner.kv_synced_pos = ckpt;
                        }
                        let (p, gs2) = sp.prefill_suffix_from(&mut self.path_a, ctx, prof, &prompt[..ckpt], &prompt[ckpt..])?;
                        (p, gs1 + gs2)
                    } else {
                        let sp = self.spec.as_mut().unwrap();
                        sp.prefill_prompt(&mut self.path_a, ctx, prof, &prompt)?
                    };

                    self.active[seq_idx].history = prompt.clone();
                    self.mtp_owner_req_id = Some(req_id);
                    self.metrics.prefill_tokens += prompt.len() as u64;
                    self.metrics.prefill_gpu_ms += pf_gpu_s * 1e3;
                    self.emit_token(seq_idx, pred, "A");
                    self.publish_metrics();
                    return Ok(true);
                }

                let need_logits = self.active[seq_idx].params.temperature > 1e-4;
                let mut pred = 0u32;
                let mut pf_gpu_s = 0.0f64;
                for (ti, &tid) in prompt.iter().enumerate() {
                    let is_last = ti + 1 == prompt.len();
                    let (p, gs, _) = self.path_a.step_single_cb_with_logits(ctx, prof, tid, is_last, is_last && need_logits)?;
                    pf_gpu_s += gs;
                    self.active[seq_idx].history.push(tid);
                    if is_last {
                        pred = p;
                    }
                }
                let p = &self.active[seq_idx].params;
                let sampled = self.path_a.sample_last_logits(
                    pred,
                    p.temperature,
                    p.top_k,
                    p.top_p,
                    p.seed.wrapping_add(self.active[seq_idx].generated.len() as u64),
                );
                self.metrics.prefill_tokens += prompt.len() as u64;
                self.metrics.prefill_gpu_ms += pf_gpu_s * 1e3;
                self.emit_token(seq_idx, sampled, "A");
                self.publish_metrics();
                return Ok(true);
            }

            // Ensure single sequence's state is loaded in Path A (0 ms if already owned, ~0.35 ms once on transition!)
            self.ensure_path_a_owner(seq_idx, ctx, prof)?;

            // Handle remaining suffix after a prefix cache hit on Path A (+ restore blk.40 MTP KV if cached!)
            if self.active[seq_idx].history.len() < self.active[seq_idx].prompt_tokens.len() {
                let greedy = self.active[seq_idx].params.temperature <= 1e-4;
                if greedy {
                    if let Some(entry_idx) = self.active[seq_idx].cached_mtp_entry.take() {
                        let can_mtp = self
                            .spec
                            .as_ref()
                            .map(|sp| sp.has_mtp() && matches!(sp.mode, SpecMode::Mtp | SpecMode::Hybrid))
                            .unwrap_or(false);
                        if can_mtp {
                            let sp = self.spec.as_mut().unwrap();
                            if let Some((kb, vb)) = sp.mtp_kv_buffers_mut() {
                                if let Some(restored_len) = self.prefix_cache.restore_mtp_kv(entry_idx, kb, vb) {
                                    sp.set_mtp_kv_restored(restored_len);
                                    let prefix = self.active[seq_idx].history.clone();
                                    let suffix = self.active[seq_idx].prompt_tokens[prefix.len()..].to_vec();
                                    let (pred, gs) = sp.prefill_suffix_from(
                                        &mut self.path_a,
                                        ctx,
                                        prof,
                                        &prefix,
                                        &suffix,
                                    )?;
                                    self.active[seq_idx].history.extend_from_slice(&suffix);
                                    self.mtp_owner_req_id = Some(self.active[seq_idx].req_id);
                                    self.metrics.prefill_tokens += suffix.len() as u64;
                                    self.metrics.prefill_gpu_ms += gs * 1e3;
                                    self.emit_token(seq_idx, pred, "A");
                                    self.publish_metrics();
                                    return Ok(true);
                                }
                            }
                        }
                    }
                }
                let start = self.active[seq_idx].history.len();
                let total = self.active[seq_idx].prompt_tokens.len();
                let tok = self.active[seq_idx].prompt_tokens[start];
                let is_last = start + 1 == total;
                let need_logits = self.active[seq_idx].params.temperature > 1e-4;
                let (pred, gs, _) = self.path_a.step_single_cb_with_logits(ctx, prof, tok, is_last, is_last && need_logits)?;
                self.active[seq_idx].history.push(tok);
                self.metrics.prefill_tokens += 1;
                self.metrics.prefill_gpu_ms += gs * 1e3;
                if is_last {
                    let p = &self.active[seq_idx].params;
                    let sampled = self.path_a.sample_last_logits(
                        pred,
                        p.temperature,
                        p.top_k,
                        p.top_p,
                        p.seed,
                    );
                    self.emit_token(seq_idx, sampled, "A");
                }
                self.publish_metrics();
                return Ok(true);
            }

            // Steady-state Path A decode: use Speculative Decoding (MTP / Prompt Lookup) when greedy & enabled!
            let tok = self.active[seq_idx].pending_tok.unwrap();
            let req_id = self.active[seq_idx].req_id;
            let greedy = self.active[seq_idx].params.temperature <= 1e-4;
            let rem_budget = self.active[seq_idx]
                .params
                .max_tokens
                .saturating_sub(self.active[seq_idx].generated.len());

            if greedy && rem_budget > 1 && self.spec.is_some() {
                let mtp_synced = self.mtp_owner_req_id == Some(req_id);
                let sp = self.spec.as_mut().unwrap();
                let orig_mode = sp.mode;
                // If MTP KV wasn't initialized for this sequence (e.g. came from Prefix Cache / Path B),
                // safely use zero-overhead Prompt Lookup without touching stale blk.40 KV!
                if !mtp_synced && matches!(orig_mode, SpecMode::Mtp | SpecMode::Hybrid) {
                    sp.mode = if orig_mode == SpecMode::Hybrid { SpecMode::Lookup } else { SpecMode::Off };
                }
                let res = sp.step_speculative(&mut self.path_a, ctx, prof, tok, rem_budget);
                sp.mode = orig_mode;
                let (accepted, gs) = res?;
                let n_acc = accepted.len();
                self.active[seq_idx].history = self.path_a.token_history().to_vec();
                self.metrics.path_a_steps += 1;
                self.metrics.path_a_tokens += n_acc as u64;
                self.metrics.path_a_gpu_ms += gs * 1e3;
                for &t_out in &accepted {
                    if self.emit_token(seq_idx, t_out, "A") {
                        break;
                    }
                }
                self.publish_metrics();
                return Ok(true);
            }

            // Standard Path A single-token static CB decode (fused tile-argmax when greedy, full logits when temp > 0!)
            if let Some(ref mut sp) = self.spec {
                sp.flush_opt_to_engine(&self.path_a, ctx, prof)?;
            }
            let need_logits = self.active[seq_idx].params.temperature > 1e-4;
            let (argmax_id, gs, _) = self.path_a.step_single_cb_with_logits(ctx, prof, tok, true, need_logits)?;
            self.active[seq_idx].history.push(tok);
            let p = &self.active[seq_idx].params;
            let sampled = self.path_a.sample_last_logits(
                argmax_id,
                p.temperature,
                p.top_k,
                p.top_p,
                p.seed.wrapping_add(self.active[seq_idx].generated.len() as u64 + 1),
            );
            self.metrics.path_a_steps += 1;
            self.metrics.path_a_tokens += 1;
            self.metrics.path_a_gpu_ms += gs * 1e3;
            self.emit_token(seq_idx, sampled, "A");
            self.publish_metrics();
            return Ok(true);
        }

        // Case C: Multi-Sequence Concurrency (active >= 2) -> AUTO PATH B Continuous Batching!
        if self.path_a_owner.is_some() {
            self.flush_path_a_to_slot(ctx, prof)?;
        }
        self.metrics.current_path = "B".to_string();

        // Gather 1 token per active sequence (mixing short suffix prefill + live decode in ONE batch!)
        let b = self.active.len();
        let step_meta: Vec<(u64, u32, u32, u32, bool)> = self
            .active
            .iter()
            .map(|s| {
                let pos = s.history.len() as u32;
                if s.history.len() < s.prompt_tokens.len() {
                    let tok = s.prompt_tokens[s.history.len()];
                    let is_last_pf = s.history.len() + 1 == s.prompt_tokens.len();
                    (s.req_id, s.slot_id, pos, tok, is_last_pf)
                } else {
                    (s.req_id, s.slot_id, pos, s.pending_tok.unwrap(), true)
                }
            })
            .collect();

        let need_logits = step_meta.iter().any(|&(_, _, _, _, emit)| emit);
        let inputs: Vec<BatchTokenInput<'_>> = self
            .active
            .iter()
            .zip(step_meta.iter())
            .map(|(s, &(_, slot_id, pos, tok, _))| BatchTokenInput {
                slot_id,
                pos,
                tok,
                history_before: &s.history,
            })
            .collect();

        let sample_cfgs: Vec<(f32, u32)> = self
            .active
            .iter()
            .map(|s| {
                let seed = (s.params.seed as u32)
                    .wrapping_mul(2654435761)
                    ^ ((s.history.len() as u32).wrapping_mul(2246822519))
                    ^ ((s.req_id as u32).wrapping_mul(3266489917));
                (s.params.temperature, seed)
            })
            .collect();

        let (preds, gs, _) = self.path_b.step_batch_sampled(
            &self.path_a,
            ctx,
            prof,
            &inputs,
            need_logits,
            Some(&sample_cfgs),
        )?;
        self.metrics.path_b_steps += 1;
        self.metrics.path_b_tokens += b as u64;
        self.metrics.path_b_gpu_ms += gs * 1e3;

        // Apply predictions back to active sequences by req_id (since emit_token may swap_remove!)
        for (&(req_id, _, _, fed_tok, should_emit), &pred_tok) in step_meta.iter().zip(preds.iter()) {
            if let Some(idx) = self.active.iter().position(|s| s.req_id == req_id) {
                self.active[idx].history.push(fed_tok);
                if should_emit {
                    self.emit_token(idx, pred_tok, "B");
                }
            }
        }

        self.publish_metrics();
        Ok(true)
    }

    pub fn destroy(self, device: &ash::Device) {
        if let Some(sp) = self.spec {
            sp.destroy(device);
        }
        self.prefix_cache.destroy(device);
        self.path_b.destroy(device);
        self.path_a.destroy(device);
    }
}
