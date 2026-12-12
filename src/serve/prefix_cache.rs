use anyhow::{anyhow, Result};
use ash::vk;
use std::collections::HashMap;
use std::time::Instant;

use crate::model::path_b::{deltanet_layer_stride, PagedStatePool, KV_PAGE_SIZE};
use crate::vk::allocator::UmaBuffer;
use crate::vk::{GpuProfiler, UmaAllocator, VkContext};

/// Compute deterministic 64-bit hash over an exact token sequence.
#[inline]
fn hash_tokens(tokens: &[u32]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &t in tokens {
        h ^= t as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h ^ ((tokens.len() as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15))
}

#[derive(Debug, Clone, Default)]
pub struct PrefixCacheStats {
    pub hits: u64,
    pub misses: u64,
    pub inserts: u64,
    pub evictions: u64,
    pub tokens_saved: u64,
    pub total_restore_ms: f64,
    pub total_insert_ms: f64,
}

struct CacheEntry {
    tokens: Vec<u32>,
    hash: u64,
    snap_slot: usize,
    qsa_pages: Vec<u32>,
    /// Optional 1-layer `blk.40` MTP QSA KV snapshot (`[plen, 2, 256]` FP16 for K & V; ~2 KiB/tok).
    /// Enables multi-turn / prefix-cached solo chats to stay on full-speed Hybrid MTP!
    mtp_kv: Option<(Vec<u8>, Vec<u8>)>,
    last_used_tick: u64,
    hit_count: u64,
}

/// Hybrid Prefix State Cache for Qwen4-35B-A3B:
///   - Stores GPU snapshots of 30L BF16/FP16/FP32 DeltaNet states + 30L packed FP16 conv + 1L PLE conv
///     (~32.2 MiB per cached prefix entry in UMA, LRU evicted).
///   - Shares 10L Paged QSA KV physical pages with ZERO copy via `PagedStatePool` refcounting!
///   - Aligned to `KV_PAGE_SIZE = 16` tokens so restored sequences NEVER mutate shared KV pages.
pub struct PrefixStateCache {
    pub max_entries: usize,
    n_dn_layers: usize,
    dn_stride: u64,
    dn_states: Vec<UmaBuffer>, // 30 buffers x [max_entries, 32, 128, 128]
    dn_convs: Vec<UmaBuffer>,  // 30 buffers x [max_entries, 8192] uvec2
    ple_conv: UmaBuffer,       // 1 buffer   x [max_entries, 9, 8192] f32
    free_snap_slots: Vec<usize>,
    entries: Vec<Option<CacheEntry>>,
    index: HashMap<u64, Vec<usize>>,
    tick: u64,
    pub stats: PrefixCacheStats,
    #[allow(dead_code)]
    pub total_bytes: u64,
}

impl PrefixStateCache {
    pub fn new(
        ctx: &VkContext,
        alloc: &UmaAllocator,
        n_dn_layers: usize,
        max_entries: usize,
        deltanet_mode: u32,
    ) -> Result<Self> {
        let t0 = Instant::now();
        let dn_stride = deltanet_layer_stride(deltanet_mode) as u64;
        let cap = max_entries.max(1);

        let mut dn_states = Vec::with_capacity(n_dn_layers);
        let mut dn_convs = Vec::with_capacity(n_dn_layers);
        let mut total_bytes = 0u64;

        let dn_layer_bytes = (cap as u64) * dn_stride;
        let cv_layer_bytes = (cap as u64) * 8192 * 8;
        let ple_bytes = (cap as u64) * 9 * 8192 * 4;

        for _ in 0..n_dn_layers {
            let st = alloc.alloc_zero_copy(ctx, dn_layer_bytes)?;
            total_bytes += st.size;
            dn_states.push(st);

            let cv = alloc.alloc_zero_copy(ctx, cv_layer_bytes)?;
            total_bytes += cv.size;
            dn_convs.push(cv);
        }
        let ple_conv = alloc.alloc_zero_copy(ctx, ple_bytes)?;
        total_bytes += ple_conv.size;

        let free_snap_slots: Vec<usize> = (0..max_entries).rev().collect();
        let mut entries = Vec::with_capacity(max_entries);
        for _ in 0..max_entries {
            entries.push(None);
        }

        if max_entries > 0 {
            println!(
                "  Allocated PrefixStateCache (max_entries={}, {:.1} MiB/entry) = {:.2} GiB UMA in {:.2}s",
                max_entries,
                (total_bytes as f64 / cap as f64) / (1024.0 * 1024.0),
                total_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                t0.elapsed().as_secs_f64()
            );
        }

        Ok(Self {
            max_entries,
            n_dn_layers,
            dn_stride,
            dn_states,
            dn_convs,
            ple_conv,
            free_snap_slots,
            entries,
            index: HashMap::new(),
            tick: 0,
            stats: PrefixCacheStats::default(),
            total_bytes,
        })
    }

    pub fn active_entries(&self) -> usize {
        self.entries.iter().filter(|e| e.is_some()).count()
    }

    /// Find the longest block-aligned cached prefix strictly shorter than `prompt_tokens.len()`
    /// (so at least 1 final token remains to produce the first next-token logit).
    pub fn find_longest_match(&self, prompt_tokens: &[u32]) -> Option<(usize, usize)> {
        if self.max_entries == 0 || prompt_tokens.len() <= KV_PAGE_SIZE {
            return None;
        }
        let max_len = ((prompt_tokens.len() - 1) / KV_PAGE_SIZE) * KV_PAGE_SIZE;
        let mut len = max_len;
        while len >= KV_PAGE_SIZE {
            let prefix = &prompt_tokens[..len];
            let h = hash_tokens(prefix);
            if let Some(bucket) = self.index.get(&h) {
                for &idx in bucket {
                    if let Some(ref e) = self.entries[idx] {
                        if e.tokens.as_slice() == prefix {
                            return Some((idx, len));
                        }
                    }
                }
            }
            len -= KV_PAGE_SIZE;
        }
        None
    }

    fn contains_exact(&self, prefix: &[u32]) -> Option<usize> {
        let h = hash_tokens(prefix);
        if let Some(bucket) = self.index.get(&h) {
            for &idx in bucket {
                if let Some(ref e) = self.entries[idx] {
                    if e.tokens.as_slice() == prefix {
                        return Some(idx);
                    }
                }
            }
        }
        None
    }

    fn evict_lru(&mut self, pool: &mut PagedStatePool) -> usize {
        let mut lru_idx = 0usize;
        let mut lru_tick = u64::MAX;
        for (i, slot) in self.entries.iter().enumerate() {
            if let Some(ref e) = slot {
                if e.last_used_tick < lru_tick {
                    lru_tick = e.last_used_tick;
                    lru_idx = i;
                }
            }
        }
        if let Some(evicted) = self.entries[lru_idx].take() {
            pool.release_pages(&evicted.qsa_pages);
            if let Some(bucket) = self.index.get_mut(&evicted.hash) {
                bucket.retain(|&id| id != lru_idx);
                if bucket.is_empty() {
                    self.index.remove(&evicted.hash);
                }
            }
            self.stats.evictions += 1;
            evicted.snap_slot
        } else {
            lru_idx
        }
    }

    /// Snapshot `slot_id`'s recurrent state (30L DeltaNet + 30L Conv + 1L PLE) and refcount-retain
    /// its first `prefix_tokens.len() / 16` QSA KV pages into the Prefix State Cache.
    /// `prefix_tokens.len()` MUST be a positive multiple of `KV_PAGE_SIZE` (16).
    pub fn insert_from_slot(
        &mut self,
        pool: &mut PagedStatePool,
        ctx: &VkContext,
        prof: &GpuProfiler,
        slot_id: u32,
        prefix_tokens: &[u32],
    ) -> Result<bool> {
        self.insert_from_slot_with_mtp(pool, ctx, prof, slot_id, prefix_tokens, None)
    }

    /// Snapshot `slot_id`'s recurrent state + refcount-retain its QSA KV pages + optional `blk.40` MTP KV!
    pub fn insert_from_slot_with_mtp(
        &mut self,
        pool: &mut PagedStatePool,
        ctx: &VkContext,
        prof: &GpuProfiler,
        slot_id: u32,
        prefix_tokens: &[u32],
        mtp_kv_src: Option<(&UmaBuffer, &UmaBuffer)>,
    ) -> Result<bool> {
        if self.max_entries == 0 {
            return Ok(false);
        }
        let plen = prefix_tokens.len();
        if plen == 0 || plen % KV_PAGE_SIZE != 0 {
            return Err(anyhow!("PrefixStateCache length {plen} must be a positive multiple of {KV_PAGE_SIZE}"));
        }
        let mtp_bytes_len = plen * 2 * 256 * 2;
        self.tick += 1;
        if let Some(existing_idx) = self.contains_exact(prefix_tokens) {
            if let Some(ref mut e) = self.entries[existing_idx] {
                e.last_used_tick = self.tick;
                if e.mtp_kv.is_none() {
                    if let Some((kb, vb)) = mtp_kv_src {
                        e.mtp_kv = Some((
                            kb.as_bytes()[..mtp_bytes_len].to_vec(),
                            vb.as_bytes()[..mtp_bytes_len].to_vec(),
                        ));
                    }
                }
            }
            return Ok(false);
        }

        let num_pages = plen / KV_PAGE_SIZE;
        let slot_pages = pool.slot_pages_slice(slot_id);
        if slot_pages.len() < num_pages {
            return Err(anyhow!(
                "insert_from_slot: slot {slot_id} has {} pages, need {num_pages}",
                slot_pages.len()
            ));
        }
        let qsa_pages = slot_pages[..num_pages].to_vec();

        let snap_slot = match self.free_snap_slots.pop() {
            Some(s) => s,
            None => self.evict_lru(pool),
        };

        // Zero-copy QSA KV retain
        pool.retain_pages(&qsa_pages);

        // Single GPU Command Buffer copy of 30L DeltaNet + 30L packed Conv + 1L PLE Conv (~0.16 ms)
        let src_s = slot_id as u64;
        let dst_s = snap_slot as u64;
        let dn_stride = self.dn_stride;
        let cv_stride = 8192 * 8u64;
        let ple_stride = 9 * 8192 * 4u64;

        let gpu_sec = prof.record_and_run_timed(ctx, |dev, cb| unsafe {
            for l in 0..self.n_dn_layers {
                dev.cmd_copy_buffer(
                    cb,
                    pool.dn_states[l].buffer,
                    self.dn_states[l].buffer,
                    &[vk::BufferCopy {
                        src_offset: src_s * dn_stride,
                        dst_offset: dst_s * dn_stride,
                        size: dn_stride,
                    }],
                );
                dev.cmd_copy_buffer(
                    cb,
                    pool.dn_convs[l].buffer,
                    self.dn_convs[l].buffer,
                    &[vk::BufferCopy {
                        src_offset: src_s * cv_stride,
                        dst_offset: dst_s * cv_stride,
                        size: cv_stride,
                    }],
                );
            }
            dev.cmd_copy_buffer(
                cb,
                pool.ple_conv.buffer,
                self.ple_conv.buffer,
                &[vk::BufferCopy {
                    src_offset: src_s * ple_stride,
                    dst_offset: dst_s * ple_stride,
                    size: ple_stride,
                }],
            );
        })?;

        let mtp_kv = mtp_kv_src.map(|(kb, vb)| {
            (
                kb.as_bytes()[..mtp_bytes_len].to_vec(),
                vb.as_bytes()[..mtp_bytes_len].to_vec(),
            )
        });

        let h = hash_tokens(prefix_tokens);
        self.entries[snap_slot] = Some(CacheEntry {
            tokens: prefix_tokens.to_vec(),
            hash: h,
            snap_slot,
            qsa_pages,
            mtp_kv,
            last_used_tick: self.tick,
            hit_count: 0,
        });
        self.index.entry(h).or_default().push(snap_slot);
        self.stats.inserts += 1;
        self.stats.total_insert_ms += gpu_sec * 1e3;
        Ok(true)
    }

    /// Restore a matched cached prefix into a freshly allocated `slot_id`:
    ///   - Zero-copy attaches shared QSA KV physical pages into `slot_id`'s block_table.
    ///   - Single GPU Command Buffer restores 30L DeltaNet + 30L Conv + 1L PLE Conv (~0.16 ms).
    /// Returns `(restored_prefix_len, gpu_sec)`.
    pub fn restore_to_slot(
        &mut self,
        entry_idx: usize,
        pool: &mut PagedStatePool,
        ctx: &VkContext,
        prof: &GpuProfiler,
        slot_id: u32,
    ) -> Result<(usize, f64)> {
        self.tick += 1;
        let (snap_slot, qsa_pages, plen) = {
            let entry = self.entries[entry_idx]
                .as_mut()
                .ok_or_else(|| anyhow!("Invalid PrefixStateCache entry {entry_idx}"))?;
            entry.last_used_tick = self.tick;
            entry.hit_count += 1;
            (entry.snap_slot, entry.qsa_pages.clone(), entry.tokens.len())
        };

        // Zero-copy map shared QSA KV pages
        pool.attach_shared_prefix_pages(slot_id, &qsa_pages)?;

        // Restore 30L DeltaNet + 30L Conv + 1L PLE Conv via single GPU CB
        let src_s = snap_slot as u64;
        let dst_s = slot_id as u64;
        let dn_stride = self.dn_stride;
        let cv_stride = 8192 * 8u64;
        let ple_stride = 9 * 8192 * 4u64;

        let gpu_sec = prof.record_and_run_timed(ctx, |dev, cb| unsafe {
            for l in 0..self.n_dn_layers {
                dev.cmd_copy_buffer(
                    cb,
                    self.dn_states[l].buffer,
                    pool.dn_states[l].buffer,
                    &[vk::BufferCopy {
                        src_offset: src_s * dn_stride,
                        dst_offset: dst_s * dn_stride,
                        size: dn_stride,
                    }],
                );
                dev.cmd_copy_buffer(
                    cb,
                    self.dn_convs[l].buffer,
                    pool.dn_convs[l].buffer,
                    &[vk::BufferCopy {
                        src_offset: src_s * cv_stride,
                        dst_offset: dst_s * cv_stride,
                        size: cv_stride,
                    }],
                );
            }
            dev.cmd_copy_buffer(
                cb,
                self.ple_conv.buffer,
                pool.ple_conv.buffer,
                &[vk::BufferCopy {
                    src_offset: src_s * ple_stride,
                    dst_offset: dst_s * ple_stride,
                    size: ple_stride,
                }],
            );
        })?;

        self.stats.hits += 1;
        self.stats.tokens_saved += plen as u64;
        self.stats.total_restore_ms += gpu_sec * 1e3;
        Ok((plen, gpu_sec))
    }

    pub fn entry_has_mtp_kv(&self, entry_idx: usize) -> bool {
        self.entries
            .get(entry_idx)
            .and_then(|o| o.as_ref())
            .map(|e| e.mtp_kv.is_some())
            .unwrap_or(false)
    }

    /// Copy a cached `blk.40` MTP KV snapshot directly into `SpeculativeEngine`'s KV buffers (< 0.05 ms!).
    pub fn restore_mtp_kv(
        &self,
        entry_idx: usize,
        dst_k: &mut UmaBuffer,
        dst_v: &mut UmaBuffer,
    ) -> Option<usize> {
        let entry = self.entries.get(entry_idx)?.as_ref()?;
        let (ref kb, ref vb) = entry.mtp_kv.as_ref()?;
        let n = kb.len();
        if n <= dst_k.size as usize && n <= dst_v.size as usize {
            dst_k.as_bytes_mut()[..n].copy_from_slice(kb);
            dst_v.as_bytes_mut()[..n].copy_from_slice(vb);
            Some(entry.tokens.len())
        } else {
            None
        }
    }

    pub fn record_miss(&mut self) {
        self.stats.misses += 1;
    }

    pub fn clear(&mut self, pool: &mut PagedStatePool) {
        for slot in &mut self.entries {
            if let Some(e) = slot.take() {
                pool.release_pages(&e.qsa_pages);
                self.free_snap_slots.push(e.snap_slot);
            }
        }
        self.index.clear();
    }

    pub fn destroy(self, device: &ash::Device) {
        for b in self.dn_states {
            b.destroy(device);
        }
        for b in self.dn_convs {
            b.destroy(device);
        }
        self.ple_conv.destroy(device);
    }
}
