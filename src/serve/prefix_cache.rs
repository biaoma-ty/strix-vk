use anyhow::{anyhow, Result};
use ash::vk;
use std::collections::HashMap;
use std::time::Instant;

use crate::model::path_b::{PagedStatePool, KV_PAGE_SIZE};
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
    has_mtp_kv: bool,
    last_used_tick: u64,
    hit_count: u64,
}

/// Hybrid Prefix State Cache for Qwen4-35B-A3B:
///   - Stores GPU snapshots of 30L BF16/FP16/FP32 DeltaNet states + 30L packed FP16 conv + 1L PLE conv
///     + last trunk `res_hc` (32 KiB for exact `blk.40` MTP boundary fixup) (~32.2 MiB/entry in UMA).
///   - Shares 10L Paged QSA KV + 1L `blk.40` MTP KV physical pages with ZERO copy via refcounting!
///   - Aligned to `KV_PAGE_SIZE = 16` tokens so restored sequences NEVER mutate shared KV pages.
pub struct PrefixStateCache {
    pub max_entries: usize,
    n_dn_layers: usize,
    dn_stride: u64,
    dn_states: Vec<UmaBuffer>, // 30 buffers x [max_entries, 32, 128, 128]
    dn_convs: Vec<UmaBuffer>,  // 30 buffers x [max_entries, 8192] uvec2
    ple_conv: UmaBuffer,       // 1 buffer   x [max_entries, 9, 8192] f32
    last_res_hc: UmaBuffer,    // 1 buffer   x [max_entries, 8192] f32 (for blk.40 MTP boundary!)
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
        let dn_elem_bytes = if deltanet_mode == 0 { 4u64 } else { 2u64 };
        let dn_stride = 32 * 128 * 128 * dn_elem_bytes;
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
        let last_res_hc = alloc.alloc_zero_copy(ctx, (cap as u64) * 8192 * 4)?;
        total_bytes += last_res_hc.size;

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
            last_res_hc,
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
        if self.max_entries == 0 {
            return Ok(false);
        }
        let plen = prefix_tokens.len();
        if plen == 0 || plen % KV_PAGE_SIZE != 0 {
            return Err(anyhow!("PrefixStateCache length {plen} must be a positive multiple of {KV_PAGE_SIZE}"));
        }
        self.tick += 1;
        if let Some(existing_idx) = self.contains_exact(prefix_tokens) {
            if let Some(ref mut e) = self.entries[existing_idx] {
                e.last_used_tick = self.tick;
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
            let hc_stride = 8192 * 4u64;
            dev.cmd_copy_buffer(
                cb,
                pool.last_res_hc.buffer,
                self.last_res_hc.buffer,
                &[vk::BufferCopy {
                    src_offset: src_s * hc_stride,
                    dst_offset: dst_s * hc_stride,
                    size: hc_stride,
                }],
            );
        })?;

        let h = hash_tokens(prefix_tokens);
        self.entries[snap_slot] = Some(CacheEntry {
            tokens: prefix_tokens.to_vec(),
            hash: h,
            snap_slot,
            qsa_pages,
            has_mtp_kv: pool.mtp_k.is_some(),
            last_used_tick: self.tick,
            hit_count: 0,
        });
        self.index.entry(h).or_default().push(snap_slot);
        self.stats.inserts += 1;
        self.stats.total_insert_ms += gpu_sec * 1e3;
        Ok(true)
    }

    /// Restore a matched cached prefix into a freshly allocated `slot_id`:
    ///   - Zero-copy attaches shared QSA+MTP KV physical pages `[0..N-1)` and CoW-copies the last
    ///     page (`N-1`, 352 KiB) into a private page so `blk.40` MTP boundary `P-1` can be updated safely!
    ///   - Single GPU Command Buffer restores 30L DeltaNet + 30L Conv + 1L PLE Conv + `last_res_hc` (~0.16 ms).
    /// Returns `(restored_prefix_len, gpu_sec, mtp_kv_ready)`.
    pub fn restore_to_slot(
        &mut self,
        entry_idx: usize,
        pool: &mut PagedStatePool,
        ctx: &VkContext,
        prof: &GpuProfiler,
        slot_id: u32,
    ) -> Result<(usize, f64, bool)> {
        self.tick += 1;
        let (snap_slot, qsa_pages, plen, has_mtp_kv) = {
            let entry = self.entries[entry_idx]
                .as_mut()
                .ok_or_else(|| anyhow!("Invalid PrefixStateCache entry {entry_idx}"))?;
            entry.last_used_tick = self.tick;
            entry.hit_count += 1;
            (entry.snap_slot, entry.qsa_pages.clone(), entry.tokens.len(), entry.has_mtp_kv)
        };

        // Zero-copy map shared QSA+MTP KV pages (with private 1-page CoW on last page if MTP active!)
        let cow_pair = if has_mtp_kv {
            pool.attach_shared_prefix_pages_cow_last(slot_id, &qsa_pages)?
        } else {
            pool.attach_shared_prefix_pages(slot_id, &qsa_pages)?;
            None
        };

        // Restore 30L DeltaNet + 30L Conv + 1L PLE Conv + last_res_hc (+ optional 1-page CoW copy) via single GPU CB
        let src_s = snap_slot as u64;
        let dst_s = slot_id as u64;
        let dn_stride = self.dn_stride;
        let cv_stride = 8192 * 8u64;
        let ple_stride = 9 * 8192 * 4u64;
        let hc_stride = 8192 * 4u64;
        let page_bytes = crate::model::qwen4::kv_page_bytes(pool.kv_int8);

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
            dev.cmd_copy_buffer(
                cb,
                self.last_res_hc.buffer,
                pool.last_res_hc.buffer,
                &[vk::BufferCopy {
                    src_offset: src_s * hc_stride,
                    dst_offset: dst_s * hc_stride,
                    size: hc_stride,
                }],
            );
            if let Some((old_phys, new_phys)) = cow_pair {
                let reg = [vk::BufferCopy {
                    src_offset: (old_phys as u64) * page_bytes,
                    dst_offset: (new_phys as u64) * page_bytes,
                    size: page_bytes,
                }];
                for l in 0..pool.qsa_k.len() {
                    dev.cmd_copy_buffer(cb, pool.qsa_k[l].buffer, pool.qsa_k[l].buffer, &reg);
                    dev.cmd_copy_buffer(cb, pool.qsa_v[l].buffer, pool.qsa_v[l].buffer, &reg);
                }
                if let (Some(mk), Some(mv)) = (pool.mtp_k.as_ref(), pool.mtp_v.as_ref()) {
                    dev.cmd_copy_buffer(cb, mk.buffer, mk.buffer, &reg);
                    dev.cmd_copy_buffer(cb, mv.buffer, mv.buffer, &reg);
                }
            }
        })?;

        self.stats.hits += 1;
        self.stats.tokens_saved += plen as u64;
        self.stats.total_restore_ms += gpu_sec * 1e3;
        Ok((plen, gpu_sec, has_mtp_kv && cow_pair.is_some()))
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
        self.last_res_hc.destroy(device);
    }
}
