# strix-vk

Dual-Path Vulkan Compute LLM Inference Engine written in **Rust + `ash` + GLSL 460 (SPIR-V 1.6)**, purpose-built for **AMD Ryzen AI Max+ 395 (`gfx1151` / Radeon 8060S, 128 GiB UMA, Windows)** targeting **Qwen4-35B-A3B** (40 main layers = 30 Gated DeltaNet + 10 QSA + 256-Expert MoE + 4-stream Hyper-Connections + 20.5B PLE table + `blk.40` MTP).

## Architecture Overview

* **Zero-Copy UMA + Descriptorless BDA**: Uses `VK_KHR_buffer_device_address` on `DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT` (`Type2`, empirically verified at 236–238 GB/s read / 200 GB/s R+W — identical to pure `DEVICE_LOCAL`) with 1.5 GiB slabbed arena allocations complying with `maxBufferSize = 2.00 GiB`.
* **Unified `Q4_T16x32` / `Q8_T16x32` Weight Layouts** (`src/quant/{q4_tile,q8_tile}.rs`, 4.50 / 8.50 bpp):
  * Split `quants` (256 B / 16×32 tile, 1 `uvec4` per row) + `scales` (32 B / tile, 16 × `fp16`), auto-padding non-multiple-of-16 rows (e.g. `hc_*_down_inject` `N=260`).
  * **On-load Fusion & Interleaving**: Concatenates DeltaNet `attn_qkv_gate + ssm_beta_alpha` (`[2048→12352]`), QSA `wq + wk + wv` (`[2048→9216]`), repacks MoE Router to FP16, and interleaves MoE `gate_exps + up_exps` tile-by-tile (`[E, N_tile, 2, K_tile]`) for shared DRAM rows & TLB pages.
  * **Path A (High-Occupancy Multi-Wave32 Split-K GEMV)**: Exploits RDNA 3.5's 20-WGP / 16-WG-per-WGP / 1,280-Wave32 scheduler via 4–8 Wave32s per WG (`local_size_x = 128/256`) + 2× K-unrolling, pushing single-CB GEMV to **235.9 GB/s** and whole-model effective bandwidth across 530 barriers to **172.8 GB/s**.
  * **Path B (High-Concurrency Continuous Batching & Grouped WMMA)** (`src/model/path_b.rs`, 14 SPIR-V 1.6 shaders):
    * **Zero Weight Duplication**: Shares the exact same `18.12 GiB` `Q4_T16x32` / `Q8_T16x32` UMA weights with Path A.
    * **Paged State Pool (`PagedStatePool`)**: 30-layer paged BF16 DeltaNet state (`30 MiB/slot`) + 64-bit `uvec2` packed FP16 conv history (`1.5×` smaller), plus 10-layer true **Paged QSA KV Cache** (`PAGE_SIZE = 16`, shared physical page pool + per-slot `block_table` supporting up to 2,048+ ctx per slot).
    * **100% GPU-Side MoE Router + Counting Sort + Indirect Grouped WMMA**: `moe_router_wmma.comp` → `moe_sort.comp` (Top-8 + Shared Expert appended as `expert_id = 256` + 256-expert exclusive scan + adaptive `BM=32` `MGroupDesc` + `VkDispatchIndirectCommand` writer — **1.04 ms total across all 40 layers**) → `vkCmdDispatchIndirect` fused Gate+Up+SwiGLU `moe_grouped_wmma_gu.comp` (11.5 KiB LDS, `16×16×16` FP16→FP32 WMMA, FP16 output) → `moe_grouped_wmma_down.comp` → atomic-free deterministic `moe_combine_batch.comp`.
    * **Fused Tile-Argmax LM Head**: Eliminates the `508 MiB` `[B, 248320]` FP32 logits buffer by computing per-64-column max/idx inside `q4_wmma_gemm.comp` / `q8_wmma_gemm.comp` epilogue + tiny Stage-2 `argmax_batch.comp`.
    * **In-Register Chunked Prefill** (`prefill_ops.comp`): Rolls DeltaNet `T`-token recurrence (`T=512`) inside Wave32 registers — reading the `30 MiB` state once and writing it once instead of `512×`.
* **Full `qwen4exp` Path A Engine** (`src/model/{gguf,dequant,tokenizer,qwen4}.rs`):
  * Pre-recorded static Vulkan Command Buffers (`cb_prefill` + `cb_decode`) with GPU BDA `StepMeta = [pos, step_seed]` — zero CPU command recording per token (`0.24 ms` total WDDM submit + print latency).
  * Ultra-fused shaders: 8-way Inter-WG Split-K `hc_fused.comp` (with HC combine fused into next RMSNorm), fused Router Top-8 + Interleaved SwiGLU `moe_gate_up_silu.comp`, 8-Wave32 zero-K-loop `moe_down_reduce.comp`, 16-Wave32 `deltanet_step_fused.comp` (`FP32` / `FP16` / `BF16-RTN` / `BF16-SR`), **8-Wave32 Split-T FlashDecoding** IMRoPE + GQA `qsa_ops.comp` (maintaining **84–88 tok/s** even at `ctx = 600+`), `HOST_CACHED` UMA logits buffer for sub-0.2 ms temperature/top-p sampling, and zero-VRAM `mmap` 14.1 GiB PLE table (with optional `--ple-ram` OS page-cache warmup).
* **Unified Dual-Path Serving Layer** (`src/serve/{engine,prefix_cache,http_server}.rs`, `shaders/conv_sync.comp`):
  * **Seamless Path A ↔ Path B Auto-Switching**: Single-user decode automatically runs on Path A static CB (**84–88 tok/s**); multi-user bursts (`active >= 2`) flush state to `PagedStatePool` via a single GPU CB (`vkCmdCopyBuffer` + `conv_sync.comp` in **~0.35 ms**) and transition transparently into Path B Continuous Batching, then recover right back to Path A when the burst drains.
  * **Hybrid Prefix State Cache (`PrefixStateCache`)**: LRU GPU snapshot pool (`32.2 MiB/entry`) for 30L DeltaNet states + 30L packed FP16 conv + 1L PLE conv combined with **zero-copy reference-counted 10L Paged QSA KV blocks** (`PAGE_SIZE = 16`, strictly CoW-safe). Lazy cache lookup before prefill eliminates multi-agent cold-start thundering herds.
  * **OpenAI + TOKENET-Native HTTP/1.1 + SSE Server** (`strix-vk serve`): Lock-free multi-threaded HTTP frontend + dedicated single-threaded Vulkan GPU worker loop supporting:
    * `/v1/chat/completions` (official Qwen4 ChatML + `<think>...</think>` → `reasoning_content` SSE streaming + **native Qwen4 XML `<tools>` / `<tool_call>` → OpenAI `delta.tool_calls` & multi-turn `tool` results** + `chat_template_kwargs` + standard `timings: { prompt_ms, predicted_ms }`),
    * `/v1/completions` (temperature/top-k/top-p sampling), `/v1/models` (rich model metadata), `/v1/metrics`, `/health`, CORS,
    * **TOKENET / `kairo` Layer 1 Self-Describing Discovery**: `GET /.well-known/tokenet-engine.json` (`/.well-known/llm-engine.json`), `GET /v1/warm-models` (resident UMA VRAM bytes), and `X-Tokenet-Engine*` / `Server` response headers — zero-config `confidence: "high"` auto-discovery even on non-default ports.
* **Phase 4B Lossless Speculative Decoding & Path B GPU Gumbel-Max Sampling** (`src/model/mtp.rs`, 6 new SPIR-V 1.6 shaders):
  * **Native `blk.40` Qwen4 MTP** (`0.45 GiB` UMA + `4.0 MiB` 1L KV): Exact `qwen4exp` `[enorm(e); hnorm(h)_c] → eh_proj → hc_attn → QSA → hc_ffn → 256-Expert MoE → nextn.hc_head → output.weight` achieving **83%–94% Top-1 draft acceptance** at `k = 1`, fused with state commit inside a **single Vulkan Command Buffer** (`commit_and_optional_mtp`) to eliminate WDDM submit/fence stalls.
  * **Neural-Gated Hybrid Prompt Lookup (`--speculative hybrid --mtp-draft 1`)**: Zero-overhead reverse n-gram (`n = 6..3`) lookup gated against `blk.40`'s cached `d1` (auto-accepting `n >= 5` verbatim streaks and requiring `pl[0] == d1` on shorter `3/4`-grams), eliminating false-positive trigram hijacks on prose/code while unlocking `k = 4` bursts on verbatim code/struct editing.
  * **Small-M Multi-Token Verify (`M = 1..5`) + Bit-Exact DeltaNet Rollback**:
    * `hc_spec_m.comp`: L2-coalesced per-token WG (`tok = WG.x`, `28` VGPRs, `1.5 KiB` LDS — **3.14×** faster at `M=5` than multi-token VGPR accumulation).
    * `q4_gemv_m.comp` / `q8_gemv_m.comp`: `SPEC_M`-specialized single-weight-load Split-K GEMV + fused LM-Head Tile-Argmax.
    * `deltanet_spec_m.comp`: Fused 16-Wave32 bit-exact multi-token DeltaNet state roll + uniform-barrier LDS Gated RMSNorm (`S_0` kept read-only; `0.15 ms` full-accept copy or `0.22 ms` exact partial rollback).
    * `moe_spec_m.comp`: `SPEC_M`-specialized 1-load multi-token router, exact 256-expert deduplication, indirect Gate+Up+SwiGLU, and 2×-unrolled dual-burst fused Down+Combine.
  * **Path B GPU Gumbel-Max Temperature Sampling** (`q4_wmma_gemm.comp`, `q8_wmma_gemm.comp`): Per-request `(temperature, seed)` stochastic sampling fused directly inside the LM-head epilogue with zero extra VRAM or throughput loss.

* **Phase 4C Full-Stack Optimizations (`--kv-cache int8`, Universal `blk.40` MTP, Static Fused CBs, FA2 WMMA Prefill, Path B Batched MTP)**:
  * **Universal `blk.40` MTP**: Extends Native `blk.40` MTP seamlessly across **long prompts** (fused KV-only `blk.40` prefill inside Chunked Prefill at +2.4% overhead → **104.5–108.7 tok/s GPU / 103.0–107.0 tok/s Wall** on 429-tok prompts), **Prefix State Cache hits** (1-page CoW boundary fixup), and **stochastic sampling (`temperature > 0`)** via lossless Leviathan-Chen rejection sampling on `HOST_CACHED` UMA logits (**105.3–109.5 tok/s GPU / 99.1–102.5 tok/s Wall** at `T=0.7`).
  * **Pre-Recorded Static Verify CBs & 1-Submit Fused MTP**: Pre-records 10 static Verify CBs (`M = 1..5`, greedy + full-logits) + 1 single-submit fused `Verify(2) + GPU Accept + GPU Q8_32 token_embd + Conditional Commit + blk.40 Draft` CB, cutting WDDM submit overhead so `GPU vs Wall` gap shrinks to **1.0–2.0 tok/s** (**110.4–119.4 tok/s Wall**).
  * **Prefill Acceleration (`1,806.7 tok/s PP512`, `1,612–1,661 tok/s PP1024`)**: Register-pipelined `q4_wmma_gemm.comp` (`1.40×` faster DeltaNet QKVZ), Tiled-32 parallel DeltaNet Conv1D (`prefill_ops.comp`), 256-thread 8-Wave32 2-pass **Tiled WMMA FlashAttention-2 Prefill** (`qsa_prefill_wmma.comp`, **13.8 ms** at `ctx=1024`), and 128-thread register-pipelined MoE Grouped WMMA (`DEFAULT_PREFILL_CHUNK = 1024`).
  * **Symmetric Per-Head-Token INT8 QSA KV Cache (`--kv-cache int8 | fp16`, default `int8`)**: Uniform `8,320 B` 16-token page layout (`packSnorm4x8` + F32 `amax` scales) across Path A, Path B, Speculative, and FlashAttention-2 Prefill — cuts KV UMA & attention bandwidth by **49.2%** with zero output degradation (`32/32` exact live `A->B->A` switch, `5/5` exact Prefix State Cache hit, enabling `32K` context in the same UMA as `16K` FP16).
  * **Path B Batched Speculative MTP (`M = 2`, `deltanet_spec_batch.comp`)**: Multi-sequence speculative verification + single-pass batched `blk.40` MTP drafting (`B = 2..16`) reading DeltaNet states once per 2 tokens with zero-rollback `S_1` commit — lifts `B = 8` concurrent decode from **117.4 → 156.8 tok/s GPU** (**1.33× Wall**, `19.6 tok/s/seq`, `76.7%` acceptance) while keeping `blk.40` MTP KV synced across Path B ↔ Path A transitions.

## Phase 4B/4C Speculative Decoding, Prefill & Batched MTP Results (`bench-spec`)

Measured on AMD Ryzen AI Max+ 395 / Radeon 8060S (`Qwen4-35B-A3B`, `BF16-SR`, `--output-q4`, `--ple-ram`, `max_tokens = 96`, `Verify(M=2) = 15.21 ms`, `Verify(M=5) = 25.29 ms`):

| Workload | Baseline Path A (GPU / Wall) | `MTP (k=1)` (GPU / Wall) | `Hybrid (k=1)` (GPU / Wall) | `Lookup (k=4)` (GPU / Wall) | Speedup vs Path A | vs `llama.cpp` (`50.4 tok/s`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Prose / Reasoning** (`54` tok) | 87.0 / 84.7 tok/s | **113.0 / 109.1 tok/s** (`acc=93.9%`, `96/96` exact) | **108.3 / 105.5 tok/s** (`96/96` exact) | 88.1 / 84.5 tok/s | **1.29×** (`MTP`) / **1.25×** (`Hybrid`) | **2.16× Wall** |
| **Python Code Gen** (`30` tok) | 84.9 / 81.6 tok/s | **106.7 / 94.1 tok/s** (`acc=82.7%`, `96/96` exact) | **103.8 / 100.1 tok/s** (`96/96` exact) | 83.8 / 80.7 tok/s | **1.23×** (`Hybrid`) | **1.99× Wall** |
| **Code Refactor** (`302` tok) | 85.3 / 83.1 tok/s | **104.4 / 98.6 tok/s** (`acc=88.0%`) | **105.0 / 101.0 tok/s** (`mean=2.11`) | 88.5 / 85.3 tok/s | **1.22×** (`Hybrid`) | **2.00× Wall** |
| **Verbatim Struct Edit** (`204` tok) | 79.9 / 76.9 tok/s | **105.6 / 102.9 tok/s** (`acc=90.0%`) | **118.7 / 114.4 tok/s** (`mean=2.79`) | 108.4 / 105.6 tok/s | **1.49×** (`Hybrid`) | **2.27× Wall** |

* **Path B Mixed-Batch GPU Gumbel-Max Sampling (`B = 8` identical prompt)**: Slots `0..3` (`temp = 0.0`) are **100% identical** while Slots `4..7` (`temp = 0.85`) generate **4/4 unique, coherent stories** in the exact same GPU batch.
* **Live `strix-vk serve --speculative hybrid --mtp-draft 1` HTTP/SSE Validation**: `14/14` HTTP 200 across solo prose, verbatim SSE streaming, 8-client mixed greedy+stochastic concurrent batch (`4/4` unique `temp=0.85` HTTP completions), and post-burst solo recovery; live `/v1/metrics` reported **`path_a_tok_s = 107.4 tok/s` GPU**, `prefix_cache_hits = 2` (`0.47 ms/restore`), `free_slots = 64/64`.
* **TOKENET / `kairo` Native Auto-Discovery & Multi-Turn Parallel Tool Calling**: Verified directly via `tokenet-edge/agent.mjs --engines-json` (`detectionSource: "well-known"`, `confidence: "high"`, `loadedModelsCount: 1`, exact UMA `vramUsedBytes`, seamless multi-engine coexistence alongside Ollama) and live 2-turn SSE parallel tool calling (`get_weather` + `multiply` -> `finish_reason: "tool_calls"` -> `role: "tool"` results with **384/540 prefix-cached tokens** and `2.9×` Turn-2 TTFT speedup).

## Phase 4A Serving, Auto-Switching & Prefix State Cache Results

Measured end-to-end on AMD Ryzen AI Max+ 395 / Radeon 8060S (`Qwen4-35B-A3B`, `--output-q4`, `--ple-ram`):

| Phase 4 Verification / Benchmark | Result | Key Metrics |
| :--- | :---: | :--- |
| **Mid-Gen `Path A → Path B → Path A` Live Switch** (`verify-phase4`) | **32 / 32 Exact Match** vs Pure Path A | `A→B` + `B→A` total GPU sync = **0.69 ms** (**0.35 ms/switch**) |
| **Hybrid Prefix State Cache** (544-tok shared system prompt) | **Exact Match** vs Cold Prefill | TTFT **681.0 ms → 154.0 ms** (**4.4× faster**); restore = **~0.43 ms** |
| **Elasticity (`1 → 64 Agents → 1`)** (`verify-phase4 --burst-size 64`) | **64 / 64 Prefix Hits** (`34,816` tok saved) | Stage 1 Path A: **83.8 tok/s** (`ctx=591`) → Stage 2 Burst: **498.1 tok/s** (`6.76 s` wall) → Stage 3 Path A: **84.8 tok/s** |
| **Live OpenAI HTTP/SSE Server (`strix-vk serve`)** | **20 / 20 HTTP 200** (`0` leaked slots/pages) | Solo Greedy HTTP Wall: **84.1 tok/s** (`ttft=57.5 ms`)<br>Solo Sampled (`temp=0.7, top_p=0.9`) HTTP Wall: **81.1 tok/s** (`HOST_CACHED` logits)<br>Real-time SSE (`enable_thinking=true`): **84 chunks**, clean `reasoning_content` + `content` + `[DONE]`<br>16-Client Concurrent Cold HTTP Burst: **16/16 OK**, **15/16 Prefix Cache Hits** (`9,216` tok saved), **4.67 s** wall |

## Phase 3 End-to-End Path B Results (`Qwen4-35B-A3B`, High-Concurrency & Chunked Prefill)

Measured on AMD Ryzen AI Max+ 395 / Radeon 8060S (`BF16-RTN`, `--output-q4`, `--ple-ram`, diverse prompts routing across ~272–316 MoE tiles/layer, single shared `18.12 GiB` weight arena):

### High-Concurrency Batched Decode (`bench-path-b`)

| Concurrency (`B`) | Paged Pool | GPU Throughput (Step) | Wall Throughput | Per-Seq Speed | vs `llama.cpp` (`B=128` `262.8 tok/s`) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **64** | 18.58 GiB | **414.0 tok/s** (154.61 ms) | **363.9 tok/s** | 5.69 tok/s/seq | 1.38× |
| **128** | 18.58 GiB | **624.7 tok/s** (204.90 ms) | **603.3 tok/s** | 4.71 tok/s/seq | **2.38× GPU / 2.30× Wall** |
| **256** | 18.58 GiB | **825.3 tok/s** (310.20 ms) | **802.7 tok/s** | 3.14 tok/s/seq | **3.14× GPU / 3.05× Wall** |
| **384** | 18.58 GiB | **920.9 tok/s** (416.99 ms) | **905.6 tok/s** | 2.36 tok/s/seq | **3.50× GPU / 3.45× Wall** |
| **512** | 18.58 GiB | **1,000.3 tok/s** (511.86 ms) | **990.4 tok/s** | 1.93 tok/s/seq | **3.81× GPU / 3.77× Wall** |
| **640** | 23.22 GiB | **998.7 tok/s** (640.83 ms) | **985.2 tok/s** | 1.54 tok/s/seq | **3.80× GPU / 3.75× Wall** |

* **Breakdown at `B = 512`**: `05_dn_state_paged` (`30.0 GiB` BF16 R+W) = **39.9%** (`214.3 ms`), `11_moe_gu_wmma` = **16.0%** (`86.1 ms`), `02_hc_mix` = **10.9%** (`58.7 ms`), `12_moe_down_wmma` = **9.3%** (`49.9 ms`), Dense WMMA + LM Argmax = **17.7%** (`95.1 ms`), **All 40L GPU MoE Router + Sort + Indirect Gen** = **0.2%** (`1.044 ms`).
* **Chunked Prefill** (single sequence, `chunk = 512`, in-register DeltaNet roll + paged QSA):
  * **`PP512`**: **1,531.3 tok/s GPU** (`334.36 ms`) / **1,525.0 tok/s Wall** (`335.74 ms`).
  * **`PP2048`**: **1,401.2 tok/s GPU** (`1,461.65 ms`) / **1,395.1 tok/s Wall** (`1,467.94 ms`) — **1.26×** faster than `llama.cpp` Vulkan `pp2048` (`1,112 tok/s`).
* **Correctness & Live Continuous Batching**:
  * `verify-path-b`: **32/32 exact bit-level token match** between Path A (`B=1`) and Path B (`B=4` Slot 0) across 4 heterogeneous concurrent prompts, zero cross-slot leakage.
  * Continuous Batching stress test: **160/160** heterogeneous requests (`concurrency=128`, staggered lengths `8..24`, dynamic slot allocation/recycling) completed cleanly (`5,887` step-tokens in `13.05–13.55 s` = **435–451 tok/s wall** including ramp-up/drain).

## Phase 2 End-to-End Path A Results (`Qwen4-35B-A3B`, Batch=1, Greedy Decode)

Measured on AMD Ryzen AI Max+ 395 / Radeon 8060S (Adrenalin `26.3.1 LLPC`, Vulkan `1.4.344`, Windows 11) against local `llama.cpp` Vulkan (`b13002`) on the exact same `Q4_K_M` GGUF (`36.08 GB`):

| Engine / Configuration | Cold Load | GPU UMA | Decode (GPU) | Decode (Wall) | vs `llama.cpp` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `llama.cpp` Vulkan (`b13002` baseline) | ~86 s | ~20 GiB | — | **50.4 tok/s** | 1.00× |
| `strix-vk` Path A v1 (initial unfused) | 31.6 s | 18.16 GiB | 41.3 tok/s (24.24 ms) | 34.5 tok/s (28.98 ms) | 0.68× |
| `strix-vk` Path A (`Q8_T16x32` LM Head, `BF16-SR`, `--ple-ram`) | **34.5 s** | **18.36 GiB** | **80.0 tok/s** (12.50 ms) | **77.5 tok/s** (12.91 ms) | **1.54× Wall / 1.59× GPU** |
| `strix-vk` Path A (`--output-q4`, `BF16-SR`, `--ple-ram`) | **34.9 s** | **18.12 GiB** | **88.4 tok/s** (11.31 ms) | **85.9 tok/s** (11.64 ms) | **1.70× Wall / 1.75× GPU** |

* **Whole-model effective DRAM bandwidth**: `1,954 MB / 11.31 ms = 172.8 GB/s` (`lm_head` hits **227.8 GB/s** = 96.4% of raw 236.3 GB/s Wave32 read ceiling; `dn_qkvz_ba` hits **193.9 GB/s** across 30 barriers).
* **Wall breakdown**: `GPU = 11.31 ms | CPU(PLE/emb) = 0.09 ms | WDDM/Print = 0.24 ms`.
* **Quality check (`--suite`)**: Verified coherent, accurate greedy generation across factual QA (14 capitals incl. UTF-8 `Brasília`), iterative Python Fibonacci code, and multi-step arithmetic (`80 × 2.5 = 200 km`).

## Phase 1 Micro-Benchmark Results (Updated with Split-K GEMV)

| Kernel / Benchmark | Correctness vs CPU | Measured Result |
| :--- | :---: | :--- |
| **Kernel 1: `q4_gemv.comp`** (4-Wave32 Split-K) | `max_abs = 1.67e-6` (PASS) | **235.9 GB/s** (30L Dense) / **244.1 GB/s** (40L 9/256 MoE) |
| **Kernel 2: `moe_grouped_wmma.comp`** (256-Exp Top-8) | `max_abs = 1.10e-3` (PASS) | B=256: **0.893 ms** (Gate/Up) / **1.013 ms** (Down)<br>B=512: **0.939 ms** (Gate/Up, **9.15 TFLOPS**) / **1.163 ms** (Down) |
| **Kernel 3: `deltanet_step.comp`** (30L, `BF16-SR`) | 2,048-step Cos = **0.99933–0.99989** (vs FP16 **11.13%** drift) | B=1: **0.27 ms** (`237.0 GB/s`)<br>B=256: **103.6 ms** (`7.5 GiB`)<br>B=512: **192.4 ms** (`15.0 GiB`) |

## Build & Run

Requires Rust (`stable-x86_64-pc-windows-gnullvm` pinned in `rust-toolchain.toml`, zero MSVC/Admin required) and `glslang` (`tools/glslang/bin/glslang.exe` or LunarG Vulkan SDK in `PATH`).

```powershell
cargo build --release

# Point STRIX_MODEL to your local Qwen4-35B-A3B GGUF (or pass `--model <path>` on each command)
$env:STRIX_MODEL = "path\to\qwen4-35b-a3b-q4_k_m.gguf"

# Phase 4: Start OpenAI + TOKENET-Native Dual-Path HTTP/1.1 + SSE Server (Hybrid Speculative + INT8 KV + Native Tool Calling)
.\target\release\strix-vk.exe serve --host 127.0.0.1 --port 8080 --max-slots 8 --max-ctx 32768 --prefix-cache-slots 16 --speculative hybrid --mtp-draft 1 --kv-cache int8 --deltanet bf16-sr --output-q4 --ple-ram

# Phase 4B/4C: Speculative Decoding Suite + Stochastic T=0.7 + FA2 Prefill + Path B Batched MTP (B=8)
.\target\release\strix-vk.exe bench-spec --max-tokens 96 --kv-cache int8 --deltanet bf16-sr --output-q4 --ple-ram

# Phase 4A: Automated Auto-Switching, Hybrid Prefix State Cache & 1->64->1 Elasticity Suite
.\target\release\strix-vk.exe verify-phase4 --burst-size 64 --deltanet bf16-rtn

# Phase 2 / 4B: End-to-End Qwen4-35B-A3B Path A inference (add `--speculative hybrid` for 100-118+ tok/s!)
.\target\release\strix-vk.exe run --prompt "The capital of France is" --max-tokens 64 --speculative hybrid --mtp-draft 1 --deltanet bf16-sr --output-q4 --ple-ram --profile

# Multi-prompt validation suite (factual + code + math) with high-precision Q8 LM head
.\target\release\strix-vk.exe run --suite --max-tokens 96 --deltanet bf16-sr --ple-ram

# Phase 3: Path B Equivalence Verification (4 heterogeneous prompts + Path A exact match + Chunked Prefill)
.\target\release\strix-vk.exe verify-path-b --max-tokens 32 --deltanet bf16-rtn

# Phase 3: Path B Throughput (B=64..512), PP512/PP2048 Chunked Prefill & Continuous Batching Stress Test
.\target\release\strix-vk.exe bench-path-b --batches 64,128,256,384,512 --decode-steps 6 --deltanet bf16-rtn --output-q4 --ple-ram --profile

# Phase 1 micro-benchmarks & Path A kernel diagnostics
.\target\release\strix-vk.exe all
.\target\release\strix-vk.exe diag
```

## System Prerequisites for High Concurrency (`Batch = 256–640`)

1. **BIOS / AMD Adrenalin VGM**: Dedicated VRAM is **72.35 GiB** (sufficient for Path A `18.12 GiB` + Path B `B=640` `23.22 GiB` = `41.6 GiB` total; raising to `96 GiB` gives extra headroom for longer multi-sequence QSA KV caches).
2. **Windows WDDM TDR**: All `B=64–640` steps (`0.15–0.64 s`) and `PP512` chunks (`0.33 s`) run safely under the default 2s WDDM TDR. For longer `T > 1024` single-chunk dispatches or heavy debugging, import [`tools/set_tdr_30s.reg`](tools/set_tdr_30s.reg) as Administrator (sets `TdrDelay = 30`, `TdrDdiDelay = 30` under `HKLM\SYSTEM\CurrentControlSet\Control\GraphicsDrivers`) and reboot.

## Roadmap

* **Phase 1 (Done)**: Core `ash` BDA UMA runtime + unified `Q4_T16x32` layout + verified GEMV / 256-Expert Grouped WMMA / Gated DeltaNet micro-benchmarks.
* **Phase 2 (Done)**: Complete GGUF parser + streaming `Q4_T16x32`/`Q8_T16x32` repacker + full `Qwen4-35B-A3B` 40-layer single-CB Path A engine hitting **88.4 tok/s GPU / 85.9 tok/s Wall** (**1.75×** `llama.cpp` Vulkan).
* **Phase 3 (Done)**: Paged DeltaNet + Paged QSA KV pool, Continuous Batching scheduler, 100% GPU MoE token sort + `vkCmdDispatchIndirect` Grouped WMMA, fused Tile-Argmax LM Head, and in-register Chunked Prefill hitting **1,000.3 tok/s GPU / 990.4 tok/s Wall** (`B=512`), **1,531 tok/s** (`PP512`), **1,401 tok/s** (`PP2048`), and **32/32 exact match** vs Path A.
* **Phase 4A (Done)**: Dynamic Path A/B auto-dispatcher (`0.35 ms` GPU state sync, `32/32` exact live mid-gen switch), Hybrid Prefix State Cache (30L DeltaNet snapshots + zero-copy refcounted 10L Paged QSA KV blocks), 8-Wave32 FlashDecoding QSA (`84.8 tok/s` at `ctx=591`), `HOST_CACHED` UMA sampling (`81.1 tok/s` HTTP wall at `temp=0.7`), and OpenAI-compatible HTTP/1.1 + SSE server (`strix-vk serve`).
* **Phase 4B (Done)**: Native `blk.40` Qwen4 MTP + Neural-Gated Prompt Lookup Hybrid speculative engine (`100.1–114.4 tok/s Wall` / `103.8–118.7 tok/s GPU`, **2.0×–2.3×** `llama.cpp` Vulkan) with fused single-CB commit+MTP, bit-exact DeltaNet rollback, and Path B GPU Gumbel-Max per-request temperature sampling.
* **Phase 4C (Done)**: Universal `blk.40` MTP (long prompts + Prefix State Cache + `T > 0` Leviathan-Chen rejection sampling at **105–109 tok/s GPU**), 1-submit fused static Verify+Accept+Commit+MTP CB (**110–119 tok/s Wall**), 256-thread FA2 WMMA Prefill (**1,806.7 tok/s PP512**), symmetric **INT8 QSA KV Cache** (**-49.2%** KV UMA), and **Path B Batched MTP (`M=2`)** (**1.33×** at `B=8` concurrent agents).
