mod bench;
mod model;
mod quant;
mod serve;
mod vk;

use anyhow::{anyhow, Result};
use clap::{Parser, Subcommand};
use std::io::Write;
use std::time::Instant;

use model::mtp::{SpecMode, SpeculativeEngine, DEFAULT_MTP_SHORTLIST};
use model::path_b::{BatchTokenInput, PathBEngine};
use model::qwen4::Qwen4Engine;
use model::tokenizer::ChatMessage;
use serve::engine::{DualPathEngine, IncomingRequest, SamplingParams};
use serve::http_server;
use vk::{GpuProfiler, UmaAllocator, VkContext};

fn parse_deltanet_mode(s: &str) -> u32 {
    match s {
        "fp32" => 0,
        "fp16" => 1,
        "bf16-rtn" => 2,
        "int8-sr" => 4,
        _ => 3,
    }
}

fn resolve_model_path(model: Option<String>) -> Result<String> {
    if let Some(p) = model {
        if !p.trim().is_empty() {
            return Ok(p);
        }
    }
    if let Ok(env_p) = std::env::var("STRIX_MODEL") {
        if !env_p.trim().is_empty() {
            return Ok(env_p);
        }
    }
    Err(anyhow!(
        "Model path not specified. Pass `--model <path/to/qwen4-35b-a3b.gguf>` or set the `STRIX_MODEL` environment variable."
    ))
}

#[derive(Parser)]
#[command(name = "strix-vk", about = "Dual-Path Vulkan Compute Engine (Max+ 395 / Qwen4-35B-A3B)")]
struct Cli {
    #[command(subcommand)]
    cmd: Option<Cmd>,
}

#[derive(Subcommand)]
enum Cmd {
    /// Print GPU, Vulkan limits, Cooperative Matrix capabilities, and UMA memory budget
    Probe,
    /// Phase 1 Kernel 1: Wave32 BDA Fused Q4_T16x32 GEMV (Path A)
    BenchGemv,
    /// Phase 1 Kernel 2: 256-Expert Q4_T16x32 Grouped FP16 WMMA (Path B)
    BenchWmma,
    /// Phase 1 Kernel 3: Gated DeltaNet 2048-Step Drift + 30-Layer Latency
    BenchDeltanet,
    /// Run full Phase 1 verification & micro-benchmark suite
    All,
    /// Live GPU-vs-CPU numerical verification of all Path A, Path B WMMA, INT8 KV, WY DeltaNet, FA2 & MTP kernels
    VerifyKernels,
    /// Path A barrier & kernel micro-diagnostics
    Diag,
    /// Phase 2: End-to-End Path A single-CB inference on Qwen4-35B-A3B GGUF
    Run {
        /// Path to Qwen4-35B-A3B GGUF file (or set STRIX_MODEL env var)
        #[arg(long)]
        model: Option<String>,
        #[arg(long, default_value = "The capital of France is")]
        prompt: String,
        #[arg(long, default_value_t = 32)]
        max_tokens: usize,
        #[arg(long, default_value_t = 2048)]
        max_ctx: usize,
        /// DeltaNet state precision: fp32 | fp16 | bf16-rtn | bf16-sr | int8-sr
        #[arg(long, default_value = "bf16-sr")]
        deltanet: String,
        /// Use Q4_T16x32 (faster) instead of Q8_T16x32 for output.weight LM head
        #[arg(long, default_value_t = false)]
        output_q4: bool,
        /// Pre-fault 14.1 GiB PLE table into OS RAM cache (zero VRAM, eliminates NVMe decode stalls)
        #[arg(long, default_value_t = false)]
        ple_ram: bool,
        /// Run 3-prompt validation suite (factual + code + math) in one model load
        #[arg(long, default_value_t = false)]
        suite: bool,
        /// Print detailed per-component GPU hardware timestamp breakdown
        #[arg(long, default_value_t = false)]
        profile: bool,
        /// Speculative decoding mode: off | lookup | mtp | hybrid
        #[arg(long, default_value = "off")]
        speculative: String,
        /// Native blk.40 MTP draft length (1..3)
        #[arg(long, default_value_t = 1)]
        mtp_draft: usize,
        /// Lossless shortlist vocab size for blk.40 greedy MTP LM head (0 = full 248320, default 65536)
        #[arg(long, default_value_t = DEFAULT_MTP_SHORTLIST)]
        mtp_shortlist: usize,
        /// QSA KV cache precision: int8 | fp16 (int8 cuts KV UMA & attention BW by 49.2%!)
        #[arg(long, default_value = "int8")]
        kv_cache: String,
    },
    /// Phase 3: Verify Path B batched inference vs Path A (equivalence + zero cross-slot leakage)
    VerifyPathB {
        /// Path to Qwen4-35B-A3B GGUF file (or set STRIX_MODEL env var)
        #[arg(long)]
        model: Option<String>,
        #[arg(long, default_value_t = 32)]
        max_tokens: usize,
        #[arg(long, default_value = "bf16-sr")]
        deltanet: String,
        #[arg(long, default_value_t = true)]
        output_q4: bool,
    },
    /// Phase 3: High-Concurrency Path B Continuous Batching & Throughput Sweep (B=64..512)
    BenchPathB {
        /// Path to Qwen4-35B-A3B GGUF file (or set STRIX_MODEL env var)
        #[arg(long)]
        model: Option<String>,
        /// Comma-separated batch sizes to benchmark (e.g. "64,128,256,384,512")
        #[arg(long, default_value = "64,128,256,384,512")]
        batches: String,
        #[arg(long, default_value_t = 16)]
        decode_steps: usize,
        #[arg(long, default_value_t = 256)]
        max_ctx: usize,
        #[arg(long, default_value = "bf16-sr")]
        deltanet: String,
        #[arg(long, default_value_t = true)]
        output_q4: bool,
        #[arg(long, default_value_t = true)]
        ple_ram: bool,
        /// Also run live Continuous Batching slot-recycling test
        #[arg(long, default_value_t = false)]
        continuous: bool,
        /// Print per-component GPU hardware timestamp breakdown at peak batch
        #[arg(long, default_value_t = true)]
        profile: bool,
    },
    /// Phase 4: Automated Verification & Benchmark for Auto Path A<->B Switching, Hybrid Prefix Cache & Burst Elasticity
    VerifyPhase4 {
        /// Path to Qwen4-35B-A3B GGUF file (or set STRIX_MODEL env var)
        #[arg(long)]
        model: Option<String>,
        #[arg(long, default_value_t = 64)]
        burst_size: usize,
        #[arg(long, default_value = "bf16-rtn")]
        deltanet: String,
        #[arg(long, default_value_t = true)]
        output_q4: bool,
        #[arg(long, default_value_t = true)]
        ple_ram: bool,
        /// QSA KV cache precision: int8 | fp16
        #[arg(long, default_value = "int8")]
        kv_cache: String,
    },
    /// Phase 4: Run OpenAI-Compatible Dual-Path HTTP/1.1 + SSE Inference Server
    Serve {
        /// Path to Qwen4-35B-A3B GGUF file (or set STRIX_MODEL env var)
        #[arg(long)]
        model: Option<String>,
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        #[arg(long, default_value_t = 8080)]
        port: u16,
        #[arg(long, default_value_t = 64)]
        max_slots: usize,
        #[arg(long, default_value_t = 4096)]
        max_ctx: usize,
        #[arg(long, default_value_t = 32)]
        prefix_cache_slots: usize,
        /// DeltaNet state precision: fp32 | fp16 | bf16-rtn | bf16-sr | int8-sr
        #[arg(long, default_value = "bf16-sr")]
        deltanet: String,
        /// Use Q4_T16x32 (faster) instead of Q8_T16x32 for output.weight LM head
        #[arg(long, default_value_t = true)]
        output_q4: bool,
        /// Pre-fault 14.1 GiB PLE table into OS RAM cache
        #[arg(long, default_value_t = true)]
        ple_ram: bool,
        /// Enable Qwen4 <think> reasoning by default on /v1/chat/completions
        #[arg(long, default_value_t = false)]
        thinking: bool,
        /// Speculative decoding mode for Path A: off | lookup | mtp | hybrid
        #[arg(long, default_value = "hybrid")]
        speculative: String,
        /// Native blk.40 MTP draft length (1..3)
        #[arg(long, default_value_t = 1)]
        mtp_draft: usize,
        /// Lossless shortlist vocab size for blk.40 greedy MTP LM head (0 = full 248320, default 65536)
        #[arg(long, default_value_t = DEFAULT_MTP_SHORTLIST)]
        mtp_shortlist: usize,
        /// QSA KV cache precision: int8 | fp16 (int8 cuts KV UMA by 49.2%!)
        #[arg(long, default_value = "int8")]
        kv_cache: String,
    },
    /// Phase 4B: Verify & Benchmark Native blk.40 MTP, Prompt Lookup, Hybrid Speculation & Path B Gumbel-Max Sampling
    BenchSpec {
        /// Path to Qwen4-35B-A3B GGUF file (or set STRIX_MODEL env var)
        #[arg(long)]
        model: Option<String>,
        #[arg(long, default_value_t = 96)]
        max_tokens: usize,
        #[arg(long, default_value = "bf16-sr")]
        deltanet: String,
        #[arg(long, default_value_t = true)]
        output_q4: bool,
        #[arg(long, default_value_t = true)]
        ple_ram: bool,
        /// Lossless shortlist vocab size for blk.40 greedy MTP LM head (0 = full 248320, default 65536)
        #[arg(long, default_value_t = DEFAULT_MTP_SHORTLIST)]
        mtp_shortlist: usize,
        /// QSA KV cache precision: int8 | fp16
        #[arg(long, default_value = "int8")]
        kv_cache: String,
    },
}

fn print_probe(ctx: &VkContext, alloc: &UmaAllocator) {
    let s = &ctx.summary;
    println!("======================================================================");
    println!("  strix-vk Hardware & Vulkan Capability Probe");
    println!("======================================================================");
    println!("  Device            : {}", s.name);
    println!("  Driver            : {}", s.driver_info);
    println!(
        "  Vulkan API        : {}.{}.{}",
        ash::vk::api_version_major(s.api_version),
        ash::vk::api_version_minor(s.api_version),
        ash::vk::api_version_patch(s.api_version)
    );
    println!("  Compute Queue Fam : {} (Async Compute)", s.compute_queue_family);
    println!("  Timestamp Period  : {:.1} ns", s.timestamp_period_ns);
    println!("  LDS (Shared Mem)  : {} KiB", s.max_shared_mem_bytes / 1024);
    println!("  Push Constants    : {} bytes", s.max_push_constants_bytes);
    println!(
        "  Subgroup Size     : default={} (min={}, max={})",
        s.default_subgroup_size, s.min_subgroup_size, s.max_subgroup_size
    );
    println!(
        "  Single Alloc Cap  : maxBufferSize={:.2} GiB, maxMemAlloc={:.2} GiB",
        s.max_buffer_size as f64 / (1024.0 * 1024.0 * 1024.0),
        s.max_memory_allocation_size as f64 / (1024.0 * 1024.0 * 1024.0)
    );
    println!(
        "  Zero-Copy UMA     : memType={} (DEVICE_LOCAL|HOST_VISIBLE|HOST_COHERENT)",
        alloc.zero_copy_mem_type()
    );
    println!(
        "  CoopMat KHR       : {} configs | FP16->FP32={} | BF16->FP32={} | I8->I32={}",
        s.coopmat_count,
        s.coopmat_fp16_fp32_16x16x16,
        s.coopmat_bf16_fp32_16x16x16,
        s.coopmat_i8_i32_16x16x16
    );
    if !s.coopmat_configs.is_empty() {
        println!("  CoopMat Subgroup  : {}", s.coopmat_configs.join(", "));
    }
    println!("  Memory Priority   : VK_EXT_memory_priority={}", s.has_memory_priority);
    for (idx, size, budget, usage, dev_local) in ctx.query_memory_budget() {
        println!(
            "  Heap[{idx}] {:<11}: size={:.2} GiB | budget={:.2} GiB | usage={:.2} GiB",
            if dev_local { "DEVICE_LOC" } else { "HOST_RAM" },
            size as f64 / (1024.0 * 1024.0 * 1024.0),
            budget as f64 / (1024.0 * 1024.0 * 1024.0),
            usage as f64 / (1024.0 * 1024.0 * 1024.0)
        );
    }
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let ctx = VkContext::new()?;
    let alloc = UmaAllocator::new(&ctx)?;
    let prof = GpuProfiler::new(&ctx)?;

    let res = match cli.cmd.unwrap_or(Cmd::All) {
        Cmd::Probe => {
            print_probe(&ctx, &alloc);
            Ok(())
        }
        Cmd::BenchGemv => {
            print_probe(&ctx, &alloc);
            bench::gemv::run(&ctx, &alloc, &prof)
        }
        Cmd::BenchWmma => {
            print_probe(&ctx, &alloc);
            bench::moe_wmma::run(&ctx, &alloc, &prof)
        }
        Cmd::BenchDeltanet => {
            print_probe(&ctx, &alloc);
            bench::deltanet::run(&ctx, &alloc, &prof)
        }
        Cmd::All => {
            print_probe(&ctx, &alloc);
            bench::gemv::run(&ctx, &alloc, &prof)?;
            bench::moe_wmma::run(&ctx, &alloc, &prof)?;
            bench::deltanet::run(&ctx, &alloc, &prof)
        }
        Cmd::VerifyKernels => {
            print_probe(&ctx, &alloc);
            bench::verify_kernels::run(&ctx, &alloc, &prof)
        }
        Cmd::Diag => bench::diag::run(&ctx, &alloc, &prof),
        Cmd::Run {
            model,
            prompt,
            max_tokens,
            max_ctx,
            deltanet,
            output_q4,
            ple_ram,
            suite,
            profile,
            speculative,
            mtp_draft,
            mtp_shortlist,
            kv_cache,
        } => {
            let dn_mode = parse_deltanet_mode(&deltanet);
            let kv_int8 = !kv_cache.eq_ignore_ascii_case("fp16");
            let spec_mode = SpecMode::parse(&speculative);
            let model = resolve_model_path(model)?;
            let mut engine = Qwen4Engine::load_ext(&ctx, &alloc, &model, max_ctx, dn_mode, !output_q4, kv_int8)?;
            let mut spec_eng = if spec_mode != SpecMode::Off {
                Some(SpeculativeEngine::new_ext(
                    &engine,
                    &ctx,
                    &alloc,
                    spec_mode,
                    mtp_draft,
                    mtp_shortlist,
                )?)
            } else {
                None
            };
            let _ = engine
                .gguf
                .shrink_to_runtime_tensors(&["token_embd.weight", "per_layer_token_embd.weight"]);
            if ple_ram {
                engine.warmup_ple_ram()?;
            }

            let prompts: Vec<String> = if suite {
                vec![
                    "The capital of France is".to_string(),
                    "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number iteratively.\"\"\"\n".to_string(),
                    "Question: A train travels at 80 km/h for 2.5 hours. How many kilometers does it travel?\nAnswer: To find the distance,".to_string(),
                ]
            } else {
                vec![prompt]
            };

            let mut last_tok_for_prof = 0u32;
            for (pidx, cur_prompt) in prompts.iter().enumerate() {
                if pidx > 0 {
                    engine.reset_state();
                    if let Some(ref mut sp) = spec_eng {
                        sp.reset();
                    }
                }
                let prompt_ids = engine.tokenizer.encode(cur_prompt);
                println!(
                    "\n[Prompt {}/{}] ({} tokens, spec={:?}): {:?}",
                    pidx + 1,
                    prompts.len(),
                    prompt_ids.len(),
                    spec_mode,
                    cur_prompt
                );

                let t_pf = Instant::now();
                let mut next_tok = 0u32;
                if let Some(ref mut sp) = spec_eng {
                    let (first, _) = sp.prefill_prompt(&mut engine, &ctx, &prof, &prompt_ids)?;
                    next_tok = first;
                } else {
                    for (i, &tid) in prompt_ids.iter().enumerate() {
                        let is_last = i + 1 == prompt_ids.len();
                        let (pred, _, _) = engine.step_single_cb(&ctx, &prof, tid, is_last)?;
                        if is_last {
                            next_tok = pred;
                        }
                    }
                }
                let pf_ms = t_pf.elapsed().as_secs_f64() * 1e3;

                print!("\nOutput: {cur_prompt}");
                std::io::stdout().flush()?;

                let mut gen_ids = Vec::with_capacity(max_tokens);
                let mut total_gpu_s = 0.0f64;
                let mut total_prep_s = 0.0f64;
                let mut emitted_after_first = 0usize;
                let t_dec = Instant::now();

                gen_ids.push(next_tok);
                print!("{}", engine.tokenizer.decode_token(next_tok));
                std::io::stdout().flush()?;

                if !engine.tokenizer.is_stop_token(next_tok) && gen_ids.len() < max_tokens {
                    if let Some(ref mut sp) = spec_eng {
                        let mut cur = next_tok;
                        while gen_ids.len() < max_tokens {
                            let rem = max_tokens - gen_ids.len();
                            let (acc, gs) = sp.step_speculative(&mut engine, &ctx, &prof, cur, rem)?;
                            total_gpu_s += gs;
                            let mut stopped = false;
                            for &tid in &acc {
                                gen_ids.push(tid);
                                emitted_after_first += 1;
                                print!("{}", engine.tokenizer.decode_token(tid));
                                std::io::stdout().flush()?;
                                cur = tid;
                                if engine.tokenizer.is_stop_token(tid) || gen_ids.len() >= max_tokens {
                                    stopped = true;
                                    break;
                                }
                            }
                            if stopped {
                                break;
                            }
                        }
                        last_tok_for_prof = cur;
                    } else {
                        for _ in 1..max_tokens {
                            let (pred, gpu_s, prep_s) = engine.step_single_cb(&ctx, &prof, next_tok, true)?;
                            total_gpu_s += gpu_s;
                            total_prep_s += prep_s;
                            next_tok = pred;
                            gen_ids.push(next_tok);
                            emitted_after_first += 1;
                            print!("{}", engine.tokenizer.decode_token(next_tok));
                            std::io::stdout().flush()?;
                            if engine.tokenizer.is_stop_token(next_tok) {
                                break;
                            }
                        }
                        last_tok_for_prof = next_tok;
                    }
                }
                let wall_s = t_dec.elapsed().as_secs_f64();
                let n_tok = emitted_after_first.max(1);
                let avg_gpu_ms = (total_gpu_s / n_tok as f64) * 1e3;
                let avg_prep_ms = (total_prep_s / n_tok as f64) * 1e3;
                let avg_wall_ms = (wall_s / n_tok as f64) * 1e3;
                let avg_submit_ms = (avg_wall_ms - avg_gpu_ms - avg_prep_ms).max(0.0);

                println!("\n");
                println!("======================================================================");
                println!("  Path A End-to-End Result (Qwen4-35B-A3B, spec={:?})", spec_mode);
                println!("======================================================================");
                println!("  Prefill ({} tok)  : {:.2} ms", prompt_ids.len(), pf_ms);
                println!(
                    "  Decode  ({} tok)  : GPU = {:.2} ms/tok ({:.1} tok/s) | Wall = {:.2} ms/tok ({:.1} tok/s)",
                    n_tok,
                    avg_gpu_ms,
                    1000.0 / avg_gpu_ms,
                    avg_wall_ms,
                    1000.0 / avg_wall_ms
                );
                if let Some(ref sp) = spec_eng {
                    println!(
                        "  Spec Stats        : accept={:.1}% ({}/{}) | mean={:.2} tok/verify | PL={} MTP={} | draft={:.1}ms verify={:.1}ms commit={:.1}ms",
                        sp.stats.accept_rate() * 100.0,
                        sp.stats.draft_accepted,
                        sp.stats.draft_proposed,
                        sp.stats.mean_tokens_per_verify(),
                        sp.stats.lookup_triggers,
                        sp.stats.mtp_triggers,
                        sp.stats.total_draft_ms,
                        sp.stats.total_verify_ms,
                        sp.stats.total_commit_ms
                    );
                } else {
                    println!(
                        "  Wall Breakdown    : GPU = {:.2} ms | CPU(PLE/emb) = {:.2} ms | WDDM/Print = {:.2} ms",
                        avg_gpu_ms, avg_prep_ms, avg_submit_ms
                    );
                }
                if !suite {
                    println!("  Generated IDs     : {:?}", gen_ids);
                }
            }
            if profile && spec_eng.is_none() {
                engine.profile_step(&ctx, last_tok_for_prof)?;
            }

            if let Some(sp) = spec_eng {
                sp.destroy(&ctx.device);
            }
            engine.reset_state();
            engine.destroy(&ctx.device);
            Ok(())
        }
        Cmd::VerifyPathB {
            model,
            max_tokens,
            deltanet,
            output_q4,
        } => {
            let dn_mode = parse_deltanet_mode(&deltanet);
            let model = resolve_model_path(model)?;
            let mut engine = Qwen4Engine::load(&ctx, &alloc, &model, 512, dn_mode, !output_q4)?;

            // 1. Run Path A reference on Prompt 0
            let ref_prompt = "The capital of France is";
            let ref_ids = engine.tokenizer.encode(ref_prompt);
            let mut next_a = 0u32;
            for (i, &tid) in ref_ids.iter().enumerate() {
                let is_last = i + 1 == ref_ids.len();
                let (pred, _, _) = engine.step_single_cb(&ctx, &prof, tid, is_last)?;
                if is_last { next_a = pred; }
            }
            let mut path_a_out = Vec::with_capacity(max_tokens);
            for step in 0..max_tokens {
                path_a_out.push(next_a);
                if next_a == engine.tokenizer.eos_id || step + 1 == max_tokens { break; }
                let (pred, _, _) = engine.step_single_cb(&ctx, &prof, next_a, true)?;
                next_a = pred;
            }
            let text_a: String = path_a_out.iter().map(|&id| engine.tokenizer.decode_token(id)).collect();
            println!("\n[Path A Reference (B=1)] {ref_prompt}{text_a}");

            // 2. Run Path B (B=4 heterogeneous prompts simultaneously!)
            let mut path_b = PathBEngine::new(&engine, &ctx, &alloc, 64, 256, dn_mode)?;
            let prompts = [
                "The capital of France is",
                "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number iteratively.\"\"\"\n",
                "The capital of Japan is",
                "Question: A train travels at 80 km/h for 2.5 hours. How many kilometers does it travel?\nAnswer: To find the distance,",
            ];
            let mut seqs: Vec<(u32, Vec<u32>, Vec<u32>, Vec<u32>)> = Vec::new();
            for p in prompts {
                let slot = path_b.pool.alloc_slot().unwrap();
                let pids = engine.tokenizer.encode(p);
                seqs.push((slot, pids, Vec::new(), Vec::new()));
            }
            // Staggered Continuous Batching loop: each sequence prefills its own prompt length, then decodes `max_tokens`!
            let mut step_idx = 0usize;
            loop {
                let mut inputs_meta: Vec<(usize, u32, u32, u32)> = Vec::new();
                for (si, (slot, pids, hist, gen)) in seqs.iter().enumerate() {
                    if gen.len() >= max_tokens { continue; }
                    let pos = hist.len() as u32;
                    let tok = if hist.len() < pids.len() {
                        pids[hist.len()]
                    } else {
                        *gen.last().unwrap()
                    };
                    inputs_meta.push((si, *slot, pos, tok));
                }
                if inputs_meta.is_empty() { break; }

                let batch_inputs: Vec<BatchTokenInput<'_>> = inputs_meta
                    .iter()
                    .map(|&(si, slot, pos, tok)| BatchTokenInput {
                        slot_id: slot,
                        pos,
                        tok,
                        history_before: &seqs[si].2,
                    })
                    .collect();

                let (preds, gpu_s, _) = path_b.step_batch(&engine, &ctx, &prof, &batch_inputs, true)?;
                if step_idx == 0 {
                    println!(
                        "  [Path B step 0] B={} | gpu={:.2} ms | moe_tiles={}",
                        batch_inputs.len(),
                        gpu_s * 1e3,
                        path_b.last_moe_tile_count()
                    );
                }
                for (&(si, _, _, tok), &pred) in inputs_meta.iter().zip(preds.iter()) {
                    seqs[si].2.push(tok);
                    if seqs[si].2.len() >= seqs[si].1.len() {
                        seqs[si].3.push(pred);
                    }
                }
                step_idx += 1;
            }

            println!("\n======================================================================");
            println!("  Phase 3 Path B (B=4 Concurrent Heterogeneous) Verification");
            println!("======================================================================");
            for (i, (_, _, _, gen)) in seqs.iter().enumerate() {
                let txt: String = gen.iter().map(|&id| engine.tokenizer.decode_token(id)).collect();
                println!("  [Slot {i}] {}{txt}\n", prompts[i]);
            }

            // Compare Slot 0 token prefix match against Path A
            let exact_match = path_a_out.iter().zip(seqs[0].3.iter()).take_while(|(a, b)| a == b).count();
            println!(
                "  Path A vs Path B Slot 0 exact token match: {}/{} (first token A={} vs B={})",
                exact_match,
                path_a_out.len(),
                path_a_out.first().copied().unwrap_or(0),
                seqs[0].3.first().copied().unwrap_or(0)
            );

            // 3. Also verify Single-Sequence Chunked Prefill (entire 34-token prompt in ONE single chunk!)
            let pf_slot = path_b.pool.alloc_slot().unwrap();
            let pf_prompt = prompts[3];
            let pf_toks = engine.tokenizer.encode(pf_prompt);
            let (first_pf_tok, pf_gpu_s, _) = path_b.prefill_chunk(&engine, &ctx, &prof, pf_slot, &pf_toks, 0, pf_toks.len(), true)?;
            let mut pf_hist = pf_toks.clone();
            let mut pf_gen = vec![first_pf_tok];
            for _ in 1..max_tokens {
                let last = *pf_gen.last().unwrap();
                let inp = [BatchTokenInput { slot_id: pf_slot, pos: pf_hist.len() as u32, tok: last, history_before: &pf_hist }];
                let (preds, _, _) = path_b.step_batch(&engine, &ctx, &prof, &inp, true)?;
                pf_hist.push(last);
                pf_gen.push(preds[0]);
            }
            let pf_txt: String = pf_gen.iter().map(|&id| engine.tokenizer.decode_token(id)).collect();
            let pf_match = seqs[3].3.iter().zip(pf_gen.iter()).take_while(|(a, b)| a == b).count();
            println!(
                "\n  [Chunked Prefill Verification ({} tok in 1 chunk = {:.2} ms)] Exact match vs token-by-token Slot 3: {}/{}",
                pf_toks.len(), pf_gpu_s * 1e3, pf_match, max_tokens
            );
            println!("  Output: {pf_prompt}{pf_txt}");
            path_b.pool.free_slot(pf_slot);

            path_b.destroy(&ctx.device);
            engine.destroy(&ctx.device);
            Ok(())
        }
        Cmd::BenchPathB {
            model,
            batches,
            decode_steps,
            max_ctx,
            deltanet,
            output_q4,
            ple_ram,
            continuous,
            profile,
        } => {
            let dn_mode = parse_deltanet_mode(&deltanet);
            let batch_list: Vec<usize> = batches
                .split(',')
                .filter_map(|s| s.trim().parse::<usize>().ok())
                .collect();
            let max_b = *batch_list.iter().max().unwrap_or(&256);

            let model = resolve_model_path(model)?;
            let engine = Qwen4Engine::load(&ctx, &alloc, &model, 256, dn_mode, !output_q4)?;
            if ple_ram {
                engine.warmup_ple_ram()?;
            }
            let mut path_b = PathBEngine::new(&engine, &ctx, &alloc, max_b, max_ctx, dn_mode)?;

            // Diverse prompt seeds so every token in the batch routes realistically across all 256 MoE experts!
            let seed_prompts = [
                "The capital of France is",
                "In quantum mechanics, the Heisenberg uncertainty principle states that",
                "def quicksort(arr):\n    if len(arr) <= 1:\n        return arr\n",
                "To optimize a Vulkan compute shader on AMD RDNA 3.5, you should",
                "The Roman Empire reached its greatest territorial extent under Emperor",
                "SELECT u.id, COUNT(o.id) FROM users u JOIN orders o ON",
                "A balanced binary search tree guarantees worst-case lookup time of",
                "Photosynthesis converts sunlight, water, and carbon dioxide into",
                "In Rust, ownership and borrowing guarantee memory safety without",
                "The Fourier transform decomposes a time-domain signal into",
                "Question: If 3x + 7 = 22, what is x?\nAnswer: Subtracting 7 gives",
                "The Pacific Ocean is the largest and deepest of Earth's",
                "HTTP/3 runs over QUIC instead of TCP in order to eliminate",
                "Shakespeare wrote Hamlet around the year 1600, exploring themes of",
                "Mitochondria are double-membrane organelles responsible for generating",
                "In linear algebra, the singular value decomposition factors a matrix into",
            ];
            // Create distinct per-sequence prompts by prepending unique request numbers/topics!
            let make_prompt = |idx: usize| -> Vec<u32> {
                let base = seed_prompts[idx % seed_prompts.len()];
                let variant = format!("[Task #{}] {}", idx + 1, base);
                engine.tokenizer.encode(&variant)
            };

            println!("\n======================================================================");
            println!("  Phase 3 Path B Throughput Sweep (Qwen4-35B-A3B, Diverse Routing)");
            println!("======================================================================");
            println!("   Batch |  MoE Tiles |  GPU ms/step | Wall ms/step |  GPU tok/s | Wall tok/s | Per-Seq tok/s");
            println!("  --------------------------------------------------------------------------------------------");

            let mut last_peak_batch = 0usize;
            for &b in &batch_list {
                // Allocate `b` slots & prefill their prompts (all diverse -> realistic 256-expert routing!)
                let mut slots = Vec::with_capacity(b);
                let mut prompts_toks = Vec::with_capacity(b);
                let mut hists: Vec<Vec<u32>> = vec![Vec::new(); b];
                let mut cur_toks = vec![0u32; b];
                for i in 0..b {
                    slots.push(path_b.pool.alloc_slot().unwrap());
                    prompts_toks.push(make_prompt(i));
                }
                let max_plen = prompts_toks.iter().map(|v| v.len()).max().unwrap_or(1);
                for pstep in 0..max_plen {
                    let mut active = Vec::with_capacity(b);
                    for i in 0..b {
                        if pstep < prompts_toks[i].len() {
                            active.push((i, prompts_toks[i][pstep]));
                        }
                    }
                    let inputs: Vec<BatchTokenInput<'_>> = active
                        .iter()
                        .map(|&(i, tok)| BatchTokenInput {
                            slot_id: slots[i],
                            pos: hists[i].len() as u32,
                            tok,
                            history_before: &hists[i],
                        })
                        .collect();
                    let need_logits = pstep + 1 == max_plen || active.iter().any(|&(i, _)| pstep + 1 == prompts_toks[i].len());
                    let (preds, _, _) = path_b.step_batch(&engine, &ctx, &prof, &inputs, need_logits)?;
                    for (&(i, tok), &pred) in active.iter().zip(preds.iter()) {
                        hists[i].push(tok);
                        if pstep + 1 == prompts_toks[i].len() {
                            cur_toks[i] = pred;
                        }
                    }
                }

                // Warmup 1 decode step, then time `decode_steps` steady-state batched decode steps!
                let mut gpu_sum = 0.0f64;
                let mut wall_sum = 0.0f64;
                let mut tiles_last = 0u32;
                for step in 0..(decode_steps + 1) {
                    let inputs: Vec<BatchTokenInput<'_>> = (0..b)
                        .map(|i| BatchTokenInput {
                            slot_id: slots[i],
                            pos: hists[i].len() as u32,
                            tok: cur_toks[i],
                            history_before: &hists[i],
                        })
                        .collect();
                    let tw = Instant::now();
                    let (preds, gpu_s, _) = path_b.step_batch(&engine, &ctx, &prof, &inputs, true)?;
                    let w_s = tw.elapsed().as_secs_f64();
                    for i in 0..b {
                        hists[i].push(cur_toks[i]);
                        cur_toks[i] = preds[i];
                    }
                    if step > 0 {
                        gpu_sum += gpu_s;
                        wall_sum += w_s;
                        tiles_last = path_b.last_moe_tile_count();
                    }
                }

                let avg_gpu_ms = (gpu_sum / decode_steps as f64) * 1e3;
                let avg_wall_ms = (wall_sum / decode_steps as f64) * 1e3;
                let gpu_tps = (b as f64) * 1000.0 / avg_gpu_ms;
                let wall_tps = (b as f64) * 1000.0 / avg_wall_ms;
                println!(
                    "  {:>6} | {:>10} | {:>12.2} | {:>12.2} | {:>10.1} | {:>10.1} | {:>13.2}",
                    b,
                    tiles_last,
                    avg_gpu_ms,
                    avg_wall_ms,
                    gpu_tps,
                    wall_tps,
                    wall_tps / (b as f64)
                );

                // Profile peak batch before freeing its slots
                if profile && b == max_b {
                    last_peak_batch = b;
                    let inputs: Vec<BatchTokenInput<'_>> = (0..b)
                        .map(|i| BatchTokenInput {
                            slot_id: slots[i],
                            pos: hists[i].len() as u32,
                            tok: cur_toks[i],
                            history_before: &hists[i],
                        })
                        .collect();
                    path_b.profile_batch_step(&engine, &ctx, &inputs)?;
                }

                for s in slots {
                    path_b.pool.free_slot(s);
                }
            }

            // Benchmark Single-Sequence Chunked Prefill (PP512 & PP2048!)
            if max_b >= 512 && max_ctx >= 256 {
                println!("\n======================================================================");
                println!("  Phase 3 Chunked Prefill Benchmark (Single-Sequence In-Register DeltaNet)");
                println!("======================================================================");
                let pf_slot = path_b.pool.alloc_slot().unwrap();
                let mut long_text = String::new();
                for i in 0..80 {
                    long_text.push_str(seed_prompts[i % seed_prompts.len()]);
                    long_text.push(' ');
                }
                let mut long_toks = engine.tokenizer.encode(&long_text);
                while long_toks.len() < 2048 {
                    let ext = long_toks.clone();
                    long_toks.extend_from_slice(&ext);
                }
                for &pp_len in &[512usize, 2048usize] {
                    // Warmup + 3 timed runs
                    let mut best_gpu_ms = f64::MAX;
                    let mut best_wall_ms = f64::MAX;
                    for run_i in 0..3 {
                        path_b.pool.free_slot(pf_slot);
                        let sl = path_b.pool.alloc_slot().unwrap();
                        let tw = Instant::now();
                        let mut gpu_tot = 0.0f64;
                        let mut pos = 0usize;
                        while pos < pp_len {
                            let cl = (pp_len - pos).min(512);
                            let (_, gs, _) = path_b.prefill_chunk(&engine, &ctx, &prof, sl, &long_toks[..pp_len], pos, cl, pos + cl == pp_len)?;
                            gpu_tot += gs;
                            pos += cl;
                        }
                        let w_ms = tw.elapsed().as_secs_f64() * 1e3;
                        let g_ms = gpu_tot * 1e3;
                        if run_i > 0 {
                            best_gpu_ms = best_gpu_ms.min(g_ms);
                            best_wall_ms = best_wall_ms.min(w_ms);
                        }
                    }
                    println!(
                        "  PP{:<4} (chunk=512) | GPU = {:6.2} ms ({:6.1} tok/s) | Wall = {:6.2} ms ({:6.1} tok/s)",
                        pp_len,
                        best_gpu_ms,
                        (pp_len as f64) * 1000.0 / best_gpu_ms,
                        best_wall_ms,
                        (pp_len as f64) * 1000.0 / best_wall_ms
                    );
                }
                path_b.pool.free_slot(pf_slot);
            }

            if continuous {
                // Live Continuous Batching stress test: admit `max_b + 32` heterogeneous requests with dynamic slot recycling!
                let total_reqs = max_b.min(128) + 32;
                let conc_cap = max_b.min(128);
                println!(
                    "\n  --- Live Continuous Batching Stress Test ({} requests, concurrency={}, staggered lengths) ---",
                    total_reqs, conc_cap
                );
                struct ActiveReq {
                    req_id: usize,
                    slot: u32,
                    prompt: Vec<u32>,
                    hist: Vec<u32>,
                    gen: Vec<u32>,
                    target_gen: usize,
                }
                let mut waiting: std::collections::VecDeque<(usize, Vec<u32>, usize)> = (0..total_reqs)
                    .map(|id| (id, make_prompt(id), 8 + (id % 17)))
                    .collect();
                let mut active: Vec<ActiveReq> = Vec::with_capacity(conc_cap);
                let mut completed = 0usize;
                let mut total_tokens_out = 0usize;
                let mut sample_recycled: Option<(usize, String)> = None;
                let t_cb = Instant::now();

                while !waiting.is_empty() || !active.is_empty() {
                    while active.len() < conc_cap {
                        if let Some((req_id, prompt, target_gen)) = waiting.pop_front() {
                            if let Some(slot) = path_b.pool.alloc_slot() {
                                active.push(ActiveReq {
                                    req_id,
                                    slot,
                                    prompt,
                                    hist: Vec::new(),
                                    gen: Vec::new(),
                                    target_gen,
                                });
                            } else {
                                waiting.push_front((req_id, prompt, target_gen));
                                break;
                            }
                        } else {
                            break;
                        }
                    }

                    let step_toks: Vec<u32> = active
                        .iter()
                        .map(|r| {
                            if r.hist.len() < r.prompt.len() {
                                r.prompt[r.hist.len()]
                            } else {
                                *r.gen.last().unwrap()
                            }
                        })
                        .collect();
                    let inputs: Vec<BatchTokenInput<'_>> = active
                        .iter()
                        .zip(step_toks.iter())
                        .map(|(r, &tok)| BatchTokenInput {
                            slot_id: r.slot,
                            pos: r.hist.len() as u32,
                            tok,
                            history_before: &r.hist,
                        })
                        .collect();
                    let (preds, _, _) = path_b.step_batch(&engine, &ctx, &prof, &inputs, true)?;
                    total_tokens_out += active.len();

                    let mut i = 0;
                    while i < active.len() {
                        let tok = step_toks[i];
                        let pred = preds[i];
                        active[i].hist.push(tok);
                        if active[i].hist.len() >= active[i].prompt.len() {
                            active[i].gen.push(pred);
                        }
                        if active[i].gen.len() >= active[i].target_gen || pred == engine.tokenizer.eos_id {
                            let done = active.swap_remove(i);
                            if done.req_id >= conc_cap && sample_recycled.is_none() {
                                let txt: String = done.gen.iter().map(|&id| engine.tokenizer.decode_token(id)).collect();
                                sample_recycled = Some((done.req_id, txt));
                            }
                            path_b.pool.free_slot(done.slot);
                            completed += 1;
                        } else {
                            i += 1;
                        }
                    }
                }
                let cb_s = t_cb.elapsed().as_secs_f64();
                println!(
                    "  Completed {}/{} requests ({} total step-tokens) in {:.2}s = {:.1} tok/s wall",
                    completed,
                    total_reqs,
                    total_tokens_out,
                    cb_s,
                    total_tokens_out as f64 / cb_s
                );
                if let Some((rid, txt)) = sample_recycled {
                    println!("  Sample recycled-slot output [Req #{rid}]: {:?}", txt);
                }
            }
            let _ = last_peak_batch;

            path_b.destroy(&ctx.device);
            engine.destroy(&ctx.device);
            Ok(())
        }
        Cmd::VerifyPhase4 {
            model,
            burst_size,
            deltanet,
            output_q4,
            ple_ram,
            kv_cache,
        } => {
            let dn_mode = parse_deltanet_mode(&deltanet);
            let kv_int8 = !kv_cache.eq_ignore_ascii_case("fp16");
            let max_slots = burst_size.max(16);
            let model = resolve_model_path(model)?;
            let mut path_a = Qwen4Engine::load_ext(&ctx, &alloc, &model, 2048, dn_mode, !output_q4, kv_int8)?;
            if ple_ram {
                path_a.warmup_ple_ram()?;
            }

            // ------------------------------------------------------------------
            // Test 1: Seamless Mid-Generation Path A -> Path B -> Path A Equivalence
            // ------------------------------------------------------------------
            println!("\n======================================================================");
            println!("  Phase 4 Test 1: Mid-Generation Path A -> Path B -> Path A Auto-Switch");
            println!("======================================================================");
            let ref_prompt = "The capital of France is";
            let ref_ids = path_a.tokenizer.encode(ref_prompt);
            let mut next_a = 0u32;
            for (i, &tid) in ref_ids.iter().enumerate() {
                let is_last = i + 1 == ref_ids.len();
                let (pred, _, _) = path_a.step_single_cb(&ctx, &prof, tid, is_last)?;
                if is_last { next_a = pred; }
            }
            let mut pure_a_out = Vec::with_capacity(32);
            for step in 0..32 {
                pure_a_out.push(next_a);
                if next_a == path_a.tokenizer.eos_id || step + 1 == 32 { break; }
                let (pred, _, _) = path_a.step_single_cb(&ctx, &prof, next_a, true)?;
                next_a = pred;
            }
            let pure_a_text: String = pure_a_out.iter().map(|&id| path_a.tokenizer.decode_token(id)).collect();
            println!("  [Pure Path A Ref]  {ref_prompt}{pure_a_text}");
            path_a.reset_state();

            let mut dual = DualPathEngine::new(path_a, &ctx, &alloc, max_slots, 1024, 16, dn_mode)?;

            let r0 = dual.submit(IncomingRequest {
                prompt_tokens: ref_ids.clone(),
                system_prefix_end: None,
                params: SamplingParams { max_tokens: 32, ..Default::default() },
                is_chat: false,
                enable_thinking: false,
                tx: None,
            });
            // Tick 10 times on Path A alone (1 prefill + 9 decode steps)
            for _ in 0..10 {
                dual.tick(&ctx, &prof)?;
            }
            let a_steps_before = dual.metrics.path_a_steps;
            // Mid-generation: inject 3 concurrent heterogeneous prompts -> triggers A -> B switch!
            let burst_prompts = [
                "The capital of Japan is",
                "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number iteratively.\"\"\"\n",
                "Question: A train travels at 80 km/h for 2.5 hours. How many kilometers does it travel?\nAnswer: To find the distance,",
            ];
            for bp in burst_prompts {
                let toks = dual.path_a.tokenizer.encode(bp);
                dual.submit(IncomingRequest {
                    prompt_tokens: toks,
                    system_prefix_end: None,
                    params: SamplingParams { max_tokens: 10, ..Default::default() },
                    is_chat: false,
                    enable_thinking: false,
                    tx: None,
                });
            }
            while dual.has_work() {
                dual.tick(&ctx, &prof)?;
            }
            let r0_res = dual.completed_buffer.iter().find(|r| r.req_id == r0).unwrap().clone();
            let exact_aba = pure_a_out.iter().zip(r0_res.generated.iter()).take_while(|(a, b)| a == b).count();
            println!("  [Live A->B->A Out] {ref_prompt}{}", r0_res.text);
            println!(
                "  Exact Match vs Pure Path A: {}/{} | Path A steps: {} (before burst: {}) | Path B steps: {} | Switches A->B={}, B->A={} | Total GPU Sync = {:.2} ms",
                exact_aba,
                pure_a_out.len(),
                dual.metrics.path_a_steps,
                a_steps_before,
                dual.metrics.path_b_steps,
                dual.metrics.path_a_to_b_switches,
                dual.metrics.path_b_to_a_switches,
                dual.metrics.total_sync_ms
            );
            dual.completed_buffer.clear();

            // ------------------------------------------------------------------
            // Test 2: Hybrid Prefix State Cache Exactness & TTFT Speedup (512-tok System Prompt)
            // ------------------------------------------------------------------
            println!("\n======================================================================");
            println!("  Phase 4 Test 2: Hybrid Prefix State Cache (30L DeltaNet + Zero-Copy QSA KV)");
            println!("======================================================================");
            let sys_base = "You are Strix-VK, an expert systems engineering assistant specialized in AMD RDNA 3.5 GPU compute architecture, Vulkan 1.4 SPIR-V shaders, Wave32 cooperative matrix multiplication, unified memory bandwidth optimization, Rust low-latency serving, and Gated DeltaNet recurrent attention states. Always respond concisely, accurately, and directly without unnecessary filler. ";
            let mut sys_prompt = String::new();
            while dual.path_a.tokenizer.encode(&sys_prompt).len() < 512 {
                sys_prompt.push_str(sys_base);
            }
            let msgs_q1 = vec![
                ChatMessage::text("system", sys_prompt.clone()),
                ChatMessage::text("user", "What is the capital of France? Answer in one short sentence."),
            ];
            let msgs_q2 = vec![
                ChatMessage::text("system", sys_prompt.clone()),
                ChatMessage::text("user", "A train travels at 80 km/h for 2.5 hours. How many kilometers does it travel? Answer concisely."),
            ];
            let (q1_toks, q1_sys_end) = dual.path_a.tokenizer.encode_chat(&msgs_q1, false);
            let (q2_toks, q2_sys_end) = dual.path_a.tokenizer.encode_chat(&msgs_q2, false);
            println!(
                "  Shared System Prompt = {} tok | Q1 total = {} tok | Q2 total = {} tok",
                q1_sys_end.unwrap_or(0),
                q1_toks.len(),
                q2_toks.len()
            );

            // 2a. Cold Q2 (with cache cleared first)
            dual.prefix_cache.clear(&mut dual.path_b.pool);
            let cold_id = dual.submit(IncomingRequest {
                prompt_tokens: q2_toks.clone(),
                system_prefix_end: q2_sys_end,
                params: SamplingParams { max_tokens: 24, ..Default::default() },
                is_chat: true,
                enable_thinking: false,
                tx: None,
            });
            while dual.has_work() { dual.tick(&ctx, &prof)?; }
            let cold_res = dual.completed_buffer.iter().find(|r| r.req_id == cold_id).unwrap().clone();
            dual.completed_buffer.clear();

            // 2b. Reset cache, run Q1 (populates shared system prompt!), then run Q2 (Prefix Cache HIT!)
            dual.prefix_cache.clear(&mut dual.path_b.pool);
            let q1_id = dual.submit(IncomingRequest {
                prompt_tokens: q1_toks.clone(),
                system_prefix_end: q1_sys_end,
                params: SamplingParams { max_tokens: 16, ..Default::default() },
                is_chat: true,
                enable_thinking: false,
                tx: None,
            });
            while dual.has_work() { dual.tick(&ctx, &prof)?; }
            let q1_res = dual.completed_buffer.iter().find(|r| r.req_id == q1_id).unwrap().clone();
            dual.completed_buffer.clear();

            let warm_id = dual.submit(IncomingRequest {
                prompt_tokens: q2_toks.clone(),
                system_prefix_end: q2_sys_end,
                params: SamplingParams { max_tokens: 24, ..Default::default() },
                is_chat: true,
                enable_thinking: false,
                tx: None,
            });
            while dual.has_work() { dual.tick(&ctx, &prof)?; }
            let warm_res = dual.completed_buffer.iter().find(|r| r.req_id == warm_id).unwrap().clone();
            dual.completed_buffer.clear();

            let cache_exact = cold_res.generated.iter().zip(warm_res.generated.iter()).take_while(|(a, b)| a == b).count();
            println!("  [Q1 Output]           {:?}", q1_res.text.trim());
            println!("  [Q2 Cold Output]      {:?}", cold_res.text.trim());
            println!("  [Q2 Warm Cache Out]   {:?}", warm_res.text.trim());
            println!(
                "  Exact Match (Cold vs Prefix Cache Hit): {}/{} | Cached Prefix = {} / {} tok",
                cache_exact,
                cold_res.generated.len(),
                warm_res.cached_prefix_tokens,
                warm_res.prompt_tokens
            );
            println!(
                "  TTFT Speedup: Cold = {:.2} ms -> Warm Prefix Cache Hit = {:.2} ms ({:.1}x faster!)",
                cold_res.ttft_ms,
                warm_res.ttft_ms,
                cold_res.ttft_ms / warm_res.ttft_ms.max(0.01)
            );

            // ------------------------------------------------------------------
            // Test 3: Elasticity Benchmark (1 User Path A -> Burst of N Agents Sharing Prefix -> 1 User Path A)
            // ------------------------------------------------------------------
            println!("\n======================================================================");
            println!("  Phase 4 Test 3: Elasticity (1 -> {burst_size} Multi-Agent Burst w/ Prefix Cache -> 1)");
            println!("======================================================================");
            // 3a: Single user steady Path A
            let a0_steps = dual.metrics.path_a_tokens;
            let a0_ms = dual.metrics.path_a_gpu_ms;
            let solo_msgs = vec![
                ChatMessage::text("system", sys_prompt.clone()),
                ChatMessage::text("user", "Explain why Wave32 matters on AMD RDNA 3.5 in two sentences."),
            ];
            let (solo_toks, solo_sys) = dual.path_a.tokenizer.encode_chat(&solo_msgs, false);
            dual.submit(IncomingRequest {
                prompt_tokens: solo_toks,
                system_prefix_end: solo_sys,
                params: SamplingParams { max_tokens: 32, ..Default::default() },
                is_chat: true,
                enable_thinking: false,
                tx: None,
            });
            while dual.has_work() { dual.tick(&ctx, &prof)?; }
            let solo1_toks = dual.metrics.path_a_tokens - a0_steps;
            let solo1_ms = dual.metrics.path_a_gpu_ms - a0_ms;
            let solo1_res = dual.completed_buffer.pop().unwrap();
            println!(
                "  [Stage 1: Single User]  TTFT={:.1} ms (cached {} tok) | Path A Decode = {:.1} tok/s GPU ({} tok)",
                solo1_res.ttft_ms,
                solo1_res.cached_prefix_tokens,
                if solo1_ms > 0.0 { solo1_toks as f64 * 1000.0 / solo1_ms } else { 0.0 },
                solo1_toks
            );

            // 3b: Sudden burst of `burst_size` agents sharing the 512-tok system prompt!
            let b0_toks = dual.metrics.path_b_tokens;
            let b0_ms = dual.metrics.path_b_gpu_ms;
            let hits0 = dual.prefix_cache.stats.hits;
            let saved0 = dual.prefix_cache.stats.tokens_saved;
            let t_burst = Instant::now();
            let agent_tasks = [
                "Name the largest planet in our solar system.",
                "What is the time complexity of binary search?",
                "Convert 100 degrees Celsius to Fahrenheit.",
                "What does HTTP status code 404 mean?",
                "Name three primary colors of light.",
                "What is the chemical symbol for gold?",
                "Who wrote the play Romeo and Juliet?",
                "What is 15 multiplied by 12?",
            ];
            for i in 0..burst_size {
                let q = format!("Agent #{}: {}", i + 1, agent_tasks[i % agent_tasks.len()]);
                let msgs = vec![
                    ChatMessage::text("system", sys_prompt.clone()),
                    ChatMessage::text("user", q),
                ];
                let (toks, sys_end) = dual.path_a.tokenizer.encode_chat(&msgs, false);
                dual.submit(IncomingRequest {
                    prompt_tokens: toks,
                    system_prefix_end: sys_end,
                    params: SamplingParams { max_tokens: 24, ..Default::default() },
                    is_chat: true,
                    enable_thinking: false,
                    tx: None,
                });
            }
            while dual.has_work() { dual.tick(&ctx, &prof)?; }
            let burst_wall_s = t_burst.elapsed().as_secs_f64();
            let b_toks = dual.metrics.path_b_tokens - b0_toks;
            let b_ms = dual.metrics.path_b_gpu_ms - b0_ms;
            let burst_hits = dual.prefix_cache.stats.hits - hits0;
            let burst_saved = dual.prefix_cache.stats.tokens_saved - saved0;
            let total_gen_burst: usize = dual.completed_buffer.iter().map(|r| r.generated.len()).sum();
            println!(
                "  [Stage 2: {burst_size}-Agent Burst] Completed {}/{burst_size} in {:.2}s | Prefix Hits={}/{burst_size} (saved {} prompt tok!) | Path B GPU Decode = {:.1} tok/s ({} step-tok, {} out-tok)",
                dual.completed_buffer.len(),
                burst_wall_s,
                burst_hits,
                burst_saved,
                if b_ms > 0.0 { b_toks as f64 * 1000.0 / b_ms } else { 0.0 },
                b_toks,
                total_gen_burst
            );
            if let Some(sample) = dual.completed_buffer.last() {
                println!("    Sample Agent output: {:?}", sample.text.trim());
            }
            dual.completed_buffer.clear();

            // 3c: Drain back to single user -> verify instant recovery to ~85+ tok/s Path A!
            let a1_toks = dual.metrics.path_a_tokens;
            let a1_ms = dual.metrics.path_a_gpu_ms;
            let solo2_msgs = vec![
                ChatMessage::text("system", sys_prompt),
                ChatMessage::text("user", "List 5 European countries and their capitals."),
            ];
            let (solo2_toks, solo2_sys) = dual.path_a.tokenizer.encode_chat(&solo2_msgs, false);
            dual.submit(IncomingRequest {
                prompt_tokens: solo2_toks,
                system_prefix_end: solo2_sys,
                params: SamplingParams { max_tokens: 32, ..Default::default() },
                is_chat: true,
                enable_thinking: false,
                tx: None,
            });
            while dual.has_work() { dual.tick(&ctx, &prof)?; }
            let solo2_t = dual.metrics.path_a_tokens - a1_toks;
            let solo2_m = dual.metrics.path_a_gpu_ms - a1_ms;
            let solo2_res = dual.completed_buffer.pop().unwrap();
            println!(
                "  [Stage 3: Back to 1 User] TTFT={:.1} ms (cached {} tok) | Path A Decode = {:.1} tok/s GPU ({} tok)",
                solo2_res.ttft_ms,
                solo2_res.cached_prefix_tokens,
                if solo2_m > 0.0 { solo2_t as f64 * 1000.0 / solo2_m } else { 0.0 },
                solo2_t
            );
            println!(
                "  [Summary] Free slots = {}/{} | Free KV pages = {}/{} | Total switches A->B={}, B->A={}",
                dual.path_b.pool.free_slot_count(),
                dual.path_b.pool.max_slots,
                dual.path_b.pool.free_page_count(),
                dual.path_b.pool.num_phys_pages,
                dual.metrics.path_a_to_b_switches,
                dual.metrics.path_b_to_a_switches
            );

            dual.destroy(&ctx.device);
            Ok(())
        }
        Cmd::Serve {
            model,
            host,
            port,
            max_slots,
            max_ctx,
            prefix_cache_slots,
            deltanet,
            output_q4,
            ple_ram,
            thinking,
            speculative,
            mtp_draft,
            mtp_shortlist,
            kv_cache,
        } => {
            let dn_mode = parse_deltanet_mode(&deltanet);
            let kv_int8 = !kv_cache.eq_ignore_ascii_case("fp16");
            let spec_mode = SpecMode::parse(&speculative);
            let model = resolve_model_path(model)?;
            let path_a = Qwen4Engine::load_ext(&ctx, &alloc, &model, max_ctx, dn_mode, !output_q4, kv_int8)?;
            let mut dual = DualPathEngine::new_with_spec(
                path_a,
                &ctx,
                &alloc,
                max_slots,
                max_ctx,
                prefix_cache_slots,
                dn_mode,
                spec_mode,
                mtp_draft,
                mtp_shortlist,
            )?;
            if ple_ram {
                dual.path_a.warmup_ple_ram()?;
            }
            let bind_addr = format!("{host}:{port}");
            let srv_res = http_server::run_server(&mut dual, &ctx, &prof, &bind_addr, thinking);
            dual.destroy(&ctx.device);
            srv_res
        }
        Cmd::BenchSpec {
            model,
            max_tokens,
            deltanet,
            output_q4,
            ple_ram,
            mtp_shortlist,
            kv_cache,
        } => {
            let dn_mode = parse_deltanet_mode(&deltanet);
            let kv_int8 = !kv_cache.eq_ignore_ascii_case("fp16");
            let model = resolve_model_path(model)?;
            let mut engine = Qwen4Engine::load_ext(&ctx, &alloc, &model, 2048, dn_mode, !output_q4, kv_int8)?;
            let mut spec = SpeculativeEngine::new_ext(
                &engine,
                &ctx,
                &alloc,
                SpecMode::Hybrid,
                2,
                mtp_shortlist,
            )?;
            let _ = engine
                .gguf
                .shrink_to_runtime_tensors(&["token_embd.weight", "per_layer_token_embd.weight"]);
            if ple_ram {
                engine.warmup_ple_ram()?;
            }

            let verbatim_msg = concat!(
                "Repeat the following Rust struct verbatim, only adding `pub enable_metrics: bool,` right after `pub bind_address: String,`. Output only the Rust code block, nothing else.\n```rust\n",
                "#[derive(Debug, Clone, PartialEq)]\n",
                "pub struct EngineConfig {\n",
                "    pub max_batch_slots: usize,\n",
                "    pub max_context_tokens: usize,\n",
                "    pub deltanet_quant_mode: u32,\n",
                "    pub enable_prefix_cache: bool,\n",
                "    pub prefix_cache_capacity: usize,\n",
                "    pub speculative_draft_len: usize,\n",
                "    pub sampling_temperature: f32,\n",
                "    pub sampling_top_p: f32,\n",
                "    pub bind_address: String,\n",
                "}\n```"
            );
            let (verbatim_ids, _) = engine.tokenizer.encode_chat(
                &[ChatMessage::text("user", verbatim_msg)],
                false,
            );
            let workloads: Vec<(&str, Vec<u32>)> = vec![
                (
                    "Prose/Reasoning",
                    engine.tokenizer.encode("Question: A train travels at 80 km/h for 2.5 hours. How many kilometers does it travel? Explain step by step and also compare with a car traveling at 100 km/h.\nAnswer: To find the distance,"),
                ),
                (
                    "Python Code Gen",
                    engine.tokenizer.encode("def merge_sort(arr):\n    \"\"\"Sort a list in ascending order using merge sort.\"\"\"\n"),
                ),
                (
                    "Code Refactor",
                    engine.tokenizer.encode(concat!(
                        "Here is a Rust function:\n```rust\n",
                        "pub fn compute_metrics(values: &[f64]) -> (f64, f64, f64, f64) {\n",
                        "    let count = values.len() as f64;\n",
                        "    let sum: f64 = values.iter().sum();\n",
                        "    let mean = sum / count;\n",
                        "    let min_val = values.iter().cloned().fold(f64::INFINITY, f64::min);\n",
                        "    let max_val = values.iter().cloned().fold(f64::NEG_INFINITY, f64::max);\n",
                        "    let variance = values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / count;\n",
                        "    (mean, min_val, max_val, variance.sqrt())\n",
                        "}\n```\n",
                        "Rewrite the exact same function verbatim, only renaming `compute_metrics` to `calculate_stats` and `values` to `samples`:\n```rust\n"
                    )),
                ),
                ("Verbatim Edit (PL)", verbatim_ids),
            ];

            println!("\n======================================================================");
            println!("  Phase 4B Speculative Decoding Suite (Native blk.40 MTP + Prompt Lookup)");
            println!("======================================================================");

            // Quick hardware GPU timestamp breakdown of verify(M=2) and verify(M=5)
            spec.profile_verify_m(&engine, &ctx, &[100, 200], 64)?;
            spec.profile_verify_m(&engine, &ctx, &[100, 200, 300, 400, 500], 64)?;

            for (label, prompt_ids) in &workloads {
                println!("\n--- Workload: {label} (prompt={} tok, max_gen={} tok) ---", prompt_ids.len(), max_tokens);

                // 1. Baseline Path A (Static CB, zero speculation)
                engine.reset_state();
                let mut base_first = 0u32;
                for (i, &tid) in prompt_ids.iter().enumerate() {
                    let is_last = i + 1 == prompt_ids.len();
                    let (pred, _, _) = engine.step_single_cb(&ctx, &prof, tid, is_last)?;
                    if is_last { base_first = pred; }
                }
                let mut base_ids = vec![base_first];
                let mut base_gpu_s = 0.0f64;
                let t_base = Instant::now();
                let mut cur = base_first;
                while base_ids.len() < max_tokens && !engine.tokenizer.is_stop_token(cur) {
                    let (pred, gs, _) = engine.step_single_cb(&ctx, &prof, cur, true)?;
                    base_gpu_s += gs;
                    base_ids.push(pred);
                    cur = pred;
                }
                let base_wall_s = t_base.elapsed().as_secs_f64();
                let base_n = (base_ids.len() - 1).max(1);
                let base_gpu_tps = base_n as f64 / base_gpu_s;
                let base_wall_tps = base_n as f64 / base_wall_s;
                println!(
                    "  [Baseline Path A ] {:>3} tok | GPU = {:6.1} tok/s | Wall = {:6.1} tok/s | ref",
                    base_ids.len(), base_gpu_tps, base_wall_tps
                );
                let sample_txt: String = base_ids.iter().take(40).map(|&id| engine.tokenizer.decode_token(id)).collect();
                println!("    sample: {:?}", sample_txt);

                // 2. Test configurations: MTP(k=1), MTP(k=2), Lookup(k=4), Hybrid(k=1), Hybrid(k=2)
                let configs = [
                    ("MTP (k=1)       ", SpecMode::Mtp, 1usize),
                    ("MTP (k=2)       ", SpecMode::Mtp, 2usize),
                    ("Lookup (k=4)    ", SpecMode::Lookup, 1usize),
                    ("Hybrid (k=1)    ", SpecMode::Hybrid, 1usize),
                    ("Hybrid (k=2)    ", SpecMode::Hybrid, 2usize),
                ];
                for (cname, mode, k_mtp) in configs {
                    spec.mode = mode;
                    spec.mtp_draft_len = k_mtp;
                    spec.stats = Default::default();
                    let (first, _) = spec.prefill_prompt(&mut engine, &ctx, &prof, &prompt_ids)?;
                    let mut out_ids = vec![first];
                    let mut gpu_s = 0.0f64;
                    let t0 = Instant::now();
                    let mut c = first;
                    while out_ids.len() < max_tokens && !engine.tokenizer.is_stop_token(c) {
                        let rem = max_tokens - out_ids.len();
                        let (acc, gs) = spec.step_speculative(&mut engine, &ctx, &prof, c, rem)?;
                        gpu_s += gs;
                        for &tid in &acc {
                            out_ids.push(tid);
                            c = tid;
                            if engine.tokenizer.is_stop_token(tid) || out_ids.len() >= max_tokens {
                                break;
                            }
                        }
                    }
                    let wall_s = t0.elapsed().as_secs_f64();
                    let n_dec = (out_ids.len() - 1).max(1);
                    let gpu_tps = n_dec as f64 / gpu_s;
                    let wall_tps = n_dec as f64 / wall_s;
                    let exact = base_ids.iter().zip(out_ids.iter()).take_while(|(a, b)| a == b).count();
                    let speedup = wall_tps / base_wall_tps;
                    println!(
                        "  [{cname}] {:>3} tok | GPU = {:6.1} tok/s | Wall = {:6.1} tok/s ({:.2}x) | exact={}/{} | acc={:4.1}% mean={:.2} | d={:.0}ms v={:.0}ms c={:.0}ms",
                        out_ids.len(),
                        gpu_tps,
                        wall_tps,
                        speedup,
                        exact,
                        base_ids.len().min(out_ids.len()),
                        spec.stats.accept_rate() * 100.0,
                        spec.stats.mean_tokens_per_verify(),
                        spec.stats.total_draft_ms,
                        spec.stats.total_verify_ms,
                        spec.stats.total_commit_ms
                    );
                }
            }

            // 3. Verify Path B GPU Gumbel-Max Temperature Sampling (greedy vs stochastic in SAME batch!)
            println!("\n======================================================================");
            println!("  Phase 4B Path B GPU Gumbel-Max Sampling Verification (B=8 Mixed Batch)");
            println!("======================================================================");
            let mut path_b = PathBEngine::new(&engine, &ctx, &alloc, 16, 256, dn_mode)?;
            let p_toks = engine.tokenizer.encode("Once upon a time in a distant galaxy,");
            let mut slots = Vec::new();
            let mut hists = vec![Vec::new(); 8];
            let mut gens = vec![Vec::new(); 8];
            let mut cur_toks = vec![0u32; 8];
            for _ in 0..8 {
                slots.push(path_b.pool.alloc_slot().unwrap());
            }
            for (pi, &ptok) in p_toks.iter().enumerate() {
                let is_last = pi + 1 == p_toks.len();
                let inps: Vec<BatchTokenInput<'_>> = (0..8)
                    .map(|i| BatchTokenInput { slot_id: slots[i], pos: pi as u32, tok: ptok, history_before: &hists[i] })
                    .collect();
                let cfgs: Vec<(f32, u32)> = (0..8)
                    .map(|i| if i < 4 { (0.0, 0) } else { (0.85, 1000 + (i as u32) * 97) })
                    .collect();
                let (preds, _, _) = path_b.step_batch_sampled(&engine, &ctx, &prof, &inps, is_last, Some(&cfgs))?;
                for i in 0..8 {
                    hists[i].push(ptok);
                    if is_last {
                        cur_toks[i] = preds[i];
                        gens[i].push(preds[i]);
                    }
                }
            }
            for step in 1..20u32 {
                let inps: Vec<BatchTokenInput<'_>> = (0..8)
                    .map(|i| BatchTokenInput { slot_id: slots[i], pos: hists[i].len() as u32, tok: cur_toks[i], history_before: &hists[i] })
                    .collect();
                let cfgs: Vec<(f32, u32)> = (0..8)
                    .map(|i| if i < 4 { (0.0, 0) } else { (0.85, 1000 + (i as u32) * 97 + step * 7919) })
                    .collect();
                let (preds, _, _) = path_b.step_batch_sampled(&engine, &ctx, &prof, &inps, true, Some(&cfgs))?;
                for i in 0..8 {
                    hists[i].push(cur_toks[i]);
                    cur_toks[i] = preds[i];
                    gens[i].push(preds[i]);
                }
            }
            let greedy_all_eq = (1..4).all(|i| gens[i] == gens[0]);
            let stoch_unique: std::collections::HashSet<&Vec<u32>> = (4..8).map(|i| &gens[i]).collect();
            println!("  Slots 0..3 (temp=0.0 greedy) all identical : {}", greedy_all_eq);
            println!("  Slots 4..7 (temp=0.85 Gumbel) unique paths : {}/4", stoch_unique.len());
            for i in [0, 4, 5, 6] {
                let txt: String = gens[i].iter().map(|&id| engine.tokenizer.decode_token(id)).collect();
                println!("    [Slot {i} temp={}] {:?}", if i < 4 { "0.00" } else { "0.85" }, txt);
            }
            for s in slots { path_b.pool.free_slot(s); }

            // 4. Verify Sprint 1: Stochastic temp=0.7 Rejection Sampling MTP + Long-Prompt Chunked Prefill -> MTP!
            println!("\n======================================================================");
            println!("  Sprint 1+2 Verification: Stochastic MTP (temp=0.7) & PP512 Breakdown");
            println!("======================================================================");
            spec.mode = SpecMode::Hybrid;
            spec.mtp_draft_len = 1;
            spec.stats = Default::default();
            let (sfirst, _) = spec.prefill_prompt_with_params(&mut engine, &ctx, &prof, &workloads[0].1, 0.7, 40, 0.95, 12345)?;
            let mut s_ids = vec![sfirst];
            let mut s_gpu = 0.0f64;
            let t_st = Instant::now();
            let mut sc = sfirst;
            let mut sstep = 0u64;
            while s_ids.len() < max_tokens && !engine.tokenizer.is_stop_token(sc) {
                let rem = max_tokens - s_ids.len();
                let (acc, gs) = spec.step_speculative_with_params(
                    &mut engine, &ctx, &prof, sc, rem, 0.7, 40, 0.95, 12345u64.wrapping_add(sstep * 7919),
                )?;
                s_gpu += gs;
                sstep += 1;
                for &tid in &acc {
                    s_ids.push(tid);
                    sc = tid;
                    if engine.tokenizer.is_stop_token(tid) || s_ids.len() >= max_tokens { break; }
                }
            }
            let s_wall = t_st.elapsed().as_secs_f64();
            let s_n = (s_ids.len() - 1).max(1) as f64;
            let s_txt: String = s_ids.iter().take(40).map(|&id| engine.tokenizer.decode_token(id)).collect();
            println!(
                "  [Stochastic Hybrid T=0.7] {:>3} tok | GPU = {:6.1} tok/s | Wall = {:6.1} tok/s | acc={:4.1}% mean={:.2}",
                s_ids.len(), s_n / s_gpu, s_n / s_wall, spec.stats.accept_rate() * 100.0, spec.stats.mean_tokens_per_verify()
            );
            println!("    sample: {:?}", s_txt);

            // 5. Profile PP512 & PP1024 Chunked Prefill GPU Breakdown + Verify WMMA FlashAttention-2 Exactness!
            path_b.destroy(&ctx.device);
            let mut path_b_pf = PathBEngine::new_with_slots_mtp(&engine, &ctx, &alloc, 8, 1024, 2048, dn_mode, true)?;
            let long_prompt: Vec<u32> = workloads[0].1.iter().copied().cycle().take(2048).collect();
            let pslot = path_b_pf.pool.alloc_slot().unwrap();
            let (_, g0, _) = path_b_pf.prefill_chunk_ext(&engine, &ctx, &prof, pslot, &long_prompt, 0, 512, false, None, spec.mtp_weights())?;
            println!("  PP512  Chunk 0 (with fused blk.40 MTP KV) = {:.2} ms ({:.1} tok/s)", g0 * 1e3, 512.0 / g0);
            path_b_pf.profile_prefill_chunk(&engine, &ctx, pslot, &long_prompt, 512, 512)?;
            path_b_pf.profile_prefill_chunk(&engine, &ctx, pslot, &long_prompt, 1024, 1024)?;
            path_b_pf.pool.free_slot(pslot);

            // 6. Verify Non-Cyclic Long-Prompt (512 tok) Chunked Prefill -> Path A Native blk.40 MTP handoff!
            let non_cyclic_text = format!(
                "{}\n\n{}\n\n{}\n\nNow write a clear, detailed summary of how all three topics above connect to modern software engineering and hardware acceleration:",
                "In systems architecture, memory bandwidth often dominates performance when batch sizes are small, whereas compute throughput dominates at large batch sizes. Designers bridge this gap by combining coalesced vector loads for decode with cooperative matrix instructions for prefill and batched execution.",
                "Modern Mixture-of-Experts transformers activate only a small subset of parameters per token, drastically reducing floating-point operations while maintaining high model capacity. However, routing divergence across concurrent tokens requires token sorting and expert deduplication to avoid redundant memory traffic.",
                "Hybrid sequence models mix linear recurrent state-space layers with periodic full-attention layers. The recurrent layers maintain constant-size state matrices across arbitrary sequence lengths, while the attention layers provide exact random-access retrieval over the entire conversation history.",
            );
            let mut lp_toks = engine.tokenizer.encode(&non_cyclic_text);
            while lp_toks.len() < 420 {
                let extra = format!(" Section {}: evaluate latency, cache locality, quantization error bounds, and scheduling fairness.", lp_toks.len());
                lp_toks.extend_from_slice(&engine.tokenizer.encode(&extra));
            }
            let pslot2 = path_b_pf.pool.alloc_slot().unwrap();
            let lp_len = lp_toks.len();
            let (first_lp, _, _) = path_b_pf.prefill_chunk_ext(&engine, &ctx, &prof, pslot2, &lp_toks, 0, lp_len, true, None, spec.mtp_weights())?;
            path_b_pf.sync_slot_to_path_a_mtp(
                &mut engine, &ctx, &prof, pslot2, lp_len, &lp_toks,
                spec.mtp_weights().map(|m| (&m.k_cache, &m.v_cache)),
            )?;
            let pgs = spec.prime_mtp_last_token(&engine, &ctx, &prof, path_b_pf.pool.last_res_hc_bda(pslot2), first_lp, (lp_len - 1) as u32, 0.0, 40, 0.95, 42)?;
            spec.mode = SpecMode::Mtp;
            spec.mtp_draft_len = 1;
            spec.stats = Default::default();
            let mut lp_ids = vec![first_lp];
            let mut lp_gpu = 0.0f64;
            let t_lp = Instant::now();
            let mut lc = first_lp;
            while lp_ids.len() < 64 && !engine.tokenizer.is_stop_token(lc) {
                let rem = 64 - lp_ids.len();
                let (acc, gs) = spec.step_speculative(&mut engine, &ctx, &prof, lc, rem)?;
                lp_gpu += gs;
                for &tid in &acc {
                    lp_ids.push(tid);
                    lc = tid;
                    if engine.tokenizer.is_stop_token(tid) || lp_ids.len() >= 64 { break; }
                }
            }
            let lp_wall = t_lp.elapsed().as_secs_f64();
            let lp_n = (lp_ids.len() - 1).max(1) as f64;
            let lp_sample: String = lp_ids.iter().take(36).map(|&id| engine.tokenizer.decode_token(id)).collect();
            println!(
                "  [Long-Prompt {} -> Pure blk.40 MTP] prime={:.2}ms | {:>2} tok | GPU = {:6.1} tok/s | Wall = {:6.1} tok/s | mtp_acc={:4.1}% mean={:.2}",
                lp_len, pgs * 1e3, lp_ids.len(), lp_n / lp_gpu, lp_n / lp_wall, spec.stats.mtp_accept_rate() * 100.0, spec.stats.mean_tokens_per_verify()
            );
            println!("    sample: {:?}", lp_sample);
            path_b_pf.pool.free_slot(pslot2);

            // 7. Verify & Benchmark Sprint 4B: Path B Batched MTP (B=8, M=2) vs Baseline Path B (B=8)!
            if let Some(mtp_w) = spec.mtp_weights() {
                println!("\n======================================================================");
                println!("  Sprint 4B Verification: Path B Batched MTP (B=8, M=2) vs Baseline (B=8)");
                println!("======================================================================");
                let b8_prompts = [
                    "Explain step by step how a binary search tree balances insertions and deletions in computer science.",
                    "Write a clear Python function to compute the shortest path in a weighted graph using Dijkstra's algorithm.",
                    "Summarize the key architectural differences between unified memory APUs and discrete PCIe GPUs.",
                    "Question: A train leaves Station A at 90 km/h and travels for 3.5 hours. Calculate the total distance traveled.",
                    "Describe how HTTP/3 over QUIC eliminates head-of-line blocking compared to HTTP/2 over TCP.",
                    "Explain the Rust borrow checker rules for mutable and immutable references with a short example.",
                    "Compare symmetric per-token INT8 KV cache quantization with FP16 KV cache in terms of memory and accuracy.",
                    "Outline the main stages of photosynthesis in plant chloroplasts, from light reactions to the Calvin cycle.",
                ];
                let b8_toks: Vec<Vec<u32>> = b8_prompts
                    .iter()
                    .map(|p| engine.tokenizer.encode_chat(&[ChatMessage::text("user", *p)], false).0)
                    .collect();
                let b8_steps = 48usize;

                // 7a. Baseline Path B (B=8 standard 1-tok/seq)
                let mut base_slots = Vec::with_capacity(8);
                let mut base_hists: Vec<Vec<u32>> = Vec::with_capacity(8);
                let mut base_gens: Vec<Vec<u32>> = Vec::with_capacity(8);
                let mut base_cur = vec![0u32; 8];
                for i in 0..8 {
                    let sl = path_b_pf.pool.alloc_slot().unwrap();
                    let (first, _, _) = path_b_pf.prefill_chunk_ext(&engine, &ctx, &prof, sl, &b8_toks[i], 0, b8_toks[i].len(), true, None, None)?;
                    base_slots.push(sl);
                    base_hists.push(b8_toks[i].clone());
                    base_gens.push(vec![first]);
                    base_cur[i] = first;
                }
                let mut b8_base_gpu = 0.0f64;
                let t_b8_base = Instant::now();
                for _ in 1..b8_steps {
                    let inps: Vec<BatchTokenInput<'_>> = (0..8)
                        .map(|i| BatchTokenInput {
                            slot_id: base_slots[i],
                            pos: base_hists[i].len() as u32,
                            tok: base_cur[i],
                            history_before: &base_hists[i],
                        })
                        .collect();
                    let (preds, gs, _) = path_b_pf.step_batch(&engine, &ctx, &prof, &inps, true)?;
                    b8_base_gpu += gs;
                    for i in 0..8 {
                        base_hists[i].push(base_cur[i]);
                        base_cur[i] = preds[i];
                        base_gens[i].push(preds[i]);
                    }
                }
                let b8_base_wall = t_b8_base.elapsed().as_secs_f64();
                let b8_base_ntok = (8 * (b8_steps - 1)) as f64;
                for sl in base_slots {
                    path_b_pf.pool.free_slot(sl);
                }
                println!(
                    "  [Path B Baseline  (B=8)] {:>3} tok | GPU = {:6.1} tok/s ({:5.1}/seq) | Wall = {:6.1} tok/s",
                    b8_base_ntok as usize,
                    b8_base_ntok / b8_base_gpu,
                    b8_base_ntok / b8_base_gpu / 8.0,
                    b8_base_ntok / b8_base_wall
                );

                // 7b. Path B Batched MTP (B=8, M=2)
                let mut sp_slots = Vec::with_capacity(8);
                let mut sp_hists: Vec<Vec<u32>> = Vec::with_capacity(8);
                let mut sp_gens: Vec<Vec<u32>> = Vec::with_capacity(8);
                let mut sp_cur = vec![0u32; 8];
                let mut prime_entries = Vec::with_capacity(8);
                for i in 0..8 {
                    let sl = path_b_pf.pool.alloc_slot().unwrap();
                    let (first, _, _) = path_b_pf.prefill_chunk_ext(&engine, &ctx, &prof, sl, &b8_toks[i], 0, b8_toks[i].len(), true, None, Some(mtp_w))?;
                    sp_slots.push(sl);
                    sp_hists.push(b8_toks[i].clone());
                    sp_gens.push(vec![first]);
                    sp_cur[i] = first;
                    prime_entries.push((sl, (b8_toks[i].len() - 1) as u32, first));
                }
                let (mut drafts, prime_gs) = path_b_pf.step_batch_mtp_prime(&engine, mtp_w, &ctx, &prof, &prime_entries)?;
                let mut b8_sp_gpu = 0.0f64;
                let mut b8_sp_ver = 0.0f64;
                let mut b8_sp_cd = 0.0f64;
                let mut b8_sp_prop = 0usize;
                let mut b8_sp_acc = 0usize;
                let mut b8_sp_ntok = 0usize;
                let t_b8_sp = Instant::now();
                while sp_gens.iter().any(|g| g.len() < b8_steps) {
                    let inps: Vec<model::path_b::BatchSpecM2Input<'_>> = (0..8)
                        .map(|i| model::path_b::BatchSpecM2Input {
                            slot_id: sp_slots[i],
                            pos0: sp_hists[i].len() as u32,
                            base_tok: sp_cur[i],
                            draft_tok: drafts[i],
                            history_before: &sp_hists[i],
                            rem_budget: 2,
                        })
                        .collect();
                    let out = path_b_pf.step_batch_spec_m2(&engine, mtp_w, &ctx, &prof, &inps)?;
                    b8_sp_ver += out.verify_gpu_s;
                    b8_sp_cd += out.commit_draft_gpu_s;
                    b8_sp_gpu += out.verify_gpu_s + out.commit_draft_gpu_s;
                    b8_sp_prop += 8;
                    b8_sp_acc += out.draft_accepted;
                    for i in 0..8 {
                        let acc = &out.accepted_tokens[i];
                        b8_sp_ntok += acc.len();
                        sp_hists[i].push(sp_cur[i]);
                        if acc.len() == 2 {
                            sp_hists[i].push(drafts[i]);
                        }
                        for &t in acc {
                            sp_gens[i].push(t);
                        }
                        sp_cur[i] = *acc.last().unwrap();
                        drafts[i] = out.next_drafts[i].unwrap_or(0);
                    }
                }
                let b8_sp_wall = t_b8_sp.elapsed().as_secs_f64();
                let mut exact_seqs = 0usize;
                let mut min_match = b8_steps;
                for i in 0..8 {
                    let m = base_gens[i].iter().zip(sp_gens[i].iter()).take_while(|(a, b)| a == b).count();
                    min_match = min_match.min(m);
                    if m >= b8_steps {
                        exact_seqs += 1;
                    }
                }
                for sl in sp_slots {
                    path_b_pf.pool.free_slot(sl);
                }
                let sp_gpu_tps = b8_sp_ntok as f64 / b8_sp_gpu;
                let sp_wall_tps = b8_sp_ntok as f64 / b8_sp_wall;
                println!(
                    "  [Path B BatchedMTP(B=8)] {:>3} tok | GPU = {:6.1} tok/s ({:5.1}/seq) | Wall = {:6.1} tok/s ({:.2}x) | exact={}/8 (min={}/{}) | acc={:4.1}% | prime={:.2}ms ver={:.0}ms cd={:.0}ms",
                    b8_sp_ntok,
                    sp_gpu_tps,
                    sp_gpu_tps / 8.0,
                    sp_wall_tps,
                    sp_wall_tps / (b8_base_ntok / b8_base_wall),
                    exact_seqs,
                    min_match,
                    b8_steps,
                    (b8_sp_acc as f64 / b8_sp_prop.max(1) as f64) * 100.0,
                    prime_gs * 1e3,
                    b8_sp_ver * 1e3,
                    b8_sp_cd * 1e3
                );
            }

            path_b_pf.destroy(&ctx.device);
            spec.destroy(&ctx.device);
            engine.destroy(&ctx.device);
            Ok(())
        }
    };

    prof.destroy(&ctx.device);
    res
}
