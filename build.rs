use std::collections::{HashMap, HashSet};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

/// Shaders whose single-pass streaming weight loads (QuantsBuf/ScalesBuf) or giant paged state
/// streams (NtStateBuf) should carry SPIR-V `MemoryAccess::Nontemporal` (RDNA 3.5 SLC=1 / NT)
/// so they do not evict the 30 MiB BF16 DeltaNet state + KV cache from Strix Halo's 32 MiB MALL!
const NONTEMPORAL_SHADERS: &[&str] = &[
    "q4_gemv",
    "q8_gemv",
    "q4_gemv_m",
    "q8_gemv_m",
    "moe_gate_up_silu",
    "moe_down_reduce",
    "moe_spec_m",
    "hc_fused",
    "moe_router",
    "deltanet_step_batch",
    "deltanet_spec_batch",
];

fn find_glsl_compiler(manifest_dir: &Path) -> (PathBuf, bool) {
    // 1. Project-local portable Khronos glslang
    let local_glslang = manifest_dir.join("tools/glslang/bin/glslang.exe");
    if local_glslang.exists() {
        return (local_glslang, false);
    }
    let local_val = manifest_dir.join("tools/glslang/bin/glslangValidator.exe");
    if local_val.exists() {
        return (local_val, false);
    }
    // 2. VULKAN_SDK environment variable
    if let Ok(sdk) = env::var("VULKAN_SDK") {
        let glslc = PathBuf::from(&sdk).join("Bin/glslc.exe");
        if glslc.exists() {
            return (glslc, true);
        }
        let val = PathBuf::from(&sdk).join("Bin/glslangValidator.exe");
        if val.exists() {
            return (val, false);
        }
    }
    // 3. Fallback to PATH
    for (bin, is_glslc) in [("glslang", false), ("glslangValidator", false), ("glslc", true)] {
        if Command::new(bin).arg("--version").output().is_ok() {
            return (PathBuf::from(bin), is_glslc);
        }
    }
    panic!(
        "No GLSL->SPIR-V compiler found! Place glslang.exe in tools/glslang/bin/ or install the Vulkan SDK."
    );
}

fn find_spirv_opt(manifest_dir: &Path) -> Option<PathBuf> {
    let local_opt = manifest_dir.join("tools/glslang/bin/spirv-opt.exe");
    if local_opt.exists() {
        return Some(local_opt);
    }
    if let Ok(sdk) = env::var("VULKAN_SDK") {
        let sdk_opt = PathBuf::from(&sdk).join("Bin/spirv-opt.exe");
        if sdk_opt.exists() {
            return Some(sdk_opt);
        }
    }
    if Command::new("spirv-opt").arg("--version").output().is_ok() {
        return Some(PathBuf::from("spirv-opt"));
    }
    None
}

fn decode_spv_string(words: &[u32]) -> String {
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for &w in words {
        for b in w.to_le_bytes() {
            if b == 0 {
                return String::from_utf8_lossy(&bytes).into_owned();
            }
            bytes.push(b);
        }
    }
    String::from_utf8_lossy(&bytes).into_owned()
}

/// Pure-Rust SPIR-V 1.6 pass: marks `OpLoad` (and `OpStore` for `NtStateBuf`) on named
/// `PhysicalStorageBuffer` streaming weight/state structs with `MemoryAccess::Nontemporal (0x4)`.
/// Runs BEFORE `spirv-opt` so `OpName` metadata is intact; preserves all other accesses (LDS, xbuf).
fn inject_nontemporal_spv(spv_path: &Path) -> usize {
    let raw = fs::read(spv_path).expect("read spv for nontemporal pass");
    if raw.len() < 20 || raw.len() % 4 != 0 {
        return 0;
    }
    let words: Vec<u32> = raw
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    if words[0] != 0x0723_0203 {
        return 0;
    }

    const OP_NAME: u16 = 5;
    const OP_TYPE_POINTER: u16 = 32;
    const OP_LOAD: u16 = 61;
    const OP_STORE: u16 = 62;
    const OP_ACCESS_CHAIN: u16 = 65;
    const OP_IN_BOUNDS_ACCESS_CHAIN: u16 = 66;
    const OP_PTR_ACCESS_CHAIN: u16 = 67;
    const OP_COPY_OBJECT: u16 = 83;
    const OP_CONVERT_U_TO_PTR: u16 = 120;
    const OP_BITCAST: u16 = 124;
    const OP_SELECT: u16 = 169;
    const OP_PHI: u16 = 245;
    const SC_PHYSICAL_STORAGE_BUFFER: u32 = 5349;
    const MEM_NONTEMPORAL: u32 = 0x4;

    let mut nt_load_structs: HashSet<u32> = HashSet::new();
    let mut nt_store_structs: HashSet<u32> = HashSet::new();
    let mut psb_ptr_types: HashMap<u32, u32> = HashMap::new(); // ptr_type_id -> pointee_type_id

    // Pass 1: Collect OpName and PhysicalStorageBuffer OpTypePointer
    let mut i = 5usize;
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        let op = (words[i] & 0xFFFF) as u16;
        if wc == 0 || i + wc > words.len() {
            break;
        }
        if op == OP_NAME && wc >= 3 {
            let target = words[i + 1];
            let name = decode_spv_string(&words[i + 2..i + wc]);
            match name.as_str() {
                "QuantsBuf" | "ScalesBuf" | "QuantsU1Buf" | "QuantsU2Buf" | "QuantsU4Buf" => {
                    nt_load_structs.insert(target);
                }
                s if s.starts_with("NtState") => {
                    nt_load_structs.insert(target);
                    nt_store_structs.insert(target);
                }
                _ => {}
            }
        } else if op == OP_TYPE_POINTER && wc >= 4 {
            let res_ty = words[i + 1];
            let sc = words[i + 2];
            let pointee = words[i + 3];
            if sc == SC_PHYSICAL_STORAGE_BUFFER {
                psb_ptr_types.insert(res_ty, pointee);
            }
        }
        i += wc;
    }

    if nt_load_structs.is_empty() {
        return 0;
    }

    let nt_load_ptr_types: HashSet<u32> = psb_ptr_types
        .iter()
        .filter(|(_, p)| nt_load_structs.contains(p))
        .map(|(&ty, _)| ty)
        .collect();
    let nt_store_ptr_types: HashSet<u32> = psb_ptr_types
        .iter()
        .filter(|(_, p)| nt_store_structs.contains(p))
        .map(|(&ty, _)| ty)
        .collect();

    // Pass 2: Propagate tainted pointer SSA IDs (fixed-point, typically converges in 2 passes)
    let mut load_ptrs: HashSet<u32> = HashSet::new();
    let mut store_ptrs: HashSet<u32> = HashSet::new();
    let mut id_type: HashMap<u32, u32> = HashMap::new();

    for _ in 0..4 {
        let prev_cnt = load_ptrs.len() + store_ptrs.len();
        let mut idx = 5usize;
        while idx < words.len() {
            let wc = (words[idx] >> 16) as usize;
            let op = (words[idx] & 0xFFFF) as u16;
            if wc == 0 || idx + wc > words.len() {
                break;
            }
            match op {
                OP_CONVERT_U_TO_PTR | OP_LOAD | OP_BITCAST | OP_COPY_OBJECT | OP_SELECT
                | OP_PHI | OP_ACCESS_CHAIN | OP_IN_BOUNDS_ACCESS_CHAIN | OP_PTR_ACCESS_CHAIN
                    if wc >= 4 =>
                {
                    let rty = words[idx + 1];
                    let rid = words[idx + 2];
                    id_type.insert(rid, rty);
                    if nt_load_ptr_types.contains(&rty) {
                        load_ptrs.insert(rid);
                    }
                    if nt_store_ptr_types.contains(&rty) {
                        store_ptrs.insert(rid);
                    }
                    match op {
                        OP_ACCESS_CHAIN | OP_IN_BOUNDS_ACCESS_CHAIN | OP_PTR_ACCESS_CHAIN
                        | OP_COPY_OBJECT | OP_BITCAST => {
                            let base = words[idx + 3];
                            if load_ptrs.contains(&base) {
                                load_ptrs.insert(rid);
                            }
                            if store_ptrs.contains(&base) {
                                store_ptrs.insert(rid);
                            }
                        }
                        OP_SELECT if wc >= 6 => {
                            let a = words[idx + 4];
                            let b = words[idx + 5];
                            if load_ptrs.contains(&a) && load_ptrs.contains(&b) {
                                load_ptrs.insert(rid);
                            }
                            if store_ptrs.contains(&a) && store_ptrs.contains(&b) {
                                store_ptrs.insert(rid);
                            }
                        }
                        OP_PHI => {
                            let mut any_l = false;
                            let mut any_s = false;
                            let mut k = idx + 3;
                            while k + 1 < idx + wc {
                                if load_ptrs.contains(&words[k]) {
                                    any_l = true;
                                }
                                if store_ptrs.contains(&words[k]) {
                                    any_s = true;
                                }
                                k += 2;
                            }
                            if any_l {
                                load_ptrs.insert(rid);
                            }
                            if any_s {
                                store_ptrs.insert(rid);
                            }
                        }
                        _ => {}
                    }
                }
                _ => {}
            }
            idx += wc;
        }
        if load_ptrs.len() + store_ptrs.len() == prev_cnt {
            break;
        }
    }

    // Pass 3: Rewrite OpLoad / OpStore instructions on PhysicalStorageBuffer tainted pointers
    let mut out: Vec<u32> = Vec::with_capacity(words.len() + 32);
    out.extend_from_slice(&words[0..5]);
    let mut patched = 0usize;
    let mut idx = 5usize;
    while idx < words.len() {
        let wc = (words[idx] >> 16) as usize;
        let op = (words[idx] & 0xFFFF) as u16;
        if wc == 0 || idx + wc > words.len() {
            out.extend_from_slice(&words[idx..]);
            break;
        }
        if op == OP_LOAD && wc >= 4 {
            let ptr = words[idx + 3];
            let is_psb = id_type.get(&ptr).map(|t| psb_ptr_types.contains_key(t)).unwrap_or(false);
            if is_psb && load_ptrs.contains(&ptr) {
                patched += 1;
                if wc == 4 {
                    out.push(((wc as u32 + 1) << 16) | (op as u32));
                    out.extend_from_slice(&words[idx + 1..idx + 4]);
                    out.push(MEM_NONTEMPORAL);
                } else {
                    out.extend_from_slice(&words[idx..idx + 4]);
                    out.push(words[idx + 4] | MEM_NONTEMPORAL);
                    out.extend_from_slice(&words[idx + 5..idx + wc]);
                }
                idx += wc;
                continue;
            }
        } else if op == OP_STORE && wc >= 3 {
            let ptr = words[idx + 1];
            let is_psb = id_type.get(&ptr).map(|t| psb_ptr_types.contains_key(t)).unwrap_or(false);
            if is_psb && store_ptrs.contains(&ptr) {
                patched += 1;
                if wc == 3 {
                    out.push(((wc as u32 + 1) << 16) | (op as u32));
                    out.extend_from_slice(&words[idx + 1..idx + 3]);
                    out.push(MEM_NONTEMPORAL);
                } else {
                    out.extend_from_slice(&words[idx..idx + 3]);
                    out.push(words[idx + 3] | MEM_NONTEMPORAL);
                    out.extend_from_slice(&words[idx + 4..idx + wc]);
                }
                idx += wc;
                continue;
            }
        }
        out.extend_from_slice(&words[idx..idx + wc]);
        idx += wc;
    }

    if patched > 0 {
        let mut out_bytes = Vec::with_capacity(out.len() * 4);
        for w in out {
            out_bytes.extend_from_slice(&w.to_le_bytes());
        }
        fs::write(spv_path, out_bytes).expect("write nontemporal spv");
    }
    patched
}

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let shaders_dir = manifest_dir.join("shaders");

    println!("cargo:rerun-if-changed=shaders");
    println!("cargo:rerun-if-env-changed=VULKAN_SDK");
    println!("cargo:rerun-if-env-changed=STRIX_NO_NT");

    let disable_nt = env::var("STRIX_NO_NT").map(|v| v == "1").unwrap_or(false);
    let (compiler, is_glslc) = find_glsl_compiler(&manifest_dir);
    let spirv_opt = find_spirv_opt(&manifest_dir);
    let spv_out_dir = out_dir.join("spv");
    fs::create_dir_all(&spv_out_dir).expect("create spv output dir");

    let mut entries: Vec<PathBuf> = fs::read_dir(&shaders_dir)
        .expect("read shaders/")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("comp"))
        .collect();
    entries.sort();

    for src in entries {
        let stem = src.file_stem().unwrap().to_str().unwrap();
        let dst = spv_out_dir.join(format!("{stem}.spv"));
        println!("cargo:rerun-if-changed={}", src.display());

        let mut cmd = Command::new(&compiler);
        if is_glslc {
            cmd.arg("--target-env=vulkan1.3")
                .arg("-O")
                .arg("-I")
                .arg(&shaders_dir)
                .arg(&src)
                .arg("-o")
                .arg(&dst);
        } else {
            // glslang / glslangValidator: -I<dir> must have no space
            cmd.arg("-V")
                .arg("--target-env")
                .arg("vulkan1.3")
                .arg(format!("-I{}", shaders_dir.display()))
                .arg("-o")
                .arg(&dst)
                .arg(&src);
        }

        let output = cmd
            .output()
            .unwrap_or_else(|e| panic!("failed to run {}: {e}", compiler.display()));

        if !output.status.success() {
            let stdout = String::from_utf8_lossy(&output.stdout);
            let stderr = String::from_utf8_lossy(&output.stderr);
            panic!(
                "Shader compilation failed for {}:\nSTDOUT:\n{}\nSTDERR:\n{}",
                src.display(),
                stdout,
                stderr
            );
        }

        if !disable_nt && NONTEMPORAL_SHADERS.contains(&stem) {
            let _n = inject_nontemporal_spv(&dst);
        }

        if let Some(ref opt) = spirv_opt {
            let opt_out = Command::new(opt)
                .arg("-O")
                .arg(&dst)
                .arg("-o")
                .arg(&dst)
                .output();
            if let Ok(o) = opt_out {
                if !o.status.success() {
                    let stderr = String::from_utf8_lossy(&o.stderr);
                    panic!("spirv-opt failed for {}:\n{}", src.display(), stderr);
                }
            }
        }
    }
}
