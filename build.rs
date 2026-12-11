use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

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

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let shaders_dir = manifest_dir.join("shaders");

    println!("cargo:rerun-if-changed=shaders");
    println!("cargo:rerun-if-env-changed=VULKAN_SDK");

    let (compiler, is_glslc) = find_glsl_compiler(&manifest_dir);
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
    }
}
