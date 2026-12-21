use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    if env::var("CARGO_FEATURE_HIP").is_err() {
        return;
    }

    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let hip_src = manifest_dir
        .join("..")
        .join("..")
        .join("kernels")
        .join("hip")
        .join("profanity_hip.hip");

    println!("cargo:rerun-if-changed={}", hip_src.display());
    println!("cargo:rerun-if-env-changed=HIP_ARCH");

    let arch = env::var("HIP_ARCH").unwrap_or_else(|_| "gfx1201".to_string());
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let obj_path = out_dir.join("profanity_hip.o");
    let lib_path = out_dir.join("libminer_hip.a");

    let mut cmd = Command::new("hipcc");
    cmd.args(["-c", &format!("--offload-arch={arch}"), "-O3", "-fPIC"]);
    // On RDNA4 (gfx1201), LLVM's post-RA machine scheduler hurts the fused
    // Keccak/secp256k1 loop ordering (~+1.2% / +22–24 MH/s warm on RX 9070 XT).
    if arch.starts_with("gfx12") {
        cmd.args(["-mllvm", "-enable-post-misched=false"]);
    }
    let status = cmd
        .arg(&hip_src)
        .arg("-o")
        .arg(&obj_path)
        .status()
        .expect("failed to execute hipcc");
    assert!(status.success(), "hipcc failed to compile profanity_hip.hip");

    let status = Command::new("ar")
        .args(["rcs"])
        .arg(&lib_path)
        .arg(&obj_path)
        .status()
        .expect("failed to execute ar");
    assert!(status.success(), "ar failed to create libminer_hip.a");

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=miner_hip");
    println!("cargo:rustc-link-lib=dylib=amdhip64");
    println!("cargo:rustc-link-lib=dylib=stdc++");
}
