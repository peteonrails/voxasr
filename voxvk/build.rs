// Compiles every shaders/*.comp to SPIR-V with glslc into OUT_DIR.
use std::process::Command;

fn main() {
    let out = std::env::var("OUT_DIR").unwrap();
    let names = ["gemm_f16", "gemm_f32", "layernorm", "glu", "dwconv1d", "attention", "conv2d_s2", "dwconv2d_s2", "gemm_reduce", "attention_long", "gemv_f16", "dec_step", "argmax", "gemm_small16", "gemm_small32", "gemm_small64", "attention_flash", "gemm_big4", "gemm_big8"];
    for name in names {
        let src = format!("shaders/{}.comp", name);
        println!("cargo:rerun-if-changed={}", src);
        let status = Command::new("glslc")
            .args(["--target-env=vulkan1.2", "-O", "-o"])
            .arg(format!("{}/{}.spv", out, name))
            .arg(&src)
            .status()
            .expect("glslc");
        assert!(status.success(), "glslc failed on {}", src);
    }
    println!("cargo:rerun-if-changed=shaders/common.glsl");
    println!("cargo:rerun-if-changed=shaders/gemm.glsl");
    println!("cargo:rerun-if-changed=shaders/attention.glsl");
    println!("cargo:rerun-if-changed=shaders/gemm_small.glsl");
    println!("cargo:rerun-if-changed=shaders/gemm_big.glsl");
}
