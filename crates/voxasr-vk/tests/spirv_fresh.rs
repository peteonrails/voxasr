//! The committed SPIR-V must match a fresh build of the shaders. Skipped
//! (with a note) where glslc is not installed.

#[test]
fn committed_spirv_is_fresh() {
    let have_glslc = std::process::Command::new("glslc").arg("--version").output().map(|o| o.status.success()).unwrap_or(false);
    if !have_glslc {
        eprintln!("glslc not found: SPIR-V freshness not checked");
        return;
    }
    let script = concat!(env!("CARGO_MANIFEST_DIR"), "/build-shaders.sh");
    let out = std::process::Command::new("sh").arg(script).arg("--check").output().expect("run build-shaders.sh");
    assert!(out.status.success(), "stale SPIR-V:\n{}", String::from_utf8_lossy(&out.stderr));
}
