use std::{env, process::Command};

/// The prebuilt ONNX Runtime includes CoreML code that calls `__isPlatformVersionAtLeast`.
/// That symbol lives in clang's runtime library, which rustc does not link on macOS.
fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    if env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("macos") {
        return;
    }
    let output = Command::new("xcrun")
        .args(["clang", "--print-resource-dir"])
        .output()
        .expect("run xcrun clang");
    assert!(
        output.status.success(),
        "xcrun clang --print-resource-dir failed"
    );
    let resources = String::from_utf8(output.stdout).expect("clang resource dir is UTF-8");
    println!(
        "cargo:rustc-link-arg={}/lib/darwin/libclang_rt.osx.a",
        resources.trim()
    );
}
