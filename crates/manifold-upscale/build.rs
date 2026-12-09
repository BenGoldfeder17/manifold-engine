use std::env;
use std::path::{Path, PathBuf};

fn main() {
    println!("cargo:rustc-check-cfg=cfg(manifold_has_ngx)");
    println!("cargo:rerun-if-env-changed=DLSS_SDK");
    println!("cargo:rerun-if-changed=shim/ngx_shim.cpp");

    let dlss_feature = env::var_os("CARGO_FEATURE_DLSS").is_some();
    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let target_arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();

    if !dlss_feature || target_os != "windows" {
        return;
    }

    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let sdk_dir = env::var("DLSS_SDK")
        .map(PathBuf::from)
        .unwrap_or_else(|_| manifest_dir.join("../../third_party/dlss-sdk"));

    // Re-run when the SDK appears, disappears or changes, so installing it after a first
    // `--features dlss` build is picked up without `cargo clean`. (While the directory is
    // missing Cargo re-runs this script on every build; that only affects `--features dlss`.)
    println!("cargo:rerun-if-changed={}", sdk_dir.display());

    // The public SDK keeps static libraries one level below the platform folder
    // (`lib/Windows_x86_64/x64/`); older or repackaged layouts put them directly in it.
    let lib_candidates: &[&str] = match target_arch.as_str() {
        "aarch64" => &["lib/Windows_aarch64/arm64", "lib/Windows_aarch64"],
        "x86_64" => &[
            "lib/Windows_x86_64/x64",
            "lib/Windows_x86_64/x86_64",
            "lib/Windows_x86_64",
        ],
        _ => return,
    };

    let header_path = sdk_dir.join("include/nvsdk_ngx.h");
    let lib_dir = lib_candidates
        .iter()
        .map(|sub| sdk_dir.join(sub))
        .find(|dir| dir.join("nvsdk_ngx_d.lib").is_file());

    let Some(lib_dir) = lib_dir.filter(|_| Path::new(&header_path).is_file()) else {
        println!(
            "cargo:warning=Feature `dlss` enabled, but the NVIDIA DLSS SDK was not found at '{}' (need include/nvsdk_ngx.h and nvsdk_ngx_d.lib under one of: {}). Set DLSS_SDK or place it in third_party/dlss-sdk. Falling back to WGSL TSR+RCAS.",
            sdk_dir.display(),
            lib_candidates.join(", ")
        );
        return;
    };

    cc::Build::new()
        .cpp(true)
        .file("shim/ngx_shim.cpp")
        .include(sdk_dir.join("include"))
        .warnings(false)
        .compile("manifold_ngx_shim");

    println!("cargo:rustc-link-search=native={}", lib_dir.display());
    println!("cargo:rustc-link-lib=static=nvsdk_ngx_d");
    println!("cargo:rustc-link-lib=dylib=advapi32");
    println!("cargo:rustc-link-lib=dylib=user32");
    println!("cargo:rustc-cfg=manifold_has_ngx");
}
