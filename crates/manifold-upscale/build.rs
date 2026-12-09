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

    let lib_subdir = match target_arch.as_str() {
        "aarch64" => "lib/Windows_aarch64",
        "x86_64" => "lib/Windows_x86_64",
        _ => return,
    };

    let header_path = sdk_dir.join("include/nvsdk_ngx.h");
    let lib_dir = sdk_dir.join(lib_subdir);
    let static_lib = lib_dir.join("nvsdk_ngx_d.lib");

    if ! Path::new(&header_path).is_file() || !Path::new(&static_lib).is_file() {
        println!(
            "cargo:warning=Feature `dlss` enabled, but NVIDIA DLSS SDK not found at '{}' (set DLSS_SDK or place in third_party/dlss-sdk). Falling back to WGSL TSR+RCAS.",
            sdk_dir.display()
        );
        return;
    }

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
