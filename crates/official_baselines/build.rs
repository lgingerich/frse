use std::path::PathBuf;

fn main() {
    let Ok(manifest) = std::env::var("CARGO_MANIFEST_DIR") else {
        panic!("CARGO_MANIFEST_DIR not set");
    };
    let manifest_dir = PathBuf::from(manifest);
    let Some(root) = manifest_dir.parent().and_then(|p| p.parent()) else {
        panic!("workspace root not found");
    };
    let vendor = root.join(".bench_vendor");

    let optfsst_dir = vendor.join("optfsst");
    let optfsst_build = vendor.join("build_optfsst");
    let onpair_dir = vendor.join("onpair_cpp");
    let onpair_build = vendor.join("build_onpair");
    let boost_inc = onpair_build.join("_deps/boost-src/libs");

    println!("cargo:rerun-if-changed=ffi/shim_fsst8.cpp");
    println!("cargo:rerun-if-changed=ffi/shim_fsst12.cpp");
    println!("cargo:rerun-if-changed=ffi/shim_onpair.cpp");

    // 1. FSST-8 + OptFSST-8 shim (links prebuilt optfsst/libfsst.a)
    cc::Build::new()
        .cpp(true)
        .std("c++20")
        .opt_level(3)
        .flag("-march=native")
        .flag("-DNDEBUG")
        .flag("-Wno-c++11-narrowing")
        .include(&optfsst_dir)
        .file("ffi/shim_fsst8.cpp")
        .compile("off_fsst8_shim");

    // 2. FSST-12 + OptFSST-12 shim (directly compiles libfsst12.cpp with renamed symbols)
    cc::Build::new()
        .cpp(true)
        .std("c++20")
        .opt_level(3)
        .flag("-march=native")
        .flag("-DNDEBUG")
        .flag("-Wno-c++11-narrowing")
        .flag("-Wno-parentheses-equality")
        .include(&optfsst_dir)
        .file("ffi/shim_fsst12.cpp")
        .compile("off_fsst12_shim");

    // 3. OnPair C++ shim (links prebuilt build_onpair/lib/libonpair.a)
    let mut op_build = cc::Build::new();
    op_build
        .cpp(true)
        .std("c++20")
        .opt_level(3)
        .flag("-march=native")
        .flag("-DNDEBUG")
        .flag("-Wno-old-style-cast")
        .include(onpair_dir.join("include"));

    // Add all Boost header subdirectories fetched by OnPair's CMake
    if let Ok(entries) = std::fs::read_dir(&boost_inc) {
        for entry in entries.flatten() {
            let inc = entry.path().join("include");
            if inc.is_dir() {
                op_build.include(inc);
            }
        }
    }
    op_build
        .file("ffi/shim_onpair.cpp")
        .compile("off_onpair_shim");

    println!("cargo:rustc-link-search=native={}", optfsst_build.display());
    println!("cargo:rustc-link-lib=static=fsst");

    println!(
        "cargo:rustc-link-search=native={}",
        onpair_build.join("lib").display()
    );
    println!("cargo:rustc-link-lib=static=onpair");
}
