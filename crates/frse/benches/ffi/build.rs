use std::path::PathBuf;

fn main() {
    let Ok(manifest) = std::env::var("CARGO_MANIFEST_DIR") else {
        panic!("CARGO_MANIFEST_DIR not set");
    };
    let manifest_dir = PathBuf::from(manifest);
    // crates/frse/benches/ffi -> workspace root
    let Some(root) = manifest_dir.ancestors().nth(4) else {
        panic!("workspace root not found");
    };
    let vendor = root.join(".bench_vendor");

    // `.bench_vendor/` holds the prebuilt upstream C++ libraries and is not committed. Without it
    // (e.g. CI) skip the shims: checks and tests still build, and only linking the `frse`
    // bench or this crate's own tests fails, with undefined `off_*` symbols.
    println!("cargo:rerun-if-changed={}", vendor.display());
    if !vendor.is_dir() {
        return;
    }

    let optfsst_dir = vendor.join("optfsst");
    let optfsst_build = vendor.join("build_optfsst");
    let onpair_dir = vendor.join("onpair_cpp");
    let onpair_build = vendor.join("build_onpair");
    let boost_include_dir = onpair_build.join("_deps/boost-src/libs");

    println!("cargo:rerun-if-changed=cpp/shim_fsst8.cpp");
    println!("cargo:rerun-if-changed=cpp/shim_fsst12.cpp");
    println!("cargo:rerun-if-changed=cpp/shim_onpair.cpp");

    // 1. FSST-8 + OptFSST-8 shim (links prebuilt optfsst/libfsst.a)
    cc::Build::new()
        .cpp(true)
        .std("c++20")
        .opt_level(3)
        .flag("-march=native")
        .flag("-DNDEBUG")
        .flag("-Wno-c++11-narrowing")
        .include(&optfsst_dir)
        .file("cpp/shim_fsst8.cpp")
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
        .file("cpp/shim_fsst12.cpp")
        .compile("off_fsst12_shim");

    // 3. OnPair C++ shim (links prebuilt build_onpair/lib/libonpair.a)
    let mut onpair_cc_build = cc::Build::new();
    onpair_cc_build
        .cpp(true)
        .std("c++20")
        .opt_level(3)
        .flag("-march=native")
        .flag("-DNDEBUG")
        .flag("-Wno-old-style-cast")
        .include(onpair_dir.join("include"));

    // Add all Boost header subdirectories fetched by OnPair's CMake
    if let Ok(entries) = std::fs::read_dir(&boost_include_dir) {
        for entry in entries.flatten() {
            let include_dir = entry.path().join("include");
            if include_dir.is_dir() {
                onpair_cc_build.include(include_dir);
            }
        }
    }
    onpair_cc_build
        .file("cpp/shim_onpair.cpp")
        .compile("off_onpair_shim");

    println!("cargo:rustc-link-search=native={}", optfsst_build.display());
    println!("cargo:rustc-link-lib=static=fsst");

    println!(
        "cargo:rustc-link-search=native={}",
        onpair_build.join("lib").display()
    );
    println!("cargo:rustc-link-lib=static=onpair");
}
