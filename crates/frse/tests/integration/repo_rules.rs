//! Repository rules that the compiler and clippy cannot see, checked over source text.
//!
//! Each test replaces a sentence that used to live in `AGENTS.md` or `docs/ARCHITECTURE.md`.
//! The scans are line-based and skip `//` comment lines; they are a fence, not a parser.

use std::fs;
use std::path::{Path, PathBuf};

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// Every `.rs` file under `dir`, recursively.
fn rust_files(dir: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(dir) = stack.pop() {
        for entry in fs::read_dir(&dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                stack.push(path);
            } else if path.extension().is_some_and(|ext| ext == "rs") {
                out.push(path);
            }
        }
    }
    out
}

/// `(path, line_number, line)` for every non-comment line of every `.rs` file under `dir`.
fn code_lines(dir: &Path) -> Vec<(PathBuf, usize, String)> {
    let mut out = Vec::new();
    for path in rust_files(dir) {
        for (idx, line) in fs::read_to_string(&path).unwrap().lines().enumerate() {
            if !line.trim_start().starts_with("//") {
                out.push((path.clone(), idx + 1, line.to_owned()));
            }
        }
    }
    out
}

fn assert_no_matches(dir: &Path, forbidden: &[&str], why: &str) {
    let hits: Vec<String> = code_lines(dir)
        .into_iter()
        .filter(|(_, _, line)| forbidden.iter().any(|pat| line.contains(pat)))
        .map(|(path, line_no, line)| format!("{}:{line_no}: {}", path.display(), line.trim()))
        .collect();
    assert!(hits.is_empty(), "{why}:\n{}", hits.join("\n"));
}

fn library_src_dirs() -> [PathBuf; 2] {
    let root = workspace_root();
    [
        root.join("crates/frse/src"),
        root.join("crates/frse-arrow/src"),
    ]
}

/// `unsafe_code = "deny"` already rejects `asm!` and `extern` blocks; this also rejects the
/// safe `#[target_feature]` intrinsics, which would bypass `fearless_simd` portability.
#[test]
fn library_code_uses_no_arch_intrinsics_asm_or_ffi() {
    for dir in library_src_dirs() {
        assert_no_matches(
            &dir,
            &[
                "core::arch",
                "std::arch",
                "asm!",
                "extern \"",
                "target_feature",
            ],
            "SIMD goes through fearless_simd; C/C++ FFI lives only in benches/ffi",
        );
    }
}

/// `src/` tiers depend downward only: `block` -> `codecs` -> `util`, all sharing `config` and
/// `errors`; `config` depends only on `errors`, and `errors` on nothing.
#[test]
fn src_tiers_depend_only_downward() {
    let src = workspace_root().join("crates/frse/src");
    let upward = "tier imports a higher tier";
    assert_no_matches(
        &src.join("util"),
        &["crate::codecs", "crate::block"],
        upward,
    );
    assert_no_matches(&src.join("codecs"), &["crate::block"], upward);
    for (file, allowed) in [
        ("config.rs", &["crate::errors"][..]),
        ("errors.rs", &[][..]),
    ] {
        let text = fs::read_to_string(src.join(file)).unwrap();
        for line in text
            .lines()
            .filter(|line| !line.trim_start().starts_with("//"))
        {
            let imports_crate = line.contains("crate::") || line.contains("super::");
            assert!(
                !imports_crate || allowed.iter().any(|ok| line.contains(ok)),
                "{file} may depend only on {allowed:?}: {line}"
            );
        }
    }
}

/// Library errors are typed enums with hand-written impls: no boxed trait objects, no
/// `anyhow`/`thiserror` (enforced by the dependency allowlist below).
#[test]
fn library_errors_are_typed() {
    for dir in library_src_dirs() {
        assert_no_matches(
            &dir,
            &["Box<dyn"],
            "use a typed error enum or a static generic",
        );
    }
}

/// The `[dependencies]` table of `manifest` (keys only).
fn runtime_dependencies(manifest: &Path) -> Vec<String> {
    let text = fs::read_to_string(manifest).unwrap();
    text.lines()
        .skip_while(|line| line.trim() != "[dependencies]")
        .skip(1)
        .take_while(|line| !line.starts_with('['))
        .filter_map(|line| line.split_once('=').map(|(key, _)| key.trim().to_owned()))
        .collect()
}

/// Adding a runtime dependency needs sign-off: update this list in the same change.
#[test]
fn runtime_dependencies_are_allowlisted() {
    let root = workspace_root();
    assert_eq!(
        runtime_dependencies(&root.join("crates/frse/Cargo.toml")),
        ["fearless_simd"]
    );
    assert_eq!(
        runtime_dependencies(&root.join("crates/frse-arrow/Cargo.toml")),
        ["arrow-array", "arrow-buffer", "frse"]
    );
}

/// Each `.rs` directly in `tests/` is its own test binary; group them under
/// `tests/<name>/main.rs` and keep Cargo's test discovery on.
#[test]
fn integration_tests_are_grouped() {
    let root = workspace_root();
    let manifests = [
        "Cargo.toml",
        "crates/frse",
        "crates/frse-arrow",
        "crates/frse/benches/ffi",
        "fuzz",
    ]
    .map(|dir| {
        if dir.ends_with(".toml") {
            root.join(dir)
        } else {
            root.join(dir).join("Cargo.toml")
        }
    });
    for manifest in manifests {
        let text = fs::read_to_string(&manifest).unwrap();
        assert!(
            !text.contains("autotests = false"),
            "{}: autotests disabled",
            manifest.display()
        );
        let tests_dir = manifest.parent().unwrap().join("tests");
        let Ok(entries) = fs::read_dir(&tests_dir) else {
            continue;
        };
        for entry in entries {
            let path = entry.unwrap().path();
            assert!(
                path.is_dir() || path.extension().is_none_or(|ext| ext != "rs"),
                "{}: move into tests/<name>/ as a module of its main.rs",
                path.display()
            );
        }
    }
}

/// Internal semantics change in place: no parallel `*_unchecked` / `*_trusted` variants beyond
/// the public `FrseBlockRef::from_bytes_trusted` entry point.
#[test]
fn no_parallel_unchecked_or_trusted_helpers() {
    let hits: Vec<String> = library_src_dirs()
        .iter()
        .flat_map(|dir| code_lines(dir))
        .filter(|(_, _, line)| {
            line.split("fn ").skip(1).any(|rest| {
                let name: String = rest
                    .chars()
                    .take_while(|ch| ch.is_alphanumeric() || *ch == '_')
                    .collect();
                (name.ends_with("_unchecked") || name.ends_with("_trusted"))
                    && name != "from_bytes_trusted"
            })
        })
        .map(|(path, line_no, line)| format!("{}:{line_no}: {}", path.display(), line.trim()))
        .collect();
    assert!(
        hits.is_empty(),
        "change the existing function and migrate callers:\n{}",
        hits.join("\n")
    );
}
