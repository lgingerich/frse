//! Goal: keep library and test sources within 100 columns. Method: scan every `.rs` file under
//! `frse/src`, `frse/tests`, and `frse-arrow/src` and report each line longer than 100 characters.
//! rustfmt enforces the width on code it can format but never wraps comments or string literals
//! on stable, so this check covers what it leaves.

use std::fs;
use std::path::{Path, PathBuf};

const COLUMNS_MAX: usize = 100;

/// Every `.rs` file under `dir`, recursively.
fn rust_files(dir: &Path, files: &mut Vec<PathBuf>) {
    for entry in fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            rust_files(&path, files);
        } else if path.extension().is_some_and(|extension| extension == "rs") {
            files.push(path);
        } else {
            // Not Rust source.
        }
    }
}

/// Scan every `.rs` source file under the tracked crate roots and reject any line exceeding
/// `COLUMNS_MAX` (100) characters.
#[test]
fn source_lines_fit_100_columns() {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let roots = [
        manifest_dir.join("src"),
        manifest_dir.join("tests"),
        manifest_dir.join("benches/frse"),
        manifest_dir.join("benches/ffi/src"),
        manifest_dir.join("../frse-arrow/src"),
        manifest_dir.join("../../fuzz/fuzz_targets"),
    ];
    let mut files = Vec::new();
    for root in &roots {
        rust_files(root, &mut files);
    }
    assert!(!files.is_empty(), "the scanned roots hold Rust sources");
    let mut long_lines = Vec::new();
    for file in &files {
        let text = fs::read_to_string(file).unwrap();
        for (index, line) in text.lines().enumerate() {
            let columns = line.chars().count();
            if columns > COLUMNS_MAX {
                long_lines.push(format!(
                    "{}:{}: {columns} columns",
                    file.display(),
                    index + 1
                ));
            }
        }
    }
    assert!(
        long_lines.is_empty(),
        "lines over {COLUMNS_MAX} columns (wrap comments and strings by hand):\n{}",
        long_lines.join("\n")
    );
}
