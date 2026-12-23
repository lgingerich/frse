//! Mechanical architecture enforcement (`cargo xtask arch-check`).
//!
//! Enforces three deterministic invariants across `crates/frse/src/` and `crates/frse-arrow/src/`:
//! 1. **Acyclic Module Layering DAG**: verifies zero module-level cycles and strict one-way layer
//!    rules across crate tiers, inter-codec isolation, intra-`page/` layers, `page/encode/`,
//!    `page/decode/` siblings, and `frse-arrow`.
//! 2. **TigerStyle Hygiene**: flags any `#[allow(...)]` or `#[expect(...)]` missing `reason = ...`
//!    and any `unsafe` block/item outside the explicit allowlist (`crates/frse-arrow/src/decode.rs`).
//! 3. **File-Size Guardrail**: enforces a 1,000 non-test LOC ceiling for new files and caps
//!    existing large hot-path files so they cannot silently grow into god files.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use crate::{rel_path, root};

/// Default maximum non-test LOC for any production source file.
const DEFAULT_MAX_PROD_LOC: usize = 1_000;

/// Explicit non-test LOC ceilings for existing hot-path / orchestration files (rounded up with a
/// small buffer so bug fixes do not churn the table, while preventing unbounded growth).
const LARGE_FILE_ALLOWLIST: &[(&str, usize)] = &[
    ("crates/frse/src/codecs/mini_block.rs", 2_650),
    ("crates/frse/src/codecs/radix/encode.rs", 2_050),
    ("crates/frse/src/codecs/radix/query.rs", 1_450),
    ("crates/frse/src/codecs/row_lz.rs", 1_150),
    ("crates/frse/src/codecs/symbol/decode.rs", 2_550),
    ("crates/frse/src/codecs/symbol/mod.rs", 1_150),
    ("crates/frse/src/codecs/symbol/query/mod.rs", 1_950),
    ("crates/frse/src/codecs/symbol/query/nfa.rs", 1_450),
    ("crates/frse/src/codecs/symbol/train/mod.rs", 1_400),
    ("crates/frse/src/page/decode/framed.rs", 1_750),
    ("crates/frse/src/page/decode/mod.rs", 1_700),
    ("crates/frse/src/page/decode/pinned.rs", 1_350),
    ("crates/frse/src/page/decode/views.rs", 1_850),
    ("crates/frse/src/page/encode/estimate.rs", 1_450),
    ("crates/frse/src/page/encode/inspect.rs", 1_250),
    ("crates/frse/src/page/encode/mod.rs", 2_050),
    ("crates/frse/src/page/encode/plan.rs", 1_300),
    ("crates/frse/src/page/encode/residual.rs", 1_450),
    ("crates/frse/src/page/filter/contains.rs", 1_350),
    ("crates/frse/src/page/filter/delta16.rs", 1_250),
    ("crates/frse/src/page/filter/eq_in.rs", 1_600),
    ("crates/frse/src/page/filter/fallback.rs", 1_900),
    ("crates/frse/src/page/filter/radix/contains.rs", 1_050),
    ("crates/frse/src/page/filter/scan.rs", 1_350),
    ("crates/frse/src/page/layout.rs", 1_650),
    ("crates/frse/src/page/pattern.rs", 2_050),
    ("crates/frse/src/page/prune.rs", 1_100),
    ("crates/frse/src/page/repr.rs", 2_850),
    ("crates/frse/src/util/bytes.rs", 1_700),
    ("crates/frse/src/util/wire.rs", 1_600),
    ("crates/frse-arrow/src/decode.rs", 2_050),
];

/// Files explicitly permitted to contain audited `unsafe` blocks, with max occurrence count.
const UNSAFE_ALLOWLIST: &[(&str, usize)] = &[("crates/frse-arrow/src/decode.rs", 2)];

#[derive(Debug, Clone)]
struct ImportEdge {
    file: String,
    line: usize,
    from_mod: Vec<String>,
    to_mod: Vec<String>,
}

#[derive(Debug)]
struct ScannedFile {
    rel_path: String,
    mod_path: Vec<String>,
    prod_lines: usize,
    edges: Vec<ImportEdge>,
    violations: Vec<String>,
}

/// Run all mechanical architecture checks across `crates/frse` and `crates/frse-arrow`.
pub(crate) fn arch_check() -> Result<(), String> {
    let repo = root();
    let frse_files = scan_crate(&repo, "crates/frse/src")?;
    let arrow_files = scan_crate(&repo, "crates/frse-arrow/src")?;

    let mut violations = Vec::new();
    for file in frse_files.iter().chain(arrow_files.iter()) {
        violations.extend(file.violations.iter().cloned());
        check_file_size(file, &mut violations);
    }

    check_frse_dag(&frse_files, &mut violations);
    check_arrow_dag(&arrow_files, &mut violations);

    if violations.is_empty() {
        println!(
            "arch-check: ok ({} frse files, {} frse-arrow files verified)",
            frse_files.len(),
            arrow_files.len()
        );
        return Ok(());
    }

    for v in &violations {
        eprintln!("  [arch] {v}");
    }
    Err(format!(
        "arch-check failed with {} violation(s)",
        violations.len()
    ))
}

fn scan_crate(repo: &Path, src_rel: &str) -> Result<Vec<ScannedFile>, String> {
    let src_dir = repo.join(src_rel);
    let mut paths = Vec::new();
    collect_rs_files(&src_dir, &mut paths)?;
    paths.sort();

    let mut out = Vec::with_capacity(paths.len());
    for path in paths {
        if path.file_name().and_then(|n| n.to_str()) == Some("tests.rs") {
            continue;
        }
        let rel = rel_path(&path);
        let mod_path = file_to_mod_path(&src_dir, &path);
        let source = fs::read_to_string(&path).map_err(|e| format!("{rel}: {e}"))?;
        out.push(scan_source(&rel, &mod_path, &source));
    }
    Ok(out)
}

fn collect_rs_files(dir: &Path, out: &mut Vec<PathBuf>) -> Result<(), String> {
    let entries = fs::read_dir(dir).map_err(|e| format!("{}: {e}", rel_path(dir)))?;
    for entry in entries {
        let entry = entry.map_err(|e| format!("{}: {e}", rel_path(dir)))?;
        let path = entry.path();
        if path.is_dir() {
            collect_rs_files(&path, out)?;
        } else if path.extension().and_then(|e| e.to_str()) == Some("rs") {
            out.push(path);
        }
    }
    Ok(())
}

fn file_to_mod_path(src_dir: &Path, file: &Path) -> Vec<String> {
    let rel = file.strip_prefix(src_dir).unwrap_or(file);
    let mut parts: Vec<String> = rel
        .components()
        .filter_map(|c| c.as_os_str().to_str().map(str::to_owned))
        .collect();
    if let Some(last) = parts.last_mut()
        && let Some(stem) = last.strip_suffix(".rs")
    {
        *last = stem.to_owned();
    }
    if parts.last().map(String::as_str) == Some("mod") && parts.len() > 1 {
        parts.pop();
    }
    parts
}

fn check_file_size(file: &ScannedFile, violations: &mut Vec<String>) {
    let limit = LARGE_FILE_ALLOWLIST
        .iter()
        .find(|&&(p, _)| p == file.rel_path)
        .map_or(DEFAULT_MAX_PROD_LOC, |&(_, cap)| cap);
    if file.prod_lines > limit {
        violations.push(format!(
            "{}: non-test LOC {} exceeds guardrail {} (split module or justify allowlist bump)",
            file.rel_path, file.prod_lines, limit
        ));
    }
}

/// Strip comments, string literals, and `#[cfg(test)]` blocks while extracting production `use`
/// statements, unreasoned `#[allow]`/`#[expect]` attributes, and `unsafe` occurrences.
fn scan_source(rel: &str, mod_path: &[String], source: &str) -> ScannedFile {
    let stripped = strip_comments_and_strings(source);
    let prod_lines_vec = extract_prod_lines(&stripped);
    let prod_lines = prod_lines_vec.len();

    let mut violations = Vec::new();
    check_attributes_and_unsafe(rel, &prod_lines_vec, &mut violations);
    let edges = extract_use_edges(rel, mod_path, &prod_lines_vec);

    ScannedFile {
        rel_path: rel.to_owned(),
        mod_path: mod_path.to_vec(),
        prod_lines,
        edges,
        violations,
    }
}

/// Replace comments and string literal contents with spaces while preserving line numbers.
fn strip_comments_and_strings(source: &str) -> String {
    let bytes = source.as_bytes();
    let mut out = String::with_capacity(source.len());
    let mut i = 0usize;
    let mut block_depth = 0usize;

    while i < bytes.len() {
        let b = bytes[i];
        if block_depth > 0 {
            if b == b'/' && bytes.get(i + 1) == Some(&b'*') {
                block_depth += 1;
                out.push_str("  ");
                i += 2;
            } else if b == b'*' && bytes.get(i + 1) == Some(&b'/') {
                block_depth -= 1;
                out.push_str("  ");
                i += 2;
            } else {
                out.push(if b == b'\n' { '\n' } else { ' ' });
                i += 1;
            }
            continue;
        }
        if b == b'/' && bytes.get(i + 1) == Some(&b'/') {
            while i < bytes.len() && bytes[i] != b'\n' {
                out.push(' ');
                i += 1;
            }
            continue;
        }
        if b == b'/' && bytes.get(i + 1) == Some(&b'*') {
            block_depth = 1;
            out.push_str("  ");
            i += 2;
            continue;
        }
        if b == b'"' {
            i = skip_quoted(bytes, i, &mut out);
            continue;
        }
        if b == b'\'' {
            i = skip_char_or_lifetime(bytes, i, &mut out);
            continue;
        }
        let ch = source[i..].chars().next().unwrap_or(' ');
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn skip_quoted(bytes: &[u8], start: usize, out: &mut String) -> usize {
    out.push('"');
    let mut i = start + 1;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'\\' && i + 1 < bytes.len() {
            out.push_str("  ");
            i += 2;
            continue;
        }
        if b == b'"' {
            out.push('"');
            return i + 1;
        }
        out.push(if b == b'\n' { '\n' } else { ' ' });
        i += 1;
    }
    i
}

fn skip_char_or_lifetime(bytes: &[u8], start: usize, out: &mut String) -> usize {
    // Distinguish character literals `'a'` / `'\n'` from lifetimes `'a`.
    if bytes.get(start + 1) == Some(&b'\\') {
        let mut i = start + 2;
        while i < bytes.len() && bytes[i] != b'\'' && bytes[i] != b'\n' {
            i += 1;
        }
        if bytes.get(i) == Some(&b'\'') {
            for _ in start..=i {
                out.push(' ');
            }
            return i + 1;
        }
    } else if bytes.get(start + 2) == Some(&b'\'') && bytes.get(start + 1) != Some(&b'\n') {
        out.push_str("   ");
        return start + 3;
    }
    out.push('\'');
    start + 1
}

/// Filter out `#[cfg(test)]` / `#[cfg(all(test, ...))]` items (and `#[cfg(kani)]` harnesses),
/// returning `(1-based line number, trimmed line text)` for production code lines.
fn extract_prod_lines(stripped: &str) -> Vec<(usize, String)> {
    let mut out = Vec::new();
    let mut pending_test_attr = false;
    let mut skip_brace_depth: usize = 0;
    let mut in_test_block = false;

    for (idx, raw_line) in stripped.lines().enumerate() {
        let line_no = idx + 1;
        let trimmed = raw_line.trim();
        let opens = raw_line.bytes().filter(|&b| b == b'{').count();
        let closes = raw_line.bytes().filter(|&b| b == b'}').count();

        if in_test_block {
            skip_brace_depth = skip_brace_depth.saturating_add(opens);
            if closes >= skip_brace_depth {
                in_test_block = false;
                skip_brace_depth = 0;
            } else {
                skip_brace_depth -= closes;
            }
            continue;
        }
        if is_test_cfg_attr(trimmed) {
            pending_test_attr = true;
            continue;
        }
        if pending_test_attr {
            if trimmed.is_empty() || trimmed.starts_with("#[") {
                continue;
            }
            pending_test_attr = false;
            if opens > closes {
                in_test_block = true;
                skip_brace_depth = opens - closes;
                continue;
            }
            if trimmed.ends_with(';') || (opens > 0 && opens == closes) {
                continue;
            }
        }
        out.push((line_no, raw_line.to_owned()));
    }
    out
}

fn is_test_cfg_attr(trimmed: &str) -> bool {
    let compact: String = trimmed.chars().filter(|c| !c.is_whitespace()).collect();
    compact == "#[cfg(test)]"
        || compact == "#[cfg(kani)]"
        || (compact.starts_with("#[cfg(all(") && compact.contains("test"))
}

fn check_attributes_and_unsafe(
    rel: &str,
    prod_lines: &[(usize, String)],
    violations: &mut Vec<String>,
) {
    let allowed_unsafe = UNSAFE_ALLOWLIST
        .iter()
        .find(|&&(p, _)| p == rel)
        .map_or(0, |&(_, count)| count);
    let mut unsafe_lines = Vec::new();

    // Join lines to inspect multi-line `#[allow(...)]` / `#[expect(...)]` attributes.
    let mut i = 0usize;
    while i < prod_lines.len() {
        let (line_no, ref line) = prod_lines[i];
        let trimmed = line.trim();
        if trimmed.starts_with("#[allow(")
            || trimmed.starts_with("#![allow(")
            || trimmed.starts_with("#[expect(")
            || trimmed.starts_with("#![expect(")
        {
            let mut attr = trimmed.to_owned();
            let mut j = i;
            while !attr.contains(']') && j + 1 < prod_lines.len() {
                j += 1;
                attr.push(' ');
                attr.push_str(prod_lines[j].1.trim());
            }
            if !attr.contains("reason") {
                violations.push(format!(
                    "{rel}:{line_no}: lint suppression missing `reason = \"...\"`"
                ));
            }
            i = j + 1;
            continue;
        }
        if has_unsafe_keyword(trimmed) {
            unsafe_lines.push(line_no);
        }
        i += 1;
    }

    if unsafe_lines.len() > allowed_unsafe {
        let first = unsafe_lines[0];
        violations.push(format!(
            "{rel}:{first}: found {} `unsafe` occurrence(s), allowlist permits {allowed_unsafe}",
            unsafe_lines.len()
        ));
    }
}

fn has_unsafe_keyword(trimmed: &str) -> bool {
    // Ignore attributes like `#[expect(unsafe_code, ...)]` and `unsafe_op_in_unsafe_fn`.
    if trimmed.starts_with('#') {
        return false;
    }
    let bytes = trimmed.as_bytes();
    let needle = b"unsafe";
    let mut pos = 0usize;
    while let Some(rel) = trimmed[pos..].find("unsafe") {
        let start = pos + rel;
        let end = start + needle.len();
        let left_ok = start == 0 || !is_ident_byte(bytes[start - 1]);
        let right_ok = end == bytes.len() || !is_ident_byte(bytes[end]);
        if left_ok && right_ok {
            return true;
        }
        pos = end;
    }
    false
}

fn is_ident_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn extract_use_edges(
    rel: &str,
    mod_path: &[String],
    prod_lines: &[(usize, String)],
) -> Vec<ImportEdge> {
    let mut edges = Vec::new();
    let mut i = 0usize;
    while i < prod_lines.len() {
        let (line_no, ref line) = prod_lines[i];
        let trimmed = line.trim();
        let Some(rest) = strip_use_prefix(trimmed) else {
            i += 1;
            continue;
        };
        let mut stmt = rest.to_owned();
        let mut j = i;
        while !stmt.contains(';') && j + 1 < prod_lines.len() {
            j += 1;
            stmt.push(' ');
            stmt.push_str(prod_lines[j].1.trim());
        }
        if let Some(semi) = stmt.find(';') {
            stmt.truncate(semi);
        }
        for full_path in expand_use_tree(&stmt) {
            if let Some(target_mod) = resolve_target_module(mod_path, &full_path) {
                edges.push(ImportEdge {
                    file: rel.to_owned(),
                    line: line_no,
                    from_mod: mod_path.to_vec(),
                    to_mod: target_mod,
                });
            }
        }
        i = j + 1;
    }
    edges
}

fn strip_use_prefix(trimmed: &str) -> Option<&str> {
    let rest = trimmed
        .strip_prefix("pub(crate) use ")
        .or_else(|| trimmed.strip_prefix("pub(super) use "))
        .or_else(|| trimmed.strip_prefix("pub use "))
        .or_else(|| trimmed.strip_prefix("use "))?
        .trim_start();
    if rest.starts_with("crate::") || rest.starts_with("super::") {
        Some(rest)
    } else {
        None
    }
}

/// Expand a Rust `use` tree like `crate::page::{layout::Anchor, repr}` into flat paths.
fn expand_use_tree(tree: &str) -> Vec<String> {
    let s = tree.trim();
    if s.is_empty() {
        return Vec::new();
    }
    let Some(open) = s.find('{') else {
        let cleaned = s.split(" as ").next().unwrap_or(s).trim();
        return vec![cleaned.to_owned()];
    };
    let Some(close) = s.rfind('}') else {
        return Vec::new();
    };
    let prefix = s[..open].trim();
    let inner = &s[open + 1..close];
    let mut out = Vec::new();
    for item in split_top_level_commas(inner) {
        let item = item.trim();
        if item.is_empty() {
            continue;
        }
        for sub in expand_use_tree(item) {
            if sub == "self" {
                out.push(prefix.trim_end_matches("::").to_owned());
            } else {
                out.push(format!("{prefix}{sub}"));
            }
        }
    }
    out
}

fn split_top_level_commas(s: &str) -> Vec<&str> {
    let mut parts = Vec::new();
    let mut depth = 0usize;
    let mut start = 0usize;
    for (idx, b) in s.bytes().enumerate() {
        match b {
            b'{' => depth += 1,
            b'}' => depth = depth.saturating_sub(1),
            b',' if depth == 0 => {
                parts.push(&s[start..idx]);
                start = idx + 1;
            }
            _ => {}
        }
    }
    if start <= s.len() {
        parts.push(&s[start..]);
    }
    parts
}

fn resolve_target_module(from_mod: &[String], full_path: &str) -> Option<Vec<String>> {
    let segs: Vec<&str> = full_path
        .split("::")
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();
    if segs.is_empty() {
        return None;
    }
    let mut resolved: Vec<String> = match segs[0] {
        "crate" => Vec::new(),
        "super" => {
            // `mod.rs` files have `from_mod` equal to their directory module; leaf `.rs` files
            // have `from_mod` ending in their file stem, so `super::` pops one segment.
            let mut base = from_mod.to_vec();
            if !base.is_empty() {
                base.pop();
            }
            base
        }
        _ => return None,
    };
    let mut idx = 1usize;
    while idx < segs.len() && segs[idx] == "super" {
        resolved.pop();
        idx += 1;
    }
    for &seg in &segs[idx..] {
        if seg == "*"
            || seg == "self"
            || seg.starts_with(|c: char| c.is_ascii_uppercase())
            || seg
                .chars()
                .all(|c| c.is_ascii_uppercase() || c == '_' || c.is_ascii_digit())
        {
            break;
        }
        resolved.push(seg.to_owned());
    }
    (!resolved.is_empty()).then_some(resolved)
}

fn check_frse_dag(files: &[ScannedFile], violations: &mut Vec<String>) {
    let mut tier_graph: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut util_graph: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut page_graph: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut encode_graph: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut decode_graph: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();

    for file in files {
        let from_tier = file.mod_path.first().map(String::as_str).unwrap_or("");
        for edge in &file.edges {
            let to_tier = edge.to_mod.first().map(String::as_str).unwrap_or("");
            if from_tier != to_tier && from_tier != "lib" && !to_tier.is_empty() {
                check_frse_tier_edge(edge, from_tier, to_tier, violations);
                tier_graph
                    .entry(from_tier.to_owned())
                    .or_default()
                    .insert(to_tier.to_owned());
            }
            record_sub_edges(
                edge,
                &mut util_graph,
                &mut page_graph,
                &mut encode_graph,
                &mut decode_graph,
                violations,
            );
        }
    }

    check_cycles("frse tiers", &tier_graph, violations);
    check_cycles("frse::util", &util_graph, violations);
    check_cycles("frse::page", &page_graph, violations);
    check_cycles("frse::page::encode", &encode_graph, violations);
    check_cycles("frse::page::decode", &decode_graph, violations);
}

fn check_frse_tier_edge(
    edge: &ImportEdge,
    from_tier: &str,
    to_tier: &str,
    violations: &mut Vec<String>,
) {
    let allowed: &[&str] = match from_tier {
        "errors" => &[],
        "config" => &["errors"],
        "util" => &["errors", "config"],
        "codecs" => &["errors", "config", "util"],
        "page" => &["errors", "config", "util", "codecs"],
        _ => return,
    };
    if !allowed.contains(&to_tier) {
        violations.push(format!(
            "{}:{}: tier layer violation: `{from_tier}` cannot depend on `{to_tier}` (allowed: {:?})",
            edge.file, edge.line, allowed
        ));
    }
}

fn record_sub_edges(
    edge: &ImportEdge,
    util_graph: &mut BTreeMap<String, BTreeSet<String>>,
    page_graph: &mut BTreeMap<String, BTreeSet<String>>,
    encode_graph: &mut BTreeMap<String, BTreeSet<String>>,
    decode_graph: &mut BTreeMap<String, BTreeSet<String>>,
    violations: &mut Vec<String>,
) {
    let from = &edge.from_mod;
    let to = &edge.to_mod;
    let tier = from.first().map(String::as_str).unwrap_or("");
    if to.first().map(String::as_str) != Some(tier) {
        return;
    }

    match tier {
        "util" => {
            if let (Some(f), Some(t)) = (from.get(1), to.get(1))
                && f != t
                && is_known_util_mod(t)
            {
                util_graph.entry(f.clone()).or_default().insert(t.clone());
            }
        }
        "codecs" => check_codecs_isolation(edge, violations),
        "page" => check_page_layers(edge, page_graph, encode_graph, decode_graph, violations),
        _ => {}
    }
}

fn is_known_util_mod(name: &str) -> bool {
    matches!(
        name,
        "bitmap" | "bytes" | "indexed_packed" | "input" | "sample" | "slop" | "tok_index" | "wire"
    )
}

fn check_codecs_isolation(edge: &ImportEdge, violations: &mut Vec<String>) {
    let (Some(f), Some(t)) = (edge.from_mod.get(1), edge.to_mod.get(1)) else {
        return;
    };
    let codecs = ["mini_block", "radix", "row_lz", "symbol"];
    if f != t && codecs.contains(&f.as_str()) && codecs.contains(&t.as_str()) {
        violations.push(format!(
            "{}:{}: inter-codec coupling forbidden: `codecs::{f}` cannot import `codecs::{t}`",
            edge.file, edge.line
        ));
    }
    if f == "radix"
        && t == "radix"
        && let (Some(rf), Some(rt)) = (edge.from_mod.get(2), edge.to_mod.get(2))
        && rf != rt
        && matches!(rf.as_str(), "decode" | "encode" | "query")
        && matches!(rt.as_str(), "decode" | "encode" | "query")
    {
        violations.push(format!(
            "{}:{}: `codecs::radix::{rf}` cannot import sibling `codecs::radix::{rt}`",
            edge.file, edge.line
        ));
    }
}

fn check_page_layers(
    edge: &ImportEdge,
    page_graph: &mut BTreeMap<String, BTreeSet<String>>,
    encode_graph: &mut BTreeMap<String, BTreeSet<String>>,
    decode_graph: &mut BTreeMap<String, BTreeSet<String>>,
    violations: &mut Vec<String>,
) {
    let (Some(f), Some(t)) = (edge.from_mod.get(1), edge.to_mod.get(1)) else {
        return;
    };
    let page_mods = [
        "layout", "pattern", "repr", "encode", "decode", "rows", "prune", "validate", "filter",
    ];
    if f != t && page_mods.contains(&f.as_str()) && page_mods.contains(&t.as_str()) {
        let allowed: &[&str] = match f.as_str() {
            "layout" | "pattern" => &[],
            "repr" => &["layout"],
            "encode" | "decode" => &["layout", "repr"],
            "rows" | "prune" | "validate" => &["layout", "pattern", "repr", "decode"],
            "filter" => &["layout", "pattern", "repr", "decode", "prune"],
            _ => &[],
        };
        if !allowed.contains(&t.as_str()) {
            violations.push(format!(
                "{}:{}: page layer violation: `page::{f}` cannot depend on `page::{t}` (allowed: {:?})",
                edge.file, edge.line, allowed
            ));
        }
        page_graph.entry(f.clone()).or_default().insert(t.clone());
    }
    if f == "encode" && t == "encode" {
        check_encode_dag(edge, encode_graph, violations);
    } else if f == "decode" && t == "decode" {
        check_decode_dag(edge, decode_graph, violations);
    }
}

fn check_encode_dag(
    edge: &ImportEdge,
    encode_graph: &mut BTreeMap<String, BTreeSet<String>>,
    violations: &mut Vec<String>,
) {
    let from_sub = edge.from_mod.get(2).map_or("mod", String::as_str);
    let known = [
        "wire_cost",
        "scratch",
        "inspect",
        "residual",
        "plan",
        "estimate",
    ];
    let to_sub = match edge.to_mod.get(2).map(String::as_str) {
        Some(s) if known.contains(&s) => s,
        _ => "mod",
    };
    if from_sub == to_sub {
        return;
    }
    let allowed: &[&str] = match from_sub {
        "wire_cost" | "scratch" => &[],
        "inspect" => &["wire_cost"],
        "residual" => &["wire_cost", "scratch"],
        "plan" => &["wire_cost", "inspect", "residual"],
        "estimate" => &["wire_cost", "scratch", "inspect", "residual", "plan"],
        "mod" => &[
            "wire_cost",
            "scratch",
            "inspect",
            "residual",
            "plan",
            "estimate",
        ],
        _ => return,
    };
    if !allowed.contains(&to_sub) {
        violations.push(format!(
            "{}:{}: encode DAG violation: `page::encode::{from_sub}` cannot depend on `{to_sub}`",
            edge.file, edge.line
        ));
    }
    encode_graph
        .entry(from_sub.to_owned())
        .or_default()
        .insert(to_sub.to_owned());
}

fn check_decode_dag(
    edge: &ImportEdge,
    decode_graph: &mut BTreeMap<String, BTreeSet<String>>,
    violations: &mut Vec<String>,
) {
    let (Some(f), Some(t)) = (edge.from_mod.get(2), edge.to_mod.get(2)) else {
        return;
    };
    let siblings = [
        "framed",
        "whole_dict",
        "single_row",
        "gather",
        "views",
        "pinned",
    ];
    if f == t || !siblings.contains(&f.as_str()) || !siblings.contains(&t.as_str()) {
        return;
    }
    let allowed: &[&str] = match f.as_str() {
        "framed" | "whole_dict" | "single_row" => &[],
        "gather" => &["single_row"],
        "views" => &["framed", "whole_dict", "single_row", "gather"],
        "pinned" => &["framed", "whole_dict", "single_row", "gather", "views"],
        _ => return,
    };
    if !allowed.contains(&t.as_str()) {
        violations.push(format!(
            "{}:{}: decode DAG violation: `page::decode::{f}` cannot depend on `{t}`",
            edge.file, edge.line
        ));
    }
    decode_graph.entry(f.clone()).or_default().insert(t.clone());
}

fn check_arrow_dag(files: &[ScannedFile], violations: &mut Vec<String>) {
    let mut graph: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for file in files {
        let from = file.mod_path.first().map(String::as_str).unwrap_or("");
        for edge in &file.edges {
            let to = edge.to_mod.first().map(String::as_str).unwrap_or("");
            if from == to || to.is_empty() {
                continue;
            }
            let allowed: &[&str] = match from {
                "errors" => &[],
                "decode" => &["errors"],
                "lib" => &["errors", "decode"],
                _ => continue,
            };
            if !allowed.contains(&to) {
                violations.push(format!(
                    "{}:{}: frse-arrow layer violation: `{from}` cannot depend on `{to}`",
                    edge.file, edge.line
                ));
            }
            graph
                .entry(from.to_owned())
                .or_default()
                .insert(to.to_owned());
        }
    }
    check_cycles("frse-arrow", &graph, violations);
}

fn check_cycles(
    scope: &str,
    graph: &BTreeMap<String, BTreeSet<String>>,
    violations: &mut Vec<String>,
) {
    // 0 = unvisited, 1 = visiting (on stack), 2 = done.
    let mut state: BTreeMap<&str, u8> = BTreeMap::new();
    let mut stack: Vec<&str> = Vec::new();
    for node in graph.keys() {
        if state.get(node.as_str()).copied().unwrap_or(0) == 0 {
            dfs_cycle(
                scope,
                node.as_str(),
                graph,
                &mut state,
                &mut stack,
                violations,
            );
        }
    }
}

fn dfs_cycle<'a>(
    scope: &str,
    node: &'a str,
    graph: &'a BTreeMap<String, BTreeSet<String>>,
    state: &mut BTreeMap<&'a str, u8>,
    stack: &mut Vec<&'a str>,
    violations: &mut Vec<String>,
) {
    state.insert(node, 1);
    stack.push(node);
    if let Some(neighbors) = graph.get(node) {
        for next in neighbors {
            match state.get(next.as_str()).copied().unwrap_or(0) {
                0 => dfs_cycle(scope, next.as_str(), graph, state, stack, violations),
                1 => {
                    let start = stack.iter().position(|&n| n == next.as_str()).unwrap_or(0);
                    let mut cycle: Vec<&str> = stack[start..].to_vec();
                    cycle.push(next.as_str());
                    violations.push(format!(
                        "module cycle detected in {scope}: {}",
                        cycle.join(" -> ")
                    ));
                }
                _ => {}
            }
        }
    }
    stack.pop();
    state.insert(node, 2);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn expands_nested_use_trees() {
        let paths = expand_use_tree("crate::page::{layout::{AnchorMode, self}, repr::FrsePage}");
        assert_eq!(
            paths,
            vec![
                "crate::page::layout::AnchorMode",
                "crate::page::layout",
                "crate::page::repr::FrsePage",
            ]
        );
    }

    #[test]
    fn skips_cfg_test_modules_and_comments() {
        let src = r#"
use crate::errors::FrseError;
// use crate::page::repr::FrsePage;
#[cfg(test)]
mod tests {
    use crate::page::encode::FrseEncoder;
    fn f() { let _ = unsafe { 1 }; }
}
"#;
        let scanned = scan_source(
            "crates/frse/src/util/bytes.rs",
            &["util".into(), "bytes".into()],
            src,
        );
        assert_eq!(scanned.edges.len(), 1);
        assert_eq!(scanned.edges[0].to_mod, vec!["errors"]);
        assert!(scanned.violations.is_empty());
    }

    #[test]
    fn detects_cycles_and_unreasoned_allows() {
        let mut graph: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
        graph.entry("a".into()).or_default().insert("b".into());
        graph.entry("b".into()).or_default().insert("a".into());
        let mut violations = Vec::new();
        check_cycles("test", &graph, &mut violations);
        assert_eq!(violations.len(), 1);
        assert!(violations[0].contains("a -> b -> a"));

        let scanned = scan_source(
            "crates/frse/src/util/foo.rs",
            &["util".into(), "foo".into()],
            "#[allow(dead_code)]\nfn f() { unsafe { } }\n",
        );
        assert_eq!(scanned.violations.len(), 2);
    }
}
