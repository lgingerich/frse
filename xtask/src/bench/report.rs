//! Benchmark run records, provenance, and comparison tables (`cargo xtask report`).

use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use crate::{rel_path, xtask_dir};

use super::machine::{Conditions, machine};
use super::{BenchTarget, RoundName, Side, criterion_bench_dirs};

const PAIRED_ROUNDS_MIN: usize = 6;

#[derive(clap::Args)]
pub struct ReportArgs {
    /// Saved baseline names to tabulate (e.g. `base after`, or paired `exp`).
    #[arg(value_name = "BASELINE", required = true)]
    pub baselines: Vec<String>,
    /// Print only rows whose verdict is not noise (`~`).
    #[arg(long)]
    pub changed: bool,
    /// Format the comparison table as GitHub-Flavored Markdown.
    #[arg(long)]
    pub markdown: bool,
}

pub struct Record<'a> {
    pub name: &'a str,
    pub bench: BenchTarget,
    pub args: &'a [String],
    pub started: &'a str,
    pub finished: &'a str,
    pub sides: &'a [Side],
    pub quick: bool,
    pub rounds: Option<u32>,
    pub conditions: &'a Conditions,
    pub allow_noisy: bool,
    pub slept: &'a [String],
    pub log: &'a Path,
}

impl Record<'_> {
    pub fn write(&self) -> Result<PathBuf, String> {
        let mut text = String::new();
        let _ = writeln!(text, "name: {}", self.name);
        let _ = writeln!(text, "bench: {}", self.bench);
        let _ = writeln!(text, "command: cargo xtask bench {}", self.args.join(" "));
        let _ = writeln!(text, "started: {}", self.started);
        let _ = writeln!(text, "finished: {}", self.finished);
        for side in self.sides {
            let prefix = if self.sides.len() > 1 {
                format!("{}.", side.label)
            } else {
                String::new()
            };
            let _ = writeln!(text, "{prefix}commit: {}", side.tree.commit);
            let _ = writeln!(text, "{prefix}tree: {}", side.tree.hash);
            let _ = writeln!(text, "{prefix}dirty: {}", side.tree.dirty);
        }
        if let Some(rounds) = self.rounds {
            let _ = writeln!(text, "rounds: {rounds}");
        }
        let _ = writeln!(text, "quick: {}", self.quick);
        let _ = writeln!(text, "machine_id: {}", machine());
        for note in &self.conditions.notes {
            let _ = writeln!(text, "machine: {note}");
        }
        let problems = if self.conditions.problems.is_empty() {
            "none".to_owned()
        } else {
            self.conditions.problems.join("; ")
        };
        let _ = writeln!(text, "problems: {problems}");
        let _ = writeln!(text, "allow_noisy: {}", self.allow_noisy);
        let slept = if self.slept.is_empty() {
            "no".to_owned()
        } else {
            self.slept.join(", ")
        };
        let _ = writeln!(text, "slept: {slept}");
        let _ = writeln!(text, "log: {}", rel_path(self.log));
        let path = xtask_dir("runs")?.join(format!("{}.txt", self.name));
        std::fs::write(&path, text).map_err(|e| format!("{}: {e}", rel_path(&path)))?;
        Ok(path)
    }
}

#[derive(Clone, Copy)]
struct Estimate {
    median: f64,
    lower: f64,
    upper: f64,
    bytes: Option<f64>,
}

fn saved(dir: &Path, baseline: &str) -> Option<Estimate> {
    let estimates = std::fs::read_to_string(dir.join(baseline).join("estimates.json")).ok()?;
    let benchmark = std::fs::read_to_string(dir.join(baseline).join("benchmark.json")).ok();
    let est: serde_json::Value = serde_json::from_str(&estimates).ok()?;
    let median = &est["median"];
    let interval = &median["confidence_interval"];
    let bytes = benchmark
        .and_then(|text| serde_json::from_str::<serde_json::Value>(&text).ok())
        .and_then(|b| b["throughput"]["Bytes"].as_f64());
    Some(Estimate {
        median: median["point_estimate"].as_f64()?,
        lower: interval["lower_bound"].as_f64()?,
        upper: interval["upper_bound"].as_f64()?,
        bytes,
    })
}

fn members(dir: &Path, set: &str) -> Vec<(Option<u32>, Estimate)> {
    if let Some(rn) = RoundName::parse(set)
        && rn.is_set()
    {
        let mut rounds = Vec::new();
        let Ok(entries) = std::fs::read_dir(dir) else {
            return rounds;
        };
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().into_owned();
            if let Some(parsed) = RoundName::parse(&name)
                && parsed.base == rn.base
                && parsed.side == rn.side
                && let Some(r) = parsed.round
                && let Some(est) = saved(dir, &name)
            {
                rounds.push((Some(r), est));
            }
        }
        rounds.sort_by_key(|(r, _)| *r);
        return rounds;
    }
    saved(dir, set).map_or_else(Vec::new, |est| vec![(None, est)])
}

struct Summary {
    median: f64,
    lower: f64,
    upper: f64,
    bytes: Option<f64>,
    rounds: Vec<(u32, f64)>,
}

fn median_f64(values: &[f64]) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let mid = sorted.len() / 2;
    if sorted.len() % 2 == 1 {
        sorted[mid]
    } else {
        f64::midpoint(sorted[mid - 1], sorted[mid])
    }
}

fn summarize(estimates: &[(Option<u32>, Estimate)]) -> Option<Summary> {
    let &(_, first) = estimates.first()?;
    if estimates.len() == 1 && estimates[0].0.is_none() {
        return Some(Summary {
            median: first.median,
            lower: first.lower,
            upper: first.upper,
            bytes: first.bytes,
            rounds: Vec::new(),
        });
    }
    let rounds: Vec<(u32, f64)> = estimates
        .iter()
        .filter_map(|(r, e)| Some(((*r)?, e.median)))
        .collect();
    let vals: Vec<f64> = rounds.iter().map(|(_, v)| *v).collect();
    let lower = vals.iter().copied().fold(f64::INFINITY, f64::min);
    let upper = vals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    Some(Summary {
        median: median_f64(&vals),
        lower,
        upper,
        bytes: first.bytes,
        rounds,
    })
}

fn expand_paired_shorthand(baselines: &[String], criterion: &Path) -> Vec<String> {
    let [name] = baselines else {
        return baselines.to_vec();
    };
    if RoundName::parse(name).is_some_and(RoundName::is_set) {
        return baselines.to_vec();
    }
    let a_set = format!("{name}.a");
    let b_set = format!("{name}.b");
    let mut has_plain = false;
    let mut has_a = false;
    let mut has_b = false;
    for (_, _, dir) in criterion_bench_dirs(criterion) {
        if dir.join(name).join("estimates.json").is_file() {
            has_plain = true;
        }
        if !members(&dir, &a_set).is_empty() {
            has_a = true;
        }
        if !members(&dir, &b_set).is_empty() {
            has_b = true;
        }
    }
    if !has_plain && has_a && has_b {
        vec![a_set, b_set]
    } else {
        baselines.to_vec()
    }
}

pub fn report(args: &ReportArgs) -> Result<(), String> {
    let criterion = crate::root().join("target/criterion");
    let sets = expand_paired_shorthand(&args.baselines, &criterion);
    if args.changed && sets.len() < 2 {
        return Err("--changed compares baselines; pass at least two BASELINEs".into());
    }
    table(&sets, args.changed, args.markdown)
}

fn fmt_time(ns: f64) -> String {
    if ns >= 1_000_000.0 {
        format!("{:.2} ms", ns / 1_000_000.0)
    } else if ns >= 1_000.0 {
        format!("{:.2} us", ns / 1_000.0)
    } else {
        format!("{ns:.1} ns")
    }
}

fn fmt_metric(s: &Summary) -> String {
    if let Some(bytes) = s.bytes
        && s.median > 0.0
    {
        // bytes / ns == GB/s (10^9 B/s)
        let gbps = bytes / s.median;
        format!("{gbps:.2} GB/s ({})", fmt_time(s.median))
    } else {
        fmt_time(s.median)
    }
}

fn verdict(a: &Summary, b: &Summary) -> (&'static str, f64) {
    let pct = (b.median - a.median) / a.median * 100.0;
    if !a.rounds.is_empty() && a.rounds.len() == b.rounds.len() {
        let mut faster = 0usize;
        let mut slower = 0usize;
        for ((_, av), (_, bv)) in a.rounds.iter().zip(&b.rounds) {
            if bv < av {
                faster += 1;
            } else if bv > av {
                slower += 1;
            }
        }
        let n = faster + slower;
        if n >= PAIRED_ROUNDS_MIN && (faster == n || slower == n) {
            return (if faster == n { "faster" } else { "slower" }, pct);
        }
        return ("~", pct);
    }
    if b.upper < a.lower {
        ("faster", pct)
    } else if b.lower > a.upper {
        ("slower", pct)
    } else {
        ("~", pct)
    }
}

fn print_table(headers: &[String], rows: &[(String, Vec<String>)], markdown: bool) {
    if markdown {
        println!("| {} |", headers.join(" | "));
        println!(
            "|{}|",
            headers
                .iter()
                .enumerate()
                .map(|(i, _)| if i == 0 { "---" } else { "---:" })
                .collect::<Vec<_>>()
                .join("|")
        );
        for (name, cols) in rows {
            println!("| `{name}` | {} |", cols.join(" | "));
        }
        return;
    }
    let name_w = rows
        .iter()
        .map(|(n, _)| n.len())
        .max()
        .unwrap_or(9)
        .max(headers[0].len());
    print!("{:<name_w$}", headers[0]);
    for h in &headers[1..] {
        print!("  {h:>22}");
    }
    println!();
    for (name, cols) in rows {
        print!("{name:<name_w$}");
        for c in cols {
            print!("  {c:>22}");
        }
        println!();
    }
}

pub fn table(sets: &[String], changed_only: bool, markdown: bool) -> Result<(), String> {
    let criterion = crate::root().join("target/criterion");
    let dirs = criterion_bench_dirs(&criterion);
    let mut rows = Vec::new();
    for (group, wl, dir) in dirs {
        let summaries: Vec<Option<Summary>> =
            sets.iter().map(|s| summarize(&members(&dir, s))).collect();
        if summaries.iter().all(Option::is_none) {
            continue;
        }
        let name = format!("{group}/{wl}");
        if sets.len() == 2
            && let (Some(a), Some(b)) = (&summaries[0], &summaries[1])
        {
            let (v, pct) = verdict(a, b);
            if changed_only && v == "~" {
                continue;
            }
            rows.push((
                name,
                vec![fmt_metric(a), fmt_metric(b), format!("{pct:+.1}% ({v})")],
            ));
        } else {
            let cols = summaries
                .iter()
                .map(|opt| opt.as_ref().map_or_else(|| "-".to_owned(), fmt_metric))
                .collect();
            rows.push((name, cols));
        }
    }
    if rows.is_empty() {
        return Err(format!("no saved Criterion results found for {sets:?}"));
    }
    let mut headers = vec!["benchmark".to_owned()];
    headers.extend(sets.iter().cloned());
    if sets.len() == 2 {
        headers.push("delta".to_owned());
    }
    print_table(&headers, &rows, markdown);
    Ok(())
}
