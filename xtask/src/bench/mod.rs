//! `bench`, `report`, and `snapshot`: Criterion benchmarking with machine hygiene and paired A/B.

pub(crate) mod git;
pub(crate) mod machine;
mod report;

use std::fmt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use crate::{Lock, cargo, lock, output_checked, parse_name, rel_path, run_logged, tail, xtask_dir};

pub use git::{SnapshotArgs, snapshot};
pub use report::{ReportArgs, report};

use git::{Tree, export, git as run_git, resolve, working_tree};
use machine::{KeepAwake, conditions, local_time, settle, sleeps_between};
use report::{Record, table};

const ROUNDS_DEFAULT: u32 = 6;
pub const ROUNDS_MAX: u32 = 20;
const LATEST: &str = "latest";

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, clap::ValueEnum)]
pub enum BenchTarget {
    /// Compressed-domain filter & pruner benchmarks (`crates/frse/benches/filter.rs`).
    #[default]
    Filter,
}

impl BenchTarget {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Filter => "filter",
        }
    }
}

impl fmt::Display for BenchTarget {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

#[derive(clap::Args)]
pub struct Args {
    /// Bench target to build and run.
    #[arg(long, value_enum, default_value_t = BenchTarget::Filter)]
    pub bench: BenchTarget,
    /// Restrict to one benchmark group (exact match before `/`).
    #[arg(long, value_name = "NAME")]
    pub entry: Option<String>,
    /// Restrict to one workload (exact match after `/`).
    #[arg(long, value_name = "NAME")]
    pub workload: Option<String>,
    /// List matching benchmarks and exit.
    #[arg(long, conflicts_with_all = ["save", "against"])]
    pub list: bool,
    /// Shorter Criterion warm-up and measurement time for fast iteration.
    #[arg(long)]
    pub quick: bool,
    /// Save Criterion baseline and provenance as NAME.
    #[arg(long, value_name = "NAME", value_parser = parse_name)]
    pub save: Option<String>,
    /// Compare against git ref or `refs/xtask/NAME` snapshot in alternating A/B rounds.
    #[arg(long, value_name = "REF", requires = "save")]
    pub against: Option<String>,
    /// Number of alternating A/B rounds with `--against` (default 6).
    #[arg(
        long,
        requires = "against",
        value_parser = clap::value_parser!(u32).range(1..=i64::from(ROUNDS_MAX))
    )]
    pub rounds: Option<u32>,
    /// Measure even if machine hygiene checks report problems.
    #[arg(long)]
    pub allow_noisy: bool,
}

/// Parsed paired round baseline name (`BASE.a`, `BASE.b`, `BASE.a1`, `BASE.b2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RoundName<'a> {
    pub base: &'a str,
    pub side: char,
    pub round: Option<u32>,
}

impl<'a> RoundName<'a> {
    pub fn parse(name: &'a str) -> Option<Self> {
        let (base, suffix) = name.rsplit_once('.')?;
        if base.is_empty() {
            return None;
        }
        let mut chars = suffix.chars();
        let side = chars.next()?;
        if !matches!(side, 'a' | 'b') {
            return None;
        }
        let rest = chars.as_str();
        if rest.is_empty() {
            return Some(Self {
                base,
                side,
                round: None,
            });
        }
        let round: u32 = rest.parse().ok()?;
        (round >= 1).then_some(Self {
            base,
            side,
            round: Some(round),
        })
    }

    pub const fn is_set(self) -> bool {
        self.round.is_none()
    }
}

pub struct Side {
    pub label: &'static str,
    pub tree: Tree,
}

pub fn filter_regex(entry: Option<&str>, workload: Option<&str>) -> Result<Option<String>, String> {
    let escape = |s: &str| {
        let mut out = String::with_capacity(s.len());
        for c in s.chars() {
            if matches!(
                c,
                '.' | '+' | '*' | '?' | '^' | '$' | '(' | ')' | '[' | ']' | '{' | '}' | '|' | '\\'
            ) {
                out.push('\\');
            }
            out.push(c);
        }
        out
    };
    match (entry, workload) {
        (None, None) => Ok(None),
        (Some(e), None) => {
            if e.is_empty() {
                return Err("--entry must be non-empty".into());
            }
            Ok(Some(format!("^{}/", escape(e))))
        }
        (None, Some(w)) => {
            if w.is_empty() {
                return Err("--workload must be non-empty".into());
            }
            Ok(Some(format!("/{}$", escape(w))))
        }
        (Some(e), Some(w)) => {
            if e.is_empty() || w.is_empty() {
                return Err("--entry and --workload must be non-empty".into());
            }
            Ok(Some(format!("^{}/{}$", escape(e), escape(w))))
        }
    }
}

pub fn build_bench(
    dir: &Path,
    target_dir: Option<&Path>,
    profile: Option<&str>,
    bench: BenchTarget,
    log: &Path,
) -> Result<PathBuf, String> {
    let mut command = cargo();
    command.current_dir(dir);
    if let Some(td) = target_dir {
        command.env("CARGO_TARGET_DIR", td);
    }
    command.args([
        "bench",
        "--no-run",
        "-p",
        "frse",
        "--bench",
        bench.as_str(),
        "--message-format=json-render-diagnostics",
    ]);
    if let Some(prof) = profile {
        command.args(["--profile", prof]);
    }
    let out = command
        .stdin(Stdio::null())
        .output()
        .map_err(|e| format!("failed to build bench: {e}"))?;
    let _ = std::fs::write(log, &out.stderr);
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        return Err(format!(
            "bench build failed (see {}):\n{}",
            rel_path(log),
            tail(stderr.trim(), 15)
        ));
    }
    let stdout = String::from_utf8_lossy(&out.stdout);
    let mut executable = None;
    for line in stdout.lines() {
        let Ok(val) = serde_json::from_str::<serde_json::Value>(line) else {
            continue;
        };
        if val["reason"] == "compiler-artifact"
            && val["target"]["name"] == bench.as_str()
            && let Some(exe) = val["executable"].as_str()
        {
            executable = Some(PathBuf::from(exe));
        }
    }
    executable.ok_or_else(|| format!("cargo did not report an executable for bench `{bench}`"))
}

pub fn benchmark_names(
    root: &Path,
    binary: &Path,
    filter: Option<&str>,
) -> Result<Vec<String>, String> {
    let mut command = Command::new(binary);
    command.current_dir(root).arg("--list");
    if let Some(f) = filter {
        command.arg(f);
    }
    let out = output_checked(&mut command, "benchmark --list")?;
    Ok(out
        .lines()
        .filter_map(|line| line.strip_suffix(": benchmark"))
        .map(str::to_owned)
        .collect())
}

pub fn criterion_bench_dirs(criterion: &Path) -> Vec<(String, String, PathBuf)> {
    let mut dirs = Vec::new();
    let Ok(groups) = std::fs::read_dir(criterion) else {
        return dirs;
    };
    for group_entry in groups.flatten() {
        let group_path = group_entry.path();
        if !group_path.is_dir() {
            continue;
        }
        let group_name = group_entry.file_name().to_string_lossy().into_owned();
        if group_name == "report" {
            continue;
        }
        let Ok(workloads) = std::fs::read_dir(&group_path) else {
            continue;
        };
        for wl_entry in workloads.flatten() {
            let wl_path = wl_entry.path();
            if wl_path.is_dir() && wl_entry.file_name() != "report" {
                let wl_name = wl_entry.file_name().to_string_lossy().into_owned();
                dirs.push((group_name.clone(), wl_name, wl_path));
            }
        }
    }
    dirs.sort_by(|a, b| (&a.0, &a.1).cmp(&(&b.0, &b.1)));
    dirs
}

fn run_criterion(
    binary: &Path,
    baseline: &str,
    filter: Option<&str>,
    quick: bool,
    log: &Path,
) -> Result<(), String> {
    let mut command = Command::new(binary);
    command
        .current_dir(crate::root())
        .env("CARGO_TARGET_DIR", crate::root().join("target"))
        .args(["--bench", "--noplot", "--save-baseline", baseline]);
    if quick {
        command.args([
            "--warm-up-time",
            "1",
            "--measurement-time",
            "2",
            "--sample-size",
            "30",
        ]);
    }
    if let Some(f) = filter {
        command.arg(f);
    }
    let ok = run_logged(&mut command, log)?;
    if !ok {
        return Err(format!("benchmark run failed (see {})", rel_path(log)));
    }
    Ok(())
}

struct RunContext<'a> {
    args: &'a Args,
    raw_args: &'a [String],
    name: &'a str,
    filter: Option<&'a str>,
    current_bin: &'a Path,
    log: &'a Path,
}

fn run_paired_rounds(ctx: &RunContext<'_>, base_bin: &Path, rounds: u32) -> Result<(), String> {
    for r in 1..=rounds {
        eprintln!("round {r}/{rounds}...");
        let a_name = format!("{}.a{r}", ctx.name);
        let b_name = format!("{}.b{r}", ctx.name);
        let (first, second) = if r % 2 == 1 {
            (
                (base_bin, a_name.as_str()),
                (ctx.current_bin, b_name.as_str()),
            )
        } else {
            (
                (ctx.current_bin, b_name.as_str()),
                (base_bin, a_name.as_str()),
            )
        };
        run_criterion(first.0, first.1, ctx.filter, ctx.args.quick, ctx.log)?;
        run_criterion(second.0, second.1, ctx.filter, ctx.args.quick, ctx.log)?;
    }
    Ok(())
}

fn run_against(ctx: &RunContext<'_>, against_ref: &str, current_tree: Tree) -> Result<(), String> {
    let commit = resolve(against_ref)?;
    let base_tree_hash = run_git(&["rev-parse", &format!("{commit}^{{tree}}")])?;
    let export_dir = export(&commit)?;
    let against_target = xtask_dir("against")?.join("target");
    let base_bin = build_bench(
        &export_dir,
        Some(&against_target),
        None,
        ctx.args.bench,
        ctx.log,
    )?;

    let conds = settle(ctx.args.allow_noisy)?;
    let _awake = KeepAwake::start();
    let started = local_time();
    let rounds = ctx.args.rounds.unwrap_or(ROUNDS_DEFAULT);
    run_paired_rounds(ctx, &base_bin, rounds)?;
    let finished = local_time();
    let slept = sleeps_between(&started, &finished);
    let sides = [
        Side {
            label: "a",
            tree: Tree {
                commit,
                hash: base_tree_hash,
                dirty: false,
            },
        },
        Side {
            label: "b",
            tree: current_tree,
        },
    ];
    Record {
        name: ctx.name,
        bench: ctx.args.bench,
        args: ctx.raw_args,
        started: &started,
        finished: &finished,
        sides: &sides,
        quick: ctx.args.quick,
        rounds: Some(rounds),
        conditions: &conds,
        allow_noisy: ctx.args.allow_noisy,
        slept: &slept,
        log: ctx.log,
    }
    .write()?;
    table(
        &[format!("{}.a", ctx.name), format!("{}.b", ctx.name)],
        false,
        false,
    )
}

pub fn bench(args: &Args, raw_args: &[String]) -> Result<(), String> {
    let filter = filter_regex(args.entry.as_deref(), args.workload.as_deref())?;
    let root = crate::root();

    if args.list {
        let _lock = lock(Lock::Build, "bench --list")?;
        let log = xtask_dir("runs")?.join("list.build.log");
        let binary = build_bench(&root, None, None, args.bench, &log)?;
        let names = benchmark_names(&root, &binary, filter.as_deref())?;
        for name in &names {
            println!("{name}");
        }
        println!("({} benchmarks)", names.len());
        return Ok(());
    }

    let _lock = lock(Lock::Measure, &format!("bench {}", raw_args.join(" ")))?;
    let runs_dir = xtask_dir("runs")?;
    let name = args.save.as_deref().unwrap_or(LATEST);
    let log = runs_dir.join(format!("{name}.log"));
    drop(std::fs::remove_file(&log));

    let current_tree = working_tree()?;
    let current_bin = build_bench(&root, None, None, args.bench, &log)?;

    if let Some(against_ref) = args.against.as_deref() {
        let ctx = RunContext {
            args,
            raw_args,
            name,
            filter: filter.as_deref(),
            current_bin: &current_bin,
            log: &log,
        };
        return run_against(&ctx, against_ref, current_tree);
    }

    let conds = settle(args.allow_noisy)?;
    let _awake = KeepAwake::start();
    let started = local_time();
    run_criterion(&current_bin, name, filter.as_deref(), args.quick, &log)?;
    let finished = local_time();
    let slept = sleeps_between(&started, &finished);
    let sides = [Side {
        label: "a",
        tree: current_tree,
    }];
    Record {
        name,
        bench: args.bench,
        args: raw_args,
        started: &started,
        finished: &finished,
        sides: &sides,
        quick: args.quick,
        rounds: None,
        conditions: &conds,
        allow_noisy: args.allow_noisy,
        slept: &slept,
        log: &log,
    }
    .write()?;
    let _ = conditions;
    table(&[name.to_owned()], false, false)
}
