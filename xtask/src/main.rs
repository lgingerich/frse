//! Project tasks for `frse`: benchmarking, assembly inspection, and hotspot profiling.
//!
//! Run `cargo xtask help` for usage.

mod arch;
mod asm;
mod bench;
mod profile;
mod util;

use std::env;
use std::process::ExitCode;

use clap::{Parser, Subcommand};

pub(crate) use util::{
    ChildGuard, Lock, cargo, lock, output, output_checked, parse_name, rel_path, root, run,
    run_logged, tail, xtask_dir,
};

#[derive(Parser)]
#[command(
    name = "cargo xtask",
    about = "Project tasks for frse: Criterion benchmarking, assembly diffing, and hotspot profiling."
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Build and run Criterion benchmarks with machine checks and provenance.
    Bench(bench::Args),
    /// Print a comparison table of saved benchmark baselines.
    Report(bench::ReportArgs),
    /// Record the working tree (untracked files included) as `refs/xtask/NAME`.
    Snapshot(bench::SnapshotArgs),
    /// Show a function's assembly, or save it and diff against a later build.
    Asm(asm::Args),
    /// Profile one benchmark with samply or macOS `sample` (`--text` / `--breakdown`).
    Profile(profile::Args),
    /// Enforce acyclic module layering and TigerStyle hygiene (`unsafe` allowlist, reasoned lints).
    ArchCheck,
}

fn main() -> ExitCode {
    let raw_args: Vec<String> = env::args().skip(2).collect();
    let cli = Cli::parse();
    let result = match cli.command {
        Commands::Bench(args) => bench::bench(&args, &raw_args),
        Commands::Report(args) => bench::report(&args),
        Commands::Snapshot(args) => bench::snapshot(&args),
        Commands::Asm(args) => asm::asm(&args),
        Commands::Profile(args) => profile::profile(&args, &raw_args),
        Commands::ArchCheck => arch::arch_check(),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("xtask: {message}");
            ExitCode::FAILURE
        }
    }
}
