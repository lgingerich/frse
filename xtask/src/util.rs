//! Shared process execution, workspace paths, and OS lock files for `xtask`.

use std::env;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::OnceLock;

/// Validates saved baseline, snapshot, assembly, and profile names, which become
/// filenames or git refs. Round names (`NAME.a`, `NAME.b1`) are reserved for paired
/// `--against` runs.
pub(crate) fn parse_name(name: &str) -> Result<String, String> {
    let allowed = |c: char| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.');
    if name.is_empty()
        || !name.chars().all(allowed)
        || name.starts_with(['.', '-'])
        || name.contains("..")
    {
        return Err(format!(
            "`{name}`: use letters, digits, `-`, `_`, and `.` (not first, not doubled)"
        ));
    }
    if crate::bench::RoundName::parse(name).is_some() {
        return Err(format!(
            "`{name}`: suffixes `.a`, `.b`, `.aN`, and `.bN` are reserved for `--against` rounds"
        ));
    }
    Ok(name.to_owned())
}

pub(crate) fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .map_or_else(|| PathBuf::from("."), Path::to_path_buf)
}

/// Formats `path` relative to the repository root when possible, for concise terminal
/// output.
pub(crate) fn rel_path(path: &Path) -> String {
    match path.strip_prefix(root()) {
        Ok(rel) if rel.as_os_str().is_empty() => ".".to_owned(),
        Ok(rel) => rel.display().to_string(),
        Err(_) => path.display().to_string(),
    }
}

/// `target/xtask/<sub>`, created if missing.
pub(crate) fn xtask_dir(sub: &str) -> Result<PathBuf, String> {
    let dir = root().join("target/xtask").join(sub);
    std::fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", rel_path(&dir)))?;
    Ok(dir)
}

fn has_kache() -> bool {
    static AVAILABLE: OnceLock<bool> = OnceLock::new();
    *AVAILABLE.get_or_init(|| {
        Command::new("kache")
            .arg("--version")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .is_ok_and(|status| status.success())
    })
}

pub(crate) fn cargo() -> Command {
    let mut command = Command::new(env::var("CARGO").unwrap_or_else(|_| "cargo".into()));
    command.current_dir(root());
    if !has_kache() {
        command.env("RUSTC_WRAPPER", "");
    }
    command
}

/// Runs `command` with inherited output.
pub(crate) fn run(command: &mut Command) -> Result<(), String> {
    let status = command
        .status()
        .map_err(|e| format!("failed to start {command:?}: {e}"))?;
    if status.success() {
        Ok(())
    } else {
        Err(format!("{command:?} exited with {status}"))
    }
}

/// Runs `command` with stdout and stderr written to `log`, and returns whether it succeeded.
pub(crate) fn run_logged(command: &mut Command, log: &Path) -> Result<bool, String> {
    let file = File::options()
        .create(true)
        .append(true)
        .open(log)
        .map_err(|e| format!("{}: {e}", rel_path(log)))?;
    let stderr = file.try_clone().map_err(|e| e.to_string())?;
    let status = command
        .stdin(Stdio::null())
        .stdout(file)
        .stderr(stderr)
        .status()
        .map_err(|e| format!("failed to start {command:?}: {e}"))?;
    Ok(status.success())
}

/// Runs `command` and returns its stdout, or `None` if it could not start or failed.
pub(crate) fn output(command: &mut Command) -> Option<String> {
    let out = command
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .output()
        .ok()?;
    out.status
        .success()
        .then(|| String::from_utf8_lossy(&out.stdout).into_owned())
}

/// Runs `command` and returns its stdout, or an error including stderr on failure.
pub(crate) fn output_checked(command: &mut Command, what: &str) -> Result<String, String> {
    let out = command
        .stdin(Stdio::null())
        .output()
        .map_err(|e| format!("failed to start {what}: {e}"))?;
    if out.status.success() {
        Ok(String::from_utf8_lossy(&out.stdout).into_owned())
    } else {
        let stderr = String::from_utf8_lossy(&out.stderr);
        let detail = tail(stderr.trim(), 5);
        if detail.is_empty() {
            Err(format!("{what} failed ({})", out.status))
        } else {
            Err(format!("{what} failed:\n{detail}"))
        }
    }
}

/// The last `count` lines of `text`.
pub(crate) fn tail(text: &str, count: usize) -> String {
    let lines: Vec<&str> = text.lines().collect();
    lines[lines.len().saturating_sub(count)..].join("\n")
}

/// Kills and waits on a spawned child if dropped before [`ChildGuard::wait`], so an
/// early `?` cannot leave background processes running.
pub(crate) struct ChildGuard(Option<Child>);

impl ChildGuard {
    pub(crate) fn new(child: Child) -> Self {
        Self(Some(child))
    }

    pub(crate) fn id(&self) -> Option<u32> {
        self.0.as_ref().map(Child::id)
    }

    pub(crate) fn wait(mut self) -> Result<std::process::ExitStatus, String> {
        let mut child = self
            .0
            .take()
            .ok_or_else(|| "child already consumed".to_owned())?;
        child.wait().map_err(|e| e.to_string())
    }
}

impl Drop for ChildGuard {
    fn drop(&mut self) {
        if let Some(mut child) = self.0.take() {
            drop(child.kill());
            drop(child.wait());
        }
    }
}

/// Who may run beside whom. Measurement (bench, profile) needs the machine to itself;
/// builds (asm) may run together but not during a measurement.
#[derive(Clone, Copy)]
pub(crate) enum Lock {
    Measure,
    Build,
}

/// Holds the OS lock file for the life of a command and removes `measure.owner` on drop
/// while the exclusive lock is still held.
pub(crate) struct LockGuard {
    _file: File,
    owner: Option<PathBuf>,
}

impl Drop for LockGuard {
    fn drop(&mut self) {
        if let Some(owner) = self.owner.take() {
            drop(std::fs::remove_file(owner));
        }
    }
}

/// Takes the measurement lock for the life of the guard.
pub(crate) fn lock(kind: Lock, what: &str) -> Result<LockGuard, String> {
    let dir = xtask_dir("")?;
    let path = dir.join("measure.lock");
    let file = File::options()
        .create(true)
        .truncate(false)
        .write(true)
        .open(&path)
        .map_err(|e| format!("{}: {e}", rel_path(&path)))?;
    let owner_path = dir.join("measure.owner");
    let taken = match kind {
        Lock::Measure => file.try_lock(),
        Lock::Build => file.try_lock_shared(),
    };
    match taken {
        Ok(()) => {
            let owner = match kind {
                Lock::Measure => {
                    let note = format!("pid {}: cargo xtask {what}\n", std::process::id());
                    drop(std::fs::write(&owner_path, note));
                    Some(owner_path)
                }
                Lock::Build => {
                    drop(std::fs::remove_file(&owner_path));
                    None
                }
            };
            Ok(LockGuard { _file: file, owner })
        }
        Err(std::fs::TryLockError::WouldBlock) => {
            let holder = lock_holder_message(kind, read_lock_owner(&owner_path).as_deref());
            Err(format!(
                "{holder}; running `cargo xtask {what}` now would skew or be skewed by it. \
                 Wait for it to finish."
            ))
        }
        Err(std::fs::TryLockError::Error(e)) => Err(format!("{}: {e}", rel_path(&path))),
    }
}

pub(crate) fn read_lock_owner(owner_path: &Path) -> Option<String> {
    std::fs::read_to_string(owner_path)
        .ok()
        .map(|note| note.trim().to_owned())
        .filter(|note| !note.is_empty())
}

pub(crate) fn lock_holder_message(kind: Lock, active_owner: Option<&str>) -> String {
    match (kind, active_owner) {
        (_, Some(note)) => format!("a measurement is running ({note})"),
        (Lock::Build, None) => "a measurement is running".into(),
        (Lock::Measure, None) => "another cargo xtask asm run is running".into(),
    }
}
