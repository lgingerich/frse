//! Git working-tree hashing, commit export for `--against`, and `snapshot`.

use std::ffi::OsStr;
use std::path::PathBuf;
use std::process::{Command, Stdio};

use crate::{ChildGuard, output_checked, parse_name, rel_path, run, xtask_dir};

#[derive(clap::Args)]
pub struct SnapshotArgs {
    /// Snapshot name, stored as `refs/xtask/NAME`.
    #[arg(value_name = "NAME", value_parser = parse_name)]
    pub name: String,
}

/// A version of the code: the commit it is based on and the exact tree hash measured.
pub struct Tree {
    pub commit: String,
    pub hash: String,
    pub dirty: bool,
}

pub fn git(args: &[&str]) -> Result<String, String> {
    git_with_env(&[], args)
}

fn git_with_env(env: &[(&str, &OsStr)], args: &[&str]) -> Result<String, String> {
    let mut command = Command::new("git");
    command
        .current_dir(crate::root())
        .envs(env.iter().copied())
        .args(args);
    output_checked(&mut command, &format!("`git {}`", args.join(" "))).map(|s| s.trim().to_owned())
}

struct TempIndex(PathBuf);

impl Drop for TempIndex {
    fn drop(&mut self) {
        drop(std::fs::remove_file(&self.0));
        let mut lock = self.0.as_os_str().to_owned();
        lock.push(".lock");
        drop(std::fs::remove_file(PathBuf::from(lock)));
    }
}

/// Hashes the working tree, untracked files included, without touching the index.
pub fn working_tree() -> Result<Tree, String> {
    let temp = TempIndex(xtask_dir("")?.join(format!("tree.{}.index", std::process::id())));
    let real_index = crate::root().join(git(&["rev-parse", "--git-path", "index"])?);
    drop(std::fs::copy(&real_index, &temp.0));
    let index = [("GIT_INDEX_FILE", temp.0.as_os_str())];
    git_with_env(&index, &["add", "-A"])?;
    let hash = git_with_env(&index, &["write-tree"])?;
    let commit = git(&["rev-parse", "HEAD"])?;
    let dirty = hash != git(&["rev-parse", "HEAD^{tree}"])?;
    Ok(Tree {
        commit,
        hash,
        dirty,
    })
}

/// A snapshot name (`refs/xtask/NAME`) or any git revision, as a full commit hash.
pub fn resolve(reference: &str) -> Result<String, String> {
    let snapshot = format!("refs/xtask/{reference}^{{commit}}");
    git(&["rev-parse", "--verify", "--quiet", &snapshot])
        .ok()
        .or_else(|| {
            git(&[
                "rev-parse",
                "--verify",
                "--quiet",
                &format!("{reference}^{{commit}}"),
            ])
            .ok()
        })
        .ok_or_else(|| format!("`{reference}` is neither a snapshot nor a git revision"))
}

/// Exports `commit`'s files to `target/xtask/against/tree/` for `--against` builds.
pub fn export(commit: &str) -> Result<PathBuf, String> {
    let against_dir = xtask_dir("against")?;
    let dir = against_dir.join("tree");
    let rev_file = against_dir.join("tree.rev");
    if dir.is_dir()
        && std::fs::read_to_string(&rev_file)
            .ok()
            .as_deref()
            .map(str::trim)
            == Some(commit)
    {
        return Ok(dir);
    }

    drop(std::fs::remove_file(&rev_file));
    drop(std::fs::remove_dir_all(&dir));
    std::fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", rel_path(&dir)))?;
    let mut archive = Command::new("git");
    let mut archive = archive
        .current_dir(crate::root())
        .args(["archive", "--format=tar", commit])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .spawn()
        .map_err(|e| format!("failed to start git archive: {e}"))?;
    let tar = archive.stdout.take().ok_or("git archive has no stdout")?;
    let archive_guard = ChildGuard::new(archive);
    run(Command::new("tar").args(["-xm", "-C"]).arg(&dir).stdin(tar))?;
    let archived = archive_guard.wait()?;
    if !archived.success() {
        return Err(format!("git archive {commit} failed"));
    }
    std::fs::write(&rev_file, format!("{commit}\n"))
        .map_err(|e| format!("{}: {e}", rel_path(&rev_file)))?;
    Ok(dir)
}

pub fn snapshot(args: &SnapshotArgs) -> Result<(), String> {
    let name = &args.name;
    let tree = working_tree()?;
    let message = format!("xtask snapshot {name}");
    let identity = [
        ("GIT_AUTHOR_NAME", OsStr::new("xtask")),
        ("GIT_AUTHOR_EMAIL", OsStr::new("xtask@localhost")),
        ("GIT_COMMITTER_NAME", OsStr::new("xtask")),
        ("GIT_COMMITTER_EMAIL", OsStr::new("xtask@localhost")),
    ];
    let commit = git_with_env(
        &identity,
        &[
            "commit-tree",
            &tree.hash,
            "-p",
            &tree.commit,
            "-m",
            &message,
        ],
    )?;
    git(&["update-ref", &format!("refs/xtask/{name}"), &commit])?;
    println!(
        "refs/xtask/{name} = {} (tree {}{})",
        short(&commit),
        short(&tree.hash),
        if tree.dirty {
            ", with uncommitted changes"
        } else {
            ""
        }
    );
    println!("measure it with: cargo xtask bench --against {name} --save NAME");
    Ok(())
}

pub fn short(hash: &str) -> &str {
    &hash[..hash.len().min(10)]
}
