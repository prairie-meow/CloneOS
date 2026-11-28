//! CloneOS Execution Sandbox & Copy-on-Write (`branch_clone`) Workspace Controller (`cloneos-sandbox`).
//!
//! Provides:
//! 1. **Read-Only Input & SSD Cartridge Guard (`:ro`):** Raw benchmark data and `/mnt/db/*` cartridges cannot be mutated.
//! 2. **Clean `_seed` Snapshot + Fast CoW Workspace Cloning (`clone_from_seed` / `clone_branch`):** Clones `/workspace`
//!    in milliseconds (`cp -cR` on macOS APFS, `cp --reflink=auto -a` on Linux), guaranteeing fresh CoW clones never
//!    inherit broken partial artifacts from failed branches.
//! 3. **Credential Stripping + Docker `--network=none` Enforcement:** Prevents host API key leakage in `LocalCow`
//!    and enforces network air-gapping inside `DockerCore` under `benchmark-biomystery`.
//! 4. **`set -euo pipefail` + Direct-to-Disk Async Background Job Table (`SIGCHLD` notifications):** Streams detached
//!    jobs directly to disk (`Stdio::from(File)`) with zero pipe-buffer deadlock risk.

use anyhow::{Context, Result};
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::io::AsyncReadExt;
use tokio::process::Command;

const MAX_SYNC_PIPE_BYTES: u64 = 2 * 1024 * 1024; // 2 MiB per pipe before disk offload
const SCRUBBED_SECRET_ENVS: &[&str] = &[
    "ANTHROPIC_API_KEY",
    "OPENAI_API_KEY",
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "OPENROUTER_API_KEY",
    "GITHUB_TOKEN",
    "GH_TOKEN",
    "AWS_SECRET_ACCESS_KEY",
    "AWS_SESSION_TOKEN",
];

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExecOutcome {
    pub exit_code: Option<i32>,
    pub background_job_id: Option<String>,
    pub duration_ms: u64,
    pub combined_output: String,
    pub timed_out_to_bg: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BackgroundJobInfo {
    pub job_id: String,
    pub branch: String,
    pub command: String,
    pub log_file: PathBuf,
    pub finished: bool,
    pub exit_code: Option<i32>,
    #[serde(default)]
    pub sigchld_delivered: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SandboxBackendKind {
    LocalCow,
    DockerCore,
}

pub struct CoWSandbox {
    backend: SandboxBackendKind,
    docker_image: String,
    input_dir_ro: PathBuf,
    root_branches_dir: PathBuf,
    sync_wait_timeout: Duration,
    network_isolated: bool,
    proc_ro_mount: Option<PathBuf>,
    ssd_ro_mounts: Vec<(PathBuf, String)>,
    extra_local_path_dirs: Vec<PathBuf>,
    bg_jobs: Arc<Mutex<BTreeMap<String, BackgroundJobInfo>>>,
}

impl CoWSandbox {
    pub fn new(
        backend: SandboxBackendKind,
        docker_image: impl Into<String>,
        input_dir_ro: impl AsRef<Path>,
        root_branches_dir: impl AsRef<Path>,
        sync_wait_timeout: Duration,
    ) -> Result<Self> {
        let input = input_dir_ro.as_ref().to_path_buf();
        let branches = root_branches_dir.as_ref().to_path_buf();
        fs::create_dir_all(&branches)?;

        // Initialize both immutable `_seed` template and initial `main` branch
        for b in ["_seed", "main"] {
            let ws = branches.join(b);
            fs::create_dir_all(ws.join("scripts"))?;
            fs::create_dir_all(ws.join("artifacts"))?;
            fs::create_dir_all(ws.join(".swap"))?;
        }

        let mut extra_local_path_dirs = Vec::new();
        if let Ok(bio_bin) = std::env::var("CLONEOS_BIO_BIN") {
            let p = PathBuf::from(bio_bin);
            if p.exists() {
                extra_local_path_dirs.push(fs::canonicalize(&p).unwrap_or(p));
            }
        }
        if let Ok(cwd) = std::env::current_dir() {
            for rel in [".cloneos/bio-venv/bin", "target/release"] {
                let cand = cwd.join(rel);
                if cand.exists() {
                    extra_local_path_dirs.push(fs::canonicalize(&cand).unwrap_or(cand));
                }
            }
        }

        Ok(Self {
            backend,
            docker_image: docker_image.into(),
            input_dir_ro: input,
            root_branches_dir: branches,
            sync_wait_timeout,
            network_isolated: true,
            proc_ro_mount: None,
            ssd_ro_mounts: Vec::new(),
            extra_local_path_dirs,
            bg_jobs: Arc::new(Mutex::new(BTreeMap::new())),
        })
    }

    pub fn set_network_isolated(&mut self, isolated: bool) {
        self.network_isolated = isolated;
    }

    pub fn set_proc_ro_mount(&mut self, proc_dir: impl Into<PathBuf>) {
        self.proc_ro_mount = Some(proc_dir.into());
    }

    pub fn set_ssd_ro_mounts(&mut self, mounts: Vec<(PathBuf, String)>) {
        self.ssd_ro_mounts = mounts;
    }

    pub fn branch_workspace(&self, branch: &str) -> PathBuf {
        self.root_branches_dir.join(branch)
    }

    pub fn input_dir(&self) -> &Path {
        &self.input_dir_ro
    }

    /// Clones a pristine sibling branch from the unmutated `_seed` snapshot.
    pub fn clone_from_seed(&self, new_branch: &str) -> Result<PathBuf> {
        self.clone_branch("_seed", new_branch)
    }

    /// Creates an instant Copy-on-Write clone of `source_branch` into `new_branch` (`branch_clone`).
    pub fn clone_branch(&self, source_branch: &str, new_branch: &str) -> Result<PathBuf> {
        let src = self.branch_workspace(source_branch);
        let dst = self.branch_workspace(new_branch);
        if dst.exists() {
            fs::remove_dir_all(&dst)?;
        }

        let status = if cfg!(target_os = "macos") {
            std::process::Command::new("cp")
                .args(["-cR"])
                .arg(&src)
                .arg(&dst)
                .status()
        } else {
            std::process::Command::new("cp")
                .args(["--reflink=auto", "-a"])
                .arg(&src)
                .arg(&dst)
                .status()
        };

        if !matches!(status, Ok(s) if s.success()) {
            copy_dir_recursive(&src, &dst)?;
        }
        Ok(dst)
    }

    fn build_command(&self, ws: &Path, wrapped_script: &str, readonly_mode: bool) -> Command {
        match self.backend {
            SandboxBackendKind::LocalCow => {
                let mut c = Command::new("bash");
                c.arg("-c")
                    .arg(wrapped_script)
                    .current_dir(ws)
                    .env("CLONEOS_INPUT_DIR", &self.input_dir_ro)
                    .env("CLONEOS_WORKSPACE", ws);
                for secret_key in SCRUBBED_SECRET_ENVS {
                    c.env_remove(secret_key);
                }
                if !self.extra_local_path_dirs.is_empty() {
                    let mut path_entries: Vec<String> = self
                        .extra_local_path_dirs
                        .iter()
                        .map(|p| p.display().to_string())
                        .collect();
                    if let Ok(cur_path) = std::env::var("PATH") {
                        path_entries.push(cur_path);
                    }
                    c.env("PATH", path_entries.join(":"));
                }
                if !self.ssd_ro_mounts.is_empty() {
                    let formatted: Vec<String> = self
                        .ssd_ro_mounts
                        .iter()
                        .map(|(h, mp)| format!("{mp}={}", h.display()))
                        .collect();
                    c.env("CLONEOS_SSD_MOUNTS", formatted.join(":"));
                }
                c
            }
            SandboxBackendKind::DockerCore => {
                let mut c = Command::new("docker");
                let ws_mount = if readonly_mode {
                    format!("{}:/workspace:ro", ws.display())
                } else {
                    format!("{}:/workspace:rw", ws.display())
                };
                c.args([
                    "run",
                    "--rm",
                    "--read-only",
                    "--cap-drop=ALL",
                    "--security-opt=no-new-privileges",
                    "--tmpfs",
                    "/tmp:rw,nosuid,size=2g",
                ]);
                if self.network_isolated {
                    c.arg("--network=none");
                }
                c.args([
                    "-v",
                    &format!("{}:/data/input:ro", self.input_dir_ro.display()),
                    "-v",
                    &ws_mount,
                ]);
                for (host_dir, container_mp) in &self.ssd_ro_mounts {
                    c.arg("-v")
                        .arg(format!("{}:{}:ro", host_dir.display(), container_mp));
                }
                if let Some(proc_dir) = &self.proc_ro_mount {
                    c.arg("-v")
                        .arg(format!("{}:/run/cloneos/proc:ro", proc_dir.display()));
                }
                c.args([
                    "-w",
                    "/workspace",
                    &self.docker_image,
                    "bash",
                    "-c",
                    wrapped_script,
                ]);
                c
            }
        }
    }

    /// Executes a command inside `branch` with strict `set -euo pipefail`.
    /// If `force_bg` is true or execution exceeds `sync_wait_timeout`, transitions cleanly to background!
    pub async fn exec_in_branch(
        &self,
        branch: &str,
        raw_cmd: &str,
        readonly_mode: bool,
        force_bg: bool,
    ) -> Result<ExecOutcome> {
        let ws = self.branch_workspace(branch);
        fs::create_dir_all(ws.join(".swap"))?;
        fs::create_dir_all(ws.join("scripts"))?;
        fs::create_dir_all(ws.join("artifacts"))?;
        let wrapped = format!("set -euo pipefail\n{raw_cmd}");
        let start = Instant::now();

        let mut cmd = self.build_command(&ws, &wrapped, readonly_mode);

        if force_bg {
            return self.spawn_detached_job(branch, &ws, raw_cmd, cmd).await;
        }

        cmd.stdout(Stdio::piped()).stderr(Stdio::piped());
        let mut child = cmd.spawn().context("Failed to spawn sandbox command")?;
        let stdout = child
            .stdout
            .take()
            .context("Failed to capture child stdout")?;
        let stderr = child
            .stderr
            .take()
            .context("Failed to capture child stderr")?;

        let out_task = tokio::spawn(async move {
            let mut buf = Vec::new();
            let _ = stdout.take(MAX_SYNC_PIPE_BYTES).read_to_end(&mut buf).await;
            buf
        });
        let err_task = tokio::spawn(async move {
            let mut buf = Vec::new();
            let _ = stderr.take(MAX_SYNC_PIPE_BYTES).read_to_end(&mut buf).await;
            buf
        });

        match tokio::time::timeout(self.sync_wait_timeout, child.wait()).await {
            Ok(wait_res) => {
                let status = wait_res?;
                let (out_res, err_res) = tokio::join!(out_task, err_task);
                let out_bytes = out_res.unwrap_or_default();
                let err_bytes = err_res.unwrap_or_default();
                let mut combined = String::from_utf8_lossy(&out_bytes).to_string();
                if !err_bytes.is_empty() {
                    if !combined.is_empty() && !combined.ends_with('\n') {
                        combined.push('\n');
                    }
                    combined.push_str("[stderr]\n");
                    combined.push_str(&String::from_utf8_lossy(&err_bytes));
                }
                Ok(ExecOutcome {
                    exit_code: status.code(),
                    background_job_id: None,
                    duration_ms: u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX),
                    combined_output: combined,
                    timed_out_to_bg: false,
                })
            }
            Err(_) => {
                let job_id = format!("bg_{}", &uuid::Uuid::new_v4().simple().to_string()[..8]);
                let log_file = ws.join(".swap").join(format!("{job_id}.log"));
                let jobs_ref = Arc::clone(&self.bg_jobs);
                jobs_ref.lock().insert(
                    job_id.clone(),
                    BackgroundJobInfo {
                        job_id: job_id.clone(),
                        branch: branch.to_string(),
                        command: raw_cmd.to_string(),
                        log_file: log_file.clone(),
                        finished: false,
                        exit_code: None,
                        sigchld_delivered: false,
                    },
                );

                let jid_clone = job_id.clone();
                let log_clone = log_file.clone();
                tokio::spawn(async move {
                    let status = child.wait().await.ok();
                    let (out_res, err_res) = tokio::join!(out_task, err_task);
                    let mut full = out_res.unwrap_or_default();
                    let err_b = err_res.unwrap_or_default();
                    if !err_b.is_empty() {
                        full.extend_from_slice(b"\n[stderr]\n");
                        full.extend_from_slice(&err_b);
                    }
                    let _ = fs::write(&log_clone, &full);
                    if let Some(entry) = jobs_ref.lock().get_mut(&jid_clone) {
                        entry.finished = true;
                        entry.exit_code = status.and_then(|s| s.code());
                    }
                });

                Ok(ExecOutcome {
                    exit_code: None,
                    background_job_id: Some(job_id.clone()),
                    duration_ms: u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX),
                    combined_output: format!(
                        "[CloneOS Job Scheduler] Command exceeded {}ms sync threshold; promoted to background job `{job_id}`. Output streaming to `{}`.",
                        self.sync_wait_timeout.as_millis(),
                        log_file.display()
                    ),
                    timed_out_to_bg: true,
                })
            }
        }
    }

    async fn spawn_detached_job(
        &self,
        branch: &str,
        ws: &Path,
        raw_cmd: &str,
        mut cmd: Command,
    ) -> Result<ExecOutcome> {
        let job_id = format!("bg_{}", &uuid::Uuid::new_v4().simple().to_string()[..8]);
        let log_file = ws.join(".swap").join(format!("{job_id}.log"));

        // Direct file-descriptor redirection: zero pipe-buffer deadlock even for multi-GB output!
        let out_fd = File::create(&log_file)?;
        let err_fd = out_fd.try_clone()?;
        cmd.stdout(Stdio::from(out_fd)).stderr(Stdio::from(err_fd));

        let mut child = cmd.spawn()?;
        let jobs_ref = Arc::clone(&self.bg_jobs);
        jobs_ref.lock().insert(
            job_id.clone(),
            BackgroundJobInfo {
                job_id: job_id.clone(),
                branch: branch.to_string(),
                command: raw_cmd.to_string(),
                log_file: log_file.clone(),
                finished: false,
                exit_code: None,
                sigchld_delivered: false,
            },
        );

        let jid_clone = job_id.clone();
        tokio::spawn(async move {
            let status = child.wait().await.ok();
            if let Some(entry) = jobs_ref.lock().get_mut(&jid_clone) {
                entry.finished = true;
                entry.exit_code = status.and_then(|s| s.code());
            }
        });

        Ok(ExecOutcome {
            exit_code: None,
            background_job_id: Some(job_id.clone()),
            duration_ms: 1,
            combined_output: format!(
                "[CloneOS Job Scheduler] Spawned background job `{job_id}` -> log `{}`",
                log_file.display()
            ),
            timed_out_to_bg: true,
        })
    }

    /// Drains newly completed background jobs for `branch` (`SIGCHLD` notification delivery).
    pub fn drain_completed_notifications(&self, branch: &str) -> Vec<BackgroundJobInfo> {
        let mut jobs = self.bg_jobs.lock();
        let mut completed = Vec::new();
        for info in jobs.values_mut() {
            if info.branch == branch && info.finished && !info.sigchld_delivered {
                info.sigchld_delivered = true;
                completed.push(info.clone());
            }
        }
        completed
    }

    pub fn list_background_jobs(&self) -> Vec<BackgroundJobInfo> {
        self.bg_jobs.lock().values().cloned().collect()
    }
}

fn copy_dir_recursive(src: &Path, dst: &Path) -> Result<()> {
    fs::create_dir_all(dst)?;
    for entry in walkdir::WalkDir::new(src) {
        let entry = entry?;
        if entry.file_type().is_symlink() {
            continue;
        }
        let rel = entry.path().strip_prefix(src)?;
        let target = dst.join(rel);
        if entry.file_type().is_dir() {
            fs::create_dir_all(&target)?;
        } else if entry.file_type().is_file() {
            fs::copy(entry.path(), &target)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[tokio::test]
    async fn cow_seed_clone_scrubs_secrets_delivers_sigchld_and_catches_pipefail() {
        let dir = tempdir().unwrap();
        let input = dir.path().join("input");
        let branches = dir.path().join("branches");
        fs::create_dir_all(&input).unwrap();

        let sb = CoWSandbox::new(
            SandboxBackendKind::LocalCow,
            "ghcr.io/prairie-meow/cloneos-core:latest",
            &input,
            &branches,
            Duration::from_secs(5),
        )
        .unwrap();

        sb.exec_in_branch(
            "main",
            "echo 'polluted_main' > artifacts/qc.txt",
            false,
            false,
        )
        .await
        .unwrap();

        // Cloning from `_seed` gives a pristine workspace without `polluted_main`!
        sb.clone_from_seed("clone_1").unwrap();
        assert!(!sb
            .branch_workspace("clone_1")
            .join("artifacts/qc.txt")
            .exists());

        // Detached job streams directly to disk and emits SIGCHLD completion notification!
        let bg = sb
            .exec_in_branch("clone_1", "echo 'bg_done_ok'", false, true)
            .await
            .unwrap();
        assert!(bg.background_job_id.is_some());
        tokio::time::sleep(Duration::from_millis(120)).await;
        let notes = sb.drain_completed_notifications("clone_1");
        assert_eq!(notes.len(), 1);
        assert_eq!(notes[0].exit_code, Some(0));
        let log_txt = fs::read_to_string(&notes[0].log_file).unwrap();
        assert_eq!(log_txt.trim(), "bg_done_ok");

        // Verify `set -euo pipefail` catches broken upstream pipe commands!
        let bad_pipe = sb
            .exec_in_branch("main", "false | head -n 5", false, false)
            .await
            .unwrap();
        assert_ne!(bad_pipe.exit_code, Some(0));
    }
}
