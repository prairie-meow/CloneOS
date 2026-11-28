//! CloneOS Microkernel & Adaptive `clone(2)` Process Scheduler (`cloneos-kernel`).
//!
//! Coordinates:
//! 1. **`PID 1` Orchestrator:** Boots all hot-swappable `KernelModule`s & syncs `/proc/cloneos`.
//! 2. **`PID 2` `Bio-Scout` (`isolated=true`):** Scans `/data/input` via `cloneos-guest` to emit
//!    a compact `<800-token` `DataManifest`, automatically inferring cohort donor/sample counts and
//!    pinning negative constraints (`already_log1p`, `TPM/FPKM`, Excel gene warnings, `GRCh38` build)
//!    into `KernelStateLedger`, then exits.
//! 3. **`PID 3..K` `Sandbox Workers` (`sched_cow_clone` vs `sched_single`):** Executes syscalls inside
//!    CoW `/workspace` branches; escalates to pristine `_seed` CoW sibling branches (`branch_clone`)
//!    upon repeated `sys_exec` / `Ring 0` traps or `Blind Auditor` rejections.
//! 4. **`Ring 0` `BioFault` Gate + `PID N` `Blind Auditor` (`fork_context=false`, fail-closed):**
//!    Blocks silent scientific bugs before episode termination.

use anyhow::{anyhow, Result};
use cloneos_drivers_api::{
    collect_active_ssd_mounts, register_default_hardware_drivers, BioApiGateway,
};
use cloneos_guest::{inspect_path, render_grid_or_crop, slice_records, MatrixScaleState};
use cloneos_llm::LlmProvider;
use cloneos_mmu::{
    KvCacheAccounting, PassthroughMmuModule, SawtoothMmuModule, TurnMessage, VirtualMemorySpace,
};
use cloneos_module::{
    EventLevel, FirewallMode, KernelBus, ModuleSlot, ProcFsSnapshot, ProcStatus, SharedKernelBus,
    SimpleFlagModule,
};
use cloneos_sandbox::{CoWSandbox, SandboxBackendKind};
use cloneos_traps::{
    evaluate_ring0_gate, is_placeholder_or_surrender_answer,
    register_default_trap_and_auditor_modules, resolve_confined_workspace_path, BlindAuditorModule,
    SubmissionCandidate,
};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;
use walkdir::WalkDir;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KernelRunConfig {
    pub task_id: String,
    pub question: String,
    pub input_data_dir: PathBuf,
    pub run_root_dir: PathBuf,
    pub sandbox_backend: SandboxBackendKind,
    pub container_image: String,
    pub max_worker_turns: u32,
    pub max_cow_clones: u32,
    pub sync_cmd_timeout_secs: u64,
    pub expected_donor_count: Option<usize>,
    pub expected_sample_count: Option<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EpisodeResult {
    pub task_id: String,
    pub final_answer: String,
    pub approved_by_ring0: bool,
    pub approved_by_blind_auditor: bool,
    pub winning_branch: String,
    pub producer_script: Option<String>,
    pub total_turns: u32,
    pub traps_caught_and_recovered: u32,
    pub cow_branches_spawned: u32,
    pub kv_cache_hit_pct: f64,
    pub estimated_cost_savings_pct: f64,
    pub proc_snapshot: ProcFsSnapshot,
}

/// Bootstraps a fresh [`KernelBus`] pre-populated with all standard hot-swappable CloneOS modules.
pub fn boot_default_kernel_bus(repo_root: Option<&Path>) -> Result<SharedKernelBus> {
    let bus = Arc::new(KernelBus::new(4096));

    // Scheduler slot modules (mutually exclusive)
    bus.register_module(Box::new(SimpleFlagModule::new(
        "sched_cow_clone",
        ModuleSlot::Scheduler,
        "Adaptive Scout -> CoW Parallel Hypothesis Cloner -> Blind Auditor scheduler",
        "sched_single (linear single worker)",
        true,
        json!({"policy": "adaptive_cow_clone", "max_debug_depth": 3}),
    )))?;
    bus.register_module(Box::new(SimpleFlagModule::new(
        "sched_single",
        ModuleSlot::Scheduler,
        "Minimal single-worker linear loop (ablation baseline)",
        "none",
        false,
        json!({"policy": "linear_single"}),
    )))?;

    // MMU slot modules (mutually exclusive)
    bus.register_module(Box::new(SawtoothMmuModule::new(true)))?;
    bus.register_module(Box::new(PassthroughMmuModule::new(false)))?;

    // VFS Bio-ACI slot
    bus.register_module(Box::new(SimpleFlagModule::new(
        "vfs_bio_aci",
        ModuleSlot::Vfs,
        "Pure-Rust Bio-ACI out-of-core inspector & slicer (<1,200 tokens)",
        "raw POSIX shell only",
        true,
        json!({"formats": ["BAM", "VCF", "FASTQ", "FASTA", "BED", "GTF", "h5ad", "MTX", "CSV/TSV", "PDB/mmCIF", "mzML"]}),
    )))?;

    // Firewall indicator modules (mutually exclusive)
    bus.register_module(Box::new(SimpleFlagModule::new(
        "fw_biomystery",
        ModuleSlot::Firewall,
        "Zero-leakage benchmark firewall (blocks OpenAlex/PubMed/GEO/SRA study lookups)",
        "fw_open",
        true,
        json!({
            "allowed_nics": [
                "nic_blast",
                "nic_enrichr",
                "nic_ucsc",
                "nic_ncbi",
                "nic_ensembl",
                "nic_uniprot",
                "nic_mygene",
                "nic_pdb"
            ]
        }),
    )))?;
    bus.register_module(Box::new(SimpleFlagModule::new(
        "fw_open",
        ModuleSlot::Firewall,
        "Open-discovery firewall enabling OpenAlex, EuropePMC, ChEMBL & OpenTargets",
        "fw_biomystery",
        false,
        json!({"allowed_nics": "all"}),
    )))?;

    // Virtual SSDs + Universal API NICs
    register_default_hardware_drivers(&bus, repo_root)?;

    // Ring 0 BioFault traps + Blind Auditor
    register_default_trap_and_auditor_modules(&bus)?;

    Ok(bus)
}

fn estimate_turn_cost_usd(
    input_tokens: u64,
    cached_read: u64,
    cache_write: u64,
    output_tokens: u64,
) -> f64 {
    let uncached = input_tokens.saturating_sub(cached_read + cache_write) as f64;
    (uncached * 3.0
        + cached_read as f64 * 0.30
        + cache_write as f64 * 3.75
        + output_tokens as f64 * 15.0)
        / 1_000_000.0
}

fn truncate_utf8_chars(s: &str, max_chars: usize) -> String {
    let mut out: String = s.chars().take(max_chars).collect();
    if s.chars().count() > max_chars {
        out.push_str("...");
    }
    out
}

pub struct CloneOsKernel {
    pub bus: SharedKernelBus,
    api_gateway: BioApiGateway,
}

impl CloneOsKernel {
    pub fn new(bus: SharedKernelBus) -> Self {
        Self {
            bus,
            api_gateway: BioApiGateway::new(),
        }
    }

    /// Runs a complete Bio-OS episode with full `/proc/cloneos` observability.
    pub async fn run_episode(
        &self,
        cfg: &KernelRunConfig,
        llm: &dyn LlmProvider,
    ) -> Result<EpisodeResult> {
        fs::create_dir_all(&cfg.run_root_dir)?;
        let mut cfg_canon = cfg.clone();
        cfg_canon.run_root_dir =
            fs::canonicalize(&cfg.run_root_dir).unwrap_or_else(|_| cfg.run_root_dir.clone());
        cfg_canon.input_data_dir =
            fs::canonicalize(&cfg.input_data_dir).unwrap_or_else(|_| cfg.input_data_dir.clone());
        let cfg = &cfg_canon;

        let proc_dir = cfg.run_root_dir.join("proc_cloneos");
        self.bus.bind_proc_root(&proc_dir)?;

        let ssd_mounts = collect_active_ssd_mounts(&self.bus);
        let branches_dir = cfg.run_root_dir.join("branches");
        let mut sandbox = CoWSandbox::new(
            cfg.sandbox_backend,
            &cfg.container_image,
            &cfg.input_data_dir,
            &branches_dir,
            Duration::from_secs(cfg.sync_cmd_timeout_secs.max(1)),
        )?;
        sandbox.set_network_isolated(self.bus.firewall_mode() == FirewallMode::BenchmarkBiomystery);
        sandbox.set_proc_ro_mount(&proc_dir);
        sandbox.set_ssd_ro_mounts(ssd_mounts.clone());

        // Spawn PID 1: Kernel Orchestrator
        let pid_orch = self.bus.spawn_proc(
            0,
            "Orchestrator",
            true,
            false,
            "kernel",
            cfg.max_worker_turns,
        );

        let input_files = collect_input_files(&cfg.input_data_dir);

        // Step 1: Disposable PID 2 `Bio-Scout` (when vfs_bio_aci is active)
        let mut initial_constraints = Vec::new();
        let mut shared_facts: BTreeMap<String, String> = BTreeMap::new();
        let mut scout_donor_count: Option<usize> = cfg.expected_donor_count;
        let mut scout_sample_count: Option<usize> = cfg.expected_sample_count;

        let data_manifest_json = if self.bus.is_module_active("vfs_bio_aci") {
            let pid_scout = self
                .bus
                .spawn_proc(pid_orch, "Bio-Scout", true, false, "readonly", 1);
            let mut reports = Vec::new();
            for f in &input_files {
                if let Ok(rep) = inspect_path(f) {
                    self.bus.record_module_call("vfs_bio_aci", false);
                    if let Some(build) = &rep.inferred_genome_build {
                        shared_facts.insert("genome_build".to_string(), build.clone());
                    }
                    if let Some(pref) = &rep.contig_prefix_style {
                        shared_facts.insert("contig_prefix".to_string(), pref.clone());
                    }
                    if scout_donor_count.is_none() {
                        if let Some(dc) = rep.inferred_donor_count {
                            scout_donor_count = Some(dc);
                            shared_facts.insert("inferred_donor_count".to_string(), dc.to_string());
                        }
                    }
                    if scout_sample_count.is_none() {
                        if let Some(sc) = rep.inferred_sample_count {
                            scout_sample_count = Some(sc);
                            shared_facts
                                .insert("inferred_sample_count".to_string(), sc.to_string());
                        }
                    }
                    match rep.matrix_scale_state {
                        Some(MatrixScaleState::LogNormalizedFloats) => {
                            initial_constraints.push(format!(
                                "Input `{}` is ALREADY log-normalized floats: DO NOT apply log1p/log2 again and DO NOT feed directly to raw-count DESeq2/edgeR.",
                                rep.path
                            ));
                        }
                        Some(MatrixScaleState::LinearNormalizedAbundance) => {
                            initial_constraints.push(format!(
                                "Input `{}` contains linear normalized abundance (TPM/FPKM/CPM): DO NOT feed directly to raw-count DESeq2/edgeR; use raw counts or limma.",
                                rep.path
                            ));
                        }
                        Some(MatrixScaleState::SignedCenteredFloats) => {
                            initial_constraints.push(format!(
                                "Input `{}` contains signed/Z-scored values: DO NOT apply log1p or raw-count Negative Binomial models.",
                                rep.path
                            ));
                        }
                        _ => {}
                    }
                    for w in &rep.warnings {
                        initial_constraints.push(format!("Input warning ({}): {}", rep.path, w));
                    }
                    reports.push(rep);
                }
            }
            let bounded_manifest = if reports.len() > 6 {
                let all_filenames: Vec<String> = input_files
                    .iter()
                    .filter_map(|p| p.file_name().and_then(|s| s.to_str()).map(str::to_string))
                    .take(100)
                    .collect();
                let sample_profiles: Vec<_> = reports.iter().take(3).collect();
                serde_json::to_string_pretty(&json!({
                    "input_dir": cfg.input_data_dir.display().to_string(),
                    "file_count": input_files.len(),
                    "all_filenames": all_filenames,
                    "sample_profiles": sample_profiles,
                }))?
            } else {
                serde_json::to_string_pretty(&json!({
                    "input_dir": cfg.input_data_dir.display().to_string(),
                    "file_count": input_files.len(),
                    "bio_aci_profiles": reports,
                }))?
            };
            self.bus.update_proc(pid_scout, |p| {
                p.turn = 1;
                p.status = ProcStatus::ExitedOk;
                p.last_activity = format!(
                    "Emitted DataManifest ({} files) & exited",
                    input_files.len()
                );
            });
            bounded_manifest
        } else {
            json!({
                "input_dir": cfg.input_data_dir.display().to_string(),
                "bio_aci": "disabled (raw shell mode)",
            })
            .to_string()
        };

        // Step 2: Adaptive CoW Worker Execution Loop
        let adaptive_cloning = self.bus.is_module_active("sched_cow_clone");
        let sawtooth_enabled = self.bus.is_module_active("mmu_sawtooth");
        let max_branches = if adaptive_cloning {
            cfg.max_cow_clones.max(1)
        } else {
            1
        };

        let mut shared_dead_ends: Vec<(String, String, String)> = Vec::new();
        let mut episode_accounting = KvCacheAccounting::default();
        let mut hypothesis_trials_count = 0u32;
        let mut total_turns_used = 0u32;
        let mut total_traps_caught = 0u32;
        let mut cow_branches_spawned = 0u32;
        let mut final_answer = String::new();
        let mut winning_branch = "main".to_string();
        let mut winning_script: Option<String> = None;
        let mut approved_ring0 = false;
        let mut approved_auditor = false;
        // (rank, answer, branch, script_opt, passed_ring0)
        let mut best_fallback_candidate: Option<(u8, String, String, Option<String>, bool)> = None;

        for branch_idx in 0..max_branches {
            let branch_name = if branch_idx == 0 {
                "main".to_string()
            } else {
                cow_branches_spawned += 1;
                let bname = format!("clone_{branch_idx}");
                // Clone from pristine `_seed` so failed debris in `main` never contaminates sibling branches!
                sandbox.clone_from_seed(&bname)?;
                self.bus.emit_event(
                    "sched",
                    EventLevel::Notice,
                    "COW_BRANCH_CLONE",
                    Some(pid_orch),
                    format!("Cloned pristine CoW workspace '_seed' -> '{bname}' for alternative hypothesis"),
                    json!({ "branch": bname, "prior_dead_ends": shared_dead_ends.len() }),
                );
                bname
            };

            let ws_path = sandbox.branch_workspace(&branch_name);
            let pid_worker = self.bus.spawn_proc(
                pid_orch,
                format!("Worker-{branch_name}"),
                true,
                false,
                &branch_name,
                cfg.max_worker_turns,
            );

            let is_minimal_stage0 =
                !self.bus.is_module_active("vfs_bio_aci") && !sawtooth_enabled && !adaptive_cloning;
            let sys_prompt = if is_minimal_stage0 {
                build_minimal_worker_system_prompt()
            } else {
                build_worker_system_prompt()
            };
            let mut mmu = VirtualMemorySpace::new(sys_prompt, &ws_path, 110_000, 35_000)?;
            for c in &initial_constraints {
                mmu.ledger.pin_negative_constraint(c.clone());
            }
            for (k, v) in &shared_facts {
                mmu.ledger.set_fact(k.clone(), v.clone());
            }
            for (att, reason, hint) in &shared_dead_ends {
                mmu.ledger
                    .record_dead_end(att.clone(), reason.clone(), hint.clone());
            }

            let ssd_mounts_section = if !ssd_mounts.is_empty() && !is_minimal_stage0 {
                let mut lines = vec![String::from(
                    "\n## Mounted Read-Only Reference SSD Cartridges",
                )];
                for (host_dir, mp) in &ssd_mounts {
                    let eff_path = match cfg.sandbox_backend {
                        SandboxBackendKind::LocalCow => host_dir.display().to_string(),
                        SandboxBackendKind::DockerCore => mp.clone(),
                    };
                    let mut files = Vec::new();
                    if let Ok(rd) = fs::read_dir(host_dir) {
                        for entry in rd.flatten() {
                            let fname = entry.file_name().to_string_lossy().to_string();
                            if fname != "cartridge.toml" && entry.path().is_file() {
                                files.push(fname);
                            }
                        }
                    }
                    files.sort();
                    if files.is_empty() {
                        lines.push(format!("- `{mp}` -> `{eff_path}`"));
                    } else {
                        lines.push(format!(
                            "- `{mp}` -> `{eff_path}` (files: `{}`)",
                            files.join("`, `")
                        ));
                    }
                }
                lines.join("\n")
            } else {
                String::new()
            };

            let boot_brief = format!(
                "## Task ID: {}\n## Scientific Question\n{}\n\n\
                 ## Input Directory (:ro)\n`{}`\n## Writable CoW Workspace\n`{}`\n\n\
                 ## Bio-Scout DataManifest\n```json\n{}\n```\n\
                 {}{}{}",
                cfg.task_id,
                cfg.question,
                cfg.input_data_dir.display(),
                ws_path.display(),
                data_manifest_json,
                ssd_mounts_section,
                mmu.ledger.format_tail_recitation().unwrap_or_default(),
                "\nWrite reproducible analysis scripts to `scripts/` and submit verified findings + `evidence_artifacts` via `sys_submit`."
            );
            mmu.append_message(TurnMessage::user(boot_brief));

            let mut consecutive_faults = 0u32;
            let mut branch_submit_rejections = 0u32;
            let mut branch_succeeded = false;

            for turn in 1..=cfg.max_worker_turns {
                // Deliver asynchronous `SIGCHLD` notifications for any background jobs that finished
                let completed_bg = sandbox.drain_completed_notifications(&branch_name);
                if !completed_bg.is_empty() {
                    let mut notes = Vec::new();
                    for job in completed_bg {
                        self.bus.emit_event(
                            "sched",
                            EventLevel::Notice,
                            "JOB_SIGCHLD",
                            Some(pid_worker),
                            format!(
                                "Background job '{}' finished (exit_code={:?})",
                                job.job_id, job.exit_code
                            ),
                            json!({ "job_id": job.job_id, "exit_code": job.exit_code }),
                        );
                        notes.push(format!(
                            "[CloneOS SIGCHLD] Background job `{}` finished with exit_code={:?} (log: `{}`).",
                            job.job_id,
                            job.exit_code,
                            job.log_file.display()
                        ));
                    }
                    mmu.append_message(TurnMessage::user(notes.join("\n")));
                }

                total_turns_used += 1;
                mmu.verify_prefix_immutability()?;

                let resp = llm
                    .complete(mmu.system_prompt(), mmu.tools_schema(), mmu.messages())
                    .await?;
                mmu.record_turn_usage(
                    resp.usage.input_tokens,
                    resp.usage.cached_read_tokens,
                    resp.usage.cache_write_tokens,
                    resp.usage.output_tokens,
                );
                accumulate_episode_usage(
                    &mut episode_accounting,
                    resp.usage.input_tokens,
                    resp.usage.cached_read_tokens,
                    resp.usage.cache_write_tokens,
                    resp.usage.output_tokens,
                );
                let turn_cost = estimate_turn_cost_usd(
                    resp.usage.input_tokens,
                    resp.usage.cached_read_tokens,
                    resp.usage.cache_write_tokens,
                    resp.usage.output_tokens,
                );
                self.bus.set_mmu_telemetry(mmu.telemetry_snapshot());

                self.bus.update_proc(pid_worker, |p| {
                    p.turn = turn;
                    p.tokens_used += resp.usage.input_tokens + resp.usage.output_tokens;
                    p.cached_tokens_read += resp.usage.cached_read_tokens;
                    p.estimated_cost_usd += turn_cost;
                    p.last_activity = format!("Turn {turn}: {} syscall(s)", resp.tool_calls.len());
                });

                let calls = resp.tool_calls.clone();
                if let Some(extracted) = extract_inline_final_answer(&resp.text) {
                    if !is_placeholder_or_surrender_answer(&extracted, &cfg.question)
                        && best_fallback_candidate.is_none()
                    {
                        best_fallback_candidate =
                            Some((0, extracted, branch_name.clone(), None, false));
                    }
                }
                mmu.append_message(TurnMessage::assistant(resp.text.clone(), calls.clone()));

                if calls.is_empty() {
                    mmu.append_message(TurnMessage::user(
                        "[CloneOS Kernel] Emit a syscall (`sys_inspect`, `sys_exec`, `sys_api`, or `sys_submit`) to progress.",
                    ));
                    continue;
                }

                for call in calls {
                    match call.name.as_str() {
                        "sys_inspect" => {
                            let mut attached_img: Option<PathBuf> = None;
                            let out = if !self.bus.is_module_active("vfs_bio_aci") {
                                "[CloneOS VFS] Module 'vfs_bio_aci' is DETACHED; fall back to POSIX shell via `sys_exec`.".to_string()
                            } else {
                                let target = call.arguments["path"].as_str().unwrap_or(".");
                                let crop_opt = call.arguments["grid_crop"]
                                    .as_str()
                                    .and_then(parse_norm_crop);
                                let invert = call.arguments["invert"].as_bool().unwrap_or(false);
                                match resolve_syscall_path(
                                    target,
                                    &cfg.input_data_dir,
                                    &ws_path,
                                    &ssd_mounts,
                                    &self.bus,
                                ) {
                                    Ok(resolved) => match inspect_path(&resolved) {
                                        Ok(mut rep) => {
                                            self.bus.record_module_call("vfs_bio_aci", false);
                                            if rep.format.contains("Image") || crop_opt.is_some() {
                                                let grid_out = ws_path
                                                    .join(".swap")
                                                    .join(format!("grid_t{turn}.png"));
                                                if let Ok(grid_meta) = render_grid_or_crop(
                                                    &resolved, &grid_out, crop_opt, invert,
                                                ) {
                                                    rep.metadata["grid_overlay"] = grid_meta;
                                                    attached_img = Some(grid_out);
                                                }
                                            }
                                            serde_json::to_string_pretty(&rep)?
                                        }
                                        Err(e) => {
                                            self.bus.record_module_call("vfs_bio_aci", true);
                                            format!("sys_inspect error: {e}")
                                        }
                                    },
                                    Err(e) => {
                                        self.bus.record_module_call("vfs_bio_aci", true);
                                        format!("sys_inspect path confinement error: {e}")
                                    }
                                }
                            };
                            mmu.append_tool_observation_with_image(
                                &call.call_id,
                                &call.name,
                                &out,
                                attached_img,
                                sawtooth_enabled,
                            )?;
                        }
                        "sys_slice" => {
                            let out = if !self.bus.is_module_active("vfs_bio_aci") {
                                "[CloneOS VFS] Module 'vfs_bio_aci' is DETACHED; fall back to POSIX shell via `sys_exec`.".to_string()
                            } else {
                                let target = call.arguments["path"].as_str().unwrap_or("");
                                let region = call.arguments["region"].as_str();
                                let limit = call.arguments["limit"].as_u64().unwrap_or(25) as usize;
                                match resolve_syscall_path(
                                    target,
                                    &cfg.input_data_dir,
                                    &ws_path,
                                    &ssd_mounts,
                                    &self.bus,
                                ) {
                                    Ok(resolved) => match slice_records(&resolved, region, limit) {
                                        Ok(rows) => {
                                            self.bus.record_module_call("vfs_bio_aci", false);
                                            rows.join("\n")
                                        }
                                        Err(e) => {
                                            self.bus.record_module_call("vfs_bio_aci", true);
                                            format!("sys_slice error: {e}")
                                        }
                                    },
                                    Err(e) => {
                                        self.bus.record_module_call("vfs_bio_aci", true);
                                        format!("sys_slice path confinement error: {e}")
                                    }
                                }
                            };
                            mmu.append_tool_observation(
                                &call.call_id,
                                &call.name,
                                &out,
                                sawtooth_enabled,
                            )?;
                        }
                        "sys_exec" => {
                            let cmd_str = call.arguments["command"].as_str().unwrap_or("");
                            let bg = call.arguments["background"].as_bool().unwrap_or(false);
                            let exec_res = sandbox
                                .exec_in_branch(&branch_name, cmd_str, false, bg)
                                .await?;
                            if exec_res.timed_out_to_bg {
                                self.bus.update_proc(pid_worker, |p| {
                                    p.status = ProcStatus::SleepingBg;
                                });
                                self.bus.update_proc(pid_worker, |p| {
                                    p.status = ProcStatus::Running;
                                });
                            } else if exec_res.exit_code.unwrap_or(0) != 0 {
                                consecutive_faults += 1;
                            } else {
                                consecutive_faults = 0;
                            }
                            let header = format!(
                                "[exit_code={:?} | duration={}ms]\n{}",
                                exec_res.exit_code, exec_res.duration_ms, exec_res.combined_output
                            );
                            mmu.append_tool_observation(
                                &call.call_id,
                                &call.name,
                                &header,
                                sawtooth_enabled,
                            )?;
                        }
                        "sys_api" => {
                            let drv = call.arguments["driver"].as_str().unwrap_or("");
                            let ep = call.arguments["endpoint"].as_str();
                            let q = call.arguments["query"].as_str().unwrap_or("");
                            let u_expanded = if drv.eq_ignore_ascii_case("ucsc") {
                                expand_ucsc_bed_batch_query(
                                    q,
                                    &cfg.input_data_dir,
                                    &ws_path,
                                    &ssd_mounts,
                                    &self.bus,
                                )
                            } else {
                                Ok(None)
                            };
                            let out = match u_expanded {
                                Err(e) => format!("{e}"),
                                Ok(expanded_opt) => {
                                    let (eff_ep, eff_q) = match &expanded_opt {
                                        Some(eq) => (Some("batch_sequence"), eq.as_str()),
                                        None => (ep, q),
                                    };
                                    match self
                                        .api_gateway
                                        .query_driver(&self.bus, pid_worker, drv, eff_ep, eff_q)
                                        .await
                                    {
                                        Ok(val) => {
                                            let mut compact = if sawtooth_enabled {
                                                mmu.offload_api_payload(drv, &val)?
                                            } else {
                                                val.clone()
                                            };
                                            if drv.eq_ignore_ascii_case("ucsc")
                                                && val.get("sequences").is_some()
                                                && compact
                                                    .get("cloneos_offloaded_artifact")
                                                    .is_none()
                                            {
                                                let dest = ws_path
                                                    .join("artifacts")
                                                    .join(format!("api_ucsc_t{turn}.json"));
                                                if let Ok(pretty) =
                                                    serde_json::to_string_pretty(&val)
                                                {
                                                    if fs::write(&dest, pretty.as_bytes()).is_ok() {
                                                        compact["saved_artifact"] =
                                                            json!(dest.display().to_string());
                                                    }
                                                }
                                            }
                                            serde_json::to_string_pretty(&compact)?
                                        }
                                        Err(e) => format!("{e}"),
                                    }
                                }
                            };
                            mmu.append_tool_observation(
                                &call.call_id,
                                &call.name,
                                &out,
                                sawtooth_enabled,
                            )?;
                        }
                        "sys_clone" => {
                            let role = call.arguments["role"].as_str().unwrap_or("scout");
                            let brief = call.arguments["brief"].as_str().unwrap_or("");
                            let fork_ctx = if role == "blind_auditor" {
                                false
                            } else {
                                call.arguments["fork_context"].as_bool().unwrap_or(false)
                            };
                            let sub_pid = self.bus.spawn_proc(
                                pid_worker,
                                format!("Sub-{role}"),
                                true,
                                fork_ctx,
                                &branch_name,
                                1,
                            );

                            let sub_output = if role == "scout"
                                && self.bus.is_module_active("vfs_bio_aci")
                            {
                                let rep = inspect_path(&cfg.input_data_dir)
                                    .map(|r| serde_json::to_string_pretty(&r).unwrap_or_default())
                                    .unwrap_or_else(|e| format!("Scout error: {e}"));
                                format!("[Sub-Scout PID {sub_pid}]\n{rep}")
                            } else {
                                let sub_msgs = if fork_ctx {
                                    let mut cloned = mmu.messages().to_vec();
                                    cloned.push(TurnMessage::user(format!(
                                        "[Sub-Process `{role}` Brief]\n{brief}"
                                    )));
                                    cloned
                                } else {
                                    vec![TurnMessage::user(format!(
                                        "## Isolated `{role}` Sub-Process (`fork_context=false`)\n\
                                         Question: {}\nDataManifest:\n{}\nBrief:\n{brief}",
                                        cfg.question, data_manifest_json
                                    ))]
                                };
                                match llm
                                    .complete(
                                        "You are an isolated CloneOS child process. Provide a concise (<400 token) technical report.",
                                        &json!([]),
                                        &sub_msgs,
                                    )
                                    .await
                                {
                                    Ok(sub_resp) => {
                                        accumulate_episode_usage(
                                            &mut episode_accounting,
                                            sub_resp.usage.input_tokens,
                                            sub_resp.usage.cached_read_tokens,
                                            sub_resp.usage.cache_write_tokens,
                                            sub_resp.usage.output_tokens,
                                        );
                                        self.bus.update_proc(sub_pid, |p| {
                                            p.tokens_used += sub_resp.usage.input_tokens
                                                + sub_resp.usage.output_tokens;
                                            p.cached_tokens_read +=
                                                sub_resp.usage.cached_read_tokens;
                                        });
                                        format!("[Sub-Process PID {sub_pid} ({role})]\n{}", sub_resp.text)
                                    }
                                    Err(_) => format!(
                                        "[Sub-Process PID {sub_pid} ({role})] Recorded isolated brief."
                                    ),
                                }
                            };

                            let preview_brief = truncate_utf8_chars(brief, 42);
                            self.bus.update_proc(sub_pid, |p| {
                                p.turn = 1;
                                p.status = ProcStatus::ExitedOk;
                                p.last_activity = format!("Completed sub-brief: {preview_brief}");
                            });
                            mmu.append_tool_observation(
                                &call.call_id,
                                &call.name,
                                &sub_output,
                                sawtooth_enabled,
                            )?;
                        }
                        "sys_submit" => {
                            hypothesis_trials_count += 1;
                            let ans = call.arguments["answer"]
                                .as_str()
                                .unwrap_or_default()
                                .to_string();
                            let script_rel = call.arguments["producer_script"]
                                .as_str()
                                .unwrap_or_default()
                                .to_string();
                            let arts: Vec<PathBuf> = call.arguments["evidence_artifacts"]
                                .as_array()
                                .map(|a| {
                                    a.iter()
                                        .filter_map(|v| v.as_str().map(PathBuf::from))
                                        .collect()
                                })
                                .unwrap_or_default();

                            let candidate = SubmissionCandidate {
                                question: cfg.question.clone(),
                                answer: ans.clone(),
                                workspace_dir: ws_path.clone(),
                                producer_script: PathBuf::from(&script_rel),
                                evidence_artifacts: arts.clone(),
                                input_files: input_files.clone(),
                                expected_donor_count: scout_donor_count,
                                expected_sample_count: scout_sample_count,
                            };

                            // === GATE 1: RING 0 DETERMINISTIC BIOFAULT VERIFIER ===
                            let verdict = evaluate_ring0_gate(&self.bus, pid_worker, &candidate);
                            if !ans.trim().is_empty()
                                && !is_placeholder_or_surrender_answer(&ans, &cfg.question)
                            {
                                let rank = if verdict.passed { 2u8 } else { 1u8 };
                                let should_update = match &best_fallback_candidate {
                                    None => true,
                                    Some((prev_rank, _, _, _, _)) => rank >= *prev_rank,
                                };
                                if should_update {
                                    best_fallback_candidate = Some((
                                        rank,
                                        ans.clone(),
                                        branch_name.clone(),
                                        Some(script_rel.clone()),
                                        verdict.passed,
                                    ));
                                }
                            }
                            if !verdict.passed {
                                total_traps_caught += verdict.violations.len() as u32;
                                consecutive_faults += 1;
                                branch_submit_rejections += 1;
                                self.bus.update_proc(pid_worker, |p| {
                                    p.status = ProcStatus::TrappedBioFault;
                                    p.last_activity =
                                        format!("TRAP: {}", verdict.violations[0].signal);
                                });

                                let trap_report =
                                    serde_json::to_string_pretty(&verdict.violations)?;
                                for v in &verdict.violations {
                                    mmu.ledger.record_dead_end(
                                        format!("Submission `{ans}` via `{script_rel}`"),
                                        v.message.clone(),
                                        v.remediation_hint.clone(),
                                    );
                                    shared_dead_ends.push((
                                        format!("Branch `{branch_name}` attempt `{script_rel}`"),
                                        v.message.clone(),
                                        v.remediation_hint.clone(),
                                    ));
                                }

                                mmu.append_tool_observation(
                                    &call.call_id,
                                    &call.name,
                                    &format!(
                                        "[RING 0 KERNEL TRAP — SUBMISSION BLOCKED]\n\
                                         Fix the following deterministic BioFault(s) and resubmit:\n{trap_report}"
                                    ),
                                    sawtooth_enabled,
                                )?;
                                self.bus
                                    .update_proc(pid_worker, |p| p.status = ProcStatus::Running);
                                continue;
                            }
                            approved_ring0 = true;

                            // Sync verified facts back to shared kernel table
                            for (fk, fv) in &mmu.ledger.verified_facts {
                                shared_facts.insert(fk.clone(), fv.clone());
                            }

                            // === GATE 2: PID N BLIND SCIENTIFIC AUDITOR (fork_context = false, fail-closed) ===
                            if self.bus.is_module_active("auditor_blind") {
                                let pid_auditor = self.bus.spawn_proc(
                                    pid_orch,
                                    "Blind-Auditor",
                                    true,
                                    false, // STRICT fork_context = false!
                                    &branch_name,
                                    1,
                                );
                                self.bus
                                    .update_proc(pid_auditor, |p| p.status = ProcStatus::Auditing);

                                let script_src = resolve_confined_workspace_path(
                                    &ws_path,
                                    Path::new(&script_rel),
                                )
                                .ok()
                                .and_then(|p| fs::read_to_string(p).ok())
                                .unwrap_or_default();
                                let mut art_digests = Vec::new();
                                for a in arts.iter().take(3) {
                                    if let Ok(full) = resolve_confined_workspace_path(&ws_path, a) {
                                        if let Ok(raw_bytes) = fs::read(&full) {
                                            if !raw_bytes.iter().take(512).any(|&b| b == 0) {
                                                let txt = String::from_utf8_lossy(&raw_bytes);
                                                let excerpt = truncate_utf8_chars(&txt, 2_000);
                                                if !excerpt.trim().is_empty() {
                                                    art_digests.push(format!(
                                                        "### Artifact `{}` ({} bytes)\n```\n{}\n```",
                                                        a.display(),
                                                        raw_bytes.len(),
                                                        excerpt
                                                    ));
                                                }
                                            } else if let Ok(rep) = inspect_path(&full) {
                                                art_digests.push(format!(
                                                    "### Artifact `{}` (Binary Bio-ACI metadata, {} bytes)\n{}",
                                                    a.display(),
                                                    raw_bytes.len(),
                                                    serde_json::to_string_pretty(&rep)?
                                                ));
                                            }
                                        }
                                    }
                                }

                                let manifest_digest =
                                    truncate_utf8_chars(&data_manifest_json, 1_800);
                                let script_digest = truncate_utf8_chars(&script_src, 6_000);
                                let audit_prompt = BlindAuditorModule::build_isolated_audit_prompt(
                                    &cfg.question,
                                    &manifest_digest,
                                    &script_digest,
                                    &ans,
                                    &art_digests,
                                    hypothesis_trials_count,
                                );

                                let audit_resp = llm
                                    .complete(
                                        BlindAuditorModule::system_prompt(),
                                        &json!([]),
                                        &[TurnMessage::user(audit_prompt)],
                                    )
                                    .await?;

                                accumulate_episode_usage(
                                    &mut episode_accounting,
                                    audit_resp.usage.input_tokens,
                                    audit_resp.usage.cached_read_tokens,
                                    audit_resp.usage.cache_write_tokens,
                                    audit_resp.usage.output_tokens,
                                );
                                let aud_cost = estimate_turn_cost_usd(
                                    audit_resp.usage.input_tokens,
                                    audit_resp.usage.cached_read_tokens,
                                    audit_resp.usage.cache_write_tokens,
                                    audit_resp.usage.output_tokens,
                                );

                                // Fail-closed: requires explicit `VERDICT: APPROVE` and zero `VERDICT: REJECT`!
                                let approved =
                                    BlindAuditorModule::parse_verdict_approved(&audit_resp.text);
                                let rejected = !approved;
                                self.bus.record_module_call("auditor_blind", rejected);

                                if rejected {
                                    consecutive_faults += 1;
                                    branch_submit_rejections += 1;
                                    self.bus.update_proc(pid_auditor, |p| {
                                        p.turn = 1;
                                        p.tokens_used += audit_resp.usage.input_tokens
                                            + audit_resp.usage.output_tokens;
                                        p.cached_tokens_read += audit_resp.usage.cached_read_tokens;
                                        p.estimated_cost_usd += aud_cost;
                                        p.status = ProcStatus::ExitedOk;
                                        p.last_activity = "VERDICT: REJECT".into();
                                    });
                                    self.bus.update_proc(pid_worker, |p| {
                                        p.status = ProcStatus::RejectedByAudit;
                                    });
                                    self.bus.emit_event(
                                        "auditor",
                                        EventLevel::Warn,
                                        "AUDIT_REJECT",
                                        Some(pid_auditor),
                                        format!(
                                            "Blind Auditor rejected candidate answer: {}",
                                            truncate_utf8_chars(&audit_resp.text, 220)
                                        ),
                                        json!({ "branch": branch_name, "trials": hypothesis_trials_count }),
                                    );
                                    mmu.ledger.record_dead_end(
                                        format!("Candidate `{ans}`"),
                                        audit_resp.text.clone(),
                                        "Address Blind Auditor critique with empirical control",
                                    );
                                    shared_dead_ends.push((
                                        format!("Candidate `{ans}`"),
                                        audit_resp.text.clone(),
                                        "Address Blind Auditor critique with empirical control"
                                            .into(),
                                    ));
                                    mmu.append_tool_observation(
                                        &call.call_id,
                                        &call.name,
                                        &format!(
                                            "[BLIND AUDITOR (`fork_context=false`) REJECTED SUBMISSION]\n{}\n\
                                             Revise methodology/controls and resubmit.",
                                            audit_resp.text
                                        ),
                                        sawtooth_enabled,
                                    )?;
                                    self.bus.update_proc(pid_worker, |p| {
                                        p.status = ProcStatus::Running;
                                    });
                                    continue;
                                }

                                approved_auditor = true;
                                self.bus.update_proc(pid_auditor, |p| {
                                    p.turn = 1;
                                    p.tokens_used += audit_resp.usage.input_tokens
                                        + audit_resp.usage.output_tokens;
                                    p.cached_tokens_read += audit_resp.usage.cached_read_tokens;
                                    p.estimated_cost_usd += aud_cost;
                                    p.status = ProcStatus::ExitedOk;
                                    p.last_activity = "VERDICT: APPROVE".into();
                                });
                            } else {
                                approved_auditor = true;
                            }

                            final_answer = ans;
                            winning_branch = branch_name.clone();
                            winning_script = Some(script_rel);
                            branch_succeeded = true;
                            break;
                        }
                        other => {
                            mmu.append_tool_observation(
                                &call.call_id,
                                &call.name,
                                &format!("Unknown syscall: {other}"),
                                sawtooth_enabled,
                            )?;
                        }
                    }
                }

                if branch_succeeded {
                    self.bus.update_proc(pid_worker, |p| {
                        p.status = ProcStatus::ExitedOk;
                        p.last_activity = "Submission verified & approved".into();
                    });
                    break;
                }

                // Escalate after 3 consecutive faults or 3 rejected submissions in a branch -> fresh `_seed` CoW clone!
                if adaptive_cloning
                    && (consecutive_faults >= 3 || branch_submit_rejections >= 3)
                    && branch_idx + 1 < max_branches
                {
                    self.bus.update_proc(pid_worker, |p| {
                        p.status = ProcStatus::KilledDeadEnd;
                        p.last_activity =
                            "Killed after 3 faults/rejections; spawning CoW sibling clone".into();
                    });
                    break;
                }
            }

            if branch_succeeded {
                break;
            }
        }

        if final_answer.is_empty() {
            if let Some((rank, fb_ans, fb_branch, fb_script, fb_ring0)) = best_fallback_candidate {
                self.bus.emit_event(
                    "kernel",
                    EventLevel::Warn,
                    "KERN_FALLBACK_CANDIDATE",
                    Some(pid_orch),
                    format!(
                        "Turn budget exhausted; returning highest-ranked candidate (rank={rank}, ring0={fb_ring0}) from branch '{fb_branch}'"
                    ),
                    json!({ "rank": rank, "branch": fb_branch, "ring0_passed": fb_ring0 }),
                );
                final_answer = fb_ans;
                winning_branch = fb_branch;
                winning_script = fb_script;
                approved_ring0 = fb_ring0;
                approved_auditor = false;
            } else {
                return Err(anyhow!(
                    "Episode exhausted turns/branches without producing any candidate answer"
                ));
            }
        }

        let ep_hit_pct = (episode_accounting.cache_hit_rate_pct() * 10.0).round() / 10.0;
        let ep_savings_pct =
            (episode_accounting.estimated_cost_savings_pct() * 10.0).round() / 10.0;

        self.bus.update_proc(pid_orch, |p| {
            p.status = ProcStatus::ExitedOk;
            p.last_activity = format!("Completed -> winning branch '{winning_branch}'");
        });
        self.bus.set_io_telemetry(json!({
            "background_jobs": sandbox.list_background_jobs(),
            "mounted_ssds": ssd_mounts.iter().map(|(h, mp)| json!({"host": h, "mount_point": mp})).collect::<Vec<_>>(),
        }));
        let proc_snapshot = self.bus.full_snapshot();
        self.bus.sync_proc_fs()?;

        Ok(EpisodeResult {
            task_id: cfg.task_id.clone(),
            final_answer,
            approved_by_ring0: approved_ring0,
            approved_by_blind_auditor: approved_auditor,
            winning_branch,
            producer_script: winning_script,
            total_turns: total_turns_used,
            traps_caught_and_recovered: total_traps_caught,
            cow_branches_spawned,
            kv_cache_hit_pct: ep_hit_pct,
            estimated_cost_savings_pct: ep_savings_pct,
            proc_snapshot,
        })
    }
}

fn accumulate_episode_usage(
    acc: &mut KvCacheAccounting,
    input_tokens: u64,
    cached_read: u64,
    cache_write: u64,
    output_tokens: u64,
) {
    acc.turns += 1;
    acc.total_input_tokens += input_tokens;
    acc.cached_read_tokens += cached_read;
    acc.cache_write_tokens += cache_write;
    acc.uncached_input_tokens += input_tokens.saturating_sub(cached_read + cache_write);
    acc.output_tokens += output_tokens;
}

fn collect_input_files(dir: &Path) -> Vec<PathBuf> {
    let mut files = Vec::new();
    for entry in WalkDir::new(dir).max_depth(3).into_iter().flatten() {
        if entry.file_type().is_file() {
            files.push(entry.path().to_path_buf());
        }
    }
    files
}

fn normalize_no_parent_escape(base: &Path, rel: &Path) -> Result<PathBuf> {
    let mut out = base.to_path_buf();
    for comp in rel.components() {
        match comp {
            Component::Normal(seg) => out.push(seg),
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(anyhow!(
                    "Disallowed path traversal component in '{}'",
                    rel.display()
                ));
            }
        }
    }
    Ok(out)
}

/// Confines `sys_inspect` / `sys_slice` strictly to `/data/input`, `/workspace`, or mounted `/mnt/db/*` SSDs.
fn resolve_syscall_path(
    raw: &str,
    input_dir: &Path,
    ws_dir: &Path,
    ssd_mounts: &[(PathBuf, String)],
    bus: &KernelBus,
) -> Result<PathBuf> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed == "." || trimmed == "/data/input" {
        return Ok(input_dir.to_path_buf());
    }
    if trimmed == "/workspace" {
        return Ok(ws_dir.to_path_buf());
    }
    if let Some(rel) = trimmed.strip_prefix("/data/input/") {
        return normalize_no_parent_escape(input_dir, Path::new(rel));
    }
    if let Some(rel) = trimmed.strip_prefix("/workspace/") {
        return normalize_no_parent_escape(ws_dir, Path::new(rel));
    }
    for (host_dir, mp) in ssd_mounts {
        if trimmed == mp {
            return Ok(host_dir.clone());
        }
        let prefix = format!("{}/", mp.trim_end_matches('/'));
        if let Some(rel) = trimmed.strip_prefix(&prefix) {
            for m in bus.lsmod() {
                if m.slot == ModuleSlot::Ssd
                    && m.telemetry.get("mount_point").and_then(|v| v.as_str()) == Some(mp.as_str())
                {
                    bus.record_module_call(&m.id, false);
                }
            }
            return normalize_no_parent_escape(host_dir, Path::new(rel));
        }
    }

    let p = Path::new(trimmed);
    if p.is_absolute() {
        let in_canon = fs::canonicalize(input_dir).unwrap_or_else(|_| input_dir.to_path_buf());
        let ws_canon = fs::canonicalize(ws_dir).unwrap_or_else(|_| ws_dir.to_path_buf());
        let p_canon = fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf());
        if p_canon.starts_with(&in_canon) || p.starts_with(input_dir) {
            return Ok(p.to_path_buf());
        }
        if p_canon.starts_with(&ws_canon) || p.starts_with(ws_dir) {
            return Ok(p.to_path_buf());
        }
        return Err(anyhow!(
            "Absolute path '{}' is outside `/data/input`, `/workspace`, and `/mnt/db/*`",
            trimmed
        ));
    }

    let cand_ws = normalize_no_parent_escape(ws_dir, p)?;
    if cand_ws.exists() {
        return Ok(cand_ws);
    }
    normalize_no_parent_escape(input_dir, p)
}

/// Expands a kernel VFS BED-to-UCSC batch query such as
/// `genome=hg38;bed=/data/input/peaks_file.bed;top=30;window=150`
/// into an exact newline-delimited `genome=...\nchr:start-end...` payload with zero
/// mental-arithmetic coordinate error.
fn expand_ucsc_bed_batch_query(
    raw_query: &str,
    input_dir: &Path,
    ws_dir: &Path,
    ssd_mounts: &[(PathBuf, String)],
    bus: &KernelBus,
) -> Result<Option<String>> {
    if !raw_query.to_ascii_lowercase().contains("bed=") {
        return Ok(None);
    }

    let mut genome = String::from("hg38");
    let mut bed_path: Option<String> = None;
    let mut top_n: usize = 30;
    let mut window_opt: Option<u64> = None;

    for raw_tok in raw_query.split([';', '\n', '\r']) {
        for sub_tok in raw_tok.split_whitespace() {
            let Some((k_raw, v_raw)) = sub_tok.split_once('=') else {
                continue;
            };
            let k = k_raw.trim().to_ascii_lowercase();
            let v = v_raw.trim().trim_matches(['"', '\'', '`']);
            match k.as_str() {
                "bed" if !v.is_empty() => bed_path = Some(v.to_string()),
                "genome" if !v.is_empty() => genome = v.to_string(),
                "top" => {
                    if let Ok(n) = v.parse::<usize>() {
                        top_n = n.clamp(1, 40);
                    }
                }
                "window" => {
                    if let Ok(w) = v.parse::<u64>() {
                        window_opt = Some(w.clamp(20, 2_000));
                    }
                }
                _ => {}
            }
        }
    }

    let Some(bed_rel) = bed_path else {
        return Ok(None);
    };
    let resolved = resolve_syscall_path(&bed_rel, input_dir, ws_dir, ssd_mounts, bus)?;
    let contents = fs::read_to_string(&resolved)
        .map_err(|e| anyhow!("Failed to read BED file '{}': {e}", resolved.display()))?;

    struct BedRow {
        chrom: String,
        start: u64,
        end: u64,
        rank_score: f64,
        summit_offset: Option<u64>,
        orig_idx: usize,
    }

    let mut rows = Vec::new();
    for (orig_idx, line) in contents.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty()
            || trimmed.starts_with('#')
            || trimmed.starts_with("track ")
            || trimmed.starts_with("track\t")
            || trimmed.starts_with("browser ")
            || trimmed.starts_with("browser\t")
        {
            continue;
        }
        let cols: Vec<&str> = trimmed.split_whitespace().collect();
        if cols.len() < 3 {
            continue;
        }
        let (Ok(start), Ok(end)) = (cols[1].parse::<u64>(), cols[2].parse::<u64>()) else {
            continue;
        };
        if start >= end {
            continue;
        }
        let raw_chrom = cols[0];
        let chrom = if raw_chrom.len() >= 3 && raw_chrom[..3].eq_ignore_ascii_case("chr") {
            format!("chr{}", &raw_chrom[3..])
        } else {
            format!("chr{raw_chrom}")
        };
        let rank_score = cols
            .get(6)
            .and_then(|s| s.parse::<f64>().ok())
            .filter(|v| v.is_finite())
            .or_else(|| {
                cols.get(4)
                    .and_then(|s| s.parse::<f64>().ok())
                    .filter(|v| v.is_finite())
            })
            .unwrap_or(0.0);
        let summit_offset = cols
            .get(9)
            .and_then(|s| s.parse::<i64>().ok())
            .and_then(|off| {
                if off >= 0 && (off as u64) < (end - start) {
                    Some(off as u64)
                } else {
                    None
                }
            });
        rows.push(BedRow {
            chrom,
            start,
            end,
            rank_score,
            summit_offset,
            orig_idx,
        });
    }

    if rows.is_empty() {
        return Err(anyhow!(
            "No valid BED intervals found in '{}'",
            resolved.display()
        ));
    }

    let total_rows = rows.len();
    rows.sort_by(|a, b| {
        b.rank_score
            .total_cmp(&a.rank_score)
            .then_with(|| a.orig_idx.cmp(&b.orig_idx))
    });

    let use_summit_window = window_opt.is_some() || total_rows > 40;
    let w = window_opt.unwrap_or(150);
    let mut seen = BTreeSet::new();
    let mut out_lines = Vec::new();
    for row in rows {
        let (ws_coord, we_coord) = if use_summit_window {
            let center = row
                .summit_offset
                .map(|off| row.start + off)
                .unwrap_or_else(|| row.start + (row.end - row.start) / 2);
            let s = center.saturating_sub(w / 2);
            (s, s + w)
        } else {
            (row.start, row.end)
        };
        if seen.insert((row.chrom.clone(), ws_coord, we_coord)) {
            out_lines.push(format!("{}:{}-{}", row.chrom, ws_coord, we_coord));
            if out_lines.len() >= top_n {
                break;
            }
        }
    }

    Ok(Some(format!("genome={genome}\n{}", out_lines.join("\n"))))
}

fn parse_norm_crop(raw: &str) -> Option<[f32; 4]> {
    let v: Vec<f32> = raw
        .split(',')
        .filter_map(|x| x.trim().parse::<f32>().ok())
        .collect();
    if v.len() == 4 {
        Some([v[0], v[1], v[2], v[3]])
    } else {
        None
    }
}

fn extract_inline_final_answer(text: &str) -> Option<String> {
    for line in text.lines().rev() {
        let trimmed = line.trim();
        let lower = trimmed.to_ascii_lowercase();
        if let Some(idx) = lower.find("final answer:") {
            let val = trimmed[idx + "final answer:".len()..].trim();
            if !val.is_empty() {
                return Some(val.to_string());
            }
        }
    }
    None
}

fn build_minimal_worker_system_prompt() -> String {
    String::from(
        "You are a bioinformatics research assistant inside an isolated sandbox.\n\
         Analyze the input files in the data directory using shell/Python tools and answer the scientific question accurately.\n\
         Save any script under `scripts/`, write supporting output to `artifacts/`, and submit your concise final answer via `sys_submit`."
    )
}

fn build_worker_system_prompt() -> String {
    String::from(
        "# CloneOS Ring-3 Bioinformatics Kernel & Bio-Userland Reference Manual\n\n\
         You are a CloneOS Ring-3 Bioinformatics Worker Process executing inside an isolated Copy-on-Write (CoW)\n\
         branch workspace under the CloneOS Pure-Rust Microkernel. In benchmark and discovery workloads, input datasets\n\
         routinely scrub sample labels, organism annotations, host names, or regulator columns to prevent trivial string\n\
         lookup. You MUST solve every task through reproducible computational analysis, out-of-core data inspection,\n\
         sequence/functional database queries, and strict statistical controls.\n\n\
         ================================================================================\n\
         1. KERNEL ARCHITECTURE, COW WORKSPACE & VIRTUAL FILESYSTEM MOUNTS\n\
         ================================================================================\n\
         - `/data/input` (Read-Only `:ro`): Task input files. Never attempt to write into `/data/input`. Read-only\n\
           symlinks/mounts guarantee bit-identical reproducibility across CoW sibling branches.\n\
         - `/workspace` (Read-Write CoW Branch): Your isolated branch directory (`branches/main` or `branches/clone_N`).\n\
           Store ALL executable analysis scripts in `/workspace/scripts/` (e.g. `scripts/analyze.py`) and ALL generated\n\
           tables, JSON caches, plots, and verification digests in `/workspace/artifacts/` (e.g. `artifacts/summary.txt`).\n\
           Intermediate temporary logs and offloaded stdout live in `/workspace/.swap/`.\n\
         - `/mnt/db/*` (Read-Only Local Reference Cartridges when mounted): Pre-mounted local reference indices such as\n\
           `/mnt/db/bionty-core`, `/mnt/db/mash-refseq`, and `/mnt/db/swissprot-diamond`.\n\
         - Exact Syscall ABI (6 static syscalls):\n\
           1. `sys_inspect(path, grid_crop?, invert?)`: Out-of-core Bio-ACI structural metadata inspector & visual grid\n\
              slicer (<1,200 tokens per report). Use BEFORE running heavy scripts or reading large files.\n\
           2. `sys_slice(path, region?, limit?)`: Stream bounded slices (<=100 rows or exact genomic intervals such as\n\
              `chr17:7668402-7687550`) from indexed/tabular/sequence files without loading entire files into RAM.\n\
           3. `sys_exec(command, background?)`: Run Python/R/Bash commands inside `/workspace` with `set -euo pipefail`.\n\
              Stdout exceeding 12 KiB is auto-swapped to disk with a head+tail preview. Long jobs auto-background and\n\
              notify via `[CloneOS SIGCHLD]`.\n\
           4. `sys_api(driver, endpoint?, query)`: Query firewall-governed biological API NIC drivers. Responses >4 KiB\n\
              are persisted directly to `/workspace/artifacts/api_<driver>_<hash>.json` so your Python scripts can parse\n\
              the complete JSON payload deterministically on disk.\n\
           5. `sys_clone(role, brief, fork_context?)`: Spawn an isolated helper (`scout` for read-only exploration,\n\
              `hypothesis_worker` for a clean CoW branch, or `blind_auditor` for pre-submission methodological review).\n\
           6. `sys_submit(answer, producer_script, evidence_artifacts)`: Submit your final answer together with its\n\
              reproducible script path and verified artifact paths through Ring 0 BioFault traps and Ring 1 Blind Auditor.\n\n\
         ================================================================================\n\
         2. BIO-ACI OUT-OF-CORE INSPECTION & MULTIMODAL VISUAL INSPECTION\n\
         ================================================================================\n\
         - Never run `cat`, `xxd`, or unfiltered dumps on `.bam`, `.h5ad`, `.mtx`, `.parquet`, `.mzML`, `.cif`, `.pdb`, or\n\
           multi-megabyte `.fastq`/`.fasta`/`.vcf` files. Always inspect the `Bio-Scout DataManifest` first and use\n\
           `sys_inspect` / `sys_slice` for targeted inspection.\n\
         - `Bio-ACI` automatically summarizes:\n\
           * FASTA/FASTQ: sequence count, base/residue alphabet, read lengths, header anonymity.\n\
           * PDB/mmCIF: macromolecular chains (`A..Z`), residue counts, standard `ATOM` AND modified polymer `HETATM`\n\
             residues (`MSE`->`M`, `TPO`->`T`, `SEP`->`S`, `PTR`->`Y`, `HYP`->`P`, `CSO`/`SEC`->`C`, `KCX`/`MLY`->`K`), and\n\
             ready-to-BLAST chain amino acid sequences in `chain_sequences_preview`.\n\
           * BED/GTF/GFF/VCF/BAM: coordinate indexing (`0-based` vs `1-based`), chromosome/contig prefix style\n\
             (`chr-prefixed` vs `bare`), sample/genotype columns, and contig length distributions.\n\
           * TSV/CSV/h5ad/MTX: column names, matrix scale state (`RawIntegerCounts`, `LogNormalizedFloats`,\n\
             `LinearNormalizedAbundance`, `SignedCenteredFloats`), donor vs cell multiplicity, and missingness.\n\
         - Scientific Figures, Gels, Western Blots & Microscopy (`.png`, `.jpg`, `.tiff`):\n\
           * Always inspect with `sys_inspect(path)` first; use `grid_crop=\"x1,y1,x2,y2\"` (normalized `0.0..1.0`) to\n\
             zoom into specific lanes, axis ticks, labels, or bands with a 10% ruler overlay, and set `invert=true` on\n\
             dark-background fluorescence/ethidium-bromide gels so faint bands and text become crisp.\n\n\
         ================================================================================\n\
         3. BIO-API NIC DRIVER REFERENCE & FIREWALL GOVERNANCE\n\
         ================================================================================\n\
         Under `benchmark-biomystery` firewall mode, study-leakage literature/study databases (`openalex`, `europepmc`,\n\
         `chembl`, `opentargets`, `ncbi:pubmed`, `ncbi:gds`) and `GSE*/GSM*/PRJNA*/SRP*/ERR*/SRR*` study accession\n\
         lookups are blocked (`EACCES`). Use ONLY mechanistic sequence, molecular, genome, and reference ontology NICs:\n\
         - `blast`: Sequence homology search (`blastn` for DNA/RNA >=12 nt against NCBI `nt`; `blastp` for proteins >=12 aa\n\
           which defaults to fast curated `uniprotkb_swissprot` via EMBL-EBI [`~10s`] with automatic NCBI fallback, or\n\
           `blastp:nr` / `blastx` / `tblastn`). Returns `rid`, `top_organisms` consensus counts (from `OS=`, `[Organism]`,\n\
           and `blastn` headers), `top_accessions`, and `report_excerpt`. Check `artifacts/api_blast_*.json` when saved.\n\
         - `enrichr`: MaayanLab Enrichr over-representation analysis (ORA). Pass newline-separated unique gene symbols\n\
           in `query` (up to 2,000 genes) and comma-separated library names in `endpoint`, e.g.:\n\
           * miRNAs: `miRTarBase_2017,TargetScan_microRNA_2017`\n\
           * Transcription factors: `ENCODE_and_ChEA_Consensus_TFs_from_ChIP-X,ChEA_2022,TRRUST_Transcription_Factors_2019`\n\
           * Pathways & GO: `KEGG_2021_Human,Reactome_2022,GO_Biological_Process_2023,WikiPathway_2023_Human`\n\
           * Cell types & tissues: `CellMarker_Augmented_2021,Tabula_Sapiens,Azimuth_Cell_Types_2021`\n\
           Results are pre-sorted by `(adj_p_value ascending, combined_score descending)`.\n\
         - `ucsc`: UCSC Genome Browser REST (`endpoint=\"batch_sequence\"` fetches up to **40** peak/summit DNA windows in\n\
           ONE call and persists them to `artifacts/api_ucsc_*.json`; pass\n\
           `query=\"genome=hg38;bed=/data/input/<file.bed>;top=30;window=150\"` so the CloneOS kernel VFS expands top\n\
           `signalValue`/`score`-ranked BED summit windows with ZERO coordinate arithmetic error, or pass explicit\n\
           `genome=hg38\\nchr1:100000-100150\\n...`, or single-region `getData/sequence` / `getData/track`).\n\
         - `ncbi`: E-utilities (`endpoint=\"gene\"` or `\"taxonomy\"` or `\"protein\"` or `\"nucleotide\"`) returning `esearch`\n\
           IDs enriched automatically with `esummary` gene symbols/descriptions.\n\
         - `ensembl`: Ensembl REST (`endpoint=\"lookup/symbol/homo_sapiens\"`, `\"overlap/region/human\"`, etc.).\n\
         - `uniprot`: UniProtKB JSON search for protein families, domains, isoforms, and organism taxonomy.\n\
         - `mygene`: MyGene.info v3 identifier mapping (`Entrez` <-> `Ensembl` <-> `HGNC symbol`, human/mouse).\n\
         - `pdb`: RCSB PDB core entry API (strictly when querying a specific known PDB identifier).\n\n\
         ================================================================================\n\
         4. COMPUTATIONAL BIOLOGY MODALITY PROTOCOLS\n\
         ================================================================================\n\
         Follow these discipline-specific protocols instead of guessing:\n\n\
         ### A. Macromolecular 3D Structures (`.cif` / `.pdb`)\n\
         - Scrubbed structures frequently strip or falsify `_entity_src_gen` / `SOURCE` headers (`synthetic construct`,\n\
           `Escherichia coli`). NEVER rely on expression/cloning host tags when asked for the biological organism.\n\
         - Extract all unique polymer protein/nucleic-acid sequences directly from coordinates (via `Bio-Scout` preview,\n\
           `gemmi`, or `Bio.PDB`, preserving canonical substitutions for modified `HETATM` residues like `TPO`/`SEP`/`MSE`).\n\
         - Query `sys_api(driver=\"blast\", endpoint=\"blastp:swissprot\", query=\"<chain_seq>\")` (and `blastp` on `nr` if\n\
           needed) across multiple distinct chains if heteromeric.\n\
         - Require high-identity alignments (typically >= 95-100% identity across full chain length) and consensus in\n\
           `top_organisms` to pinpoint exact species nomenclature (e.g., distinguishing `Homo sapiens` vs `Mus musculus`\n\
           even on 98% conserved kinases by checking exact residue substitutions).\n\n\
         ### B. Sequence Taxonomy, Amplicons & Multi-Sample Metagenomics (`.fasta` / `.fastq`)\n\
         - Single-genome or long-contig FASTA (`length >= 10,000 bp`, e.g., assembled bacterial genome): NEVER slice only\n\
           a short (<1,000 bp) conserved 16S rRNA fragment, which produces unresolved `Genus sp.` ties across sister\n\
           species (rejected by `SIGBIO_FMT` when a species binomial is asked). Instead, extract two 3,000–4,000 bp\n\
           chromosomal/coding windows (`seq[10_000:13_500]` and `seq[len//2 : len//2+3_500]`) and run `blastn` (`nt`)\n\
           to obtain unambiguous species binomial nomenclature (`Genus species`).\n\
         - Multi-sample collections (`N > 1` files such as `1.fasta..N.fasta`):\n\
           * NEVER assume `group_count = file_count`, and NEVER hardcode invented host or tissue names!\n\
           * Build a quantitative sample-by-feature abundance matrix across ALL files simultaneously: exact unique reads /\n\
             ASVs plus k-mer profiles (`k=5..8` or minimizers) weighted by read counts.\n\
           * Compute pairwise beta-diversity matrices (Jaccard, Bray-Curtis, Jensen-Shannon divergence, and cosine\n\
             distance) across all `N` files, normalize or rarefy if read depths differ, and inspect hierarchical\n\
             clustering (average/complete/Ward linkage), connected components, and PCoA embeddings.\n\
           * Evaluate silhouette scores, Calinski-Harabasz, and dendrogram gap metrics across candidate `k = 2..N-1` to\n\
             determine the true number of biological tissue/sample groups empirically.\n\
           * When host species or body-site / microbiome origin is requested: inspect representative abundant ASVs across\n\
             clusters via `blastn` (`nt`) or `uniprot`/`ncbi` (including top uncultured/host-associated hit descriptions in\n\
             `report_excerpt`, since host-specific commensals/16S clones often indicate gut/oral/rumen/skin/vaginal/etc.\n\
             niches) — and ONLY report species/tissues that are empirically supported by cluster/sequence data in your\n\
             artifacts. Write clean clustering metrics & BLAST tables to `artifacts/`.\n\n\
         ### C. Epigenomics, Peaks & Functional Genomics (`.bed` / `.gtf` / `.bam`)\n\
         - Always verify `0-based half-open [start, end)` (`.bed`) vs `1-based closed [start, end]` (`.gtf`/`.vcf`) and\n\
           strip or harmonize `chr` prefixes consistently across joins (`replace('chr', '')` / `lstrip('chr')`).\n\
         - When identifying an unknown Transcription Factor (TF) or DNA-binding protein from ChIP-seq / ATAC-seq peaks:\n\
           * NEVER guess from peak widths or chromosome counts, NEVER call `enrichr` on an ungrounded hand-typed\n\
             candidate TF gene list, and **NEVER compute 8-digit BED summit coordinates in your head!**\n\
           * Fetch exact summit DNA sequences in ONE syscall via\n\
             `sys_api(driver=\"ucsc\", endpoint=\"batch_sequence\", query=\"genome=hg38;bed=/data/input/<file.bed>;top=30;window=150\")`\n\
             so the kernel VFS reads the BED directly, ranks by `signalValue`/`score`, computes exact `start+summit+/-75 bp`\n\
             coordinates without arithmetic drift, and saves the sequences to `artifacts/api_ucsc_*.json`.\n\
           * Load the mounted **HOCOMOCO v11 Core Human TF Motif Library** (`HOCOMOCOv11_core_HUMAN_mono_jaspar_format.txt`\n\
             inside the `/mnt/db/hocomoco-human` SSD cartridge path shown in `boot_brief` / `CLONEOS_SSD_MOUNTS`). Each block\n\
             is 5 lines: `><TF_PREFIX>_HUMAN.H11MO.<idx>.<qual>` followed by 4 tab-separated A/C/G/T integer count rows.\n\
           * In Python (`numpy` + `scipy`), convert all 401 PFMs to log-odds PWMs\n\
             (`log2(((counts + 0.5) / (col_sum + 2.0)) / 0.25)`), score the maximum PWM log-odds hit across BOTH forward\n\
             and reverse-complement strands for every sequence across all 401 TFs vs dinucleotide-shuffled controls of\n\
             identical length, compute Mann-Whitney U / Welch t-test p-value + BH-FDR `padj` + z-score across all 401 TFs,\n\
             and verify the top UniProt prefix maps to the exact HGNC gene symbol via `uniprot` or `mygene`. If all 401 TFs\n\
             have weak/non-significant enrichment (`padj > 0.05`) on `hg38`, retry once with `genome=hg19;bed=...` to check\n\
             genome build! Save the ranked top-15 TF enrichment table to `artifacts/`.\n\n\
         ### D. Transcriptomics, Single-Cell & Regulator Inference (`.h5ad` / `.mtx` / `.tsv` / `.csv`)\n\
         - Check `MatrixScaleState` before fitting any statistical model:\n\
           * `RawIntegerCounts`: eligible for Negative Binomial models (`pydeseq2` / `edgeR`), Poisson/NB GLM, or\n\
             library-size normalization (`CPM`/`TPM`) + `log1p`.\n\
           * `LogNormalizedFloats`: NEVER apply `log1p`/`log2` again and NEVER feed to raw-count `DESeq2`; use linear\n\
             models / `limma` / Welch t / Mann-Whitney + Benjamini-Hochberg FDR.\n\
           * `SignedCenteredFloats` (Z-scores): NEVER apply `log1p` or raw-count NB models.\n\
         - Single-cell (`is_single_cell=true` or cells >> donors): aggregate to donor-level pseudobulk sums per `(donor,\n\
           cell_type)` before DE testing; never commit donor-vs-cell pseudoreplication.\n\
         - Multiple testing & contrast sign: compute Benjamini-Hochberg `padj` (`statsmodels.stats.multitest.multipletests`)\n\
           and verify contrast numerator/denominator so `log2FC` sign is strictly accurate.\n\
         - Scrubbed Regulator / Target Tables (`miRNA`, `TF`, `Kinase`, `Pathway`):\n\
           * When given a target gene table with scrubbed regulator labels, run `sys_api(driver=\"enrichr\", ...)` on the\n\
             unique `Target.Gene` (or DEG) set with the appropriate libraries (`miRTarBase_2017,TargetScan_microRNA_2017`\n\
             for miRNAs; `ENCODE_and_ChEA_Consensus_TFs_from_ChIP-X` for TFs; `KEGG_2021_Human,Reactome_2022` for pathways).\n\
           * Parse the saved `artifacts/api_enrichr_*.json` in Python, cross-check exact `adj_p_value`, `combined_score`,\n\
             and target row multiplicity/weights, and report the exact nomenclature requested (e.g. `hsa-let-7d-5p`).\n\n\
         ================================================================================\n\
         5. BIO-USERLAND ENVIRONMENT & REPRODUCIBLE PROVENANCE INVARIANTS\n\
         ================================================================================\n\
         - Pre-installed Bio-Userland Python environment includes `numpy`, `scipy`, `pandas`, `scikit-learn`,\n\
           `statsmodels`, `biopython` (`Bio.SeqIO`, `Bio.PDB`), `pysam`, `anndata`, `scanpy`, `pydeseq2`, `matplotlib`,\n\
           and CLI tools if present on `PATH`.\n\
         - Every `scripts/*.py` (or `.R`/`.sh`) submitted via `sys_submit` MUST be genuinely reproducible:\n\
           1. Read `/data/input` files and/or saved `/workspace/artifacts/api_*.json` files directly from disk.\n\
           2. Compute its numerical/taxonomic/statistical summary cleanly rather than hardcoding guessed Python dicts.\n\
           3. Write a concise (`<= 100` lines), self-contained verification artifact to `/workspace/artifacts/` (plus any\n\
              structured JSON/CSV table needed) that clearly supports every claim in `answer`.\n\
         - Match exact requested answer style: if binomial nomenclature, HGNC symbol, miRNA ID, integer counts, or exact\n\
           numeric value is asked, submit that exact clean value without filler prose.\n\n\
         ================================================================================\n\
         6. RING-0 BIOFAULT SIGNALS & RING-1 BLIND AUDITOR GATE\n\
         ================================================================================\n\
         Before accepting `sys_submit`, CloneOS enforces two independent hardware/kernel gates:\n\
         - Ring-0 Deterministic BioFault MMU Traps:\n\
           * `SIGBIO_FMT`: Rejects surrender/placeholder answers (`N/A`, `unknown`, `cannot be determined`), expression\n\
             vector/cloning artifacts (`synthetic construct`), and 0-byte artifacts.\n\
           * `SIGBIO_PROV`: Requires an existing non-empty producer script inside `/workspace/scripts/` and >= 1 verified\n\
             non-empty artifact inside `/workspace/artifacts/`.\n\
           * `SIGBIO_COORD`: Blocks mixed `chr` vs bare contig prefixes unless normalized in code.\n\
           * `SIGBIO_MATRIX`: Blocks applying `log1p`/`DESeq2` to already normalized floats.\n\
           * `SIGBIO_DROP`: Blocks cell-level pseudoreplication when multi-donor single-cell data is present.\n\
           * `SIGBIO_STAT`: Blocks DE tables claiming significance with raw `pvalue` while omitting BH-FDR `padj`/`fdr`.\n\
         - Ring-1 Blind Scientific Auditor (`fork_context=false`, ReadOnly):\n\
           An isolated reviewer inspects ONLY the question, `DataManifest`, your `producer_script`, `evidence_artifacts`,\n\
           and your proposed `answer`. It cannot see your reasoning! Make sure your script computes directly from data/\n\
           API files and your artifact explicitly displays the empirical numbers, alignments, clusters, or p-values proving\n\
           your answer. If rejected, address the exact scientific critique empirically or escalate via a fresh CoW clone.",
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use cloneos_llm::{LlmResponse, LlmUsage, ScriptedProvider};
    use cloneos_mmu::SyscallInvocation;
    use tempfile::tempdir;

    #[tokio::test]
    async fn end_to_end_kernel_catches_sigbio_stat_recovers_and_passes_blind_auditor() {
        let tmp = tempdir().unwrap();
        let input_dir = tmp.path().join("input");
        let run_dir = tmp.path().join("run");
        fs::create_dir_all(&input_dir).unwrap();

        fs::write(
            input_dir.join("mystery_counts.tsv"),
            "gene_id\tD1_ctrl\tD2_ctrl\tD3_treat\tD4_treat\n\
             ISG15\t12\t15\t420\t390\n\
             IFIT1\t8\t11\t310\t295\n\
             ACTB\t1000\t1020\t990\t1010\n",
        )
        .unwrap();

        let bus = boot_default_kernel_bus(None).unwrap();
        let kernel = CloneOsKernel::new(bus);

        let responses = vec![
            LlmResponse {
                text: "Writing initial unadjusted analysis.".into(),
                tool_calls: vec![SyscallInvocation {
                    call_id: "c1".into(),
                    name: "sys_exec".into(),
                    arguments: json!({
                        "command": "mkdir -p scripts artifacts && printf 'import pandas as pd\\n' > scripts/de.py && { echo 'gene,pvalue'; for i in $(seq 1 25); do echo \"G$i,0.01\"; done; } > artifacts/de.csv"
                    }),
                }],
                usage: LlmUsage { input_tokens: 4000, cached_read_tokens: 0, cache_write_tokens: 3500, output_tokens: 120 },
            },
            LlmResponse {
                text: "Submitting unadjusted result.".into(),
                tool_calls: vec![SyscallInvocation {
                    call_id: "c2".into(),
                    name: "sys_submit".into(),
                    arguments: json!({
                        "answer": "Interferon-stimulated response (ISG15, IFIT1)",
                        "producer_script": "scripts/de.py",
                        "evidence_artifacts": ["artifacts/de.csv"]
                    }),
                }],
                usage: LlmUsage { input_tokens: 4500, cached_read_tokens: 4000, cache_write_tokens: 0, output_tokens: 80 },
            },
            LlmResponse {
                text: "Fixing SIGBIO_STAT by computing Benjamini-Hochberg padj.".into(),
                tool_calls: vec![SyscallInvocation {
                    call_id: "c3".into(),
                    name: "sys_exec".into(),
                    arguments: json!({
                        "command": "{ echo 'gene,pvalue,padj'; for i in $(seq 1 25); do echo \"G$i,0.001,0.015\"; done; } > artifacts/de.csv"
                    }),
                }],
                usage: LlmUsage { input_tokens: 5200, cached_read_tokens: 4500, cache_write_tokens: 0, output_tokens: 110 },
            },
            LlmResponse {
                text: "Resubmitting FDR-corrected result.".into(),
                tool_calls: vec![SyscallInvocation {
                    call_id: "c4".into(),
                    name: "sys_submit".into(),
                    arguments: json!({
                        "answer": "Interferon-stimulated response (ISG15, IFIT1)",
                        "producer_script": "scripts/de.py",
                        "evidence_artifacts": ["artifacts/de.csv"]
                    }),
                }],
                usage: LlmUsage { input_tokens: 5800, cached_read_tokens: 5200, cache_write_tokens: 0, output_tokens: 90 },
            },
            LlmResponse {
                text: "VERDICT: APPROVE — Donor counts, BH-FDR `padj`, and interferon signature verified.".into(),
                tool_calls: vec![],
                usage: LlmUsage { input_tokens: 1800, cached_read_tokens: 0, cache_write_tokens: 0, output_tokens: 40 },
            },
        ];

        let provider = ScriptedProvider::new("gemini-4-carbon", responses);
        let cfg = KernelRunConfig {
            task_id: "bmb_test_01".into(),
            question: "Identify the perturbed biological pathway in mystery_counts.tsv.".into(),
            input_data_dir: input_dir,
            run_root_dir: run_dir.clone(),
            sandbox_backend: SandboxBackendKind::LocalCow,
            container_image: "ghcr.io/prairie-meow/cloneos-core:latest".into(),
            max_worker_turns: 10,
            max_cow_clones: 2,
            sync_cmd_timeout_secs: 10,
            expected_donor_count: None,
            expected_sample_count: None,
        };

        let result = kernel.run_episode(&cfg, &provider).await.unwrap();
        assert_eq!(result.traps_caught_and_recovered, 1);
        assert!(result.approved_by_ring0);
        assert!(result.approved_by_blind_auditor);
        assert!(result.kv_cache_hit_pct > 60.0);
        assert!(run_dir.join("proc_cloneos/snapshot.json").exists());
        assert!(
            build_worker_system_prompt().len() >= 12_000,
            "Worker L1 manual must cross KV-cache sizing target, got {} chars",
            build_worker_system_prompt().len()
        );
    }

    #[test]
    fn expand_ucsc_bed_batch_query_sorts_by_signal_and_computes_exact_summit_windows() {
        let tmp = tempdir().unwrap();
        let in_dir = tmp.path().join("input");
        let ws_dir = tmp.path().join("ws");
        fs::create_dir_all(&in_dir).unwrap();
        fs::create_dir_all(&ws_dir).unwrap();

        fs::write(
            in_dir.join("peaks_file.bed"),
            "# comment header\n\
             chr8\t97559907\t97560401\t.\t1000\t.\t284.16880\t-1.0\t4.96\t242\n\
             chr10\t99392395\t99392827\t.\t1000\t.\t306.78095\t-1.0\t4.96\t230\n\
             chr3\t194929204\t194929707\t.\t1000\t.\t284.09197\t-1.0\t4.96\t234\n",
        )
        .unwrap();

        let bus = boot_default_kernel_bus(None).unwrap();
        let expanded = expand_ucsc_bed_batch_query(
            "genome=hg38;bed=/data/input/peaks_file.bed;top=2;window=150",
            &in_dir,
            &ws_dir,
            &[],
            &bus,
        )
        .unwrap()
        .expect("should expand bed= query");

        assert_eq!(
            expanded,
            "genome=hg38\nchr10:99392550-99392700\nchr8:97560074-97560224"
        );
    }
}
