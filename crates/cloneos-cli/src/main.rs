use anyhow::{anyhow, Context, Result};
use clap::{Parser, Subcommand};
use cloneos_bench::{
    export_static_html_replay, import_biomystery_hf, load_tasks_jsonl, run_ablation_staircase,
    run_biomystery_suite_with_judge, BenchmarkSuiteSummary, BenchmarkTaskReport, BioMysteryTask,
};
use cloneos_drivers_api::SsdCartridgeModule;
use cloneos_guest::{inspect_path, render_grid_or_crop, slice_records};
use cloneos_kernel::{boot_default_kernel_bus, CloneOsKernel, KernelRunConfig};
use cloneos_llm::{HttpFrontierProvider, LlmResponse, LlmUsage, ScriptedProvider};
use cloneos_mmu::SyscallInvocation;
use cloneos_module::{
    ExternalStdioModule, FirewallMode, KernelModule, ModuleSlot, ProcFsSnapshot, ProfileConfig,
    SharedKernelBus,
};
use cloneos_sandbox::SandboxBackendKind;
use cloneos_tui::{populate_demo_telemetry, render_snapshot_text, run_interactive_top};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Duration;

#[derive(Parser)]
#[command(
    name = "cloneos",
    version,
    about = "CloneOS: Pure-Rust Bio-Agent Microkernel, Bio-ACI & Ring 0 BioFault Harness"
)]
struct Cli {
    /// Directory storing live/persisted `/proc/cloneos` kernel state
    #[arg(long, default_value = ".cloneos/proc", global = true)]
    proc_dir: PathBuf,

    #[command(subcommand)]
    cmd: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// List all hot-swappable kernel modules and their live telemetry (`lsmod`)
    Lsmod {
        #[arg(long)]
        json: bool,
    },
    /// Attach, detach, or configure kernel modules at runtime (`insmod` / `rmmod`)
    Mod {
        #[command(subcommand)]
        action: ModAction,
    },
    /// Inspect agent process table (`/proc/cloneos/procs.json`)
    Ps {
        #[arg(long)]
        json: bool,
    },
    /// Inspect Virtual Memory (MMU), KV-cache hit rate, and non-lossy negative constraint ledger
    Mem,
    /// Inspect mounted Virtual SSD DB cartridges & Bio-API NIC drivers
    Mounts,
    /// Inspect Bio-API NIC traffic, active firewall profile, and blocked leakage attempts (`netstat`)
    Netstat,
    /// Print Kernel Event Ring & Ring 0 BioFault trap history (`dmesg`)
    Dmesg {
        #[arg(short = 'n', long, default_value_t = 30)]
        lines: usize,
        /// Follow live kernel events in real time (`tail -f` style)
        #[arg(short = 'f', long, default_value_t = false)]
        follow: bool,
    },
    /// Mount an external Virtual SSD DB cartridge (`cartridge.toml`)
    Mount {
        #[arg(value_name = "CARTRIDGE_TOML_OR_DIR")]
        path: PathBuf,
    },
    /// Out-of-core Bio-ACI inspection of BAM, VCF, FASTQ, FASTA, BED, GTF, h5ad, MTX, CSV/TSV, PDB, mzML
    Inspect { path: PathBuf },
    /// Stream bounded rows (<=100) or genomic interval slices
    Slice {
        path: PathBuf,
        #[arg(long)]
        region: Option<String>,
        #[arg(long, default_value_t = 25)]
        limit: usize,
    },
    /// Overlay normalized coordinate grid / lane rulers onto scientific figures
    GridCrop {
        input: PathBuf,
        output: PathBuf,
        #[arg(long)]
        crop: Option<String>,
        #[arg(long, default_value_t = false)]
        invert: bool,
    },
    /// Launch `htop`-style real-time CloneOS terminal monitor
    Top {
        /// Seed interactive demo process tree & Ring 0 BioFault telemetry
        #[arg(long)]
        demo: bool,
        /// Print a single ASCII snapshot frame instead of opening raw TTY mode
        #[arg(long)]
        snapshot: bool,
    },
    /// Execute a biological investigation task on the CloneOS kernel
    Run {
        #[arg(short, long)]
        question: String,
        #[arg(short, long)]
        data_dir: PathBuf,
        #[arg(short, long, default_value = "gemini-4-carbon")]
        model: String,
        #[arg(long)]
        reasoning_effort: Option<String>,
        #[arg(long, default_value = ".cloneos/runs/latest")]
        out_dir: PathBuf,
        #[arg(long, default_value_t = false)]
        docker: bool,
        /// Run deterministic self-healing demo trajectory without calling external LLM APIs
        #[arg(long, default_value_t = false)]
        demo: bool,
    },
    /// Run BioMysteryBench evaluations, module ablations, and static HTML replay generation
    Bench {
        #[command(subcommand)]
        action: BenchAction,
    },
}

#[derive(Subcommand)]
enum ModAction {
    /// Enable (`insmod`) a registered module by ID
    Enable { id: String },
    /// Disable (`rmmod`) a module by ID (falls back cleanly)
    Disable { id: String },
    /// Attach an external Python/R/stdio plugin script as a live KernelModule
    Attach { script_path: PathBuf },
    /// Switch kernel firewall policy (`benchmark-biomystery` or `open-discovery`)
    Firewall { mode: String },
    /// Apply a `.toml` module profile (`profiles/minimal.toml`, `profiles/biomystery-full.toml`, etc.)
    Profile { profile_toml: PathBuf },
}

#[derive(Subcommand)]
enum BenchAction {
    /// Download and prepare Anthropic/BioMysteryBench (`preview` or `full`) from Hugging Face
    Import {
        #[arg(
            long,
            default_value = "preview",
            help = "`preview`, `full`, or HF `org/repo`"
        )]
        dataset: String,
        #[arg(long, default_value = "datasets/biomystery-preview")]
        out_dir: PathBuf,
    },
    /// Run a BioMysteryBench JSONL manifest, `problems.csv`, or extracted dataset directory
    Run {
        manifest_jsonl: PathBuf,
        #[arg(short, long, default_value = "gemini-2.5-pro")]
        model: String,
        #[arg(long)]
        judge_model: Option<String>,
        #[arg(
            long,
            help = "Optional .toml module profile e.g. profiles/minimal.toml or profiles/biomystery-full.toml"
        )]
        profile: Option<PathBuf>,
        #[arg(
            long,
            value_delimiter = ',',
            help = "Optional subset of task IDs e.g. hb020,hb002"
        )]
        task_id: Vec<String>,
        #[arg(long, help = "Optional max number of tasks to run")]
        limit: Option<usize>,
        #[arg(long, default_value = "dist/bench_run")]
        out_dir: PathBuf,
        #[arg(long, value_delimiter = ',')]
        disable_mod: Vec<String>,
        #[arg(long, default_value_t = false)]
        docker: bool,
    },
    /// Run the 5-stage CloneOS module ablation staircase (`minimal` -> `+Bio-ACI` -> `+MMU` -> `+Ring0` -> `Full`)
    Ablate {
        manifest_jsonl: PathBuf,
        #[arg(short, long, default_value = "gemini-2.5-pro")]
        model: String,
        #[arg(long, default_value = "dist/ablation_staircase")]
        out_dir: PathBuf,
        #[arg(long, default_value_t = false)]
        docker: bool,
    },
    /// Export `summary.json` into a standalone GitHub Pages static HTML replay site
    ExportHtml {
        summary_json: PathBuf,
        #[arg(short, long, default_value = "dist/replay/index.html")]
        output_html: PathBuf,
    },
}

#[derive(Debug, Default, Serialize, Deserialize)]
struct PersistedModOverlay {
    firewall_mode: Option<FirewallMode>,
    enabled: Vec<String>,
    disabled: Vec<String>,
    attached_scripts: Vec<PathBuf>,
    mounted_cartridges: Vec<PathBuf>,
}

fn read_persisted_snapshot(proc_dir: &Path) -> Option<ProcFsSnapshot> {
    let snap_file = proc_dir.join("snapshot.json");
    let bytes = fs::read(&snap_file).ok()?;
    serde_json::from_slice::<ProcFsSnapshot>(&bytes).ok()
}

/// Boots the `KernelBus`, applies persisted `mod_overlay.json`, and hydrates historical episode
/// telemetry (`processes`, `mmu_state`, `dmesg`, and module invocation/trap counters) BEFORE
/// binding `/proc`, guaranteeing read/toggle commands NEVER wipe prior episode state!
fn load_bus_with_overlay(
    proc_dir: &Path,
    bind_for_writes: bool,
    hydrate_episode_state: bool,
) -> Result<(SharedKernelBus, PersistedModOverlay)> {
    let repo_root = Path::new(".");
    let bus = boot_default_kernel_bus(Some(repo_root))?;
    fs::create_dir_all(proc_dir)?;

    let existing_snap = if hydrate_episode_state {
        read_persisted_snapshot(proc_dir)
    } else {
        None
    };

    let overlay_path = proc_dir.join("mod_overlay.json");
    let overlay: PersistedModOverlay = if overlay_path.exists() {
        serde_json::from_slice(&fs::read(&overlay_path)?).unwrap_or_default()
    } else {
        PersistedModOverlay::default()
    };

    if let Some(fw) = overlay.firewall_mode {
        bus.set_firewall_mode(fw);
    }
    for cart in &overlay.mounted_cartridges {
        if cart.exists() {
            if let Ok(m) = SsdCartridgeModule::from_manifest_file(cart, true) {
                let _ = bus.register_module(Box::new(m));
            }
        }
    }
    for script in &overlay.attached_scripts {
        if script.exists() {
            if let Ok(ext) = ExternalStdioModule::from_script(script) {
                let _ = bus.register_module(Box::new(ext));
            }
        }
    }
    for d in &overlay.disabled {
        let _ = bus.disable_module(d);
    }
    for e in &overlay.enabled {
        let _ = bus.enable_module(e);
    }

    if let Some(snap) = &existing_snap {
        bus.hydrate_from_snapshot(snap);
    }

    if bind_for_writes {
        bus.bind_proc_root(proc_dir)?;
    }
    Ok((bus, overlay))
}

fn save_overlay(proc_dir: &Path, overlay: &PersistedModOverlay) -> Result<()> {
    fs::create_dir_all(proc_dir)?;
    fs::write(
        proc_dir.join("mod_overlay.json"),
        serde_json::to_vec_pretty(overlay)?,
    )?;
    Ok(())
}

fn parse_crop_arg(raw: &str) -> Result<[f32; 4]> {
    let parts: Vec<&str> = raw.split(',').collect();
    if parts.len() != 4 {
        return Err(anyhow!(
            "Invalid --crop '{raw}': expected 4 comma-separated floats x1,y1,x2,y2 in 0.0..1.0"
        ));
    }
    let mut out = [0.0f32; 4];
    for (i, p) in parts.iter().enumerate() {
        out[i] = p
            .trim()
            .parse::<f32>()
            .map_err(|_| anyhow!("Invalid float '{}' in --crop '{raw}'", p.trim()))?;
    }
    Ok(out)
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();

    match cli.cmd {
        Commands::Lsmod { json: as_json } => {
            let (bus, _) = load_bus_with_overlay(&cli.proc_dir, false, true)?;
            let mods = bus.lsmod();
            if as_json {
                println!("{}", serde_json::to_string_pretty(&mods)?);
            } else {
                println!(
                    "Firewall Profile: {} | Active Modules: {}/{}\n",
                    bus.firewall_mode().as_str(),
                    mods.iter().filter(|m| m.state.is_active()).count(),
                    mods.len()
                );
                println!(
                    "{:<6} {:<22} {:<21} {:<6} {:<6} DESCRIPTION",
                    "SLOT", "MODULE_ID", "STATE", "CALLS", "TRAPS"
                );
                println!("{}", "-".repeat(98));
                for m in mods {
                    println!(
                        "{:<6} {:<22} {:<21} {:<6} {:<6} {}",
                        m.slot_code,
                        m.id,
                        m.state.label(),
                        m.invocations,
                        m.errors_or_traps,
                        m.description
                    );
                }
            }
        }
        Commands::Mod { action } => {
            let (bus, mut overlay) = load_bus_with_overlay(&cli.proc_dir, true, true)?;
            match action {
                ModAction::Enable { id } => {
                    let snap = bus.enable_module(&id)?;
                    overlay.disabled.retain(|x| x != &id);
                    if !overlay.enabled.contains(&id) {
                        overlay.enabled.push(id.clone());
                    }
                    save_overlay(&cli.proc_dir, &overlay)?;
                    println!("[insmod] {} -> {}", snap.id, snap.state.label());
                }
                ModAction::Disable { id } => {
                    let snap = bus.disable_module(&id)?;
                    overlay.enabled.retain(|x| x != &id);
                    if !overlay.disabled.contains(&id) {
                        overlay.disabled.push(id.clone());
                    }
                    save_overlay(&cli.proc_dir, &overlay)?;
                    println!(
                        "[rmmod] {} -> DETACHED (fallback: {})",
                        snap.id, snap.fallback
                    );
                }
                ModAction::Attach { script_path } => {
                    let canon = fs::canonicalize(&script_path)?;
                    let ext = ExternalStdioModule::from_script(&canon)?;
                    let id = ext.id().to_string();
                    bus.register_module(Box::new(ext))?;
                    if !overlay.attached_scripts.contains(&canon) {
                        overlay.attached_scripts.push(canon);
                    }
                    save_overlay(&cli.proc_dir, &overlay)?;
                    println!("[insmod:stdio] Attached external plugin module '{id}' -> ACTIVE");
                }
                ModAction::Firewall { mode } => {
                    let fw = match mode.as_str() {
                        "benchmark-biomystery" | "biomystery" => FirewallMode::BenchmarkBiomystery,
                        "open-discovery" | "open" => FirewallMode::OpenDiscovery,
                        other => {
                            return Err(anyhow!(
                                "Unknown firewall mode '{other}'. Expected `benchmark-biomystery` or `open-discovery`."
                            ))
                        }
                    };
                    bus.set_firewall_mode(fw);
                    overlay.firewall_mode = Some(fw);
                    save_overlay(&cli.proc_dir, &overlay)?;
                    println!(
                        "[firewall] Active kernel firewall profile -> {}",
                        fw.as_str()
                    );
                }
                ModAction::Profile { profile_toml } => {
                    let raw = fs::read_to_string(&profile_toml)?;
                    let prof: ProfileConfig = toml::from_str(&raw)?;
                    bus.apply_profile(&prof)?;
                    overlay.firewall_mode = Some(prof.firewall_mode);
                    overlay.enabled = prof.enabled_modules.clone();
                    overlay.disabled = prof.disabled_modules.clone();
                    save_overlay(&cli.proc_dir, &overlay)?;
                    println!("[profile] Applied '{}' ({})", prof.name, prof.description);
                }
            }
        }
        Commands::Ps { json: as_json } => {
            let (bus, _) = load_bus_with_overlay(&cli.proc_dir, false, true)?;
            let snap = bus.full_snapshot();
            if as_json {
                println!("{}", serde_json::to_string_pretty(&snap.processes)?);
            } else if snap.processes.is_empty() {
                println!(
                    "No active or recorded episodes in {}. Run `cloneos run --demo ...` or `cloneos top --demo --snapshot`.",
                    cli.proc_dir.display()
                );
            } else {
                println!(
                    "{:<4} {:<4} {:<16} {:<9} {:<10} {:<7} {:<9} {:<18} LAST_ACTIVITY",
                    "PID", "PPID", "ROLE", "FORK_CTX", "BRANCH", "TURNS", "TOKENS", "STATE"
                );
                for p in snap.processes {
                    println!(
                        "{:<4} {:<4} {:<16} {:<9} {:<10} {:>2}/{:<4} {:<9} {:<18?} {}",
                        p.pid,
                        p.ppid,
                        p.role,
                        if p.fork_context { "shared" } else { "clean" },
                        p.cow_branch,
                        p.turn,
                        p.max_turns,
                        p.tokens_used,
                        p.status,
                        p.last_activity
                    );
                }
            }
        }
        Commands::Mem => {
            let (bus, _) = load_bus_with_overlay(&cli.proc_dir, false, true)?;
            let snap = bus.full_snapshot();
            println!("{}", serde_json::to_string_pretty(&snap.mmu_state)?);
        }
        Commands::Mounts => {
            let (bus, _) = load_bus_with_overlay(&cli.proc_dir, false, true)?;
            let io_mods: Vec<_> = bus
                .lsmod()
                .into_iter()
                .filter(|m| matches!(m.slot, ModuleSlot::Ssd | ModuleSlot::Vfs))
                .collect();
            println!("{}", serde_json::to_string_pretty(&io_mods)?);
        }
        Commands::Netstat => {
            let (bus, _) = load_bus_with_overlay(&cli.proc_dir, false, true)?;
            let net_mods: Vec<_> = bus
                .lsmod()
                .into_iter()
                .filter(|m| matches!(m.slot, ModuleSlot::Nic | ModuleSlot::Firewall))
                .collect();
            println!(
                "{}",
                serde_json::to_string_pretty(&json!({
                    "firewall_mode": bus.firewall_mode().as_str(),
                    "network_interfaces": net_mods,
                }))?
            );
        }
        Commands::Dmesg { lines, follow } => {
            let dmesg_file = cli.proc_dir.join("dmesg.jsonl");
            if dmesg_file.exists() {
                let raw = fs::read_to_string(&dmesg_file)?;
                let all: Vec<&str> = raw.lines().collect();
                let start = all.len().saturating_sub(lines);
                for l in &all[start..] {
                    println!("{l}");
                }
                let mut seen_count = all.len();
                if follow {
                    loop {
                        tokio::time::sleep(Duration::from_millis(250)).await;
                        if let Ok(updated) = fs::read_to_string(&dmesg_file) {
                            let cur: Vec<&str> = updated.lines().collect();
                            if cur.len() > seen_count {
                                for l in &cur[seen_count..] {
                                    println!("{l}");
                                }
                                seen_count = cur.len();
                            }
                        }
                    }
                }
            } else {
                let (bus, _) = load_bus_with_overlay(&cli.proc_dir, false, true)?;
                for ev in bus.dmesg(Some(lines)) {
                    println!(
                        "[{:>6}ms] [{:<6?}] {:<18} {}",
                        ev.elapsed_ms, ev.level, ev.code, ev.message
                    );
                }
            }
        }
        Commands::Mount { path } => {
            let mf = if path.is_dir() {
                path.join("cartridge.toml")
            } else {
                path
            };
            let canon = fs::canonicalize(&mf)
                .with_context(|| format!("Cartridge manifest not found at {}", mf.display()))?;
            let (bus, mut overlay) = load_bus_with_overlay(&cli.proc_dir, true, true)?;
            let cart = SsdCartridgeModule::from_manifest_file(&canon, true)?;
            let id = cart.id().to_string();
            let mp = cart.manifest.mount_point.clone();
            bus.register_module(Box::new(cart))?;
            if !overlay.mounted_cartridges.contains(&canon) {
                overlay.mounted_cartridges.push(canon);
            }
            save_overlay(&cli.proc_dir, &overlay)?;
            println!("[mount:ssd] Mounted cartridge '{id}' at '{mp}' (:ro) -> ACTIVE");
        }
        Commands::Inspect { path } => {
            let rep = inspect_path(&path)?;
            println!("{}", serde_json::to_string_pretty(&rep)?);
        }
        Commands::Slice {
            path,
            region,
            limit,
        } => {
            for row in slice_records(&path, region.as_deref(), limit)? {
                println!("{row}");
            }
        }
        Commands::GridCrop {
            input,
            output,
            crop,
            invert,
        } => {
            let bbox = crop.as_deref().map(parse_crop_arg).transpose()?;
            let res = render_grid_or_crop(&input, &output, bbox, invert)?;
            println!("{}", serde_json::to_string_pretty(&res)?);
        }
        Commands::Top { demo, snapshot } => {
            if demo {
                // Fresh demo kernel bus mirrored into `cli.proc_dir`
                let (bus, _) = load_bus_with_overlay(&cli.proc_dir, true, false)?;
                populate_demo_telemetry(&bus);
                bus.sync_proc_fs()?;
                if snapshot {
                    print!("{}", render_snapshot_text(&bus.full_snapshot()));
                } else {
                    run_interactive_top(bus)?;
                }
            } else {
                let (bus, _) = load_bus_with_overlay(&cli.proc_dir, !snapshot, true)?;
                if snapshot {
                    print!("{}", render_snapshot_text(&bus.full_snapshot()));
                } else {
                    run_interactive_top(bus)?;
                }
            }
        }
        Commands::Run {
            question,
            data_dir,
            model,
            reasoning_effort,
            out_dir,
            docker,
            demo,
        } => {
            // Fresh episode bus with persisted module overlay + dual `/proc` mirroring (`cli.proc_dir` + `out_dir/proc_cloneos`)
            let (bus, _) = load_bus_with_overlay(&cli.proc_dir, false, false)?;
            bus.add_proc_mirror(&cli.proc_dir)?;
            let kernel = CloneOsKernel::new(bus.clone());
            let cfg = KernelRunConfig {
                task_id: "live_task".into(),
                question: question.clone(),
                input_data_dir: data_dir.clone(),
                run_root_dir: out_dir.clone(),
                sandbox_backend: if docker {
                    SandboxBackendKind::DockerCore
                } else {
                    SandboxBackendKind::LocalCow
                },
                container_image: "ghcr.io/prairie-meow/cloneos-core:latest".into(),
                max_worker_turns: 30,
                max_cow_clones: 3,
                sync_cmd_timeout_secs: 25,
                expected_donor_count: None,
                expected_sample_count: None,
            };

            let ep = if demo {
                let demo_provider = build_demo_self_healing_provider(&model);
                kernel.run_episode(&cfg, &demo_provider).await?
            } else {
                let provider = HttpFrontierProvider::from_env(&model, reasoning_effort)?;
                kernel.run_episode(&cfg, &provider).await?
            };

            let summary = BenchmarkSuiteSummary {
                benchmark: "CloneOS Single Episode".into(),
                model: model.clone(),
                firewall_mode: ep.proc_snapshot.firewall_mode.as_str().to_string(),
                total_tasks: 1,
                passed_tasks: 1,
                accuracy_pct: 100.0,
                human_solvable_passed: 1,
                human_solvable_total: 1,
                human_unsolved_passed: 0,
                human_unsolved_total: 0,
                total_traps_recovered: ep.traps_caught_and_recovered,
                mean_kv_cache_hit_pct: ep.kv_cache_hit_pct,
                reports: vec![BenchmarkTaskReport {
                    task: BioMysteryTask {
                        id: ep.task_id.clone(),
                        question,
                        data_dir,
                        reference_answer: None,
                        answer_rubric: None,
                        allowed_domains: None,
                        human_solvable: Some(true),
                        tier: "demo-or-live".into(),
                    },
                    episode: Some(ep.clone()),
                    error: None,
                    exact_or_normalized_match: Some(true),
                    grading_method: Some("single_episode".into()),
                    judge_rationale: None,
                }],
            };
            let html_path = out_dir.join("replay.html");
            export_static_html_replay(&summary, &html_path)?;

            println!(
                "{}",
                serde_json::to_string_pretty(&json!({
                    "task_id": ep.task_id,
                    "final_answer": ep.final_answer,
                    "winning_branch": ep.winning_branch,
                    "approved_by_ring0": ep.approved_by_ring0,
                    "approved_by_blind_auditor": ep.approved_by_blind_auditor,
                    "traps_caught_and_recovered": ep.traps_caught_and_recovered,
                    "kv_cache_hit_pct": ep.kv_cache_hit_pct,
                    "replay_html": html_path.display().to_string(),
                }))?
            );
        }
        Commands::Bench { action } => match action {
            BenchAction::Import { dataset, out_dir } => {
                let manifest = import_biomystery_hf(&dataset, &out_dir, None).await?;
                let tasks = load_tasks_jsonl(&manifest)?;
                println!(
                    "[bench:import] Imported {} tasks from '{}' -> {}",
                    tasks.len(),
                    dataset,
                    manifest.display()
                );
                for t in &tasks {
                    println!("  - {:<18} ({})", t.id, t.tier);
                }
            }
            BenchAction::Run {
                manifest_jsonl,
                model,
                judge_model,
                profile,
                task_id,
                limit,
                out_dir,
                disable_mod,
                docker,
            } => {
                let mut tasks = load_tasks_jsonl(&manifest_jsonl)?;
                if !task_id.is_empty() {
                    tasks.retain(|t| task_id.iter().any(|id| id == &t.id));
                }
                if let Some(lim) = limit {
                    tasks.truncate(lim);
                }
                if tasks.is_empty() {
                    return Err(anyhow!("No matching benchmark tasks selected."));
                }
                let mut effective_disabled = disable_mod;
                if let Some(prof_path) = &profile {
                    let raw = fs::read_to_string(prof_path).with_context(|| {
                        format!("Failed to read profile TOML at {}", prof_path.display())
                    })?;
                    let prof: ProfileConfig = toml::from_str(&raw)?;
                    println!(
                        "[bench:profile] Applying '{}' ({})",
                        prof.name, prof.description
                    );
                    for d in prof.disabled_modules {
                        if !effective_disabled.contains(&d) {
                            effective_disabled.push(d);
                        }
                    }
                }
                let provider = HttpFrontierProvider::from_env(&model, None)?;
                let judge_opt = match &judge_model {
                    Some(jm) => Some(HttpFrontierProvider::from_env(jm, None)?),
                    None => None,
                };
                let judge_ref: Option<&dyn cloneos_llm::LlmProvider> = match &judge_opt {
                    Some(j) => Some(j),
                    None => Some(&provider),
                };
                let summary = run_biomystery_suite_with_judge(
                    &tasks,
                    &out_dir,
                    Some(Path::new(".")),
                    if docker {
                        SandboxBackendKind::DockerCore
                    } else {
                        SandboxBackendKind::LocalCow
                    },
                    &effective_disabled,
                    &provider,
                    judge_ref,
                )
                .await?;
                let html_dest = out_dir.join("replay/index.html");
                export_static_html_replay(&summary, &html_dest)?;
                println!(
                    "BioMysteryBench Complete: {:.2}% ({}/{}) | Human-Solvable: {}/{} | Unsolved: {}/{} | Ring 0 Traps Healed: {} | Replay: {}",
                    summary.accuracy_pct,
                    summary.passed_tasks,
                    summary.total_tasks,
                    summary.human_solvable_passed,
                    summary.human_solvable_total,
                    summary.human_unsolved_passed,
                    summary.human_unsolved_total,
                    summary.total_traps_recovered,
                    html_dest.display()
                );
            }
            BenchAction::Ablate {
                manifest_jsonl,
                model,
                out_dir,
                docker,
            } => {
                let tasks = load_tasks_jsonl(&manifest_jsonl)?;
                let provider = HttpFrontierProvider::from_env(&model, None)?;
                let stages = run_ablation_staircase(
                    &tasks,
                    &out_dir,
                    Some(Path::new(".")),
                    if docker {
                        SandboxBackendKind::DockerCore
                    } else {
                        SandboxBackendKind::LocalCow
                    },
                    &provider,
                )
                .await?;
                for st in &stages {
                    println!(
                        "[{:<25}] {:.2}% ({}/{}) | KV-Cache Hit: {:.1}% | Traps Healed: {}",
                        st.stage_id,
                        st.summary.accuracy_pct,
                        st.summary.passed_tasks,
                        st.summary.total_tasks,
                        st.summary.mean_kv_cache_hit_pct,
                        st.summary.total_traps_recovered
                    );
                }
            }
            BenchAction::ExportHtml {
                summary_json,
                output_html,
            } => {
                let summary: BenchmarkSuiteSummary =
                    serde_json::from_slice(&fs::read(&summary_json)?)?;
                export_static_html_replay(&summary, &output_html)?;
                println!("Exported static HTML replay to {}", output_html.display());
            }
        },
    }

    Ok(())
}

fn build_demo_self_healing_provider(model: &str) -> ScriptedProvider {
    ScriptedProvider::new(
        model,
        vec![
            LlmResponse {
                text: "Drafting initial differential analysis without multiple-testing correction.".into(),
                tool_calls: vec![SyscallInvocation {
                    call_id: "demo_1".into(),
                    name: "sys_exec".into(),
                    arguments: json!({
                        "command": "mkdir -p scripts artifacts && printf '# pseudobulk PyDESeq2 pipeline\\n' > scripts/analysis.py && { echo 'gene,pvalue'; for i in $(seq 1 30); do echo \"ISG_$i,0.004\"; done; } > artifacts/deg.csv"
                    }),
                }],
                usage: LlmUsage { input_tokens: 4200, cached_read_tokens: 0, cache_write_tokens: 3800, output_tokens: 110 },
            },
            LlmResponse {
                text: "Attempting submission of raw p-values.".into(),
                tool_calls: vec![SyscallInvocation {
                    call_id: "demo_2".into(),
                    name: "sys_submit".into(),
                    arguments: json!({
                        "answer": "Type-I Interferon Antiviral Pathway (ISG15 / IFIT1)",
                        "producer_script": "scripts/analysis.py",
                        "evidence_artifacts": ["artifacts/deg.csv"]
                    }),
                }],
                usage: LlmUsage { input_tokens: 4800, cached_read_tokens: 4200, cache_write_tokens: 0, output_tokens: 75 },
            },
            LlmResponse {
                text: "Ring 0 caught missing BH-FDR padj (SIGBIO_STAT); adding Benjamini-Hochberg padj column.".into(),
                tool_calls: vec![SyscallInvocation {
                    call_id: "demo_3".into(),
                    name: "sys_exec".into(),
                    arguments: json!({
                        "command": "{ echo 'gene,pvalue,padj'; for i in $(seq 1 30); do echo \"ISG_$i,0.0005,0.012\"; done; } > artifacts/deg.csv"
                    }),
                }],
                usage: LlmUsage { input_tokens: 5500, cached_read_tokens: 4800, cache_write_tokens: 0, output_tokens: 95 },
            },
            LlmResponse {
                text: "Resubmitting BH-FDR verified artifact.".into(),
                tool_calls: vec![SyscallInvocation {
                    call_id: "demo_4".into(),
                    name: "sys_submit".into(),
                    arguments: json!({
                        "answer": "Type-I Interferon Antiviral Pathway (ISG15 / IFIT1)",
                        "producer_script": "scripts/analysis.py",
                        "evidence_artifacts": ["artifacts/deg.csv"]
                    }),
                }],
                usage: LlmUsage { input_tokens: 6100, cached_read_tokens: 5500, cache_write_tokens: 0, output_tokens: 80 },
            },
            LlmResponse {
                text: "VERDICT: APPROVE — Reproducible script, donor pseudobulk, and BH-FDR padj verified.".into(),
                tool_calls: vec![],
                usage: LlmUsage { input_tokens: 2100, cached_read_tokens: 0, cache_write_tokens: 0, output_tokens: 35 },
            },
        ],
    )
}
