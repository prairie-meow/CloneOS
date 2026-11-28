//! CloneOS Hot-Pluggable Kernel Module Bus (`insmod`/`rmmod`/`lsmod`) & `/proc/cloneos` State Tree.
//!
//! Hardened per audit:
//! - Individual modules wrapped in `Arc<Mutex<Box<dyn KernelModule>>>` so external stdio hooks never
//!   hold the map `RwLock` or block concurrent readers (`lsmod`, `top`) or deadlock re-entrantly.
//! - `ExternalStdioModule` runs concurrent stdin/stdout threads with a strict 10s timeout and zombie reaping.
//! - Multi-root `/proc` mirroring (`proc_roots`) serialized with `sync_lock` + `BufWriter` + UUID temp files.
//! - Mutual-exclusion slot enforcement (`Scheduler`, `Mmu`, `Firewall`).

use anyhow::{anyhow, Context, Result};
use chrono::{DateTime, Utc};
use parking_lot::{Mutex, RwLock};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{BTreeMap, VecDeque};
use std::fs;
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use uuid::Uuid;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum ModuleSlot {
    Scheduler,
    Mmu,
    Vfs,
    Ssd,
    Nic,
    Firewall,
    Trap,
    Auditor,
}

impl ModuleSlot {
    pub fn short_code(&self) -> &'static str {
        match self {
            Self::Scheduler => "SCHED",
            Self::Mmu => "MMU",
            Self::Vfs => "VFS",
            Self::Ssd => "SSD",
            Self::Nic => "NIC",
            Self::Firewall => "FW",
            Self::Trap => "TRAP",
            Self::Auditor => "AUDIT",
        }
    }

    pub fn is_mutually_exclusive(&self) -> bool {
        matches!(self, Self::Scheduler | Self::Mmu | Self::Firewall)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "SCREAMING_SNAKE_CASE")]
pub enum ModuleState {
    Active,
    Detached { fallback: String },
    BlockedByFirewall { policy: String },
    Degraded { reason: String },
}

impl ModuleState {
    pub fn is_active(&self) -> bool {
        matches!(self, Self::Active)
    }

    pub fn label(&self) -> &'static str {
        match self {
            Self::Active => "ACTIVE",
            Self::Detached { .. } => "DETACHED",
            Self::BlockedByFirewall { .. } => "BLOCKED_BY_FIREWALL",
            Self::Degraded { .. } => "DEGRADED",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum FirewallMode {
    BenchmarkBiomystery,
    OpenDiscovery,
}

impl FirewallMode {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::BenchmarkBiomystery => "benchmark-biomystery",
            Self::OpenDiscovery => "open-discovery",
        }
    }

    pub fn blocks_literature_leakage(&self) -> bool {
        matches!(self, Self::BenchmarkBiomystery)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "UPPERCASE")]
pub enum EventLevel {
    Info,
    Notice,
    Warn,
    Trap,
    Error,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KernelEvent {
    pub seq: u64,
    pub timestamp_utc: DateTime<Utc>,
    pub elapsed_ms: u64,
    pub subsystem: String,
    pub level: EventLevel,
    pub code: String,
    pub pid: Option<u32>,
    pub message: String,
    pub details: Value,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum ProcStatus {
    Running,
    SleepingBg,
    TrappedBioFault,
    Auditing,
    ExitedOk,
    KilledDeadEnd,
    RejectedByAudit,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProcessDescriptor {
    pub pid: u32,
    pub ppid: u32,
    pub role: String,
    pub isolated_context: bool,
    pub fork_context: bool,
    pub cow_branch: String,
    pub status: ProcStatus,
    pub turn: u32,
    pub max_turns: u32,
    pub tokens_used: u64,
    pub cached_tokens_read: u64,
    pub estimated_cost_usd: f64,
    pub last_activity: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModuleSnapshot {
    pub id: String,
    pub slot: ModuleSlot,
    pub slot_code: String,
    pub description: String,
    pub state: ModuleState,
    pub fallback: String,
    pub invocations: u64,
    pub errors_or_traps: u64,
    pub is_external_hook: bool,
    pub telemetry: Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProfileConfig {
    pub name: String,
    pub description: String,
    pub firewall_mode: FirewallMode,
    #[serde(default)]
    pub enabled_modules: Vec<String>,
    #[serde(default)]
    pub disabled_modules: Vec<String>,
}

pub trait KernelModule: Send + Sync {
    fn id(&self) -> &str;
    fn slot(&self) -> ModuleSlot;
    fn description(&self) -> &str;
    fn fallback_behavior(&self) -> &str;
    fn state(&self) -> ModuleState;
    fn set_enabled(&mut self, enabled: bool);
    fn set_firewall_blocked(&mut self, policy: Option<String>);
    fn record_invocation(&mut self, trapped_or_errored: bool);
    fn invocations(&self) -> u64;
    fn errors_or_traps(&self) -> u64;
    fn telemetry(&self) -> Value;

    fn restore_counters(&mut self, _invocations: u64, _errors_or_traps: u64) {}

    fn is_external_hook(&self) -> bool {
        false
    }

    fn on_attach(&mut self) -> Result<()> {
        self.set_enabled(true);
        Ok(())
    }

    fn on_detach(&mut self) -> Result<()> {
        self.set_enabled(false);
        Ok(())
    }

    fn invoke_hook(&mut self, _payload: &Value) -> Result<Value> {
        Ok(json!({ "passed": true, "module": self.id() }))
    }

    fn snapshot(&self) -> ModuleSnapshot {
        ModuleSnapshot {
            id: self.id().to_string(),
            slot: self.slot(),
            slot_code: self.slot().short_code().to_string(),
            description: self.description().to_string(),
            state: self.state(),
            fallback: self.fallback_behavior().to_string(),
            invocations: self.invocations(),
            errors_or_traps: self.errors_or_traps(),
            is_external_hook: self.is_external_hook(),
            telemetry: self.telemetry(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct ModuleMeta {
    pub id: String,
    pub slot: ModuleSlot,
    pub description: String,
    pub fallback: String,
    pub enabled: bool,
    pub blocked_policy: Option<String>,
    pub degraded_reason: Option<String>,
    pub invocations: u64,
    pub errors_or_traps: u64,
}

impl ModuleMeta {
    pub fn new(
        id: impl Into<String>,
        slot: ModuleSlot,
        description: impl Into<String>,
        fallback: impl Into<String>,
        enabled: bool,
    ) -> Self {
        Self {
            id: id.into(),
            slot,
            description: description.into(),
            fallback: fallback.into(),
            enabled,
            blocked_policy: None,
            degraded_reason: None,
            invocations: 0,
            errors_or_traps: 0,
        }
    }

    pub fn current_state(&self) -> ModuleState {
        if let Some(policy) = &self.blocked_policy {
            ModuleState::BlockedByFirewall {
                policy: policy.clone(),
            }
        } else if let Some(reason) = &self.degraded_reason {
            ModuleState::Degraded {
                reason: reason.clone(),
            }
        } else if self.enabled {
            ModuleState::Active
        } else {
            ModuleState::Detached {
                fallback: self.fallback.clone(),
            }
        }
    }
}

/// Language-agnostic wrapper turning any Python/R/shell script speaking JSON-over-stdio into a [`KernelModule`].
pub struct ExternalStdioModule {
    meta: ModuleMeta,
    executable_path: PathBuf,
    timeout: Duration,
    last_output: Value,
}

impl ExternalStdioModule {
    pub fn from_script(path: impl AsRef<Path>) -> Result<Self> {
        let exe = path.as_ref().to_path_buf();
        if !exe.exists() {
            return Err(anyhow!(
                "External plugin script not found: {}",
                exe.display()
            ));
        }
        let timeout = Duration::from_secs(10);
        let resp = Self::call_stdio_bounded(&exe, &json!({ "action": "manifest" }), timeout)?;
        let id = resp
            .get("id")
            .and_then(Value::as_str)
            .unwrap_or("ext_stdio_plugin")
            .to_string();
        let slot_str = resp.get("slot").and_then(Value::as_str).unwrap_or("TRAP");
        let slot = match slot_str {
            "SCHED" | "SCHEDULER" => ModuleSlot::Scheduler,
            "MMU" => ModuleSlot::Mmu,
            "VFS" => ModuleSlot::Vfs,
            "SSD" => ModuleSlot::Ssd,
            "NIC" => ModuleSlot::Nic,
            "FW" | "FIREWALL" => ModuleSlot::Firewall,
            "AUDIT" | "AUDITOR" => ModuleSlot::Auditor,
            _ => ModuleSlot::Trap,
        };
        let description = resp
            .get("description")
            .and_then(Value::as_str)
            .unwrap_or("External JSON-over-stdio KernelModule")
            .to_string();
        let fallback = resp
            .get("fallback")
            .and_then(Value::as_str)
            .unwrap_or("disabled")
            .to_string();

        Ok(Self {
            meta: ModuleMeta::new(id, slot, description, fallback, true),
            executable_path: exe,
            timeout,
            last_output: resp,
        })
    }

    fn call_stdio_bounded(exe: &Path, input: &Value, timeout: Duration) -> Result<Value> {
        let mut cmd = if exe.extension().and_then(|s| s.to_str()) == Some("py") {
            let mut c = Command::new("python3");
            c.arg(exe);
            c
        } else {
            Command::new(exe)
        };

        let mut child = cmd
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .with_context(|| format!("Failed to spawn stdio plugin {}", exe.display()))?;

        let payload_bytes = serde_json::to_vec(input)?;
        let mut stdin = child.stdin.take();
        let mut stdout = child
            .stdout
            .take()
            .context("Failed to open plugin stdout")?;
        let mut stderr = child
            .stderr
            .take()
            .context("Failed to open plugin stderr")?;

        // Concurrent pipe I/O + bounded timeout with guaranteed child reaping (no pipe deadlocks or zombies!)
        std::thread::scope(|s| -> Result<Value> {
            let writer = s.spawn(move || {
                if let Some(mut sin) = stdin.take() {
                    let _ = sin.write_all(&payload_bytes);
                }
            });
            let out_reader = s.spawn(move || -> Vec<u8> {
                let mut buf = Vec::new();
                let _ = (&mut stdout).take(512 * 1024).read_to_end(&mut buf);
                buf
            });
            let err_reader = s.spawn(move || -> Vec<u8> {
                let mut buf = Vec::new();
                let _ = (&mut stderr).take(64 * 1024).read_to_end(&mut buf);
                buf
            });

            let start = Instant::now();
            let status = loop {
                if let Some(st) = child.try_wait()? {
                    break st;
                }
                if start.elapsed() >= timeout {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Err(anyhow!(
                        "Stdio plugin {} timed out after {:?}",
                        exe.display(),
                        timeout
                    ));
                }
                std::thread::sleep(Duration::from_millis(10));
            };

            let _ = writer.join();
            let out_bytes = out_reader.join().unwrap_or_default();
            let err_bytes = err_reader.join().unwrap_or_default();

            if !status.success() {
                let err_txt = String::from_utf8_lossy(&err_bytes);
                return Err(anyhow!("Stdio plugin exited with {status}: {err_txt}"));
            }
            let parsed: Value = serde_json::from_slice(&out_bytes)
                .with_context(|| "Stdio plugin did not emit valid JSON on stdout")?;
            Ok(parsed)
        })
    }
}

impl KernelModule for ExternalStdioModule {
    fn id(&self) -> &str {
        &self.meta.id
    }
    fn slot(&self) -> ModuleSlot {
        self.meta.slot
    }
    fn description(&self) -> &str {
        &self.meta.description
    }
    fn fallback_behavior(&self) -> &str {
        &self.meta.fallback
    }
    fn state(&self) -> ModuleState {
        self.meta.current_state()
    }
    fn set_enabled(&mut self, enabled: bool) {
        self.meta.enabled = enabled;
    }
    fn set_firewall_blocked(&mut self, policy: Option<String>) {
        self.meta.blocked_policy = policy;
    }
    fn record_invocation(&mut self, trapped_or_errored: bool) {
        self.meta.invocations += 1;
        if trapped_or_errored {
            self.meta.errors_or_traps += 1;
        }
    }
    fn invocations(&self) -> u64 {
        self.meta.invocations
    }
    fn errors_or_traps(&self) -> u64 {
        self.meta.errors_or_traps
    }
    fn restore_counters(&mut self, invocations: u64, errors_or_traps: u64) {
        self.meta.invocations = invocations;
        self.meta.errors_or_traps = errors_or_traps;
    }
    fn is_external_hook(&self) -> bool {
        true
    }
    fn telemetry(&self) -> Value {
        json!({
            "driver": "json-over-stdio",
            "executable": self.executable_path.display().to_string(),
            "timeout_ms": u64::try_from(self.timeout.as_millis()).unwrap_or(u64::MAX),
            "last_output": self.last_output,
        })
    }
    fn invoke_hook(&mut self, payload: &Value) -> Result<Value> {
        if !self.state().is_active() {
            return Err(anyhow!("Module {} is not active", self.id()));
        }
        let res = Self::call_stdio_bounded(&self.executable_path, payload, self.timeout)?;
        let trapped = res.get("passed").and_then(Value::as_bool) == Some(false);
        self.record_invocation(trapped);
        self.last_output = res.clone();
        Ok(res)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProcFsSnapshot {
    pub generated_at: DateTime<Utc>,
    pub uptime_ms: u64,
    pub firewall_mode: FirewallMode,
    pub active_modules: usize,
    pub total_modules: usize,
    pub modules: Vec<ModuleSnapshot>,
    pub processes: Vec<ProcessDescriptor>,
    pub mmu_state: Value,
    pub io_state: Value,
    pub dmesg_tail: Vec<KernelEvent>,
}

type SharedModEntry = Arc<Mutex<Box<dyn KernelModule>>>;

pub struct KernelBus {
    boot_instant: Instant,
    seq_counter: AtomicU64,
    next_pid: AtomicU32,
    firewall_mode: RwLock<FirewallMode>,
    modules: RwLock<BTreeMap<String, SharedModEntry>>,
    literature_gated_nics: RwLock<Vec<String>>,
    processes: RwLock<BTreeMap<u32, ProcessDescriptor>>,
    mmu_telemetry: RwLock<Value>,
    io_telemetry: RwLock<Value>,
    dmesg: RwLock<VecDeque<KernelEvent>>,
    dmesg_capacity: usize,
    proc_roots: RwLock<Vec<PathBuf>>,
    sync_lock: Mutex<()>,
}

impl Default for KernelBus {
    fn default() -> Self {
        Self::new(2048)
    }
}

impl KernelBus {
    pub fn new(dmesg_capacity: usize) -> Self {
        let cap = dmesg_capacity.max(1);
        let bus = Self {
            boot_instant: Instant::now(),
            seq_counter: AtomicU64::new(1),
            next_pid: AtomicU32::new(1),
            firewall_mode: RwLock::new(FirewallMode::BenchmarkBiomystery),
            modules: RwLock::new(BTreeMap::new()),
            literature_gated_nics: RwLock::new(vec![
                "nic_openalex".to_string(),
                "nic_europepmc".to_string(),
            ]),
            processes: RwLock::new(BTreeMap::new()),
            mmu_telemetry: RwLock::new(json!({})),
            io_telemetry: RwLock::new(json!({})),
            dmesg: RwLock::new(VecDeque::with_capacity(cap)),
            dmesg_capacity: cap,
            proc_roots: RwLock::new(Vec::new()),
            sync_lock: Mutex::new(()),
        };
        bus.emit_event(
            "kernel",
            EventLevel::Info,
            "KERN_BOOT",
            Some(1),
            "CloneOS microkernel bus initialized",
            json!({ "dmesg_capacity": cap }),
        );
        bus
    }

    /// Binds a primary `/proc/cloneos` directory and immediately materializes state.
    pub fn bind_proc_root(&self, root: impl AsRef<Path>) -> Result<()> {
        self.add_proc_mirror(root)?;
        self.sync_proc_fs()
    }

    /// Adds a `/proc` mirror path (e.g. syncing both `.cloneos/proc` and `run_dir/proc_cloneos`)
    /// WITHOUT clobbering existing persisted snapshot files until an explicit write occurs.
    pub fn add_proc_mirror(&self, root: impl AsRef<Path>) -> Result<()> {
        let p = root.as_ref().to_path_buf();
        fs::create_dir_all(&p)
            .with_context(|| format!("Failed to create proc mirror dir at {}", p.display()))?;
        let mut roots = self.proc_roots.write();
        if !roots.contains(&p) {
            roots.push(p);
        }
        Ok(())
    }

    /// Hydrates historical processes, module counters, MMU/IO telemetry, and dmesg from an existing snapshot
    /// so CLI read/toggle commands (`ps`, `mem`, `lsmod`, `mod enable`) never wipe prior episode state!
    pub fn hydrate_from_snapshot(&self, snap: &ProcFsSnapshot) {
        {
            let mut procs = self.processes.write();
            let mut max_pid = 0u32;
            for p in &snap.processes {
                max_pid = max_pid.max(p.pid);
                procs.insert(p.pid, p.clone());
            }
            if max_pid > 0 {
                let _ = self
                    .next_pid
                    .fetch_max(max_pid.saturating_add(1), Ordering::Relaxed);
            }
        }
        {
            let mod_map = self.modules.read();
            for msnap in &snap.modules {
                if let Some(entry) = mod_map.get(&msnap.id) {
                    entry
                        .lock()
                        .restore_counters(msnap.invocations, msnap.errors_or_traps);
                }
            }
        }
        if !snap.mmu_state.is_null() && snap.mmu_state != json!({}) {
            *self.mmu_telemetry.write() = snap.mmu_state.clone();
        }
        if !snap.io_state.is_null() && snap.io_state != json!({}) {
            *self.io_telemetry.write() = snap.io_state.clone();
        }
        if !snap.dmesg_tail.is_empty() {
            let mut ring = self.dmesg.write();
            ring.clear();
            let mut max_seq = 0u64;
            for ev in &snap.dmesg_tail {
                max_seq = max_seq.max(ev.seq);
                if ring.len() >= self.dmesg_capacity {
                    ring.pop_front();
                }
                ring.push_back(ev.clone());
            }
            if max_seq > 0 {
                let _ = self
                    .seq_counter
                    .fetch_max(max_seq.saturating_add(1), Ordering::Relaxed);
            }
        }
    }

    pub fn register_module(&self, mut module: Box<dyn KernelModule>) -> Result<()> {
        let id = module.id().to_string();
        let fw = *self.firewall_mode.read();
        if fw.blocks_literature_leakage() && self.literature_gated_nics.read().contains(&id) {
            module.set_firewall_blocked(Some(fw.as_str().to_string()));
        }
        self.modules
            .write()
            .insert(id.clone(), Arc::new(Mutex::new(module)));
        self.emit_event(
            "modprobe",
            EventLevel::Info,
            "MOD_REGISTER",
            None,
            format!("Registered module '{id}'"),
            json!({ "module_id": id }),
        );
        let _ = self.sync_proc_fs();
        Ok(())
    }

    pub fn enable_module(&self, id: &str) -> Result<ModuleSnapshot> {
        let target_arc = self
            .modules
            .read()
            .get(id)
            .cloned()
            .ok_or_else(|| anyhow!("Unknown kernel module: {id}"))?;

        let (snap, target_slot) = {
            let mut m = target_arc.lock();
            if let ModuleState::BlockedByFirewall { policy } = m.state() {
                drop(m);
                self.emit_event(
                    "firewall",
                    EventLevel::Warn,
                    "FW_EACCES",
                    None,
                    format!("Blocked enabling '{id}' under firewall policy '{policy}'"),
                    json!({ "module_id": id, "policy": policy }),
                );
                let _ = self.sync_proc_fs();
                return Err(anyhow!(
                    "EACCES: module '{id}' is blocked by active firewall policy '{policy}'"
                ));
            }
            m.on_attach()?;
            (m.snapshot(), m.slot())
        };

        // Enforce mutual exclusion in singleton policy slots (`Scheduler`, `Mmu`, `Firewall`)
        if target_slot.is_mutually_exclusive() {
            let siblings: Vec<(String, SharedModEntry)> = self
                .modules
                .read()
                .iter()
                .filter(|(k, _)| k.as_str() != id)
                .map(|(k, v)| (k.clone(), Arc::clone(v)))
                .collect();
            for (_, sib_arc) in siblings {
                let mut sib = sib_arc.lock();
                if sib.slot() == target_slot && sib.state().is_active() {
                    let _ = sib.on_detach();
                }
            }
        }

        self.emit_event(
            "insmod",
            EventLevel::Notice,
            "MOD_ATTACH",
            None,
            format!("Attached module '{id}' -> ACTIVE"),
            json!({ "module_id": id, "slot": snap.slot_code }),
        );
        let _ = self.sync_proc_fs();
        Ok(snap)
    }

    pub fn disable_module(&self, id: &str) -> Result<ModuleSnapshot> {
        let target_arc = self
            .modules
            .read()
            .get(id)
            .cloned()
            .ok_or_else(|| anyhow!("Unknown kernel module: {id}"))?;
        let snap = {
            let mut m = target_arc.lock();
            m.on_detach()?;
            m.snapshot()
        };
        self.emit_event(
            "rmmod",
            EventLevel::Notice,
            "MOD_DETACH",
            None,
            format!("Detached module '{id}' -> fallback ({})", snap.fallback),
            json!({ "module_id": id, "fallback": snap.fallback }),
        );
        let _ = self.sync_proc_fs();
        Ok(snap)
    }

    pub fn is_module_active(&self, id: &str) -> bool {
        let opt = self.modules.read().get(id).cloned();
        opt.map(|m| m.lock().state().is_active()).unwrap_or(false)
    }

    pub fn record_module_call(&self, id: &str, trapped_or_errored: bool) {
        if let Some(m) = self.modules.read().get(id).cloned() {
            m.lock().record_invocation(trapped_or_errored);
        }
        let _ = self.sync_proc_fs();
    }

    /// Invokes a module hook WITHOUT holding the global `modules` map lock!
    pub fn invoke_module_hook(&self, id: &str, payload: &Value) -> Result<Value> {
        let target_arc = self
            .modules
            .read()
            .get(id)
            .cloned()
            .ok_or_else(|| anyhow!("Unknown kernel module: {id}"))?;
        let res = target_arc.lock().invoke_hook(payload);
        let _ = self.sync_proc_fs();
        res
    }

    /// Runs all active external (`stdio`) modules in `slot` (e.g. `ModuleSlot::Trap`).
    pub fn invoke_active_external_hooks(
        &self,
        slot: ModuleSlot,
        payload: &Value,
    ) -> Vec<(String, Result<Value>)> {
        let candidates: Vec<(String, SharedModEntry)> = self
            .modules
            .read()
            .iter()
            .map(|(k, v)| (k.clone(), Arc::clone(v)))
            .collect();

        let mut results = Vec::new();
        for (id, entry) in candidates {
            let should_run = {
                let g = entry.lock();
                g.slot() == slot && g.is_external_hook() && g.state().is_active()
            };
            if should_run {
                let out = entry.lock().invoke_hook(payload);
                results.push((id, out));
            }
        }
        if !results.is_empty() {
            let _ = self.sync_proc_fs();
        }
        results
    }

    pub fn set_firewall_mode(&self, mode: FirewallMode) {
        *self.firewall_mode.write() = mode;
        let gated = self.literature_gated_nics.read().clone();
        let all_mods: Vec<(String, SharedModEntry)> = self
            .modules
            .read()
            .iter()
            .map(|(k, v)| (k.clone(), Arc::clone(v)))
            .collect();

        for (id, entry) in all_mods {
            let mut m = entry.lock();
            if gated.contains(&id) {
                if mode.blocks_literature_leakage() {
                    m.set_firewall_blocked(Some(mode.as_str().to_string()));
                    m.set_enabled(false);
                } else {
                    m.set_firewall_blocked(None);
                    m.set_enabled(true);
                }
            } else if id == "fw_biomystery" {
                m.set_enabled(mode == FirewallMode::BenchmarkBiomystery);
            } else if id == "fw_open" {
                m.set_enabled(mode == FirewallMode::OpenDiscovery);
            }
        }

        self.emit_event(
            "firewall",
            EventLevel::Notice,
            "FW_MODE_SWITCH",
            None,
            format!("Switched kernel firewall profile to '{}'", mode.as_str()),
            json!({ "firewall_mode": mode.as_str() }),
        );
        let _ = self.sync_proc_fs();
    }

    pub fn firewall_mode(&self) -> FirewallMode {
        *self.firewall_mode.read()
    }

    pub fn apply_profile(&self, profile: &ProfileConfig) -> Result<()> {
        self.set_firewall_mode(profile.firewall_mode);
        for id in &profile.disabled_modules {
            if self.modules.read().contains_key(id) {
                let _ = self.disable_module(id);
            }
        }
        for id in &profile.enabled_modules {
            if self.modules.read().contains_key(id) {
                let _ = self.enable_module(id);
            }
        }
        self.emit_event(
            "profile",
            EventLevel::Info,
            "PROFILE_APPLIED",
            None,
            format!(
                "Applied profile '{}' ({})",
                profile.name, profile.description
            ),
            json!({ "profile": profile.name }),
        );
        self.sync_proc_fs()
    }

    pub fn lsmod(&self) -> Vec<ModuleSnapshot> {
        let entries: Vec<SharedModEntry> = self.modules.read().values().cloned().collect();
        entries.into_iter().map(|m| m.lock().snapshot()).collect()
    }

    pub fn spawn_proc(
        &self,
        ppid: u32,
        role: impl Into<String>,
        isolated_context: bool,
        fork_context: bool,
        cow_branch: impl Into<String>,
        max_turns: u32,
    ) -> u32 {
        let pid = self.next_pid.fetch_add(1, Ordering::Relaxed);
        let role_str = role.into();
        let branch_str = cow_branch.into();
        let desc = ProcessDescriptor {
            pid,
            ppid,
            role: role_str.clone(),
            isolated_context,
            fork_context,
            cow_branch: branch_str.clone(),
            status: ProcStatus::Running,
            turn: 0,
            max_turns,
            tokens_used: 0,
            cached_tokens_read: 0,
            estimated_cost_usd: 0.0,
            last_activity: "spawned via clone()".to_string(),
        };
        self.processes.write().insert(pid, desc);
        self.emit_event(
            "sched",
            EventLevel::Info,
            "PROC_CLONE",
            Some(pid),
            format!(
                "Spawned PID {pid} ({role_str}, ppid={ppid}, fork_context={fork_context}, branch={branch_str})"
            ),
            json!({ "pid": pid, "ppid": ppid, "role": role_str, "fork_context": fork_context }),
        );
        let _ = self.sync_proc_fs();
        pid
    }

    pub fn update_proc<F>(&self, pid: u32, f: F)
    where
        F: FnOnce(&mut ProcessDescriptor),
    {
        if let Some(p) = self.processes.write().get_mut(&pid) {
            f(p);
        }
        let _ = self.sync_proc_fs();
    }

    pub fn ps(&self) -> Vec<ProcessDescriptor> {
        self.processes.read().values().cloned().collect()
    }

    pub fn set_mmu_telemetry(&self, val: Value) {
        *self.mmu_telemetry.write() = val;
        let _ = self.sync_proc_fs();
    }

    pub fn set_io_telemetry(&self, val: Value) {
        *self.io_telemetry.write() = val;
        let _ = self.sync_proc_fs();
    }

    pub fn emit_event(
        &self,
        subsystem: impl Into<String>,
        level: EventLevel,
        code: impl Into<String>,
        pid: Option<u32>,
        message: impl Into<String>,
        details: Value,
    ) -> KernelEvent {
        let elapsed_ms = u64::try_from(self.boot_instant.elapsed().as_millis()).unwrap_or(u64::MAX);
        let ev = KernelEvent {
            seq: self.seq_counter.fetch_add(1, Ordering::Relaxed),
            timestamp_utc: Utc::now(),
            elapsed_ms,
            subsystem: subsystem.into(),
            level,
            code: code.into(),
            pid,
            message: message.into(),
            details,
        };
        if self.dmesg_capacity > 0 {
            let mut ring = self.dmesg.write();
            if ring.len() >= self.dmesg_capacity {
                ring.pop_front();
            }
            ring.push_back(ev.clone());
        }
        ev
    }

    pub fn dmesg(&self, limit: Option<usize>) -> Vec<KernelEvent> {
        let ring = self.dmesg.read();
        match limit {
            Some(n) if ring.len() > n => ring.iter().skip(ring.len() - n).cloned().collect(),
            _ => ring.iter().cloned().collect(),
        }
    }

    pub fn full_snapshot(&self) -> ProcFsSnapshot {
        let modules = self.lsmod();
        let active_modules = modules.iter().filter(|m| m.state.is_active()).count();
        let uptime_ms = u64::try_from(self.boot_instant.elapsed().as_millis()).unwrap_or(u64::MAX);
        ProcFsSnapshot {
            generated_at: Utc::now(),
            uptime_ms,
            firewall_mode: *self.firewall_mode.read(),
            active_modules,
            total_modules: modules.len(),
            modules,
            processes: self.ps(),
            mmu_state: self.mmu_telemetry.read().clone(),
            io_state: self.io_telemetry.read().clone(),
            dmesg_tail: self.dmesg(Some(100)),
        }
    }

    /// Serialized, buffered, race-free atomic flush across all bound `/proc/cloneos` mirrors.
    pub fn sync_proc_fs(&self) -> Result<()> {
        let roots = self.proc_roots.read().clone();
        if roots.is_empty() {
            return Ok(());
        }
        let _guard = self.sync_lock.lock();
        let snap = self.full_snapshot();
        let events = self.dmesg(None);

        for root in roots {
            fs::create_dir_all(&root)?;
            write_atomic_json(&root, "snapshot.json", &snap)?;
            write_atomic_json(&root, "modules.json", &snap.modules)?;
            write_atomic_json(&root, "procs.json", &snap.processes)?;
            write_atomic_json(&root, "mmu.json", &snap.mmu_state)?;
            write_atomic_json(&root, "io.json", &snap.io_state)?;

            let nonce = Uuid::new_v4().simple();
            let dmesg_tmp = root.join(format!(".dmesg.{nonce}.tmp"));
            {
                let mut f = BufWriter::with_capacity(64 * 1024, fs::File::create(&dmesg_tmp)?);
                for ev in &events {
                    serde_json::to_writer(&mut f, ev)?;
                    f.write_all(b"\n")?;
                }
                f.flush()?;
            }
            fs::rename(&dmesg_tmp, root.join("dmesg.jsonl"))?;
        }
        Ok(())
    }
}

fn write_atomic_json<T: Serialize>(dir: &Path, filename: &str, val: &T) -> Result<()> {
    let nonce = Uuid::new_v4().simple();
    let tmp = dir.join(format!(".{filename}.{nonce}.tmp"));
    let dest = dir.join(filename);
    let bytes = serde_json::to_vec_pretty(val)?;
    fs::write(&tmp, bytes)?;
    fs::rename(&tmp, dest)?;
    Ok(())
}

pub struct SimpleFlagModule {
    meta: ModuleMeta,
    extra_telemetry: Value,
}

impl SimpleFlagModule {
    pub fn new(
        id: impl Into<String>,
        slot: ModuleSlot,
        description: impl Into<String>,
        fallback: impl Into<String>,
        enabled: bool,
        extra_telemetry: Value,
    ) -> Self {
        Self {
            meta: ModuleMeta::new(id, slot, description, fallback, enabled),
            extra_telemetry,
        }
    }
}

impl KernelModule for SimpleFlagModule {
    fn id(&self) -> &str {
        &self.meta.id
    }
    fn slot(&self) -> ModuleSlot {
        self.meta.slot
    }
    fn description(&self) -> &str {
        &self.meta.description
    }
    fn fallback_behavior(&self) -> &str {
        &self.meta.fallback
    }
    fn state(&self) -> ModuleState {
        self.meta.current_state()
    }
    fn set_enabled(&mut self, enabled: bool) {
        self.meta.enabled = enabled;
    }
    fn set_firewall_blocked(&mut self, policy: Option<String>) {
        self.meta.blocked_policy = policy;
    }
    fn record_invocation(&mut self, trapped_or_errored: bool) {
        self.meta.invocations += 1;
        if trapped_or_errored {
            self.meta.errors_or_traps += 1;
        }
    }
    fn invocations(&self) -> u64 {
        self.meta.invocations
    }
    fn errors_or_traps(&self) -> u64 {
        self.meta.errors_or_traps
    }
    fn restore_counters(&mut self, invocations: u64, errors_or_traps: u64) {
        self.meta.invocations = invocations;
        self.meta.errors_or_traps = errors_or_traps;
    }
    fn telemetry(&self) -> Value {
        self.extra_telemetry.clone()
    }
}

pub type SharedKernelBus = Arc<KernelBus>;

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn hot_swap_mutual_exclusion_and_multi_mirror_proc_sync() {
        let dir_a = tempdir().unwrap();
        let dir_b = tempdir().unwrap();
        let bus = KernelBus::new(128);
        bus.bind_proc_root(dir_a.path()).unwrap();
        bus.add_proc_mirror(dir_b.path()).unwrap();

        bus.register_module(Box::new(SimpleFlagModule::new(
            "sched_cow_clone",
            ModuleSlot::Scheduler,
            "CoW scheduler",
            "sched_single",
            true,
            json!({}),
        )))
        .unwrap();
        bus.register_module(Box::new(SimpleFlagModule::new(
            "sched_single",
            ModuleSlot::Scheduler,
            "Single scheduler",
            "none",
            false,
            json!({}),
        )))
        .unwrap();
        bus.register_module(Box::new(SimpleFlagModule::new(
            "nic_openalex",
            ModuleSlot::Nic,
            "OpenAlex driver",
            "detached",
            true,
            json!({}),
        )))
        .unwrap();

        // Enabling `sched_single` must automatically detach `sched_cow_clone` (mutual exclusion)!
        bus.enable_module("sched_single").unwrap();
        assert!(bus.is_module_active("sched_single"));
        assert!(!bus.is_module_active("sched_cow_clone"));

        assert!(!bus.is_module_active("nic_openalex"));
        bus.set_firewall_mode(FirewallMode::OpenDiscovery);
        assert!(bus.is_module_active("nic_openalex"));

        assert!(dir_a.path().join("snapshot.json").exists());
        assert!(dir_b.path().join("snapshot.json").exists());
    }
}
