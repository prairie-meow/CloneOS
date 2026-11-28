//! CloneOS Virtual Memory Manager (`cloneos-mmu`).
//!
//! Enforces:
//! 1. **L1 Immutable Prefix (`prefix_sha256`):** System prompt + 6 static syscall schemas never mutate.
//! 2. **Ingestion-Time Disk Swap:** Head (50L) + Tail (150L) stdout cap (`<=12 KiB` strict byte ceiling
//!    even for wide lines) & `>4 KiB` API payload offload.
//! 3. **Sawtooth Compaction + Non-Lossy `KernelState` Ledger:** Replaces prior compaction checkpoints
//!    cleanly (never stacking), requires net reduction, union-merges `pinned_negative_constraints`,
//!    `verified_facts`, and `dead_end_ledger`, and appends tail constraint recitations every `K` turns.

use anyhow::{anyhow, Result};
use cloneos_module::{KernelModule, ModuleMeta, ModuleSlot, ModuleState};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

pub const DEFAULT_HEAD_LINES: usize = 50;
pub const DEFAULT_TAIL_LINES: usize = 150;
pub const DEFAULT_MAX_INLINE_STDOUT_BYTES: usize = 12 * 1024;
pub const DEFAULT_MAX_INLINE_API_BYTES: usize = 4 * 1024;
const SAWTOOTH_CHECKPOINT_PREFIX: &str = "[CloneOS Sawtooth MMU Compaction Checkpoint";

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    User,
    Assistant,
    Tool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SyscallInvocation {
    pub call_id: String,
    pub name: String,
    pub arguments: Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TurnMessage {
    pub role: Role,
    pub content: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<SyscallInvocation>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub image_path: Option<PathBuf>,
    pub est_tokens: usize,
}

impl TurnMessage {
    pub fn user(text: impl Into<String>) -> Self {
        let content = text.into();
        let est_tokens = estimate_tokens(&content);
        Self {
            role: Role::User,
            content,
            tool_calls: vec![],
            tool_call_id: None,
            tool_name: None,
            image_path: None,
            est_tokens,
        }
    }

    pub fn user_with_image(text: impl Into<String>, image_path: impl Into<PathBuf>) -> Self {
        let content = text.into();
        let est_tokens = estimate_tokens(&content) + 768;
        Self {
            role: Role::User,
            content,
            tool_calls: vec![],
            tool_call_id: None,
            tool_name: None,
            image_path: Some(image_path.into()),
            est_tokens,
        }
    }

    pub fn assistant(text: impl Into<String>, tool_calls: Vec<SyscallInvocation>) -> Self {
        let content = text.into();
        let calls_str = serde_json::to_string(&tool_calls).unwrap_or_default();
        let est_tokens = estimate_tokens(&content) + estimate_tokens(&calls_str);
        Self {
            role: Role::Assistant,
            content,
            tool_calls,
            tool_call_id: None,
            tool_name: None,
            image_path: None,
            est_tokens,
        }
    }

    pub fn tool_result(
        call_id: impl Into<String>,
        tool_name: impl Into<String>,
        text: impl Into<String>,
    ) -> Self {
        Self::tool_result_with_image(call_id, tool_name, text, None)
    }

    pub fn tool_result_with_image(
        call_id: impl Into<String>,
        tool_name: impl Into<String>,
        text: impl Into<String>,
        image_path: Option<PathBuf>,
    ) -> Self {
        let content = text.into();
        let img_tok = if image_path.is_some() { 768 } else { 0 };
        let est_tokens = estimate_tokens(&content) + img_tok;
        Self {
            role: Role::Tool,
            content,
            tool_calls: vec![],
            tool_call_id: Some(call_id.into()),
            tool_name: Some(tool_name.into()),
            image_path,
            est_tokens,
        }
    }
}

pub fn estimate_tokens(text: &str) -> usize {
    (text.len() / 4).max(1)
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct DeadEndRecord {
    pub attempt: String,
    pub failure_reason: String,
    pub resolution_hint: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ArtifactRecord {
    pub path: String,
    pub sha256: String,
    pub producer_script: Option<String>,
    pub verified: bool,
}

/// Non-lossy kernel page table immune to prose summarization amnesia.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct KernelStateLedger {
    pub pinned_negative_constraints: Vec<String>,
    pub dead_end_ledger: Vec<DeadEndRecord>,
    pub verified_facts: BTreeMap<String, String>,
    pub artifact_registry: Vec<ArtifactRecord>,
}

impl KernelStateLedger {
    pub fn pin_negative_constraint(&mut self, constraint: impl Into<String>) {
        let c = constraint.into();
        if !self.pinned_negative_constraints.contains(&c) {
            self.pinned_negative_constraints.push(c);
        }
    }

    pub fn record_dead_end(
        &mut self,
        attempt: impl Into<String>,
        failure_reason: impl Into<String>,
        resolution_hint: impl Into<String>,
    ) {
        let rec = DeadEndRecord {
            attempt: attempt.into(),
            failure_reason: failure_reason.into(),
            resolution_hint: resolution_hint.into(),
        };
        if !self.dead_end_ledger.contains(&rec) {
            self.dead_end_ledger.push(rec);
        }
    }

    pub fn set_fact(&mut self, key: impl Into<String>, val: impl Into<String>) {
        self.verified_facts.insert(key.into(), val.into());
    }

    pub fn register_artifact(&mut self, rec: ArtifactRecord) {
        if let Some(existing) = self
            .artifact_registry
            .iter_mut()
            .find(|a| a.path == rec.path)
        {
            *existing = rec;
        } else {
            self.artifact_registry.push(rec);
        }
    }

    /// Formats a compact tail recitation block injected at `tool_result` tail without touching Index 0.
    pub fn format_tail_recitation(&self) -> Option<String> {
        if self.pinned_negative_constraints.is_empty()
            && self.verified_facts.is_empty()
            && self.dead_end_ledger.is_empty()
        {
            return None;
        }
        let mut out = String::from("\n<active_constraints_reminder>\n");
        if !self.pinned_negative_constraints.is_empty() {
            out.push_str("PINNED NEGATIVE CONSTRAINTS (MUST OBEY):\n");
            for c in &self.pinned_negative_constraints {
                out.push_str(&format!("- {c}\n"));
            }
        }
        if !self.verified_facts.is_empty() {
            out.push_str("VERIFIED KERNEL FACTS:\n");
            for (k, v) in &self.verified_facts {
                out.push_str(&format!("- {k}: {v}\n"));
            }
        }
        if !self.dead_end_ledger.is_empty() {
            out.push_str("REJECTED DEAD ENDS (DO NOT REPEAT):\n");
            for d in self.dead_end_ledger.iter().rev().take(8) {
                out.push_str(&format!(
                    "- {} -> FAILED ({}) | HINT: {}\n",
                    d.attempt, d.failure_reason, d.resolution_hint
                ));
            }
        }
        out.push_str("</active_constraints_reminder>");
        Some(out)
    }
}

/// Deterministically ordered 6-syscall schema definitions (100% static across entire session).
pub fn canonical_syscall_schemas() -> Value {
    json!([
        {
            "name": "sys_inspect",
            "description": "Out-of-core Bio-ACI inspection of BAM, VCF, FASTQ, FASTA, BED, GTF, .h5ad, .mtx, Parquet, CSV/TSV, PDB/mmCIF, mzML, or scientific figures/gels (with optional `grid_crop` multimodal visual overlay).",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": { "type": "string", "description": "File or directory path to inspect" },
                    "grid_crop": { "type": "string", "description": "Optional normalized x1,y1,x2,y2 in 0.0..1.0 to overlay 10% ruler grid and attach visual image frame" },
                    "invert": { "type": "boolean", "default": false, "description": "Invert dark-background gel/blot images when rendering grid_crop" }
                },
                "required": ["path"]
            }
        },
        {
            "name": "sys_slice",
            "description": "Stream bounded records (<=100 rows) or genomic regions from large biological datasets without RAM blowup.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": { "type": "string" },
                    "region": { "type": "string", "description": "Optional genomic interval e.g. chr17:7668402-7687550" },
                    "limit": { "type": "integer", "default": 25 }
                },
                "required": ["path"]
            }
        },
        {
            "name": "sys_exec",
            "description": "Execute bash/Python/R in the CoW workspace with `set -euo pipefail`. Long jobs auto-background; outputs auto-swap to disk.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": { "type": "string" },
                    "background": { "type": "boolean", "default": false }
                },
                "required": ["command"]
            }
        },
        {
            "name": "sys_api",
            "description": "Query a connected Bio-API NIC driver (blast, enrichr, ucsc, ncbi, ensembl, uniprot, mygene, pdb, openalex, europepmc, chembl, opentargets) subject to kernel firewall policy.",
            "parameters": {
                "type": "object",
                "properties": {
                    "driver": { "type": "string", "description": "Driver key e.g. blast, enrichr, ucsc, ncbi, ensembl, uniprot, mygene, pdb" },
                    "endpoint": { "type": "string", "description": "Optional sub-endpoint: blastp/blastn/blastp:swissprot; Enrichr libs e.g. miRTarBase_2017,ENCODE_and_ChEA_Consensus_TFs_from_ChIP-X,KEGG_2021_Human; UCSC batch_sequence (pass 'genome=hg38;bed=/data/input/peaks.bed;top=30;window=150' for exact kernel-computed summit windows, or chr:start-end list) or getData/sequence; NCBI gene/taxonomy" },
                    "query": { "type": "string", "description": "Sequence, newline-separated gene list, search term, or UCSC param string" }
                },
                "required": ["driver", "query"]
            }
        },
        {
            "name": "sys_clone",
            "description": "Spawn an isolated sub-process (scout, hypothesis_worker with CoW workspace clone, or blind_auditor with fork_context=false).",
            "parameters": {
                "type": "object",
                "properties": {
                    "role": { "type": "string", "enum": ["scout", "hypothesis_worker", "blind_auditor"] },
                    "brief": { "type": "string" },
                    "fork_context": { "type": "boolean", "default": false }
                },
                "required": ["role", "brief"]
            }
        },
        {
            "name": "sys_submit",
            "description": "Submit final answer + reproducible script & artifact paths through the Ring 0 BioFault gate and Blind Auditor.",
            "parameters": {
                "type": "object",
                "properties": {
                    "answer": { "type": "string" },
                    "producer_script": { "type": "string" },
                    "evidence_artifacts": { "type": "array", "items": { "type": "string" } }
                },
                "required": ["answer", "producer_script", "evidence_artifacts"]
            }
        }
    ])
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct KvCacheAccounting {
    pub turns: u64,
    pub total_input_tokens: u64,
    pub cached_read_tokens: u64,
    pub cache_write_tokens: u64,
    pub uncached_input_tokens: u64,
    pub output_tokens: u64,
    pub compactions_triggered: u64,
    pub swapped_files_count: u64,
}

impl KvCacheAccounting {
    pub fn cache_hit_rate_pct(&self) -> f64 {
        if self.total_input_tokens == 0 {
            0.0
        } else {
            (self.cached_read_tokens as f64 / self.total_input_tokens as f64) * 100.0
        }
    }

    /// Computes % cost saved vs uncached baseline assuming 0.10x cache read and 1.25x write.
    pub fn estimated_cost_savings_pct(&self) -> f64 {
        if self.total_input_tokens == 0 {
            return 0.0;
        }
        let uncached_units = self.total_input_tokens as f64;
        let actual_units = (self.cached_read_tokens as f64 * 0.10)
            + (self.cache_write_tokens as f64 * 1.25)
            + (self.uncached_input_tokens as f64 * 1.0);
        if actual_units >= uncached_units {
            0.0
        } else {
            ((uncached_units - actual_units) / uncached_units) * 100.0
        }
    }
}

/// Core Virtual Memory Address Space for a single Kernel/Worker process.
pub struct VirtualMemorySpace {
    immutable_system_prompt: String,
    immutable_tools_json: Value,
    immutable_prefix_sha256: String,
    messages: Vec<TurnMessage>,
    pub ledger: KernelStateLedger,
    pub accounting: KvCacheAccounting,
    pub soft_ceiling_tokens: usize,
    pub target_floor_tokens: usize,
    pub recite_every_turns: u64,
    swap_dir: PathBuf,
    artifacts_dir: PathBuf,
    swap_seq: u64,
}

impl VirtualMemorySpace {
    pub fn new(
        system_prompt: impl Into<String>,
        workspace_dir: impl AsRef<Path>,
        soft_ceiling_tokens: usize,
        target_floor_tokens: usize,
    ) -> Result<Self> {
        let sys = system_prompt.into();
        let tools = canonical_syscall_schemas();
        let prefix_hash = compute_prefix_sha256(&sys, &tools);
        let swap_dir = workspace_dir.as_ref().join(".swap");
        let artifacts_dir = workspace_dir.as_ref().join("artifacts");
        fs::create_dir_all(&swap_dir)?;
        fs::create_dir_all(&artifacts_dir)?;

        Ok(Self {
            immutable_system_prompt: sys,
            immutable_tools_json: tools,
            immutable_prefix_sha256: prefix_hash,
            messages: Vec::new(),
            ledger: KernelStateLedger::default(),
            accounting: KvCacheAccounting::default(),
            soft_ceiling_tokens,
            target_floor_tokens,
            recite_every_turns: 8,
            swap_dir,
            artifacts_dir,
            swap_seq: 0,
        })
    }

    pub fn system_prompt(&self) -> &str {
        &self.immutable_system_prompt
    }

    pub fn tools_schema(&self) -> &Value {
        &self.immutable_tools_json
    }

    pub fn prefix_sha256(&self) -> &str {
        &self.immutable_prefix_sha256
    }

    /// Asserts that Index 0 (System + Tools) has not mutated by even 1 byte.
    pub fn verify_prefix_immutability(&self) -> Result<()> {
        let current =
            compute_prefix_sha256(&self.immutable_system_prompt, &self.immutable_tools_json);
        if current != self.immutable_prefix_sha256 {
            return Err(anyhow!(
                "PrefixCacheViolation: expected {}, got {}",
                self.immutable_prefix_sha256,
                current
            ));
        }
        Ok(())
    }

    pub fn active_context_tokens(&self) -> usize {
        estimate_tokens(&self.immutable_system_prompt)
            + estimate_tokens(&self.immutable_tools_json.to_string())
            + self.messages.iter().map(|m| m.est_tokens).sum::<usize>()
    }

    pub fn messages(&self) -> &[TurnMessage] {
        &self.messages
    }

    pub fn append_message(&mut self, msg: TurnMessage) {
        self.messages.push(msg);
    }

    /// Appends a tool result, performing ingestion-time Head+Tail swap-to-disk if oversized,
    /// and appending tail constraint recitation every `recite_every_turns` without breaking prefix cache.
    pub fn append_tool_observation(
        &mut self,
        call_id: impl Into<String>,
        tool_name: impl Into<String>,
        raw_output: &str,
        sawtooth_enabled: bool,
    ) -> Result<()> {
        self.append_tool_observation_with_image(
            call_id,
            tool_name,
            raw_output,
            None,
            sawtooth_enabled,
        )
    }

    /// Appends a tool result with an optional multimodal figure/gel attachment (`image_path`).
    pub fn append_tool_observation_with_image(
        &mut self,
        call_id: impl Into<String>,
        tool_name: impl Into<String>,
        raw_output: &str,
        image_path: Option<PathBuf>,
        sawtooth_enabled: bool,
    ) -> Result<()> {
        let processed = if sawtooth_enabled {
            self.offload_stdout_if_large(raw_output)?
        } else {
            raw_output.to_string()
        };

        let mut final_text = processed;
        if sawtooth_enabled
            && self.recite_every_turns > 0
            && (self.accounting.turns + 1).is_multiple_of(self.recite_every_turns)
        {
            if let Some(recitation) = self.ledger.format_tail_recitation() {
                final_text.push_str(&recitation);
            }
        }

        self.messages.push(TurnMessage::tool_result_with_image(
            call_id, tool_name, final_text, image_path,
        ));

        if sawtooth_enabled && self.active_context_tokens() > self.soft_ceiling_tokens {
            self.run_sawtooth_compaction();
        }
        Ok(())
    }

    /// Head (50L) + Tail (150L) ingestion truncation with strict `<= 12 KiB` inline byte bound
    /// and full output swapped to `.swap/cmd_<seq>.log`.
    pub fn offload_stdout_if_large(&mut self, raw: &str) -> Result<String> {
        let lines: Vec<&str> = raw.lines().collect();
        let max_lines = DEFAULT_HEAD_LINES + DEFAULT_TAIL_LINES;
        if raw.len() <= DEFAULT_MAX_INLINE_STDOUT_BYTES && lines.len() <= max_lines {
            return Ok(raw.to_string());
        }

        self.swap_seq += 1;
        self.accounting.swapped_files_count += 1;
        let log_path = self.swap_dir.join(format!("cmd_{:04}.log", self.swap_seq));
        fs::write(&log_path, raw.as_bytes())?;

        let half = DEFAULT_MAX_INLINE_STDOUT_BYTES / 2;
        if lines.len() > max_lines {
            let raw_head = lines[..DEFAULT_HEAD_LINES].join("\n");
            let raw_tail = lines[lines.len() - DEFAULT_TAIL_LINES..].join("\n");
            let head = safe_utf8_prefix(&raw_head, half);
            let tail = safe_utf8_suffix(&raw_tail, half);
            let omitted = lines.len() - max_lines;
            Ok(format!(
                "{head}\n\n[... CloneOS MMU swapped {omitted} middle lines ({} bytes total) to {} ...]\n\n{tail}",
                raw.len(),
                log_path.display()
            ))
        } else {
            let head = safe_utf8_prefix(raw, half);
            let tail = safe_utf8_suffix(raw, half);
            Ok(format!(
                "{head}\n\n[... CloneOS MMU swapped {} middle bytes to {} ...]\n\n{tail}",
                raw.len().saturating_sub(head.len() + tail.len()),
                log_path.display()
            ))
        }
    }

    /// Swaps bulky (>4KB) Bio-API payloads directly to `/workspace/artifacts/` and returns a compact pointer.
    pub fn offload_api_payload(&mut self, driver: &str, payload: &Value) -> Result<Value> {
        let pretty = serde_json::to_string_pretty(payload)?;
        if pretty.len() <= DEFAULT_MAX_INLINE_API_BYTES {
            return Ok(payload.clone());
        }
        let mut hasher = Sha256::new();
        hasher.update(pretty.as_bytes());
        let sha = hex::encode(hasher.finalize());
        let short_sha = &sha[..10];
        let safe_drv: String = driver
            .chars()
            .filter(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '-')
            .collect();
        let dest = self
            .artifacts_dir
            .join(format!("api_{safe_drv}_{short_sha}.json"));
        fs::write(&dest, pretty.as_bytes())?;
        self.accounting.swapped_files_count += 1;

        let preview = match payload {
            Value::Array(arr) => json!({
                "kind": "array",
                "total_items": arr.len(),
                "preview_top3": arr.iter().take(3).cloned().collect::<Vec<_>>(),
            }),
            Value::Object(map) => json!({
                "kind": "object",
                "top_level_keys": map.keys().take(15).cloned().collect::<Vec<_>>(),
            }),
            _ => json!({ "byte_len": pretty.len() }),
        };

        Ok(json!({
            "cloneos_offloaded_artifact": dest.display().to_string(),
            "sha256": sha,
            "byte_len": pretty.len(),
            "digest": preview,
            "hint": "Inspect or parse this artifact directly in Python/R or via sys_inspect."
        }))
    }

    /// Batch-amortized Sawtooth compaction: keeps initial task brief + single replaced `KernelStateLedger`
    /// checkpoint + recent tail messages, preserving atomic `assistant -> tool_result` groups and
    /// committing only when compaction strictly reduces message/token footprint.
    pub fn run_sawtooth_compaction(&mut self) {
        if self.messages.is_empty() {
            return;
        }
        let history_start = if self
            .messages
            .get(1)
            .map(|m| m.content.starts_with(SAWTOOTH_CHECKPOINT_PREFIX))
            .unwrap_or(false)
        {
            2
        } else {
            1
        };

        if self.messages.len() <= history_start + 4 {
            return;
        }

        let first_user = self.messages[0].clone();
        let mut tail_tokens = 0usize;
        let mut keep_start = self.messages.len();
        for idx in (history_start..self.messages.len()).rev() {
            tail_tokens += self.messages[idx].est_tokens;
            keep_start = idx;
            if tail_tokens >= self.target_floor_tokens / 2 && self.messages[idx].role != Role::Tool
            {
                break;
            }
        }
        // Never orphan a Role::Tool message from its preceding Assistant tool_calls turn!
        while keep_start > history_start && self.messages[keep_start].role == Role::Tool {
            keep_start -= 1;
        }

        // If keep_start landed right at history_start, advance past at least one complete old turn group
        if keep_start <= history_start {
            let mut probe = history_start + 1;
            while probe < self.messages.len() && self.messages[probe].role == Role::Tool {
                probe += 1;
            }
            if probe < self.messages.len() {
                keep_start = probe;
            } else {
                return;
            }
        }

        let next_seq = self.accounting.compactions_triggered + 1;
        let ledger_json = serde_json::to_string_pretty(&self.ledger).unwrap_or_default();
        let checkpoint = TurnMessage::user(format!(
            "{SAWTOOTH_CHECKPOINT_PREFIX} #{next_seq} — Condensed turns 1..{}]\n\
             NON-LOSSY KERNEL STATE LEDGER:\n```json\n{ledger_json}\n```",
            keep_start.saturating_sub(1),
        ));

        let old_tokens: usize = self.messages.iter().map(|m| m.est_tokens).sum();
        let mut rebuilt = Vec::with_capacity(2 + (self.messages.len() - keep_start));
        rebuilt.push(first_user);
        rebuilt.push(checkpoint);
        rebuilt.extend_from_slice(&self.messages[keep_start..]);
        let new_tokens: usize = rebuilt.iter().map(|m| m.est_tokens).sum();

        if rebuilt.len() < self.messages.len() && new_tokens < old_tokens {
            self.accounting.compactions_triggered = next_seq;
            self.messages = rebuilt;
        }
    }

    pub fn record_turn_usage(
        &mut self,
        input_tokens: u64,
        cached_read: u64,
        cache_write: u64,
        output_tokens: u64,
    ) {
        self.accounting.turns += 1;
        self.accounting.total_input_tokens += input_tokens;
        self.accounting.cached_read_tokens += cached_read;
        self.accounting.cache_write_tokens += cache_write;
        self.accounting.uncached_input_tokens +=
            input_tokens.saturating_sub(cached_read + cache_write);
        self.accounting.output_tokens += output_tokens;
    }

    pub fn telemetry_snapshot(&self) -> Value {
        json!({
            "prefix_sha256": self.immutable_prefix_sha256,
            "active_context_tokens": self.active_context_tokens(),
            "soft_ceiling_tokens": self.soft_ceiling_tokens,
            "target_floor_tokens": self.target_floor_tokens,
            "message_count": self.messages.len(),
            "kv_cache_hit_pct": (self.accounting.cache_hit_rate_pct() * 10.0).round() / 10.0,
            "estimated_cost_savings_pct": (self.accounting.estimated_cost_savings_pct() * 10.0).round() / 10.0,
            "compactions_triggered": self.accounting.compactions_triggered,
            "swapped_files_count": self.accounting.swapped_files_count,
            "pinned_negative_constraints": self.ledger.pinned_negative_constraints,
            "dead_end_count": self.ledger.dead_end_ledger.len(),
            "verified_facts": self.ledger.verified_facts,
        })
    }
}

pub fn compute_prefix_sha256(sys: &str, tools: &Value) -> String {
    let mut hasher = Sha256::new();
    hasher.update(sys.as_bytes());
    hasher.update(b"\0");
    hasher.update(tools.to_string().as_bytes());
    hex::encode(hasher.finalize())
}

fn safe_utf8_prefix(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut end = max_bytes;
    while !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

fn safe_utf8_suffix(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut start = s.len() - max_bytes;
    while !s.is_char_boundary(start) {
        start += 1;
    }
    &s[start..]
}

/// Hot-swappable `mmu_sawtooth` module registered on [`cloneos_module::KernelBus`].
pub struct SawtoothMmuModule {
    meta: ModuleMeta,
}

impl SawtoothMmuModule {
    pub fn new(enabled: bool) -> Self {
        Self {
            meta: ModuleMeta::new(
                "mmu_sawtooth",
                ModuleSlot::Mmu,
                "Append-only prefix KV-cache + Head/Tail swap + Non-lossy Sawtooth ledger",
                "mmu_passthrough (unbounded raw stdout)",
                enabled,
            ),
        }
    }
}

impl KernelModule for SawtoothMmuModule {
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
        json!({
            "head_lines": DEFAULT_HEAD_LINES,
            "tail_lines": DEFAULT_TAIL_LINES,
            "max_inline_stdout_bytes": DEFAULT_MAX_INLINE_STDOUT_BYTES,
            "max_inline_api_bytes": DEFAULT_MAX_INLINE_API_BYTES,
        })
    }
}

/// Passthrough MMU module (`mmu_passthrough`) for minimal/ablation profiles.
pub struct PassthroughMmuModule {
    meta: ModuleMeta,
}

impl PassthroughMmuModule {
    pub fn new(enabled: bool) -> Self {
        Self {
            meta: ModuleMeta::new(
                "mmu_passthrough",
                ModuleSlot::Mmu,
                "Unbounded passthrough context window (ablation baseline, no swap/compaction)",
                "none",
                enabled,
            ),
        }
    }
}

impl KernelModule for PassthroughMmuModule {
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
        json!({ "policy": "passthrough_unbounded" })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn head_tail_swap_enforces_byte_cap_and_sawtooth_replaces_checkpoint_cleanly() {
        let dir = tempdir().unwrap();
        let mut mmu =
            VirtualMemorySpace::new("You are CloneOS PID 3.", dir.path(), 1_400, 400).unwrap();
        let initial_sha = mmu.prefix_sha256().to_string();

        mmu.ledger
            .pin_negative_constraint("EXCLUDE donor_04 (RIN < 4.0 outlier)");
        mmu.ledger.set_fact("genome_build", "GRCh38 / hg38");
        mmu.ledger.record_dead_end(
            "DESeq2 ~ batch + condition",
            "batch_2 100% collinear with treated",
            "Use within-batch_1 contrast",
        );

        mmu.append_message(TurnMessage::user("Investigate mystery dataset."));

        // Simulate 300 wide lines (each 500 bytes = 150 KB) to verify BOTH line cap AND 12 KiB byte cap!
        let wide_line = "A".repeat(500);
        let huge_stdout = (0..300)
            .map(|i| format!("##contig=<ID=chr_scaffold_{i},pad={wide_line}>"))
            .collect::<Vec<_>>()
            .join("\n");

        let preview = mmu.offload_stdout_if_large(&huge_stdout).unwrap();
        assert!(
            preview.len() <= DEFAULT_MAX_INLINE_STDOUT_BYTES + 256,
            "Expected inline preview <= ~12KiB, got {} bytes",
            preview.len()
        );

        for turn in 0..12 {
            let cid = format!("call_{turn}");
            mmu.append_message(TurnMessage::assistant(
                "Inspecting...",
                vec![SyscallInvocation {
                    call_id: cid.clone(),
                    name: "sys_exec".into(),
                    arguments: json!({"command": "head sample.vcf"}),
                }],
            ));
            mmu.append_tool_observation(&cid, "sys_exec", &huge_stdout, true)
                .unwrap();
            mmu.record_turn_usage(20_000, 18_500, 500, 250);
        }

        mmu.verify_prefix_immutability().unwrap();
        assert_eq!(mmu.prefix_sha256(), initial_sha);
        assert!(mmu.accounting.swapped_files_count >= 12);
        assert!(mmu.accounting.compactions_triggered >= 1);
        assert!(mmu.accounting.cache_hit_rate_pct() > 90.0);

        // Verify checkpoints never stack (at most 1 checkpoint message in `messages`)
        let checkpoint_count = mmu
            .messages()
            .iter()
            .filter(|m| m.content.starts_with(SAWTOOTH_CHECKPOINT_PREFIX))
            .count();
        assert_eq!(checkpoint_count, 1);

        // Non-lossy ledger facts, hints, and negative constraints survive Sawtooth compaction intact
        let recitation = mmu.ledger.format_tail_recitation().unwrap();
        assert!(recitation.contains("EXCLUDE donor_04"));
        assert!(recitation.contains("GRCh38 / hg38"));
        assert!(recitation.contains("within-batch_1 contrast"));
    }
}
