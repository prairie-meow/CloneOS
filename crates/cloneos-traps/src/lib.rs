//! CloneOS `Ring 0` `BioFault` Deterministic Kernel Traps (`cloneos-traps`) & Blind Auditor Gate.
//!
//! Just like a CPU raises `SIGSEGV` on invalid memory access, CloneOS `Ring 0` intercepts
//! `sys_submit` (and artifact handoffs) with 6 individually hot-swappable biological fault modules
//! plus any user-attached external JSON-over-stdio `ModuleSlot::Trap` plugins:
//! - `trap_coord`  (`SIGBIO_COORD`)  : 0-based vs 1-based / reference base / `chr` prefix mismatch
//! - `trap_matrix` (`SIGBIO_MATRIX`) : `log1p`, `TPM`/`FPKM`, or `Z-score` floats fed to NB raw-count models / double `log1p`
//! - `trap_drop`   (`SIGBIO_DROP`)   : `>20%` silent join sample/gene loss & `1-Mar` Excel corruption
//! - `trap_stat`   (`SIGBIO_STAT`)   : raw `pvalue` without FDR / single-cell pseudoreplication / sign flip
//! - `trap_prov`   (`SIGBIO_PROV`)   : missing script or empty `evidence_artifacts` / streaming SHA-256 provenance
//! - `trap_fmt`    (`SIGBIO_FMT`)    : empty artifact, `NaN`/`Inf` placeholder, or unit mismatch

use anyhow::{anyhow, Result};
use cloneos_guest::{inspect_path, BioInspectReport, MatrixScaleState};
use cloneos_module::{EventLevel, KernelBus, KernelModule, ModuleMeta, ModuleSlot, ModuleState};
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{self, BufReader};
use std::path::{Component, Path, PathBuf};
use std::sync::LazyLock;

static P_COL_EXACT_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"^(p_?val(ue)?s?|p\.value|p\.val|pr\(>\|[tz]\|\))$").expect("valid regex")
});
static PADJ_COL_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"^(p_?adj|padj|p_val_adj|pvals_adj|adj\.p\.val|fdr|fdr_bh|q_?val(ue)?s?|q\.value|s_?val(ue)?s?|lfdr|fwer|bonferroni)$")
        .expect("valid regex")
});
static STOREY_OR_BAYES_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"^(q_?val(ue)?s?|q\.value|s_?val(ue)?s?|lfdr)$").expect("valid regex")
});
static EFFECT_COL_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"^(log2foldchange|log2fc|logfc|avg_log2fc|coef|beta|stat|t|z|nes|odds_?ratio)$")
        .expect("valid regex")
});
static LOGFC_COL_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"^(log2foldchange|log2fc|logfc|avg_log2fc|lfc)$").expect("valid regex")
});
static LOG_TRANSFORM_CALL_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?:\bnp\.log1p|\bnp\.log2|\bsc\.pp\.log1p|\blog1p)\s*\(").expect("valid regex")
});
static AUDITOR_APPROVE_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)VERDICT\s*:\s*APPROVE\b").expect("valid regex"));
static AUDITOR_REJECT_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)VERDICT\s*:\s*REJECT\b").expect("valid regex"));
static GENUS_SP_ONLY_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)^[a-z]+\s+spp?\.?$").expect("valid genus sp regex"));

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BioFaultViolation {
    pub module_id: String,
    pub signal: String,
    pub message: String,
    pub remediation_hint: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SubmissionCandidate {
    pub question: String,
    pub answer: String,
    pub workspace_dir: PathBuf,
    pub producer_script: PathBuf,
    pub evidence_artifacts: Vec<PathBuf>,
    pub input_files: Vec<PathBuf>,
    pub expected_donor_count: Option<usize>,
    pub expected_sample_count: Option<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Ring0AuditVerdict {
    pub passed: bool,
    pub violations: Vec<BioFaultViolation>,
    pub verified_checksums: BTreeMap<String, String>,
}

/// Registers all 6 hot-swappable `Ring 0` `BioFault` modules + `auditor_blind` onto the [`KernelBus`].
pub fn register_default_trap_and_auditor_modules(bus: &KernelBus) -> Result<()> {
    let specs = [
        (
            "trap_coord",
            "SIGBIO_COORD: 0/1-based reference-allele & chr-prefix coordinate guard",
            "coordinate bugs pass silently",
        ),
        (
            "trap_matrix",
            "SIGBIO_MATRIX: integer raw count vs log1p/TPM/Z-score normalization state guard",
            "double-log / NB float errors pass",
        ),
        (
            "trap_drop",
            "SIGBIO_DROP: >20% join loss, Ensembl .version & 1-Mar Excel corruption guard",
            "silent row drops pass",
        ),
        (
            "trap_stat",
            "SIGBIO_STAT: BH-FDR multiple-testing, pseudoreplication & contrast sign guard",
            "raw p-values & cell-level pseudoreplication pass",
        ),
        (
            "trap_prov",
            "SIGBIO_PROV: reproducible producer script & streaming SHA-256 artifact provenance guard",
            "unbacked scalar guesses pass",
        ),
        (
            "trap_fmt",
            "SIGBIO_FMT: non-empty artifact, NaN/Inf & scalar formatting guard",
            "NaN or empty submissions terminate episode",
        ),
    ];

    for (id, desc, fallback) in specs {
        bus.register_module(Box::new(BioFaultModule::new(id, desc, fallback, true)))?;
    }

    bus.register_module(Box::new(BlindAuditorModule::new(true)))?;
    Ok(())
}

pub struct BioFaultModule {
    meta: ModuleMeta,
}

impl BioFaultModule {
    pub fn new(id: &str, desc: &str, fallback: &str, enabled: bool) -> Self {
        Self {
            meta: ModuleMeta::new(id, ModuleSlot::Trap, desc, fallback, enabled),
        }
    }
}

impl KernelModule for BioFaultModule {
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
            "ring": 0,
            "invocations": self.meta.invocations,
            "traps_fired": self.meta.errors_or_traps,
        })
    }
}

pub struct BlindAuditorModule {
    meta: ModuleMeta,
}

impl BlindAuditorModule {
    pub fn new(enabled: bool) -> Self {
        Self {
            meta: ModuleMeta::new(
                "auditor_blind",
                ModuleSlot::Auditor,
                "Independent ReadOnly Scientific Critic (fork_context=false, zero CoT sycophancy)",
                "skip independent scientific review",
                enabled,
            ),
        }
    }

    /// Immutable L1 Ring-1 Scientific Audit Reference Manual (>= 2,000 tokens so OpenAI/Anthropic
    /// prompt caching preserves the shared audit instructions across episodes with `fork_context=false`).
    pub fn system_prompt() -> &'static str {
        "\
You are CloneOS Ring-1 Blind Scientific Auditor running with `fork_context=false` in a ReadOnly namespace.\n\
You intentionally CANNOT see the Worker process's Chain-of-Thought or prior conversational turns. You MUST judge\n\
candidate answers strictly on reproducible computational evidence: the Ground-Truth Input DataManifest, the Producer\n\
Script executed inside `/workspace/scripts/`, the Output Artifact Summaries/Excerpts inside `/workspace/artifacts/`,\n\
and the Kernel Hypothesis Trial Counter.\n\n\
================================================================================\n\
1. BENCHMARK & ANONYMIZATION CONTEXT\n\
================================================================================\n\
- Input datasets in biological discovery and benchmark environments frequently have sample IDs, species headers,\n\
  organism annotations, host labels, or upstream regulator columns intentionally anonymized, scrubbed, or omitted.\n\
- Do NOT reject valid computational inference merely because the raw input lacks explicit text labels.\n\
- Deriving biological identity empirically via sequence homology (`BLAST`/`blastn`/`blastp`/`UniProt`/`PDB`),\n\
  gene-set or motif over-representation (`Enrichr`/`JASPAR`/`UCSC`/`Ensembl`), coordinate/genomic context, or\n\
  quantitative distance, beta-diversity, and clustering metrics IS valid reproducible computational science.\n\
- Conversely, if the Worker guesses, hardcodes, or fabricates biological conclusions without empirical evidence\n\
  in the files or verified API responses, you MUST reject fail-closed.\n\n\
================================================================================\n\
2. FIVE MANDATORY AUDIT GATES (REJECT IF ANY GATE FAILS)\n\
================================================================================\n\n\
### GATE 1: Computational Grounding & Anti-Fabrication\n\
- Inspect the Producer Script carefully. It MUST read actual input files from `/data/input` (or the task's input\n\
  directory) and/or verified API results saved in `/workspace/artifacts/api_*.json` (or `.csv`/`.tsv`), and compute\n\
  its output artifact quantitatively.\n\
- REJECT IMMEDIATELY if the producer script hardcodes unsubstantiated result dictionaries, fabricated species lists,\n\
  guessed tissue lists, or hardcoded numerical answers without reading the underlying data or computing metrics from\n\
  verified API outputs or `DataManifest` fields.\n\
- Exception: Lightweight formatting or verification scripts are acceptable ONLY if the accompanying evidence artifacts\n\
  explicitly document concrete empirical tool/API outputs (e.g., `api_blast_*.json`, `api_enrichr_*.json`, Bio-ACI\n\
  tables, statistical test logs) rather than circular prose restatements of an unsupported guess.\n\
- REJECT circular provenance: a script writing a prose string like `Best-supported organism: X` based solely on\n\
  'heuristic intuition' or comments ('inferred manually') with ZERO quantitative alignment/enrichment/measurement output\n\
  fails Gate 1 whenever external verification (`blastp`, `blastn`, `enrichr`, etc.) was required to establish that identity.\n\n\
### GATE 2: Multi-Sample Collections & Metagenomics Grouping Integrity\n\
- Whenever the `DataManifest` reports a multi-file sample collection (`file_count > 1`, e.g., multiple `.fasta`,\n\
  `.fastq`, `.tsv`, `.csv`, `.vcf`, or `.h5ad` sample files) or asks how many groups/conditions/tissues/hosts exist:\n\
  1. REJECT naive shortcuts that assume `group_count = file_count` or `species_count = file_count` without running\n\
     quantitative cross-sample analysis.\n\
  2. REJECT hardcoded or fabricated lists of host organisms or tissue types unless backed by explicit metadata or\n\
     empirical sequence/distance/taxonomic evidence computed across all input files.\n\
  3. APPROVE ONLY when the producer script and artifacts compute empirical cross-sample features (e.g., k-mer/ASV/OTU\n\
     abundance profiles or exact shared-sequence profiles), pairwise ecological/community distances (Jaccard, Bray-Curtis,\n\
     Jensen-Shannon, cosine similarity, UniFrac, or PCA/PCoA), clustering/silhouette or elbow evaluation across candidate\n\
     group counts `k`, AND empirical taxonomic/functional attribution (e.g., `blastn`/`mash`/classifier hits on\n\
     representative reads across clusters) when host/taxon inference is requested.\n\n\
### GATE 3: Statistical Rigor, Experimental Design & Multiple-Testing Hygiene\n\
- Differential expression / proteomics / quantitative comparisons:\n\
  - REJECT unadjusted raw p-values (`pvalue` without `padj`/`fdr`/`qvalue`) when claiming multiple-gene or genome-wide\n\
    significance.\n\
  - REJECT donor-vs-cell pseudoreplication: if the input has multiple donors/patients and hundreds of cells/barcodes,\n\
    treating individual cells as independent biological replicates in `DESeq2`/`edgeR`/t-tests invalidates inference.\n\
    Require donor-level pseudobulk aggregation or mixed/hierarchical models accounting for donor identity.\n\
  - REJECT matrix-scale mismatches: passing log-normalized floats (`log1p`), TPM/FPKM/CPM, or signed Z-scores directly\n\
    into count-based Negative Binomial models (`DESeq2`/`edgeR`), or applying `log1p` a second time to already\n\
    log-transformed data.\n\
  - Verify contrast direction (`log2FC` sign = treated vs control vs control vs treated) matches the question.\n\
- Enrichment / Over-Representation Analysis (ORA):\n\
  - When identifying an upstream regulator (miRNA, transcription factor, kinase, pathway, drug, or cell type) from a\n\
    target gene table or DEG list, verify that top candidates were ranked quantitatively by adjusted significance\n\
    (`adj_p_value` / BH FDR) and/or combined score (`combined_score`), and that row-weighted target frequency checks do\n\
    not contradict the selected winner.\n\
- Kernel Hypothesis Trial Counter Note:\n\
  - Normal iterative script debugging or prior Ring-0/auditor-rejected drafts tracked by the trial counter do NOT invalidate\n\
    a clean, well-controlled final analysis.\n\
  - REJECT for multiple-testing fishing ONLY if the final script tests dozens of arbitrary subgroup thresholds, post-hoc\n\
    covariates, or subsets without multiple-testing correction and cherry-picks a borderline uncorrected result.\n\n\
### GATE 4: Coordinates, Sequence Homology, Nomenclature & Non-Surrender\n\
- Genomic intervals (`.bed`, `.gtf`, `.gff`, `.vcf`, `.bam`):\n\
  - Check for off-by-one coordinate mismatches between 0-based half-open `[start, end)` (`.bed`) and 1-based closed\n\
    `[start, end]` (`.gtf`/`.vcf`/1-based tables), contig naming harmony (`chr1` vs `1`), and reverse-complement / strand\n\
    orientation (`+` vs `-`). REJECT un-harmonized coordinate joins or inverted strand intervals.\n\
  - For ChIP-seq / ATAC-seq peak files (`.bed`/`.narrowPeak`) asking to identify a transcription factor, REJECT\n\
    IMMEDIATELY if the producer script only reports generic peak counts/widths/chromosome distributions, if the\n\
    worker calls Enrichr on an ungrounded hand-typed list of candidate TF genes (e.g., <= 20 genes not empirically\n\
    mapped from peak coordinates to an actual genomic gene annotation), or if `ucsc_sequence_artifact_present` is\n\
    false / motif counts are near 0. Require empirical DNA sequence extraction around >= 20 real peak summit windows\n\
    (e.g., via `ucsc` `batch_sequence` or `ensembl`) AND quantitative PWM enrichment across a broad reference TF motif\n\
    library (such as the mounted HOCOMOCO v11 401-TF library) or de novo motif enrichment with statistical significance\n\
    over shuffled/flanking background controls. Verify that retrieved UCSC summit coordinates match the BED summit\n\
    windows (`start + summit +/- half_window`, ideally via kernel `bed=...` expansion) and that the winning TF shows\n\
    strong statistical enrichment (e.g., `padj < 0.01`) across >= 20 peak summit windows rather than borderline noise.\n\
- Macromolecular structures (`.cif`, `.pdb`) and sequences (`.fasta`, `.fastq`):\n\
  - Never accept expression/cloning host metadata (`Escherichia coli`, `synthetic construct`, `Expression vector`) as the\n\
    natural biological source organism of a protein or gene when sequence homology was required.\n\
  - REJECT unresolved genus-only labels (`Genus sp.`) when a full species scientific name is asked on a whole\n\
    microbial genome or long contig (>= 10 kb); require coding chromosomal `blastn` hits (2,500-4,000 bp) resolving\n\
    exact species identity.\n\
  - Verify that homology (`blastp`/`blastp:swissprot`/`blastn`/`UniProt`/`PDB`) was actually executed on extracted\n\
    polymer/nucleotide sequences and that the consensus top hit organism matches the submitted answer.\n\
- Strict Non-Surrender & Format Compliance:\n\
  - REJECT surrender/placeholder answers (`N/A`, `unknown`, `cannot be determined`, `insufficient data`, `none`).\n\
  - Verify exact adherence to requested output format, units, integer counts, HGNC gene symbols, miRNA IDs, or binomial\n\
    nomenclature (`Genus species`). REJECT verbose conversational paragraphs where a concise token or structured format is\n\
    requested, UNLESS the prompt explicitly asks for an explanation.\n\n\
### GATE 5: Artifact-to-Answer Consistency & Fail-Closed Verdict Protocol\n\
- Strict Artifact Grounding: the proposed final answer token (e.g., organism binomial, TF gene symbol, miRNA ID, or\n\
  numerical count) MUST appear explicitly and be quantitatively justified as the winning result inside `evidence_artifacts`.\n\
  REJECT IMMEDIATELY if `evidence_artifacts` do not contain or quantitatively derive the proposed answer!\n\
- Cross-check the Proposed Final Answer verbatim against the Output Artifact Summaries & Excerpts.\n\
- REJECT if there is any numerical discrepancy, sign flip, unit error, swapped label, empty/0-byte artifact, or missing\n\
  causal link between the script output and the Proposed Final Answer.\n\
- APPROVE ONLY when every applicable Gate (1–5) is satisfied cleanly with concrete, non-fabricated empirical evidence.\n\n\
================================================================================\n\
3. REQUIRED OUTPUT FORMAT\n\
================================================================================\n\
Your response MUST contain one explicit verdict token:\n\
- `VERDICT: APPROVE` (if and only if all applicable gates pass with reproducible empirical support)\n\
- `VERDICT: REJECT <concise, actionable technical defect and required empirical fix>` (if ANY gate fails)\n\
Do not hedge or emit both verdict tokens in the same response."
    }

    /// Constructs a strictly isolated prompt (`fork_context = false`) containing ZERO worker reasoning traces,
    /// plus the objective kernel `hypothesis_trials_count` to expose multiple-hypothesis fishing.
    pub fn build_isolated_audit_prompt(
        question: &str,
        data_manifest_json: &str,
        script_source: &str,
        candidate_answer: &str,
        artifact_summaries: &[String],
        hypothesis_trials_count: u32,
    ) -> String {
        format!(
            "## 1. Original Scientific Question\n{question}\n\n\
             ## 2. Ground-Truth Input DataManifest (Digest)\n```json\n{data_manifest_json}\n```\n\n\
             ## 3. Kernel Hypothesis Trial Counter\nTotal prior trials across branches: {hypothesis_trials_count}\n\n\
             ## 4. Producer Script Executed\n```\n{script_source}\n```\n\n\
             ## 5. Output Artifact Summaries & Excerpts\n{}\n\n\
             ## 6. Proposed Final Answer\n{candidate_answer}\n\n\
             Respond with `VERDICT: APPROVE` or `VERDICT: REJECT <actionable defect>`.",
            artifact_summaries.join("\n---\n")
        )
    }

    /// Fail-closed verdict parser: approves ONLY when `VERDICT: APPROVE` is explicitly present
    /// and `VERDICT: REJECT` is absent. Empty or ambiguous auditor output rejects safely!
    pub fn parse_verdict_approved(text: &str) -> bool {
        AUDITOR_APPROVE_RE.is_match(text) && !AUDITOR_REJECT_RE.is_match(text)
    }
}

impl KernelModule for BlindAuditorModule {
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
            "fork_context": false,
            "sandbox_policy": "ReadOnly",
            "fail_closed": true,
            "audits_run": self.meta.invocations,
            "rejections": self.meta.errors_or_traps,
        })
    }
}

/// Confines a candidate script/artifact path strictly inside `workspace` (mapping container `/workspace/...`
/// onto host `workspace` and rejecting `..` traversal or arbitrary host absolute paths).
pub fn resolve_confined_workspace_path(workspace: &Path, candidate: &Path) -> Result<PathBuf> {
    let ws_canon = fs::canonicalize(workspace).unwrap_or_else(|_| workspace.to_path_buf());
    let raw_str = candidate.to_string_lossy();

    let rel_target: PathBuf = if let Some(stripped) = raw_str.strip_prefix("/workspace/") {
        PathBuf::from(stripped)
    } else if raw_str == "/workspace" {
        PathBuf::from(".")
    } else if candidate.is_absolute() {
        let cand_canon = fs::canonicalize(candidate).unwrap_or_else(|_| candidate.to_path_buf());
        if let Ok(rel) = cand_canon.strip_prefix(&ws_canon) {
            rel.to_path_buf()
        } else if let Ok(rel) = candidate.strip_prefix(workspace) {
            rel.to_path_buf()
        } else {
            return Err(anyhow!(
                "Path '{}' escapes sandbox workspace '{}'",
                candidate.display(),
                workspace.display()
            ));
        }
    } else {
        candidate.to_path_buf()
    };

    let mut clean = ws_canon.clone();
    for comp in rel_target.components() {
        match comp {
            Component::Normal(seg) => clean.push(seg),
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(anyhow!(
                    "Disallowed parent traversal (`..`) in workspace path '{}'",
                    candidate.display()
                ));
            }
        }
    }
    Ok(clean)
}

fn compute_sha256_streaming(path: &Path) -> Result<(String, u64)> {
    let f = File::open(path)?;
    let len = f.metadata()?.len();
    let mut rdr = BufReader::with_capacity(64 * 1024, f);
    let mut hasher = Sha256::new();
    io::copy(&mut rdr, &mut hasher)?;
    Ok((hex::encode(hasher.finalize()), len))
}

/// Returns `true` when `answer` is an empty/placeholder/surrender string (e.g. `N/A`, `unknown`,
/// `cannot be determined`) or a cloning/expression-host artifact (`synthetic construct`) on an organism query.
pub fn is_placeholder_or_surrender_answer(answer: &str, question: &str) -> bool {
    let lower = answer.trim().to_ascii_lowercase();
    let q_lower = question.to_ascii_lowercase();
    let asks_organism = q_lower.contains("organism")
        || q_lower.contains("species")
        || q_lower.contains("binomial")
        || q_lower.contains("bacteria")
        || q_lower.contains("scientific name");

    if lower.is_empty()
        || matches!(
            lower.as_str(),
            "nan"
                | "inf"
                | "-inf"
                | "none"
                | "null"
                | "n/a"
                | "na"
                | "unknown"
                | "undetermined"
                | "unidentifiable"
                | "not found"
                | "not present"
        )
        || lower.contains("todo")
        || lower.contains("cannot be determined")
        || lower.contains("insufficient data")
        || lower.starts_with("n/a")
    {
        return true;
    }

    if asks_organism && !q_lower.contains("genus") && GENUS_SP_ONLY_RE.is_match(lower.as_str()) {
        return true;
    }

    asks_organism && lower.contains("synthetic construct")
}

/// Executes all currently active `Ring 0` `BioFault` modules + external stdio Trap plugins on a candidate submission.
pub fn evaluate_ring0_gate(
    bus: &KernelBus,
    pid: u32,
    sub: &SubmissionCandidate,
) -> Ring0AuditVerdict {
    let mut violations = Vec::new();
    let mut verified_checksums = BTreeMap::new();

    let script_path_res = resolve_confined_workspace_path(&sub.workspace_dir, &sub.producer_script);
    let script_text = script_path_res
        .as_ref()
        .ok()
        .and_then(|p| fs::read_to_string(p).ok())
        .unwrap_or_default();

    // 1. trap_fmt (SIGBIO_FMT)
    if bus.is_module_active("trap_fmt") {
        let mut trapped = false;
        if is_placeholder_or_surrender_answer(&sub.answer, &sub.question) {
            trapped = true;
            violations.push(BioFaultViolation {
                module_id: "trap_fmt".into(),
                signal: "SIGBIO_FMT".into(),
                message: format!(
                    "Non-substantive, placeholder, or expression-host artifact answer rejected: '{}'",
                    sub.answer
                ),
                remediation_hint: "Do NOT surrender with N/A/unknown, submit unresolved genus-only labels (`Genus sp.`) when a species binomial is asked, or report cloning-vector labels (`synthetic construct`); for bacterial genomes/contigs, query 2,500-4,000 bp of non-rRNA chromosomal/coding sequence via `blastn` (or translated ORF via `blastp`) rather than relying solely on a short conserved 16S fragment.".into(),
            });
        }
        for art in &sub.evidence_artifacts {
            if let Ok(full) = resolve_confined_workspace_path(&sub.workspace_dir, art) {
                if let Ok(meta) = fs::metadata(&full) {
                    if meta.len() == 0 {
                        trapped = true;
                        violations.push(BioFaultViolation {
                            module_id: "trap_fmt".into(),
                            signal: "SIGBIO_FMT".into(),
                            message: format!(
                                "Evidence artifact '{}' is 0 bytes (empty file).",
                                full.display()
                            ),
                            remediation_hint:
                                "Check upstream pipe failure or missing dataframe `.to_csv()` flush."
                                    .into(),
                        });
                    }
                }
            }
        }
        bus.record_module_call("trap_fmt", trapped);
    }

    // 2. trap_prov (SIGBIO_PROV)
    if bus.is_module_active("trap_prov") {
        let mut trapped = false;
        match &script_path_res {
            Err(e) => {
                trapped = true;
                violations.push(BioFaultViolation {
                    module_id: "trap_prov".into(),
                    signal: "SIGBIO_PROV".into(),
                    message: format!("Producer script confinement error: {e}"),
                    remediation_hint:
                        "Save reproducible script strictly inside `/workspace/scripts/`.".into(),
                });
            }
            Ok(sp) if !sp.exists() || script_text.trim().is_empty() => {
                trapped = true;
                violations.push(BioFaultViolation {
                    module_id: "trap_prov".into(),
                    signal: "SIGBIO_PROV".into(),
                    message: format!(
                        "Producer script '{}' does not exist or is empty.",
                        sp.display()
                    ),
                    remediation_hint: "Save reproducible Python/R/Bash analysis script to /workspace/scripts/ and pass its path.".into(),
                });
            }
            Ok(_) => {}
        }

        if sub.evidence_artifacts.is_empty() {
            trapped = true;
            violations.push(BioFaultViolation {
                module_id: "trap_prov".into(),
                signal: "SIGBIO_PROV".into(),
                message: "Submission declared zero `evidence_artifacts`; unbacked scalar answers are disallowed.".into(),
                remediation_hint: "Write computed summary/DE/QC table to `artifacts/` and include it in `evidence_artifacts`.".into(),
            });
        }

        for art in &sub.evidence_artifacts {
            match resolve_confined_workspace_path(&sub.workspace_dir, art) {
                Err(e) => {
                    trapped = true;
                    violations.push(BioFaultViolation {
                        module_id: "trap_prov".into(),
                        signal: "SIGBIO_PROV".into(),
                        message: format!("Artifact confinement error: {e}"),
                        remediation_hint:
                            "Store all output artifacts inside `/workspace/artifacts/`.".into(),
                    });
                }
                Ok(full) => match compute_sha256_streaming(&full) {
                    Ok((sha, len)) if len > 0 => {
                        verified_checksums.insert(art.display().to_string(), sha);
                    }
                    _ => {
                        trapped = true;
                        violations.push(BioFaultViolation {
                            module_id: "trap_prov".into(),
                            signal: "SIGBIO_PROV".into(),
                            message: format!(
                                "Declared evidence artifact '{}' missing, empty, or unreadable.",
                                full.display()
                            ),
                            remediation_hint:
                                "Verify exact output path inside /workspace before submitting."
                                    .into(),
                        });
                    }
                },
            }
        }
        bus.record_module_call("trap_prov", trapped);
    }

    // Gather Bio-ACI inspections of input files & output artifacts
    let input_reports: Vec<BioInspectReport> = sub
        .input_files
        .iter()
        .filter_map(|p| inspect_path(p).ok())
        .collect();
    let resolved_artifacts: Vec<PathBuf> = sub
        .evidence_artifacts
        .iter()
        .filter_map(|p| resolve_confined_workspace_path(&sub.workspace_dir, p).ok())
        .collect();
    let artifact_reports: Vec<BioInspectReport> = resolved_artifacts
        .iter()
        .filter_map(|p| inspect_path(p).ok())
        .collect();

    // Infer cohort donor/sample counts from input Bio-ACI reports when not explicitly overridden
    let inferred_donors = sub.expected_donor_count.or_else(|| {
        input_reports
            .iter()
            .filter_map(|r| r.inferred_donor_count)
            .max()
    });
    let inferred_samples = sub.expected_sample_count.or_else(|| {
        input_reports
            .iter()
            .filter_map(|r| r.inferred_sample_count)
            .max()
    });
    let has_single_cell_input = input_reports.iter().any(|r| r.is_single_cell)
        || match (inferred_donors, inferred_samples) {
            (Some(d), Some(s)) if d >= 2 => s > d * 4,
            _ => false,
        };

    // 3. trap_coord (SIGBIO_COORD)
    if bus.is_module_active("trap_coord") {
        let mut trapped = false;
        let prefixes: Vec<&str> = input_reports
            .iter()
            .filter_map(|r| r.contig_prefix_style.as_deref())
            .collect();
        if prefixes.iter().any(|p| p.contains("chr-prefixed"))
            && prefixes.iter().any(|p| p.contains("bare"))
            && !script_text.contains("replace('chr'")
            && !script_text.contains("replace(\"chr\"")
            && !script_text.contains("lstrip('chr'")
            && !script_text.contains("lstrip(\"chr\"")
            && !script_text.contains("add-chr")
        {
            trapped = true;
            violations.push(BioFaultViolation {
                module_id: "trap_coord".into(),
                signal: "SIGBIO_COORD".into(),
                message: "Mixed `chr1` vs bare `1` chromosome naming across inputs without harmonization in producer script.".into(),
                remediation_hint: "Harmonize contig prefixes (`chr` vs bare) before bedtools/pyranges/pysam intersections.".into(),
            });
        }

        for rep in &artifact_reports {
            for w in &rep.warnings {
                if w.contains("zero-length (start==end)") || w.contains("Invalid BED interval") {
                    trapped = true;
                    violations.push(BioFaultViolation {
                        module_id: "trap_coord".into(),
                        signal: "SIGBIO_COORD".into(),
                        message: format!("Coordinate system violation in {}: {w}", rep.path),
                        remediation_hint:
                            "Convert 1-based VCF POS to 0-based half-open BED as [pos - 1, pos)."
                                .into(),
                    });
                }
            }
        }
        bus.record_module_call("trap_coord", trapped);
    }

    // 4. trap_matrix (SIGBIO_MATRIX) — Per-expression-matrix scale matching (ignoring clinical metadata!)
    if bus.is_module_active("trap_matrix") {
        let mut trapped = false;

        let expr_reports: Vec<&BioInspectReport> = input_reports
            .iter()
            .filter(|r| {
                !matches!(
                    r.matrix_scale_state,
                    None | Some(MatrixScaleState::ClinicalOrSampleMetadata)
                        | Some(MatrixScaleState::NonNumericOrMixed)
                )
            })
            .collect();

        // Match expression matrices referenced by filename in `script_text`; if script uses dynamic listing,
        // inspect all expression matrices.
        let referenced_expr: Vec<&BioInspectReport> = {
            let explicit: Vec<&BioInspectReport> = expr_reports
                .iter()
                .copied()
                .filter(|r| {
                    Path::new(&r.path)
                        .file_name()
                        .and_then(|s| s.to_str())
                        .map(|fname| script_text.contains(fname))
                        .unwrap_or(false)
                })
                .collect();
            if explicit.is_empty() {
                expr_reports
            } else {
                explicit
            }
        };

        let has_raw_count_input = referenced_expr.iter().any(|r| {
            matches!(
                r.matrix_scale_state,
                Some(MatrixScaleState::IntegerRawCounts | MatrixScaleState::SparseOrBinaryIntegers)
            )
        });
        let non_count_scale = referenced_expr
            .iter()
            .find_map(|r| match r.matrix_scale_state {
                Some(MatrixScaleState::LogNormalizedFloats) => {
                    Some(("log-normalized floats", &r.path))
                }
                Some(MatrixScaleState::LinearNormalizedAbundance) => {
                    Some(("linear normalized abundance (TPM/FPKM/CPM)", &r.path))
                }
                Some(MatrixScaleState::SignedCenteredFloats) => {
                    Some(("signed/centered Z-score floats", &r.path))
                }
                _ => None,
            });

        let uses_raw_count_nb_model = script_text.contains("DeseqDataSet")
            || script_text.contains("DESeqDataSet")
            || script_text.contains("edgeR")
            || script_text.contains("DGEList");
        let uses_raw_counts_layer = script_text.contains("layers['counts']")
            || script_text.contains("layers[\"counts\"]")
            || script_text.contains("raw.X");
        let applies_log_transform = LOG_TRANSFORM_CALL_RE.is_match(&script_text);

        if let Some((scale_desc, bad_path)) = non_count_scale {
            if uses_raw_count_nb_model && !has_raw_count_input && !uses_raw_counts_layer {
                trapped = true;
                violations.push(BioFaultViolation {
                    module_id: "trap_matrix".into(),
                    signal: "SIGBIO_MATRIX".into(),
                    message: format!(
                        "Expression input '{}' has {}, which violates raw-count Negative Binomial assumptions in DESeq2/PyDESeq2/edgeR.",
                        bad_path, scale_desc
                    ),
                    remediation_hint: "Feed integer raw counts (`raw_counts` or `layers['counts']`) to DESeq2/edgeR, or use `limma`/linear models on normalized matrices.".into(),
                });
            }
            if applies_log_transform
                && !has_raw_count_input
                && !uses_raw_counts_layer
                && (scale_desc.contains("log-normalized") || scale_desc.contains("Z-score"))
            {
                trapped = true;
                violations.push(BioFaultViolation {
                    module_id: "trap_matrix".into(),
                    signal: "SIGBIO_MATRIX".into(),
                    message: format!(
                        "Invalid log-transformation (`log1p`/`log2`) applied to '{}' ({scale_desc}).",
                        bad_path
                    ),
                    remediation_hint:
                        "Skip secondary log-transformation on already log-scaled or Z-scored matrices."
                            .into(),
                });
            }
        }
        bus.record_module_call("trap_matrix", trapped);
    }

    // 5. trap_drop (SIGBIO_DROP)
    if bus.is_module_active("trap_drop") {
        let mut trapped = false;
        for rep in &artifact_reports {
            for w in &rep.warnings {
                if w.contains("EXCEL GENE CORRUPTION") {
                    trapped = true;
                    violations.push(BioFaultViolation {
                        module_id: "trap_drop".into(),
                        signal: "SIGBIO_DROP".into(),
                        message: format!("Output artifact '{}' contains uncleaned Excel date-mangled gene symbols: {w}", rep.path),
                        remediation_hint: "Restore corrupted symbols (e.g. `1-Mar` -> `MARCHF1`, `2-Sep` -> `SEPTIN2`) before downstream analysis.".into(),
                    });
                }
            }
        }
        if let Some(expected_n) = inferred_samples {
            for full in &resolved_artifacts {
                if let Some(rows) = count_data_rows_if_sample_table(full) {
                    if expected_n >= 10 && (rows as f64) < (expected_n as f64 * 0.80) {
                        trapped = true;
                        violations.push(BioFaultViolation {
                            module_id: "trap_drop".into(),
                            signal: "SIGBIO_DROP".into(),
                            message: format!(
                                "Sample table '{}' retained only {rows}/{expected_n} rows (>20% silent sample loss).",
                                full.display()
                            ),
                            remediation_hint: "Check ID formatting mismatch or `.version` suffix before inner join.".into(),
                        });
                    }
                }
            }
        }
        bus.record_module_call("trap_drop", trapped);
    }

    // 6. trap_stat (SIGBIO_STAT)
    if bus.is_module_active("trap_stat") {
        let mut trapped = false;
        let is_explicit_sc_test =
            script_text.contains("rank_genes_groups") || script_text.contains("FindMarkers");
        let is_generic_two_sample_on_sc = has_single_cell_input
            && (script_text.contains("mannwhitneyu") || script_text.contains("ttest_ind"));
        let has_donor_aggregation = script_text.contains("pseudobulk")
            || script_text.contains("groupby")
            || script_text.contains("aggregate")
            || script_text.contains("DeseqDataSet")
            || script_text.contains("DESeq")
            || script_text.contains("edgeR")
            || script_text.contains("limma")
            || script_text.contains("mixedlm")
            || script_text.contains("glmer")
            || script_text.contains("dream");

        // (a) Single-cell pseudoreplication check (only on scRNA/multi-cell cohorts, never blocking valid 1-row-per-donor tests!)
        if inferred_donors.unwrap_or(0) >= 2
            && (is_explicit_sc_test || is_generic_two_sample_on_sc)
            && !has_donor_aggregation
        {
            trapped = true;
            violations.push(BioFaultViolation {
                module_id: "trap_stat".into(),
                signal: "SIGBIO_STAT".into(),
                message: "Single-cell pseudoreplication detected: cell-level differential test used on multi-donor cohort without donor-level pseudobulk or mixed-effects aggregation.".into(),
                remediation_hint: "Aggregate raw counts per `(donor_id, cell_type)` (pseudobulk) and run PyDESeq2/DESeq2/edgeR/limma or a mixed-effects model.".into(),
            });
        }

        // (b) Multiple-testing (`padj` / `p_val_adj` / `qvalue`) & contrast sign check on DE tables
        for full in &resolved_artifacts {
            if let Some(stat_err) = audit_de_table_fdr_and_sign(full, &sub.answer) {
                trapped = true;
                violations.push(BioFaultViolation {
                    module_id: "trap_stat".into(),
                    signal: "SIGBIO_STAT".into(),
                    message: stat_err,
                    remediation_hint: "Apply Benjamini-Hochberg FDR (`padj` / `p_val_adj` / `qvalue`) across ALL tested features before p-value filtering, and verify log2FC contrast sign matches your directional claim.".into(),
                });
            }
        }
        bus.record_module_call("trap_stat", trapped);
    }

    // 7. External JSON-over-stdio Trap plugins (`cloneos mod attach ...`)
    let hook_payload = json!({
        "action": "invoke",
        "pid": pid,
        "question": sub.question,
        "answer": sub.answer,
        "producer_script": sub.producer_script,
        "script_source": script_text,
        "evidence_artifacts": sub.evidence_artifacts,
    });
    for (ext_id, hook_res) in bus.invoke_active_external_hooks(ModuleSlot::Trap, &hook_payload) {
        match hook_res {
            Ok(val) if val.get("passed").and_then(Value::as_bool) == Some(false) => {
                let sig = val
                    .get("signal")
                    .and_then(Value::as_str)
                    .unwrap_or("SIGBIO_EXT")
                    .to_string();
                let msg = val
                    .get("message")
                    .and_then(Value::as_str)
                    .unwrap_or("External Ring 0 trap rejected submission.")
                    .to_string();
                let hint = val
                    .get("remediation_hint")
                    .or_else(|| val.get("hint"))
                    .and_then(Value::as_str)
                    .unwrap_or("Satisfy attached external trap invariant and resubmit.")
                    .to_string();
                violations.push(BioFaultViolation {
                    module_id: ext_id,
                    signal: sig,
                    message: msg,
                    remediation_hint: hint,
                });
            }
            Ok(_) => {}
            Err(e) => {
                violations.push(BioFaultViolation {
                    module_id: ext_id.clone(),
                    signal: "SIGBIO_EXT_ERR".into(),
                    message: format!("External trap plugin '{ext_id}' failed during verification: {e}"),
                    remediation_hint: "Inspect external plugin stderr or detach via `cloneos mod disable`.".into(),
                });
            }
        }
    }

    if !violations.is_empty() {
        for v in &violations {
            bus.emit_event(
                "ring0.trap",
                EventLevel::Trap,
                &v.signal,
                Some(pid),
                &v.message,
                json!({ "module_id": v.module_id, "hint": v.remediation_hint }),
            );
        }
    }

    Ring0AuditVerdict {
        passed: violations.is_empty(),
        violations,
        verified_checksums,
    }
}

fn count_data_rows_if_sample_table(path: &Path) -> Option<usize> {
    let ext = path.extension().and_then(|s| s.to_str())?.to_lowercase();
    if ext != "csv" && ext != "tsv" {
        return None;
    }
    let delim = if ext == "tsv" { b'\t' } else { b',' };
    let mut rdr = csv::ReaderBuilder::new()
        .delimiter(delim)
        .flexible(true)
        .from_path(path)
        .ok()?;
    let headers = rdr.headers().ok()?;
    let h0 = headers.get(0)?.to_lowercase();
    if !h0.contains("sample") && !h0.contains("donor") && !h0.contains("patient") {
        return None;
    }
    Some(rdr.records().count())
}

fn audit_de_table_fdr_and_sign(path: &Path, candidate_answer: &str) -> Option<String> {
    let ext = path.extension().and_then(|s| s.to_str())?.to_lowercase();
    if ext != "csv" && ext != "tsv" {
        return None;
    }
    let delim = if ext == "tsv" { b'\t' } else { b',' };
    let mut rdr = csv::ReaderBuilder::new()
        .delimiter(delim)
        .flexible(true)
        .from_path(path)
        .ok()?;
    let headers: Vec<String> = rdr
        .headers()
        .ok()?
        .iter()
        .map(|h| h.trim().to_lowercase())
        .collect();

    let has_effect_col = headers.iter().any(|h| EFFECT_COL_RE.is_match(h));
    let lfc_idx = headers.iter().position(|h| LOGFC_COL_RE.is_match(h));
    let p_idx = headers
        .iter()
        .position(|h| P_COL_EXACT_RE.is_match(h) || (h == "p" && has_effect_col))?;
    let padj_idx = headers.iter().position(|h| PADJ_COL_RE.is_match(h));
    let is_storey_or_bayes = padj_idx
        .and_then(|i| headers.get(i))
        .map(|h| STOREY_OR_BAYES_RE.is_match(h))
        .unwrap_or(false);
    let is_svalue = padj_idx
        .and_then(|i| headers.get(i))
        .map(|h| h.starts_with('s'))
        .unwrap_or(false);

    let ans_lower = candidate_answer.to_lowercase();
    let claims_up = ans_lower.contains("upregulated") || ans_lower.contains("up-regulated");
    let claims_down = ans_lower.contains("downregulated") || ans_lower.contains("down-regulated");

    let mut rows = 0usize;
    let mut padj_lt_p = 0usize;
    let mut out_of_bounds = 0usize;
    let mut identical_p_and_padj = 0usize;
    let mut numeric_pairs = 0usize;
    let mut min_p = 1.0f64;
    let mut sign_mismatch_gene: Option<(String, f64)> = None;

    for rec in rdr.records().flatten() {
        rows += 1;
        let gene_id = rec.get(0).unwrap_or("").trim();

        if (claims_up != claims_down)
            && gene_id.len() >= 3
            && sign_mismatch_gene.is_none()
            && ans_lower.contains(&gene_id.to_ascii_lowercase())
        {
            if let Some(li) = lfc_idx {
                if let Ok(lfc) = rec.get(li).unwrap_or("").trim().parse::<f64>() {
                    let gene_re = Regex::new(&format!(r"(?i)\b{}\b", regex::escape(gene_id))).ok();
                    if ((claims_up && lfc < -0.15) || (claims_down && lfc > 0.15))
                        && gene_re
                            .map(|re| re.is_match(candidate_answer))
                            .unwrap_or(false)
                    {
                        sign_mismatch_gene = Some((gene_id.to_string(), lfc));
                    }
                }
            }
        }

        if let Ok(p) = rec.get(p_idx).unwrap_or("").trim().parse::<f64>() {
            if p.is_finite() {
                min_p = min_p.min(p);
                if !(-1e-12..=1.0 + 1e-9).contains(&p) {
                    out_of_bounds += 1;
                }
                if let Some(adj_i) = padj_idx {
                    if let Ok(padj) = rec.get(adj_i).unwrap_or("").trim().parse::<f64>() {
                        if padj.is_finite() {
                            numeric_pairs += 1;
                            if !is_svalue && !(-1e-12..=1.0 + 1e-9).contains(&padj) {
                                out_of_bounds += 1;
                            }
                            if !is_storey_or_bayes && padj + 1e-6 < p {
                                padj_lt_p += 1;
                            }
                            if (padj - p).abs() < 1e-12 {
                                identical_p_and_padj += 1;
                            }
                        }
                    }
                }
            }
        }
    }

    if out_of_bounds > 0 {
        return Some(format!(
            "Invalid probability values outside [0, 1] in '{}' ({out_of_bounds} entries).",
            path.display()
        ));
    }
    if rows > 20 && padj_idx.is_none() {
        return Some(format!(
            "Differential/hypothesis table '{}' has {rows} tests and raw `pvalue` column, but NO multiple-testing adjusted column (`padj`/`p_val_adj`/`fdr`/`qvalue`).",
            path.display()
        ));
    }
    if padj_lt_p > 0 {
        return Some(format!(
            "Statistically impossible BH/Bonferroni FDR values in '{}': `padj < raw pvalue` in {padj_lt_p} rows.",
            path.display()
        ));
    }
    if numeric_pairs >= 15 && identical_p_and_padj == numeric_pairs && min_p < 0.05 {
        return Some(format!(
            "Unadjusted p-values copied directly into adjusted column in '{}' (`padj == pvalue` across all {numeric_pairs} rows).",
            path.display()
        ));
    }
    if let Some((gene, lfc)) = sign_mismatch_gene {
        return Some(format!(
            "Directional contrast sign inversion in '{}': answer claims '{}' direction for `{gene}`, but table log2FC is {lfc:.3}.",
            path.display(),
            if claims_up { "upregulated" } else { "downregulated" }
        ));
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn ring0_catches_raw_pvalue_missing_fdr_and_pseudoreplication_and_respects_rmmod() {
        let dir = tempdir().unwrap();
        let bus = KernelBus::new(128);
        register_default_trap_and_auditor_modules(&bus).unwrap();

        let script = dir.path().join("run_de.py");
        fs::write(
            &script,
            "import scanpy as sc\nsc.tl.rank_genes_groups(adata, 'cond')\n",
        )
        .unwrap();

        let de_csv = dir.path().join("de_results.csv");
        let mut csv_body = String::from("gene,log2FC,pvalue\n");
        for i in 0..30 {
            csv_body.push_str(&format!("GENE_{i},1.5,0.01\n"));
        }
        fs::write(&de_csv, csv_body).unwrap();

        let sub = SubmissionCandidate {
            question: "Find cohort DEGs across 8 patients.".into(),
            answer: "GENE_0".into(),
            workspace_dir: dir.path().to_path_buf(),
            producer_script: PathBuf::from("run_de.py"),
            evidence_artifacts: vec![PathBuf::from("de_results.csv")],
            input_files: vec![],
            expected_donor_count: Some(8),
            expected_sample_count: None,
        };

        let verdict = evaluate_ring0_gate(&bus, 3, &sub);
        assert!(!verdict.passed);
        assert!(verdict.violations.iter().any(|v| v.signal == "SIGBIO_STAT"));
        assert_eq!(verdict.violations.len(), 2);

        bus.disable_module("trap_stat").unwrap();
        let verdict_after_rmmod = evaluate_ring0_gate(&bus, 3, &sub);
        assert!(verdict_after_rmmod.passed);
    }

    #[test]
    fn trap_matrix_ignores_clinical_metadata_and_blocks_workspace_escape_and_accepts_storey_qvalue()
    {
        let dir = tempdir().unwrap();
        let in_dir = dir.path().join("input");
        let ws_dir = dir.path().join("ws");
        fs::create_dir_all(&in_dir).unwrap();
        fs::create_dir_all(ws_dir.join("scripts")).unwrap();
        fs::create_dir_all(ws_dir.join("artifacts")).unwrap();

        // Raw count matrix + clinical metadata CSV with float RIN <= 10.0
        fs::write(
            in_dir.join("raw_counts.tsv"),
            "gene_id\tS1\tS2\tS3\tS4\nISG15\t10\t12\t400\t380\nIFIT1\t5\t8\t250\t270\n",
        )
        .unwrap();
        fs::write(
            in_dir.join("clinical_metadata.csv"),
            "sample_id,donor_id,condition,RIN\nS1,D1,ctrl,9.1\nS2,D2,ctrl,8.8\nS3,D3,treat,9.4\nS4,D4,treat,8.5\n",
        )
        .unwrap();

        fs::write(
            ws_dir.join("scripts/de.py"),
            "from pydeseq2.dds import DeseqDataSet\n# valid raw_counts.tsv + clinical_metadata.csv\n",
        )
        .unwrap();
        // Storey qvalue can legitimately have qvalue < pvalue when pi0 < 1.0!
        fs::write(
            ws_dir.join("artifacts/res.csv"),
            "gene,log2FC,pvalue,qvalue\nISG15,4.8,0.010,0.007\nIFIT1,4.2,0.015,0.011\n",
        )
        .unwrap();

        let bus = KernelBus::new(64);
        register_default_trap_and_auditor_modules(&bus).unwrap();

        let valid_sub = SubmissionCandidate {
            question: "Top upregulated gene?".into(),
            answer: "ISG15 is upregulated".into(),
            workspace_dir: ws_dir.clone(),
            producer_script: PathBuf::from("/workspace/scripts/de.py"),
            evidence_artifacts: vec![PathBuf::from("/workspace/artifacts/res.csv")],
            input_files: vec![
                in_dir.join("raw_counts.tsv"),
                in_dir.join("clinical_metadata.csv"),
            ],
            expected_donor_count: None,
            expected_sample_count: None,
        };
        let v = evaluate_ring0_gate(&bus, 3, &valid_sub);
        assert!(v.passed, "Unexpected violations: {:?}", v.violations);

        // Path traversal `../input/raw_counts.tsv` must be blocked by confinement!
        let escape_sub = SubmissionCandidate {
            evidence_artifacts: vec![PathBuf::from("../input/raw_counts.tsv")],
            ..valid_sub.clone()
        };
        let v_esc = evaluate_ring0_gate(&bus, 3, &escape_sub);
        assert!(!v_esc.passed);
        assert!(v_esc.violations.iter().any(|x| x.signal == "SIGBIO_PROV"));

        // Fail-closed BlindAuditor parser test
        assert!(BlindAuditorModule::parse_verdict_approved(
            "VERDICT: APPROVE — solid."
        ));
        assert!(!BlindAuditorModule::parse_verdict_approved(""));
        assert!(!BlindAuditorModule::parse_verdict_approved(
            "Looks good to me!"
        ));
        assert!(!BlindAuditorModule::parse_verdict_approved(
            "VERDICT: APPROVE or VERDICT: REJECT"
        ));

        // trap_fmt must block surrender strings (`N/A`) and cloning-artifact answers (`synthetic construct`)
        let surrender_sub = SubmissionCandidate {
            question: "What organism does this crystal structure belong to? Provide binomial nomenclature.".into(),
            answer: "N/A".into(),
            ..valid_sub.clone()
        };
        let v_na = evaluate_ring0_gate(&bus, 3, &surrender_sub);
        assert!(!v_na.passed);
        assert!(v_na.violations.iter().any(|x| x.signal == "SIGBIO_FMT"));

        let syn_sub = SubmissionCandidate {
            answer: "synthetic construct".into(),
            ..surrender_sub
        };
        let v_syn = evaluate_ring0_gate(&bus, 3, &syn_sub);
        assert!(!v_syn.passed);
        assert!(v_syn.violations.iter().any(|x| x.signal == "SIGBIO_FMT"));

        let genus_sp_sub = SubmissionCandidate {
            question: "What bacteria is found in this sequenced dataset? Provide the bacteria's scientific name as the answer.".into(),
            answer: "Bacillus sp.".into(),
            ..valid_sub
        };
        let v_sp = evaluate_ring0_gate(&bus, 3, &genus_sp_sub);
        assert!(!v_sp.passed);
        assert!(v_sp.violations.iter().any(|x| x.signal == "SIGBIO_FMT"));
        assert!(!is_placeholder_or_surrender_answer(
            "Bacillus licheniformis",
            &genus_sp_sub.question
        ));

        assert!(
            BlindAuditorModule::system_prompt().len() >= 7_500,
            "BlindAuditor L1 system prompt must cross cache floor, got {} chars",
            BlindAuditorModule::system_prompt().len()
        );
    }
}
