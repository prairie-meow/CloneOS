//! CloneOS Hardware Plugin Bus: Virtual SSD DB Cartridges & Universal Bio-API NIC Drivers (`cloneos-drivers-api`).
//!
//! - **Virtual SSDs (`/mnt/db/*`):** Read-only reference packs (`bionty-core`, `mash-refseq`, `swissprot-diamond`).
//! - **Virtual NICs (`/dev/api/*`):** Universal connectors for `OpenAlex`, `EuropePMC`, `NCBI`, `Ensembl`,
//!   `UniProt`, `ChEMBL`, `MyGene`, `OpenTargets`, and `PDB`, gated by the Kernel Firewall
//!   (`benchmark-biomystery` vs `open-discovery`) with word-bounded study-accession & endpoint whitelisting.

use anyhow::{anyhow, Context, Result};
use cloneos_module::{
    EventLevel, FirewallMode, KernelBus, KernelModule, ModuleMeta, ModuleSlot, ModuleState,
};
use regex::Regex;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::LazyLock;
use std::time::Duration;

/// Word-bounded study/literature accession matcher:
/// Catches `GSE149614`, `GSM450123`, `PRJNA601234`, `SRP123456`, `E-MTAB-8107`, `PXD012345`, `PMID:123456`, DOIs,
/// while NEVER false-triggering on legitimate human HGNC symbols (`SRP54`, `SRPK1`, `GSE1`)!
static STUDY_ACCESSION_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?i)\b(GSE\d{3,}|GSM\d{3,}|GDS\d{3,}|PRJ(NA|EB|DB)\d+|(S|E|D)R[PRX]\d{4,}|E-(MTAB|GEOD|MEXP)-\d+|PXD\d{5,}|syn\d{6,}|phs\d{5,}|PMID\s*:?\s*\d{5,}|PMC\d{5,}|10\.\d{4,9}/\S+)\b",
    )
    .expect("valid study accession regex")
});

const ALLOWED_NCBI_BENCHMARK_DBS: &[&str] = &[
    "gene",
    "nuccore",
    "nucleotide",
    "protein",
    "taxonomy",
    "snp",
    "clinvar",
    "omim",
    "homologene",
    "cdd",
    "blastn",
    "blastp",
    "blastx",
    "tblastn",
];

static BLAST_RID_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?m)^\s*RID\s*=\s*(\S+)").expect("valid RID regex"));
static BLAST_OS_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"OS=([A-Z][a-z]+(?:\s+(?:sp\.|[a-z][a-z\-]+)))")
        .expect("valid UniProt OS organism regex")
});
static BLAST_ORG_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\[([A-Z][a-z]+ [a-z][^\]]*)\]").expect("valid organism regex"));
static BLAST_NT_DESC_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?m)^([A-Z]{1,4}_?\d+\.\d+)\s+(?:PREDICTED:\s+)?([A-Z][a-z]+(?:\s+(?:sp\.|[a-z][a-z\-]+)))",
    )
    .expect("valid nucleotide description table regex")
});
static BLAST_NT_HEADER_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?m)^>(\S+)\s+(?:PREDICTED:\s+)?([A-Z][a-z]+(?:\s+(?:sp\.|[a-z][a-z\-]+)))")
        .expect("valid nucleotide header regex")
});
static UCSC_GENOME_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)\bgenome=([A-Za-z0-9_]+)").expect("valid genome regex"));
static UCSC_INTERVAL_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b((?:chr)?[0-9XYM][0-9A-Za-z_]*):(\d+)-(\d+)\b")
        .expect("valid UCSC interval regex")
});

/// Parses a batch UCSC sequence query (`genome=hg38\nchr1:100-250\n...`), clamping each interval
/// to <= 2,000 bp and capping at 40 unique intervals.
pub fn parse_ucsc_batch_intervals(query: &str) -> (String, Vec<(String, u64, u64)>) {
    let genome = UCSC_GENOME_RE
        .captures(query)
        .and_then(|c| c.get(1))
        .map(|m| m.as_str().to_string())
        .unwrap_or_else(|| "hg38".to_string());

    let mut seen = BTreeSet::new();
    let mut intervals = Vec::new();
    for cap in UCSC_INTERVAL_RE.captures_iter(query) {
        let raw_chrom = cap.get(1).map(|m| m.as_str()).unwrap_or("");
        let start_ok = cap.get(2).and_then(|m| m.as_str().parse::<u64>().ok());
        let end_ok = cap.get(3).and_then(|m| m.as_str().parse::<u64>().ok());
        let (Some(raw_start), Some(raw_end)) = (start_ok, end_ok) else {
            continue;
        };
        if raw_chrom.is_empty() || raw_end <= raw_start {
            continue;
        }
        let chrom = if raw_chrom.len() >= 3 && raw_chrom[..3].eq_ignore_ascii_case("chr") {
            format!("chr{}", &raw_chrom[3..])
        } else {
            format!("chr{raw_chrom}")
        };
        let (start, end) = if raw_end - raw_start > 2_000 {
            let mid = raw_start + (raw_end - raw_start) / 2;
            let s = mid.saturating_sub(1_000);
            (s, s + 2_000)
        } else {
            (raw_start, raw_end)
        };
        if seen.insert((chrom.clone(), start, end)) {
            intervals.push((chrom, start, end));
            if intervals.len() >= 40 {
                break;
            }
        }
    }
    (genome, intervals)
}

/// Extracts consensus organism counts (supporting EBI/UniProt `OS=`, NCBI `[Organism]`, and
/// non-bracketed `>ACCESSION Genus species` nucleotide alignment headers) plus unique accessions.
pub fn extract_blast_organisms_and_accessions(
    report_text: &str,
) -> (Vec<(String, usize)>, Vec<String>) {
    const GENERIC_PREFIXES: &[&str] = &[
        "Uncultured",
        "Synthetic",
        "Cloning",
        "Artificial",
        "Expression",
        "Vector",
        "Unidentified",
        "Environmental",
    ];

    let mut top_accessions: Vec<String> = Vec::new();
    for line in report_text.lines() {
        let trimmed = line.trim_start();
        if let Some(rest) = trimmed.strip_prefix('>') {
            if let Some(acc) = rest.split_whitespace().next() {
                if !acc.is_empty() && !top_accessions.iter().any(|existing| existing == acc) {
                    top_accessions.push(acc.to_string());
                    if top_accessions.len() >= 10 {
                        break;
                    }
                }
            }
        }
    }

    let mut org_counts: BTreeMap<String, usize> = BTreeMap::new();
    for line in report_text.lines() {
        let trimmed = line.trim_start();
        if trimmed.starts_with('>') {
            let org_opt = BLAST_OS_RE
                .captures(trimmed)
                .and_then(|c| c.get(1))
                .or_else(|| BLAST_ORG_RE.captures(trimmed).and_then(|c| c.get(1)));
            if let Some(m) = org_opt {
                let org = m.as_str().trim().to_string();
                *org_counts.entry(org).or_insert(0) += 1;
            }
        }
    }

    if org_counts.is_empty() {
        for cap in BLAST_ORG_RE.captures_iter(report_text) {
            if let Some(m) = cap.get(1) {
                let org = m.as_str().trim().to_string();
                *org_counts.entry(org).or_insert(0) += 1;
            }
        }
    }

    if org_counts.is_empty() {
        let mut seen_nt_acc = BTreeSet::new();
        for cap in BLAST_NT_DESC_RE
            .captures_iter(report_text)
            .chain(BLAST_NT_HEADER_RE.captures_iter(report_text))
        {
            let Some(acc_m) = cap.get(1) else {
                continue;
            };
            let Some(org_m) = cap.get(2) else {
                continue;
            };
            let acc = acc_m.as_str().trim().to_string();
            if !seen_nt_acc.insert(acc.clone()) {
                continue;
            }
            if !top_accessions.iter().any(|existing| existing == &acc) && top_accessions.len() < 10
            {
                top_accessions.push(acc);
            }
            let candidate = org_m.as_str().trim();
            let first_word = candidate.split_whitespace().next().unwrap_or("");
            if !GENERIC_PREFIXES
                .iter()
                .any(|g| g.eq_ignore_ascii_case(first_word))
            {
                *org_counts.entry(candidate.to_string()).or_insert(0) += 1;
            }
        }
    }

    let mut top_organisms: Vec<(String, usize)> = org_counts.into_iter().collect();
    top_organisms.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    top_organisms.truncate(10);
    (top_organisms, top_accessions)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CartridgeManifest {
    pub id: String,
    pub name: String,
    pub version: String,
    pub mount_point: String,
    pub estimated_size_mb: u64,
    pub formats: Vec<String>,
    pub entities: Vec<String>,
    pub description: String,
    #[serde(skip)]
    pub host_source_dir: Option<PathBuf>,
}

pub struct SsdCartridgeModule {
    meta: ModuleMeta,
    pub manifest: CartridgeManifest,
}

impl SsdCartridgeModule {
    pub fn from_manifest_file(path: impl AsRef<Path>, enabled: bool) -> Result<Self> {
        let p = path.as_ref();
        let raw = fs::read_to_string(p)
            .with_context(|| format!("Failed to read cartridge manifest {}", p.display()))?;
        let mut manifest: CartridgeManifest = toml::from_str(&raw)?;
        manifest.host_source_dir = p
            .parent()
            .map(|d| fs::canonicalize(d).unwrap_or_else(|_| d.to_path_buf()));

        let desc = format!(
            "{} -> {} ({} MB)",
            manifest.name, manifest.mount_point, manifest.estimated_size_mb
        );
        Ok(Self {
            meta: ModuleMeta::new(
                manifest.id.clone(),
                ModuleSlot::Ssd,
                desc,
                "unmounted (/mnt/db slot empty)",
                enabled,
            ),
            manifest,
        })
    }
}

impl KernelModule for SsdCartridgeModule {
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
            "mount_point": self.manifest.mount_point,
            "host_source_dir": self.manifest.host_source_dir.as_ref().map(|p| p.display().to_string()),
            "mode": "ro",
            "version": self.manifest.version,
            "estimated_size_mb": self.manifest.estimated_size_mb,
            "entities": self.manifest.entities,
            "lookup_hits": self.meta.invocations,
        })
    }
}

/// Returns `(host_source_dir, container_mount_point)` pairs for all ACTIVE Virtual SSD cartridges on `bus`.
pub fn collect_active_ssd_mounts(bus: &KernelBus) -> Vec<(PathBuf, String)> {
    let mut mounts = Vec::new();
    for m in bus.lsmod() {
        if m.slot == ModuleSlot::Ssd && m.state.is_active() {
            let host_opt = m
                .telemetry
                .get("host_source_dir")
                .and_then(Value::as_str)
                .map(PathBuf::from);
            let mp_opt = m
                .telemetry
                .get("mount_point")
                .and_then(Value::as_str)
                .map(str::to_string);
            if let (Some(h), Some(mp)) = (host_opt, mp_opt) {
                if h.exists() {
                    mounts.push((h, mp));
                }
            }
        }
    }
    mounts
}

pub struct ApiNicModule {
    meta: ModuleMeta,
    pub driver_key: String,
    pub base_endpoint: String,
}

impl ApiNicModule {
    pub fn new(id: &str, driver_key: &str, base_endpoint: &str, desc: &str, enabled: bool) -> Self {
        Self {
            meta: ModuleMeta::new(id, ModuleSlot::Nic, desc, "offline / detached", enabled),
            driver_key: driver_key.to_string(),
            base_endpoint: base_endpoint.to_string(),
        }
    }
}

impl KernelModule for ApiNicModule {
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
            "driver_key": self.driver_key,
            "base_endpoint": self.base_endpoint,
            "requests_total": self.meta.invocations,
            "errors_or_blocks": self.meta.errors_or_traps,
        })
    }
}

/// Registers default Virtual SSD cartridges & Universal Bio-API NICs onto the [`KernelBus`].
pub fn register_default_hardware_drivers(bus: &KernelBus, repo_root: Option<&Path>) -> Result<()> {
    // 1. Register Virtual SSD Cartridges
    if let Some(root) = repo_root {
        for sub in [
            "bionty-core",
            "mash-refseq",
            "swissprot-diamond",
            "hocomoco-human",
        ] {
            let mf = root.join("cartridges").join(sub).join("cartridge.toml");
            if mf.exists() {
                bus.register_module(Box::new(SsdCartridgeModule::from_manifest_file(mf, true)?))?;
            }
        }
    }

    // 2. Register Universal Bio-API NIC Drivers
    let nics = [
        (
            "nic_blast",
            "blast",
            "https://blast.ncbi.nlm.nih.gov/Blast.cgi",
            "NCBI BLAST (blastn / blastp / blastx) sequence homology NIC",
            true,
        ),
        (
            "nic_ncbi",
            "ncbi",
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils",
            "NCBI Entrez Gene / Nucleotide / Taxonomy / ClinVar annotation NIC",
            true,
        ),
        (
            "nic_ensembl",
            "ensembl",
            "https://rest.ensembl.org",
            "Ensembl REST genomic coordinates, VEP & orthology NIC",
            true,
        ),
        (
            "nic_uniprot",
            "uniprot",
            "https://rest.uniprot.org/uniprotkb",
            "UniProtKB protein sequence, domain & function NIC",
            true,
        ),
        (
            "nic_mygene",
            "mygene",
            "https://mygene.info/v3",
            "MyGene.info HGNC / Ensembl / Entrez gene annotation NIC",
            true,
        ),
        (
            "nic_pdb",
            "pdb",
            "https://data.rcsb.org/rest/v1/core/entry",
            "RCSB Protein Data Bank 3D macromolecular structure metadata NIC",
            true,
        ),
        (
            "nic_enrichr",
            "enrichr",
            "https://maayanlab.cloud/Enrichr",
            "Enrichr gene-set over-representation NIC (miRNA targets, TFs, pathways, tissues, cell types)",
            true,
        ),
        (
            "nic_ucsc",
            "ucsc",
            "https://api.genome.ucsc.edu",
            "UCSC Genome Browser REST reference sequence & track NIC",
            true,
        ),
        (
            "nic_chembl",
            "chembl",
            "https://www.ebi.ac.uk/chembl/api/data",
            "ChEMBL bioactivity, target & canonical SMILES NIC",
            false,
        ),
        (
            "nic_opentargets",
            "opentargets",
            "https://api.platform.opentargets.org/api/v4/graphql",
            "OpenTargets target-disease & tractability GraphQL NIC",
            false,
        ),
        (
            "nic_openalex",
            "openalex",
            "https://api.openalex.org",
            "OpenAlex universal scholarly works, concepts & citation graph NIC",
            false,
        ),
        (
            "nic_europepmc",
            "europepmc",
            "https://www.ebi.ac.uk/europepmc/webservices/rest",
            "EuropePMC / PubMed biomedical literature search NIC",
            false,
        ),
    ];

    for (id, key, url, desc, en) in nics {
        bus.register_module(Box::new(ApiNicModule::new(id, key, url, desc, en)))?;
    }
    Ok(())
}

fn sanitize_endpoint_path(ep: &str) -> Result<String> {
    let trimmed = ep.trim().trim_matches('/');
    if trimmed.is_empty()
        || trimmed.contains("..")
        || trimmed.contains('?')
        || trimmed.contains('#')
        || trimmed.contains('@')
        || trimmed.contains('\\')
        || trimmed.chars().any(char::is_whitespace)
    {
        return Err(anyhow!("Invalid or unsafe Bio-API endpoint path '{ep}'"));
    }
    Ok(trimmed.to_string())
}

/// Validates firewall & anti-leakage policy before any outbound Bio-API request.
pub fn validate_firewall_policy(
    mode: FirewallMode,
    driver_short: &str,
    endpoint: Option<&str>,
    query: &str,
) -> Result<()> {
    if mode != FirewallMode::BenchmarkBiomystery {
        return Ok(());
    }

    if matches!(
        driver_short,
        "openalex" | "europepmc" | "pubmed" | "semanticscholar"
    ) {
        return Err(anyhow!(
            "EACCES (Kernel Firewall `benchmark-biomystery`): Literature driver `{driver_short}` is blocked to guarantee zero benchmark leakage."
        ));
    }

    if driver_short == "ncbi" {
        let ep_raw = endpoint.unwrap_or("gene").trim().to_ascii_lowercase();
        let db = ep_raw.split(':').next().unwrap_or(ep_raw.as_str());
        if !ALLOWED_NCBI_BENCHMARK_DBS.contains(&db) {
            return Err(anyhow!(
                "EACCES (Kernel Firewall `benchmark-biomystery`): NCBI Entrez database `{db}` (literature/study/GEO/SRA) is blocked; allowed entity databases: {:?}.",
                ALLOWED_NCBI_BENCHMARK_DBS
            ));
        }
    }

    if let Some(m) = STUDY_ACCESSION_RE.find(query) {
        return Err(anyhow!(
            "EACCES (Kernel Firewall `benchmark-biomystery`): Study/literature accession `{}` in query is blocked to guarantee zero benchmark leakage.",
            m.as_str()
        ));
    }

    Ok(())
}

/// Executes live Bio-API NIC requests after enforcing Kernel Firewall & anti-leakage checks.
pub struct BioApiGateway {
    http: Client,
}

impl Default for BioApiGateway {
    fn default() -> Self {
        Self::new()
    }
}

impl BioApiGateway {
    pub fn try_new() -> Result<Self> {
        let http = Client::builder()
            .user_agent("CloneOS/0.1 (+https://github.com/prairie-meow/CloneOS)")
            .timeout(Duration::from_secs(30))
            .build()?;
        Ok(Self { http })
    }

    pub fn new() -> Self {
        Self::try_new().unwrap_or_else(|_| Self {
            http: Client::new(),
        })
    }

    pub async fn query_driver(
        &self,
        bus: &KernelBus,
        pid: u32,
        driver: &str,
        endpoint: Option<&str>,
        query: &str,
    ) -> Result<Value> {
        let norm = driver.trim().to_lowercase();
        let short = norm.trim_start_matches("nic_");
        let mod_id = format!("nic_{short}");

        // 1. Firewall & anti-accession-leakage enforcement
        if let Err(fw_err) = validate_firewall_policy(bus.firewall_mode(), short, endpoint, query) {
            bus.record_module_call(&mod_id, true);
            bus.emit_event(
                "firewall",
                EventLevel::Warn,
                "FW_LEAKAGE_BLOCK",
                Some(pid),
                format!("Blocked disallowed query on '{mod_id}': {fw_err}"),
                json!({ "driver": mod_id, "endpoint": endpoint, "query": query }),
            );
            return Err(fw_err);
        }

        if !bus.is_module_active(&mod_id) {
            bus.record_module_call(&mod_id, true);
            return Err(anyhow!(
                "Driver '{mod_id}' is currently DETACHED or BLOCKED. Check `cloneos lsmod`."
            ));
        }

        let encoded_q = urlencoding::encode(query);

        // Special handling for async NCBI BLAST (`driver="blast"` or `driver="ncbi", endpoint="blastn|blastp|blastp:swissprot|..."`)
        let ep_lower = endpoint.unwrap_or("").trim().to_ascii_lowercase();
        let ep_prog = ep_lower.split(':').next().unwrap_or("");
        if short == "blast"
            || (short == "ncbi"
                && matches!(
                    ep_prog,
                    "blast" | "blastn" | "blastp" | "blastx" | "tblastn"
                ))
        {
            return self
                .run_ncbi_blast_search(bus, pid, &mod_id, endpoint, query)
                .await;
        }

        // Special handling for Enrichr multi-step ORA (`driver="enrichr"`)
        if short == "enrichr" {
            return self
                .run_enrichr_ora(bus, pid, &mod_id, endpoint, query)
                .await;
        }

        // Special handling for UCSC (`batch_sequence` multi-interval fetch or single GET)
        if short == "ucsc" {
            return self
                .run_ucsc_query(bus, pid, &mod_id, endpoint, query)
                .await;
        }

        // Special handling for GraphQL OpenTargets
        if short == "opentargets" {
            let gql = json!({
                "query": "query Search($q: String!) { search(queryString: $q, entityNames: [\"target\", \"disease\"], page: {index: 0, size: 5}) { hits { id entity name description } } }",
                "variables": { "q": query }
            });
            let resp = self
                .http
                .post("https://api.platform.opentargets.org/api/v4/graphql")
                .json(&gql)
                .send()
                .await;
            return self.finalize_response(bus, pid, &mod_id, query, resp).await;
        }

        let url = match short {
            "openalex" => format!(
                "https://api.openalex.org/works?search={encoded_q}&per-page=10&select=id,doi,title,publication_year,cited_by_count"
            ),
            "europepmc" => format!(
                "https://www.ebi.ac.uk/europepmc/webservices/rest/search?query={encoded_q}&format=json&pageSize=10"
            ),
            "ncbi" => {
                let db = sanitize_endpoint_path(endpoint.unwrap_or("gene"))?;
                format!(
                    "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?db={db}&term={encoded_q}&retmode=json&retmax=5"
                )
            }
            "ensembl" => {
                let path = sanitize_endpoint_path(endpoint.unwrap_or("lookup/symbol/homo_sapiens"))?;
                format!(
                    "https://rest.ensembl.org/{path}/{encoded_q}?content-type=application/json"
                )
            }
            "uniprot" => format!(
                "https://rest.uniprot.org/uniprotkb/search?query={encoded_q}&format=json&size=5"
            ),
            "mygene" => format!(
                "https://mygene.info/v3/query?q={encoded_q}&species=human,mouse&size=5"
            ),
            "pdb" => {
                let pdb_id: String = query
                    .trim()
                    .chars()
                    .filter(|c| c.is_ascii_alphanumeric())
                    .collect();
                format!("https://data.rcsb.org/rest/v1/core/entry/{pdb_id}")
            }
            "chembl" => format!(
                "https://www.ebi.ac.uk/chembl/api/data/molecule/search.json?q={encoded_q}&limit=5"
            ),
            other => {
                return Err(anyhow!("Unsupported Bio-API NIC driver: {other}"));
            }
        };

        let resp = self.http.get(&url).send().await;
        let mut val = self
            .finalize_response(bus, pid, &mod_id, query, resp)
            .await?;

        // For NCBI esearch, automatically enrich with `esummary.fcgi` so the Worker gets gene symbols & descriptions!
        if short == "ncbi" {
            let db = sanitize_endpoint_path(endpoint.unwrap_or("gene"))?;
            if let Some(ids) = val["esearchresult"]["idlist"].as_array() {
                let id_strs: Vec<&str> = ids.iter().filter_map(Value::as_str).take(5).collect();
                if !id_strs.is_empty() {
                    let joined = id_strs.join(",");
                    let sum_url = format!(
                        "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi?db={db}&id={joined}&retmode=json"
                    );
                    if let Ok(sr) = self.http.get(&sum_url).send().await {
                        if sr.status().is_success() {
                            if let Ok(sum_json) = sr.json::<Value>().await {
                                val["esummary"] = sum_json["result"].clone();
                            }
                        }
                    }
                }
            }
        }

        Ok(val)
    }

    async fn run_ucsc_query(
        &self,
        bus: &KernelBus,
        pid: u32,
        mod_id: &str,
        endpoint: Option<&str>,
        query: &str,
    ) -> Result<Value> {
        let ep_trim = endpoint.unwrap_or("").trim().to_ascii_lowercase();
        let (genome, intervals) = parse_ucsc_batch_intervals(query);
        let is_batch = !intervals.is_empty()
            && (ep_trim == "batch_sequence" || intervals.len() >= 2 || query.contains('\n'));

        if is_batch {
            let requested = intervals.len();
            let mut results: Vec<Option<Value>> = vec![None; requested];
            for (chunk_idx, chunk) in intervals.chunks(5).enumerate() {
                let base_idx = chunk_idx * 5;
                let mut set = tokio::task::JoinSet::new();
                for (offset, (chrom, start, end)) in chunk.iter().enumerate() {
                    let client = self.http.clone();
                    let idx = base_idx + offset;
                    let g = genome.clone();
                    let c = chrom.clone();
                    let s = *start;
                    let e = *end;
                    set.spawn(async move {
                        let url = format!(
                            "https://api.genome.ucsc.edu/getData/sequence?genome={g};chrom={c};start={s};end={e}"
                        );
                        let resp = client.get(&url).send().await.ok()?;
                        if !resp.status().is_success() {
                            return None;
                        }
                        let j = resp.json::<Value>().await.ok()?;
                        let dna = j.get("dna").and_then(Value::as_str)?;
                        Some((
                            idx,
                            json!({
                                "chrom": c,
                                "start": s,
                                "end": e,
                                "dna": dna,
                            }),
                        ))
                    });
                }
                while let Some(joined) = set.join_next().await {
                    if let Ok(Some((idx, entry))) = joined {
                        results[idx] = Some(entry);
                    }
                }
            }
            let sequences: Vec<Value> = results.into_iter().flatten().collect();
            bus.record_module_call(mod_id, sequences.is_empty());
            if sequences.is_empty() {
                return Err(anyhow!(
                    "UCSC batch_sequence returned 0 valid sequences for {requested} requested intervals in genome '{genome}'"
                ));
            }
            bus.emit_event(
                "nic",
                EventLevel::Info,
                "NIC_UCSC_BATCH_OK",
                Some(pid),
                format!(
                    "UCSC batch_sequence retrieved {}/{} windows ({genome})",
                    sequences.len(),
                    requested
                ),
                json!({ "genome": genome, "requested": requested, "retrieved": sequences.len() }),
            );
            return Ok(json!({
                "genome": genome,
                "requested": requested,
                "retrieved": sequences.len(),
                "sequences": sequences,
            }));
        }

        let ep = sanitize_endpoint_path(endpoint.unwrap_or("getData/sequence"))?;
        let q_trim = query.trim();
        if q_trim.is_empty()
            || q_trim.contains("..")
            || q_trim.contains('#')
            || q_trim.contains('@')
            || q_trim.chars().any(char::is_whitespace)
        {
            return Err(anyhow!(
                "Invalid UCSC query string '{query}' (expected e.g. 'genome=hg38;chrom=chr1;start=100000;end=100200' or endpoint='batch_sequence')"
            ));
        }
        let url = format!("https://api.genome.ucsc.edu/{ep}?{q_trim}");
        let resp = self.http.get(&url).send().await;
        self.finalize_response(bus, pid, mod_id, query, resp).await
    }

    async fn run_ebi_blastp_search(
        &self,
        bus: &KernelBus,
        pid: u32,
        mod_id: &str,
        capped_seq: &str,
    ) -> Result<Value> {
        let params = [
            ("email", "cloneos@research.org"),
            ("program", "blastp"),
            ("stype", "protein"),
            ("database", "uniprotkb_swissprot"),
            ("sequence", capped_seq),
            ("alignments", "10"),
            ("scores", "10"),
        ];
        let run_resp = self
            .http
            .post("https://www.ebi.ac.uk/Tools/services/rest/ncbiblast/run")
            .form(&params)
            .send()
            .await
            .map_err(|e| anyhow!("EBI ncbiblast run error: {e}"))?;
        if !run_resp.status().is_success() {
            return Err(anyhow!(
                "EBI ncbiblast run HTTP {}",
                run_resp.status().as_u16()
            ));
        }
        let job_id = run_resp.text().await.unwrap_or_default().trim().to_string();
        if job_id.is_empty() {
            return Err(anyhow!("EBI ncbiblast returned empty job_id"));
        }

        for _ in 0..30 {
            tokio::time::sleep(Duration::from_secs(2)).await;
            let status_url =
                format!("https://www.ebi.ac.uk/Tools/services/rest/ncbiblast/status/{job_id}");
            if let Ok(sr) = self.http.get(&status_url).send().await {
                if !sr.status().is_success() {
                    continue;
                }
                let st = sr.text().await.unwrap_or_default();
                let st_trim = st.trim();
                if st_trim == "FINISHED" {
                    let res_url = format!(
                        "https://www.ebi.ac.uk/Tools/services/rest/ncbiblast/result/{job_id}/out"
                    );
                    let out_resp = self.http.get(&res_url).send().await?;
                    if !out_resp.status().is_success() {
                        return Err(anyhow!(
                            "EBI ncbiblast result HTTP {}",
                            out_resp.status().as_u16()
                        ));
                    }
                    let align_txt = out_resp.text().await.unwrap_or_default();
                    let summary: String = align_txt.chars().take(6_000).collect();
                    let (top_organisms, top_accessions) =
                        extract_blast_organisms_and_accessions(&summary);
                    bus.record_module_call(mod_id, false);
                    bus.emit_event(
                        "nic",
                        EventLevel::Info,
                        "NIC_BLAST_OK",
                        Some(pid),
                        format!(
                            "EBI ncbiblast blastp (uniprotkb_swissprot) job={job_id} completed"
                        ),
                        json!({
                            "rid": job_id,
                            "backend": "ebi_ncbiblast",
                            "program": "blastp",
                            "database": "uniprotkb_swissprot",
                            "top_organisms": top_organisms,
                            "top_accessions": top_accessions,
                        }),
                    );
                    return Ok(json!({
                        "rid": job_id,
                        "backend": "ebi_ncbiblast",
                        "program": "blastp",
                        "database": "uniprotkb_swissprot",
                        "query_residues": capped_seq.len(),
                        "top_organisms": top_organisms,
                        "top_accessions": top_accessions,
                        "report_excerpt": summary,
                    }));
                }
                if matches!(st_trim, "FAILURE" | "ERROR" | "NOT_FOUND") {
                    return Err(anyhow!("EBI ncbiblast job {job_id} terminated: {st_trim}"));
                }
            }
        }
        Err(anyhow!("EBI ncbiblast job {job_id} polling timed out"))
    }

    async fn run_ncbi_blast_search(
        &self,
        bus: &KernelBus,
        pid: u32,
        mod_id: &str,
        endpoint: Option<&str>,
        raw_seq: &str,
    ) -> Result<Value> {
        let clean_seq: String = raw_seq
            .lines()
            .filter(|l| !l.trim_start().starts_with('>'))
            .map(str::trim)
            .collect::<Vec<_>>()
            .join("");
        if clean_seq.len() < 12 {
            bus.record_module_call(mod_id, true);
            return Err(anyhow!(
                "BLAST query sequence too short ({} residues; minimum 12)",
                clean_seq.len()
            ));
        }
        let aa_only = clean_seq
            .bytes()
            .filter(|b| {
                matches!(
                    b.to_ascii_uppercase(),
                    b'E' | b'F' | b'I' | b'L' | b'P' | b'Q'
                )
            })
            .count();
        let inferred_prog = if aa_only * 20 > clean_seq.len() {
            "blastp"
        } else {
            "blastn"
        };
        let ep_norm = endpoint.unwrap_or("").trim().to_ascii_lowercase();
        let (ep_prog_opt, ep_db_opt) = match ep_norm.split_once(':') {
            Some((p, d)) => (Some(p.trim()), Some(d.trim()).filter(|s| !s.is_empty())),
            None => (Some(ep_norm.as_str()).filter(|s| !s.is_empty()), None),
        };
        let program = match ep_prog_opt {
            Some("blastp" | "blastn" | "blastx" | "tblastn") => ep_prog_opt.unwrap().to_string(),
            _ => inferred_prog.to_string(),
        };
        let database = match ep_db_opt {
            Some(db) if db.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') => db.to_string(),
            _ => {
                if program == "blastp" || program == "blastx" {
                    "nr".to_string()
                } else {
                    "nt".to_string()
                }
            }
        };

        // Cap query length to 4,000 residues so Web BLAST returns rapidly
        let capped_seq: String = clean_seq.chars().take(4_000).collect();

        if program == "blastp"
            && matches!(
                ep_db_opt,
                None | Some("swissprot" | "uniprotkb_swissprot" | "uniprot")
            )
        {
            if let Ok(ebi_val) = self
                .run_ebi_blastp_search(bus, pid, mod_id, &capped_seq)
                .await
            {
                return Ok(ebi_val);
            }
        }

        let put_params = [
            ("CMD", "Put"),
            ("PROGRAM", program.as_str()),
            ("DATABASE", database.as_str()),
            ("HITLIST_SIZE", "10"),
            ("QUERY", capped_seq.as_str()),
        ];

        let put_resp = self
            .http
            .post("https://blast.ncbi.nlm.nih.gov/Blast.cgi")
            .form(&put_params)
            .send()
            .await
            .map_err(|e| {
                bus.record_module_call(mod_id, true);
                anyhow!("NCBI BLAST Put network error (status={:?})", e.status())
            })?;
        let put_text = put_resp.text().await.unwrap_or_default();
        let rid = BLAST_RID_RE
            .captures(&put_text)
            .and_then(|c| c.get(1))
            .map(|m| m.as_str().to_string())
            .ok_or_else(|| {
                bus.record_module_call(mod_id, true);
                anyhow!("NCBI BLAST did not return a valid RID")
            })?;

        // Poll SearchInfo with polite NCBI rate limiting (4s intervals, max 120s)
        for _ in 0..30 {
            tokio::time::sleep(Duration::from_secs(4)).await;
            let poll_url = format!(
                "https://blast.ncbi.nlm.nih.gov/Blast.cgi?CMD=Get&FORMAT_OBJECT=SearchInfo&RID={rid}"
            );
            if let Ok(pr) = self.http.get(&poll_url).send().await {
                let info_txt = pr.text().await.unwrap_or_default();
                if info_txt.contains("Status=FAILED") || info_txt.contains("Status=UNKNOWN") {
                    bus.record_module_call(mod_id, true);
                    return Err(anyhow!("NCBI BLAST job {rid} failed upstream"));
                }
                if info_txt.contains("Status=READY") {
                    let get_url = format!(
                        "https://blast.ncbi.nlm.nih.gov/Blast.cgi?CMD=Get&FORMAT_TYPE=Text&DESCRIPTIONS=10&ALIGNMENTS=5&RID={rid}"
                    );
                    let align_txt = self
                        .http
                        .get(&get_url)
                        .send()
                        .await?
                        .text()
                        .await
                        .unwrap_or_default();
                    let summary: String = align_txt.chars().take(6_000).collect();

                    // Summarize consensus organism species hits & accessions from alignment headers
                    let (top_organisms, top_accessions) =
                        extract_blast_organisms_and_accessions(&summary);

                    bus.record_module_call(mod_id, false);
                    bus.emit_event(
                        "nic",
                        EventLevel::Info,
                        "NIC_BLAST_OK",
                        Some(pid),
                        format!("NCBI {program} ({database}) RID={rid} completed"),
                        json!({
                            "rid": rid,
                            "program": program,
                            "database": database,
                            "top_organisms": top_organisms,
                            "top_accessions": top_accessions,
                        }),
                    );
                    return Ok(json!({
                        "rid": rid,
                        "program": program,
                        "database": database,
                        "query_residues": capped_seq.len(),
                        "top_organisms": top_organisms,
                        "top_accessions": top_accessions,
                        "report_excerpt": summary,
                    }));
                }
            }
        }

        bus.record_module_call(mod_id, false);
        Ok(json!({
            "rid": rid,
            "program": program,
            "database": database,
            "status": "WAITING",
            "poll_url": format!("https://blast.ncbi.nlm.nih.gov/Blast.cgi?CMD=Get&FORMAT_TYPE=Text&RID={rid}"),
            "hint": "BLAST job is still queued on NCBI servers; poll `poll_url` in Python or use local mash/diamond."
        }))
    }

    async fn run_enrichr_ora(
        &self,
        bus: &KernelBus,
        pid: u32,
        mod_id: &str,
        endpoint: Option<&str>,
        raw_genes: &str,
    ) -> Result<Value> {
        // Normalize gene symbols (unescaping literal `\n` and splitting on whitespace/commas/semicolons)
        let normalized_raw = raw_genes.replace("\\n", "\n");
        let mut seen = BTreeSet::new();
        let mut genes = Vec::new();
        for tok in normalized_raw.split(|c: char| c.is_whitespace() || c == ',' || c == ';') {
            let clean = tok.trim().trim_matches(['"', '\'', '`']);
            if !clean.is_empty() && seen.insert(clean.to_string()) {
                genes.push(clean.to_string());
                if genes.len() >= 2_000 {
                    break;
                }
            }
        }
        if genes.len() < 2 {
            bus.record_module_call(mod_id, true);
            return Err(anyhow!(
                "Enrichr ORA requires at least 2 gene symbols in `query` (got {})",
                genes.len()
            ));
        }

        let gene_list_text = genes.join("\n");
        let form = reqwest::multipart::Form::new()
            .text("list", gene_list_text)
            .text("description", "CloneOS ORA");

        let add_resp = self
            .http
            .post("https://maayanlab.cloud/Enrichr/addList")
            .multipart(form)
            .send()
            .await
            .map_err(|e| {
                bus.record_module_call(mod_id, true);
                anyhow!("Enrichr addList network error (status={:?})", e.status())
            })?;
        if !add_resp.status().is_success() {
            let st = add_resp.status();
            bus.record_module_call(mod_id, true);
            return Err(anyhow!("Enrichr addList returned HTTP {st}"));
        }
        let add_json: Value = add_resp.json().await?;
        let user_list_id = add_json["userListId"]
            .as_u64()
            .or_else(|| {
                add_json["userListId"]
                    .as_str()
                    .and_then(|s| s.parse::<u64>().ok())
            })
            .ok_or_else(|| {
                bus.record_module_call(mod_id, true);
                anyhow!("Enrichr addList response missing userListId: {add_json}")
            })?;

        let raw_libs = endpoint
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("miRTarBase_2017,ENCODE_and_ChEA_Consensus_TFs_from_ChIP-X,KEGG_2021_Human");

        let mut libraries_out = BTreeMap::new();
        for lib_raw in raw_libs.split(',').take(4) {
            let lib = sanitize_endpoint_path(lib_raw)?;
            let url = format!(
                "https://maayanlab.cloud/Enrichr/enrich?userListId={}&backgroundType={}",
                user_list_id,
                urlencoding::encode(&lib)
            );
            let er = self.http.get(&url).send().await;
            match er {
                Ok(r) if r.status().is_success() => {
                    let payload: Value = r.json().await?;
                    let mut parsed_rows: Vec<(f64, f64, Value)> = Vec::new();
                    if let Some(arr) = payload.get(&lib).and_then(Value::as_array) {
                        for row in arr {
                            if let Some(cols) = row.as_array() {
                                let rank = cols.first().and_then(Value::as_u64).unwrap_or(0);
                                let term = cols
                                    .get(1)
                                    .and_then(Value::as_str)
                                    .unwrap_or("")
                                    .to_string();
                                let pval = cols.get(2).and_then(Value::as_f64).unwrap_or(1.0);
                                let odds = cols.get(3).and_then(Value::as_f64).unwrap_or(0.0);
                                let comb = cols.get(4).and_then(Value::as_f64).unwrap_or(0.0);
                                let overlap_vec: Vec<String> = cols
                                    .get(5)
                                    .and_then(Value::as_array)
                                    .map(|g| {
                                        g.iter()
                                            .filter_map(Value::as_str)
                                            .map(str::to_string)
                                            .collect()
                                    })
                                    .unwrap_or_default();
                                let padj = cols.get(6).and_then(Value::as_f64).unwrap_or(1.0);
                                parsed_rows.push((
                                    padj,
                                    comb,
                                    json!({
                                        "rank": rank,
                                        "term": term,
                                        "p_value": pval,
                                        "adj_p_value": padj,
                                        "odds_ratio": odds,
                                        "combined_score": comb,
                                        "overlap_count": overlap_vec.len(),
                                        "sample_overlapping_genes": overlap_vec.into_iter().take(8).collect::<Vec<_>>(),
                                    }),
                                ));
                            }
                        }
                    }
                    parsed_rows.sort_by(|a, b| {
                        a.0.partial_cmp(&b.0)
                            .unwrap_or(std::cmp::Ordering::Equal)
                            .then_with(|| {
                                b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal)
                            })
                    });
                    let top_terms: Vec<Value> =
                        parsed_rows.into_iter().take(15).map(|x| x.2).collect();
                    libraries_out.insert(lib, Value::Array(top_terms));
                }
                Ok(r) => {
                    libraries_out.insert(lib, json!({ "error": format!("HTTP {}", r.status()) }));
                }
                Err(e) => {
                    libraries_out.insert(
                        lib,
                        json!({ "error": format!("Network error (status={:?})", e.status()) }),
                    );
                }
            }
        }

        bus.record_module_call(mod_id, false);
        bus.emit_event(
            "nic",
            EventLevel::Info,
            "NIC_ENRICHR_OK",
            Some(pid),
            format!(
                "Enrichr ORA completed for {} input genes across {} libraries (list_id={})",
                genes.len(),
                libraries_out.len(),
                user_list_id
            ),
            json!({ "user_list_id": user_list_id, "gene_count": genes.len() }),
        );

        Ok(json!({
            "user_list_id": user_list_id,
            "submitted_gene_count": genes.len(),
            "libraries": libraries_out,
        }))
    }

    async fn finalize_response(
        &self,
        bus: &KernelBus,
        pid: u32,
        mod_id: &str,
        query: &str,
        resp: std::result::Result<reqwest::Response, reqwest::Error>,
    ) -> Result<Value> {
        match resp {
            Ok(r) if r.status().is_success() => {
                let val: Value = r.json().await?;
                bus.record_module_call(mod_id, false);
                bus.emit_event(
                    "nic",
                    EventLevel::Info,
                    "NIC_QUERY_OK",
                    Some(pid),
                    format!("Queried {mod_id} for '{query}'"),
                    json!({ "driver": mod_id, "query": query }),
                );
                Ok(val)
            }
            Ok(r) => {
                let st = r.status();
                bus.record_module_call(mod_id, true);
                bus.emit_event(
                    "nic",
                    EventLevel::Warn,
                    "NIC_HTTP_ERR",
                    Some(pid),
                    format!("{mod_id} returned HTTP {st}"),
                    json!({ "driver": mod_id, "status": st.as_u16() }),
                );
                Err(anyhow!("Upstream Bio-API {mod_id} returned HTTP {st}"))
            }
            Err(e) => {
                bus.record_module_call(mod_id, true);
                Err(anyhow!(
                    "Network error querying {mod_id} (status={:?})",
                    e.status()
                ))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn firewall_blocks_openalex_pubmed_and_study_accessions_while_allowing_srp54_and_gse1_genes(
    ) {
        let bus = KernelBus::new(64);
        register_default_hardware_drivers(&bus, None).unwrap();
        let gw = BioApiGateway::new();

        // 1. OpenAlex blocked in benchmark-biomystery
        let err = gw
            .query_driver(&bus, 3, "openalex", None, "single cell glioblastoma")
            .await
            .unwrap_err();
        assert!(err.to_string().contains("EACCES"));

        // 2. NCBI db=pubmed and db=gds blocked in benchmark-biomystery!
        let err_pubmed = gw
            .query_driver(&bus, 3, "ncbi", Some("pubmed"), "TP53")
            .await
            .unwrap_err();
        assert!(err_pubmed.to_string().contains("EACCES"));

        let err_geo = gw
            .query_driver(&bus, 3, "ncbi", Some("gene"), "GSE149614")
            .await
            .unwrap_err();
        assert!(err_geo.to_string().contains("EACCES"));

        let err_srp = gw
            .query_driver(&bus, 3, "ncbi", Some("gene"), "SRP123456")
            .await
            .unwrap_err();
        assert!(err_srp.to_string().contains("EACCES"));

        // 3. Legitimate human HGNC gene symbols `SRP54`, `SRPK1`, `GSE1` MUST pass firewall policy!
        assert!(validate_firewall_policy(
            FirewallMode::BenchmarkBiomystery,
            "ncbi",
            Some("gene"),
            "SRP54[sym] AND human[orgn]"
        )
        .is_ok());
        assert!(validate_firewall_policy(
            FirewallMode::BenchmarkBiomystery,
            "ensembl",
            Some("lookup/symbol/homo_sapiens"),
            "GSE1"
        )
        .is_ok());
        assert!(validate_firewall_policy(
            FirewallMode::BenchmarkBiomystery,
            "uniprot",
            None,
            "SRPK1"
        )
        .is_ok());
    }

    #[test]
    fn extract_blast_organisms_handles_both_protein_brackets_and_nucleotide_headers() {
        let ebi_text = "\
>SP:P04637 P53_HUMAN Cellular tumor antigen p53 OS=Homo sapiens OX=9606 GN=TP53 PE=1 SV=4\n\
>SP:P56424 P53_MACMU Cellular tumor antigen p53 OS=Macaca mulatta OX=9544 GN=TP53\n\
>SP:P02340 P53_MOUSE Cellular tumor antigen p53 OS=Mus musculus OX=10090\n\
Query  1  MEEPQSDPSVEPPLSQETFSDLWKLLPENNVLSPLPSQAMDDLMLSPDDIEQWFTEDPGP  60\n\
  SP:P04637 P53_HUMAN Cellular tumor antigen p53 OS=Homo sapiens\n";
        let (orgs_ebi, acc_ebi) = extract_blast_organisms_and_accessions(ebi_text);
        assert_eq!(orgs_ebi.len(), 3);
        assert_eq!(orgs_ebi[0], ("Homo sapiens".to_string(), 1));
        assert_eq!(acc_ebi[0], "SP:P04637");

        let blastp_text = "\
>sp|P54646|AAPK2_HUMAN 5'-AMP-activated protein kinase catalytic subunit alpha-2 OS=Homo sapiens [Homo sapiens]\n\
>pdb|4CFE|A Chain A [Homo sapiens]\n\
>sp|Q8BRK8|AAPK2_MOUSE [Mus musculus]\n";
        let (orgs_p, acc_p) = extract_blast_organisms_and_accessions(blastp_text);
        assert_eq!(orgs_p[0], ("Homo sapiens".to_string(), 2));
        assert_eq!(orgs_p[1], ("Mus musculus".to_string(), 1));
        assert_eq!(acc_p.len(), 3);

        let blastn_text = "\
Sequences producing significant alignments:                       (Bits)  Value  Ident\n\
\n\
CP187728.1 Bacillus licheniformis strain DSM 13 chromosome          700     0.0    100%\n\
CP096380.1 Bacillus sp. AK130 chromosome, complete genome           680     0.0    99%\n\
CP197333.1 Bacillus paralicheniformis strain 109-E11A chromosome    680     0.0    99%\n\
MN025124.1 Uncultured prokaryote clone OTU1813 16S ribosomal RNA    600     1e-170 95%\n\
\n\
ALIGNMENTS\n\
>CP187728.1 Bacillus licheniformis strain DSM 13 chromosome\n";
        let (orgs_n, acc_n) = extract_blast_organisms_and_accessions(blastn_text);
        assert_eq!(orgs_n.len(), 3);
        assert_eq!(orgs_n[0], ("Bacillus licheniformis".to_string(), 1));
        assert!(orgs_n
            .iter()
            .any(|(org, cnt)| org == "Bacillus paralicheniformis" && *cnt == 1));
        assert!(!orgs_n.iter().any(|(org, _)| org.starts_with("Uncultured")));
        assert_eq!(
            acc_n,
            vec!["CP187728.1", "CP096380.1", "CP197333.1", "MN025124.1"]
        );
    }

    #[test]
    fn parse_ucsc_batch_intervals_extracts_genome_and_clamps_ranges() {
        let q = "genome=mm10\nchr1:1000-1150\n2:5000-10000\nchr1:1000-1150\n";
        let (genome, intervals) = parse_ucsc_batch_intervals(q);
        assert_eq!(genome, "mm10");
        assert_eq!(intervals.len(), 2);
        assert_eq!(intervals[0], ("chr1".to_string(), 1000, 1150));
        assert_eq!(intervals[1], ("chr2".to_string(), 6500, 8500));
    }
}
