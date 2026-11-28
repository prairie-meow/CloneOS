//! CloneOS Guest Bio-ACI Engine (`cloneos-guest`).
//!
//! Pure-Rust, zero-C-dependency out-of-core inspector, slicer, and scientific image preprocessor
//! guaranteeing compact (<1,200 token) deterministic summaries for BAM, SAM, VCF(.gz), FASTQ(.gz),
//! FASTA(.gz), BED, GTF/GFF3, MatrixMarket (.mtx), HDF5 (.h5ad), CSV/TSV, PDB/mmCIF, and mzML.

use anyhow::{anyhow, Context, Result};
use byteorder::{LittleEndian, ReadBytesExt};
use flate2::read::MultiGzDecoder;
use image::{DynamicImage, GenericImageView, Rgba, RgbaImage};
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::LazyLock;
use walkdir::WalkDir;

const MAX_BAM_HEADER_BYTES: usize = 16 * 1024 * 1024; // 16 MiB safety bound
const MAX_BAM_REF_NAME_BYTES: usize = 4 * 1024; // 4 KiB safety bound
const MAX_LINE_SCAN_BYTES: usize = 2 * 1024 * 1024; // 2 MiB per-line safety bound

static VCF_CONTIG_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"ID=([^,>]+).*?length=(\d+)").expect("valid regex"));
static VCF_ID_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"ID=([^,>]+)").expect("valid regex"));
static EXCEL_GENE_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)^(([1-9]|1[0-5])-(Mar|Sep|Dec|Oct)|(Mar|Sep|Dec|Oct)-0?([1-9]|1[0-5]))$")
        .expect("valid regex")
});
static ENSEMBL_VER_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^ENS[A-Z]*[GT]\d{11}\.\d+$").expect("valid regex"));
static DONOR_COL_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)^(donor(_?id)?|patient(_?id)?|subject(_?id)?|individual(_?id)?)$")
        .expect("valid regex")
});
static SAMPLE_COL_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)^(sample(_?id)?|biosample|library(_?id)?|replicate(_?id)?)$")
        .expect("valid regex")
});
static CLINICAL_HEADER_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)^(age|sex|gender|condition|treatment|group|batch|rin|stage|grade|survival|status|donor(_?id)?|patient(_?id)?|subject(_?id)?|tissue|cell_?type|disease|diagnosis|cohort|timepoint|visit)$")
        .expect("valid regex")
});
static STAT_RESULT_HEADER_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)^(p_?val(ue)?s?|p\.value|p_?adj|padj|p_val_adj|adj\.p\.val|fdr|q_?val(ue)?|log2foldchange|log2fc|logfc|avg_log2fc)$")
        .expect("valid regex")
});
static GENE_COL_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)^(gene(_?id|_?name|_?symbol)?|symbol|feature(_?id)?|hgnc|row_?names?)$")
        .expect("valid regex")
});

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MatrixScaleState {
    IntegerRawCounts,
    SparseOrBinaryIntegers,
    LogNormalizedFloats,
    LinearNormalizedAbundance,
    SignedCenteredFloats,
    ClinicalOrSampleMetadata,
    NonNumericOrMixed,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BioInspectReport {
    pub path: String,
    pub format: String,
    pub size_bytes: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub inferred_genome_build: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub contig_prefix_style: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub coordinate_system: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub matrix_scale_state: Option<MatrixScaleState>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub inferred_donor_count: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub inferred_sample_count: Option<usize>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub is_single_cell: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<String>,
    pub metadata: Value,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub preview_records: Vec<String>,
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    s.chars().take(max_chars).collect()
}

fn read_bounded_line(
    reader: &mut dyn BufRead,
    buf: &mut String,
    max_bytes: usize,
) -> Result<usize> {
    buf.clear();
    let mut limited = reader.take(max_bytes as u64);
    let n = limited.read_line(buf)?;
    Ok(n)
}

/// Inspects a file or directory and produces a deterministic, <1,200-token Bio-ACI report.
pub fn inspect_path(path: impl AsRef<Path>) -> Result<BioInspectReport> {
    let p = path.as_ref();
    if !p.exists() {
        return Err(anyhow!("Path does not exist: {}", p.display()));
    }
    if p.is_dir() {
        return inspect_directory(p);
    }

    let size_bytes = fs::metadata(p)?.len();
    let name = p
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or_default()
        .to_lowercase();

    if name.ends_with(".bam") {
        inspect_bam(p, size_bytes)
    } else if name.ends_with(".vcf") || name.ends_with(".vcf.gz") {
        inspect_vcf(p, size_bytes)
    } else if name.ends_with(".fastq")
        || name.ends_with(".fq")
        || name.ends_with(".fastq.gz")
        || name.ends_with(".fq.gz")
    {
        inspect_fastq(p, size_bytes)
    } else if name.ends_with(".fasta")
        || name.ends_with(".fa")
        || name.ends_with(".fna")
        || name.ends_with(".faa")
        || name.ends_with(".fasta.gz")
        || name.ends_with(".fa.gz")
    {
        inspect_fasta(p, size_bytes)
    } else if name.ends_with(".bed") || name.ends_with(".bed.gz") {
        inspect_bed(p, size_bytes)
    } else if name.ends_with(".gtf")
        || name.ends_with(".gff")
        || name.ends_with(".gff3")
        || name.ends_with(".gtf.gz")
        || name.ends_with(".gff3.gz")
    {
        inspect_gtf_gff(p, size_bytes)
    } else if name.ends_with(".mtx") || name.ends_with(".mtx.gz") {
        inspect_mtx(p, size_bytes)
    } else if name.ends_with(".h5ad") || name.ends_with(".h5") {
        inspect_h5ad(p, size_bytes)
    } else if name.ends_with(".pdb") {
        inspect_pdb(p, size_bytes)
    } else if name.ends_with(".cif") || name.ends_with(".mmcif") {
        inspect_mmcif(p, size_bytes)
    } else if name.ends_with(".mzml") {
        inspect_mzml(p, size_bytes)
    } else if name.ends_with(".tsv") || name.ends_with(".txt") || name.ends_with(".tab") {
        inspect_delimited(p, size_bytes, b'\t')
    } else if name.ends_with(".csv") {
        inspect_delimited(p, size_bytes, b',')
    } else if name.ends_with(".png")
        || name.ends_with(".jpg")
        || name.ends_with(".jpeg")
        || name.ends_with(".tif")
        || name.ends_with(".tiff")
    {
        inspect_image_meta(p, size_bytes)
    } else {
        inspect_generic(p, size_bytes)
    }
}

/// Opens plain or gzipped stream with a single file descriptor by peeking buffered magic bytes.
fn open_maybe_gz(path: &Path) -> Result<Box<dyn BufRead>> {
    let f = File::open(path)?;
    let mut br = BufReader::new(f);
    let head = br.fill_buf()?;
    if head.len() >= 2 && head[0] == 0x1f && head[1] == 0x8b {
        Ok(Box::new(BufReader::new(MultiGzDecoder::new(br))))
    } else {
        Ok(Box::new(br))
    }
}

fn inspect_directory(dir: &Path) -> Result<BioInspectReport> {
    let mut files = Vec::new();
    let mut total_bytes = 0u64;
    let mut ext_counts: BTreeMap<String, usize> = BTreeMap::new();

    for entry in WalkDir::new(dir).max_depth(3).into_iter().flatten() {
        if entry.file_type().is_file() {
            let sz = entry.metadata().map(|m| m.len()).unwrap_or(0);
            total_bytes += sz;
            let rel = entry
                .path()
                .strip_prefix(dir)
                .unwrap_or(entry.path())
                .display()
                .to_string();
            let ext = entry
                .path()
                .extension()
                .and_then(|s| s.to_str())
                .unwrap_or("none")
                .to_lowercase();
            *ext_counts.entry(ext).or_insert(0) += 1;
            if files.len() < 30 {
                files.push(format!("{rel} ({sz} B)"));
            }
        }
    }

    Ok(BioInspectReport {
        path: dir.display().to_string(),
        format: "directory_bundle".into(),
        size_bytes: total_bytes,
        inferred_genome_build: None,
        contig_prefix_style: None,
        coordinate_system: None,
        matrix_scale_state: None,
        inferred_donor_count: None,
        inferred_sample_count: None,
        is_single_cell: false,
        warnings: vec![],
        metadata: json!({
            "file_extension_counts": ext_counts,
            "sample_files": files,
        }),
        preview_records: vec![],
    })
}

/// Fingerprints genome assembly from contig length map (`@SQ`, `##contig`, or `.fai`).
pub fn infer_genome_build_from_lengths(contigs: &BTreeMap<String, u64>) -> Option<String> {
    let chr1 = contigs
        .get("chr1")
        .or_else(|| contigs.get("1"))
        .or_else(|| contigs.get("NC_000001.11"))
        .or_else(|| contigs.get("NC_000001.10"))
        .or_else(|| contigs.get("NC_000067.7"))
        .or_else(|| contigs.get("NC_000067.6"))
        .copied();
    match chr1 {
        Some(248_956_422) => Some("GRCh38 / hg38".into()),
        Some(249_250_621) => Some("GRCh37 / hg19".into()),
        Some(248_387_328) => Some("T2T-CHM13v2.0".into()),
        Some(195_154_279) => Some("GRCm39 / mm39".into()),
        Some(195_471_971) => Some("GRCm38 / mm10".into()),
        _ => {
            if contigs.contains_key("NC_045512.2")
                || contigs.contains_key("MN908947.3")
                || contigs.values().any(|&v| v == 29_903)
            {
                Some("SARS-CoV-2 (Wuhan-Hu-1 / MN908947.3)".into())
            } else {
                None
            }
        }
    }
}

fn is_canonical_chr_prefixed(name: &str) -> bool {
    if let Some(rest) = name.strip_prefix("chr") {
        matches!(
            rest,
            "1" | "2"
                | "3"
                | "4"
                | "5"
                | "6"
                | "7"
                | "8"
                | "9"
                | "10"
                | "11"
                | "12"
                | "13"
                | "14"
                | "15"
                | "16"
                | "17"
                | "18"
                | "19"
                | "20"
                | "21"
                | "22"
                | "X"
                | "Y"
                | "M"
                | "MT"
        )
    } else {
        false
    }
}

fn is_canonical_bare_chrom(name: &str) -> bool {
    matches!(
        name,
        "1" | "2"
            | "3"
            | "4"
            | "5"
            | "6"
            | "7"
            | "8"
            | "9"
            | "10"
            | "11"
            | "12"
            | "13"
            | "14"
            | "15"
            | "16"
            | "17"
            | "18"
            | "19"
            | "20"
            | "21"
            | "22"
            | "X"
            | "Y"
            | "MT"
    )
}

/// Majority-vote contig prefix classifier prioritizing canonical chromosomes over unplaced decoys (`EBV`, `GL000*`).
pub fn classify_contig_prefix<'a, I: Iterator<Item = &'a str>>(names: I) -> Option<String> {
    let mut canon_chr = 0usize;
    let mut canon_bare = 0usize;
    let mut refseq = 0usize;
    let mut any_chr = 0usize;
    let mut total = 0usize;

    for n in names {
        total += 1;
        if is_canonical_chr_prefixed(n) {
            canon_chr += 1;
        } else if is_canonical_bare_chrom(n) {
            canon_bare += 1;
        } else if n.starts_with("NC_") || n.starts_with("NW_") || n.starts_with("NT_") {
            refseq += 1;
        }
        if n.starts_with("chr") {
            any_chr += 1;
        }
    }

    if total == 0 {
        return None;
    }
    if canon_chr > 0 && canon_chr >= canon_bare {
        Some("chr-prefixed (e.g. chr1, chrX)".into())
    } else if canon_bare > 0 {
        Some("bare Ensembl/NCBI style (e.g. 1, 2, MT)".into())
    } else if refseq > 0 && refseq * 2 >= total {
        Some("RefSeq accession (e.g. NC_000001)".into())
    } else if any_chr * 2 >= total && any_chr > 0 {
        Some("chr-prefixed (e.g. chr1, chrX)".into())
    } else {
        Some("custom/scaffold bare contig IDs".into())
    }
}

fn inspect_bam(path: &Path, size_bytes: u64) -> Result<BioInspectReport> {
    let f = File::open(path)?;
    let mut gz = MultiGzDecoder::new(BufReader::new(f));
    let mut magic = [0u8; 4];
    gz.read_exact(&mut magic)
        .context("Invalid BAM file: failed to read BAM\\x01 magic")?;
    if &magic != b"BAM\x01" {
        return Err(anyhow!("Invalid BAM magic bytes"));
    }

    let l_text = gz.read_u32::<LittleEndian>()? as usize;
    if l_text > MAX_BAM_HEADER_BYTES {
        return Err(anyhow!(
            "BAM header l_text ({l_text} bytes) exceeds {MAX_BAM_HEADER_BYTES}-byte safety limit"
        ));
    }
    let mut header_bytes = Vec::with_capacity(l_text.min(64 * 1024));
    (&mut gz)
        .take(l_text as u64)
        .read_to_end(&mut header_bytes)?;
    if header_bytes.len() != l_text {
        return Err(anyhow!("Truncated BAM header text"));
    }
    let header_text = String::from_utf8_lossy(&header_bytes);

    let n_ref = gz.read_u32::<LittleEndian>()? as usize;
    let mut contigs = BTreeMap::new();
    let mut ref_order = Vec::new();
    for _ in 0..n_ref.min(5000) {
        let l_name = gz.read_u32::<LittleEndian>()? as usize;
        if l_name == 0 || l_name > MAX_BAM_REF_NAME_BYTES {
            return Err(anyhow!("Invalid BAM reference name length l_name={l_name}"));
        }
        let mut name_buf = Vec::with_capacity(l_name);
        (&mut gz).take(l_name as u64).read_to_end(&mut name_buf)?;
        if name_buf.len() != l_name {
            return Err(anyhow!("Truncated BAM reference contig entry"));
        }
        let l_ref = gz.read_u32::<LittleEndian>()? as u64;
        let cname = String::from_utf8_lossy(&name_buf)
            .trim_end_matches('\0')
            .to_string();
        if ref_order.len() < 10 {
            ref_order.push(format!("{cname}:{l_ref}"));
        }
        contigs.insert(cname, l_ref);
    }

    let read_groups: Vec<&str> = header_text
        .lines()
        .filter(|l| l.starts_with("@RG"))
        .take(5)
        .collect();
    let bai_adj = PathBuf::from(format!("{}.bai", path.display()));
    let has_bai = bai_adj.exists() || path.with_extension("bai").exists();
    let build = infer_genome_build_from_lengths(&contigs);
    let prefix_style = classify_contig_prefix(contigs.keys().map(|s| s.as_str()));

    let mut warnings = Vec::new();
    if !has_bai {
        warnings
            .push("Missing .bai index; run `samtools index` before random region slicing.".into());
    }

    Ok(BioInspectReport {
        path: path.display().to_string(),
        format: "BAM (Binary Alignment Map)".into(),
        size_bytes,
        inferred_genome_build: build,
        contig_prefix_style: prefix_style,
        coordinate_system: Some("0-based in binary BAM API; 1-based in SAM text output".into()),
        matrix_scale_state: None,
        inferred_donor_count: None,
        inferred_sample_count: if read_groups.is_empty() {
            None
        } else {
            Some(read_groups.len())
        },
        is_single_cell: header_text.contains("CB:Z:") || header_text.contains("cellranger"),
        warnings,
        metadata: json!({
            "has_bai_index": has_bai,
            "reference_contig_count": n_ref,
            "top_contigs": ref_order,
            "read_groups": read_groups,
        }),
        preview_records: vec![],
    })
}

fn inspect_vcf(path: &Path, size_bytes: u64) -> Result<BioInspectReport> {
    let mut reader = open_maybe_gz(path)?;
    let mut contigs = BTreeMap::new();
    let mut info_fields = Vec::new();
    let mut format_fields = Vec::new();
    let mut samples = Vec::new();
    let mut preview = Vec::new();
    let mut header_lines = 0usize;
    let mut record_chroms = Vec::new();
    let mut line = String::new();

    while read_bounded_line(&mut *reader, &mut line, MAX_LINE_SCAN_BYTES)? > 0 {
        let trimmed_end = line.trim_end_matches(['\r', '\n']);
        if trimmed_end.starts_with("##") {
            header_lines += 1;
            if trimmed_end.starts_with("##contig=") {
                if let Some(cap) = VCF_CONTIG_RE.captures(trimmed_end) {
                    if let Ok(len) = cap[2].parse::<u64>() {
                        contigs.insert(cap[1].to_string(), len);
                    }
                }
            } else if trimmed_end.starts_with("##INFO=") && info_fields.len() < 20 {
                if let Some(cap) = VCF_ID_RE.captures(trimmed_end) {
                    info_fields.push(cap[1].to_string());
                }
            } else if trimmed_end.starts_with("##FORMAT=") && format_fields.len() < 15 {
                if let Some(cap) = VCF_ID_RE.captures(trimmed_end) {
                    format_fields.push(cap[1].to_string());
                }
            }
        } else if trimmed_end.starts_with("#CHROM") {
            header_lines += 1;
            let cols: Vec<&str> = trimmed_end.split('\t').collect();
            if cols.len() > 9 {
                samples = cols[9..].iter().map(|s| (*s).to_string()).collect();
            }
        } else if !trimmed_end.trim().is_empty() {
            if let Some(c) = trimmed_end.split('\t').next() {
                record_chroms.push(c.to_string());
            }
            if preview.len() < 5 {
                preview.push(truncate_chars(trimmed_end, 180));
            } else if record_chroms.len() >= 25 {
                break;
            }
        }
    }

    let prefix_style = if !contigs.is_empty() {
        classify_contig_prefix(contigs.keys().map(|s| s.as_str()))
    } else {
        classify_contig_prefix(record_chroms.iter().map(|s| s.as_str()))
    };

    Ok(BioInspectReport {
        path: path.display().to_string(),
        format: "VCF (Variant Call Format)".into(),
        size_bytes,
        inferred_genome_build: infer_genome_build_from_lengths(&contigs),
        contig_prefix_style: prefix_style,
        coordinate_system: Some("1-based closed POS".into()),
        matrix_scale_state: None,
        inferred_donor_count: None,
        inferred_sample_count: if samples.is_empty() {
            None
        } else {
            Some(samples.len())
        },
        is_single_cell: false,
        warnings: vec![],
        metadata: json!({
            "suppressed_meta_header_lines": header_lines,
            "contig_count_in_header": contigs.len(),
            "sample_count": samples.len(),
            "first_10_samples": samples.iter().take(10).cloned().collect::<Vec<_>>(),
            "info_keys": info_fields,
            "format_keys": format_fields,
        }),
        preview_records: preview,
    })
}

fn inspect_fastq(path: &Path, size_bytes: u64) -> Result<BioInspectReport> {
    let mut reader = open_maybe_gz(path)?;
    let mut n_sampled = 0usize;
    let mut lengths = Vec::new();
    let mut gc_bases = 0usize;
    let mut total_bases = 0usize;
    let mut min_q = 255u8;
    let mut max_q = 0u8;
    let mut preview = Vec::new();

    let mut l1 = String::new();
    let mut seq = String::new();
    let mut plus = String::new();
    let mut qual = String::new();

    while n_sampled < 1_000 {
        if read_bounded_line(&mut *reader, &mut l1, MAX_LINE_SCAN_BYTES)? == 0 {
            break;
        }
        if read_bounded_line(&mut *reader, &mut seq, MAX_LINE_SCAN_BYTES)? == 0
            || read_bounded_line(&mut *reader, &mut plus, MAX_LINE_SCAN_BYTES)? == 0
            || read_bounded_line(&mut *reader, &mut qual, MAX_LINE_SCAN_BYTES)? == 0
        {
            break;
        }
        let s = seq.trim();
        let q = qual.trim();
        lengths.push(s.len());
        total_bases += s.len();
        gc_bases += s
            .bytes()
            .filter(|b| matches!(b, b'G' | b'C' | b'g' | b'c'))
            .count();
        for &qb in q.as_bytes() {
            min_q = min_q.min(qb);
            max_q = max_q.max(qb);
        }
        if preview.len() < 2 {
            preview.push(format!(
                "{} | len={} | seq_prefix={}",
                truncate_chars(l1.trim(), 80),
                s.len(),
                truncate_chars(s, 45)
            ));
        }
        n_sampled += 1;
    }

    lengths.sort_unstable();
    let median_len = lengths.get(lengths.len() / 2).copied().unwrap_or(0);
    let gc_pct = if total_bases > 0 {
        (gc_bases as f64 / total_bases as f64) * 100.0
    } else {
        0.0
    };
    // Distinguish modern high-Q NovaSeq X / PacBio HiFi (Phred+33) from legacy Illumina 1.3-1.7 (Phred+64):
    // Legacy Phred+64 only existed on short-read Solexa/GAIIx (<=160 bp) with ASCII scores spanning up to ~104 ('h').
    let phred_encoding = if min_q < 59 || max_q > 106 || median_len > 160 || max_q <= 75 {
        "Phred+33 (Sanger / Illumina 1.8+ / HiFi)"
    } else {
        "Phred+64 (Legacy Illumina 1.3-1.7)"
    };

    Ok(BioInspectReport {
        path: path.display().to_string(),
        format: "FASTQ Sequencing Reads".into(),
        size_bytes,
        inferred_genome_build: None,
        contig_prefix_style: None,
        coordinate_system: None,
        matrix_scale_state: None,
        inferred_donor_count: None,
        inferred_sample_count: None,
        is_single_cell: false,
        warnings: vec![],
        metadata: json!({
            "reads_sampled": n_sampled,
            "read_len_min": lengths.first().copied().unwrap_or(0),
            "read_len_median": median_len,
            "read_len_max": lengths.last().copied().unwrap_or(0),
            "gc_percent": (gc_pct * 10.0).round() / 10.0,
            "phred_encoding": phred_encoding,
        }),
        preview_records: preview,
    })
}

fn inspect_fasta(path: &Path, size_bytes: u64) -> Result<BioInspectReport> {
    let mut contigs = BTreeMap::new();
    let mut preview = Vec::new();
    let mut aa_only_chars = 0usize;
    let mut sampled_seq_chars = 0usize;

    // Fast path: check `.fai` sidecar index first for instant exact chromosome lengths!
    let fai_path = PathBuf::from(format!("{}.fai", path.display()));
    if fai_path.exists() {
        if let Ok(fai_raw) = fs::read_to_string(&fai_path) {
            for l in fai_raw.lines() {
                let cols: Vec<&str> = l.split('\t').collect();
                if cols.len() >= 2 {
                    if let Ok(len) = cols[1].parse::<u64>() {
                        contigs.insert(cols[0].to_string(), len);
                    }
                }
            }
        }
    }

    let used_fai = !contigs.is_empty();
    let mut reader = open_maybe_gz(path)?;
    let mut current_id: Option<String> = None;
    let mut current_len = 0u64;
    let mut scanned_bytes = 0u64;
    let max_scan_bytes: u64 = if !used_fai {
        300 * 1024 * 1024 // 300 MiB covers full human chr1 (~249 MB) to fingerprint GRCh38/GRCh37 accurately
    } else {
        64 * 1024 // `.fai` already gave exact lengths; only sample headers + molecule type
    };

    let mut line = String::new();
    while scanned_bytes < max_scan_bytes {
        let n = read_bounded_line(&mut *reader, &mut line, MAX_LINE_SCAN_BYTES)?;
        if n == 0 {
            break;
        }
        scanned_bytes += n as u64;
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix('>') {
            if !used_fai {
                if let Some(id) = current_id.take() {
                    contigs.insert(id, current_len);
                }
            }
            let id = rest.split_whitespace().next().unwrap_or("seq").to_string();
            if preview.len() < 5 {
                preview.push(truncate_chars(trimmed, 120));
            }
            current_id = Some(id);
            current_len = 0;
        } else if !trimmed.is_empty() {
            current_len += trimmed.len() as u64;
            if sampled_seq_chars < 20_000 {
                for b in trimmed.bytes() {
                    sampled_seq_chars += 1;
                    if matches!(
                        b.to_ascii_uppercase(),
                        b'E' | b'F' | b'I' | b'L' | b'P' | b'Q'
                    ) {
                        aa_only_chars += 1;
                    }
                }
            }
        }
    }
    if !used_fai {
        if let Some(id) = current_id {
            contigs.insert(id, current_len);
        }
    }

    let is_protein = sampled_seq_chars > 0 && (aa_only_chars * 50 > sampled_seq_chars);

    Ok(BioInspectReport {
        path: path.display().to_string(),
        format: if is_protein {
            "FASTA (Amino Acid / Protein)".into()
        } else {
            "FASTA (Nucleotide)".into()
        },
        size_bytes,
        inferred_genome_build: if is_protein {
            None
        } else {
            infer_genome_build_from_lengths(&contigs)
        },
        contig_prefix_style: if is_protein {
            None
        } else {
            classify_contig_prefix(contigs.keys().map(|s| s.as_str()))
        },
        coordinate_system: Some(
            "1-based sequence indexing in HGVS/SAM; 0-based in Python pysam".into(),
        ),
        matrix_scale_state: None,
        inferred_donor_count: None,
        inferred_sample_count: None,
        is_single_cell: false,
        warnings: vec![],
        metadata: json!({
            "molecule_type": if is_protein { "protein" } else { "nucleotide" },
            "has_fai_index": fai_path.exists(),
            "sequences_scanned": contigs.len(),
            "top_sequence_lengths": contigs.iter().take(8).collect::<BTreeMap<_, _>>(),
        }),
        preview_records: preview,
    })
}

fn inspect_bed(path: &Path, size_bytes: u64) -> Result<BioInspectReport> {
    let mut reader = open_maybe_gz(path)?;
    let mut preview = Vec::new();
    let mut chroms = Vec::new();
    let mut warnings = Vec::new();
    let mut zero_len_intervals = 0usize;
    let mut line = String::new();

    for _ in 0..5_000 {
        if read_bounded_line(&mut *reader, &mut line, MAX_LINE_SCAN_BYTES)? == 0 {
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty()
            || trimmed.starts_with('#')
            || trimmed.starts_with("track")
            || trimmed.starts_with("browser")
        {
            continue;
        }
        let cols: Vec<&str> = trimmed.split('\t').collect();
        if cols.len() >= 3 {
            if chroms.len() < 30 && !chroms.iter().any(|c| c == cols[0]) {
                chroms.push(cols[0].to_string());
            }
            if let (Ok(s), Ok(e)) = (cols[1].parse::<i64>(), cols[2].parse::<i64>()) {
                if s == e {
                    zero_len_intervals += 1;
                } else if s > e && warnings.len() < 5 {
                    warnings.push(format!("Invalid BED interval start ({s}) > end ({e})"));
                }
            }
        }
        if preview.len() < 5 {
            preview.push(truncate_chars(trimmed, 150));
        }
    }

    if zero_len_intervals > 0 {
        warnings.push(format!(
            "Found {zero_len_intervals} zero-length (start==end) intervals — possible 1-based VCF coordinates mistakenly written into 0-based half-open BED!"
        ));
    }

    Ok(BioInspectReport {
        path: path.display().to_string(),
        format: "BED Genomic Intervals".into(),
        size_bytes,
        inferred_genome_build: None,
        contig_prefix_style: classify_contig_prefix(chroms.iter().map(|s| s.as_str())),
        coordinate_system: Some("0-based half-open [start, end)".into()),
        matrix_scale_state: None,
        inferred_donor_count: None,
        inferred_sample_count: None,
        is_single_cell: false,
        warnings,
        metadata: json!({
            "observed_chromosomes": chroms,
        }),
        preview_records: preview,
    })
}

fn inspect_gtf_gff(path: &Path, size_bytes: u64) -> Result<BioInspectReport> {
    let mut reader = open_maybe_gz(path)?;
    let mut preview = Vec::new();
    let mut feature_types: BTreeMap<String, usize> = BTreeMap::new();
    let mut chroms = Vec::new();
    let mut line = String::new();

    for _ in 0..5_000 {
        if read_bounded_line(&mut *reader, &mut line, MAX_LINE_SCAN_BYTES)? == 0 {
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let cols: Vec<&str> = trimmed.split('\t').collect();
        if cols.len() >= 8 {
            if chroms.len() < 30 && !chroms.iter().any(|c| c == cols[0]) {
                chroms.push(cols[0].to_string());
            }
            *feature_types.entry(cols[2].to_string()).or_insert(0) += 1;
        }
        if preview.len() < 5 {
            preview.push(truncate_chars(trimmed, 160));
        }
    }

    Ok(BioInspectReport {
        path: path.display().to_string(),
        format: "GTF/GFF Gene Annotations".into(),
        size_bytes,
        inferred_genome_build: None,
        contig_prefix_style: classify_contig_prefix(chroms.iter().map(|s| s.as_str())),
        coordinate_system: Some("1-based closed [start, end]".into()),
        matrix_scale_state: None,
        inferred_donor_count: None,
        inferred_sample_count: None,
        is_single_cell: false,
        warnings: vec![],
        metadata: json!({
            "observed_chromosomes": chroms,
            "sampled_feature_counts": feature_types,
        }),
        preview_records: preview,
    })
}

fn inspect_mtx(path: &Path, size_bytes: u64) -> Result<BioInspectReport> {
    let mut reader = open_maybe_gz(path)?;
    let mut dims = None;
    let mut values = Vec::new();
    let mut preview = Vec::new();
    let mut line = String::new();

    for _ in 0..4_000 {
        if read_bounded_line(&mut *reader, &mut line, MAX_LINE_SCAN_BYTES)? == 0 {
            break;
        }
        let t = line.trim();
        if t.is_empty() || t.starts_with('%') {
            continue;
        }
        if dims.is_none() {
            let parts: Vec<&str> = t.split_whitespace().collect();
            if parts.len() >= 3 {
                dims = Some((
                    parts[0].parse::<u64>().unwrap_or(0),
                    parts[1].parse::<u64>().unwrap_or(0),
                    parts[2].parse::<u64>().unwrap_or(0),
                ));
            }
        } else {
            if preview.len() < 5 {
                preview.push(truncate_chars(t, 120));
            }
            if let Some(val_str) = t.split_whitespace().nth(2) {
                if let Ok(v) = val_str.parse::<f64>() {
                    if v.is_finite() {
                        values.push(v);
                    }
                }
            }
        }
    }

    let scale = classify_numeric_scale(&values);
    let (rows, cols, nnz) = dims.unwrap_or((0, 0, 0));

    Ok(BioInspectReport {
        path: path.display().to_string(),
        format: "MatrixMarket Sparse Matrix (.mtx)".into(),
        size_bytes,
        inferred_genome_build: None,
        contig_prefix_style: None,
        coordinate_system: Some("1-based (row, col) indices in MatrixMarket file".into()),
        matrix_scale_state: Some(scale),
        inferred_donor_count: None,
        inferred_sample_count: None,
        is_single_cell: cols > 100 || rows > 100,
        warnings: vec![],
        metadata: json!({
            "n_rows": rows,
            "n_cols": cols,
            "nnz": nnz,
        }),
        preview_records: preview,
    })
}

fn inspect_h5ad(path: &Path, size_bytes: u64) -> Result<BioInspectReport> {
    let mut f = File::open(path)?;
    let chunk_cap = 512 * 1024usize;
    let mut head = vec![0u8; size_bytes.min(chunk_cap as u64) as usize];
    let n = f.read(&mut head)?;
    head.truncate(n);

    if head.len() < 8 || &head[..8] != b"\x89HDF\r\n\x1a\n" {
        return Err(anyhow!("Invalid HDF5/.h5ad superblock signature"));
    }

    // Also scan trailing 512 KiB where AnnData frequently writes `uns`, `layers`, and string heaps
    let mut tail = Vec::new();
    if size_bytes > chunk_cap as u64 {
        let tail_offset = size_bytes - chunk_cap as u64;
        if f.seek(SeekFrom::Start(tail_offset)).is_ok() {
            let _ = (&mut f).take(chunk_cap as u64).read_to_end(&mut tail);
        }
    }

    let head_lossy = String::from_utf8_lossy(&head);
    let tail_lossy = String::from_utf8_lossy(&tail);
    let contains_sym = |k: &str| head_lossy.contains(k) || tail_lossy.contains(k);

    let known_slots: Vec<&str> = [
        "obs", "var", "obsm", "varm", "layers", "uns", "raw", "X_pca", "X_umap", "counts", "log1p",
    ]
    .iter()
    .copied()
    .filter(|k| contains_sym(k))
    .collect();

    let has_log1p_marker = contains_sym("log1p") || contains_sym("normalize_total");
    let has_counts_layer = contains_sym("counts");
    let has_donor_obs = contains_sym("donor_id")
        || contains_sym("patient_id")
        || contains_sym("donor")
        || contains_sym("subject_id");

    let inferred_scale = if has_log1p_marker {
        Some(MatrixScaleState::LogNormalizedFloats)
    } else {
        None
    };

    let mut warnings = Vec::new();
    if has_log1p_marker {
        warnings.push(
            "Detected `log1p`/`normalize_total` metadata in `.h5ad`: `adata.X` is likely already log-normalized floats; use `adata.layers['counts']` or `adata.raw.X` for PyDESeq2/DESeq2/scVI!".into(),
        );
    } else if has_counts_layer {
        warnings.push(
            "Found `layers['counts']` — inspect `adata.X` max/dtype before running PyDESeq2/scVI in case `adata.X` is already log1p-normalized!".into(),
        );
    }
    if has_donor_obs {
        warnings.push(
            "Detected donor/patient covariate in `adata.obs` — aggregate pseudobulk per `(donor_id, cell_type)` instead of running cell-level Wilcoxon/t-tests!".into(),
        );
    }

    Ok(BioInspectReport {
        path: path.display().to_string(),
        format: "AnnData HDF5 (.h5ad)".into(),
        size_bytes,
        inferred_genome_build: None,
        contig_prefix_style: None,
        coordinate_system: None,
        matrix_scale_state: inferred_scale,
        inferred_donor_count: None,
        inferred_sample_count: None,
        is_single_cell: true,
        warnings,
        metadata: json!({
            "hdf5_signature_valid": true,
            "detected_anndata_groups_and_keys": known_slots,
            "has_donor_covariate_in_obs": has_donor_obs,
        }),
        preview_records: vec![],
    })
}

/// Scans tabular files (`.csv`, `.tsv`), distinguishing clinical metadata tables from
/// expression matrices, extracting cohort donor/sample counts, and classifying numeric scale!
fn inspect_delimited(path: &Path, size_bytes: u64, delimiter: u8) -> Result<BioInspectReport> {
    let file = File::open(path)?;
    let mut rdr = csv::ReaderBuilder::new()
        .delimiter(delimiter)
        .flexible(true)
        .from_reader(file);

    let headers: Vec<String> = rdr
        .headers()
        .map(|h| h.iter().map(|s| s.trim().to_string()).collect())
        .unwrap_or_default();

    let fname_lower = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or_default()
        .to_lowercase();

    let donor_col_idx = headers.iter().position(|h| DONOR_COL_RE.is_match(h));
    let sample_col_idx = headers.iter().position(|h| SAMPLE_COL_RE.is_match(h));
    let clinical_header_hits = headers
        .iter()
        .filter(|h| CLINICAL_HEADER_RE.is_match(h))
        .count();
    let stat_header_hits = headers
        .iter()
        .filter(|h| STAT_RESULT_HEADER_RE.is_match(h))
        .count();

    // Gene columns where Excel `1-Mar` / `2-Sep` mangling should be audited
    let mut gene_col_indices: Vec<usize> = headers
        .iter()
        .enumerate()
        .filter(|(_, h)| GENE_COL_RE.is_match(h))
        .map(|(i, _)| i)
        .collect();
    if gene_col_indices.is_empty() && clinical_header_hits < 2 && donor_col_idx != Some(0) {
        gene_col_indices.push(0);
    }

    let mut row_count = 0usize;
    let mut numeric_samples = Vec::new();
    let mut non_numeric_data_cells = 0usize;
    let mut total_data_cells = 0usize;
    let mut excel_corrupted_examples = Vec::new();
    let mut ensembl_versioned_examples = Vec::new();
    let mut preview = Vec::new();
    let mut missing_cells = 0usize;
    let mut unique_donors: BTreeSet<String> = BTreeSet::new();
    let mut unique_samples: BTreeSet<String> = BTreeSet::new();

    for result in rdr.records().take(10_000) {
        let rec = result?;
        row_count += 1;
        if preview.len() < 5 {
            let row_preview: Vec<String> =
                rec.iter().take(8).map(|c| truncate_chars(c, 30)).collect();
            preview.push(row_preview.join(if delimiter == b'\t' { "\t" } else { ", " }));
        }

        if let Some(di) = donor_col_idx {
            if let Some(val) = rec.get(di).map(str::trim).filter(|s| !s.is_empty()) {
                unique_donors.insert(val.to_string());
            }
        }
        if let Some(si) = sample_col_idx {
            if let Some(val) = rec.get(si).map(str::trim).filter(|s| !s.is_empty()) {
                unique_samples.insert(val.to_string());
            }
        }

        for &gi in &gene_col_indices {
            if let Some(gval) = rec.get(gi).map(str::trim) {
                if EXCEL_GENE_RE.is_match(gval) && excel_corrupted_examples.len() < 5 {
                    let s = gval.to_string();
                    if !excel_corrupted_examples.contains(&s) {
                        excel_corrupted_examples.push(s);
                    }
                }
                if ENSEMBL_VER_RE.is_match(gval) && ensembl_versioned_examples.len() < 5 {
                    let s = gval.to_string();
                    if !ensembl_versioned_examples.contains(&s) {
                        ensembl_versioned_examples.push(s);
                    }
                }
            }
        }

        for cell in rec.iter().skip(1).take(16) {
            let trimmed = cell.trim();
            if trimmed.is_empty()
                || trimmed.eq_ignore_ascii_case("na")
                || trimmed.eq_ignore_ascii_case("nan")
                || trimmed.eq_ignore_ascii_case("null")
            {
                missing_cells += 1;
            } else {
                total_data_cells += 1;
                if let Ok(v) = trimmed.parse::<f64>() {
                    if v.is_finite() && numeric_samples.len() < 4_000 {
                        numeric_samples.push(v);
                    }
                } else {
                    non_numeric_data_cells += 1;
                }
            }
        }
    }

    let is_metadata_filename = fname_lower.contains("meta")
        || fname_lower.contains("clinical")
        || fname_lower.contains("coldata")
        || fname_lower.contains("pheno")
        || fname_lower.contains("sample_sheet")
        || fname_lower.contains("samples.")
        || fname_lower.contains("design");

    let is_clinical_metadata = is_metadata_filename
        || clinical_header_hits >= 2
        || donor_col_idx.is_some()
        || (total_data_cells > 0 && non_numeric_data_cells * 10 > total_data_cells * 3);

    let is_stat_results_table = stat_header_hits >= 1;

    let scale = if is_clinical_metadata {
        MatrixScaleState::ClinicalOrSampleMetadata
    } else if is_stat_results_table {
        MatrixScaleState::NonNumericOrMixed
    } else {
        classify_numeric_scale(&numeric_samples)
    };

    let inferred_donor_count = if !unique_donors.is_empty() {
        Some(unique_donors.len())
    } else {
        None
    };

    let inferred_sample_count = if !unique_samples.is_empty() {
        Some(unique_samples.len())
    } else if (is_metadata_filename || donor_col_idx.is_some() || clinical_header_hits >= 2)
        && row_count > 0
    {
        Some(row_count)
    } else if !is_clinical_metadata && !is_stat_results_table && headers.len() >= 3 {
        Some(headers.len() - 1)
    } else {
        None
    };

    let mut warnings = Vec::new();
    if !excel_corrupted_examples.is_empty() {
        warnings.push(format!(
            "EXCEL GENE CORRUPTION DETECTED ({:?}): e.g. `1-Mar` -> `MARCHF1`, `2-Sep` -> `SEPTIN2`!",
            excel_corrupted_examples
        ));
    }
    if !ensembl_versioned_examples.is_empty() {
        warnings.push(format!(
            "Ensembl version suffixes detected ({:?}): strip `.version` before joining against HGNC/pathway tables!",
            ensembl_versioned_examples
        ));
    }

    Ok(BioInspectReport {
        path: path.display().to_string(),
        format: if delimiter == b'\t' {
            "TSV Tabular Matrix".into()
        } else {
            "CSV Tabular Matrix".into()
        },
        size_bytes,
        inferred_genome_build: None,
        contig_prefix_style: None,
        coordinate_system: None,
        matrix_scale_state: Some(scale),
        inferred_donor_count,
        inferred_sample_count,
        is_single_cell: is_clinical_metadata && row_count > 500 && donor_col_idx.is_some(),
        warnings,
        metadata: json!({
            "table_role": if is_clinical_metadata {
                "clinical_or_sample_metadata"
            } else if is_stat_results_table {
                "statistical_results_table"
            } else {
                "feature_matrix_or_generic"
            },
            "n_columns": headers.len(),
            "rows_sampled": row_count,
            "first_15_columns": headers.iter().take(15).cloned().collect::<Vec<_>>(),
            "sampled_missing_cells": missing_cells,
        }),
        preview_records: preview,
    })
}

pub fn classify_numeric_scale(values: &[f64]) -> MatrixScaleState {
    if values.len() < 5 {
        return MatrixScaleState::NonNumericOrMixed;
    }
    let min_val = values.iter().copied().fold(f64::INFINITY, f64::min);
    let max_val = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let all_int = values.iter().all(|&v| (v - v.round()).abs() < 1e-9);

    if min_val < -1e-9 {
        MatrixScaleState::SignedCenteredFloats
    } else if all_int && max_val > 25.0 {
        MatrixScaleState::IntegerRawCounts
    } else if all_int {
        MatrixScaleState::SparseOrBinaryIntegers
    } else if max_val <= 24.0 {
        MatrixScaleState::LogNormalizedFloats
    } else {
        MatrixScaleState::LinearNormalizedAbundance
    }
}

fn three_to_one_aa(code: &str) -> Option<char> {
    match code.trim().to_ascii_uppercase().as_str() {
        "ALA" => Some('A'),
        "ARG" => Some('R'),
        "ASN" => Some('N'),
        "ASP" => Some('D'),
        "CYS" | "CSO" => Some('C'),
        "GLN" => Some('Q'),
        "GLU" | "PCA" => Some('E'),
        "GLY" => Some('G'),
        "HIS" => Some('H'),
        "ILE" => Some('I'),
        "LEU" => Some('L'),
        "LYS" | "KCX" | "MLY" => Some('K'),
        "MET" | "MSE" => Some('M'),
        "PHE" => Some('F'),
        "PRO" | "HYP" => Some('P'),
        "SER" | "SEP" => Some('S'),
        "THR" | "TPO" => Some('T'),
        "TRP" => Some('W'),
        "TYR" | "PTR" => Some('Y'),
        "VAL" => Some('V'),
        "SEC" => Some('U'),
        _ => None,
    }
}

fn summarize_chain_sequences(
    chain_seqs: &BTreeMap<String, String>,
) -> (Vec<Value>, Vec<String>, bool) {
    let mut seen_unique_seqs: BTreeSet<String> = BTreeSet::new();
    let mut seq_previews = Vec::new();
    let mut preview_records = Vec::new();
    let mut has_long_chain = false;

    for (ch, seq) in chain_seqs {
        if seq.len() >= 20 {
            has_long_chain = true;
        }
        if seq.len() < 5 {
            continue;
        }
        // Deduplicate identical homomer chains while still reporting up to 6 unique polymer chains
        if seen_unique_seqs.insert(seq.clone()) && seq_previews.len() < 6 {
            seq_previews.push(json!({
                "chain": ch,
                "length": seq.len(),
                "sequence_prefix": truncate_chars(seq, 300),
            }));
            preview_records.push(format!(
                ">chain_{ch} (len={}): {}",
                seq.len(),
                truncate_chars(seq, 160)
            ));
        }
    }

    (seq_previews, preview_records, has_long_chain)
}

fn inspect_pdb(path: &Path, size_bytes: u64) -> Result<BioInspectReport> {
    let mut reader = open_maybe_gz(path)?;
    let mut chains = Vec::new();
    let mut atom_count = 0usize;
    let mut bfactors = Vec::new();
    let mut hetatms = Vec::new();
    let mut seen_res: BTreeSet<(String, String)> = BTreeSet::new();
    let mut chain_seqs: BTreeMap<String, String> = BTreeMap::new();
    let mut line = String::new();

    for _ in 0..80_000 {
        if read_bounded_line(&mut *reader, &mut line, MAX_LINE_SCAN_BYTES)? == 0 {
            break;
        }
        let is_atom = line.starts_with("ATOM  ");
        let is_hetatm = line.starts_with("HETATM");
        if is_atom || is_hetatm {
            if is_atom {
                atom_count += 1;
            }
            let res_name = line.get(17..20).map(str::trim).unwrap_or("");
            let ch = line.get(21..22).map(str::trim).unwrap_or("").to_string();
            let res_seq = line.get(22..27).map(str::trim).unwrap_or("").to_string();

            if is_atom && !ch.is_empty() && !chains.contains(&ch) {
                chains.push(ch.clone());
            }
            if !ch.is_empty() && !res_seq.is_empty() {
                if let Some(aa) = three_to_one_aa(res_name) {
                    if seen_res.insert((ch.clone(), res_seq)) {
                        chain_seqs.entry(ch.clone()).or_default().push(aa);
                    }
                }
            }
            if is_atom {
                if let Some(bf_slice) = line.get(60..66) {
                    if let Ok(bf) = bf_slice.trim().parse::<f64>() {
                        if bf.is_finite() {
                            bfactors.push(bf);
                        }
                    }
                }
            } else if res_name != "HOH"
                && !res_name.is_empty()
                && !hetatms.iter().any(|x| x == res_name)
                && hetatms.len() < 15
            {
                hetatms.push(res_name.to_string());
            }
        }
    }

    let mean_bfac = if bfactors.is_empty() {
        0.0
    } else {
        bfactors.iter().sum::<f64>() / bfactors.len() as f64
    };
    let (chain_sequences_preview, preview_records, has_long_chain) =
        summarize_chain_sequences(&chain_seqs);
    let mut warnings = Vec::new();
    if atom_count > 0 && has_long_chain {
        warnings.push(
            "Polymer chain sequences extracted directly from atomic coordinates; verify organism/protein identity via sequence homology (blastp/uniprot) rather than trusting expression-host or scrubbed metadata headers.".into(),
        );
    }

    Ok(BioInspectReport {
        path: path.display().to_string(),
        format: "Protein 3D Structure (PDB)".into(),
        size_bytes,
        inferred_genome_build: None,
        contig_prefix_style: None,
        coordinate_system: None,
        matrix_scale_state: None,
        inferred_donor_count: None,
        inferred_sample_count: None,
        is_single_cell: false,
        warnings,
        metadata: json!({
            "chains": chains,
            "sampled_atoms": atom_count,
            "non_water_ligands": hetatms,
            "mean_bfactor_or_plddt": (mean_bfac * 10.0).round() / 10.0,
            "chain_sequences_preview": chain_sequences_preview,
        }),
        preview_records,
    })
}

fn inspect_mmcif(path: &Path, size_bytes: u64) -> Result<BioInspectReport> {
    let mut reader = open_maybe_gz(path)?;
    let mut atom_cols: Vec<String> = Vec::new();
    let mut in_atom_headers = false;
    let mut chains = Vec::new();
    let mut atom_count = 0usize;
    let mut bfactors = Vec::new();
    let mut hetatms = Vec::new();
    let mut seen_res: BTreeSet<(String, String)> = BTreeSet::new();
    let mut chain_seqs: BTreeMap<String, String> = BTreeMap::new();
    let mut line = String::new();

    for _ in 0..120_000 {
        if read_bounded_line(&mut *reader, &mut line, MAX_LINE_SCAN_BYTES)? == 0 {
            break;
        }
        let t = line.trim();
        if let Some(field) = t.strip_prefix("_atom_site.") {
            in_atom_headers = true;
            atom_cols.push(field.split_whitespace().next().unwrap_or("").to_string());
            continue;
        }
        if in_atom_headers && (t.starts_with("ATOM ") || t.starts_with("HETATM ")) {
            let toks: Vec<&str> = t.split_whitespace().collect();
            let asym_idx = atom_cols
                .iter()
                .position(|c| c == "auth_asym_id" || c == "label_asym_id")
                .unwrap_or(6);
            let comp_idx = atom_cols
                .iter()
                .position(|c| c == "auth_comp_id" || c == "label_comp_id")
                .unwrap_or(5);
            let seq_idx = atom_cols
                .iter()
                .position(|c| c == "label_seq_id" || c == "auth_seq_id")
                .unwrap_or(8);
            let b_idx = atom_cols.iter().position(|c| c == "B_iso_or_equiv");

            let ch_opt = toks
                .get(asym_idx)
                .copied()
                .filter(|&c| c != "." && c != "?");
            let comp_opt = toks.get(comp_idx).copied();
            let seq_opt = toks.get(seq_idx).copied().filter(|&s| s != "." && s != "?");

            if let (Some(ch), Some(comp), Some(seq_id)) = (ch_opt, comp_opt, seq_opt) {
                if let Some(aa) = three_to_one_aa(comp) {
                    if seen_res.insert((ch.to_string(), seq_id.to_string())) {
                        chain_seqs.entry(ch.to_string()).or_default().push(aa);
                    }
                }
            }

            if toks.first() == Some(&"ATOM") {
                atom_count += 1;
                if let Some(ch) = ch_opt {
                    if !chains.iter().any(|x| x == ch) {
                        chains.push(ch.to_string());
                    }
                }
                if let Some(bi) = b_idx {
                    if let Some(bf) = toks.get(bi).and_then(|s| s.parse::<f64>().ok()) {
                        if bf.is_finite() {
                            bfactors.push(bf);
                        }
                    }
                }
            } else if toks.first() == Some(&"HETATM") {
                if let Some(res) = comp_opt {
                    if res != "HOH"
                        && res != "."
                        && !hetatms.iter().any(|x| x == res)
                        && hetatms.len() < 15
                    {
                        hetatms.push(res.to_string());
                    }
                }
            }
        }
    }

    let mean_bfac = if bfactors.is_empty() {
        0.0
    } else {
        bfactors.iter().sum::<f64>() / bfactors.len() as f64
    };
    let (chain_sequences_preview, preview_records, has_long_chain) =
        summarize_chain_sequences(&chain_seqs);
    let mut warnings = Vec::new();
    if atom_count > 0 && has_long_chain {
        warnings.push(
            "Polymer chain sequences extracted directly from atomic coordinates; verify organism/protein identity via sequence homology (blastp/uniprot) rather than trusting expression-host or scrubbed metadata headers.".into(),
        );
    }

    Ok(BioInspectReport {
        path: path.display().to_string(),
        format: "Macromolecular Crystallographic / AlphaFold Structure (mmCIF)".into(),
        size_bytes,
        inferred_genome_build: None,
        contig_prefix_style: None,
        coordinate_system: None,
        matrix_scale_state: None,
        inferred_donor_count: None,
        inferred_sample_count: None,
        is_single_cell: false,
        warnings,
        metadata: json!({
            "chains": chains,
            "sampled_atoms": atom_count,
            "non_water_ligands": hetatms,
            "mean_bfactor_or_plddt": (mean_bfac * 10.0).round() / 10.0,
            "chain_sequences_preview": chain_sequences_preview,
        }),
        preview_records,
    })
}

fn inspect_mzml(path: &Path, size_bytes: u64) -> Result<BioInspectReport> {
    let mut reader = open_maybe_gz(path)?;
    let mut ms1 = 0usize;
    let mut ms2 = 0usize;
    let mut line = String::new();
    for _ in 0..30_000 {
        if read_bounded_line(&mut *reader, &mut line, MAX_LINE_SCAN_BYTES)? == 0 {
            break;
        }
        if line.contains("name=\"ms level\" value=\"1\"") {
            ms1 += 1;
        } else if line.contains("name=\"ms level\" value=\"2\"") {
            ms2 += 1;
        }
    }

    Ok(BioInspectReport {
        path: path.display().to_string(),
        format: "mzML Mass Spectrometry".into(),
        size_bytes,
        inferred_genome_build: None,
        contig_prefix_style: None,
        coordinate_system: None,
        matrix_scale_state: None,
        inferred_donor_count: None,
        inferred_sample_count: None,
        is_single_cell: false,
        warnings: vec![],
        metadata: json!({
            "sampled_ms1_spectra": ms1,
            "sampled_ms2_spectra": ms2,
        }),
        preview_records: vec![],
    })
}

fn inspect_image_meta(path: &Path, size_bytes: u64) -> Result<BioInspectReport> {
    // O(1) header-only dimension read without decoding multi-megapixel raster buffers!
    let (w, h) = image::image_dimensions(path)?;
    Ok(BioInspectReport {
        path: path.display().to_string(),
        format: "Scientific Figure / Blot Image".into(),
        size_bytes,
        inferred_genome_build: None,
        contig_prefix_style: None,
        coordinate_system: Some("Normalized [0.0..1.0] via `cloneos grid-crop`".into()),
        matrix_scale_state: None,
        inferred_donor_count: None,
        inferred_sample_count: None,
        is_single_cell: false,
        warnings: if w > 1600 || h > 1600 {
            vec!["High-DPI figure (>1600px): run `cloneos grid-crop` before visual reading to prevent glyph downsampling loss.".into()]
        } else {
            vec![]
        },
        metadata: json!({ "width_px": w, "height_px": h }),
        preview_records: vec![],
    })
}

fn inspect_generic(path: &Path, size_bytes: u64) -> Result<BioInspectReport> {
    let mut reader = open_maybe_gz(path)?;
    let mut preview = Vec::new();
    let mut line = String::new();
    for _ in 0..5 {
        if read_bounded_line(&mut *reader, &mut line, 64 * 1024)? == 0 {
            break;
        }
        preview.push(truncate_chars(line.trim_end_matches(['\r', '\n']), 150));
    }
    Ok(BioInspectReport {
        path: path.display().to_string(),
        format: "generic_file".into(),
        size_bytes,
        inferred_genome_build: None,
        contig_prefix_style: None,
        coordinate_system: None,
        matrix_scale_state: None,
        inferred_donor_count: None,
        inferred_sample_count: None,
        is_single_cell: false,
        warnings: vec![],
        metadata: json!({}),
        preview_records: preview,
    })
}

/// Streams at most `limit` (capped at 100) data rows from a biological file, using format-aware
/// genomic interval overlap for BED (`[start, end)`), GTF/GFF (`[cols[3], cols[4]]`), and VCF (`POS..POS+len(REF)-1`).
pub fn slice_records(
    path: impl AsRef<Path>,
    region: Option<&str>,
    limit: usize,
) -> Result<Vec<String>> {
    let p = path.as_ref();
    let fname = p
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or_default()
        .to_lowercase();
    let is_gtf = fname.ends_with(".gtf")
        || fname.ends_with(".gff")
        || fname.ends_with(".gff3")
        || fname.ends_with(".gtf.gz")
        || fname.ends_with(".gff3.gz");
    let is_bed = fname.ends_with(".bed") || fname.ends_with(".bed.gz");
    let is_vcf = fname.ends_with(".vcf") || fname.ends_with(".vcf.gz");

    let capped = limit.clamp(1, 100);
    let mut reader = open_maybe_gz(p)?;
    let parsed_region = match region {
        Some(r) => Some(
            parse_genomic_region(r)
                .ok_or_else(|| anyhow!("Invalid genomic region '{r}' (expected chr:start-end)"))?,
        ),
        None => None,
    };
    let mut out = Vec::new();
    let mut line = String::new();

    while read_bounded_line(&mut *reader, &mut line, MAX_LINE_SCAN_BYTES)? > 0 {
        let trimmed = line.trim_end_matches(['\r', '\n']);
        if trimmed.starts_with("##") {
            continue;
        }
        if let Some((ref target_chr, q_start, q_end)) = parsed_region {
            if trimmed.starts_with('#')
                || trimmed.starts_with("track")
                || trimmed.starts_with("browser")
            {
                continue;
            }
            let cols: Vec<&str> = trimmed.split('\t').collect();
            if cols.len() < 2 || cols[0] != target_chr {
                continue;
            }

            let overlaps = if is_gtf && cols.len() >= 5 {
                match (cols[3].parse::<u64>(), cols[4].parse::<u64>()) {
                    (Ok(rs), Ok(re)) => rs <= q_end && re >= q_start,
                    _ => false,
                }
            } else if is_bed && cols.len() >= 3 {
                match (cols[1].parse::<u64>(), cols[2].parse::<u64>()) {
                    (Ok(bs), Ok(be)) => {
                        let start_1b = bs.saturating_add(1);
                        let end_1b = be.max(start_1b);
                        start_1b <= q_end && end_1b >= q_start
                    }
                    _ => false,
                }
            } else if is_vcf && cols.len() >= 4 {
                match cols[1].parse::<u64>() {
                    Ok(pos) => {
                        let ref_len = (cols[3].len() as u64).max(1);
                        let rec_end = pos.saturating_add(ref_len - 1);
                        pos <= q_end && rec_end >= q_start
                    }
                    Err(_) => false,
                }
            } else {
                match cols[1].parse::<u64>() {
                    Ok(pos) => pos >= q_start && pos <= q_end,
                    Err(_) => false,
                }
            };

            if !overlaps {
                continue;
            }
        }
        out.push(truncate_chars(trimmed, 240));
        if out.len() >= capped {
            break;
        }
    }
    Ok(out)
}

fn parse_genomic_region(r: &str) -> Option<(String, u64, u64)> {
    let (chr, span) = r.split_once(':')?;
    let clean = span.replace(',', "");
    let (s, e) = clean.split_once('-')?;
    let start: u64 = s.trim().parse().ok()?;
    let end: u64 = e.trim().parse().ok()?;
    if start > end {
        return None;
    }
    Some((chr.trim().to_string(), start, end))
}

/// Renders a 10% normalized coordinate grid + horizontal lane ruler lines onto a scientific figure,
/// optionally cropping `[x1, y1, x2, y2]` in `0.0..1.0` space and inverting dark-background gels.
pub fn render_grid_or_crop(
    input_path: impl AsRef<Path>,
    output_path: impl AsRef<Path>,
    crop_norm: Option<[f32; 4]>,
    invert: bool,
) -> Result<Value> {
    let mut img: DynamicImage = image::open(input_path.as_ref())?;
    let (orig_w, orig_h) = img.dimensions();
    if orig_w == 0 || orig_h == 0 {
        return Err(anyhow!("Image has zero dimension ({orig_w}x{orig_h})"));
    }

    if let Some([x1, y1, x2, y2]) = crop_norm {
        if ![x1, y1, x2, y2].iter().all(|v| v.is_finite()) || x2 <= x1 || y2 <= y1 {
            return Err(anyhow!(
                "Invalid normalized crop bounding box [{x1}, {y1}, {x2}, {y2}]: require finite 0.0 <= x1 < x2 <= 1.0 and 0.0 <= y1 < y2 <= 1.0"
            ));
        }
        let cx = ((x1.clamp(0.0, 1.0) * orig_w as f32) as u32).min(orig_w - 1);
        let cy = ((y1.clamp(0.0, 1.0) * orig_h as f32) as u32).min(orig_h - 1);
        let cw = (((x2.clamp(0.0, 1.0) - x1.clamp(0.0, 1.0)) * orig_w as f32).round() as u32)
            .max(1)
            .min(orig_w - cx);
        let ch = (((y2.clamp(0.0, 1.0) - y1.clamp(0.0, 1.0)) * orig_h as f32).round() as u32)
            .max(1)
            .min(orig_h - cy);
        img = img.crop_imm(cx, cy, cw, ch);
    }

    if invert {
        img.invert();
    }

    let mut rgba: RgbaImage = img.to_rgba8();
    let (w, h) = rgba.dimensions();
    let grid_color = Rgba([220, 50, 47, 150]);

    // Draw 10% normalized vertical & horizontal ruler lines using u64 math to prevent u32 overflow
    for step in 1u64..10 {
        let gx = ((u64::from(w) * step) / 10) as u32;
        for y in 0..h {
            if y % 2 == 0 && gx < w {
                rgba.put_pixel(gx, y, grid_color);
            }
        }
        let gy = ((u64::from(h) * step) / 10) as u32;
        for x in 0..w {
            if x % 2 == 0 && gy < h {
                rgba.put_pixel(x, gy, grid_color);
            }
        }
    }

    if let Some(parent) = output_path.as_ref().parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    rgba.save(output_path.as_ref())?;
    Ok(json!({
        "input_dimensions": [orig_w, orig_h],
        "output_dimensions": [w, h],
        "output_path": output_path.as_ref().display().to_string(),
        "grid_spacing": "0.10 normalized intervals",
        "inverted": invert,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use tempfile::tempdir;

    #[test]
    fn vcf_inspection_ignores_ebv_decoy_sort_order_and_detects_grch38_chr_prefixed() {
        let dir = tempdir().unwrap();
        let vcf_path = dir.path().join("mystery.vcf");
        let mut f = File::create(&vcf_path).unwrap();
        writeln!(f, "##fileformat=VCFv4.2").unwrap();
        // Unplaced decoys that sort ASCII-before `chr1` in BTreeMap!
        writeln!(f, "##contig=<ID=EBV,length=171823>").unwrap();
        writeln!(f, "##contig=<ID=GL000009.2,length=201709>").unwrap();
        writeln!(f, "##contig=<ID=chr1,length=248956422>").unwrap();
        writeln!(f, "##contig=<ID=chr2,length=242193529>").unwrap();
        writeln!(
            f,
            "##INFO=<ID=AF,Number=A,Type=Float,Description=\"Allele Freq\">"
        )
        .unwrap();
        writeln!(f, "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO").unwrap();
        writeln!(f, "chr1\t7675088\t.\tC\tT\t99\tPASS\tAF=0.42").unwrap();

        let rep = inspect_path(&vcf_path).unwrap();
        assert_eq!(rep.inferred_genome_build.as_deref(), Some("GRCh38 / hg38"));
        assert!(rep.contig_prefix_style.unwrap().contains("chr-prefixed"));
        assert!(rep.coordinate_system.unwrap().contains("1-based"));
        assert_eq!(rep.preview_records.len(), 1);
    }

    #[test]
    fn clinical_metadata_table_is_distinguished_from_log1p_expression_matrix() {
        let dir = tempdir().unwrap();
        let meta_csv = dir.path().join("sample_metadata.csv");
        fs::write(
            &meta_csv,
            "sample_id,donor_id,condition,RIN,collection_date\n\
             S1,D1,control,9.2,14-Feb\n\
             S2,D1,treated,8.8,14-Feb\n\
             S3,D2,control,9.5,15-May\n\
             S4,D2,treated,9.1,15-May\n\
             S5,D3,control,8.7,16-Jun\n\
             S6,D3,treated,9.0,16-Jun\n",
        )
        .unwrap();

        let meta_rep = inspect_path(&meta_csv).unwrap();
        assert_eq!(
            meta_rep.matrix_scale_state,
            Some(MatrixScaleState::ClinicalOrSampleMetadata)
        );
        assert_eq!(meta_rep.inferred_donor_count, Some(3));
        assert_eq!(meta_rep.inferred_sample_count, Some(6));
        assert!(
            meta_rep.warnings.is_empty(),
            "Dates like 14-Feb in clinical metadata must not trigger Excel gene warnings"
        );

        let expr_tsv = dir.path().join("expr.tsv");
        fs::write(
            &expr_tsv,
            "gene_id\tS1\tS2\tS3\n\
             1-Mar\t2.41\t3.12\t0.85\n\
             ENSG00000141510.18\t5.11\t4.89\t6.02\n\
             TP53\t1.05\t0.00\t2.77\n",
        )
        .unwrap();

        let rep = inspect_path(&expr_tsv).unwrap();
        assert_eq!(
            rep.matrix_scale_state,
            Some(MatrixScaleState::LogNormalizedFloats)
        );
        assert_eq!(rep.warnings.len(), 2);
    }

    #[test]
    fn slice_records_handles_gtf_and_bed_spanning_intervals_accurately() {
        let dir = tempdir().unwrap();
        let gtf = dir.path().join("genes.gtf");
        fs::write(
            &gtf,
            "chr17\tHAVANA\tgene\t7668402\t7687550\t.\t-\t.\tgene_name \"TP53\";\n",
        )
        .unwrap();
        // Query right inside TP53 body (7675000-7676000) where start (7668402) < q_start!
        let hits = slice_records(&gtf, Some("chr17:7675000-7676000"), 10).unwrap();
        assert_eq!(hits.len(), 1);

        let bed = dir.path().join("peaks.bed");
        fs::write(&bed, "chr17\t7674999\t7675000\tpeak1\n").unwrap();
        // 0-based [7674999, 7675000) == 1-based base 7675000 -> must overlap 7675000-7675000, NOT 7674999-7674999!
        assert_eq!(
            slice_records(&bed, Some("chr17:7675000-7675000"), 10)
                .unwrap()
                .len(),
            1
        );
        assert_eq!(
            slice_records(&bed, Some("chr17:7674999-7674999"), 10)
                .unwrap()
                .len(),
            0
        );
    }

    #[test]
    fn mmcif_inspection_extracts_polymer_sequence_including_modified_residues() {
        let dir = tempdir().unwrap();
        let cif = dir.path().join("struct.cif");
        fs::write(
            &cif,
            "data_scrubbed\n\
             loop_\n\
             _atom_site.group_PDB\n\
             _atom_site.id\n\
             _atom_site.label_atom_id\n\
             _atom_site.label_comp_id\n\
             _atom_site.label_asym_id\n\
             _atom_site.label_seq_id\n\
             _atom_site.B_iso_or_equiv\n\
             ATOM 1 N MET A 1 20.0\n\
             ATOM 2 CA MET A 1 20.0\n\
             ATOM 3 CA ALA A 2 21.0\n\
             HETATM 4 CA TPO A 3 22.0\n\
             HETATM 5 CA SEP A 4 23.0\n\
             ATOM 6 CA GLY A 5 24.0\n\
             HETATM 7 O HOH A . 30.0\n",
        )
        .unwrap();

        let rep = inspect_path(&cif).unwrap();
        assert_eq!(rep.preview_records.len(), 1);
        assert!(rep.preview_records[0].contains(">chain_A (len=5): MATSG"));
        let seq_prev = rep.metadata["chain_sequences_preview"].as_array().unwrap();
        assert_eq!(seq_prev.len(), 1);
        assert_eq!(seq_prev[0]["sequence_prefix"].as_str(), Some("MATSG"));
    }
}
