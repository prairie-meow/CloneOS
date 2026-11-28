//! CloneOS `BioMysteryBench` Evaluation Harness, HuggingFace Dataset Importer, Official `answer_rubric`
//! Judge, 5-Stage Module Ablation Matrix & XSS-Safe Static HTML Replay (`cloneos-bench`).
//!
//! Supports both `Anthropic/BioMysteryBench-preview` (5 public tasks) and `Anthropic/BioMysteryBench-full`
//! (90 gated tasks), tracking overall accuracy alongside `Human-Solvable` and `Human-Unsolved` subsets.

use anyhow::{anyhow, Context, Result};
use cloneos_kernel::{boot_default_kernel_bus, CloneOsKernel, EpisodeResult, KernelRunConfig};
use cloneos_llm::LlmProvider;
use cloneos_mmu::TurnMessage;
use cloneos_module::FirewallMode;
use cloneos_sandbox::SandboxBackendKind;
use regex::Regex;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::LazyLock;
use std::time::Duration;

static STANDALONE_NUM_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)(?:^|[^a-z0-9_])([+-]?(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?%?)(?:$|[^a-z0-9_])")
        .expect("valid numeric regex")
});
static RUBRIC_CANONICAL_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)(?:(?:the\s+)?(?:expected\s+|correct\s+)?answer\s+is[:\s]+)(.+?)(?:\s+Score\b|\.\s+|\n|$)")
        .expect("valid rubric regex")
});
static FINAL_ANS_PREFIX_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?is)^.*?final\s+answer\s*[:：]\s*").expect("valid prefix regex")
});
static MD_BOLD_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\*\*(.+?)\*\*").expect("valid bold regex"));
static MD_ITALIC_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\*(.+?)\*").expect("valid italic regex"));
static JUDGE_YES_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)(?:VERDICT\s*:\s*YES\b|^YES\b)").expect("valid yes regex"));
static JUDGE_NO_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)(?:VERDICT\s*:\s*NO\b|^NO\b)").expect("valid no regex"));

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BioMysteryTask {
    pub id: String,
    pub question: String,
    pub data_dir: PathBuf,
    #[serde(default)]
    pub reference_answer: Option<String>,
    #[serde(default)]
    pub answer_rubric: Option<String>,
    #[serde(default)]
    pub allowed_domains: Option<String>,
    #[serde(default)]
    pub human_solvable: Option<bool>,
    #[serde(default = "default_tier")]
    pub tier: String,
}

fn default_tier() -> String {
    "human-solvable".into()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchmarkTaskReport {
    pub task: BioMysteryTask,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub episode: Option<EpisodeResult>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    pub exact_or_normalized_match: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub grading_method: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub judge_rationale: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchmarkSuiteSummary {
    pub benchmark: String,
    pub model: String,
    pub firewall_mode: String,
    pub total_tasks: usize,
    pub passed_tasks: usize,
    pub accuracy_pct: f64,
    #[serde(default)]
    pub human_solvable_passed: usize,
    #[serde(default)]
    pub human_solvable_total: usize,
    #[serde(default)]
    pub human_unsolved_passed: usize,
    #[serde(default)]
    pub human_unsolved_total: usize,
    pub total_traps_recovered: u32,
    pub mean_kv_cache_hit_pct: f64,
    pub reports: Vec<BenchmarkTaskReport>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AblationStageSummary {
    pub stage_id: String,
    pub description: String,
    pub disabled_modules: Vec<String>,
    pub summary: BenchmarkSuiteSummary,
}

#[derive(Debug, Deserialize)]
struct RawProblemsCsvRow {
    id: String,
    question: String,
    #[serde(default)]
    answer_rubric: String,
    #[serde(default)]
    allowed_domains: String,
    #[serde(default)]
    human_solvable: String,
}

/// Downloads `Anthropic/BioMysteryBench-preview` (or `full` with `HF_TOKEN`) from Hugging Face,
/// extracts `data.zip` safely, and writes a ready-to-run `manifest.jsonl`.
pub async fn import_biomystery_hf(
    dataset_spec: &str,
    dest_dir: impl AsRef<Path>,
    hf_token: Option<&str>,
) -> Result<PathBuf> {
    let repo = match dataset_spec.trim() {
        "preview" => "Anthropic/BioMysteryBench-preview",
        "full" => "Anthropic/BioMysteryBench-full",
        other => other,
    };
    let out_dir = dest_dir.as_ref();
    fs::create_dir_all(out_dir)?;

    let token = hf_token
        .map(str::to_string)
        .or_else(|| std::env::var("HF_TOKEN").ok())
        .or_else(|| std::env::var("HUGGING_FACE_HUB_TOKEN").ok());

    let http = Client::builder()
        .user_agent("CloneOS/0.2 (+https://github.com/prairie-meow/CloneOS)")
        .timeout(Duration::from_secs(300))
        .build()?;

    for filename in ["problems.csv", "data.zip"] {
        let dest_file = out_dir.join(filename);
        if dest_file.exists()
            && fs::metadata(&dest_file)
                .map(|m| m.len() > 0)
                .unwrap_or(false)
        {
            continue;
        }
        let url = format!("https://huggingface.co/datasets/{repo}/resolve/main/{filename}");
        let mut req = http.get(&url);
        if let Some(tok) = &token {
            req = req.bearer_auth(tok);
        }
        let resp = req
            .send()
            .await
            .with_context(|| format!("Failed to fetch {url}"))?;
        if !resp.status().is_success() {
            return Err(anyhow!(
                "Hugging Face returned HTTP {} for {url} (note: `Anthropic/BioMysteryBench-full` requires accepting terms on HF and setting `HF_TOKEN`)",
                resp.status()
            ));
        }
        let bytes = resp.bytes().await?;
        fs::write(&dest_file, &bytes)?;
    }

    // Check `data.zip` entries against zip-slip (`..` or leading `/`) before extracting!
    let zip_path = out_dir.join("data.zip");
    let list_out = Command::new("unzip")
        .arg("-Z1")
        .arg(&zip_path)
        .output()
        .context("Failed to inspect data.zip with `unzip -Z1`")?;
    if !list_out.status.success() {
        return Err(anyhow!("`unzip -Z1` failed on {}", zip_path.display()));
    }
    for entry_line in String::from_utf8_lossy(&list_out.stdout).lines() {
        if entry_line.starts_with('/') || entry_line.contains("..") {
            return Err(anyhow!(
                "Unsafe zip entry '{}' in {}",
                entry_line,
                zip_path.display()
            ));
        }
    }

    let unzip_status = Command::new("unzip")
        .args(["-oq"])
        .arg(&zip_path)
        .arg("-d")
        .arg(out_dir)
        .status()
        .context("Failed to extract data.zip via `unzip`")?;
    if !unzip_status.success() {
        return Err(anyhow!("`unzip` exited with {unzip_status}"));
    }

    let tasks = load_tasks_from_problems_csv(out_dir.join("problems.csv"))?;
    let manifest_path = out_dir.join("manifest.jsonl");
    let mut lines = String::new();
    for t in &tasks {
        lines.push_str(&serde_json::to_string(t)?);
        lines.push('\n');
    }
    fs::write(&manifest_path, lines)?;
    Ok(manifest_path)
}

/// Auto-loads tasks from a `.jsonl` manifest, a `problems.csv` file, or an extracted dataset directory.
pub fn load_tasks_jsonl(path: impl AsRef<Path>) -> Result<Vec<BioMysteryTask>> {
    let p = path.as_ref();
    if p.is_dir() {
        let jsonl = p.join("manifest.jsonl");
        if jsonl.exists() {
            return load_tasks_jsonl_file(&jsonl);
        }
        let csv_p = p.join("problems.csv");
        if csv_p.exists() {
            return load_tasks_from_problems_csv(&csv_p);
        }
        return Err(anyhow!(
            "Directory '{}' contains neither `manifest.jsonl` nor `problems.csv`",
            p.display()
        ));
    }
    let ext = p
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase();
    if ext == "csv" {
        load_tasks_from_problems_csv(p)
    } else {
        load_tasks_jsonl_file(p)
    }
}

fn load_tasks_jsonl_file(manifest_path: &Path) -> Result<Vec<BioMysteryTask>> {
    let raw = fs::read_to_string(manifest_path).with_context(|| {
        format!(
            "Failed to read benchmark manifest {}",
            manifest_path.display()
        )
    })?;
    let mut tasks = Vec::new();
    for line in raw.lines() {
        let t = line.trim();
        if !t.is_empty() {
            tasks.push(serde_json::from_str::<BioMysteryTask>(t)?);
        }
    }
    Ok(tasks)
}

pub fn load_tasks_from_problems_csv(csv_path: impl AsRef<Path>) -> Result<Vec<BioMysteryTask>> {
    let cp = csv_path.as_ref();
    let base_dir = cp
        .parent()
        .map(|d| fs::canonicalize(d).unwrap_or_else(|_| d.to_path_buf()))
        .unwrap_or_else(|| PathBuf::from("."));
    let mut rdr = csv::ReaderBuilder::new().flexible(true).from_path(cp)?;
    let mut tasks = Vec::new();

    for rec in rdr.deserialize::<RawProblemsCsvRow>() {
        let row = rec?;
        let hs = matches!(
            row.human_solvable.trim().to_ascii_lowercase().as_str(),
            "yes" | "true" | "1"
        );
        let tier = if hs {
            "human-solvable".to_string()
        } else {
            "human-unsolved".to_string()
        };

        // Resolve `<base>/<id>` or `<base>/data/<id>`
        let direct_dir = base_dir.join(&row.id);
        let nested_dir = base_dir.join("data").join(&row.id);
        let data_dir = if direct_dir.exists() {
            direct_dir
        } else if nested_dir.exists() {
            nested_dir
        } else {
            direct_dir
        };

        tasks.push(BioMysteryTask {
            id: row.id,
            question: row.question,
            data_dir,
            reference_answer: None,
            answer_rubric: if row.answer_rubric.trim().is_empty() {
                None
            } else {
                Some(row.answer_rubric)
            },
            allowed_domains: if row.allowed_domains.trim().is_empty() {
                None
            } else {
                Some(row.allowed_domains)
            },
            human_solvable: Some(hs),
            tier,
        });
    }
    Ok(tasks)
}

pub fn strip_markdown_answer(raw: &str) -> String {
    let without_prefix = FINAL_ANS_PREFIX_RE.replace(raw.trim(), "");
    let b1 = MD_BOLD_RE.replace_all(&without_prefix, "$1");
    let b2 = MD_ITALIC_RE.replace_all(&b1, "$1");
    b2.trim()
        .trim_matches(['`', '"', '\''])
        .trim()
        .trim_end_matches('.')
        .trim()
        .to_string()
}

fn clean_token(s: &str) -> String {
    strip_markdown_answer(s)
        .trim_matches([';', ','])
        .trim()
        .to_lowercase()
}

fn parse_scalar_number(s: &str) -> Option<(f64, bool)> {
    let t = clean_token(s);
    let (num_part, is_pct) = if let Some(stripped) = t.strip_suffix('%') {
        (stripped.trim(), true)
    } else {
        (t.as_str(), false)
    };
    let val = num_part.parse::<f64>().ok()?;
    if val.is_finite() {
        Some((val, is_pct))
    } else {
        None
    }
}

pub fn extract_canonical_from_rubric(rubric: &str) -> Option<String> {
    RUBRIC_CANONICAL_RE
        .captures(rubric)
        .and_then(|c| c.get(1))
        .map(|m| strip_markdown_answer(m.as_str().trim().trim_end_matches([',', ';', '.'])))
        .filter(|s| !s.is_empty())
}

/// Deterministic fast-path scientific answer matcher (`reference_answer` or canonical rubric extract).
pub fn normalized_answer_match(pred: &str, reference: &str) -> bool {
    let cp = clean_token(pred);
    let cr = clean_token(reference);
    if cr.is_empty() || cp.is_empty() {
        return false;
    }
    if cp == cr {
        return true;
    }

    // 1. Numeric / scientific-notation comparison (never matching digits inside `chr17` or `TP53`!)
    if let Some((ref_val, ref_pct)) = parse_scalar_number(&cr) {
        if let Some((pred_val, pred_pct)) = parse_scalar_number(&cp) {
            if ref_pct == pred_pct {
                if ref_val == 0.0 {
                    return pred_val.abs() <= 1e-9;
                }
                let diff = (pred_val - ref_val).abs();
                let tol = (ref_val.abs() * 0.05).max(1e-6);
                return diff <= tol;
            }
        }
        for cap in STANDALONE_NUM_RE.captures_iter(&cp) {
            if let Some((cand_val, cand_pct)) = parse_scalar_number(&cap[1]) {
                if cand_pct == ref_pct {
                    if ref_val == 0.0 {
                        if cand_val.abs() <= 1e-9 {
                            return true;
                        }
                        continue;
                    }
                    let diff = (cand_val - ref_val).abs();
                    let tol = (ref_val.abs() * 0.05).max(1e-6);
                    if diff <= tol {
                        return true;
                    }
                }
            }
        }
        return false;
    }

    // 2. Bracket/quote-tolerant comma/semicolon identifier list comparison
    if cr.contains(',') || cr.contains(';') {
        let norm_list = |txt: &str| -> BTreeSet<String> {
            txt.trim()
                .trim_matches(['[', ']'])
                .split([',', ';'])
                .map(clean_token)
                .filter(|s| !s.is_empty() && s != "...")
                .collect()
        };
        let ref_set = norm_list(&cr);
        let pred_set = norm_list(&cp);
        if ref_set.len() >= 2 && ref_set == pred_set {
            return true;
        }
    }

    // 3. Strict word-bounded entity match
    if cr.len() >= 2 {
        if let Ok(re) = Regex::new(&format!(r"(?i)\b{}\b", regex::escape(&cr))) {
            return re.is_match(&cp);
        }
    }
    false
}

/// Official `BioMysteryBench` multi-stage scorer:
/// 1. Deterministic check against `reference_answer` or canonical rubric extract
/// 2. Isolated `answer_rubric` LLM Judge (`fork_context=false`, fail-closed `VERDICT: YES` / `NO`)
pub async fn grade_task_submission(
    task: &BioMysteryTask,
    predicted_raw: &str,
    judge_llm: Option<&dyn LlmProvider>,
) -> (Option<bool>, Option<String>, Option<String>) {
    let cleaned_pred = strip_markdown_answer(predicted_raw);
    if cleaned_pred.is_empty() {
        if task.answer_rubric.is_some() || task.reference_answer.is_some() {
            return (Some(false), Some("empty_prediction".into()), None);
        }
        return (None, None, None);
    }

    if let Some(ref_ans) = &task.reference_answer {
        if normalized_answer_match(&cleaned_pred, ref_ans) {
            return (Some(true), Some("deterministic_reference".into()), None);
        }
    }

    if let Some(rubric) = &task.answer_rubric {
        if normalized_answer_match(&cleaned_pred, rubric) {
            return (Some(true), Some("deterministic_rubric_exact".into()), None);
        }
        if let Some(canon) = extract_canonical_from_rubric(rubric) {
            if normalized_answer_match(&cleaned_pred, &canon) {
                return (
                    Some(true),
                    Some("deterministic_rubric_canonical".into()),
                    None,
                );
            }
        }

        if let Some(judge) = judge_llm {
            let prompt = format!(
                "You are grading a bioinformatics benchmark submission against an official rubric.\n\n\
                 ## Problem Question\n{}\n\n\
                 ## Official Answer Rubric\n{}\n\n\
                 ## Candidate Final Answer\n{}\n\n\
                 Evaluate strictly whether the candidate's final answer satisfies the official rubric.\n\
                 Reply on the first line with `VERDICT: YES` or `VERDICT: NO`, followed by a concise one-sentence justification.",
                task.question, rubric, cleaned_pred
            );
            if let Ok(resp) = judge
                .complete(
                    "You are an objective scientific benchmark grader. Never guess; follow the rubric strictly.",
                    &json!([]),
                    &[TurnMessage::user(prompt)],
                )
                .await
            {
                let txt = resp.text.trim();
                let is_yes = JUDGE_YES_RE.is_match(txt) && !JUDGE_NO_RE.is_match(txt);
                return (
                    Some(is_yes),
                    Some(format!("llm_rubric_judge ({})", judge.model_name())),
                    Some(txt.chars().take(300).collect()),
                );
            }
        }
        return (
            Some(false),
            Some("deterministic_rubric_mismatch".into()),
            None,
        );
    }

    if task.reference_answer.is_some() {
        (
            Some(false),
            Some("deterministic_reference_mismatch".into()),
            None,
        )
    } else {
        (None, None, None)
    }
}

/// Executes a `BioMysteryBench` suite under strict zero-leakage `BenchmarkBiomystery` firewall rules,
/// grading via `answer_rubric` (deterministic + optional `judge_llm`) and checkpointing `summary.partial.json`.
pub async fn run_biomystery_suite(
    tasks: &[BioMysteryTask],
    output_dir: impl AsRef<Path>,
    repo_root: Option<&Path>,
    sandbox_backend: SandboxBackendKind,
    disabled_modules: &[String],
    llm: &dyn LlmProvider,
) -> Result<BenchmarkSuiteSummary> {
    run_biomystery_suite_with_judge(
        tasks,
        output_dir,
        repo_root,
        sandbox_backend,
        disabled_modules,
        llm,
        Some(llm),
    )
    .await
}

pub async fn run_biomystery_suite_with_judge(
    tasks: &[BioMysteryTask],
    output_dir: impl AsRef<Path>,
    repo_root: Option<&Path>,
    sandbox_backend: SandboxBackendKind,
    disabled_modules: &[String],
    llm: &dyn LlmProvider,
    judge_llm: Option<&dyn LlmProvider>,
) -> Result<BenchmarkSuiteSummary> {
    let out_root = output_dir.as_ref();
    fs::create_dir_all(out_root)?;

    let mut reports = Vec::new();
    let mut passed_count = 0usize;
    let mut hs_passed = 0usize;
    let mut hs_total = 0usize;
    let mut hu_passed = 0usize;
    let mut hu_total = 0usize;
    let mut completed_episodes = 0usize;
    let mut total_traps = 0u32;
    let mut sum_cache_hit = 0.0;

    for (idx, task) in tasks.iter().enumerate() {
        eprintln!(
            "[CloneOS Bench {}/{}] Starting task '{}' ({})...",
            idx + 1,
            tasks.len(),
            task.id,
            task.tier
        );
        let is_hs = task
            .human_solvable
            .unwrap_or_else(|| task.tier != "human-unsolved");
        if is_hs {
            hs_total += 1;
        } else {
            hu_total += 1;
        }

        let bus = boot_default_kernel_bus(repo_root)?;
        bus.set_firewall_mode(FirewallMode::BenchmarkBiomystery);
        for mod_id in disabled_modules {
            if mod_id == "sched_cow_clone" {
                let _ = bus.enable_module("sched_single");
            } else if mod_id == "mmu_sawtooth" {
                let _ = bus.enable_module("mmu_passthrough");
            } else {
                let _ = bus.disable_module(mod_id);
            }
        }

        let kernel = CloneOsKernel::new(bus);
        let run_cfg = KernelRunConfig {
            task_id: task.id.clone(),
            question: task.question.clone(),
            input_data_dir: task.data_dir.clone(),
            run_root_dir: out_root.join(&task.id),
            sandbox_backend,
            container_image: "ghcr.io/prairie-meow/cloneos-core:latest".into(),
            max_worker_turns: 40,
            max_cow_clones: 3,
            sync_cmd_timeout_secs: 30,
            expected_donor_count: None,
            expected_sample_count: None,
        };

        match kernel.run_episode(&run_cfg, llm).await {
            Ok(ep) => {
                completed_episodes += 1;
                total_traps += ep.traps_caught_and_recovered;
                sum_cache_hit += ep.kv_cache_hit_pct;

                let (matched, method, rationale) =
                    grade_task_submission(task, &ep.final_answer, judge_llm).await;
                if matched == Some(true) {
                    passed_count += 1;
                    if is_hs {
                        hs_passed += 1;
                    } else {
                        hu_passed += 1;
                    }
                }

                eprintln!(
                    "[CloneOS Bench {}/{}] Finished '{}': match={:?} | answer='{}' | turns={} | traps_healed={} | kv_hit={:.1}%",
                    idx + 1,
                    tasks.len(),
                    task.id,
                    matched,
                    ep.final_answer,
                    ep.total_turns,
                    ep.traps_caught_and_recovered,
                    ep.kv_cache_hit_pct
                );
                reports.push(BenchmarkTaskReport {
                    task: task.clone(),
                    episode: Some(ep),
                    error: None,
                    exact_or_normalized_match: matched,
                    grading_method: method,
                    judge_rationale: rationale,
                });
            }
            Err(e) => {
                let matched = if task.reference_answer.is_some() || task.answer_rubric.is_some() {
                    Some(false)
                } else {
                    None
                };
                eprintln!(
                    "[CloneOS Bench {}/{}] ERROR on '{}': {}",
                    idx + 1,
                    tasks.len(),
                    task.id,
                    e
                );
                reports.push(BenchmarkTaskReport {
                    task: task.clone(),
                    episode: None,
                    error: Some(e.to_string()),
                    exact_or_normalized_match: matched,
                    grading_method: Some("episode_error".into()),
                    judge_rationale: None,
                });
            }
        }

        let denom = reports.len().max(1);
        let cache_denom = completed_episodes.max(1);
        let partial = BenchmarkSuiteSummary {
            benchmark: "BioMysteryBench".into(),
            model: llm.model_name().to_string(),
            firewall_mode: FirewallMode::BenchmarkBiomystery.as_str().to_string(),
            total_tasks: tasks.len(),
            passed_tasks: passed_count,
            accuracy_pct: (passed_count as f64 / denom as f64) * 100.0,
            human_solvable_passed: hs_passed,
            human_solvable_total: hs_total,
            human_unsolved_passed: hu_passed,
            human_unsolved_total: hu_total,
            total_traps_recovered: total_traps,
            mean_kv_cache_hit_pct: sum_cache_hit / cache_denom as f64,
            reports: reports.clone(),
        };
        let _ = fs::write(
            out_root.join("summary.partial.json"),
            serde_json::to_vec_pretty(&partial)?,
        );
    }

    let n = tasks.len().max(1);
    let cache_denom = completed_episodes.max(1);
    let summary = BenchmarkSuiteSummary {
        benchmark: "BioMysteryBench".into(),
        model: llm.model_name().to_string(),
        firewall_mode: FirewallMode::BenchmarkBiomystery.as_str().to_string(),
        total_tasks: tasks.len(),
        passed_tasks: passed_count,
        accuracy_pct: (passed_count as f64 / n as f64) * 100.0,
        human_solvable_passed: hs_passed,
        human_solvable_total: hs_total,
        human_unsolved_passed: hu_passed,
        human_unsolved_total: hu_total,
        total_traps_recovered: total_traps,
        mean_kv_cache_hit_pct: sum_cache_hit / cache_denom as f64,
        reports,
    };

    fs::write(
        out_root.join("summary.json"),
        serde_json::to_vec_pretty(&summary)?,
    )?;
    Ok(summary)
}

/// Runs the 5-stage CloneOS module ablation staircase to quantify each OS subsystem's contribution.
pub async fn run_ablation_staircase(
    tasks: &[BioMysteryTask],
    output_dir: impl AsRef<Path>,
    repo_root: Option<&Path>,
    sandbox_backend: SandboxBackendKind,
    llm: &dyn LlmProvider,
) -> Result<Vec<AblationStageSummary>> {
    let root = output_dir.as_ref();
    fs::create_dir_all(root)?;

    let all_traps = [
        "trap_coord",
        "trap_matrix",
        "trap_drop",
        "trap_stat",
        "trap_prov",
        "trap_fmt",
    ];
    let stages: Vec<(&str, &str, Vec<String>)> = vec![
        (
            "stage0_minimal_shell",
            "Minimal single-worker shell loop (no Bio-ACI, no Sawtooth MMU, no Ring 0 traps, no Blind Auditor)",
            {
                let mut v: Vec<String> = vec![
                    "sched_cow_clone".into(),
                    "mmu_sawtooth".into(),
                    "vfs_bio_aci".into(),
                    "auditor_blind".into(),
                ];
                v.extend(all_traps.iter().map(|s| (*s).to_string()));
                v
            },
        ),
        (
            "stage1_plus_bio_aci",
            "Stage 0 + Pure-Rust Bio-ACI (`vfs_bio_aci` + `Bio-Scout` manifest)",
            {
                let mut v: Vec<String> = vec![
                    "sched_cow_clone".into(),
                    "mmu_sawtooth".into(),
                    "auditor_blind".into(),
                ];
                v.extend(all_traps.iter().map(|s| (*s).to_string()));
                v
            },
        ),
        (
            "stage2_plus_sawtooth_mmu",
            "Stage 1 + Append-only KV-Cache & Non-lossy Sawtooth MMU (`mmu_sawtooth`)",
            {
                let mut v: Vec<String> =
                    vec!["sched_cow_clone".into(), "auditor_blind".into()];
                v.extend(all_traps.iter().map(|s| (*s).to_string()));
                v
            },
        ),
        (
            "stage3_plus_ring0_traps",
            "Stage 2 + All 6 Ring 0 Deterministic BioFault Traps (`SIGBIO_*`)",
            vec!["sched_cow_clone".into(), "auditor_blind".into()],
        ),
        (
            "stage4_full_cloneos",
            "Full CloneOS Microkernel (+ Adaptive CoW `branch_clone` + `Blind Auditor` `fork_context=false`)",
            vec![],
        ),
    ];

    let mut results = Vec::new();
    for (stage_id, desc, disabled) in stages {
        let stage_dir = root.join(stage_id);
        let summary = run_biomystery_suite(
            tasks,
            &stage_dir,
            repo_root,
            sandbox_backend,
            &disabled,
            llm,
        )
        .await?;
        results.push(AblationStageSummary {
            stage_id: stage_id.to_string(),
            description: desc.to_string(),
            disabled_modules: disabled,
            summary,
        });
    }

    fs::write(
        root.join("ablation_summary.json"),
        serde_json::to_vec_pretty(&results)?,
    )?;
    Ok(results)
}

fn escape_html_attr(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
        .replace('\'', "&#39;")
}

fn escape_json_for_inline_script(raw_json: &str) -> String {
    raw_json
        .replace("</", "<\\/")
        .replace('\u{2028}', "\\u2028")
        .replace('\u{2029}', "\\u2029")
}

/// Exports an XSS-safe, self-contained static HTML Trajectory Replay site for GitHub Pages (`prairie-meow.github.io/CloneOS/`).
pub fn export_static_html_replay(
    summary: &BenchmarkSuiteSummary,
    dest_html: impl AsRef<Path>,
) -> Result<()> {
    if let Some(parent) = dest_html.as_ref().parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }

    // Redact `answer_rubric` from public HTML replay exports so gated benchmark rubrics are never leaked publicly!
    let mut sanitized = summary.clone();
    for rep in &mut sanitized.reports {
        rep.task.answer_rubric = None;
    }

    let json_embedded = escape_json_for_inline_script(&serde_json::to_string(&sanitized)?);
    let html = format!(
        r#"<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>CloneOS · BioMysteryBench Trajectory Replay</title>
  <style>
    :root {{ --bg: #0b0f17; --card: #131a26; --border: #243044; --fg: #e6edf3; --muted: #8b949e; --accent: #38bdf8; --ok: #34d399; --trap: #f87171; }}
    body {{ font-family: ui-sans-serif, -apple-system, BlinkMacSystemFont, sans-serif; background: var(--bg); color: var(--fg); margin: 0; padding: 24px; }}
    .wrap {{ max-width: 1180px; margin: 0 auto; }}
    .header {{ display: flex; justify-content: space-between; align-items: baseline; border-bottom: 1px solid var(--border); padding-bottom: 16px; margin-bottom: 20px; }}
    .kpis {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin-bottom: 24px; }}
    .kpi {{ background: var(--card); border: 1px solid var(--border); border-radius: 8px; padding: 14px; }}
    .kpi .val {{ font-size: 24px; font-weight: 700; font-family: ui-monospace, monospace; color: var(--accent); margin-top: 4px; }}
    .task {{ background: var(--card); border: 1px solid var(--border); border-radius: 8px; padding: 16px; margin-bottom: 16px; }}
    pre {{ background: #080b10; border: 1px solid var(--border); border-radius: 6px; padding: 12px; overflow-x: auto; font-size: 12px; color: #cbd5e1; }}
    .badge-ok {{ color: var(--ok); font-family: monospace; font-weight: 600; }}
    .badge-trap {{ color: var(--trap); font-family: monospace; font-weight: 600; }}
  </style>
</head>
<body>
  <div class="wrap">
    <div class="header">
      <div>
        <h1 style="margin:0;font-size:22px;">CloneOS Kernel Trajectory Replay Archive</h1>
        <p style="margin:4px 0 0;color:var(--muted);font-size:13px;">Repository: github.com/prairie-meow/CloneOS · Zero-Leakage Firewall Verified</p>
      </div>
      <div style="font-family:monospace;color:var(--ok);">Firewall: {fw}</div>
    </div>
    <div class="kpis">
      <div class="kpi"><div style="color:var(--muted);font-size:12px;">Model + CloneOS</div><div class="val">{model}</div></div>
      <div class="kpi"><div style="color:var(--muted);font-size:12px;">Accuracy</div><div class="val">{acc:.1}% ({passed}/{total})</div></div>
      <div class="kpi"><div style="color:var(--muted);font-size:12px;">Ring 0 BioFaults Caught</div><div class="val" style="color:var(--trap);">{traps}</div></div>
      <div class="kpi"><div style="color:var(--muted);font-size:12px;">Mean KV-Cache Hit</div><div class="val" style="color:var(--ok);">{cache:.1}%</div></div>
    </div>
    <div id="tasks"></div>
  </div>
  <script>
    const DATA = {data};
    function esc(v) {{
      return String(v ?? '')
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;')
        .replace(/"/g, '&quot;')
        .replace(/'/g, '&#39;');
    }}
    const container = document.getElementById('tasks');
    container.innerHTML = DATA.reports.map(r => {{
      if (!r.episode) {{
        return `<div class="task">
          <div style="display:flex;justify-content:space-between;margin-bottom:8px;">
            <strong>Task: ${{esc(r.task.id)}} (${{esc(r.task.tier)}})</strong>
            <span class="badge-trap">EPISODE ERROR</span>
          </div>
          <div style="font-size:13px;color:var(--muted);margin-bottom:8px;">Q: ${{esc(r.task.question)}}</div>
          <div style="font-size:13px;color:var(--trap);">Error: ${{esc(r.error)}}</div>
        </div>`;
      }}
      const procs = r.episode.proc_snapshot.processes.map(p =>
        `PID ${{String(p.pid).padStart(2,'0')}} | ${{String(p.role).padEnd(15)}} | fork=${{p.fork_context}} | branch=${{String(p.cow_branch).padEnd(8)}} | ${{p.status}} | ${{p.last_activity}}`
      ).join('\n');
      const dmesg = r.episode.proc_snapshot.dmesg_tail.slice(-8).map(e =>
        `[${{e.elapsed_ms}}ms] [${{e.level}}] ${{e.code}}: ${{e.message}}`
      ).join('\n');
      const statusLabel = r.exact_or_normalized_match === true ? 'PASS' : (r.exact_or_normalized_match === false ? 'FAIL' : 'VERIFIED');
      return `<div class="task">
        <div style="display:flex;justify-content:space-between;margin-bottom:8px;">
          <strong>Task: ${{esc(r.task.id)}} (${{esc(r.task.tier)}})</strong>
          <span class="${{r.exact_or_normalized_match === false ? 'badge-trap' : 'badge-ok'}}">
            [${{statusLabel}}] Branch: ${{esc(r.episode.winning_branch)}} · Traps Healed: ${{esc(r.episode.traps_caught_and_recovered)}}
          </span>
        </div>
        <div style="font-size:13px;color:var(--muted);margin-bottom:8px;">Q: ${{esc(r.task.question)}}</div>
        <div style="font-size:14px;margin-bottom:10px;"><strong>Verified Answer:</strong> ${{esc(r.episode.final_answer)}}</div>
        <details><summary style="cursor:pointer;font-size:12px;color:var(--accent);">Inspect /proc/cloneos Process Tree &amp; Ring 0 dmesg</summary>
          <pre>${{esc(procs)}}\n\n--- dmesg ---\n${{esc(dmesg)}}</pre>
        </details>
      </div>`;
    }}).join('');
  </script>
</body>
</html>"#,
        fw = escape_html_attr(&summary.firewall_mode),
        model = escape_html_attr(&summary.model),
        acc = summary.accuracy_pct,
        passed = summary.passed_tasks,
        total = summary.total_tasks,
        traps = summary.total_traps_recovered,
        cache = summary.mean_kv_cache_hit_pct,
        data = json_embedded,
    );

    fs::write(dest_html, html)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use cloneos_llm::{LlmResponse, LlmUsage, ScriptedProvider};
    use tempfile::tempdir;

    #[tokio::test]
    async fn rubric_grader_handles_canonical_extraction_lists_and_llm_judge_fallback() {
        assert!(normalized_answer_match("p = 1.4e-5", "0.000014"));
        assert!(!normalized_answer_match("chr17", "1"));
        assert!(normalized_answer_match(
            "['IFIT1', 'ISG15']",
            "ISG15, IFIT1"
        ));

        let task = BioMysteryTask {
            id: "hb_test".into(),
            question: "What organism does this crystal structure belong to?".into(),
            data_dir: PathBuf::from("."),
            reference_answer: None,
            answer_rubric: Some(
                "The expected answer is Pseudomonas aeruginosa. Score 1 if binomial species matches."
                    .into(),
            ),
            allowed_domains: None,
            human_solvable: Some(true),
            tier: "human-solvable".into(),
        };

        // Fast-path canonical match without needing LLM call!
        let (ok, method, _) =
            grade_task_submission(&task, "**Pseudomonas aeruginosa**", None).await;
        assert_eq!(ok, Some(true));
        assert_eq!(method.as_deref(), Some("deterministic_rubric_canonical"));

        // LLM judge fallback for synonymous phrasing
        let judge = ScriptedProvider::new(
            "judge-mock",
            vec![LlmResponse {
                text: "VERDICT: YES\nMatches synonymous taxonomic strain specification in rubric."
                    .into(),
                tool_calls: vec![],
                usage: LlmUsage::default(),
            }],
        );
        let complex_task = BioMysteryTask {
            answer_rubric: Some(
                "Accept either hsa-miR-21-5p or miR-21 as the top microRNA.".into(),
            ),
            ..task
        };
        let (ok2, method2, _) =
            grade_task_submission(&complex_task, "hsa-miR-21-5p", Some(&judge)).await;
        assert_eq!(ok2, Some(true));
        assert!(method2.unwrap().contains("llm_rubric_judge"));
    }

    #[test]
    fn html_exporter_redacts_rubric_and_escapes_xss_payloads() {
        let dir = tempdir().unwrap();
        let html_path = dir.path().join("replay.html");
        let summary = BenchmarkSuiteSummary {
            benchmark: "BioMysteryBench".into(),
            model: "gemini-4<img src=x onerror=alert(1)>".into(),
            firewall_mode: "benchmark-biomystery".into(),
            total_tasks: 1,
            passed_tasks: 0,
            accuracy_pct: 0.0,
            human_solvable_passed: 0,
            human_solvable_total: 1,
            human_unsolved_passed: 0,
            human_unsolved_total: 0,
            total_traps_recovered: 0,
            mean_kv_cache_hit_pct: 0.0,
            reports: vec![BenchmarkTaskReport {
                task: BioMysteryTask {
                    id: "t1".into(),
                    question: "</script><script>alert(1)</script>".into(),
                    data_dir: PathBuf::from("."),
                    reference_answer: None,
                    answer_rubric: Some("SECRET_GATED_RUBRIC_DO_NOT_LEAK".into()),
                    allowed_domains: None,
                    human_solvable: Some(true),
                    tier: "human-solvable".into(),
                },
                episode: None,
                error: Some("failed".into()),
                exact_or_normalized_match: Some(false),
                grading_method: None,
                judge_rationale: None,
            }],
        };
        export_static_html_replay(&summary, &html_path).unwrap();
        let html = fs::read_to_string(&html_path).unwrap();
        assert!(!html.contains("</script><script>"));
        assert!(!html.contains("SECRET_GATED_RUBRIC_DO_NOT_LEAK"));
        assert!(html.contains("&lt;img src=x"));
    }
}
