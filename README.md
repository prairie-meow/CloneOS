# CloneOS (`cloneos`)

> **Pure-Rust Microkernel Operating System for Biological AI Agents** (`v0.1.0-preview`)  
> `clone(2)` Copy-on-Write Hypothesis Cloning · `Bio-ACI` Out-of-Core VFS · `Ring 0` `SIGBIO_*` Kernel Traps · Observable `/proc/cloneos`

[![Repository](https://img.shields.io/badge/github-prairie--meow%2FCloneOS-blue)](https://github.com/prairie-meow/CloneOS)
[![Interactive Replay](https://img.shields.io/badge/replay-GitHub%20Pages-indigo)](https://prairie-meow.github.io/CloneOS/)
[![License](https://img.shields.io/badge/license-Apache--2.0%20OR%20MIT-green)](#license)

In software engineering, broken code fails to compile or exits non-zero. In **computational biology**, broken scripts routinely exit `0` while committing silent scientific errors: `0-based` BED vs `1-based` GTF/VCF shifts, feeding `log1p`-normalized floats into `DESeq2`, single-cell pseudoreplication ($N$ cells instead of $N$ donors), unadjusted raw $p$-values, or `1-Mar` gene symbol corruption.

**`CloneOS`** wraps frontier LLMs (**OpenAI `gpt-5.4-mini`**, **Anthropic `claude-sonnet-4-5`**, **Google `gemini-2.5-pro`**, or OpenRouter `vendor/model` slugs) inside a **Pure-Rust UNIX-style Microkernel** where subsystems are **hot-swappable (`lsmod` / `mod enable` / `mod disable` / `mod attach`)**, execution branches use **Copy-on-Write (`_seed` → `clone_N`)**, and telemetry is exposed atomically via `/proc/cloneos/*` and `cloneos top`.

---

## Core Architecture

| OS Subsystem | Crate | Role |
| :--- | :--- | :--- |
| **Module Bus & `/proc`** | `cloneos-module` | Hot-swappable `KernelModule` registry (`lsmod`, `mod enable/disable/attach`), JSON-over-stdio external Python/MCP trap plugins, atomic `/proc/cloneos/*` snapshots + `dmesg.jsonl` event ring |
| **Process Scheduler** | `cloneos-kernel` | `PID 1` Orchestrator → `PID 2 Bio-Scout` (`DataManifest`) → Adaptive CoW `branch_clone` Workers → `Ring-1 Blind Auditor` (`fork_context=false`, fail-closed) + VFS BED-to-UCSC exact summit expansion |
| **Virtual Memory (MMU)** | `cloneos-mmu` | Immutable `Index 0` prefix (`prefix_sha256` + OpenAI `prompt_cache_key`), Head(50L)+Tail(150L) stdout swap (`<= 12 KiB`), `> 4 KiB` API artifact offload, non-lossy `KernelStateLedger` Sawtooth compaction |
| **Bio-VFS (`Bio-ACI`)** | `cloneos-guest` | Zero-C-dependency out-of-core Rust inspector/slicer (`BAM`, `VCF`, `FASTQ`, `FASTA`, `BED`, `GTF`, `h5ad`, `MTX`, `CSV/TSV`, `PDB/mmCIF` coordinate sequences incl. modified `HETATM` residues, `mzML`) + normalized `grid_crop` image overlay |
| **`Ring 0` `BioFault` Traps** | `cloneos-traps` | Deterministic pre-submission interrupts (`SIGBIO_COORD`, `SIGBIO_MATRIX`, `SIGBIO_DROP`, `SIGBIO_STAT`, `SIGBIO_PROV`, `SIGBIO_FMT` blocking surrender/`synthetic construct`/`Genus sp.` answers) + isolated `BlindAuditorModule` |
| **Virtual SSDs & API NICs** | `cloneos-drivers-api` | Mounted read-only reference cartridges (`/mnt/db/*`) + Bio-API NICs (`blast` [EMBL-EBI `ncbiblast` + NCBI QBLAST], `enrichr`, `ucsc` [single & concurrent `batch_sequence`], `ncbi`, `ensembl`, `uniprot`, `mygene`, `pdb`; plus `openalex`, `europepmc`, `chembl`, `opentargets` in `open-discovery`) |
| **CoW Sandbox** | `cloneos-sandbox` | Read-only `:ro` input guard, APFS/reflink Copy-on-Write `/workspace` cloning (`_seed` isolation), `set -euo pipefail`, secret env scrubbing, Docker `--network=none` backend, and async background job table (`SIGCHLD`) |
| **Live Monitor & Bench** | `cloneos-tui` / `cloneos-bench` | `ratatui` TUI monitor (`cloneos top`) + Hugging Face `BioMysteryBench` importer/runner, 5-stage ablation staircase, and rubric-redacted HTML replay exporter |

### 6 Static Syscalls (`canonical_syscall_schemas`)
1. `sys_inspect(path, grid_crop?, invert?)` — Out-of-core Bio-ACI metadata inspection or normalized visual grid crop.
2. `sys_slice(path, region?, limit?)` — Stream bounded records (`<= 100`) or genomic intervals without loading full files into RAM.
3. `sys_exec(command, background?)` — Execute shell/Python/R in the CoW branch workspace under `set -euo pipefail`.
4. `sys_api(driver, endpoint?, query)` — Firewall-governed queries (`blast`, `enrichr`, `ucsc`, `ncbi`, `ensembl`, `uniprot`, `mygene`, `pdb`, etc.).
5. `sys_clone(role, brief, fork_context?)` — Spawn `scout`, `hypothesis_worker`, or `blind_auditor` sub-processes.
6. `sys_submit(answer, producer_script, evidence_artifacts)` — Submit final answer + reproducible provenance through `Ring 0` traps and `Blind-Auditor`.

---

## Preview Benchmark Results (`BioMysteryBench Preview`, $N=5$)

Controlled A/B evaluation comparing full CloneOS against its stripped Stage-0 baseline on the **5-task `BioMysteryBench` preview split** (`datasets/biomystery-preview/manifest.jsonl`, single pass `k=1`, `gpt-5.4-mini`, `benchmark-biomystery` zero-leakage firewall, `LocalCow` Python userland):

| Profile | Overall Accuracy | Human-Solvable | Human-Unsolved | Mean KV-Cache Hit Rate | Crashes / `N/A` | Replay |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`profiles/biomystery-full.toml`** | **80.00% (4/5)** | **3/3** (`hb020`, `hb002`, `recqgsfxqqodhjens`) | **1/2** (`hb035` pass) | **83.46%** | **0 / 0** | [Live Replay](https://prairie-meow.github.io/CloneOS/) |
| **`profiles/minimal.toml`** (Stage-0 Baseline) | 40.00% (2/5) | 2/3 (`hb002` wrong species) | 0/2 (`hb035` surrendered) | 74.46% | 0 / 0 | — |

> **Preview Scope Note:** These numbers reflect an initial $N=5$ preview evaluation under `LocalCow` (not yet air-gapped `--docker` `--network=none` or the full BioMysteryBench split). Full multi-seed, `--docker`, and 5-stage ablation staircase runs are tracked for Phase 2.

---

## Reference SSD Cartridges (`cartridges/`)

- `ssd_hocomoco_human` (`/mnt/db/hocomoco-human`): **Bundled** 401 human core transcription factor binding PFMs (`HOCOMOCOv11_core_HUMAN_mono_jaspar_format.txt`) for unbiased PWM enrichment.
- `ssd_bionty_core`, `ssd_mash_refseq`, `ssd_swissprot`: Manifest-defined optional local cartridges (`/mnt/db/bionty-core`, `/mnt/db/mash-refseq`, `/mnt/db/swissprot-diamond`) where users can drop local Parquet/Mash/DIAMOND database artifacts.

---

## Quick Start

```bash
# 1. Build & test the workspace
cargo build --release
cargo test --workspace

# 2. Inspect hot-swappable kernel modules & firewall policies
./target/release/cloneos lsmod
./target/release/cloneos mod disable trap_stat
./target/release/cloneos mod enable trap_stat
./target/release/cloneos mod firewall open-discovery
./target/release/cloneos mod firewall benchmark-biomystery

# 3. Inspect a local biological file out-of-core
./target/release/cloneos inspect path/to/data.cif

# 4. Attach an external JSON-over-stdio Python validator plugin
./target/release/cloneos mod attach plugins/example_python_trap.py

# 5. View the live OS dashboard (omit --snapshot for interactive ratatui TUI)
./target/release/cloneos top --demo --snapshot

# 6. Run a scripted self-healing Ring-0 demo
./target/release/cloneos run --demo \
  --question "Identify the perturbed antiviral pathway across donor replicates." \
  --data-dir ./cartridges
```

## Running `BioMysteryBench` Locally

```bash
# Set your provider API key (OPENAI_API_KEY, ANTHROPIC_API_KEY, GEMINI_API_KEY, or OPENROUTER_API_KEY)
export OPENAI_API_KEY="..."

# Import the BioMysteryBench preview split into datasets/biomystery-preview/
./target/release/cloneos bench import --dataset preview --out-dir datasets/biomystery-preview

# Run Full CloneOS vs Stage-0 Minimal baseline
./target/release/cloneos bench run datasets/biomystery-preview/manifest.jsonl \
  --model gpt-5.4-mini \
  --profile profiles/biomystery-full.toml \
  --out-dir dist/bench_full

./target/release/cloneos bench run datasets/biomystery-preview/manifest.jsonl \
  --model gpt-5.4-mini \
  --profile profiles/minimal.toml \
  --out-dir dist/bench_minimal
```

---

## Third-Party Reference Data & Citations

- **HOCOMOCO v11** (bundled in `cartridges/hocomoco-human/`): Kulakovskiy IV, Vorontsov IE, Yevshin IS, Sharipov RN, Fedorova AD, Rumynskiy EI, Medvedeva YA, Magana-Mora A, Bajic VB, Papatsenko DA, Kolpakov FA, Makeev VJ. *HOCOMOCO: towards a complete collection of transcription factor binding models for human and mouse via large-scale ChIP-Seq analysis.* **Nucleic Acids Research**, 46(D1):D252–D259 (2018).
- **BioMysteryBench**: Zero-leakage benchmark evaluation tasks and rubric schema (`benchmark-biomystery` firewall mode ensures study/literature accessions and PubMed/OpenAlex/GEO/SRA lookups remain blocked during evaluation).

## License

Dual-licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or [MIT License](LICENSE-MIT) at your option.
