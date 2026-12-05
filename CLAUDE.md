# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Dual-target molecular design pipeline for MASH (Metabolic-Associated Fatty Liver Disease). Given two protein targets with known active compounds, the system designs novel molecules with potential activity against both targets via similarity screening, scaffold merging (MCS), and fragment linking (BRICS), followed by chemical filtering, ADMET evaluation, and protein-ligand affinity scoring.

Language: Python 3.11. Core libraries: RDKit, PyTorch, Transformers, ONNX Runtime.

## Environment Setup

```bash
conda env create -f environment.yml --solver=libmamba
conda activate mol-desg
```

Key version constraints: `huggingface-hub==0.28.1` (admet-ai compatibility), `transformers==4.46.3`, `torch==2.5.0+cu121` (falls back to CPU if no CUDA).

## Running the Pipeline

```bash
# Full dual-target pipeline (recommended test run)
python main.py design \
  --input-files tests/merged_results_Q96RI1_v2_filtered.csv \
              tests/merged_results_P04035_v2_filtered.csv \
  --out-file outputs/test/Result_test_handoff.csv \
  --uniprot-a Q96RI1 --uniprot-b P04035 \
  --fasta-a src/custom/uniprot_sprot.fasta

# Standalone evaluation (no generation, ADMET + PLAPT only)
python main.py evaluate \
  --input-file candidates.csv --mode single|double \
  --out-file outputs/eval/result.csv \
  --uniprot-a P04035 --fasta-a src/custom/uniprot_sprot.fasta

# Input pre-filtering (run once before first pipeline run)
python scripts/prepare_test_subset.py --top-n 2500

# Background run with logging (typical production usage)
nohup python main.py design [args] > log/run.log 2>&1 &
```

No automated test framework (pytest/unittest). Validation is done by running the pipeline on test datasets in `tests/`.

## Architecture

Entry point: `main.py` with subcommands `design` (full pipeline) and `evaluate` (ADMET + PLAPT only).

Pipeline flow: input loading → multiprocess generation → chemical filtering → ADMET hard-cutoff → PLAPT affinity scoring → 4D Pareto ranking → Butina clustering → handoff output (5 CSVs per run).

### sys.path and Import Resolution

The entry script manually prepends `src/` and `src/custom/admet_vendor/` to `sys.path`. Importantly, `src/custom/` itself is NOT added to avoid namespace collisions. The `src/plapt/__init__.py` bridge registers `src/custom/plapt_vendor/plapt.py` as `plapt.plapt` via `importlib.util`.

### Lazy Loading

ADMET model (`src/admet/evaluator.py`) and PLAPT model (`src/plapt/scorer.py`) are loaded on first use. These are heavy resources (large ONNX models, HuggingFace transformers).

### Multiprocessing

`src/generation/candidates.py:process_chunk()` is the worker function. It receives a batch of molecule pairs, applies Tanimoto filtering and design strategies, then returns validated candidates.

### Design Strategies (engine.py)

Two strategies in a single unified engine:
1. **MCS scaffold merge** — finds Maximum Common Substructure between two parent molecules, then elaborates it
2. **BRICSBuild linker** — decomposes each molecule via BRICS, ranks fragments by dummy-atom count / ring count / size, then recombines with `BRICSBuild(seeds=[...], maxDepth=1)`. Falls back to basic single-bond linking on failure.

Fragment scoring prefers: more attachment points > larger fragments > fewer rotatable bonds > more rings.

## Key Modules

| Module | Purpose |
|--------|---------|
| `configs/params.py` | All numeric thresholds; change here to adjust pipeline behavior |
| `configs/schema.py` | Column name aliases for input files + structural alert SMARTS patterns |
| `src/design/engine.py` | MCS scaffold merge + BRICSBuild linker strategies |
| `src/generation/candidates.py` | Multiprocess molecule generation + candidate dict assembly |
| `src/mol_utils/chem.py` | Fingerprints, SA Score, PAINS, chemical validation |
| `src/postprocess/output.py` | Full post-processing (ADMET → PLAPT → Pareto → clustering) |
| `src/postprocess/ranking.py` | 4D Pareto optimization + Butina clustering + deduplication |
| `src/admet/evaluator.py` | ADMET lazy-load + hard redline filtering |
| `src/plapt/scorer.py` | PLAPT lazy-load + batch affinity prediction |

## Key Thresholds (configs/params.py)

| Parameter | Default | Effect |
|-----------|---------|--------|
| `MIN_MCS_ATOMS` | 6 | Minimum scaffold atoms for MCS merge to proceed |
| `SA_SCORE_CUTOFF` | 7.5 | Max synthetic accessibility (1=easy, 10=hard) |
| `QED_CUTOFF` | 0.35 | Min drug-likeness score |
| `PARETO_TOP_N` | 500 | Pool size after Pareto ranking |
| `CLUSTER_SIMILARITY_THRESHOLD` | 0.35 | Butina distance = 1 − this value |
| `HANDOFF_SIZE` | 100 | Final delivered molecules |

## Vendored Dependencies

- `src/custom/plapt_vendor/` — Local PLAPT fork (ProtBERT + ChemBERTa + ONNX). Caches embeddings in `embedding_cache/` and HF models in `hf_cache/`. The `cache_dir` fix in `plapt.py` is critical — without it, model loading fails even when cache exists.
- `src/custom/admet_vendor/` — admet-ai local install (Chemprop-RDKit). Predicts HIA, BBB, CYP, AMES, hERG, DILI.

## Conventions

- All comments and documentation are in Chinese.
- Output files derive from `--out-file` path with suffixes: `.csv`, `.wide.csv`, `.all_candidates.csv`, `.pareto_clustered.csv`, `.pair_summary.csv`.
- Pipeline runs are typically backgrounded with `nohup` and logged to `log/`.
- Input CSVs require SMILES and target columns; aliases are resolved via `configs/schema.py:SMILES_COLUMN_ALIASES` and `TARGET_COLUMN_ALIASES`.
