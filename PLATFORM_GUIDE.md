# VAE-Based Synthetic Data Augmentation — Research & Application Platform Guide

This guide documents the **upgraded modular platform** built alongside your frozen historical research repository. All original files (`notebooks/`, `experiments/`, `models/`, `evaluation/`, `outputs/`, `config.py`, `main.py`, `README.md`, `requirements.txt`, `.gitignore`) remain **100% untouched** and verified against `registry/baseline_manifest.json` (189 files hashed via SHA-256).

---

## Reconciled Experimental Results Across All Historical Runs

| Run ID | Integrity Badge | Real Train | Synthetic | Test Acc (%) | Δ vs Baseline | Key Note |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| Notebook (README reference) | `LEGACY_CONFOUNDED` | 54,000 / 58,500 | 0 / 5,000 | 99.04 → 98.98 | −0.06 pp | `p=0.5666` (NS); tail val split contaminated |
| `outputs/results/` (`legacy_v1_archived`) | `LEGACY_CONFOUNDED` | 54,000 / 58,500 | 0 / 5,000 | 99.15 → 99.01 | −0.14 pp | JSONs missing `metrics` (Bug B1); val acc ~88.7% |
| `corrected_v2_seed42` | `CORRECTED_SINGLE_SEED` | 54,000 | 0 / 5,000 | 99.04 → 98.92 | −0.12 pp | McNemar exact `p=0.2513` (NS) |
| `exp_a_filtered_seed42` | `CORRECTED_SINGLE_SEED` | 54,000 | 0 / 3,985 | 98.93 → 98.93 | 0.00 pp | McNemar exact `p=1.0000` (NS); 79.7% retained |
| `exp_b_5way_seed42` — A (Baseline) | `CORRECTED_SINGLE_SEED` | 54,000 | 0 | 99.06 | — | 422 steps/epoch |
| `exp_b_5way_seed42` — B (Unfiltered VAE) | `CORRECTED_SINGLE_SEED` | 54,000 | 5,000 | 99.03 | −0.03 pp | Holm `p=1.0000` (NS); 461 steps/epoch |
| `exp_b_5way_seed42` — C (Filtered VAE) | `CORRECTED_SINGLE_SEED` | 54,000 | 3,985 | 98.84 | −0.22 pp | Raw `p=0.0371`, Holm `p=0.1483` (NS) |
| `exp_b_5way_seed42` — D (Traditional Aug) | `CORRECTED_SINGLE_SEED` | 54,000 | 0 | 98.96 | −0.10 pp | Holm `p=1.0000` (NS); 422 steps/epoch |
| `exp_b_5way_seed42` — E (Combined Aug) | `CORRECTED_SINGLE_SEED` | 54,000 | 3,985 | 99.07 | +0.01 pp | Holm `p=1.0000` (NS); 454 steps/epoch |

---

## Quick Start

### 1. Install UI & Test Dependencies (recommended inside a `.venv`)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[ui,dev]"
```

### 2. Build / Refresh Read-Only Registry Index
```powershell
python scripts/migrate_existing_artifacts.py
```

### 3. Generate Read-Only Generative & Latent Analytics Cache
```powershell
python scripts/run_quality_analytics.py
```

### 4. Launch the Interactive Streamlit Platform
```powershell
streamlit run app/Home.py
```

Pages included:
1. **VAE Studio** — Original vs. reconstructed (`z_mean` deterministic / `z` stochastic toggle), MSE/PSNR/SSIM, linear/SLERP interpolation, single-dimension latent traversal.
2. **Latent Space Explorer** — Interactive PCA / t-SNE / optional UMAP projections, silhouette score, KL-per-dimension posterior collapse diagnostic.
3. **Synthetic Generator** — Class-conditioned & random-prior generation, noise slider, full-pool vs. legacy 500/class cap, PNG & NPZ downloads.
4. **Quality & Filtering** — Live confidence threshold slider over all 5,000 Experiment A candidates, class balancing option, threshold-vs-imbalance sweep chart, MSE/PSNR/SSIM/FID/NN-memorization metrics.
5. **Class-Wise Analysis** — Pre-filter confusion heatmap, per-class F1 comparison across Variants A–E, worst-class diagnostics.
6. **Model Training Lab** — Guardrailed single/multi-seed runner writing strictly to `runs/<run_id>/`.
7. **Experiment Comparison** — Interactive bar charts, training curves, confusion matrices, McNemar + Holm-Bonferroni tables, explicit legacy integrity badges.
8. **Model Registry** — SHA-256 fingerprints, side-by-side config diff, and baseline integrity verifier.

### 5. Run a New Isolated Experiment via CLI
```powershell
# Fast smoke test (writes strictly under runs/)
python scripts/cli.py run --smoke-test --seeds 42 --step-matched --best-val-ckpt

# Full multi-seed benchmark (when ready)
python scripts/cli.py run --seeds 42 123 2024 7 99 --step-matched --best-val-ckpt --balance-filter
```
