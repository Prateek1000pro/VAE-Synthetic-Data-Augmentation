# VAE LAB — Synthetic Data Intelligence Platform Guide

This guide documents the **upgraded modular platform** (`src/vae_aug/`, `app/`, `configs/`, `registry/`, `scripts/`, `tests/`) built alongside the frozen historical research repository. Original research files (`notebooks/`, `experiments/`, `models/`, `evaluation/`, `outputs/`, `config.py`, `main.py`, `requirements.txt`) remain **read-only** and verified against `registry/baseline_manifest.json` (`187/189` unchanged; only `.gitignore` and `README.md` carry explicitly approved additions).

> **Research History vs. Current Platform vs. Planned:**
> - **Frozen Historical Research:** Single-seed MNIST experiments archived under `outputs/` (read-only).
> - **Current Platform (v0.2.0):** Interactive Streamlit analytics studio, CLI, registry discovery (manifest schema `1.2`), cross-process locking, structured logging, read-only deployment mode, local checksum-verified artifact hydration, and zero-TensorFlow health checks.
> - **Not Yet Executed / Planned:** Local Docker image build/runtime test (Docker CLI unavailable on the development Windows host), live GitHub Actions / `pip-audit` execution (no remote configured), authentication/authorization layer, and multi-replica external job queue.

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

## Quick Start (Reproducible Pinned Environment)

Use **Python `3.11.9`** and install from **`requirements-pinned.txt`** (the single source of truth for reproducible local, CI, and container environments; `pyproject.toml` holds loose packaging ranges and legacy `requirements.txt` is frozen).

> **Windows `MAX_PATH` Note:** `tensorflow==2.21.0` includes deep header paths. On Windows without `LongPathsEnabled=1`, place your virtual environment at a short path (for example, `C:\venvs\vae-aug`).

```powershell
# 1. Create and activate an isolated Python 3.11.9 virtual environment
python -m venv <venv-path>
<venv-path>\Scripts\Activate.ps1        # Windows PowerShell
# source <venv-path>/bin/activate       # Linux / macOS

# 2. Install exact pinned dependencies and the editable package
pip install -r requirements-pinned.txt
pip install -e . --no-deps
pip check
```

---

## Running the Platform & CLI

### Streamlit Application
```powershell
streamlit run app/Home.py
```

Pages included:
1. **VAE Studio** — Original vs. reconstructed (`z_mean` deterministic / `z` stochastic toggle), MSE/PSNR/SSIM, linear/SLERP interpolation, single-dimension latent traversal.
2. **Latent Space Explorer** — Interactive PCA / t-SNE / UMAP projections, silhouette score, KL-per-dimension posterior collapse diagnostic.
3. **Synthetic Generator** — Class-conditioned & random-prior generation, noise slider, full-pool vs. legacy 500/class cap, PNG & NPZ downloads.
4. **Quality & Filtering** — Live confidence threshold slider over all 5,000 Experiment A candidates, class balancing option, threshold-vs-imbalance sweep chart, MSE/PSNR/SSIM/FID/NN-memorization metrics.
5. **Class-Wise Analysis** — Vectorized pre-filter confusion heatmap, per-class F1 comparison across Variants A–E, worst-class diagnostics.
6. **Model Training Lab** — Guardrailed single/multi-seed runner writing strictly to `runs/<run_id>/` (disabled when `ENABLE_TRAINING=false`).
7. **Experiment Comparison** — Interactive bar charts, training curves, confusion matrices, McNemar + planned-family Holm-Bonferroni tables, explicit legacy integrity badges.
8. **Model Registry** — SHA-256 fingerprints, side-by-side metadata comparison, baseline integrity verifier, and lightweight Deployment Health & Artifact Readiness panel.

### Unified CLI (`scripts/cli.py`)
```powershell
python scripts/cli.py list                                   # List archived & discovered completed runs
python scripts/cli.py inspect --run-id exp_b_5way_seed42     # Inspect manifest & resolved split config
python scripts/cli.py health --verify-hashes                 # Zero-TensorFlow health & artifact readiness check
python scripts/cli.py hydrate --source-dir <dir> --dry-run   # Checksum-verified local artifact hydration
python scripts/cli.py index                                  # Rebuild registry/index.json safely under lock

# Isolated new experiment under runs/<run_id>/ (requires ENABLE_TRAINING=true)
python scripts/cli.py run --smoke-test --seeds 42 --step-matched --best-val-ckpt
```

---

## Configuration & Deployment Governance

- **YAML configs (`configs/`):** Active training defaults live in `configs/base.yaml`, `configs/vae.yaml`, and `configs/experiments/experiment_b.yaml`. Some keys are intentionally informational/descriptive (`dataset.name`, `dataset.num_train_samples`, `dataset.num_test_samples`, `sampling.total_synthetic_samples`, `experiment_name`, `variants`, `traditional_augmentation.horizontal_flip=false`, `vertical_flip=false`, `seeds`, `multi_seed_default`, and `reproducibility.disable_onednn_opts` which must be set via `TF_ENABLE_ONEDNN_OPTS=0` before Python startup).
- **Manifest schema (`1.2`):** New runs store full effective config snapshots, per-seed checkpoint SHA-256 digests under `runs/<run_id>/seeds/seed_<seed>/`, and convenience top-level copies of `top_level_models_seed` under `runs/<run_id>/models/` & `data/` for backward compatibility with schema `1.0`/`1.1` readers.
- **Deployment & read-only mode:** See [DEPLOYMENT_GUIDE.md](DEPLOYMENT_GUIDE.md) for environment variables (`VAE_LAB_ENV=production` defaults `ENABLE_TRAINING=false`), Docker packaging, artifact hydration, cache TTL/bounds, health checks, and known limitations.

---

## Running Automated Tests

```powershell
pytest -v
```
*(One symlink-escape test skips on unprivileged Windows hosts; a mocked resolved-path escape test still covers the Python containment check.)*
