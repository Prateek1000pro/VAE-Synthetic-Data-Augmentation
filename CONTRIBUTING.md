# Contributing to VAE LAB

Thank you for your interest in contributing to **VAE LAB — Synthetic Data Intelligence Platform**!

## Project Overview

This repository contains two distinct layers:
1. **Frozen Historical Research Archive (Read-Only):** `notebooks/`, `experiments/`, `models/`, `evaluation/`, `outputs/`, `config.py`, `main.py`, and `requirements.txt`. These preserve the original experiment artifacts and SHA-256 baseline (`registry/baseline_manifest.json`).
2. **Upgraded Interactive Platform (Active Codebase):** `src/vae_aug/`, `app/`, `scripts/`, `configs/`, `registry/`, and `tests/`.

## Development Environment Setup

Use **Python `3.11.9`** and an isolated virtual environment (do not use `--system-site-packages`):

```bash
python -m venv .venv
# Windows PowerShell (use a short path such as C:\venvs\vae-aug to avoid MAX_PATH issues with TensorFlow)
.venv\Scripts\Activate.ps1
# Linux / macOS
source .venv/bin/activate

pip install -r requirements-pinned.txt
pip install -e . --no-deps
pip check
```

## Running Tests & Checks

```bash
# Run full test suite (tests needing Git-ignored outputs/ binaries skip automatically on fresh clones)
pytest -v

# Lightweight zero-TensorFlow health check
python scripts/cli.py health --verify-hashes

# Whitespace & patch hygiene
git diff --check
```

## Code Quality Expectations

- Keep changes focused and minimal; avoid unrelated refactoring.
- Never commit secrets, `.env` files, `.streamlit/secrets.toml`, personal absolute paths (e.g., `<home>/<user>/...`), virtual environments, or large model/array binaries (`*.keras`, `*.h5`, `*.npy`).
- Maintain backward compatibility with existing manifest schemas (`1.0`–`1.2`) and read-only deployment mode (`VAE_LAB_ENV=production`, `ENABLE_TRAINING=false`).
- Do not silently suppress test failures, dependency audit findings, or upstream warnings to make checks appear green.
- Add or update targeted `pytest` tests for every behavioral change.

## Research Integrity Requirements

- **Do NOT modify, overwrite, delete, or regenerate** frozen historical files under `notebooks/`, `experiments/`, `models/`, `evaluation/`, or `outputs/`.
- Store any newly executed experiment outputs strictly under isolated `runs/<run_id>/` directories.
- Report negative, neutral, and non-significant findings honestly alongside effect sizes and adjusted p-values (e.g., Holm-Bonferroni correction).
- Clearly distinguish legacy/confounded runs, single-seed runs, and multi-seed runs.
- Keep train, validation, and untouched test splits strictly separated.

## Pull Request Expectations

1. Describe **what** changed, **why**, and which files were touched.
2. Include exact verification output (`pytest`, `git diff --check`, and health/baseline checks when relevant).
3. Explicitly note any unexecuted checks (e.g., Docker build if unavailable locally).
4. Confirm zero modifications to frozen historical artifacts and `registry/baseline_manifest.json`.
