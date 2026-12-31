# VAE LAB — Deployment & Operations Guide

This guide documents local development, read-only deployment mode, Docker packaging, checksum-verified artifact hydration, cache policies, and lightweight health checks for **VAE LAB — Synthetic Data Intelligence Platform**.

> **Status Note:** Docker files have been created and statically reviewed, but **no Docker build or cloud deployment has been executed on the current Windows host** (Docker CLI is not installed here). Do not treat the container image as production-verified until built and smoke-tested in a Docker-enabled environment.

---

## 1. Environment Variables Reference

| Variable | Default (`development`) | Default (`production`) | Purpose |
| --- | --- | --- | --- |
| `VAE_LAB_ENV` | `development` | `production` | Runtime profile (`development`, `production`, `test`). Invalid values raise `ValueError`. |
| `ENABLE_TRAINING` | `true` | `false` | Enables/disables experiment execution across UI (Page 6), CLI (`run`), and backend (`runner.py`). |
| `LOG_LEVEL` | `INFO` | `INFO` | Python logging level (`DEBUG`, `INFO`, `WARNING`, `ERROR`, `CRITICAL`). Invalid values fall back to `INFO`. |
| `KERAS_HOME` | Per-user cache (`%LOCALAPPDATA%\vae_aug\keras` or `~/.cache/vae_aug/keras`) | `/home/vaelab/.cache/keras` (Dockerfile) | Keras dataset/cache location (avoids shared `/tmp`). Pre-seed with `mnist.npz` for offline deployments. |
| `VAE_LAB_CACHE_TTL_SECONDS` | `60` | `60` | TTL (1–86400 s) for `get_registry()` so external CLI runs appear without server restart. |
| `VAE_LAB_OUTPUTS_DIR` | `<repo>/outputs` | `<repo>/outputs` | Optional override for frozen historical artifacts directory. |
| `VAE_LAB_REGISTRY_DIR` | `<repo>/registry` | `<repo>/registry` | Optional override for registry metadata directory. |
| `VAE_LAB_RUNS_DIR` | `<repo>/runs` | `<repo>/runs` | Optional override for isolated new experiment runs. |
| `VAE_LAB_ANALYSES_DIR` | `<repo>/registry/analyses` | `<repo>/registry/analyses` | Optional override for cached generative/latent analysis outputs. |
| `VAE_LAB_ARTIFACT_SOURCE_DIR` | *(unset)* | *(unset)* | Optional local mounted directory for artifact hydration (URLs are rejected). |

---

## 2. Local Development Workflow

```powershell
# Activate isolated Python 3.11.9 environment (on Windows, use a short path such as C:\venvs\vae-aug to avoid MAX_PATH limits)
<venv-path>\Scripts\Activate.ps1

# Install exact pinned dependencies (first time only)
pip install -r requirements-pinned.txt
pip install -e . --no-deps

# Verify lightweight health & artifact readiness
python scripts/cli.py health --verify-hashes

# Launch Streamlit (training enabled locally by default)
streamlit run app/Home.py
```

To test **read-only mode** locally without changing code:
```powershell
$env:VAE_LAB_ENV = "production"
# ENABLE_TRAINING automatically defaults to false
streamlit run app/Home.py
```
In read-only mode, Page 6 disables submission controls, `runner.run_controlled_experiment()` raises `TrainingDisabledError`, and `python scripts/cli.py run` exits with code `3`.

---

## 3. Docker Packaging Workflow

The `Dockerfile` uses `python:3.11.9-slim`, runs as non-root user `vaelab` (`UID 10001`), defaults to **`VAE_LAB_ENV=production` / `ENABLE_TRAINING=false`**, and checks Streamlit's `/_stcore/health` endpoint using stdlib `urllib.request`.

### Build (on a Docker-enabled host)
```bash
docker build -t vae-lab:0.2.0 .
```

### Run (Read-Only Artifacts Mounted, Offline-Friendly)
```bash
docker run --rm -p 8501:8501 \
  -v /path/to/frozen/outputs:/app/outputs:ro \
  -v /path/to/runs:/app/runs \
  -v /path/to/keras_cache:/home/vaelab/.cache/keras \
  vae-lab:0.2.0
```
- Mount `outputs/` **read-only (`:ro`)** to enforce historical artifact immutability at the OS level.
- Mount `keras_cache` containing `datasets/mnist.npz` for air-gapped environments (otherwise Keras downloads MNIST on first model/data access).

---

## 4. Research Artifact Hydration

The `113.74 MB` `outputs/` directory is gitignored and absent from a fresh `git clone`. Use the built-in **checksum-verified local hydration CLI**:

```bash
# Dry-run check (no files copied)
python scripts/cli.py hydrate --source-dir /mnt/archive --dry-run

# Copy only missing artifacts after SHA-256 verification (never overwrites existing files)
python scripts/cli.py hydrate --source-dir /mnt/archive
```

Safety guarantees:
- Rejects remote URLs (`http://`, `https://`, `s3://`, etc.) — local mounted directories only.
- Verifies path containment inside both `source_dir` and `repo_root`.
- Verifies SHA-256 against `registry/baseline_manifest.json` **before** atomic copy.
- Never overwrites existing files and never fabricates dummy research artifacts.

---

## 5. Health Checks

- **Process liveness (HTTP):** `GET http://<host>:8501/_stcore/health` (built-in Streamlit endpoint).
- **Application & artifact readiness (CLI, no TensorFlow model load):**
  ```bash
  python scripts/cli.py health
  python scripts/cli.py health --verify-hashes --strict
  ```
- **In-app UI:** Open **Model Registry** → **Deployment Health & Artifact Readiness**.

Reports `app_status` (`ok`) separately from `artifact_status` (`ready` / `degraded` / `missing`) and lists per-feature availability without loading TensorFlow models or modifying files.

---

## 6. Cache Management Policy

Configured in `app/components/shared.py` (`CACHE_POLICY_SUMMARY`):

| Cache | Decorator | TTL | `max_entries` | Notes |
| --- | --- | --- | --- | --- |
| `get_registry` | `cache_data` | `VAE_LAB_CACHE_TTL_SECONDS` (`60s`) | `4` | Auto-discovers new CLI runs |
| `get_generative_report` | `cache_data` | `300s` | `4` | Lightweight JSON summary |
| `get_latent_cache` | `cache_data` | `300s` | `2` | Precomputed `corrected_v2_seed42` NPZ |
| `get_mnist_splits` | `cache_data` | — | `4` | Bounds split RAM usage |
| `load_vae_pair` / `load_vae_pair_by_paths` | `cache_resource` | — | `4` | Keyed by combined enc+dec SHA-256 |
| `get_per_class_latent_pool` | `cache_data` | — | `4` | One-time encoding per VAE |
| `get_cached_latent_projection` | `cache_data` | — | `16` | Uses `_z_mean` (hashes by `cache_id`, not raw array) |
| `get_run_latent_encodings` | `cache_data` | — | `4` | Bounds validation encodings |
| `load_candidates_from_paths` | `cache_data` | — | `4` | `allow_pickle=False` enforced |

---

## 7. Troubleshooting

| Symptom | Cause | Resolution |
| --- | --- | --- |
| `pip install tensorflow==2.21.0` fails on Windows (`No such file or directory`) | 260-character `MAX_PATH` limit | Use a short venv path (e.g., `<drive>:\venvs\vae-aug`) or enable Windows Long Paths. |
| `TrainingDisabledError` / CLI exit code `3` | Read-only deployment mode (`ENABLE_TRAINING=false` or `VAE_LAB_ENV=production`) | Set `ENABLE_TRAINING=true` explicitly for local runs only. |
| `LockAcquisitionError` / `"Training Already Active"` | Another local process holds `runs/.training.lock` | Wait for the active training run to finish before launching another. |
| `artifact_status: "missing"` or `"degraded"` | Gitignored `outputs/` (~113.74 MB) absent or incomplete | Mount `outputs/` read-only or run `python scripts/cli.py hydrate --source-dir <local-mount>`. |
| First run tries to download `mnist.npz` | Cold `KERAS_HOME` cache | Pre-seed `<KERAS_HOME>/datasets/mnist.npz` for offline/air-gapped environments. |

---

## 8. Known Limitations

1. **Docker image not yet built/tested locally** (Docker CLI unavailable on current Windows host).
2. **No cloud deployment has been performed.**
3. **Single-host locking:** `CrossProcessLock` protects local single-host processes (`msvcrt`/`fcntl`); multi-replica Kubernetes deployments require a shared external job queue and object store.
4. **No built-in authentication/authorization:** Put behind a reverse proxy or platform auth (e.g., OAuth2 proxy, VPN) before public exposure.
5. **CPU-only TensorFlow** on native Windows and `python:3.11.9-slim`.
6. **MNIST download on cold cache:** Pre-seed `KERAS_HOME/datasets/mnist.npz` for offline/air-gapped deployments.
7. **`pip-audit` not executed locally:** Configured in `.github/workflows/ci.yml` (`dependency-audit` job) and requires network access / GitHub Actions execution to report live advisories.
