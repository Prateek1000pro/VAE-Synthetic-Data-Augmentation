"""Shared Streamlit loaders, caching, styling, and path bootstrap for VAE LAB."""

from __future__ import annotations

import hashlib
import io
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, Tuple
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
for p in (str(REPO_ROOT / "src"), str(REPO_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from vae_aug.config import load_runtime_env_config, resolve_safe_keras_home  # noqa: E402

os.environ.setdefault("KERAS_HOME", str(resolve_safe_keras_home()))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

_RUNTIME_ENV = load_runtime_env_config()
REGISTRY_CACHE_TTL_SECONDS = int(_RUNTIME_ENV.cache_ttl_seconds)

# Explicit cache bounds & TTL policy (preserves exact cache-key integrity while bounding RAM)
CACHE_POLICY_SUMMARY: Dict[str, Dict[str, Any]] = {
    "get_registry": {"ttl_seconds": REGISTRY_CACHE_TTL_SECONDS, "max_entries": 4},
    "get_generative_report": {"ttl_seconds": 300, "max_entries": 4},
    "get_latent_cache": {"ttl_seconds": 300, "max_entries": 2},
    "get_mnist_splits": {"ttl_seconds": None, "max_entries": 4},
    "load_vae_pair": {"ttl_seconds": None, "max_entries": 4},
    "load_vae_pair_by_paths": {"ttl_seconds": None, "max_entries": 4},
    "get_per_class_latent_pool": {"ttl_seconds": None, "max_entries": 4},
    "get_cached_latent_projection": {"ttl_seconds": None, "max_entries": 16},
    "get_run_latent_encodings": {"ttl_seconds": None, "max_entries": 4},
    "load_candidates_from_paths": {"ttl_seconds": None, "max_entries": 4},
}

from components.theme import (  # noqa: E402
    inject_global_css,
    render_badge as _render_badge,
    render_brand_sidebar,
    render_sidebar_status_card,
)
from vae_aug.data.dataset import create_stratified_splits, load_mnist_normalized  # noqa: E402
from vae_aug.evaluation.generative import compute_kl_per_dimension  # noqa: E402
from vae_aug.evaluation.latent import compute_latent_cluster_metrics, compute_latent_projection  # noqa: E402
from vae_aug.generation.sampler import encode_per_class_latents, infer_latent_dim  # noqa: E402
from vae_aug.models.vae import load_legacy_keras_model  # noqa: E402
from vae_aug.registry.manager import (  # noqa: E402
    find_run_candidate_paths,
    find_run_vae_paths,
    get_run_label,
    load_registry_index,
    resolve_run_split_config,
    sha256_file,
    verify_baseline_manifest,
)


def init_page(
    page_title: str,
    page_icon: str = "◈",
    *,
    hashes_verified: bool | None = None,
) -> None:
    """Applies page config, global futuristic purple theme, and sidebar branding."""
    st.set_page_config(
        page_title=f"{page_title} · VAE LAB",
        page_icon=page_icon,
        layout="wide",
        initial_sidebar_state="expanded",
    )
    runtime_env = load_runtime_env_config()
    inject_global_css()
    render_brand_sidebar()
    render_sidebar_status_card(
        environment=runtime_env.environment,
        training_enabled=runtime_env.enable_training,
        hashes_verified=hashes_verified,
    )


def render_badge(badge_key: str) -> None:
    _render_badge(badge_key)


@st.cache_data(ttl=REGISTRY_CACHE_TTL_SECONDS, max_entries=4, show_spinner=False)
def get_registry() -> Dict[str, Any]:
    return load_registry_index(REPO_ROOT)


@st.cache_data(ttl=300, max_entries=4, show_spinner=False)
def get_generative_report() -> Dict[str, Any]:
    path = REPO_ROOT / "registry" / "analyses" / "generative_quality_report.json"
    if not path.is_file():
        return {}
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


@st.cache_data(ttl=300, max_entries=2, show_spinner=False)
def get_latent_cache() -> Dict[str, np.ndarray]:
    path = REPO_ROOT / "registry" / "analyses" / "corrected_val_latent_cache.npz"
    if not path.is_file():
        return {}
    with np.load(path) as data:
        return {k: data[k] for k in data.files}


@st.cache_data(max_entries=4, show_spinner=False)
def get_mnist_splits(val_size: int = 6000, seed: int = 42, stratify: bool = True) -> Dict[str, Any]:
    (x_tr, y_tr), (x_te, y_te) = load_mnist_normalized()
    return create_stratified_splits(x_tr, y_tr, x_te, y_te, val_size=val_size, random_seed=seed, stratify=stratify)


def get_run_mnist_splits(run: Dict[str, Any]) -> Dict[str, Any]:
    """Centralized run-aware MNIST split loader honoring the selected run's seed and val_size.

    Archived legacy runs without recorded split metadata raise ValueError unless explicitly
    handled by the caller.
    """
    split_cfg = resolve_run_split_config(run)
    if split_cfg["seed"] is None or split_cfg["val_size"] is None:
        raise ValueError(
            f"Run {split_cfg['run_id']!r} lacks recorded seed/val_size split metadata "
            f"(seed={split_cfg['seed']!r}, val_size={split_cfg['val_size']!r})."
        )
    splits = get_mnist_splits(
        val_size=int(split_cfg["val_size"]),
        seed=int(split_cfg["seed"]),
        stratify=bool(split_cfg["stratified"]),
    )
    return {**splits, "resolved_split_config": split_cfg}


def _compute_vae_pair_cache_key(encoder_path: str, decoder_path: str) -> str:
    """Computes a combined content SHA-256 prefix covering BOTH encoder and decoder files."""
    enc_sha = sha256_file(Path(encoder_path))
    dec_sha = sha256_file(Path(decoder_path))
    return hashlib.sha256(f"{enc_sha}:{dec_sha}".encode("utf-8")).hexdigest()[:16]


def _extract_expected_model_hash(run: Dict[str, Any], roles: tuple[str, ...]) -> str | None:
    for m in run.get("models", []):
        if isinstance(m, dict) and m.get("role", "") in roles:
            expected = m.get("sha256") or m.get("sha256_prefix")
            if isinstance(expected, str) and expected.strip():
                return expected.strip().lower()
    return None


@st.cache_resource(max_entries=4, show_spinner="Loading VAE models...")
def load_vae_pair(source: str = "corrected") -> Tuple[Any, Any]:
    base = REPO_ROOT / "outputs" / ("corrected_experiment/models" if source == "corrected" else "results")
    enc_p = str(base / "vae_encoder.keras")
    dec_p = str(base / "vae_decoder.keras")
    return load_vae_pair_by_paths(enc_p, dec_p, cache_key=_compute_vae_pair_cache_key(enc_p, dec_p))


@st.cache_resource(max_entries=4, show_spinner="Loading VAE checkpoint...")
def load_vae_pair_by_paths(encoder_path: str, decoder_path: str, cache_key: str = "") -> Tuple[Any, Any]:
    """Loads any archived or newly created VAE encoder/decoder pair with content caching."""
    effective_key = cache_key or _compute_vae_pair_cache_key(encoder_path, decoder_path)
    _ = effective_key  # Included in Streamlit cache key alongside paths
    enc = load_legacy_keras_model(encoder_path)
    dec = load_legacy_keras_model(decoder_path)
    return enc, dec


def verify_and_load_run_vae(run: Dict[str, Any]) -> Tuple[Any, Any, Dict[str, Any]]:
    """Verifies manifest hashes & pair compatibility, then loads a run's VAE checkpoints.

    Never silently loads a checkpoint whose actual SHA-256 disagrees with manifest
    metadata. Explicitly marks legacy manifests without hash metadata as
    ``METADATA_MISSING`` rather than claiming verified integrity.
    """
    pair = find_run_vae_paths(run, repo_root=REPO_ROOT)
    if pair is None:
        raise FileNotFoundError(
            f"Run '{run.get('run_id', '<unknown>')}' does not contain readable VAE encoder/decoder checkpoints."
        )
    enc_p, dec_p = pair
    enc_sha = sha256_file(enc_p)
    dec_sha = sha256_file(dec_p)
    pair_key = hashlib.sha256(f"{enc_sha}:{dec_sha}".encode("utf-8")).hexdigest()[:16]

    exp_enc = _extract_expected_model_hash(run, ("vae_encoder", "vae_encoder_copy"))
    exp_dec = _extract_expected_model_hash(run, ("vae_decoder", "vae_decoder_copy"))
    missing_roles: list[str] = []

    if exp_enc is None:
        missing_roles.append("vae_encoder")
    elif not enc_sha.startswith(exp_enc):
        raise ValueError(
            f"Encoder checkpoint SHA-256 mismatch for run '{run.get('run_id', '<unknown>')}': "
            f"expected prefix {exp_enc[:12]}, got {enc_sha[:12]}."
        )

    if exp_dec is None:
        missing_roles.append("vae_decoder")
    elif not dec_sha.startswith(exp_dec):
        raise ValueError(
            f"Decoder checkpoint SHA-256 mismatch for run '{run.get('run_id', '<unknown>')}': "
            f"expected prefix {exp_dec[:12]}, got {dec_sha[:12]}."
        )

    hash_status = "METADATA_MISSING" if missing_roles else "VERIFIED"
    encoder, decoder = load_vae_pair_by_paths(str(enc_p), str(dec_p), cache_key=pair_key)
    latent_dim = infer_latent_dim(decoder)

    # Validate encoder output latent dimension matches decoder input dimension upfront
    enc_out = getattr(encoder, "output_shape", None)
    if isinstance(enc_out, list) and len(enc_out) >= 1 and isinstance(enc_out[0], (list, tuple)) and len(enc_out[0]) == 2:
        enc_ld = enc_out[0][-1]
        if isinstance(enc_ld, int) and enc_ld != latent_dim:
            raise ValueError(
                f"Incompatible VAE checkpoint pair: encoder latent_dim ({enc_ld}) != decoder input_dim ({latent_dim})."
            )

    return encoder, decoder, {
        "encoder_path": str(enc_p),
        "decoder_path": str(dec_p),
        "encoder_sha256": enc_sha,
        "decoder_sha256": dec_sha,
        "encoder_sha256_prefix": enc_sha[:12],
        "decoder_sha256_prefix": dec_sha[:12],
        "pair_cache_key": pair_key,
        "latent_dim": int(latent_dim),
        "hash_status": hash_status,
        "missing_hash_roles": missing_roles,
    }


@st.cache_data(max_entries=4, show_spinner="Caching per-class latent encodings (one-time per VAE)...")
def get_per_class_latent_pool(
    encoder_path: str,
    decoder_path: str,
    encoder_hash: str,
    val_size: int = 6000,
    seed: int = 42,
    stratify: bool = True,
) -> Dict[int, np.ndarray]:
    """Encodes real MNIST training split once per VAE checkpoint for fast synthetic generation."""
    enc, _dec = load_vae_pair_by_paths(encoder_path, decoder_path, cache_key=encoder_hash)
    splits = get_mnist_splits(val_size=val_size, seed=seed, stratify=stratify)
    return encode_per_class_latents(enc, splits["x_train"], splits["y_train"], num_classes=10)


def get_run_per_class_latent_pool(
    run: Dict[str, Any],
    encoder_path: str,
    decoder_path: str,
    encoder_hash: str,
) -> Dict[int, np.ndarray]:
    """Run-aware wrapper encoding the exact training split recorded for ``run``."""
    split_cfg = resolve_run_split_config(run)
    if split_cfg["seed"] is None or split_cfg["val_size"] is None:
        raise ValueError(
            f"Run {split_cfg['run_id']!r} lacks recorded seed/val_size split metadata "
            f"(seed={split_cfg['seed']!r}, val_size={split_cfg['val_size']!r})."
        )
    return get_per_class_latent_pool(
        encoder_path=encoder_path,
        decoder_path=decoder_path,
        encoder_hash=encoder_hash,
        val_size=int(split_cfg["val_size"]),
        seed=int(split_cfg["seed"]),
        stratify=bool(split_cfg["stratified"]),
    )


@st.cache_data(max_entries=16, show_spinner="Computing UMAP projection (cached)...")
def get_cached_latent_projection(
    _z_mean: np.ndarray,
    method: str,
    random_state: int = 42,
    cache_id: str = "default",
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Caches 2D latent projections (PCA/t-SNE/UMAP) keyed by ``cache_id`` without re-hashing arrays."""
    return compute_latent_projection(_z_mean, method=method, random_state=random_state)


@st.cache_data(max_entries=4, show_spinner="Encoding validation latents for selected run...")
def get_run_latent_encodings(
    encoder_path: str,
    decoder_path: str,
    encoder_hash: str,
    val_size: int,
    seed: int,
    stratify: bool = True,
    max_samples: int = 2000,
) -> Dict[str, Any]:
    """Encodes validation digits for any selected VAE run and caches latent diagnostics."""
    enc, dec = load_vae_pair_by_paths(encoder_path, decoder_path, cache_key=encoder_hash)
    latent_dim = infer_latent_dim(dec)
    splits = get_mnist_splits(val_size=val_size, seed=seed, stratify=stratify)
    x_val = splits["x_val"][:max_samples]
    y_val = splits["y_val"][:max_samples]
    z_mean, z_log_var, _z = enc(x_val.astype("float32", copy=False), training=False)
    zm_np = np.asarray(z_mean, dtype=np.float32)
    zlv_np = np.asarray(z_log_var, dtype=np.float32)
    if zm_np.shape[-1] != latent_dim:
        raise ValueError(
            f"Encoder latent_dim ({zm_np.shape[-1]}) does not match decoder input_dim ({latent_dim})."
        )
    kl_diag = compute_kl_per_dimension(zm_np, zlv_np)
    clust = compute_latent_cluster_metrics(zm_np, y_val, seed=seed)
    return {
        "z_mean": zm_np,
        "z_log_var": zlv_np,
        "labels": y_val,
        "latent_dim": int(latent_dim),
        "kl_diagnostics": kl_diag,
        "cluster_metrics": clust,
    }


def invalidate_run_state(run_id: str, tracker_key: str, keys_to_clear: list[str]) -> bool:
    """Clears run-specific session_state keys whenever the selected run changes."""
    if st.session_state.get(tracker_key) != run_id:
        for k in keys_to_clear:
            st.session_state.pop(k, None)
        st.session_state[tracker_key] = run_id
        return True
    return False


def render_run_selector(
    label: str = "Select Run",
    filter_fn=None,
    key: str = "shared_run_selector",
    preferred_run_id: str | None = None,
    show_context_header: bool = True,
) -> Dict[str, Any] | None:
    """Reusable registry-backed sidebar selector distinguishing archived vs. new runs."""
    registry = get_registry()
    runs = registry.get("runs", [])
    if filter_fn is not None:
        runs = [r for r in runs if filter_fn(r)]
    if not runs:
        return None
    label_map = {get_run_label(r): r for r in runs}
    labels = list(label_map.keys())
    default_idx = 0
    if preferred_run_id:
        for i, lbl in enumerate(labels):
            if label_map[lbl].get("run_id") == preferred_run_id:
                default_idx = i
                break
    if show_context_header:
        st.sidebar.markdown('<div class="vl-sb-label">Workspace Context</div>', unsafe_allow_html=True)
    chosen = st.sidebar.selectbox(label, labels, index=default_idx, key=key)
    selected_run = label_map[chosen]
    if selected_run.get("read_only", False):
        st.sidebar.caption("🔒 Archived historical run (read-only)")
    else:
        st.sidebar.caption("🧪 New platform run (`runs/`)")
    return selected_run


def has_run_vae_paths(run: Dict[str, Any]) -> bool:
    """Path-only check for VAE encoder/decoder files (no SHA-256 hashing or model loading)."""
    return find_run_vae_paths(run, repo_root=REPO_ROOT) is not None


def has_run_candidate_paths(run: Dict[str, Any]) -> bool:
    """Path-only check for scored candidate array/metadata files (no NumPy/CSV loading)."""
    return find_run_candidate_paths(run, repo_root=REPO_ROOT) is not None


def get_run_vae_info(run: Dict[str, Any]) -> Tuple[str, str, str] | None:
    """Returns (encoder_path, decoder_path, combined_pair_sha256_prefix) for a selected run."""
    pair = find_run_vae_paths(run, repo_root=REPO_ROOT)
    if pair is None:
        return None
    enc_p, dec_p = pair
    return str(enc_p), str(dec_p), _compute_vae_pair_cache_key(str(enc_p), str(dec_p))


def resolve_candidate_positions(metadata_df: pd.DataFrame, num_images: int) -> np.ndarray:
    """Safely maps metadata rows to validated image array positions in ``[0, num_images)``."""
    if num_images < 0:
        raise ValueError(f"num_images must be non-negative, got {num_images}.")
    if len(metadata_df) == 0:
        return np.empty((0,), dtype=np.int64)
    if "candidate_index" not in metadata_df.columns:
        if len(metadata_df) > num_images:
            raise ValueError(
                f"Candidate metadata has {len(metadata_df)} rows but only {num_images} images exist."
            )
        return np.arange(len(metadata_df), dtype=np.int64)

    cidx = metadata_df["candidate_index"]
    if cidx.isna().any():
        raise ValueError("candidate_metadata['candidate_index'] contains missing (NaN) values.")
    if not np.issubdtype(cidx.dtype, np.integer):
        raise ValueError(f"candidate_metadata['candidate_index'] must be integer dtype, got {cidx.dtype}.")
    vals = cidx.to_numpy(dtype=np.int64)
    if np.any(vals < 0):
        raise ValueError("candidate_metadata['candidate_index'] contains negative values.")
    if len(np.unique(vals)) != len(vals):
        raise ValueError("candidate_metadata['candidate_index'] contains duplicate indices.")
    if np.any(vals >= num_images):
        raise ValueError(
            f"candidate_metadata['candidate_index'] contains out-of-range index "
            f"(max={int(vals.max())}, image_count={num_images})."
        )
    return vals


@st.cache_data(max_entries=4, show_spinner=False)
def load_candidates_from_paths(images_path: str, labels_path: str, metadata_path: str) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    imgs = np.load(images_path, allow_pickle=False)
    lbls = np.load(labels_path, allow_pickle=False)
    df = pd.read_csv(metadata_path)
    if len(imgs) != len(lbls):
        raise ValueError(f"Candidate images ({len(imgs)}) and labels ({len(lbls)}) lengths differ.")
    if len(df) != len(imgs):
        raise ValueError(
            f"Candidate metadata rows ({len(df)}) do not match image array length ({len(imgs)})."
        )
    resolve_candidate_positions(df, len(imgs))
    return imgs, lbls, df


def get_run_candidates(run: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame] | None:
    paths = find_run_candidate_paths(run, repo_root=REPO_ROOT)
    if paths is None:
        return None
    return load_candidates_from_paths(str(paths[0]), str(paths[1]), str(paths[2]))


@st.cache_data(show_spinner=False)
def load_filtered_candidates() -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    data_dir = REPO_ROOT / "outputs" / "filtered_experiment" / "data"
    return load_candidates_from_paths(
        str(data_dir / "all_candidate_images.npy"),
        str(data_dir / "all_candidate_labels.npy"),
        str(data_dir / "candidate_metadata.csv"),
    )


def images_to_grid_png(images: np.ndarray, cols: int = 10, scale: int = 3) -> bytes:
    """Packs grayscale images [0, 1] into a crisp downloadable PNG grid with dark framing."""
    n = len(images)
    if n == 0:
        buf = io.BytesIO()
        Image.new("L", (28, 28), color=0).save(buf, format="PNG")
        return buf.getvalue()
    rows = (n + cols - 1) // cols
    pad = 3
    canvas = np.full((rows * (28 + pad) + pad, cols * (28 + pad) + pad), 15, dtype=np.uint8)
    for i, img in enumerate(images):
        r, c = divmod(i, cols)
        y0 = pad + r * (28 + pad)
        x0 = pad + c * (28 + pad)
        arr = np.clip(img.squeeze() * 255.0, 0, 255).astype(np.uint8)
        canvas[y0 : y0 + 28, x0 : x0 + 28] = arr
    pil_img = Image.fromarray(canvas, mode="L")
    if scale > 1:
        pil_img = pil_img.resize((pil_img.width * scale, pil_img.height * scale), resample=Image.NEAREST)
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    return buf.getvalue()


def arrays_to_npz_bytes(**arrays: np.ndarray) -> bytes:
    buf = io.BytesIO()
    np.savez_compressed(buf, **arrays)
    return buf.getvalue()
