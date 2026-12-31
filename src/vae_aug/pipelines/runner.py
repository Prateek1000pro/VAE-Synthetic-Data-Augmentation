"""Isolated, reproducible single- and multi-seed experiment runner.

Implements Phase 4 rigor upgrades:
- Deterministic seeding (PYTHONHASHSEED, random, NumPy, TF, op determinism)
- Optional full-pool class-conditioned sampling (>500 real/class)
- Optional balanced per-class synthetic filtering
- Optional step-matched training budget across variants
- Optional validation-based best-epoch checkpointing (restore_best_weights)
- Multi-seed mean ± std, Student-t 95% CI, McNemar exact + Holm-Bonferroni, paired bootstrap CI
- Strictly writes into runs/<run_id>/ — NEVER mutates legacy outputs/
"""

from __future__ import annotations

import json
import math
import os
import tempfile
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional
import numpy as np
import pandas as pd

from vae_aug.config import PlatformConfig, REPO_ROOT, assert_training_enabled
from vae_aug.data.augmentation import build_deterministic_dataset, build_traditional_augmentation_layer
from vae_aug.data.dataset import create_stratified_splits, load_mnist_normalized
from vae_aug.evaluation.classification import compute_classification_metrics
from vae_aug.evaluation.statistics import (
    adjust_multiseed_paired_tests,
    aggregate_multiseed_scores,
    apply_holm_bonferroni,
    compare_multiseed_paired,
    paired_bootstrap_accuracy_delta_ci,
    run_mcnemar_test,
)
from vae_aug.generation.filtering import apply_filter_metadata, score_candidates_with_classifier
from vae_aug.generation.sampler import generate_class_conditioned_samples
from vae_aug.models.cnn import build_best_val_callbacks, build_cnn
from vae_aug.models.vae import build_vae
from vae_aug.logging_utils import get_logger
from vae_aug.registry.manager import (
    CrossProcessLock,
    create_new_run_dir,
    sha256_file,
    validate_run_prefix,
    write_json_atomic,
    write_registry_index,
)
from vae_aug.reproducibility import get_environment_snapshot, set_deterministic_seed

_LOGGER = get_logger("pipelines.runner")
SUPPORTED_VARIANTS = ("A", "B", "C", "D", "E")
MANIFEST_SCHEMA_VERSION = "1.2"


def _write_json_atomic(path: Path, payload: Dict[str, Any]) -> None:
    """Delegates to shared registry.manager.write_json_atomic while preserving patchability."""
    write_json_atomic(path, payload, replace_fn=os.replace)


def _checkpoint_entry(path: Path, role: str, repo_root: Path) -> Dict[str, Any]:
    """Computes final on-disk size and SHA-256 digest metadata for a saved checkpoint."""
    digest = sha256_file(path)
    return {
        "role": role,
        "path": path.relative_to(repo_root).as_posix() if repo_root in path.parents else str(path),
        "size_bytes": int(path.stat().st_size),
        "sha256": digest,
        "sha256_prefix": digest[:12],
    }


def _build_effective_config_snapshot(
    cfg: PlatformConfig,
    *,
    seed_list: List[int],
    variant_list: List[str],
    smoke_test: bool,
    vae_epochs: int,
    cnn_epochs: int,
    syn_per_class: int,
    batch_size: int,
    val_size: int,
    conf_thr: float,
    step_matched: bool,
    use_best_val_checkpoint: bool,
    use_full_pool: bool,
    balance_per_class: bool,
) -> Dict[str, Any]:
    """Serializes the exact effective configuration passed into this run (no machine paths)."""
    return {
        "random_seed": int(cfg.random_seed),
        "seeds": [int(s) for s in seed_list],
        "variants": list(variant_list),
        "smoke_test": bool(smoke_test),
        "enable_op_determinism": bool(cfg.enable_op_determinism),
        "dataset": {
            "image_shape": [int(d) for d in cfg.dataset.image_shape],
            "num_classes": int(cfg.dataset.num_classes),
            "val_size": int(val_size),
            "stratified": bool(cfg.dataset.stratified),
        },
        "vae": {
            "latent_dim": int(cfg.vae.latent_dim),
            "beta": float(cfg.vae.beta),
            "epochs": int(vae_epochs),
            "batch_size": int(cfg.vae.batch_size),
            "learning_rate": float(cfg.vae.learning_rate),
            "shuffle": bool(cfg.vae.shuffle),
        },
        "sampling": {
            "synthetic_per_class": int(syn_per_class),
            "noise_mean": float(cfg.sampling.noise_mean),
            "noise_stddev": float(cfg.sampling.noise_stddev),
            "use_full_pool": bool(use_full_pool),
            "legacy_pool_cap_per_class": int(cfg.sampling.legacy_pool_cap_per_class),
            "interpolation_steps": int(cfg.sampling.interpolation_steps),
        },
        "filtering": {
            "confidence_threshold": float(conf_thr),
            "require_label_match": bool(cfg.filtering.require_label_match),
            "balance_per_class": bool(balance_per_class),
        },
        "cnn": {
            "epochs": int(cnn_epochs),
            "batch_size": int(batch_size),
            "dropout_rate": float(cfg.cnn.dropout_rate),
            "optimizer": str(cfg.cnn.optimizer),
            "loss": str(cfg.cnn.loss),
            "use_best_val_checkpoint": bool(use_best_val_checkpoint),
            "step_matched": bool(step_matched),
        },
        "traditional_aug": {
            "rotation_factor": float(cfg.traditional_aug.rotation_factor),
            "translation_height_factor": float(cfg.traditional_aug.translation_height_factor),
            "translation_width_factor": float(cfg.traditional_aug.translation_width_factor),
            "zoom_factor": [float(cfg.traditional_aug.zoom_factor[0]), float(cfg.traditional_aug.zoom_factor[1])],
            "fill_mode": str(cfg.traditional_aug.fill_mode),
            "fill_value": float(cfg.traditional_aug.fill_value),
        },
        "statistics": {
            "mcnemar_exact": bool(cfg.statistics.mcnemar_exact),
            "significance_alpha": float(cfg.statistics.significance_alpha),
            "bootstrap_samples": int(200 if smoke_test else cfg.statistics.bootstrap_samples),
        },
    }


def _write_failure_manifest_safe(
    run_dir: Path,
    status: str,
    badge: str,
    exc: BaseException,
    smoke_test: bool,
    seed_list: List[int],
    variant_list: List[str],
    repo_root: Path,
) -> None:
    """Writes failed_manifest.json atomically ONLY when no completed manifest.json exists."""
    if (run_dir / "manifest.json").exists():
        return
    payload = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "status": status,
        "run_id": run_dir.name,
        "display_name": f"{status.title()} Run ({run_dir.name})",
        "source_dir": run_dir.relative_to(repo_root).as_posix() if repo_root in run_dir.parents else str(run_dir),
        "failed_at_utc": datetime.now(timezone.utc).isoformat(),
        "read_only": False,
        "is_archived": False,
        "smoke_test": bool(smoke_test),
        "integrity_badge": badge,
        "integrity_note": f"Run ended with {status} ({type(exc).__name__}: {exc})",
        "seeds": [int(s) for s in seed_list],
        "variants": list(variant_list),
        "error": {
            "type": type(exc).__name__,
            "message": str(exc),
            "traceback": traceback.format_exc(),
        },
    }
    try:
        _write_json_atomic(run_dir / "failed_manifest.json", payload)
        _LOGGER.warning("Recorded %s manifest for run %s (%s: %s)", status, run_dir.name, type(exc).__name__, exc)
    except Exception as persist_exc:
        # Never mask the original exception, but record the persistence failure visibly
        _LOGGER.exception(
            "Failed to persist %s manifest for run %s (%s: %s)",
            status,
            run_dir.name,
            type(persist_exc).__name__,
            persist_exc,
        )


def _validate_run_inputs(
    seed_list: List[int],
    variant_list: List[str],
    vae_epochs: int,
    cnn_epochs: int,
    syn_per_class: int,
    val_size: int,
    batch_size: int,
    conf_thr: float,
) -> None:
    if not seed_list:
        raise ValueError("seeds must not be empty; provide at least one integer seed.")
    if any(isinstance(s, bool) or not isinstance(s, (int, np.integer)) for s in seed_list):
        raise ValueError(f"All seeds must be integers, got {seed_list!r}.")
    if len(set(int(s) for s in seed_list)) != len(seed_list):
        raise ValueError(f"Duplicate seeds are not allowed (would collide on seed directories): {seed_list!r}.")

    if not variant_list:
        raise ValueError("variants must not be empty.")
    invalid = [v for v in variant_list if v not in SUPPORTED_VARIANTS]
    if invalid:
        raise ValueError(f"Unsupported variant(s): {invalid}. Supported variants: {list(SUPPORTED_VARIANTS)}.")
    if len(set(variant_list)) != len(variant_list):
        raise ValueError(f"Duplicate variants are not allowed: {variant_list!r}.")

    if vae_epochs <= 0:
        raise ValueError(f"vae_epochs must be positive, got {vae_epochs}.")
    if cnn_epochs <= 0:
        raise ValueError(f"cnn_epochs must be positive, got {cnn_epochs}.")
    if syn_per_class <= 0:
        raise ValueError(f"synthetic_per_class must be positive, got {syn_per_class}.")
    if val_size <= 0:
        raise ValueError(f"val_size must be positive, got {val_size}.")
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}.")
    if not (0.0 <= float(conf_thr) <= 1.0):
        raise ValueError(f"confidence_threshold must be within [0.0, 1.0], got {conf_thr}.")


def run_controlled_experiment(
    cfg: PlatformConfig,
    seeds: List[int] | None = None,
    variants: List[str] | None = None,
    run_prefix: str = "exp",
    runs_dir: Path | None = None,
    smoke_test: bool = False,
    step_matched: bool | None = None,
    use_best_val_checkpoint: bool | None = None,
    use_full_pool: bool | None = None,
    balance_per_class: bool | None = None,
    confidence_threshold: float | None = None,
    vae_epochs_override: int | None = None,
    cnn_epochs_override: int | None = None,
    synthetic_per_class_override: int | None = None,
    auto_index: bool = False,
    progress_cb: Optional[Callable[[str, float], None]] = None,
) -> Dict[str, Any]:
    """Executes a reproducible isolated experiment strictly under ``runs/<run_id>/``."""
    assert_training_enabled()
    target_runs_dir = Path(runs_dir) if runs_dir is not None else cfg.paths.runs_dir

    # Guardrail BEFORE creating any directories: never allow writing inside legacy outputs/
    legacy_resolved = cfg.paths.legacy_outputs_dir.resolve()
    target_resolved = target_runs_dir.resolve()
    if target_resolved == legacy_resolved or legacy_resolved in target_resolved.parents:
        raise PermissionError(f"Refusing to write inside frozen legacy directory: {target_runs_dir}")

    seed_list = [cfg.random_seed] if seeds is None else list(seeds)
    variant_list = list(SUPPORTED_VARIANTS) if variants is None else list(variants)
    do_step_matched = cfg.cnn.step_matched if step_matched is None else bool(step_matched)
    do_best_ckpt = cfg.cnn.use_best_val_checkpoint if use_best_val_checkpoint is None else bool(use_best_val_checkpoint)
    do_full_pool = cfg.sampling.use_full_pool if use_full_pool is None else bool(use_full_pool)
    do_balance = cfg.filtering.balance_per_class if balance_per_class is None else bool(balance_per_class)
    conf_thr = cfg.filtering.confidence_threshold if confidence_threshold is None else float(confidence_threshold)

    vae_epochs = 1 if smoke_test else (cfg.vae.epochs if vae_epochs_override is None else int(vae_epochs_override))
    cnn_epochs = 1 if smoke_test else (cfg.cnn.epochs if cnn_epochs_override is None else int(cnn_epochs_override))
    syn_per_class = 5 if smoke_test else (cfg.sampling.synthetic_per_class if synthetic_per_class_override is None else int(synthetic_per_class_override))
    batch_size = 64 if smoke_test else cfg.cnn.batch_size
    val_size = 100 if smoke_test else cfg.dataset.val_size

    safe_prefix = validate_run_prefix(run_prefix)
    _validate_run_inputs(
        seed_list=seed_list,
        variant_list=variant_list,
        vae_epochs=vae_epochs,
        cnn_epochs=cnn_epochs,
        syn_per_class=syn_per_class,
        val_size=val_size,
        batch_size=batch_size,
        conf_thr=conf_thr,
    )

    # Outer cross-process lock (strict order: .training.lock -> .index.lock)
    training_lock = CrossProcessLock(target_runs_dir / ".training.lock", timeout_seconds=0.0)
    with training_lock:
        return _execute_locked_experiment(
            cfg=cfg,
            target_runs_dir=target_runs_dir,
            safe_prefix=safe_prefix,
            seed_list=seed_list,
            variant_list=variant_list,
            smoke_test=smoke_test,
            do_step_matched=do_step_matched,
            do_best_ckpt=do_best_ckpt,
            do_full_pool=do_full_pool,
            do_balance=do_balance,
            conf_thr=conf_thr,
            vae_epochs=vae_epochs,
            cnn_epochs=cnn_epochs,
            syn_per_class=syn_per_class,
            batch_size=batch_size,
            val_size=val_size,
            auto_index=auto_index,
            progress_cb=progress_cb,
        )


def _execute_locked_experiment(
    *,
    cfg: PlatformConfig,
    target_runs_dir: Path,
    safe_prefix: str,
    seed_list: List[int],
    variant_list: List[str],
    smoke_test: bool,
    do_step_matched: bool,
    do_best_ckpt: bool,
    do_full_pool: bool,
    do_balance: bool,
    conf_thr: float,
    vae_epochs: int,
    cnn_epochs: int,
    syn_per_class: int,
    batch_size: int,
    val_size: int,
    auto_index: bool,
    progress_cb: Optional[Callable[[str, float], None]],
) -> Dict[str, Any]:
    run_dir = create_new_run_dir(target_runs_dir, prefix=safe_prefix, is_smoke=smoke_test)
    if (run_dir / "manifest.json").exists():
        raise FileExistsError(f"Completed manifest already exists and will not be overwritten: {run_dir / 'manifest.json'}")
    _LOGGER.info(
        "Starting run %s (smoke=%s, seeds=%s, variants=%s)",
        run_dir.name,
        smoke_test,
        seed_list,
        variant_list,
    )

    def _notify(msg: str, pct: float):
        if progress_cb:
            progress_cb(msg, pct)

    completed_manifest_written = False
    try:
        _notify("Loading MNIST dataset...", 0.05)
        (x_tr_full, y_tr_full), (x_te_full, y_te_full) = load_mnist_normalized()
        if smoke_test:
            x_tr_full, y_tr_full = x_tr_full[:600], y_tr_full[:600]
            x_te_full, y_te_full = x_te_full[:200], y_te_full[:200]

        if val_size >= len(x_tr_full):
            raise ValueError(
                f"val_size ({val_size}) must be strictly smaller than training pool size ({len(x_tr_full)})."
            )

        per_seed_results: Dict[str, Any] = {}
        variant_scores: Dict[str, List[float]] = {v: [] for v in variant_list}
        variant_f1s: Dict[str, List[float]] = {v: [] for v in variant_list}

        total_steps = len(seed_list) * (2 + len(variant_list))
        done_steps = 0

        last_split_meta: Dict[str, Any] = {}
        last_filter_summary: Dict[str, Any] = {}
        last_histories: Dict[str, Any] = {}
        last_determinism_status: Dict[str, Any] = {}
        effective_config = _build_effective_config_snapshot(
            cfg,
            seed_list=seed_list,
            variant_list=variant_list,
            smoke_test=smoke_test,
            vae_epochs=vae_epochs,
            cnn_epochs=cnn_epochs,
            syn_per_class=syn_per_class,
            batch_size=batch_size,
            val_size=val_size,
            conf_thr=conf_thr,
            step_matched=do_step_matched,
            use_best_val_checkpoint=do_best_ckpt,
            use_full_pool=do_full_pool,
            balance_per_class=do_balance,
        )

        for seed in seed_list:
            seed_dir = run_dir / "seeds" / f"seed_{seed}"
            if seed_dir.exists():
                raise FileExistsError(f"Seed directory already exists and will not be overwritten: {seed_dir}")

            last_determinism_status = set_deterministic_seed(seed, enable_op_determinism=cfg.enable_op_determinism)
            splits = create_stratified_splits(
                x_tr_full, y_tr_full, x_te_full, y_te_full,
                val_size=val_size,
                random_seed=seed,
                stratify=cfg.dataset.stratified,
            )
            x_train, y_train = splits["x_train"], splits["y_train"]
            x_val, y_val = splits["x_val"], splits["y_val"]
            x_test, y_test = splits["x_test"], splits["y_test"]
            last_split_meta = splits["metadata"]

            _notify(f"[Seed {seed}] Training VAE...", done_steps / total_steps)
            set_deterministic_seed(seed, enable_op_determinism=cfg.enable_op_determinism)
            vae, encoder, decoder = build_vae(
                latent_dim=cfg.vae.latent_dim,
                input_shape=cfg.dataset.image_shape,
                learning_rate=cfg.vae.learning_rate,
                beta=cfg.vae.beta,
            )
            vae_hist = vae.fit(
                x_train,
                epochs=vae_epochs,
                batch_size=min(cfg.vae.batch_size, len(x_train)),
                shuffle=cfg.vae.shuffle,
                verbose=0,
            )
            done_steps += 1

            _notify(f"[Seed {seed}] Generating synthetic pool...", done_steps / total_steps)
            syn_imgs, syn_lbls = generate_class_conditioned_samples(
                encoder=encoder,
                decoder=decoder,
                x_real=x_train,
                y_real=y_train,
                samples_per_class=syn_per_class,
                noise_stddev=cfg.sampling.noise_stddev,
                num_classes=cfg.dataset.num_classes,
                seed=seed,
                use_full_pool=do_full_pool,
                legacy_pool_cap=cfg.sampling.legacy_pool_cap_per_class,
            )

            seed_models_dir = seed_dir / "models"
            seed_data_dir = seed_dir / "data"
            seed_models_dir.mkdir(parents=True, exist_ok=False)
            seed_data_dir.mkdir(parents=True, exist_ok=False)

            seed_artifact_paths: Dict[str, Any] = {"models": {}, "data": {}}
            seed_checkpoints: Dict[str, Dict[str, Any]] = {}

            def _rel(p: Path) -> str:
                return p.relative_to(cfg.paths.repo_root).as_posix() if cfg.paths.repo_root in p.parents else str(p)

            # Reference baseline CNN used ONLY if filtering (Variant C or E) is requested
            ref_cnn = None
            filt_imgs, filt_lbls = syn_imgs, syn_lbls
            seed_filter_summary: Dict[str, Any] = {}
            scored_df: pd.DataFrame | None = None
            if any(v in variant_list for v in ["C", "E"]):
                set_deterministic_seed(seed, enable_op_determinism=cfg.enable_op_determinism)
                ref_cnn = build_cnn(
                    input_shape=cfg.dataset.image_shape,
                    num_classes=cfg.dataset.num_classes,
                    dropout_rate=cfg.cnn.dropout_rate,
                    optimizer=cfg.cnn.optimizer,
                    loss=cfg.cnn.loss,
                )
                cb = build_best_val_callbacks() if do_best_ckpt else []
                # M-3: Use identical deterministic tf.data shuffle pipeline as standalone Variant A
                ref_ds = build_deterministic_dataset(
                    x_real=x_train,
                    y_real=y_train,
                    batch_size=batch_size,
                    seed=seed,
                    aug_layer=None,
                    x_syn=None,
                    y_syn=None,
                    repeat=False,
                )
                ref_hist = ref_cnn.fit(
                    ref_ds,
                    epochs=cnn_epochs,
                    validation_data=(x_val, y_val),
                    shuffle=False,
                    callbacks=cb,
                    verbose=0,
                )
                scored_df = score_candidates_with_classifier(ref_cnn, syn_imgs, syn_lbls)
                filtered_df, seed_filter_summary = apply_filter_metadata(
                    scored_df,
                    confidence_threshold=conf_thr,
                    require_label_match=cfg.filtering.require_label_match,
                    balance_per_class=do_balance,
                    num_classes=cfg.dataset.num_classes,
                )
                mask = filtered_df["accepted"].values
                filt_imgs = syn_imgs[mask]
                filt_lbls = syn_lbls[mask]
                scored_df = filtered_df
                last_filter_summary = seed_filter_summary
            else:
                ref_hist = None
            done_steps += 1

            # Determine step budget if step_matched
            base_steps = int(math.ceil(len(x_train) / batch_size))
            seed_variant_metrics: Dict[str, Any] = {}
            seed_preds: Dict[str, np.ndarray] = {}
            seed_histories: Dict[str, Any] = {"vae": {k: [float(x) for x in v] for k, v in vae_hist.history.items()}}

            for v_key in variant_list:
                _notify(f"[Seed {seed}] Training Variant {v_key}...", done_steps / total_steps)
                set_deterministic_seed(seed, enable_op_determinism=cfg.enable_op_determinism)

                if v_key == "A" and ref_cnn is not None and ref_hist is not None:
                    model = ref_cnn
                    hist_dict = {k: [float(x) for x in v] for k, v in ref_hist.history.items()}
                    steps_used = base_steps
                else:
                    model = build_cnn(
                        input_shape=cfg.dataset.image_shape,
                        num_classes=cfg.dataset.num_classes,
                        dropout_rate=cfg.cnn.dropout_rate,
                        optimizer=cfg.cnn.optimizer,
                        loss=cfg.cnn.loss,
                    )
                    aug_layer = build_traditional_augmentation_layer(cfg.traditional_aug, seed=seed) if v_key in ("D", "E") else None
                    xs = syn_imgs if v_key == "B" else (filt_imgs if v_key in ("C", "E") else None)
                    ys = syn_lbls if v_key == "B" else (filt_lbls if v_key in ("C", "E") else None)
                    n_total = len(x_train) + (len(xs) if xs is not None else 0)
                    steps_used = base_steps if do_step_matched else int(math.ceil(n_total / batch_size))

                    ds = build_deterministic_dataset(
                        x_real=x_train,
                        y_real=y_train,
                        batch_size=batch_size,
                        seed=seed,
                        aug_layer=aug_layer,
                        x_syn=xs,
                        y_syn=ys,
                        repeat=do_step_matched,
                    )
                    cb = build_best_val_callbacks() if do_best_ckpt else []
                    # Explicit shuffle=False: ds is already deterministically shuffled via .shuffle()
                    hist = model.fit(
                        ds,
                        epochs=cnn_epochs,
                        steps_per_epoch=steps_used if do_step_matched else None,
                        validation_data=(x_val, y_val),
                        shuffle=False,
                        callbacks=cb,
                        verbose=0,
                    )
                    hist_dict = {k: [float(x) for x in v] for k, v in hist.history.items()}

                probs = model.predict(x_test, batch_size=256, verbose=0)
                preds = np.argmax(probs, axis=1).astype(np.int64)
                m = compute_classification_metrics(y_test, preds, num_classes=cfg.dataset.num_classes)
                m["steps_per_epoch"] = steps_used
                seed_variant_metrics[v_key] = m
                seed_preds[v_key] = preds
                seed_histories[v_key] = hist_dict
                variant_scores[v_key].append(m["accuracy_pct"])
                variant_f1s[v_key].append(m["macro_f1_pct"])

                # Save EVERY seed's models and predictions separately (never overwrite earlier seeds)
                s_model_path = seed_models_dir / f"variant_{v_key.lower()}.keras"
                s_pred_path = seed_data_dir / f"variant_{v_key.lower()}_preds.npy"
                model.save(s_model_path)
                np.save(s_pred_path, preds)
                role_name = f"variant_{v_key.lower()}"
                seed_artifact_paths["models"][role_name] = _rel(s_model_path)
                seed_checkpoints[role_name] = _checkpoint_entry(s_model_path, role_name, cfg.paths.repo_root)
                seed_artifact_paths["data"][f"{role_name}_preds"] = _rel(s_pred_path)

                if seed == seed_list[-1]:
                    model.save(run_dir / "models" / f"variant_{v_key.lower()}.keras")
                    np.save(run_dir / "data" / f"variant_{v_key.lower()}_preds.npy", preds)

                done_steps += 1

            # Statistical tests vs A for this seed
            seed_stats = []
            seed_mcnemar_rows = []
            if "A" in seed_preds:
                raw_ps = []
                base_acc = seed_variant_metrics["A"]["accuracy_pct"]
                base_f1 = seed_variant_metrics["A"]["macro_f1_pct"]
                for v_key in variant_list:
                    if v_key == "A":
                        continue
                    mcn = run_mcnemar_test(
                        seed_preds["A"], seed_preds[v_key], y_test,
                        exact=cfg.statistics.mcnemar_exact,
                        alpha=cfg.statistics.significance_alpha,
                    )
                    boot = paired_bootstrap_accuracy_delta_ci(
                        seed_preds["A"], seed_preds[v_key], y_test,
                        n_bootstrap=200 if smoke_test else cfg.statistics.bootstrap_samples,
                        seed=seed,
                    )
                    raw_ps.append(mcn["pvalue"])
                    seed_stats.append(
                        {
                            "comparison": f"Variant {v_key} vs A",
                            "variant": v_key,
                            "statistic": mcn["statistic"],
                            "raw_pvalue": mcn["pvalue"],
                            "engine": mcn["engine"],
                            "bootstrap_ci": boot,
                            "accuracy_delta_pp": round(float(seed_variant_metrics[v_key]["accuracy_pct"] - base_acc), 4),
                            "macro_f1_delta_pp": round(float(seed_variant_metrics[v_key]["macro_f1_pct"] - base_f1), 4),
                        }
                    )
                adj_ps, rej = apply_holm_bonferroni(raw_ps, alpha=cfg.statistics.significance_alpha)
                sig_col = f"Significant (alpha={cfg.statistics.significance_alpha:g})"
                for item, ap, r in zip(seed_stats, adj_ps, rej):
                    item["alpha"] = float(cfg.statistics.significance_alpha)
                    item["holm_adjusted_pvalue"] = ap
                    item["is_significant_holm"] = r
                    seed_mcnemar_rows.append(
                        {
                            "Comparison": item["comparison"],
                            "Accuracy Delta (pp)": f"{item['accuracy_delta_pp']:+.2f}",
                            "Macro F1 Delta (pp)": f"{item['macro_f1_delta_pp']:+.2f}",
                            "McNemar Statistic": item["statistic"],
                            "Raw p-value": f"{item['raw_pvalue']:.5f}",
                            "Holm Adjusted p-value": f"{ap:.5f}",
                            sig_col: "Yes" if r else "No",
                            "Bootstrap 95% CI (pp)": f"[{item['bootstrap_ci']['ci_low_pp']:+.2f}, {item['bootstrap_ci']['ci_high_pp']:+.2f}]",
                        }
                    )

            # Save per-seed VAE + candidate/test data separately
            s_enc = seed_models_dir / "vae_encoder.keras"
            s_dec = seed_models_dir / "vae_decoder.keras"
            s_syn_i = seed_data_dir / "synthetic_images.npy"
            s_syn_l = seed_data_dir / "synthetic_labels.npy"
            s_tst_l = seed_data_dir / "test_labels.npy"
            encoder.save(s_enc)
            decoder.save(s_dec)
            np.save(s_syn_i, syn_imgs)
            np.save(s_syn_l, syn_lbls)
            np.save(s_tst_l, y_test)
            seed_artifact_paths["models"]["vae_encoder"] = _rel(s_enc)
            seed_artifact_paths["models"]["vae_decoder"] = _rel(s_dec)
            seed_checkpoints["vae_encoder"] = _checkpoint_entry(s_enc, "vae_encoder", cfg.paths.repo_root)
            seed_checkpoints["vae_decoder"] = _checkpoint_entry(s_dec, "vae_decoder", cfg.paths.repo_root)
            seed_artifact_paths["data"]["all_candidate_images"] = _rel(s_syn_i)
            seed_artifact_paths["data"]["all_candidate_labels"] = _rel(s_syn_l)
            seed_artifact_paths["data"]["test_labels"] = _rel(s_tst_l)
            if scored_df is not None:
                s_meta = seed_data_dir / "candidate_metadata.csv"
                scored_df.to_csv(s_meta, index=False)
                seed_artifact_paths["data"]["candidate_metadata"] = _rel(s_meta)

            per_seed_results[str(seed)] = {
                "seed": int(seed),
                "determinism": last_determinism_status,
                "metrics": seed_variant_metrics,
                "histories": seed_histories,
                "stats_vs_a": seed_stats,
                "mcnemar_rows": seed_mcnemar_rows,
                "filtering_summary": seed_filter_summary,
                "artifact_paths": seed_artifact_paths,
                "checkpoints": seed_checkpoints,
            }
            last_histories = seed_histories

            if seed == seed_list[-1]:
                encoder.save(run_dir / "models" / "vae_encoder.keras")
                decoder.save(run_dir / "models" / "vae_decoder.keras")
                np.save(run_dir / "data" / "synthetic_images.npy", syn_imgs)
                np.save(run_dir / "data" / "synthetic_labels.npy", syn_lbls)
                np.save(run_dir / "data" / "test_labels.npy", y_test)
                if scored_df is not None:
                    scored_df.to_csv(run_dir / "data" / "candidate_metadata.csv", index=False)

        # Multi-seed aggregation
        summary_rows = []
        multiseed_stats = {}
        for v_key in variant_list:
            acc_agg = aggregate_multiseed_scores(variant_scores[v_key])
            f1_agg = aggregate_multiseed_scores(variant_f1s[v_key])
            row = {
                "Variant": v_key,
                "Seeds": len(seed_list),
                "Mean Test Accuracy (%)": round(acc_agg["mean"], 4),
                "Std Test Accuracy (%)": round(acc_agg["std"], 4),
                "CI Low (%)": round(acc_agg["ci_low"], 4),
                "CI High (%)": round(acc_agg["ci_high"], 4),
                "Mean Macro F1 (%)": round(f1_agg["mean"], 4),
            }
            summary_rows.append(row)
            if "A" in variant_scores and v_key != "A" and len(seed_list) > 1:
                multiseed_stats[f"{v_key}_vs_A"] = compare_multiseed_paired(
                    variant_scores["A"],
                    variant_scores[v_key],
                    alpha=cfg.statistics.significance_alpha,
                )

        if multiseed_stats:
            planned_vs_a = sum(1 for v in variant_list if v != "A")
            multiseed_stats = adjust_multiseed_paired_tests(
                multiseed_stats,
                alpha=cfg.statistics.significance_alpha,
                planned_family_size=planned_vs_a,
            )

        summary_df = pd.DataFrame(summary_rows)
        summary_df.to_csv(run_dir / "results" / "summary.csv", index=False)

        last_seed_key = str(seed_list[-1])
        last_seed_entry = per_seed_results[last_seed_key]
        canonical_data_files: Dict[str, str] = {}
        for p in sorted((run_dir / "data").iterdir()):
            if not p.is_file():
                continue
            rel_p = p.relative_to(cfg.paths.repo_root).as_posix() if cfg.paths.repo_root in p.parents else str(p)
            canonical_data_files[p.stem] = rel_p
            if p.name == "synthetic_images.npy":
                canonical_data_files["all_candidate_images"] = rel_p
            elif p.name == "synthetic_labels.npy":
                canonical_data_files["all_candidate_labels"] = rel_p

        if last_seed_entry["mcnemar_rows"]:
            pd.DataFrame(last_seed_entry["mcnemar_rows"]).to_csv(run_dir / "results" / "mcnemar_holm_comparison.csv", index=False)

        manifest = {
            "schema_version": MANIFEST_SCHEMA_VERSION,
            "status": "COMPLETED",
            "run_id": run_dir.name,
            "display_name": f"Platform Run ({run_dir.name})",
            "source_dir": run_dir.relative_to(cfg.paths.repo_root).as_posix() if cfg.paths.repo_root in run_dir.parents else str(run_dir),
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "read_only": False,
            "is_archived": False,
            "smoke_test": bool(smoke_test),
            "integrity_badge": "SMOKE_TEST" if smoke_test else ("MULTI_SEED_VERIFIED" if len(seed_list) > 1 else "SINGLE_SEED_PLATFORM"),
            "integrity_note": (
                f"Seeds={seed_list}, step_matched={do_step_matched}, best_val_ckpt={do_best_ckpt}, "
                f"full_pool={do_full_pool}, balanced_filter={do_balance}, conf_thr={conf_thr:.2f}, "
                f"alpha={cfg.statistics.significance_alpha:g}."
            ),
            "seed": seed_list[0] if len(seed_list) == 1 else seed_list,
            "seeds": [int(s) for s in seed_list],
            "top_level_models_seed": int(seed_list[-1]),
            "config": effective_config,
            "split_metadata": last_split_meta,
            "environment": get_environment_snapshot(determinism_status=last_determinism_status),
            "models": [
                _checkpoint_entry(p, p.stem, cfg.paths.repo_root)
                for p in sorted((run_dir / "models").glob("*.keras"))
            ],
            "data_files": canonical_data_files,
            "summary_rows": summary_rows,
            "mcnemar_rows": last_seed_entry["mcnemar_rows"],
            "detailed_metrics": {"metrics_by_variant": last_seed_entry["metrics"]},
            "histories": last_histories,
            "filtering_summary": last_filter_summary,
            "per_seed_results": per_seed_results,
            "multiseed_paired_tests": multiseed_stats,
        }
        _write_json_atomic(run_dir / "manifest.json", manifest)
        completed_manifest_written = True

    except KeyboardInterrupt as exc:
        if not completed_manifest_written:
            _write_failure_manifest_safe(
                run_dir=run_dir,
                status="INTERRUPTED",
                badge="INTERRUPTED_RUN",
                exc=exc,
                smoke_test=smoke_test,
                seed_list=seed_list,
                variant_list=variant_list,
                repo_root=cfg.paths.repo_root,
            )
        raise
    except Exception as exc:
        if not completed_manifest_written:
            _write_failure_manifest_safe(
                run_dir=run_dir,
                status="FAILED",
                badge="FAILED_RUN",
                exc=exc,
                smoke_test=smoke_test,
                seed_list=seed_list,
                variant_list=variant_list,
                repo_root=cfg.paths.repo_root,
            )
        raise

    # Post-completion operations: NEVER turn a valid COMPLETED run into FAILED
    index_error: str | None = None
    if auto_index:
        try:
            write_registry_index(repo_root=cfg.paths.repo_root)
        except Exception as idx_exc:
            index_error = f"{type(idx_exc).__name__}: {idx_exc}"
            _LOGGER.warning("Post-completion registry indexing failed for %s: %s", run_dir.name, index_error)

    try:
        _notify("Complete!", 1.0)
    except Exception as notify_exc:
        _LOGGER.warning(
            "Completion progress callback failed for %s (%s: %s)",
            run_dir.name,
            type(notify_exc).__name__,
            notify_exc,
        )

    _LOGGER.info("Completed run %s (schema=%s)", run_dir.name, MANIFEST_SCHEMA_VERSION)
    result: Dict[str, Any] = {"run_dir": run_dir, "manifest": manifest, "summary_df": summary_df}
    if index_error is not None:
        result["index_error"] = index_error
    return result
