"""Experiment A: Confidence-Based Filtering of VAE Synthetic Images.

Hypothesis / Goal:
The unconstrained VAE produces some ambiguous, blurry, or misaligned synthetic samples
that degrade classifier discriminability. By using the baseline CNN classifier as a
consistency proxy, we filter candidate synthetic images:
- Retain only samples where predicted_label == assigned_label AND softmax probability >= 0.80.
- Augment the real training set (54,000) solely with these high-confidence synthetic samples.
- Compare the filtered-augmented CNN against the baseline CNN under identical conditions.

IMPORTANT: The baseline classifier is only a proxy for label consistency and is NOT
ground-truth verification. It may reject valid but atypical handwritten digits.
"""

import json
from pathlib import Path
from typing import Dict, Any, Tuple, Optional, List
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

from config import (
    LATENT_DIM,
    VAE_EPOCHS,
    VAE_BATCH_SIZE,
    VAE_LEARNING_RATE,
    SYNTHETIC_PER_CLASS,
    SYNTHETIC_NOISE_STDDEV,
    NUM_CLASSES,
    CNN_EPOCHS,
    CNN_BATCH_SIZE,
    RANDOM_SEED,
    CORRECTED_OUTPUTS_DIR,
    CORRECTED_SMOKE_TEST_DIR,
    FILTERED_OUTPUTS_DIR,
    FILTERED_SMOKE_TEST_DIR,
    FILTER_CONFIDENCE_THRESHOLD,
    ensure_filtered_directories,
)
from models.vae import build_vae, Sampling
from models.cnn import build_cnn
from experiments.corrected_experiment import (
    set_reproducible_seed,
    get_corrected_data_splits,
    train_corrected_vae,
    generate_corrected_synthetic_data,
    train_corrected_cnn,
    plot_cnn_training_curves,
)
from evaluation.metrics import (
    compute_classification_metrics,
    plot_confusion_matrix,
    plot_accuracy_comparison,
    format_results_table,
)
from evaluation.statistical_tests import (
    run_mcnemar_test,
    print_mcnemar_summary,
)

FILTER_DISCLAIMER = (
    "Notice: The baseline CNN filter is only a proxy for label consistency and does not "
    "represent ground-truth verification. It may reject valid but unusual handwritten digits."
)


def load_or_train_filter_models(
    x_train_real: np.ndarray,
    y_train_real: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    smoke_test: bool = False,
    random_seed: int = RANDOM_SEED,
    verbose: int = 1,
) -> Tuple[tf.keras.Model, tf.keras.Model, tf.keras.Model, bool]:
    """Loads saved VAE encoder/decoder and baseline CNN from corrected experiment if available.

    If not available, trains them cleanly on x_train_real with reproducible seeds.
    Returns: (encoder, decoder, baseline_cnn, loaded_from_disk_flag)
    """
    # Prefer full corrected models if available to test real filtering dynamics
    if (CORRECTED_OUTPUTS_DIR / "models" / "vae_encoder.keras").is_file() and (
        CORRECTED_OUTPUTS_DIR / "models" / "baseline_cnn.keras"
    ).is_file():
        models_dir = CORRECTED_OUTPUTS_DIR / "models"
    elif smoke_test and (CORRECTED_SMOKE_TEST_DIR / "models" / "vae_encoder.keras").is_file():
        models_dir = CORRECTED_SMOKE_TEST_DIR / "models"
    else:
        models_dir = CORRECTED_OUTPUTS_DIR / "models"

    enc_path = models_dir / "vae_encoder.keras"
    dec_path = models_dir / "vae_decoder.keras"
    cnn_path = models_dir / "baseline_cnn.keras"

    loaded_from_disk = False

    if enc_path.is_file() and dec_path.is_file() and cnn_path.is_file():
        try:
            if verbose:
                print(f"[Model Loader] Found existing trained models in: {models_dir}")
                print(f"  - Loading VAE encoder: {enc_path.name}")
            encoder = tf.keras.models.load_model(
                enc_path, custom_objects={"Sampling": Sampling}
            )

            if verbose:
                print(f"  - Loading VAE decoder: {dec_path.name}")
            decoder = tf.keras.models.load_model(dec_path)

            if verbose:
                print(f"  - Loading Baseline CNN: {cnn_path.name}")
            baseline_cnn = tf.keras.models.load_model(cnn_path)

            # Verification pass with dummy data
            dummy_img = tf.zeros((1, 28, 28, 1))
            dummy_z = tf.zeros((1, LATENT_DIM))
            _, _, z_test = encoder(dummy_img)
            _ = decoder(dummy_z)
            _ = baseline_cnn(dummy_img)

            if verbose:
                print("[Model Loader] Verified model compatibility successfully.")
            loaded_from_disk = True
            return encoder, decoder, baseline_cnn, loaded_from_disk
        except Exception as e:
            if verbose:
                print(f"[Model Loader] Warning: Could not load saved models ({e}). Re-training...")

    # Fallback / self-contained training
    if verbose:
        print("[Model Loader] Training fresh VAE and Baseline CNN on real training data...")

    vae_epochs = 1 if smoke_test else VAE_EPOCHS
    cnn_epochs = 1 if smoke_test else CNN_EPOCHS
    batch_size = 64 if smoke_test else CNN_BATCH_SIZE

    _, encoder, decoder, _ = train_corrected_vae(
        x_train_real=x_train_real,
        epochs=vae_epochs,
        batch_size=batch_size,
        latent_dim=LATENT_DIM,
        learning_rate=VAE_LEARNING_RATE,
        random_seed=random_seed,
        verbose=verbose,
    )

    baseline_cnn, _ = train_corrected_cnn(
        x_train=x_train_real,
        y_train=y_train_real,
        x_val=x_val,
        y_val=y_val,
        model_name="Baseline CNN (Filter Reference)",
        epochs=cnn_epochs,
        batch_size=batch_size,
        random_seed=random_seed,
        verbose=verbose,
    )

    return encoder, decoder, baseline_cnn, loaded_from_disk


def filter_synthetic_candidates(
    baseline_cnn: tf.keras.Model,
    synthetic_candidates: np.ndarray,
    candidate_labels: np.ndarray,
    confidence_threshold: float = FILTER_CONFIDENCE_THRESHOLD,
    verbose: int = 1,
) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame, Dict[str, Any]]:
    """Applies confidence-based filtering to candidate synthetic images.

    Filter rule:
    - Retain candidate if (predicted_label == assigned_label) AND (softmax_prob >= confidence_threshold).

    Returns:
    - accepted_images: np.ndarray
    - accepted_labels: np.ndarray
    - metadata_df: pd.DataFrame with per-sample details
    - summary_stats: Dict[str, Any] with aggregate and per-class retention rates
    """
    total_candidates = len(synthetic_candidates)
    if verbose:
        print(f"\n[Filtering] Evaluating {total_candidates:,} candidate synthetic images...")
        print(f"[Filtering] Rule: predicted_label == assigned_label AND confidence >= {confidence_threshold:.2f}")

    # Compute softmax predictions
    probs = baseline_cnn.predict(synthetic_candidates, verbose=0)
    pred_labels = np.argmax(probs, axis=1)

    records = []
    accepted_indices = []

    for idx in range(total_candidates):
        assigned_lbl = int(candidate_labels[idx])
        pred_lbl = int(pred_labels[idx])
        assigned_conf = float(probs[idx, assigned_lbl])
        pred_conf = float(probs[idx, pred_lbl])

        is_label_match = (pred_lbl == assigned_lbl)
        is_high_conf = (assigned_conf >= confidence_threshold)
        is_accepted = is_label_match and is_high_conf

        if is_accepted:
            accepted_indices.append(idx)
            reason = "accepted"
        elif not is_label_match:
            reason = "label_mismatch"
        else:
            reason = "low_confidence"

        records.append({
            "candidate_index": idx,
            "assigned_label": assigned_lbl,
            "predicted_label": pred_lbl,
            "assigned_confidence": assigned_conf,
            "predicted_confidence": pred_conf,
            "label_matches": is_label_match,
            "accepted": is_accepted,
            "rejection_reason": reason,
        })

    metadata_df = pd.DataFrame(records)

    accepted_images = synthetic_candidates[accepted_indices]
    accepted_labels = candidate_labels[accepted_indices]

    total_accepted = int(len(accepted_indices))
    total_rejected = int(total_candidates - total_accepted)
    retention_rate_pct = float(total_accepted / total_candidates * 100.0) if total_candidates > 0 else 0.0
    rejection_rate_pct = float(100.0 - retention_rate_pct)

    # Per-class retention statistics
    per_class_stats = {}
    for digit in range(NUM_CLASSES):
        digit_df = metadata_df[metadata_df["assigned_label"] == digit]
        digit_total = len(digit_df)
        digit_accepted = int(digit_df["accepted"].sum())
        digit_rejected = int(digit_total - digit_accepted)
        digit_rate = float(digit_accepted / digit_total * 100.0) if digit_total > 0 else 0.0
        mean_conf = float(digit_df["assigned_confidence"].mean()) if digit_total > 0 else 0.0

        per_class_stats[str(digit)] = {
            "digit": digit,
            "candidates": digit_total,
            "accepted": digit_accepted,
            "rejected": digit_rejected,
            "retention_rate_pct": round(digit_rate, 2),
            "mean_assigned_confidence": round(mean_conf, 4),
        }

    summary_stats = {
        "total_candidates": total_candidates,
        "total_accepted": total_accepted,
        "total_rejected": total_rejected,
        "retention_rate_pct": round(retention_rate_pct, 2),
        "rejection_rate_pct": round(rejection_rate_pct, 2),
        "confidence_threshold": confidence_threshold,
        "per_class": per_class_stats,
        "disclaimer": FILTER_DISCLAIMER,
    }

    if verbose:
        print(f"[Filtering Complete] Accepted: {total_accepted:,}/{total_candidates:,} ({retention_rate_pct:.1f}%) | "
              f"Rejected: {total_rejected:,} ({rejection_rate_pct:.1f}%)")

    return accepted_images, accepted_labels, metadata_df, summary_stats


def plot_candidate_confusion_matrix_before_filter(
    candidate_labels: np.ndarray,
    predicted_labels: np.ndarray,
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """Plots assigned-label vs predicted-label confusion matrix before filtering."""
    cm = confusion_matrix(candidate_labels, predicted_labels, labels=list(range(NUM_CLASSES)))
    fig, ax = plt.subplots(figsize=(8, 8))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=range(NUM_CLASSES))
    disp.plot(cmap="Purples", values_format="d", ax=ax)
    ax.set_title("Assigned Label vs Baseline Predicted Label (Pre-Filter)")
    ax.set_xlabel("Baseline CNN Predicted Label")
    ax.set_ylabel("VAE Conditioning Assigned Label")
    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300)
    plt.close(fig)
    return fig


def plot_confidence_distribution(
    metadata_df: pd.DataFrame,
    threshold: float = FILTER_CONFIDENCE_THRESHOLD,
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """Plots histogram of assigned-label confidence distributions for accepted vs rejected."""
    fig, ax = plt.subplots(figsize=(9, 5))

    accepted_confs = metadata_df[metadata_df["accepted"]]["assigned_confidence"]
    rejected_confs = metadata_df[~metadata_df["accepted"]]["assigned_confidence"]

    bins = np.linspace(0.0, 1.0, 51)
    ax.hist(
        [accepted_confs, rejected_confs],
        bins=bins,
        stacked=True,
        color=["#2ecc71", "#e74c3c"],
        label=["Accepted (matches label & conf >= 0.80)", "Rejected (mismatch or conf < 0.80)"],
        edgecolor="black",
        alpha=0.85,
    )

    ax.axvline(
        threshold,
        color="black",
        linestyle="--",
        linewidth=2,
        label=f"Threshold ({threshold:.2f})",
    )
    ax.set_title("Distribution of Baseline CNN Softmax Confidence for Assigned Label")
    ax.set_xlabel("Softmax Probability for Assigned Class")
    ax.set_ylabel("Candidate Count")
    ax.legend(loc="upper left")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300)
    plt.close(fig)
    return fig


def plot_accepted_and_rejected_examples_grid(
    synthetic_candidates: np.ndarray,
    metadata_df: pd.DataFrame,
    num_samples_per_type: int = 10,
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """Plots a visual grid of accepted and rejected synthetic examples with metadata annotations."""
    accepted_rows = metadata_df[metadata_df["accepted"]].head(num_samples_per_type)
    rejected_rows = metadata_df[~metadata_df["accepted"]].head(num_samples_per_type)

    cols = max(len(accepted_rows), len(rejected_rows))
    if cols == 0:
        cols = 1

    fig, axes = plt.subplots(2, cols, figsize=(cols * 2.2, 5.0))
    if cols == 1:
        axes = np.expand_dims(axes, axis=1)

    # Row 0: Accepted
    for i, (_, row) in enumerate(accepted_rows.iterrows()):
        img = synthetic_candidates[int(row["candidate_index"])].squeeze()
        axes[0, i].imshow(img, cmap="gray")
        axes[0, i].set_title(
            f"✓ Class: {int(row['assigned_label'])}\nConf: {row['assigned_confidence']:.2f}",
            fontsize=8,
            color="green",
        )
        axes[0, i].axis("off")

    for i in range(len(accepted_rows), cols):
        axes[0, i].axis("off")

    # Row 1: Rejected
    for i, (_, row) in enumerate(rejected_rows.iterrows()):
        img = synthetic_candidates[int(row["candidate_index"])].squeeze()
        axes[1, i].imshow(img, cmap="gray")
        axes[1, i].set_title(
            f"✗ Assg: {int(row['assigned_label'])} | Pred: {int(row['predicted_label'])}\nConf: {row['assigned_confidence']:.2f}",
            fontsize=8,
            color="red",
        )
        axes[1, i].axis("off")

    for i in range(len(rejected_rows), cols):
        axes[1, i].axis("off")

    axes[0, 0].set_ylabel("Accepted", fontsize=12, color="green")
    axes[1, 0].set_ylabel("Rejected", fontsize=12, color="red")

    plt.suptitle("Sample Accepted vs Rejected VAE Synthetic Digits", fontsize=13)
    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300)
    plt.close(fig)
    return fig


def run_filtered_augmentation_experiment(
    smoke_test: bool = False,
    confidence_threshold: float = FILTER_CONFIDENCE_THRESHOLD,
    random_seed: int = RANDOM_SEED,
    verbose: int = 1,
) -> Dict[str, Any]:
    """Executes Experiment A: Confidence-Based Filtering of VAE Synthetic Images.

    Pipeline:
    1. Stratified 54k/6k train/val split (or small subset for smoke test).
    2. Loads saved VAE and baseline CNN from corrected experiment if available; verifies compatibility.
    3. Generates class-conditioned candidate images from 54,000 real train images only.
    4. Filters candidates: retains only samples with predicted_label == assigned_label and prob >= 0.80.
    5. Saves filtering reports, distributions, confusion matrix, metadata CSV, and preview grids.
    6. Trains two comparable CNNs under identical conditions:
       - Baseline CNN: 54,000 real images
       - Filtered-Augmented CNN: 54,000 real + accepted synthetic images (shuffled)
       Both validated on the exact same 6,000 real validation images.
    7. Evaluates both on untouched 10,000 test set and computes McNemar test.
    8. Saves all artifacts in outputs/filtered_experiment/ (or smoke_test/).
    """
    output_dir = FILTERED_SMOKE_TEST_DIR if smoke_test else FILTERED_OUTPUTS_DIR
    ensure_filtered_directories(output_dir)

    models_dir = output_dir / "models"
    data_dir = output_dir / "data"
    plots_dir = output_dir / "plots"
    results_dir = output_dir / "results"

    banner_tag = "SMOKE TEST" if smoke_test else "FULL RUN"
    print("\n" + "=" * 75)
    print(f"EXPERIMENT A: CONFIDENCE-BASED FILTERING OF VAE SYNTHETIC DATA [{banner_tag}]")
    print("=" * 75)
    print(f"[Notice] {FILTER_DISCLAIMER}")
    if smoke_test:
        print("[Notice] Running lightweight smoke test with reduced data & epochs.")
    print(f"[Notice] Outputs will be saved to: {output_dir}")
    print("=" * 75)

    # -------------------------------------------------------------------------
    # STEP 1: Data Splitting (Identical 54k/6k stratified split)
    # -------------------------------------------------------------------------
    print("\n[Step 1/7] Loading MNIST and performing stratified train/val split...")
    (x_train_real, y_train_real), (x_val, y_val), (x_test, y_test) = get_corrected_data_splits(
        random_seed=random_seed,
        val_size=6000,
        smoke_test=smoke_test,
    )
    print(f"  Real Training samples:   {len(x_train_real):,}")
    print(f"  Real Validation samples: {len(x_val):,}")
    print(f"  Untouched Test samples:  {len(x_test):,}")

    # -------------------------------------------------------------------------
    # STEP 2: Load or Train Filter Reference Models
    # -------------------------------------------------------------------------
    print("\n[Step 2/7] Loading reference VAE and Baseline CNN from corrected experiment...")
    encoder, decoder, ref_baseline_cnn, loaded_from_disk = load_or_train_filter_models(
        x_train_real=x_train_real,
        y_train_real=y_train_real,
        x_val=x_val,
        y_val=y_val,
        smoke_test=smoke_test,
        random_seed=random_seed,
        verbose=verbose,
    )

    # -------------------------------------------------------------------------
    # STEP 3: Generate Synthetic Candidates (Source: Real training data only)
    # -------------------------------------------------------------------------
    synthetic_per_class = 5 if smoke_test else SYNTHETIC_PER_CLASS
    total_candidates_target = NUM_CLASSES * synthetic_per_class

    print(f"\n[Step 3/7] Generating {total_candidates_target:,} candidate synthetic images ({synthetic_per_class}/class)...")
    synthetic_candidates, candidate_labels = generate_corrected_synthetic_data(
        encoder=encoder,
        decoder=decoder,
        x_train_real=x_train_real,
        y_train_real=y_train_real,
        synthetic_per_class=synthetic_per_class,
        noise_stddev=SYNTHETIC_NOISE_STDDEV,
        num_classes=NUM_CLASSES,
        random_seed=random_seed,
    )

    # -------------------------------------------------------------------------
    # STEP 4: Apply Confidence-Based Filtering
    # -------------------------------------------------------------------------
    print(f"\n[Step 4/7] Applying confidence filtering (threshold = {confidence_threshold:.2f})...")
    accepted_images, accepted_labels, metadata_df, filter_summary = filter_synthetic_candidates(
        baseline_cnn=ref_baseline_cnn,
        synthetic_candidates=synthetic_candidates,
        candidate_labels=candidate_labels,
        confidence_threshold=confidence_threshold,
        verbose=verbose,
    )

    # Print Per-Class Retention Summary Table
    print("\nPer-Class Synthetic Retention Breakdown:")
    per_class_df = pd.DataFrame(filter_summary["per_class"]).T[
        ["digit", "candidates", "accepted", "rejected", "retention_rate_pct", "mean_assigned_confidence"]
    ]
    print(per_class_df.to_string(index=False))

    # Save Filtering Visualizations
    plot_candidate_confusion_matrix_before_filter(
        candidate_labels=candidate_labels,
        predicted_labels=metadata_df["predicted_label"].values,
        save_path=plots_dir / "confusion_matrix_candidates_before_filter.png",
    )
    plot_confidence_distribution(
        metadata_df=metadata_df,
        threshold=confidence_threshold,
        save_path=plots_dir / "confidence_distribution.png",
    )
    plot_accepted_and_rejected_examples_grid(
        synthetic_candidates=synthetic_candidates,
        metadata_df=metadata_df,
        num_samples_per_type=10 if not smoke_test else 5,
        save_path=plots_dir / "accepted_vs_rejected_samples_grid.png",
    )

    # Save Filtering Data & Metadata
    metadata_df.to_csv(data_dir / "candidate_metadata.csv", index=False)
    np.save(data_dir / "all_candidate_images.npy", synthetic_candidates)
    np.save(data_dir / "all_candidate_labels.npy", candidate_labels)
    np.save(data_dir / "accepted_synthetic_images.npy", accepted_images)
    np.save(data_dir / "accepted_synthetic_labels.npy", accepted_labels)

    with open(results_dir / "filtering_summary.json", "w", encoding="utf-8") as f:
        json.dump(filter_summary, f, indent=4)

    # -------------------------------------------------------------------------
    # STEP 5: Train Controlled Baseline CNN
    # -------------------------------------------------------------------------
    cnn_epochs = 1 if smoke_test else CNN_EPOCHS
    cnn_batch_size = 64 if smoke_test else CNN_BATCH_SIZE

    print("\n[Step 5/7] Training Baseline CNN (Model A)...")
    baseline_cnn, baseline_history = train_corrected_cnn(
        x_train=x_train_real,
        y_train=y_train_real,
        x_val=x_val,
        y_val=y_val,
        model_name="Baseline CNN",
        epochs=cnn_epochs,
        batch_size=cnn_batch_size,
        random_seed=random_seed,
        verbose=verbose,
    )

    # -------------------------------------------------------------------------
    # STEP 6: Train Filtered-Augmented CNN
    # -------------------------------------------------------------------------
    print("\n[Step 6/7] Training Filtered-Augmented CNN (Model B: Real + Accepted Synthetic)...")
    if len(accepted_images) > 0:
        x_augmented = np.concatenate([x_train_real, accepted_images], axis=0)
        y_augmented = np.concatenate([y_train_real, accepted_labels], axis=0)

        # Shuffle images and labels together
        rng = np.random.RandomState(random_seed)
        perm = rng.permutation(len(x_augmented))
        x_augmented = x_augmented[perm]
        y_augmented = y_augmented[perm]
    else:
        print("[Warning] No synthetic samples passed the filter! Training on real data only.")
        x_augmented = x_train_real
        y_augmented = y_train_real

    augmented_cnn, augmented_history = train_corrected_cnn(
        x_train=x_augmented,
        y_train=y_augmented,
        x_val=x_val,
        y_val=y_val,
        model_name="Filtered-Augmented CNN",
        epochs=cnn_epochs,
        batch_size=cnn_batch_size,
        random_seed=random_seed,
        verbose=verbose,
    )

    # Plot Comparative Training Curves
    plot_cnn_training_curves(baseline_history, augmented_history, plots_dir / "cnn_training_curves.png")

    # -------------------------------------------------------------------------
    # STEP 7: Evaluation on Untouched Test Set & Statistical Testing
    # -------------------------------------------------------------------------
    print("\n[Step 7/7] Evaluating both models on untouched MNIST test set...")

    baseline_probs = baseline_cnn.predict(x_test, verbose=0)
    baseline_preds = np.argmax(baseline_probs, axis=1)

    augmented_probs = augmented_cnn.predict(x_test, verbose=0)
    augmented_preds = np.argmax(augmented_probs, axis=1)

    baseline_metrics = compute_classification_metrics(y_test, baseline_preds)
    augmented_metrics = compute_classification_metrics(y_test, augmented_preds)

    mcnemar_res = run_mcnemar_test(
        baseline_pred=baseline_preds,
        augmented_pred=augmented_preds,
        y_test=y_test,
        exact=True,
        alpha=0.05,
    )

    acc_diff_pp = augmented_metrics["accuracy_pct"] - baseline_metrics["accuracy_pct"]
    f1_diff_pp = augmented_metrics["macro_f1_pct"] - baseline_metrics["macro_f1_pct"]

    # Plots
    plot_accuracy_comparison(
        baseline_accuracy_pct=baseline_metrics["accuracy_pct"],
        augmented_accuracy_pct=augmented_metrics["accuracy_pct"],
        save_path=plots_dir / "baseline_vs_filtered_accuracy.png",
    )
    plot_confusion_matrix(
        y_true=y_test,
        y_pred=baseline_preds,
        title="Confusion Matrix - Baseline CNN (Filtered Experiment)",
        save_path=plots_dir / "confusion_matrix_baseline.png",
    )
    plot_confusion_matrix(
        y_true=y_test,
        y_pred=augmented_preds,
        title="Confusion Matrix - Filtered-Augmented CNN",
        save_path=plots_dir / "confusion_matrix_filtered_augmented.png",
    )

    # Format Summary Table
    summary_df = format_results_table(
        baseline_metrics=baseline_metrics,
        augmented_metrics=augmented_metrics,
        baseline_train_images=len(x_train_real),
        augmented_train_images=len(x_augmented),
        synthetic_images=len(accepted_images),
    )
    # Rename row for clarity
    summary_df["Model"] = summary_df["Model"].replace(
        {"VAE-Augmented CNN": "Filtered-Augmented CNN"}
    )

    # -------------------------------------------------------------------------
    # Save Artifacts
    # -------------------------------------------------------------------------
    print(f"\nSaving all artifacts to: {output_dir}")

    # Models
    baseline_cnn.save(models_dir / "baseline_cnn.keras")
    augmented_cnn.save(models_dir / "filtered_augmented_cnn.keras")
    encoder.save(models_dir / "vae_encoder.keras")
    decoder.save(models_dir / "vae_decoder.keras")

    # Predictions & Labels
    np.save(data_dir / "baseline_test_predictions.npy", baseline_preds)
    np.save(data_dir / "filtered_augmented_test_predictions.npy", augmented_preds)
    np.save(data_dir / "test_labels.npy", y_test)

    # Summaries & Configurations
    summary_df.to_csv(results_dir / "final_results_summary.csv", index=False)
    summary_df.to_csv(output_dir / "final_results_summary.csv", index=False)

    training_histories = {
        "baseline_cnn": baseline_history,
        "filtered_augmented_cnn": augmented_history,
    }
    with open(results_dir / "training_histories.json", "w", encoding="utf-8") as f:
        json.dump(training_histories, f, indent=4)

    experiment_config = {
        "experiment_name": "Experiment A: Confidence-Based Filtering of VAE Synthetic Images",
        "smoke_test": smoke_test,
        "status": "SMOKE_TEST_VERIFIED" if smoke_test else "COMPLETED_RUN",
        "random_seed": random_seed,
        "filter_disclaimer": FILTER_DISCLAIMER,
        "filter_configuration": {
            "confidence_threshold": confidence_threshold,
            "filter_rule": "predicted_label == assigned_label AND softmax_prob >= threshold",
            "proxy_classifier": "Baseline CNN (trained on 54k real images)",
            "total_candidates": int(total_candidates_target),
            "accepted_synthetic": int(len(accepted_images)),
            "rejected_synthetic": int(len(synthetic_candidates) - len(accepted_images)),
            "retention_rate_pct": float(filter_summary["retention_rate_pct"]),
        },
        "split_configuration": {
            "real_train_samples": len(x_train_real),
            "real_val_samples": len(x_val),
            "untouched_test_samples": len(x_test),
            "stratified": True,
            "validation_leakage_prevented": True,
        },
        "cnn_configuration": {
            "architecture": "Standard CNN (Conv32-Conv64-Dense128-Dropout0.3-Dense10)",
            "epochs": cnn_epochs,
            "batch_size": cnn_batch_size,
            "baseline_training_samples": len(x_train_real),
            "augmented_training_samples": len(x_augmented),
            "validation_data": f"Explicit ({len(x_val)} real images)",
            "validation_split_used": False,
            "augmented_dataset_shuffled": True,
            "comparable_initialization": True,
        },
        "metrics_summary": {
            "baseline": {
                "val_loss": float(baseline_history["val_loss"][-1]),
                "val_accuracy": float(baseline_history["val_accuracy"][-1]),
                "test_accuracy_pct": float(baseline_metrics["accuracy_pct"]),
                "macro_precision_pct": float(baseline_metrics["macro_precision_pct"]),
                "macro_recall_pct": float(baseline_metrics["macro_recall_pct"]),
                "macro_f1_pct": float(baseline_metrics["macro_f1_pct"]),
            },
            "filtered_augmented": {
                "val_loss": float(augmented_history["val_loss"][-1]),
                "val_accuracy": float(augmented_history["val_accuracy"][-1]),
                "test_accuracy_pct": float(augmented_metrics["accuracy_pct"]),
                "macro_precision_pct": float(augmented_metrics["macro_precision_pct"]),
                "macro_recall_pct": float(augmented_metrics["macro_recall_pct"]),
                "macro_f1_pct": float(augmented_metrics["macro_f1_pct"]),
            },
            "comparison": {
                "accuracy_difference_pp": float(acc_diff_pp),
                "macro_f1_difference_pp": float(f1_diff_pp),
                "mcnemar_statistic": float(mcnemar_res["statistic"]),
                "mcnemar_pvalue": float(mcnemar_res["pvalue"]),
                "is_statistically_significant": bool(mcnemar_res["is_significant"]),
                "significance_alpha": 0.05,
                "contingency_table": mcnemar_res["contingency_table"],
                "breakdown": mcnemar_res["breakdown"],
            },
        },
    }

    with open(results_dir / "experiment_config.json", "w", encoding="utf-8") as f:
        json.dump(experiment_config, f, indent=4)
    with open(output_dir / "experiment_config.json", "w", encoding="utf-8") as f:
        json.dump(experiment_config, f, indent=4)

    detailed_metrics = {
        "baseline_metrics": {k: v for k, v in baseline_metrics.items() if k != "classification_report_dict"},
        "filtered_augmented_metrics": {k: v for k, v in augmented_metrics.items() if k != "classification_report_dict"},
        "mcnemar_result": mcnemar_res,
        "deltas": {
            "accuracy_difference_pp": acc_diff_pp,
            "macro_f1_difference_pp": f1_diff_pp,
        },
        "filtering_summary": filter_summary,
    }
    with open(results_dir / "filtered_metrics.json", "w", encoding="utf-8") as f:
        json.dump(detailed_metrics, f, indent=4)

    # -------------------------------------------------------------------------
    # Display Summary
    # -------------------------------------------------------------------------
    print("\n" + "=" * 75)
    print("EXPERIMENTAL RESULTS TABLE - EXPERIMENT A")
    print("=" * 75)
    print(summary_df.round(2).to_string(index=False))

    print("\n" + "-" * 50)
    print_mcnemar_summary(mcnemar_res)
    print("-" * 50)
    print(f"Baseline Accuracy:           {baseline_metrics['accuracy_pct']:.2f}%")
    print(f"Filtered-Augmented Accuracy: {augmented_metrics['accuracy_pct']:.2f}%")
    print(f"Accuracy Delta:              {acc_diff_pp:+.2f} percentage points")
    print(f"Macro F1 Delta:              {f1_diff_pp:+.2f} percentage points")
    print("-" * 50)

    if smoke_test:
        print("\n" + "*" * 75)
        print("*** [SMOKE TEST ONLY - NOT FINAL EXPERIMENTAL RESULTS] ***")
        print(f"*** Verified in: {output_dir}")
        print("*" * 75 + "\n")
    else:
        print(f"\nAll filtered experiment artifacts saved in: {output_dir}\n")

    return {
        "output_dir": output_dir,
        "summary_table": summary_df,
        "baseline_metrics": baseline_metrics,
        "augmented_metrics": augmented_metrics,
        "mcnemar_res": mcnemar_res,
        "filter_summary": filter_summary,
        "experiment_config": experiment_config,
    }
