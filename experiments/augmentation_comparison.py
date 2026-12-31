"""Experiment B: Controlled Comparison of Data Augmentation Strategies.

Research Objective:
Investigate whether VAE-generated synthetic images improve MNIST classification performance
compared with a real-data baseline and traditional image augmentation, and whether
confidence-based filtering improves the usefulness of generated samples.

Five Experimental Variants:
- Variant A: Real-data baseline (54,000 real images)
- Variant B: Unfiltered VAE augmentation (54,000 real + 5,000 unfiltered synthetic candidates)
- Variant C: Filtered VAE augmentation (54,000 real + ~3,985 confidence-filtered synthetic samples)
- Variant D: Traditional augmentation (54,000 real images with rotations, translations, zoom)
- Variant E: Combined augmentation (54,000 real with traditional aug + accepted VAE synthetic samples)

All variants are trained using the shared CNN architecture from models/cnn.py under
strictly identical optimizer, learning rate, batch size, epoch schedule, and validation conditions.
Statistical hypothesis testing is conducted against Variant A via McNemar's exact test with
Holm-Bonferroni correction for family-wise error rate control.
"""

import json
from pathlib import Path
from typing import Dict, Any, Tuple, Optional, List
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

from config import (
    CNN_EPOCHS,
    CNN_BATCH_SIZE,
    RANDOM_SEED,
    NUM_CLASSES,
    IMAGE_SHAPE,
    FILTERED_OUTPUTS_DIR,
    FILTERED_SMOKE_TEST_DIR,
    EXPERIMENT_B_OUTPUTS_DIR,
    EXPERIMENT_B_SMOKE_TEST_DIR,
    ensure_experiment_b_directories,
)
from models.cnn import build_cnn
from experiments.corrected_experiment import (
    set_reproducible_seed,
    get_corrected_data_splits,
)
from evaluation.statistical_tests import run_mcnemar_test, print_mcnemar_summary
from evaluation.metrics import plot_confusion_matrix

VARIANT_NAMES = {
    "A": "Variant A (Real Baseline)",
    "B": "Variant B (Unfiltered VAE)",
    "C": "Variant C (Filtered VAE)",
    "D": "Variant D (Traditional Aug)",
    "E": "Variant E (Combined Aug)",
}


def apply_holm_bonferroni(
    raw_pvalues: List[float],
    alpha: float = 0.05,
) -> Tuple[List[float], List[bool]]:
    """Applies the Holm-Bonferroni step-down procedure to control FWER for multiple comparisons."""
    try:
        from statsmodels.stats.multitest import multipletests
        reject, p_adjusted, _, _ = multipletests(raw_pvalues, alpha=alpha, method="holm")
        return [float(p) for p in p_adjusted], [bool(r) for r in reject]
    except ImportError:
        m = len(raw_pvalues)
        indexed = sorted(enumerate(raw_pvalues), key=lambda x: x[1])
        adj = [0.0] * m
        cur_max = 0.0
        for rank, (orig_idx, p) in enumerate(indexed):
            multiplier = m - rank
            val = min(1.0, p * multiplier)
            cur_max = max(cur_max, val)
            adj[orig_idx] = cur_max
        reject = [p_adj < alpha for p_adj in adj]
        return adj, reject


def load_and_verify_candidate_provenance(
    smoke_test: bool = False,
    verbose: int = 1,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, pd.DataFrame]:
    """Loads and verifies the provenance of unfiltered and filtered synthetic candidates.

    Verifies:
    1. Unfiltered candidate pool exists and contains expected shape.
    2. Filtered samples exist and are an exact subset of the candidate pool.
    3. Metadata records match the candidate pool length and acceptance flags.

    Raises RuntimeError if provenance cannot be established.
    """
    data_dir = (
        FILTERED_SMOKE_TEST_DIR / "data" if smoke_test else FILTERED_OUTPUTS_DIR / "data"
    )

    unfiltered_img_path = data_dir / "all_candidate_images.npy"
    unfiltered_lbl_path = data_dir / "all_candidate_labels.npy"
    filtered_img_path = data_dir / "accepted_synthetic_images.npy"
    filtered_lbl_path = data_dir / "accepted_synthetic_labels.npy"
    metadata_csv_path = data_dir / "candidate_metadata.csv"

    required_files = [
        unfiltered_img_path,
        unfiltered_lbl_path,
        filtered_img_path,
        filtered_lbl_path,
        metadata_csv_path,
    ]

    for rf in required_files:
        if not rf.is_file():
            raise FileNotFoundError(
                f"[Provenance Error] Required artifact missing: {rf}. "
                "Experiment A candidate files must be generated first."
            )

    if verbose:
        print(f"\n[Provenance Check] Loading synthetic candidates from: {data_dir}")

    unfiltered_images = np.load(unfiltered_img_path)
    unfiltered_labels = np.load(unfiltered_lbl_path)
    filtered_images = np.load(filtered_img_path)
    filtered_labels = np.load(filtered_lbl_path)
    metadata_df = pd.read_csv(metadata_csv_path)

    # Validate provenance consistency
    if len(unfiltered_images) != len(unfiltered_labels) or len(unfiltered_images) != len(metadata_df):
        raise ValueError(
            f"[Provenance Error] Inconsistent candidate lengths: images={len(unfiltered_images)}, "
            f"labels={len(unfiltered_labels)}, metadata={len(metadata_df)}"
        )

    accepted_mask = metadata_df["accepted"].values
    expected_accepted_count = int(accepted_mask.sum())

    if len(filtered_images) != expected_accepted_count or len(filtered_labels) != expected_accepted_count:
        raise ValueError(
            f"[Provenance Error] Accepted sample count mismatch: metadata specifies "
            f"{expected_accepted_count}, but filtered arrays contain {len(filtered_images)} images"
        )

    # Verify that filtered_images is the exact indexed subset of unfiltered_images
    if expected_accepted_count > 0:
        subset_match = np.allclose(unfiltered_images[accepted_mask], filtered_images)
        if not subset_match:
            raise RuntimeError(
                "[Provenance Error] Filtered synthetic images are NOT an exact subset "
                "of the unfiltered candidate pool!"
            )
        labels_match = np.array_equal(unfiltered_labels[accepted_mask], filtered_labels)
        if not labels_match:
            raise RuntimeError(
                "[Provenance Error] Filtered synthetic labels do not match metadata accepted labels!"
            )

    if verbose:
        print("[Provenance Check] SUCCESS:")
        print(f"  - Unfiltered candidate images: {unfiltered_images.shape} (dtype: {unfiltered_images.dtype})")
        print(f"  - Unfiltered candidate labels: {unfiltered_labels.shape} (classes 0-9: {np.unique(unfiltered_labels).tolist()})")
        print(f"  - Accepted synthetic images:   {filtered_images.shape} (subset match: verified)")
        print(f"  - Accepted synthetic labels:   {filtered_labels.shape} (accepted rate: {len(filtered_images)/len(unfiltered_images)*100:.1f}%)")

    return unfiltered_images, unfiltered_labels, filtered_images, filtered_labels, metadata_df


def build_traditional_augmentation_pipeline(
    random_seed: int = RANDOM_SEED,
) -> tf.keras.Sequential:
    """Creates reproducible, label-preserving traditional augmentation pipeline for MNIST digits.

    Transformations:
    - RandomRotation: factor 0.03 (approx +/- 10.8 degrees)
    - RandomTranslation: height/width factor 0.08 (approx +/- 2.2 pixels)
    - RandomZoom: height/width factor (-0.05, 0.05) (approx +/- 5%)
    - Fill mode: constant 0.0 (black background)
    - NO horizontal/vertical flips (flips alter handwritten digit identities such as 6/9, 2, 3, 7)
    """
    return tf.keras.Sequential([
        tf.keras.layers.RandomRotation(
            factor=0.03,
            fill_mode="constant",
            fill_value=0.0,
            seed=random_seed,
            name="random_rotation",
        ),
        tf.keras.layers.RandomTranslation(
            height_factor=0.08,
            width_factor=0.08,
            fill_mode="constant",
            fill_value=0.0,
            seed=random_seed + 1,
            name="random_translation",
        ),
        tf.keras.layers.RandomZoom(
            height_factor=(-0.05, 0.05),
            width_factor=(-0.05, 0.05),
            fill_mode="constant",
            fill_value=0.0,
            seed=random_seed + 2,
            name="random_zoom",
        ),
    ], name="traditional_augmentation_pipeline")


def save_augmentation_preview(
    x_train_real: np.ndarray,
    aug_pipeline: tf.keras.Sequential,
    num_samples: int = 10,
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """Visualizes original vs traditionally augmented images to verify transformation conservatism."""
    sample_imgs = x_train_real[:num_samples]
    aug_imgs = aug_pipeline(sample_imgs, training=True).numpy()

    fig, axes = plt.subplots(2, num_samples, figsize=(num_samples * 1.5, 3.5))
    for i in range(num_samples):
        axes[0, i].imshow(sample_imgs[i].squeeze(), cmap="gray")
        axes[0, i].set_title(f"Original {i}", fontsize=9)
        axes[0, i].axis("off")

        axes[1, i].imshow(aug_imgs[i].squeeze(), cmap="gray")
        axes[1, i].set_title(f"Augmented {i}", fontsize=9)
        axes[1, i].axis("off")

    axes[0, 0].set_ylabel("Original", fontsize=11)
    axes[1, 0].set_ylabel("Trad. Aug", fontsize=11)
    plt.suptitle("Label-Preserving Traditional Image Augmentation Preview", fontsize=12)
    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300)
    plt.close(fig)
    return fig


def train_classifier_variant(
    variant_key: str,
    variant_name: str,
    train_data: Any,
    x_val: np.ndarray,
    y_val: np.ndarray,
    epochs: int,
    batch_size: int,
    nominal_samples: int,
    steps_per_epoch: int,
    random_seed: int = RANDOM_SEED,
    verbose: int = 1,
) -> Tuple[tf.keras.Model, Dict[str, list]]:
    """Trains a CNN classifier under strict initialization and architectural parity."""
    set_reproducible_seed(random_seed)
    model = build_cnn()

    if verbose:
        print("\n" + "=" * 70)
        print(f"Training {variant_name}")
        print(f"  Nominal samples: {nominal_samples:,} | Batch size: {batch_size} | Steps/epoch: {steps_per_epoch}")
        print(f"  Epochs: {epochs} | Explicit validation samples: {len(x_val):,}")
        print("=" * 70)

    if isinstance(train_data, tf.data.Dataset):
        history = model.fit(
            train_data,
            epochs=epochs,
            validation_data=(x_val, y_val),
            verbose=verbose,
        )
    else:
        x_tr, y_tr = train_data
        history = model.fit(
            x_tr,
            y_tr,
            epochs=epochs,
            batch_size=batch_size,
            validation_data=(x_val, y_val),
            shuffle=True,
            verbose=verbose,
        )

    history_dict = {k: [float(val) for val in vals] for k, vals in history.history.items()}
    return model, history_dict


def compute_comprehensive_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    digits: int = 4,
) -> Dict[str, Any]:
    """Computes overall and per-class classification metrics."""
    acc = float(accuracy_score(y_true, y_pred))
    macro_prec = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    macro_rec = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))

    report_str = classification_report(y_true, y_pred, digits=digits, zero_division=0)
    report_dict = classification_report(y_true, y_pred, digits=digits, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(NUM_CLASSES)))

    # Per-class metrics breakdown
    per_class = {}
    for d in range(NUM_CLASSES):
        d_str = str(d)
        if d_str in report_dict:
            per_class[d_str] = {
                "precision_pct": float(report_dict[d_str]["precision"] * 100.0),
                "recall_pct": float(report_dict[d_str]["recall"] * 100.0),
                "f1_pct": float(report_dict[d_str]["f1-score"] * 100.0),
                "support": int(report_dict[d_str]["support"]),
            }

    return {
        "accuracy": acc,
        "accuracy_pct": acc * 100.0,
        "macro_precision_pct": macro_prec * 100.0,
        "macro_recall_pct": macro_rec * 100.0,
        "macro_f1_pct": macro_f1 * 100.0,
        "classification_report": report_str,
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }


def plot_combined_training_curves(
    histories: Dict[str, Dict[str, list]],
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """Plots training and validation loss & accuracy curves across all 5 variants."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    colors = {"A": "#3498db", "B": "#e67e22", "C": "#2ecc71", "D": "#9b59b6", "E": "#e74c3c"}

    for key, hist in histories.items():
        vname = VARIANT_NAMES[key]
        epochs = range(1, len(hist.get("loss", [])) + 1)
        c = colors.get(key, "black")

        # Loss
        axes[0].plot(epochs, hist.get("loss", []), color=c, linestyle="-", label=f"{key} (Train Loss)")
        axes[0].plot(epochs, hist.get("val_loss", []), color=c, linestyle="--", alpha=0.7, label=f"{key} (Val Loss)")

        # Accuracy
        axes[1].plot(epochs, [a * 100.0 for a in hist.get("accuracy", [])], color=c, linestyle="-", label=f"{key} (Train Acc)")
        axes[1].plot(epochs, [a * 100.0 for a in hist.get("val_accuracy", [])], color=c, linestyle="--", alpha=0.7, label=f"{key} (Val Acc)")

    axes[0].set_title("Training & Validation Loss Across Variants", fontsize=13)
    axes[0].set_xlabel("Epoch", fontsize=11)
    axes[0].set_ylabel("Loss", fontsize=11)
    axes[0].legend(fontsize=8, loc="upper right")
    axes[0].grid(True, alpha=0.3)

    axes[1].set_title("Training & Validation Accuracy Across Variants", fontsize=13)
    axes[1].set_xlabel("Epoch", fontsize=11)
    axes[1].set_ylabel("Accuracy (%)", fontsize=11)
    axes[1].legend(fontsize=8, loc="lower right")
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300)
    plt.close(fig)
    return fig


def plot_variant_accuracy_comparison(
    metrics_summary: Dict[str, Dict[str, Any]],
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """Plots comparative test accuracy bar chart with percentage labels."""
    variants = list(metrics_summary.keys())
    labels = [f"Variant {k}\n{VARIANT_NAMES[k].split('(')[1].replace(')', '')}" for k in variants]
    accuracies = [metrics_summary[k]["accuracy_pct"] for k in variants]

    fig, ax = plt.subplots(figsize=(10, 6))
    bar_colors = ["#3498db", "#e67e22", "#2ecc71", "#9b59b6", "#e74c3c"]
    bars = ax.bar(labels, accuracies, color=bar_colors[:len(variants)], edgecolor="black", width=0.6)

    min_acc = min(accuracies)
    max_acc = max(accuracies)
    y_lower = max(0.0, np.floor(min_acc - 0.5))
    y_upper = min(100.0, np.ceil(max_acc + 0.5))
    ax.set_ylim(y_lower, y_upper)
    ax.set_ylabel("Test Accuracy (%)", fontsize=12)
    ax.set_title("Experiment B: Test Accuracy Across Augmentation Variants", fontsize=13)
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    for bar, acc in zip(bars, accuracies):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            acc + (y_upper - y_lower) * 0.02,
            f"{acc:.2f}%",
            ha="center",
            va="bottom",
            fontweight="bold",
            fontsize=10,
        )

    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300)
    plt.close(fig)
    return fig


def plot_all_confusion_matrices_grid(
    cm_dict: Dict[str, np.ndarray],
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """Plots all 5 confusion matrices in a unified 1x5 or 2x3 grid."""
    fig, axes = plt.subplots(1, 5, figsize=(25, 5))

    for idx, (k, cm) in enumerate(cm_dict.items()):
        disp = ConfusionMatrixDisplay(confusion_matrix=np.array(cm), display_labels=range(NUM_CLASSES))
        disp.plot(cmap="Blues", values_format="d", ax=axes[idx], colorbar=False)
        axes[idx].set_title(VARIANT_NAMES[k], fontsize=10)

    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300)
    plt.close(fig)
    return fig


def run_augmentation_comparison_experiment(
    smoke_test: bool = False,
    random_seed: int = RANDOM_SEED,
    verbose: int = 1,
) -> Dict[str, Any]:
    """Executes Experiment B: Controlled Comparison of 5 Augmentation Strategies.

    Variants:
      A. Real-data baseline (54,000 real images)
      B. Unfiltered VAE augmentation (54,000 real + 5,000 unfiltered synthetic)
      C. Filtered VAE augmentation (54,000 real + ~3,985 confidence-filtered synthetic)
      D. Traditional augmentation (54,000 real images with rotations, translations, zoom)
      E. Combined augmentation (54,000 real with traditional aug + accepted VAE synthetic)
    """
    output_dir = EXPERIMENT_B_SMOKE_TEST_DIR if smoke_test else EXPERIMENT_B_OUTPUTS_DIR
    ensure_experiment_b_directories(output_dir)

    models_dir = output_dir / "models"
    data_dir = output_dir / "data"
    plots_dir = output_dir / "plots"
    results_dir = output_dir / "results"

    banner_tag = "SMOKE TEST" if smoke_test else "FULL RUN"
    print("\n" + "=" * 80)
    print(f"EXPERIMENT B: CONTROLLED COMPARISON OF DATA AUGMENTATION STRATEGIES [{banner_tag}]")
    print("=" * 80)
    if smoke_test:
        print("[Notice] Running lightweight smoke test with reduced data & epochs.")
    print(f"[Notice] Outputs will be saved strictly to: {output_dir}")
    print("=" * 80)

    # -------------------------------------------------------------------------
    # STEP 1: Reproducible Stratified Split (Identical 54k/6k real data)
    # -------------------------------------------------------------------------
    print("\n[Step 1/6] Loading MNIST and verifying stratified split...")
    (x_train_real, y_train_real), (x_val, y_val), (x_test, y_test) = get_corrected_data_splits(
        random_seed=random_seed,
        val_size=6000,
        smoke_test=smoke_test,
    )
    print(f"  Real Training set:   {len(x_train_real):,} samples")
    print(f"  Real Validation set: {len(x_val):,} samples")
    print(f"  Untouched Test set:  {len(x_test):,} samples")

    # -------------------------------------------------------------------------
    # STEP 2: Load and Verify Synthetic Candidates Provenance
    # -------------------------------------------------------------------------
    print("\n[Step 2/6] Loading synthetic candidate arrays and verifying provenance...")
    (
        unfiltered_images,
        unfiltered_labels,
        filtered_images,
        filtered_labels,
        metadata_df,
    ) = load_and_verify_candidate_provenance(smoke_test=smoke_test, verbose=verbose)

    # -------------------------------------------------------------------------
    # STEP 3: Setup Traditional Augmentation Pipeline
    # -------------------------------------------------------------------------
    print("\n[Step 3/6] Setting up traditional image augmentation pipeline...")
    trad_aug_pipeline = build_traditional_augmentation_pipeline(random_seed=random_seed)
    save_augmentation_preview(
        x_train_real=x_train_real,
        aug_pipeline=trad_aug_pipeline,
        num_samples=10 if not smoke_test else 5,
        save_path=plots_dir / "traditional_augmentation_samples.png",
    )

    # Hyperparameters
    epochs = 1 if smoke_test else CNN_EPOCHS
    batch_size = 64 if smoke_test else CNN_BATCH_SIZE

    # Prepare datasets for all 5 variants
    # Ensure label types match across real and synthetic datasets
    y_train_real = y_train_real.astype(np.int64)
    unfiltered_labels = unfiltered_labels.astype(np.int64)
    filtered_labels = filtered_labels.astype(np.int64)
    y_val = y_val.astype(np.int64)
    y_test = y_test.astype(np.int64)

    # Variant A: Real data only
    train_data_a = (x_train_real, y_train_real)
    samples_a = len(x_train_real)
    steps_a = int(np.ceil(samples_a / batch_size))

    # Variant B: Real + Unfiltered VAE
    x_train_b = np.concatenate([x_train_real, unfiltered_images], axis=0)
    y_train_b = np.concatenate([y_train_real, unfiltered_labels], axis=0)
    rng_b = np.random.RandomState(random_seed)
    perm_b = rng_b.permutation(len(x_train_b))
    train_data_b = (x_train_b[perm_b], y_train_b[perm_b])
    samples_b = len(x_train_b)
    steps_b = int(np.ceil(samples_b / batch_size))

    # Variant C: Real + Filtered VAE
    x_train_c = np.concatenate([x_train_real, filtered_images], axis=0)
    y_train_c = np.concatenate([y_train_real, filtered_labels], axis=0)
    rng_c = np.random.RandomState(random_seed)
    perm_c = rng_c.permutation(len(x_train_c))
    train_data_c = (x_train_c[perm_c], y_train_c[perm_c])
    samples_c = len(x_train_c)
    steps_c = int(np.ceil(samples_c / batch_size))

    # Variant D: Traditional Augmentation on Real Data (tf.data.Dataset)
    ds_d = (
        tf.data.Dataset.from_tensor_slices((x_train_real, y_train_real))
        .shuffle(buffer_size=len(x_train_real), seed=random_seed)
        .batch(batch_size)
        .map(
            lambda x, y: (trad_aug_pipeline(x, training=True), y),
            num_parallel_calls=tf.data.AUTOTUNE,
        )
        .prefetch(tf.data.AUTOTUNE)
    )
    train_data_d = ds_d
    samples_d = len(x_train_real)
    steps_d = int(np.ceil(samples_d / batch_size))

    # Variant E: Combined Augmentation (Real trad-augmented + Accepted VAE synthetic)
    # Notice: transformations are applied to real training images, while accepted synthetic samples are included as additional training examples
    is_syn_real = np.zeros(len(x_train_real), dtype=bool)
    is_syn_filtered = np.ones(len(filtered_images), dtype=bool)

    ds_real_tagged = tf.data.Dataset.from_tensor_slices((x_train_real, y_train_real, is_syn_real))
    ds_syn_tagged = tf.data.Dataset.from_tensor_slices((filtered_images, filtered_labels, is_syn_filtered))

    ds_comb_e = (
        ds_real_tagged.concatenate(ds_syn_tagged)
        .shuffle(buffer_size=len(x_train_real) + len(filtered_images), seed=random_seed)
        .batch(batch_size)
        .map(
            lambda x, y, is_syn: (
                tf.where(tf.reshape(is_syn, (-1, 1, 1, 1)), x, trad_aug_pipeline(x, training=True)),
                y,
            ),
            num_parallel_calls=tf.data.AUTOTUNE,
        )
        .prefetch(tf.data.AUTOTUNE)
    )
    train_data_e = ds_comb_e
    samples_e = len(x_train_real) + len(filtered_images)
    steps_e = int(np.ceil(samples_e / batch_size))

    variants_plan = [
        ("A", VARIANT_NAMES["A"], train_data_a, samples_a, steps_a),
        ("B", VARIANT_NAMES["B"], train_data_b, samples_b, steps_b),
        ("C", VARIANT_NAMES["C"], train_data_c, samples_c, steps_c),
        ("D", VARIANT_NAMES["D"], train_data_d, samples_d, steps_d),
        ("E", VARIANT_NAMES["E"], train_data_e, samples_e, steps_e),
    ]

    # -------------------------------------------------------------------------
    # STEP 4: Train All 5 Classifiers Under Strict Parity
    # -------------------------------------------------------------------------
    print("\n[Step 4/6] Training all 5 CNN classifier variants...")
    trained_models = {}
    histories = {}

    for v_key, v_name, v_data, v_samples, v_steps in variants_plan:
        model, hist = train_classifier_variant(
            variant_key=v_key,
            variant_name=v_name,
            train_data=v_data,
            x_val=x_val,
            y_val=y_val,
            epochs=epochs,
            batch_size=batch_size,
            nominal_samples=v_samples,
            steps_per_epoch=v_steps,
            random_seed=random_seed,
            verbose=verbose,
        )
        trained_models[v_key] = model
        histories[v_key] = hist

    # -------------------------------------------------------------------------
    # STEP 5: Evaluation on Untouched 10,000 Test Set
    # -------------------------------------------------------------------------
    print("\n[Step 5/6] Evaluating all 5 models on untouched test set...")
    predictions = {}
    metrics_summary = {}
    confusion_matrices = {}

    for v_key in ["A", "B", "C", "D", "E"]:
        model = trained_models[v_key]
        probs = model.predict(x_test, verbose=0)
        preds = np.argmax(probs, axis=1)
        predictions[v_key] = preds

        m = compute_comprehensive_metrics(y_test, preds)
        metrics_summary[v_key] = m
        confusion_matrices[v_key] = m["confusion_matrix"]

        # Plot individual confusion matrix
        plot_confusion_matrix(
            y_true=y_test,
            y_pred=preds,
            title=f"Confusion Matrix - {VARIANT_NAMES[v_key]}",
            save_path=plots_dir / f"confusion_matrix_variant_{v_key.lower()}.png",
        )

    # -------------------------------------------------------------------------
    # STEP 6: Paired McNemar Tests with Holm-Bonferroni Correction
    # -------------------------------------------------------------------------
    print("\n[Step 6/6] Computing paired McNemar tests against Variant A with Holm-Bonferroni correction...")

    preds_a = predictions["A"]
    mcnemar_comparisons = []
    raw_pvalues = []

    for comp_key in ["B", "C", "D", "E"]:
        comp_preds = predictions[comp_key]
        mcn_res = run_mcnemar_test(
            baseline_pred=preds_a,
            augmented_pred=comp_preds,
            y_test=y_test,
            exact=True,
            alpha=0.05,
        )
        raw_pvalues.append(mcn_res["pvalue"])
        mcnemar_comparisons.append({
            "comparison": f"Variant {comp_key} vs Variant A",
            "variant": comp_key,
            "variant_name": VARIANT_NAMES[comp_key],
            "statistic": float(mcn_res["statistic"]),
            "raw_pvalue": float(mcn_res["pvalue"]),
            "contingency_table": mcn_res["contingency_table"],
            "breakdown": mcn_res["breakdown"],
        })

    # Apply Holm-Bonferroni
    adj_pvalues, rejections = apply_holm_bonferroni(raw_pvalues, alpha=0.05)

    base_acc = metrics_summary["A"]["accuracy_pct"]
    base_f1 = metrics_summary["A"]["macro_f1_pct"]

    for idx, item in enumerate(mcnemar_comparisons):
        v_k = item["variant"]
        acc_k = metrics_summary[v_k]["accuracy_pct"]
        f1_k = metrics_summary[v_k]["macro_f1_pct"]

        item["holm_adjusted_pvalue"] = float(adj_pvalues[idx])
        item["is_significant_holm"] = bool(rejections[idx])
        item["significance_alpha"] = 0.05
        item["accuracy_delta_pp"] = round(float(acc_k - base_acc), 4)
        item["macro_f1_delta_pp"] = round(float(f1_k - base_f1), 4)

    # Save and Format Summary Tables
    summary_rows = []
    nominal_map = {"A": samples_a, "B": samples_b, "C": samples_c, "D": samples_d, "E": samples_e}
    synthetic_map = {"A": 0, "B": len(unfiltered_images), "C": len(filtered_images), "D": 0, "E": len(filtered_images)}
    trad_map = {"A": "No", "B": "No", "C": "No", "D": "Yes (rot/trans/zoom)", "E": "Yes (rot/trans/zoom)"}

    for v_key in ["A", "B", "C", "D", "E"]:
        m = metrics_summary[v_key]
        summary_rows.append({
            "Variant": v_key,
            "Description": VARIANT_NAMES[v_key],
            "Training Images": nominal_map[v_key],
            "Synthetic Images": synthetic_map[v_key],
            "Traditional Aug": trad_map[v_key],
            "Steps/Epoch": int(np.ceil(nominal_map[v_key] / batch_size)),
            "Test Accuracy (%)": round(m["accuracy_pct"], 2),
            "Macro Precision (%)": round(m["macro_precision_pct"], 2),
            "Macro Recall (%)": round(m["macro_recall_pct"], 2),
            "Macro F1 (%)": round(m["macro_f1_pct"], 2),
        })

    summary_df = pd.DataFrame(summary_rows)

    mcnemar_rows = []
    for item in mcnemar_comparisons:
        mcnemar_rows.append({
            "Comparison": item["comparison"],
            "Accuracy Delta (pp)": f"{item['accuracy_delta_pp']:+.2f}",
            "Macro F1 Delta (pp)": f"{item['macro_f1_delta_pp']:+.2f}",
            "McNemar Statistic": item["statistic"],
            "Raw p-value": f"{item['raw_pvalue']:.5f}",
            "Holm Adjusted p-value": f"{item['holm_adjusted_pvalue']:.5f}",
            "Significant (alpha=0.05)": "Yes" if item["is_significant_holm"] else "No",
        })
    mcnemar_df = pd.DataFrame(mcnemar_rows)

    # -------------------------------------------------------------------------
    # Save All Experiment B Artifacts
    # -------------------------------------------------------------------------
    print(f"\n[Saving Artifacts] Writing all outputs beneath: {output_dir}")

    # 1. Models
    for v_key in ["A", "B", "C", "D", "E"]:
        model_fname = f"model_{v_key.lower()}_{v_key.lower()}.keras"
        if v_key == "A":
            model_fname = "model_a_baseline.keras"
        elif v_key == "B":
            model_fname = "model_b_unfiltered_vae.keras"
        elif v_key == "C":
            model_fname = "model_c_filtered_vae.keras"
        elif v_key == "D":
            model_fname = "model_d_traditional_aug.keras"
        elif v_key == "E":
            model_fname = "model_e_combined_aug.keras"
        trained_models[v_key].save(models_dir / model_fname)

    # 2. Test predictions & labels
    for v_key in ["A", "B", "C", "D", "E"]:
        np.save(data_dir / f"variant_{v_key.lower()}_test_predictions.npy", predictions[v_key])
    np.save(data_dir / "test_labels.npy", y_test)

    # 3. Plots
    plot_combined_training_curves(histories, save_path=plots_dir / "training_curves_all_variants.png")
    plot_variant_accuracy_comparison(metrics_summary, save_path=plots_dir / "accuracy_comparison_barchart.png")
    plot_all_confusion_matrices_grid(confusion_matrices, save_path=plots_dir / "confusion_matrices_all_variants.png")

    # 4. Results CSVs & JSONs
    summary_df.to_csv(results_dir / "final_results_summary.csv", index=False)
    summary_df.to_csv(output_dir / "final_results_summary.csv", index=False)
    mcnemar_df.to_csv(results_dir / "mcnemar_holm_comparison.csv", index=False)

    with open(results_dir / "training_histories.json", "w", encoding="utf-8") as f:
        json.dump(histories, f, indent=4)

    experiment_config = {
        "experiment_name": "Experiment B: Controlled Comparison of Data Augmentation Strategies",
        "smoke_test": smoke_test,
        "status": "SMOKE_TEST_VERIFIED" if smoke_test else "COMPLETED_RUN",
        "random_seed": random_seed,
        "dataset_split": {
            "real_train_samples": len(x_train_real),
            "real_val_samples": len(x_val),
            "untouched_test_samples": len(x_test),
            "stratified": True,
        },
        "traditional_augmentation_policy": {
            "rotation_factor": 0.03,
            "translation_height_width": 0.08,
            "zoom_factor": [-0.05, 0.05],
            "fill_mode": "constant",
            "fill_value": 0.0,
            "flips_applied": False,
            "rationale": "Strictly label-preserving transformations for handwritten digits without flips",
        },
        "optimization_exposure_notes": {
            "note": "Models with augmented samples execute more gradient steps per epoch at fixed batch size.",
            "batch_size": batch_size,
            "epochs": epochs,
            "steps_per_epoch": {k: int(np.ceil(nominal_map[k] / batch_size)) for k in ["A", "B", "C", "D", "E"]},
            "total_gradient_steps": {k: int(np.ceil(nominal_map[k] / batch_size)) * epochs for k in ["A", "B", "C", "D", "E"]},
        },
        "synthetic_provenance": {
            "unfiltered_source_samples": len(unfiltered_images),
            "filtered_accepted_samples": len(filtered_images),
            "filter_threshold": 0.80,
            "provenance_verified": True,
        },
        "results_summary": summary_rows,
        "mcnemar_comparisons": mcnemar_comparisons,
    }

    with open(results_dir / "experiment_config.json", "w", encoding="utf-8") as f:
        json.dump(experiment_config, f, indent=4)
    with open(output_dir / "experiment_config.json", "w", encoding="utf-8") as f:
        json.dump(experiment_config, f, indent=4)

    detailed_metrics = {
        "metrics_by_variant": metrics_summary,
        "mcnemar_comparisons": mcnemar_comparisons,
    }
    with open(results_dir / "detailed_metrics.json", "w", encoding="utf-8") as f:
        json.dump(detailed_metrics, f, indent=4)

    # -------------------------------------------------------------------------
    # Print Executive Summary
    # -------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("EXPERIMENT B: FINAL RESULTS SUMMARY TABLE")
    print("=" * 80)
    print(summary_df.to_string(index=False))

    print("\n" + "=" * 80)
    print("PAIRED MCNEMAR TESTS AGAINST REAL BASELINE (WITH HOLM'S CORRECTION)")
    print("=" * 80)
    print(mcnemar_df.to_string(index=False))
    print("=" * 80)

    if smoke_test:
        print("\n" + "*" * 80)
        print("*** [SMOKE TEST ONLY - NOT FINAL EXPERIMENTAL RESULTS] ***")
        print(f"*** All 5 variant models, test predictions, and plots verified in: {output_dir}")
        print("*" * 80 + "\n")
    else:
        print(f"\nAll Experiment B artifacts successfully saved in: {output_dir}\n")

    return {
        "output_dir": output_dir,
        "summary_table": summary_df,
        "mcnemar_table": mcnemar_df,
        "metrics_summary": metrics_summary,
        "experiment_config": experiment_config,
    }
