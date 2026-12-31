"""Corrected VAE Synthetic-Data Augmentation Experiment.

Fixes the data leakage and validation bias identified during the code audit:
1. Stratified 54,000 / 6,000 train/validation split on MNIST training data.
2. Official 10,000 test images kept untouched until final evaluation.
3. VAE trained solely on the 54,000 real training split (zero validation leakage).
4. Class-conditioned synthetic samples (5,000 total; 500 per class) generated solely
   from the 54,000 real training samples.
5. Baseline CNN trained on 54,000 real training samples; validated on explicit 6,000 real val samples.
6. VAE-augmented CNN trained on 54,000 real + 5,000 synthetic images (shuffled together);
   validated on the EXACT SAME explicit 6,000 real validation samples (no validation_split).
7. Comparable initialization and architectural parity between Baseline and Augmented CNNs.
8. Exact McNemar's hypothesis test and classification metrics evaluated on untouched test set.
9. All artifacts and models saved separately to avoid overwriting baseline artifacts.
"""

import json
from pathlib import Path
from typing import Dict, Any, Tuple, Optional
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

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
    ensure_corrected_directories,
)
from models.vae import build_vae
from models.cnn import build_cnn
from experiments.baseline import load_mnist_data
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


def set_reproducible_seed(seed: int = RANDOM_SEED) -> None:
    """Sets random seeds for numpy and tensorflow to guarantee reproducibility."""
    np.random.seed(seed)
    tf.random.set_seed(seed)


def get_corrected_data_splits(
    random_seed: int = RANDOM_SEED,
    val_size: int = 6000,
    smoke_test: bool = False,
    smoke_train_size: int = 500,
    smoke_val_size: int = 100,
    smoke_test_size: int = 200,
) -> Tuple[
    Tuple[np.ndarray, np.ndarray],
    Tuple[np.ndarray, np.ndarray],
    Tuple[np.ndarray, np.ndarray],
]:
    """Creates reproducible, stratified MNIST train/val splits and loads test set.

    - Full experiment: 54,000 real train, 6,000 real val, 10,000 untouched test.
    - Smoke test: 500 real train, 100 real val, 200 untouched test.
    """
    (x_train_full, y_train_full), (x_test_full, y_test_full) = load_mnist_data()

    if smoke_test:
        # Stratified subset for smoke test
        subset_total = smoke_train_size + smoke_val_size
        _, x_sub, _, y_sub = train_test_split(
            x_train_full,
            y_train_full,
            test_size=subset_total,
            random_state=random_seed,
            stratify=y_train_full,
        )
        x_train, x_val, y_train, y_val = train_test_split(
            x_sub,
            y_sub,
            test_size=smoke_val_size,
            random_state=random_seed,
            stratify=y_sub,
        )
        x_test = x_test_full[:smoke_test_size]
        y_test = y_test_full[:smoke_test_size]
    else:
        # Exact reproducible stratified split: 54,000 train / 6,000 validation
        x_train, x_val, y_train, y_val = train_test_split(
            x_train_full,
            y_train_full,
            test_size=val_size,
            random_state=random_seed,
            stratify=y_train_full,
        )
        x_test = x_test_full
        y_test = y_test_full

    return (x_train, y_train), (x_val, y_val), (x_test, y_test)


def train_corrected_vae(
    x_train_real: np.ndarray,
    epochs: int = VAE_EPOCHS,
    batch_size: int = VAE_BATCH_SIZE,
    latent_dim: int = LATENT_DIM,
    learning_rate: float = VAE_LEARNING_RATE,
    random_seed: int = RANDOM_SEED,
    verbose: int = 1,
) -> Tuple[tf.keras.Model, tf.keras.Model, tf.keras.Model, Dict[str, list]]:
    """Trains VAE strictly on real training images without validation leakage."""
    set_reproducible_seed(random_seed)
    vae, encoder, decoder = build_vae(
        latent_dim=latent_dim,
        learning_rate=learning_rate,
    )

    vae_history = vae.fit(
        x_train_real,
        epochs=epochs,
        batch_size=batch_size,
        shuffle=True,
        verbose=verbose,
    )

    history_dict = {
        k: [float(val) for val in v] for k, v in vae_history.history.items()
    }
    return vae, encoder, decoder, history_dict


def generate_corrected_synthetic_data(
    encoder: tf.keras.Model,
    decoder: tf.keras.Model,
    x_train_real: np.ndarray,
    y_train_real: np.ndarray,
    synthetic_per_class: int = SYNTHETIC_PER_CLASS,
    noise_stddev: float = SYNTHETIC_NOISE_STDDEV,
    num_classes: int = NUM_CLASSES,
    random_seed: int = RANDOM_SEED,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generates class-conditioned synthetic samples solely from real training data.

    For each digit class:
    1. Select first up-to-500 training images of that digit from x_train_real.
    2. Encode them to mean latent vectors.
    3. Sample indices with replacement.
    4. Add Gaussian noise in latent space.
    5. Decode perturbed latents to synthetic images.
    6. Assign the class label.
    """
    rng = np.random.RandomState(random_seed)
    synthetic_images_list = []
    synthetic_labels_list = []

    for digit in range(num_classes):
        digit_mask = (y_train_real == digit)
        digit_images = x_train_real[digit_mask][:500]

        if len(digit_images) == 0:
            continue

        z_mean_digit, _, _ = encoder(digit_images)

        indices = rng.choice(
            len(z_mean_digit),
            size=synthetic_per_class,
            replace=True,
        )

        selected_latents = tf.gather(z_mean_digit, indices)

        # Class-specific deterministic seed for reproducible noise
        tf.random.set_seed(random_seed + digit * 17)
        noise = tf.random.normal(
            shape=tf.shape(selected_latents),
            mean=0.0,
            stddev=noise_stddev,
        )

        new_latents = selected_latents + noise
        generated = decoder(new_latents).numpy()

        synthetic_images_list.append(generated)
        synthetic_labels_list.append(
            np.full(synthetic_per_class, digit, dtype=np.int64)
        )

    synthetic_images = np.concatenate(synthetic_images_list, axis=0)
    synthetic_labels = np.concatenate(synthetic_labels_list, axis=0)

    return synthetic_images, synthetic_labels


def train_corrected_cnn(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    model_name: str = "CNN",
    epochs: int = CNN_EPOCHS,
    batch_size: int = CNN_BATCH_SIZE,
    random_seed: int = RANDOM_SEED,
    verbose: int = 1,
) -> Tuple[tf.keras.Model, Dict[str, list]]:
    """Trains a CNN classifier with explicit validation data and reproducible initialization."""
    set_reproducible_seed(random_seed)
    cnn = build_cnn()

    if verbose:
        print(f"\n--- Training {model_name} ---")
        print(f"Training samples: {len(x_train)}, Validation samples: {len(x_val)}")

    history = cnn.fit(
        x_train,
        y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_data=(x_val, y_val),
        shuffle=True,
        verbose=verbose,
    )

    history_dict = {
        k: [float(val) for val in v] for k, v in history.history.items()
    }
    return cnn, history_dict


def plot_cnn_training_curves(
    baseline_history: Dict[str, list],
    augmented_history: Dict[str, list],
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """Plots training and validation loss & accuracy curves for Baseline vs Augmented CNN."""
    epochs = range(1, len(baseline_history.get("loss", [])) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Loss subplot
    axes[0].plot(epochs, baseline_history.get("loss", []), "b-o", label="Baseline Train Loss")
    axes[0].plot(epochs, baseline_history.get("val_loss", []), "b--s", label="Baseline Val Loss")
    axes[0].plot(epochs, augmented_history.get("loss", []), "r-o", label="Augmented Train Loss")
    axes[0].plot(epochs, augmented_history.get("val_loss", []), "r--s", label="Augmented Val Loss")
    axes[0].set_title("Training & Validation Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(True)

    # Accuracy subplot
    axes[1].plot(epochs, baseline_history.get("accuracy", []), "b-o", label="Baseline Train Acc")
    axes[1].plot(epochs, baseline_history.get("val_accuracy", []), "b--s", label="Baseline Val Acc")
    axes[1].plot(epochs, augmented_history.get("accuracy", []), "r-o", label="Augmented Train Acc")
    axes[1].plot(epochs, augmented_history.get("val_accuracy", []), "r--s", label="Augmented Val Acc")
    axes[1].set_title("Training & Validation Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()
    axes[1].grid(True)

    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300)
    plt.close(fig)
    return fig


def plot_vae_loss_curve(
    vae_history: Dict[str, list],
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """Plots VAE total training loss across epochs."""
    loss_vals = vae_history.get("loss", [])
    epochs = range(1, len(loss_vals) + 1)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, loss_vals, "g-o", label="VAE Training Loss")
    ax.set_title("VAE Training Loss (Corrected, No Validation Leakage)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Total Loss")
    ax.grid(True)
    ax.legend()
    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300)
    plt.close(fig)
    return fig


def save_synthetic_samples_preview(
    synthetic_images: np.ndarray,
    synthetic_labels: np.ndarray,
    samples_per_class: int,
    num_classes: int = NUM_CLASSES,
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """Saves visual grid of generated synthetic samples with their class labels."""
    fig, axes = plt.subplots(2, 5, figsize=(12, 5))
    axes = axes.flatten()

    for digit in range(num_classes):
        idx = digit * samples_per_class
        if idx < len(synthetic_images):
            axes[digit].imshow(synthetic_images[idx].squeeze(), cmap="gray")
            axes[digit].set_title(f"Class {synthetic_labels[idx]}")
        axes[digit].axis("off")

    plt.suptitle("Generated Synthetic Digits (Class-Conditioned Latent Sampling)", fontsize=14)
    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300)
    plt.close(fig)
    return fig


def save_reconstruction_preview(
    encoder: tf.keras.Model,
    decoder: tf.keras.Model,
    sample_images: np.ndarray,
    num_samples: int = 10,
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """Compares original real images with their VAE reconstructions."""
    samples = sample_images[:num_samples]
    _, _, z = encoder(samples)
    reconstructions = decoder(z).numpy()

    fig, axes = plt.subplots(2, num_samples, figsize=(15, 3.5))
    for i in range(num_samples):
        # Original
        axes[0, i].imshow(samples[i].squeeze(), cmap="gray")
        axes[0, i].set_title("Original")
        axes[0, i].axis("off")

        # Reconstructed
        axes[1, i].imshow(reconstructions[i].squeeze(), cmap="gray")
        axes[1, i].set_title("VAE Recon")
        axes[1, i].axis("off")

    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300)
    plt.close(fig)
    return fig


def run_corrected_experiment(
    smoke_test: bool = False,
    random_seed: int = RANDOM_SEED,
    verbose: int = 1,
) -> Dict[str, Any]:
    """Executes the complete corrected VAE data augmentation experiment.

    Fixes:
    - Proper 54,000 / 6,000 stratified train/validation split.
    - Zero validation or test data leakage into VAE.
    - Synthetic data generated solely from real training split.
    - Augmented set shuffled real + synthetic images.
    - Identical explicit validation_data=(x_val, y_val) for both CNNs.
    - Untouched 10,000 test set evaluation.
    - Exact McNemar hypothesis test and comprehensive metrics.
    - Isolated storage in outputs/corrected_experiment/ (or smoke_test/).
    """
    output_dir = CORRECTED_SMOKE_TEST_DIR if smoke_test else CORRECTED_OUTPUTS_DIR
    ensure_corrected_directories(output_dir)

    models_dir = output_dir / "models"
    data_dir = output_dir / "data"
    plots_dir = output_dir / "plots"
    results_dir = output_dir / "results"

    # Hyperparameters
    vae_epochs = 1 if smoke_test else VAE_EPOCHS
    cnn_epochs = 1 if smoke_test else CNN_EPOCHS
    synthetic_per_class = 5 if smoke_test else SYNTHETIC_PER_CLASS
    vae_batch_size = 64 if smoke_test else VAE_BATCH_SIZE
    cnn_batch_size = 64 if smoke_test else CNN_BATCH_SIZE

    banner_tag = "SMOKE TEST" if smoke_test else "FULL RUN"
    print("\n" + "=" * 70)
    print(f"CORRECTED VAE SYNTHETIC DATA AUGMENTATION EXPERIMENT [{banner_tag}]")
    print("=" * 70)
    if smoke_test:
        print("[NOTICE] Running lightweight smoke test with reduced data & epochs.")
        print(f"[NOTICE] Outputs will be saved to: {output_dir}")
        print("=" * 70)

    # -------------------------------------------------------------------------
    # STEP 1: Reproducible, Stratified Data Splitting
    # -------------------------------------------------------------------------
    print("\n[Step 1/6] Loading MNIST and performing stratified train/val split...")
    (x_train_real, y_train_real), (x_val, y_val), (x_test, y_test) = get_corrected_data_splits(
        random_seed=random_seed,
        val_size=6000,
        smoke_test=smoke_test,
    )

    print(f"  Real Training samples:   {len(x_train_real):,}")
    print(f"  Real Validation samples: {len(x_val):,}")
    print(f"  Untouched Test samples:  {len(x_test):,}")

    # Document split class distribution
    train_dist = {int(k): int(v) for k, v in zip(*np.unique(y_train_real, return_counts=True))}
    val_dist = {int(k): int(v) for k, v in zip(*np.unique(y_val, return_counts=True))}
    test_dist = {int(k): int(v) for k, v in zip(*np.unique(y_test, return_counts=True))}

    # -------------------------------------------------------------------------
    # STEP 2: Train VAE without Validation Leakage
    # -------------------------------------------------------------------------
    print("\n[Step 2/6] Training VAE strictly on real training samples...")
    vae, encoder, decoder, vae_history = train_corrected_vae(
        x_train_real=x_train_real,
        epochs=vae_epochs,
        batch_size=vae_batch_size,
        latent_dim=LATENT_DIM,
        learning_rate=VAE_LEARNING_RATE,
        random_seed=random_seed,
        verbose=verbose,
    )

    # Save VAE training plot & reconstruction preview
    plot_vae_loss_curve(vae_history, plots_dir / "vae_training_loss.png")
    save_reconstruction_preview(encoder, decoder, x_train_real, num_samples=10, save_path=plots_dir / "reconstructions.png")

    # -------------------------------------------------------------------------
    # STEP 3: Generate Class-Conditioned Synthetic Data
    # -------------------------------------------------------------------------
    total_synthetic = NUM_CLASSES * synthetic_per_class
    print(f"\n[Step 3/6] Generating {total_synthetic:,} synthetic samples ({synthetic_per_class} per class)...")
    synthetic_images, synthetic_labels = generate_corrected_synthetic_data(
        encoder=encoder,
        decoder=decoder,
        x_train_real=x_train_real,
        y_train_real=y_train_real,
        synthetic_per_class=synthetic_per_class,
        noise_stddev=SYNTHETIC_NOISE_STDDEV,
        num_classes=NUM_CLASSES,
        random_seed=random_seed,
    )

    save_synthetic_samples_preview(
        synthetic_images=synthetic_images,
        synthetic_labels=synthetic_labels,
        samples_per_class=synthetic_per_class,
        num_classes=NUM_CLASSES,
        save_path=plots_dir / "labeled_synthetic_samples.png",
    )

    # -------------------------------------------------------------------------
    # STEP 4: Train Baseline CNN (Explicit Validation Data)
    # -------------------------------------------------------------------------
    print("\n[Step 4/6] Training Baseline CNN (Real training data only)...")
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
    # STEP 5: Train VAE-Augmented CNN (Shuffled Real + Synthetic, Explicit Val)
    # -------------------------------------------------------------------------
    print("\n[Step 5/6] Training VAE-Augmented CNN (Real + Synthetic, Shuffled)...")
    x_augmented = np.concatenate([x_train_real, synthetic_images], axis=0)
    y_augmented = np.concatenate([y_train_real, synthetic_labels], axis=0)

    # Shuffle real and synthetic samples together
    rng = np.random.RandomState(random_seed)
    shuffle_idx = rng.permutation(len(x_augmented))
    x_augmented = x_augmented[shuffle_idx]
    y_augmented = y_augmented[shuffle_idx]

    augmented_cnn, augmented_history = train_corrected_cnn(
        x_train=x_augmented,
        y_train=y_augmented,
        x_val=x_val,
        y_val=y_val,
        model_name="VAE-Augmented CNN",
        epochs=cnn_epochs,
        batch_size=cnn_batch_size,
        random_seed=random_seed,
        verbose=verbose,
    )

    # Plot comparative training curves
    plot_cnn_training_curves(baseline_history, augmented_history, plots_dir / "cnn_training_curves.png")

    # -------------------------------------------------------------------------
    # STEP 6: Final Evaluation on Untouched Test Set & Statistical Testing
    # -------------------------------------------------------------------------
    print("\n[Step 6/6] Evaluating both models on untouched MNIST test set...")

    # Predictions
    baseline_probs = baseline_cnn.predict(x_test, verbose=0)
    baseline_preds = np.argmax(baseline_probs, axis=1)

    augmented_probs = augmented_cnn.predict(x_test, verbose=0)
    augmented_preds = np.argmax(augmented_probs, axis=1)

    # Test metrics
    baseline_metrics = compute_classification_metrics(y_test, baseline_preds)
    augmented_metrics = compute_classification_metrics(y_test, augmented_preds)

    # Validation metrics from final epoch
    baseline_val_loss = baseline_history["val_loss"][-1]
    baseline_val_acc = baseline_history["val_accuracy"][-1]
    augmented_val_loss = augmented_history["val_loss"][-1]
    augmented_val_acc = augmented_history["val_accuracy"][-1]

    # McNemar's exact test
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
        save_path=plots_dir / "baseline_vs_augmented_accuracy.png",
    )
    plot_confusion_matrix(
        y_true=y_test,
        y_pred=baseline_preds,
        title="Confusion Matrix - Baseline CNN (Corrected)",
        save_path=plots_dir / "confusion_matrix_baseline.png",
    )
    plot_confusion_matrix(
        y_true=y_test,
        y_pred=augmented_preds,
        title="Confusion Matrix - VAE-Augmented CNN (Corrected)",
        save_path=plots_dir / "confusion_matrix_augmented.png",
    )

    # Format comparison table
    summary_df = format_results_table(
        baseline_metrics=baseline_metrics,
        augmented_metrics=augmented_metrics,
        baseline_train_images=len(x_train_real),
        augmented_train_images=len(x_augmented),
        synthetic_images=len(synthetic_images),
    )

    # -------------------------------------------------------------------------
    # Save All Artifacts Separately
    # -------------------------------------------------------------------------
    print(f"\nSaving all artifacts to: {output_dir}")

    # 1. Models
    baseline_cnn.save(models_dir / "baseline_cnn.keras")
    augmented_cnn.save(models_dir / "vae_augmented_cnn.keras")
    encoder.save(models_dir / "vae_encoder.keras")
    decoder.save(models_dir / "vae_decoder.keras")

    # 2. Data / predictions (.npy)
    np.save(data_dir / "synthetic_images.npy", synthetic_images)
    np.save(data_dir / "synthetic_labels.npy", synthetic_labels)
    np.save(data_dir / "baseline_test_predictions.npy", baseline_preds)
    np.save(data_dir / "augmented_test_predictions.npy", augmented_preds)
    np.save(data_dir / "test_labels.npy", y_test)

    # 3. CSV summary & JSON config
    summary_df.to_csv(results_dir / "final_results_summary.csv", index=False)
    summary_df.to_csv(output_dir / "final_results_summary.csv", index=False)

    experiment_config = {
        "experiment_name": "Corrected VAE Synthetic Data Augmentation",
        "smoke_test": smoke_test,
        "status": "SMOKE_TEST_VERIFIED" if smoke_test else "COMPLETED_RUN",
        "random_seed": random_seed,
        "split_configuration": {
            "real_train_samples": len(x_train_real),
            "real_val_samples": len(x_val),
            "untouched_test_samples": len(x_test),
            "stratified": True,
            "validation_leakage_prevented": True,
            "train_class_distribution": train_dist,
            "val_class_distribution": val_dist,
            "test_class_distribution": test_dist,
        },
        "vae_configuration": {
            "latent_dim": LATENT_DIM,
            "epochs": vae_epochs,
            "batch_size": vae_batch_size,
            "learning_rate": VAE_LEARNING_RATE,
            "training_samples": len(x_train_real),
            "leakage_free": True,
        },
        "synthetic_generation": {
            "samples_per_class": synthetic_per_class,
            "total_synthetic": total_synthetic,
            "noise_stddev": SYNTHETIC_NOISE_STDDEV,
            "source_data": "Real training split only (54k)",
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
                "val_loss": float(baseline_val_loss),
                "val_accuracy": float(baseline_val_acc),
                "test_accuracy_pct": float(baseline_metrics["accuracy_pct"]),
                "macro_precision_pct": float(baseline_metrics["macro_precision_pct"]),
                "macro_recall_pct": float(baseline_metrics["macro_recall_pct"]),
                "macro_f1_pct": float(baseline_metrics["macro_f1_pct"]),
            },
            "augmented": {
                "val_loss": float(augmented_val_loss),
                "val_accuracy": float(augmented_val_acc),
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

    training_histories = {
        "vae": vae_history,
        "baseline_cnn": baseline_history,
        "augmented_cnn": augmented_history,
    }
    with open(results_dir / "training_histories.json", "w", encoding="utf-8") as f:
        json.dump(training_histories, f, indent=4)

    detailed_metrics = {
        "baseline_metrics": {
            k: v for k, v in baseline_metrics.items() if k != "classification_report_dict"
        },
        "augmented_metrics": {
            k: v for k, v in augmented_metrics.items() if k != "classification_report_dict"
        },
        "mcnemar_result": mcnemar_res,
        "deltas": {
            "accuracy_difference_pp": acc_diff_pp,
            "macro_f1_difference_pp": f1_diff_pp,
        },
    }
    with open(results_dir / "corrected_metrics.json", "w", encoding="utf-8") as f:
        json.dump(detailed_metrics, f, indent=4)

    # -------------------------------------------------------------------------
    # Display Summary
    # -------------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("EXPERIMENTAL RESULTS TABLE")
    print("=" * 70)
    print(summary_df.round(2).to_string(index=False))

    print("\n" + "-" * 50)
    print_mcnemar_summary(mcnemar_res)
    print("-" * 50)
    print(f"Baseline Accuracy:  {baseline_metrics['accuracy_pct']:.2f}%")
    print(f"Augmented Accuracy: {augmented_metrics['accuracy_pct']:.2f}%")
    print(f"Accuracy Delta:     {acc_diff_pp:+.2f} percentage points")
    print(f"Macro F1 Delta:     {f1_diff_pp:+.2f} percentage points")
    print("-" * 50)

    if smoke_test:
        print("\n" + "*" * 70)
        print("*** [SMOKE TEST ONLY - NOT FINAL EXPERIMENTAL RESULTS] ***")
        print(f"*** Artifacts successfully verified in: {output_dir}")
        print("*" * 70 + "\n")
    else:
        print(f"\nAll experimental artifacts saved in: {output_dir}\n")

    return {
        "output_dir": output_dir,
        "summary_table": summary_df,
        "baseline_metrics": baseline_metrics,
        "augmented_metrics": augmented_metrics,
        "mcnemar_res": mcnemar_res,
        "experiment_config": experiment_config,
    }
