"""Main entry point for VAE-Based Synthetic Data Augmentation experiment.

Provides separate commands to run:
- Baseline CNN experiment
- VAE data augmentation experiment
- Statistical evaluation (McNemar test) and comparative metrics
- Corrected VAE augmentation experiment (no validation leakage, proper data splits)
- Experiment A: Confidence-based filtering of VAE synthetic images (--filtered)
- Experiment B: Controlled comparison of 5 augmentation strategies (--experiment-b)
- Lightweight smoke test for verification
"""

import argparse
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf

from config import (
    ensure_directories,
    RESULTS_DIR,
    PLOTS_DIR,
    CNN_EPOCHS,
    VAE_EPOCHS,
    SYNTHETIC_PER_CLASS,
)
from experiments.baseline import load_mnist_data, run_baseline_experiment
from experiments.vae_augmentation import run_vae_augmentation_experiment
from experiments.corrected_experiment import run_corrected_experiment
from experiments.filtered_augmentation import run_filtered_augmentation_experiment
from experiments.augmentation_comparison import run_augmentation_comparison_experiment
from evaluation.metrics import (
    compute_classification_metrics,
    plot_accuracy_comparison,
    format_results_table,
)
from evaluation.statistical_tests import (
    run_mcnemar_test,
    print_mcnemar_summary,
)


def run_baseline_only(smoke_test: bool = False) -> None:
    """Runs only the baseline CNN experiment."""
    ensure_directories()
    epochs = 1 if smoke_test else CNN_EPOCHS
    subset_size = 200 if smoke_test else None

    print("\n>>> Launching Baseline Experiment...")
    run_baseline_experiment(
        epochs=epochs,
        subset_size=subset_size
    )
    print("\n>>> Baseline Experiment complete.")


def run_augmented_only(smoke_test: bool = False) -> None:
    """Runs only the VAE training and augmented CNN experiment."""
    ensure_directories()
    vae_epochs = 1 if smoke_test else VAE_EPOCHS
    cnn_epochs = 1 if smoke_test else CNN_EPOCHS
    synthetic_per_class = 10 if smoke_test else SYNTHETIC_PER_CLASS
    subset_size = 200 if smoke_test else None

    print("\n>>> Launching VAE Augmentation Experiment...")
    run_vae_augmentation_experiment(
        vae_epochs=vae_epochs,
        cnn_epochs=cnn_epochs,
        synthetic_per_class=synthetic_per_class,
        subset_size=subset_size
    )
    print("\n>>> VAE Augmentation Experiment complete.")


def run_full_pipeline(smoke_test: bool = False) -> None:
    """Runs baseline, VAE augmentation, McNemar test, and generates comparative summary."""
    ensure_directories()
    vae_epochs = 1 if smoke_test else VAE_EPOCHS
    cnn_epochs = 1 if smoke_test else CNN_EPOCHS
    synthetic_per_class = 10 if smoke_test else SYNTHETIC_PER_CLASS
    subset_size = 200 if smoke_test else None

    print("\n" + "#" * 60)
    print("# STEP 1: Running Baseline CNN Experiment")
    print("#" * 60)
    baseline_res = run_baseline_experiment(
        epochs=cnn_epochs,
        subset_size=subset_size
    )

    print("\n" + "#" * 60)
    print("# STEP 2: Running VAE Data Augmentation Experiment")
    print("#" * 60)
    augmented_res = run_vae_augmentation_experiment(
        vae_epochs=vae_epochs,
        cnn_epochs=cnn_epochs,
        synthetic_per_class=synthetic_per_class,
        subset_size=subset_size
    )

    print("\n" + "#" * 60)
    print("# STEP 3: Comparative Evaluation & Statistical Analysis")
    print("#" * 60)

    # 1. Comparison table
    base_samples = len(baseline_res["y_test"]) if subset_size else 60000
    aug_samples = (len(baseline_res["y_test"]) + 10 * synthetic_per_class) if subset_size else 65000
    syn_samples = 10 * synthetic_per_class if subset_size else 5000

    results_df = format_results_table(
        baseline_metrics=baseline_res["metrics"],
        augmented_metrics=augmented_res["metrics"],
        baseline_train_images=base_samples,
        augmented_train_images=aug_samples,
        synthetic_images=syn_samples
    )

    print("\nFinal Experimental Results:")
    print(results_df.round(2).to_string(index=False))

    results_table_path = RESULTS_DIR / "final_results_summary.csv"
    results_df.to_csv(results_table_path, index=False)
    print(f"\nSaved summary table to: {results_table_path}")

    # 2. Accuracy comparison bar chart
    acc_chart_path = PLOTS_DIR / "baseline_vs_augmented_accuracy.png"
    plot_accuracy_comparison(
        baseline_accuracy_pct=baseline_res["metrics"]["accuracy_pct"],
        augmented_accuracy_pct=augmented_res["metrics"]["accuracy_pct"],
        save_path=acc_chart_path
    )
    print(f"Saved accuracy comparison chart to: {acc_chart_path}")

    # 3. McNemar's test
    print("\n" + "-" * 40)
    mcnemar_res = run_mcnemar_test(
        baseline_pred=baseline_res["y_pred"],
        augmented_pred=augmented_res["y_pred"],
        y_test=baseline_res["y_test"]
    )
    print_mcnemar_summary(mcnemar_res)
    print("-" * 40)

    # 4. Quantitative effect summary
    acc_diff = augmented_res["metrics"]["accuracy_pct"] - baseline_res["metrics"]["accuracy_pct"]
    f1_diff = augmented_res["metrics"]["macro_f1_pct"] - baseline_res["metrics"]["macro_f1_pct"]
    print(f"\nBaseline Accuracy: {baseline_res['metrics']['accuracy_pct']:.2f}%")
    print(f"Augmented Accuracy: {augmented_res['metrics']['accuracy_pct']:.2f}%")
    print(f"Accuracy Change: {acc_diff:+.2f} percentage points")
    print(f"Macro F1 Change: {f1_diff:+.2f} percentage points\n")


def run_comparison_only() -> None:
    """Loads existing saved models, computes predictions on MNIST test set, and performs comparative evaluation.

    Does NOT train or modify any model.
    """
    ensure_directories()

    baseline_model_path = RESULTS_DIR / "baseline_cnn.keras"
    augmented_model_path = RESULTS_DIR / "vae_augmented_cnn.keras"

    # Verify both trained model files exist
    missing = []
    if not baseline_model_path.is_file():
        missing.append(str(baseline_model_path))
    if not augmented_model_path.is_file():
        missing.append(str(augmented_model_path))

    if missing:
        print("\n" + "!" * 70)
        print("[ERROR] Cannot run comparison: Saved model file(s) not found:")
        for path in missing:
            print(f"  - {path}")
        print("\nPlease run the training experiments first before comparing:")
        print("  python main.py --baseline   (to train Baseline CNN)")
        print("  python main.py --augmented  (to train VAE-Augmented CNN)")
        print("  or python main.py --all     (to run both)")
        print("!" * 70 + "\n")
        return

    print("\n" + "=" * 60)
    print("Loading Saved Models for Comparison")
    print(f"  Baseline model:  {baseline_model_path}")
    print(f"  Augmented model: {augmented_model_path}")
    print("=" * 60)

    baseline_model = tf.keras.models.load_model(baseline_model_path)
    augmented_model = tf.keras.models.load_model(augmented_model_path)

    # Load standard MNIST test data with identical preprocessing
    print("\nLoading MNIST test dataset...")
    (_, _), (x_test, y_test) = load_mnist_data()
    print(f"Evaluating both models on {len(x_test)} untouched test samples...")

    # Predict test labels
    baseline_pred_prob = baseline_model.predict(x_test, verbose=0)
    baseline_pred = np.argmax(baseline_pred_prob, axis=1)

    augmented_pred_prob = augmented_model.predict(x_test, verbose=0)
    augmented_pred = np.argmax(augmented_pred_prob, axis=1)

    # Compute classification metrics
    baseline_metrics = compute_classification_metrics(y_test, baseline_pred)
    augmented_metrics = compute_classification_metrics(y_test, augmented_pred)

    print("\n" + "-" * 60)
    print("Classification Report - Baseline CNN")
    print("-" * 60)
    print(baseline_metrics["classification_report"])

    print("\n" + "-" * 60)
    print("Classification Report - VAE-Augmented CNN")
    print("-" * 60)
    print(augmented_metrics["classification_report"])

    # Format and save comparison table
    results_df = format_results_table(
        baseline_metrics=baseline_metrics,
        augmented_metrics=augmented_metrics,
        baseline_train_images=60000,
        augmented_train_images=65000,
        synthetic_images=5000
    )

    print("\n" + "=" * 60)
    print("Final Experimental Results:")
    print("=" * 60)
    print(results_df.round(2).to_string(index=False))

    results_table_path = RESULTS_DIR / "final_results_summary.csv"
    results_df.to_csv(results_table_path, index=False)
    print(f"\nSaved summary table to: {results_table_path}")

    # Plot and save accuracy comparison
    acc_chart_path = PLOTS_DIR / "baseline_vs_augmented_accuracy.png"
    plot_accuracy_comparison(
        baseline_accuracy_pct=baseline_metrics["accuracy_pct"],
        augmented_accuracy_pct=augmented_metrics["accuracy_pct"],
        save_path=acc_chart_path
    )
    print(f"Saved accuracy comparison chart to: {acc_chart_path}")

    # Run McNemar's exact test
    print("\n" + "-" * 40)
    mcnemar_res = run_mcnemar_test(
        baseline_pred=baseline_pred,
        augmented_pred=augmented_pred,
        y_test=y_test
    )
    print_mcnemar_summary(mcnemar_res)
    print("-" * 40)

    # Quantitative delta summary
    acc_diff = augmented_metrics["accuracy_pct"] - baseline_metrics["accuracy_pct"]
    f1_diff = augmented_metrics["macro_f1_pct"] - baseline_metrics["macro_f1_pct"]
    print(f"\nBaseline Accuracy: {baseline_metrics['accuracy_pct']:.2f}%")
    print(f"Augmented Accuracy: {augmented_metrics['accuracy_pct']:.2f}%")
    print(f"Accuracy Change: {acc_diff:+.2f} percentage points")
    print(f"Macro F1 Change: {f1_diff:+.2f} percentage points\n")


def parse_arguments():
    """Parses command-line arguments."""
    parser = argparse.ArgumentParser(
        description="VAE-Based Synthetic Data Augmentation for Handwritten Digit Classification"
    )
    group = parser.add_mutually_exclusive_group(required=False)
    group.add_argument(
        "--baseline",
        action="store_true",
        help="Run baseline CNN experiment only on original MNIST data"
    )
    group.add_argument(
        "--augmented",
        action="store_true",
        help="Run VAE training, synthetic sample generation, and augmented CNN experiment"
    )
    group.add_argument(
        "--all",
        action="store_true",
        help="Run complete pipeline: baseline, VAE augmentation, and McNemar test comparison"
    )
    group.add_argument(
        "--compare",
        action="store_true",
        help="Run comparative evaluation and McNemar's test using existing saved models without retraining"
    )
    group.add_argument(
        "--corrected",
        action="store_true",
        help="Run corrected experiment (stratified 54k/6k train/val split, VAE trained without validation leakage, explicit validation_data, shuffled augmented set, untouched test evaluation)"
    )
    group.add_argument(
        "--filtered",
        action="store_true",
        help="Run Experiment A: Confidence-based filtering of VAE synthetic images (threshold >= 0.80, fair CNN comparison)"
    )
    group.add_argument(
        "--experiment-b",
        action="store_true",
        help="Run Experiment B: Controlled comparison of 5 data augmentation strategies (Real baseline, Unfiltered VAE, Filtered VAE, Traditional aug, Combined aug)"
    )

    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run lightweight smoke test (1 epoch, small data subset) to test pipeline quickly"
    )

    return parser.parse_args()


def main():
    """Main CLI entry point."""
    args = parse_arguments()

    if args.baseline:
        run_baseline_only(smoke_test=args.smoke_test)
    elif args.augmented:
        run_augmented_only(smoke_test=args.smoke_test)
    elif args.all:
        run_full_pipeline(smoke_test=args.smoke_test)
    elif args.compare:
        run_comparison_only()
    elif args.corrected:
        run_corrected_experiment(smoke_test=args.smoke_test)
    elif args.filtered:
        run_filtered_augmentation_experiment(smoke_test=args.smoke_test)
    elif args.experiment_b:
        run_augmentation_comparison_experiment(smoke_test=args.smoke_test)
    else:
        print("=" * 70)
        print("VAE-Based Synthetic Data Augmentation for Handwritten Digit Classification")
        print("=" * 70)
        print("Usage:")
        print("  python main.py --baseline          Run baseline CNN experiment")
        print("  python main.py --augmented         Run VAE augmentation experiment")
        print("  python main.py --all               Run complete pipeline & statistical evaluation")
        print("  python main.py --compare           Compare existing saved models & run McNemar's test (no training)")
        print("  python main.py --corrected         Run corrected experiment (fixed data split & validation)")
        print("  python main.py --corrected --smoke-test  Fast smoke test for corrected experiment")
        print("  python main.py --filtered          Run Experiment A (confidence-based filtered augmentation)")
        print("  python main.py --filtered --smoke-test   Fast smoke test for filtered experiment")
        print("  python main.py --experiment-b      Run Experiment B (controlled 5-way augmentation comparison)")
        print("  python main.py --experiment-b --smoke-test  Fast smoke test for Experiment B")
        print("  python main.py --smoke-test --all  Fast 1-epoch dry run to test pipeline")
        print("=" * 70)


if __name__ == "__main__":
    main()

