"""Experiments module for baseline CNN and VAE data augmentation."""

from experiments.baseline import load_mnist_data, run_baseline_experiment
from experiments.vae_augmentation import (
    generate_labeled_synthetic_data,
    run_vae_augmentation_experiment,
)
from experiments.corrected_experiment import run_corrected_experiment
from experiments.filtered_augmentation import run_filtered_augmentation_experiment
from experiments.augmentation_comparison import run_augmentation_comparison_experiment

__all__ = [
    "load_mnist_data",
    "run_baseline_experiment",
    "generate_labeled_synthetic_data",
    "run_vae_augmentation_experiment",
    "run_corrected_experiment",
    "run_filtered_augmentation_experiment",
    "run_augmentation_comparison_experiment",
]
