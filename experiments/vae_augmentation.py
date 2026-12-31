"""VAE training, synthetic sample generation, and augmented CNN experiment.

Faithfully reproduced from notebooks/VAE_Synthetic_Data_Augmentation.ipynb.
"""

import json
from typing import Tuple, Dict, Any, Optional, List
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from config import (
    LATENT_DIM,
    VAE_EPOCHS,
    VAE_BATCH_SIZE,
    VAE_LEARNING_RATE,
    VAE_SHUFFLE,
    SYNTHETIC_PER_CLASS,
    SYNTHETIC_NOISE_STDDEV,
    NUM_CLASSES,
    CNN_EPOCHS,
    CNN_BATCH_SIZE,
    CNN_VALIDATION_SPLIT,
    CNN_SHUFFLE,
    GENERATED_IMAGES_DIR,
    RECONSTRUCTIONS_DIR,
    PLOTS_DIR,
    RESULTS_DIR,
    ensure_directories,
)
from models.vae import build_vae
from models.cnn import build_cnn
from experiments.baseline import load_mnist_data
from evaluation.metrics import (
    compute_classification_metrics,
    plot_confusion_matrix,
)


def plot_and_save_vae_loss(
    history_loss: List[float],
    save_path: Optional[str] = None
) -> None:
    """Plots VAE training loss matching notebook Cell 15."""
    plt.figure(figsize=(8, 5))
    plt.plot(history_loss, marker="o")
    plt.title("VAE Training Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Total Loss")
    plt.grid(True)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300)
    plt.close()


def save_reconstructions_preview(
    encoder: tf.keras.Model,
    decoder: tf.keras.Model,
    x_test: np.ndarray,
    num_samples: int = 10,
    save_path: Optional[str] = None
) -> None:
    """Compares original and reconstructed images matching notebook Cell 16."""
    sample_images = x_test[:num_samples]
    _, _, z_test = encoder(sample_images)
    reconstructed_images = decoder(z_test)

    plt.figure(figsize=(12, 5))
    for i in range(num_samples):
        # Original image
        plt.subplot(2, num_samples, i + 1)
        plt.imshow(sample_images[i].squeeze(), cmap="gray")
        plt.title("Original")
        plt.axis("off")

        # Reconstructed image
        plt.subplot(2, num_samples, i + num_samples + 1)
        plt.imshow(reconstructed_images[i].numpy().squeeze(), cmap="gray")
        plt.title("VAE")
        plt.axis("off")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300)
    plt.close()


def save_random_synthetic_preview(
    decoder: tf.keras.Model,
    latent_dim: int = LATENT_DIM,
    num_samples: int = 10,
    save_path: Optional[str] = None
) -> None:
    """Generates and saves synthetic images from random prior matching notebook Cell 17."""
    random_latent_vectors = tf.random.normal(shape=(num_samples, latent_dim))
    synthetic_images = decoder(random_latent_vectors)

    plt.figure(figsize=(12, 3))
    for i in range(num_samples):
        plt.subplot(2, 5, i + 1)
        plt.imshow(synthetic_images[i].numpy().squeeze(), cmap="gray")
        plt.title("Synthetic")
        plt.axis("off")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300)
    plt.close()


def save_latent_interpolation_preview(
    encoder: tf.keras.Model,
    decoder: tf.keras.Model,
    x_test: np.ndarray,
    steps: int = 10,
    save_path: Optional[str] = None
) -> None:
    """Generates latent space interpolation between two test images matching Cell 18."""
    image1 = x_test[0:1]
    image2 = x_test[1:2]

    _, _, z1 = encoder(image1)
    _, _, z2 = encoder(image2)

    interpolated_latents = []
    for alpha in np.linspace(0, 1, steps):
        z_interpolated = (1 - alpha) * z1 + alpha * z2
        interpolated_latents.append(z_interpolated)

    interpolated_latents = tf.concat(interpolated_latents, axis=0)
    interpolated_images = decoder(interpolated_latents)

    plt.figure(figsize=(15, 2))
    for i in range(steps):
        plt.subplot(1, steps, i + 1)
        plt.imshow(interpolated_images[i].numpy().squeeze(), cmap="gray")
        plt.axis("off")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300)
    plt.close()


def generate_labeled_synthetic_data(
    encoder: tf.keras.Model,
    decoder: tf.keras.Model,
    x_train: np.ndarray,
    y_train: np.ndarray,
    synthetic_per_class: int = SYNTHETIC_PER_CLASS,
    noise_stddev: float = SYNTHETIC_NOISE_STDDEV,
    num_classes: int = NUM_CLASSES,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generates labeled synthetic images matching notebook Cell 19.

    For each digit class:
    1. Select first 500 training images of that digit.
    2. Encode them to mean latent vectors: z_mean_digit.
    3. Randomly sample indices with replacement.
    4. Add Gaussian noise (mean=0.0, stddev=0.5).
    5. Pass perturbed latents through the decoder.
    6. Assign the digit label.
    """
    synthetic_images_list = []
    synthetic_labels_list = []

    for digit in range(num_classes):
        digit_mask = (y_train == digit)
        digit_images = x_train[digit_mask][:500]

        if len(digit_images) == 0:
            continue

        z_mean_digit, _, _ = encoder(digit_images)

        indices = np.random.choice(
            len(z_mean_digit),
            synthetic_per_class,
            replace=True
        )

        selected_latents = tf.gather(z_mean_digit, indices)

        noise = tf.random.normal(
            shape=tf.shape(selected_latents),
            mean=0.0,
            stddev=noise_stddev
        )

        new_latents = selected_latents + noise
        generated = decoder(new_latents).numpy()

        synthetic_images_list.append(generated)
        synthetic_labels_list.append(
            np.full(synthetic_per_class, digit)
        )

    synthetic_images = np.concatenate(synthetic_images_list, axis=0)
    synthetic_labels = np.concatenate(synthetic_labels_list, axis=0)

    return synthetic_images, synthetic_labels


def save_labeled_synthetic_preview(
    synthetic_images: np.ndarray,
    synthetic_labels: np.ndarray,
    synthetic_per_class: int = SYNTHETIC_PER_CLASS,
    num_classes: int = NUM_CLASSES,
    save_path: Optional[str] = None
) -> None:
    """Visualizes first synthetic image of each digit class matching notebook Cell 20."""
    plt.figure(figsize=(10, 4))
    for digit in range(num_classes):
        index = digit * synthetic_per_class
        plt.subplot(2, 5, digit + 1)
        plt.imshow(synthetic_images[index].squeeze(), cmap="gray")
        plt.title(f"Label: {synthetic_labels[index]}")
        plt.axis("off")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300)
    plt.close()


def run_vae_augmentation_experiment(
    vae_epochs: int = VAE_EPOCHS,
    vae_batch_size: int = VAE_BATCH_SIZE,
    synthetic_per_class: int = SYNTHETIC_PER_CLASS,
    cnn_epochs: int = CNN_EPOCHS,
    cnn_batch_size: int = CNN_BATCH_SIZE,
    validation_split: float = CNN_VALIDATION_SPLIT,
    shuffle: bool = CNN_SHUFFLE,
    save_models: bool = True,
    save_results: bool = True,
    save_artifacts: bool = True,
    subset_size: Optional[int] = None,
    verbose: int = 1
) -> Dict[str, Any]:
    """Executes the complete VAE training, synthetic generation, and augmented CNN training."""
    ensure_directories()

    (x_train, y_train), (x_test, y_test) = load_mnist_data()

    if subset_size is not None and subset_size > 0:
        x_train = x_train[:subset_size]
        y_train = y_train[:subset_size]
        x_test = x_test[:min(subset_size, len(x_test))]
        y_test = y_test[:min(subset_size, len(y_test))]

    # 1. Build and train VAE
    if verbose:
        print("=" * 60)
        print("1. Training Variational Autoencoder (VAE)")
        print("=" * 60)

    vae, encoder, decoder = build_vae(
        latent_dim=LATENT_DIM,
        learning_rate=VAE_LEARNING_RATE
    )

    vae_history = vae.fit(
        x_train,
        epochs=vae_epochs,
        batch_size=vae_batch_size,
        shuffle=VAE_SHUFFLE,
        verbose=verbose
    )

    # 2. Save visualizations/artifacts
    if save_artifacts:
        loss_path = PLOTS_DIR / "vae_training_loss.png"
        plot_and_save_vae_loss(vae_history.history.get("loss", []), str(loss_path))

        reconstruction_path = RECONSTRUCTIONS_DIR / "reconstructions.png"
        save_reconstructions_preview(encoder, decoder, x_test, save_path=str(reconstruction_path))

        random_synthetic_path = GENERATED_IMAGES_DIR / "random_synthetic_samples.png"
        save_random_synthetic_preview(decoder, save_path=str(random_synthetic_path))

        interpolation_path = RECONSTRUCTIONS_DIR / "latent_interpolation.png"
        save_latent_interpolation_preview(encoder, decoder, x_test, save_path=str(interpolation_path))

    # 3. Generate labeled synthetic data
    if verbose:
        print("\n" + "=" * 60)
        print("2. Generating Labeled Synthetic Data")
        print(f"Target: {synthetic_per_class} samples per class (10 classes)")
        print("=" * 60)

    synthetic_images, synthetic_labels = generate_labeled_synthetic_data(
        encoder=encoder,
        decoder=decoder,
        x_train=x_train,
        y_train=y_train,
        synthetic_per_class=synthetic_per_class,
        noise_stddev=SYNTHETIC_NOISE_STDDEV,
        num_classes=NUM_CLASSES,
    )

    if verbose:
        print("Synthetic images shape:", synthetic_images.shape)
        print("Synthetic labels shape:", synthetic_labels.shape)

    if save_artifacts:
        labeled_synthetic_path = GENERATED_IMAGES_DIR / "labeled_synthetic_samples.png"
        save_labeled_synthetic_preview(
            synthetic_images,
            synthetic_labels,
            synthetic_per_class=synthetic_per_class,
            save_path=str(labeled_synthetic_path)
        )

    # 4. Create augmented training dataset (Real + Synthetic)
    x_augmented = np.concatenate([x_train, synthetic_images], axis=0)
    y_augmented = np.concatenate([y_train, synthetic_labels], axis=0)

    if verbose:
        print("Original training images:", x_train.shape[0])
        print("Synthetic images:", synthetic_images.shape[0])
        print("Augmented training images:", x_augmented.shape[0])
        print("Augmented labels:", y_augmented.shape[0])

    # 5. Build and train CNN with augmented data
    if verbose:
        print("\n" + "=" * 60)
        print("3. Training CNN on Augmented Dataset")
        print("=" * 60)

    augmented_cnn = build_cnn()

    augmented_history = augmented_cnn.fit(
        x_augmented,
        y_augmented,
        epochs=cnn_epochs,
        batch_size=cnn_batch_size,
        validation_split=validation_split,
        shuffle=shuffle,
        verbose=verbose
    )

    # 6. Evaluate on the same untouched test set
    augmented_loss, augmented_accuracy = augmented_cnn.evaluate(
        x_test,
        y_test,
        verbose=0
    )

    if verbose:
        print(f"Augmented CNN Test Accuracy: {augmented_accuracy * 100:.2f}%")

    y_pred_prob = augmented_cnn.predict(x_test, verbose=0)
    y_pred = np.argmax(y_pred_prob, axis=1)

    metrics = compute_classification_metrics(y_test, y_pred)

    if verbose:
        print("\nClassification Report - VAE-Augmented CNN")
        print(metrics["classification_report"])

    if save_artifacts:
        cm_path = PLOTS_DIR / "confusion_matrix_augmented.png"
        plot_confusion_matrix(y_test, y_pred, save_path=cm_path)

    results = {
        "model_name": "VAE-Augmented CNN",
        "training_samples": int(len(x_augmented)),
        "real_training_samples": int(len(x_train)),
        "synthetic_samples": int(len(synthetic_images)),
        "test_loss": float(augmented_loss),
        "test_accuracy": float(augmented_accuracy),
        "test_accuracy_pct": float(augmented_accuracy * 100.0),
        "metrics": metrics,
        "history": {k: [float(val) for val in v] for k, v in augmented_history.history.items()},
    }

    if save_results:
        results_file = RESULTS_DIR / "augmented_results.json"
        with open(results_file, "w", encoding="utf-8") as f:
            json.dump(
                {
                    k: v for k, v in results.items()
                    if k != "metrics" or "classification_report" not in v
                },
                f,
                indent=4
            )

    if save_models:
        augmented_cnn.save(RESULTS_DIR / "vae_augmented_cnn.keras")
        encoder.save(RESULTS_DIR / "vae_encoder.keras")
        decoder.save(RESULTS_DIR / "vae_decoder.keras")

    return {
        "vae": vae,
        "encoder": encoder,
        "decoder": decoder,
        "augmented_cnn": augmented_cnn,
        "synthetic_images": synthetic_images,
        "synthetic_labels": synthetic_labels,
        "test_loss": augmented_loss,
        "test_accuracy": augmented_accuracy,
        "y_pred": y_pred,
        "metrics": metrics,
        "x_test": x_test,
        "y_test": y_test,
        "results_summary": results,
    }
