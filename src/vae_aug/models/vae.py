"""Serializable Convolutional VAE with configurable beta and deterministic inference option.

Fixes Findings R2 (missing VAE get_config/from_config & registration) and R3
(unconditional stochastic decoding during reconstruction).
"""

from __future__ import annotations

from typing import Tuple
import tensorflow as tf
from tensorflow.keras import layers, Model


@tf.keras.utils.register_keras_serializable(package="vae_aug.models.vae")
class Sampling(layers.Layer):
    """Reparameterization trick: z = z_mean + exp(0.5 * z_log_var) * epsilon.

    Supports deterministic mean pass when ``training=False`` and ``use_mean_in_eval=True``.
    Defaults to ``use_mean_in_eval=False`` to remain backward-compatible with legacy checkpoints.
    """

    def __init__(self, use_mean_in_eval: bool = False, **kwargs):
        super().__init__(**kwargs)
        self.use_mean_in_eval = bool(use_mean_in_eval)

    def call(self, inputs, training: bool | None = None):
        z_mean, z_log_var = inputs
        if self.use_mean_in_eval and not training:
            return z_mean
        epsilon = tf.random.normal(shape=tf.shape(z_mean))
        return z_mean + tf.exp(0.5 * z_log_var) * epsilon

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"use_mean_in_eval": self.use_mean_in_eval})
        return cfg


def build_encoder(
    latent_dim: int = 16,
    input_shape: Tuple[int, int, int] = (28, 28, 1),
    use_mean_in_eval: bool = False,
) -> Model:
    encoder_inputs = layers.Input(shape=input_shape, name="encoder_input")
    x = layers.Conv2D(32, 3, strides=2, activation="relu", padding="same")(encoder_inputs)
    x = layers.Conv2D(64, 3, strides=2, activation="relu", padding="same")(x)
    x = layers.Flatten()(x)
    x = layers.Dense(128, activation="relu")(x)
    z_mean = layers.Dense(latent_dim, name="z_mean")(x)
    z_log_var = layers.Dense(latent_dim, name="z_log_var")(x)
    z = Sampling(use_mean_in_eval=use_mean_in_eval, name="z")([z_mean, z_log_var])
    return Model(encoder_inputs, [z_mean, z_log_var, z], name="encoder")


def build_decoder(latent_dim: int = 16) -> Model:
    latent_inputs = layers.Input(shape=(latent_dim,), name="decoder_input")
    x = layers.Dense(7 * 7 * 64, activation="relu")(latent_inputs)
    x = layers.Reshape((7, 7, 64))(x)
    x = layers.Conv2DTranspose(64, 3, strides=2, activation="relu", padding="same")(x)
    x = layers.Conv2DTranspose(32, 3, strides=2, activation="relu", padding="same")(x)
    outputs = layers.Conv2D(1, 3, activation="sigmoid", padding="same")(x)
    return Model(latent_inputs, outputs, name="decoder")


@tf.keras.utils.register_keras_serializable(package="vae_aug.models.vae")
class BetaVAE(Model):
    """Convolutional beta-VAE supporting full Keras save/load serialization."""

    def __init__(self, encoder: Model, decoder: Model, beta: float = 1.0, **kwargs):
        super().__init__(**kwargs)
        self.encoder = encoder
        self.decoder = decoder
        self.beta = float(beta)
        self.total_loss_tracker = tf.keras.metrics.Mean(name="loss")
        self.reconstruction_loss_tracker = tf.keras.metrics.Mean(name="reconstruction_loss")
        self.kl_loss_tracker = tf.keras.metrics.Mean(name="kl_loss")

    @property
    def metrics(self):
        return [
            self.total_loss_tracker,
            self.reconstruction_loss_tracker,
            self.kl_loss_tracker,
        ]

    def _compute_losses(self, data):
        z_mean, z_log_var, z = self.encoder(data, training=True)
        reconstruction = self.decoder(z, training=True)
        recon_loss = tf.reduce_mean(
            tf.reduce_sum(
                tf.keras.losses.binary_crossentropy(data, reconstruction),
                axis=(1, 2),
            )
        )
        kl_loss = -0.5 * tf.reduce_mean(
            tf.reduce_sum(
                1.0 + z_log_var - tf.square(z_mean) - tf.exp(z_log_var),
                axis=1,
            )
        )
        total_loss = recon_loss + self.beta * kl_loss
        return total_loss, recon_loss, kl_loss

    def train_step(self, data):
        if isinstance(data, tuple):
            data = data[0]
        with tf.GradientTape() as tape:
            total_loss, recon_loss, kl_loss = self._compute_losses(data)
        grads = tape.gradient(total_loss, self.trainable_weights)
        self.optimizer.apply_gradients(zip(grads, self.trainable_weights))
        self.total_loss_tracker.update_state(total_loss)
        self.reconstruction_loss_tracker.update_state(recon_loss)
        self.kl_loss_tracker.update_state(kl_loss)
        return {
            "loss": self.total_loss_tracker.result(),
            "reconstruction_loss": self.reconstruction_loss_tracker.result(),
            "kl_loss": self.kl_loss_tracker.result(),
        }

    def test_step(self, data):
        if isinstance(data, tuple):
            data = data[0]
        z_mean, z_log_var, z = self.encoder(data, training=False)
        reconstruction = self.decoder(z_mean, training=False)
        recon_loss = tf.reduce_mean(
            tf.reduce_sum(
                tf.keras.losses.binary_crossentropy(data, reconstruction),
                axis=(1, 2),
            )
        )
        kl_loss = -0.5 * tf.reduce_mean(
            tf.reduce_sum(
                1.0 + z_log_var - tf.square(z_mean) - tf.exp(z_log_var),
                axis=1,
            )
        )
        total_loss = recon_loss + self.beta * kl_loss
        self.total_loss_tracker.update_state(total_loss)
        self.reconstruction_loss_tracker.update_state(recon_loss)
        self.kl_loss_tracker.update_state(kl_loss)
        return {
            "loss": self.total_loss_tracker.result(),
            "reconstruction_loss": self.reconstruction_loss_tracker.result(),
            "kl_loss": self.kl_loss_tracker.result(),
        }

    def call(self, inputs, training: bool | None = None, use_mean: bool = True):
        z_mean, _z_log_var, z = self.encoder(inputs, training=training)
        latent = z_mean if (use_mean and not training) else z
        return self.decoder(latent, training=training)

    def get_config(self):
        cfg = super().get_config()
        cfg.update(
            {
                "encoder": tf.keras.utils.serialize_keras_object(self.encoder),
                "decoder": tf.keras.utils.serialize_keras_object(self.decoder),
                "beta": self.beta,
            }
        )
        return cfg

    @classmethod
    def from_config(cls, config):
        encoder = tf.keras.utils.deserialize_keras_object(config.pop("encoder"))
        decoder = tf.keras.utils.deserialize_keras_object(config.pop("decoder"))
        return cls(encoder=encoder, decoder=decoder, **config)


def build_vae(
    latent_dim: int = 16,
    input_shape: Tuple[int, int, int] = (28, 28, 1),
    learning_rate: float = 0.001,
    beta: float = 1.0,
) -> Tuple[BetaVAE, Model, Model]:
    encoder = build_encoder(latent_dim=latent_dim, input_shape=input_shape)
    decoder = build_decoder(latent_dim=latent_dim)
    vae = BetaVAE(encoder=encoder, decoder=decoder, beta=beta)
    vae.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate))
    return vae, encoder, decoder


def load_legacy_keras_model(path: str):
    """Loads legacy .keras encoder, decoder, or CNN safely (handles Sampling custom object)."""
    import models.vae as legacy_vae  # noqa: F401 - registers package="models.vae"

    return tf.keras.models.load_model(
        path,
        custom_objects={"Sampling": legacy_vae.Sampling},
        compile=False,
        safe_mode=True,
    )
