"""Convolutional Variational Autoencoder (VAE) implementation.

Faithfully reproduced from notebooks/VAE_Synthetic_Data_Augmentation.ipynb.
"""

from typing import Tuple
import tensorflow as tf
from tensorflow.keras import layers, Model
from config import LATENT_DIM, IMAGE_SHAPE, VAE_LEARNING_RATE


@tf.keras.utils.register_keras_serializable(package="models.vae")
class Sampling(layers.Layer):
    """Reparameterization trick: samples z = z_mean + exp(0.5 * z_log_var) * epsilon."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def call(self, inputs):
        z_mean, z_log_var = inputs
        epsilon = tf.random.normal(shape=tf.shape(z_mean))
        return z_mean + tf.exp(0.5 * z_log_var) * epsilon


def build_encoder(
    latent_dim: int = LATENT_DIM,
    input_shape: Tuple[int, int, int] = IMAGE_SHAPE
) -> Model:
    """Builds the convolutional encoder network.

    Architecture (from notebook):
    - Input: input_shape (28, 28, 1)
    - Conv2D(32, 3, strides=2, activation='relu', padding='same')
    - Conv2D(64, 3, strides=2, activation='relu', padding='same')
    - Flatten()
    - Dense(128, activation='relu')
    - z_mean: Dense(latent_dim)
    - z_log_var: Dense(latent_dim)
    - z: Sampling()([z_mean, z_log_var])
    """
    encoder_inputs = layers.Input(
        shape=input_shape,
        name="encoder_input"
    )

    x = layers.Conv2D(
        32,
        3,
        strides=2,
        activation="relu",
        padding="same"
    )(encoder_inputs)

    x = layers.Conv2D(
        64,
        3,
        strides=2,
        activation="relu",
        padding="same"
    )(x)

    x = layers.Flatten()(x)

    x = layers.Dense(
        128,
        activation="relu"
    )(x)

    # Latent distribution parameters
    z_mean = layers.Dense(
        latent_dim,
        name="z_mean"
    )(x)

    z_log_var = layers.Dense(
        latent_dim,
        name="z_log_var"
    )(x)

    # Sample latent vector
    z = Sampling(
        name="z"
    )([z_mean, z_log_var])

    encoder = Model(
        encoder_inputs,
        [z_mean, z_log_var, z],
        name="encoder"
    )

    return encoder


def build_decoder(
    latent_dim: int = LATENT_DIM
) -> Model:
    """Builds the convolutional decoder network.

    Architecture (from notebook):
    - Input: (latent_dim,)
    - Dense(7 * 7 * 64, activation='relu')
    - Reshape((7, 7, 64))
    - Conv2DTranspose(64, 3, strides=2, activation='relu', padding='same')
    - Conv2DTranspose(32, 3, strides=2, activation='relu', padding='same')
    - Conv2D(1, 3, activation='sigmoid', padding='same')
    """
    latent_inputs = layers.Input(
        shape=(latent_dim,),
        name="decoder_input"
    )

    x = layers.Dense(
        7 * 7 * 64,
        activation="relu"
    )(latent_inputs)

    x = layers.Reshape(
        (7, 7, 64)
    )(x)

    x = layers.Conv2DTranspose(
        64,
        3,
        strides=2,
        activation="relu",
        padding="same"
    )(x)

    x = layers.Conv2DTranspose(
        32,
        3,
        strides=2,
        activation="relu",
        padding="same"
    )(x)

    decoder_outputs = layers.Conv2D(
        1,
        3,
        activation="sigmoid",
        padding="same"
    )(x)

    decoder = Model(
        latent_inputs,
        decoder_outputs,
        name="decoder"
    )

    return decoder


class VAE(Model):
    """Variational Autoencoder combining encoder and decoder with custom train_step."""

    def __init__(self, encoder: Model, decoder: Model, **kwargs):
        super().__init__(**kwargs)
        self.encoder = encoder
        self.decoder = decoder

        self.total_loss_tracker = tf.keras.metrics.Mean(
            name="total_loss"
        )
        self.reconstruction_loss_tracker = tf.keras.metrics.Mean(
            name="reconstruction_loss"
        )
        self.kl_loss_tracker = tf.keras.metrics.Mean(
            name="kl_loss"
        )

    @property
    def metrics(self):
        return [
            self.total_loss_tracker,
            self.reconstruction_loss_tracker,
            self.kl_loss_tracker
        ]

    def train_step(self, data):
        # Handle input data if passed as tuple (data, label)
        if isinstance(data, tuple):
            data = data[0]

        with tf.GradientTape() as tape:
            # Encode input
            z_mean, z_log_var, z = self.encoder(data)

            # Decode latent representation
            reconstruction = self.decoder(z)

            # Reconstruction loss (binary crossentropy summed over spatial dimensions)
            reconstruction_loss = tf.reduce_mean(
                tf.reduce_sum(
                    tf.keras.losses.binary_crossentropy(
                        data,
                        reconstruction
                    ),
                    axis=(1, 2)
                )
            )

            # KL divergence loss
            kl_loss = -0.5 * tf.reduce_mean(
                tf.reduce_sum(
                    1 + z_log_var
                    - tf.square(z_mean)
                    - tf.exp(z_log_var),
                    axis=1
                )
            )

            # Total VAE loss
            total_loss = reconstruction_loss + kl_loss

        # Calculate gradients
        grads = tape.gradient(
            total_loss,
            self.trainable_weights
        )

        # Update weights
        self.optimizer.apply_gradients(
            zip(grads, self.trainable_weights)
        )

        # Update metrics
        self.total_loss_tracker.update_state(total_loss)
        self.reconstruction_loss_tracker.update_state(
            reconstruction_loss
        )
        self.kl_loss_tracker.update_state(kl_loss)

        return {
            "loss": self.total_loss_tracker.result(),
            "reconstruction_loss": self.reconstruction_loss_tracker.result(),
            "kl_loss": self.kl_loss_tracker.result()
        }

    def call(self, inputs):
        """Pass input through encoder then decoder."""
        _, _, z = self.encoder(inputs)
        return self.decoder(z)


def build_vae(
    latent_dim: int = LATENT_DIM,
    input_shape: Tuple[int, int, int] = IMAGE_SHAPE,
    learning_rate: float = VAE_LEARNING_RATE
) -> Tuple[VAE, Model, Model]:
    """Helper to instantiate and compile the complete VAE pipeline."""
    encoder = build_encoder(latent_dim=latent_dim, input_shape=input_shape)
    decoder = build_decoder(latent_dim=latent_dim)
    vae = VAE(encoder=encoder, decoder=decoder)

    vae.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate)
    )

    return vae, encoder, decoder
