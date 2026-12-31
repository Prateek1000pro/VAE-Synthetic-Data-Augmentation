"""Central configuration for VAE-Based Synthetic Data Augmentation experiment.

All parameters match the source Jupyter notebook:
notebooks/VAE_Synthetic_Data_Augmentation.ipynb
"""

from pathlib import Path

# ==============================================================================
# Directory Paths
# ==============================================================================
BASE_DIR = Path(__file__).resolve().parent

OUTPUTS_DIR = BASE_DIR / "outputs"
GENERATED_IMAGES_DIR = OUTPUTS_DIR / "generated_images"
RECONSTRUCTIONS_DIR = OUTPUTS_DIR / "reconstructions"
PLOTS_DIR = OUTPUTS_DIR / "plots"
RESULTS_DIR = OUTPUTS_DIR / "results"

ALL_OUTPUT_DIRS = [
    OUTPUTS_DIR,
    GENERATED_IMAGES_DIR,
    RECONSTRUCTIONS_DIR,
    PLOTS_DIR,
    RESULTS_DIR,
]

# Corrected experiment directories
CORRECTED_OUTPUTS_DIR = OUTPUTS_DIR / "corrected_experiment"
CORRECTED_SMOKE_TEST_DIR = CORRECTED_OUTPUTS_DIR / "smoke_test"

# Filtered augmentation experiment directories
FILTERED_OUTPUTS_DIR = OUTPUTS_DIR / "filtered_experiment"
FILTERED_SMOKE_TEST_DIR = FILTERED_OUTPUTS_DIR / "smoke_test"
FILTER_CONFIDENCE_THRESHOLD = 0.80

# Experiment B directories (Controlled comparison of 5 augmentation strategies)
EXPERIMENT_B_OUTPUTS_DIR = OUTPUTS_DIR / "experiment_b"
EXPERIMENT_B_SMOKE_TEST_DIR = EXPERIMENT_B_OUTPUTS_DIR / "smoke_test"


def ensure_directories():
    """Ensure all required output directories exist."""
    for directory in ALL_OUTPUT_DIRS:
        directory.mkdir(parents=True, exist_ok=True)


def ensure_corrected_directories(base_dir: Path):
    """Ensure required directory structure for corrected experiment exists."""
    base_dir.mkdir(parents=True, exist_ok=True)
    for sub in ["models", "data", "plots", "results"]:
        (base_dir / sub).mkdir(parents=True, exist_ok=True)


def ensure_filtered_directories(base_dir: Path):
    """Ensure required directory structure for filtered augmentation experiment exists."""
    base_dir.mkdir(parents=True, exist_ok=True)
    for sub in ["models", "data", "plots", "results"]:
        (base_dir / sub).mkdir(parents=True, exist_ok=True)


def ensure_experiment_b_directories(base_dir: Path):
    """Ensure required directory structure for Experiment B exists."""
    base_dir.mkdir(parents=True, exist_ok=True)
    for sub in ["models", "data", "plots", "results"]:
        (base_dir / sub).mkdir(parents=True, exist_ok=True)


# ==============================================================================
# Dataset Configuration (MNIST)
# ==============================================================================
IMAGE_SHAPE = (28, 28, 1)
NUM_CLASSES = 10
NUM_TRAIN_SAMPLES = 60000
NUM_TEST_SAMPLES = 10000

# ==============================================================================
# Random Seed
# ==============================================================================
RANDOM_SEED = 42

# ==============================================================================
# VAE Architecture & Training Parameters (from notebook)
# ==============================================================================
LATENT_DIM = 16
VAE_EPOCHS = 10
VAE_BATCH_SIZE = 128
VAE_LEARNING_RATE = 0.001
VAE_SHUFFLE = True

# ==============================================================================
# Synthetic Generation Parameters (from notebook)
# ==============================================================================
SYNTHETIC_PER_CLASS = 500
TOTAL_SYNTHETIC_SAMPLES = 5000  # 10 classes * 500 per class
SYNTHETIC_NOISE_MEAN = 0.0
SYNTHETIC_NOISE_STDDEV = 0.5
NUM_VISUALIZATION_SAMPLES = 10
INTERPOLATION_STEPS = 10

# Total augmented training size: 60,000 real + 5,000 synthetic = 65,000
AUGMENTED_TRAIN_SAMPLES = 65000

# Corrected experiment sample counts (no validation leakage)
CORRECTED_REAL_TRAIN_SAMPLES = 54000
CORRECTED_REAL_VAL_SAMPLES = 6000
CORRECTED_AUGMENTED_TRAIN_SAMPLES = 59000  # 54,000 real + 5,000 synthetic

# ==============================================================================
# CNN Architecture & Training Parameters (from notebook)
# ==============================================================================
CNN_EPOCHS = 5
CNN_BATCH_SIZE = 128
CNN_VALIDATION_SPLIT = 0.1
CNN_SHUFFLE = True
CNN_DROPOUT = 0.3
CNN_OPTIMIZER = "adam"
CNN_LOSS = "sparse_categorical_crossentropy"
CNN_METRICS = ["accuracy"]

# ==============================================================================
# Statistical Testing Parameters
# ==============================================================================
MCNEMAR_EXACT = True
SIGNIFICANCE_ALPHA = 0.05
