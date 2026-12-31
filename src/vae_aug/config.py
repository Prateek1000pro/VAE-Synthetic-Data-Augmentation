"""Validated configuration dataclasses and YAML loader."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Tuple
import yaml


VALID_FILL_MODES = ("constant", "reflect", "wrap", "nearest")
VALID_ENVIRONMENTS = ("development", "production", "test")
_TRUE_STRINGS = {"1", "true", "yes", "on"}
_FALSE_STRINGS = {"0", "false", "no", "off"}


class TrainingDisabledError(PermissionError):
    """Raised when training execution is attempted while ENABLE_TRAINING is disabled."""


def parse_env_bool(name: str, raw: str | None, *, default: bool) -> bool:
    """Strictly parses a boolean environment variable, raising ValueError on invalid tokens."""
    if raw is None or not raw.strip():
        return default
    norm = raw.strip().lower()
    if norm in _TRUE_STRINGS:
        return True
    if norm in _FALSE_STRINGS:
        return False
    raise ValueError(
        f"Invalid boolean value for {name}={raw!r}. "
        "Use one of: true/false, 1/0, yes/no, on/off."
    )


def _resolve_env_dir(name: str, raw: str | None, default_path: Path, repo_root: Path) -> Path:
    if raw is None or not raw.strip():
        return default_path
    cleaned = raw.strip()
    if "\x00" in cleaned:
        raise ValueError(f"Environment variable {name} must not contain NUL bytes.")
    candidate = Path(cleaned).expanduser()
    return candidate if candidate.is_absolute() else (repo_root / candidate)


def resolve_safe_keras_home() -> Path:
    """Returns explicit ``KERAS_HOME`` if set, else a per-user cache directory.

    Avoids predictable shared temp directories (e.g., ``/tmp/keras_home_vae_aug``)
    that risk collisions or symlink attacks on multi-user systems.
    """
    explicit = os.environ.get("KERAS_HOME", "").strip()
    if explicit:
        return Path(explicit).expanduser()
    if os.name == "nt":
        local_app_data = os.environ.get("LOCALAPPDATA", "").strip()
        base = Path(local_app_data) if local_app_data else (Path.home() / ".cache")
        return base / "vae_aug" / "keras"
    xdg_cache = os.environ.get("XDG_CACHE_HOME", "").strip()
    base = Path(xdg_cache).expanduser() if xdg_cache else (Path.home() / ".cache")
    return base / "vae_aug" / "keras"


def _check_finite(name: str, value: float) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite number, got bool {value!r}.")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite (not NaN/Inf), got {value!r}.")
    return fval


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIGS_DIR = REPO_ROOT / "configs"


@dataclass(frozen=True)
class PathConfig:
    repo_root: Path = REPO_ROOT
    legacy_outputs_dir: Path = REPO_ROOT / "outputs"
    registry_dir: Path = REPO_ROOT / "registry"
    runs_dir: Path = REPO_ROOT / "runs"
    analyses_dir: Path = REPO_ROOT / "registry" / "analyses"


@dataclass(frozen=True)
class DatasetConfig:
    image_shape: Tuple[int, int, int] = (28, 28, 1)
    num_classes: int = 10
    val_size: int = 6000
    stratified: bool = True

    def __post_init__(self) -> None:
        if len(self.image_shape) != 3 or any(int(d) <= 0 for d in self.image_shape):
            raise ValueError(f"image_shape must be 3 positive integers, got {self.image_shape}.")
        if self.num_classes < 2:
            raise ValueError(f"num_classes must be >= 2, got {self.num_classes}.")
        if self.val_size <= 0:
            raise ValueError(f"val_size must be positive, got {self.val_size}.")


@dataclass(frozen=True)
class VAEConfig:
    latent_dim: int = 16
    beta: float = 1.0
    epochs: int = 10
    batch_size: int = 128
    learning_rate: float = 0.001
    shuffle: bool = True

    def __post_init__(self) -> None:
        if self.latent_dim <= 0:
            raise ValueError(f"latent_dim must be positive, got {self.latent_dim}.")
        beta = _check_finite("beta", self.beta)
        if beta < 0.0:
            raise ValueError(f"beta must be >= 0, got {self.beta}.")
        if self.epochs <= 0:
            raise ValueError(f"VAE epochs must be positive, got {self.epochs}.")
        if self.batch_size <= 0:
            raise ValueError(f"VAE batch_size must be positive, got {self.batch_size}.")
        lr = _check_finite("learning_rate", self.learning_rate)
        if lr <= 0.0:
            raise ValueError(f"VAE learning_rate must be positive, got {self.learning_rate}.")


@dataclass(frozen=True)
class SamplingConfig:
    synthetic_per_class: int = 500
    noise_mean: float = 0.0
    noise_stddev: float = 0.5
    use_full_pool: bool = True
    legacy_pool_cap_per_class: int = 500
    interpolation_steps: int = 10

    def __post_init__(self) -> None:
        if self.synthetic_per_class <= 0:
            raise ValueError(f"synthetic_per_class must be positive, got {self.synthetic_per_class}.")
        _check_finite("noise_mean", self.noise_mean)
        ns = _check_finite("noise_stddev", self.noise_stddev)
        if ns < 0.0:
            raise ValueError(f"noise_stddev must be >= 0, got {self.noise_stddev}.")
        if self.legacy_pool_cap_per_class <= 0:
            raise ValueError(f"legacy_pool_cap_per_class must be positive, got {self.legacy_pool_cap_per_class}.")
        if self.interpolation_steps < 2:
            raise ValueError(f"interpolation_steps must be >= 2, got {self.interpolation_steps}.")


@dataclass(frozen=True)
class FilteringConfig:
    confidence_threshold: float = 0.80
    require_label_match: bool = True
    balance_per_class: bool = False

    def __post_init__(self) -> None:
        thr = _check_finite("confidence_threshold", self.confidence_threshold)
        if not (0.0 <= thr <= 1.0):
            raise ValueError(
                f"confidence_threshold must be within [0.0, 1.0], got {self.confidence_threshold}."
            )


@dataclass(frozen=True)
class CNNConfig:
    epochs: int = 5
    batch_size: int = 128
    dropout_rate: float = 0.3
    optimizer: str = "adam"
    loss: str = "sparse_categorical_crossentropy"
    use_best_val_checkpoint: bool = False
    step_matched: bool = False

    def __post_init__(self) -> None:
        if self.epochs <= 0:
            raise ValueError(f"CNN epochs must be positive, got {self.epochs}.")
        if self.batch_size <= 0:
            raise ValueError(f"CNN batch_size must be positive, got {self.batch_size}.")
        dr = _check_finite("dropout_rate", self.dropout_rate)
        if not (0.0 <= dr < 1.0):
            raise ValueError(f"dropout_rate must be in [0.0, 1.0), got {self.dropout_rate}.")


@dataclass(frozen=True)
class TraditionalAugConfig:
    rotation_factor: float = 0.03
    translation_height_factor: float = 0.08
    translation_width_factor: float = 0.08
    zoom_factor: Tuple[float, float] = (-0.05, 0.05)
    fill_mode: str = "constant"
    fill_value: float = 0.0

    def __post_init__(self) -> None:
        rf = _check_finite("rotation_factor", self.rotation_factor)
        if rf < 0.0:
            raise ValueError(f"rotation_factor must be >= 0, got {self.rotation_factor}.")
        th = _check_finite("translation_height_factor", self.translation_height_factor)
        tw = _check_finite("translation_width_factor", self.translation_width_factor)
        if th < 0.0 or tw < 0.0:
            raise ValueError(
                f"translation factors must be >= 0, got height={self.translation_height_factor}, width={self.translation_width_factor}."
            )
        if not isinstance(self.zoom_factor, (tuple, list)) or len(self.zoom_factor) != 2:
            raise ValueError(f"zoom_factor must be a (low, high) pair, got {self.zoom_factor!r}.")
        z_low = _check_finite("zoom_factor[0]", self.zoom_factor[0])
        z_high = _check_finite("zoom_factor[1]", self.zoom_factor[1])
        if z_low > z_high:
            raise ValueError(f"zoom_factor range is inverted (low > high): {self.zoom_factor!r}.")
        if self.fill_mode not in VALID_FILL_MODES:
            raise ValueError(f"fill_mode must be one of {list(VALID_FILL_MODES)}, got {self.fill_mode!r}.")
        _check_finite("fill_value", self.fill_value)


@dataclass(frozen=True)
class StatsConfig:
    mcnemar_exact: bool = True
    significance_alpha: float = 0.05
    bootstrap_samples: int = 2000

    def __post_init__(self) -> None:
        alpha = _check_finite("significance_alpha", self.significance_alpha)
        if not (0.0 < alpha < 1.0):
            raise ValueError(f"significance_alpha must be in (0.0, 1.0), got {self.significance_alpha}.")
        if self.bootstrap_samples <= 0:
            raise ValueError(f"bootstrap_samples must be positive, got {self.bootstrap_samples}.")


@dataclass(frozen=True)
class PlatformConfig:
    random_seed: int = 42
    enable_op_determinism: bool = True
    paths: PathConfig = field(default_factory=PathConfig)
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    vae: VAEConfig = field(default_factory=VAEConfig)
    sampling: SamplingConfig = field(default_factory=SamplingConfig)
    filtering: FilteringConfig = field(default_factory=FilteringConfig)
    cnn: CNNConfig = field(default_factory=CNNConfig)
    traditional_aug: TraditionalAugConfig = field(default_factory=TraditionalAugConfig)
    statistics: StatsConfig = field(default_factory=StatsConfig)


@dataclass(frozen=True)
class RuntimeEnvConfig:
    """Validated deployment/runtime configuration resolved from environment variables."""

    environment: str = "development"
    enable_training: bool = True
    cache_ttl_seconds: int = 60
    artifact_source_dir: Path | None = None
    outputs_dir_override: Path | None = None
    registry_dir_override: Path | None = None
    runs_dir_override: Path | None = None
    analyses_dir_override: Path | None = None


def load_runtime_env_config(environ: Dict[str, str] | None = None) -> RuntimeEnvConfig:
    """Loads and validates deployment environment variables with backward-compatible defaults.

    ``ENABLE_TRAINING`` defaults to ``False`` when ``VAE_LAB_ENV=production``, and ``True``
    otherwise so local development workflows remain unchanged.
    """
    env = os.environ if environ is None else environ
    raw_mode = env.get("VAE_LAB_ENV", "development").strip().lower()
    if raw_mode not in VALID_ENVIRONMENTS:
        raise ValueError(
            f"Invalid VAE_LAB_ENV={raw_mode!r}. Allowed values: {list(VALID_ENVIRONMENTS)}."
        )

    default_training = raw_mode != "production"
    enable_training = parse_env_bool("ENABLE_TRAINING", env.get("ENABLE_TRAINING"), default=default_training)

    raw_ttl = env.get("VAE_LAB_CACHE_TTL_SECONDS", "60").strip()
    try:
        ttl_val = int(raw_ttl)
    except ValueError as exc:
        raise ValueError(
            f"Invalid VAE_LAB_CACHE_TTL_SECONDS={raw_ttl!r}: must be an integer between 1 and 86400."
        ) from exc
    if not (1 <= ttl_val <= 86400):
        raise ValueError(
            f"VAE_LAB_CACHE_TTL_SECONDS must be between 1 and 86400, got {ttl_val}."
        )

    def _opt_path(key: str) -> Path | None:
        raw_p = env.get(key)
        if raw_p is None or not raw_p.strip():
            return None
        cleaned = raw_p.strip()
        if "\x00" in cleaned:
            raise ValueError(f"Environment variable {key} must not contain NUL bytes.")
        p = Path(cleaned).expanduser()
        return p if p.is_absolute() else (REPO_ROOT / p)

    raw_src = env.get("VAE_LAB_ARTIFACT_SOURCE_DIR")
    if raw_src and "://" in raw_src:
        raise ValueError(
            f"VAE_LAB_ARTIFACT_SOURCE_DIR must be a local mounted directory path, not a URL: {raw_src!r}."
        )

    return RuntimeEnvConfig(
        environment=raw_mode,
        enable_training=enable_training,
        cache_ttl_seconds=ttl_val,
        artifact_source_dir=_opt_path("VAE_LAB_ARTIFACT_SOURCE_DIR"),
        outputs_dir_override=_opt_path("VAE_LAB_OUTPUTS_DIR"),
        registry_dir_override=_opt_path("VAE_LAB_REGISTRY_DIR"),
        runs_dir_override=_opt_path("VAE_LAB_RUNS_DIR"),
        analyses_dir_override=_opt_path("VAE_LAB_ANALYSES_DIR"),
    )


def is_training_enabled(environ: Dict[str, str] | None = None) -> bool:
    """Returns whether model training is permitted under the active environment config."""
    return load_runtime_env_config(environ=environ).enable_training


def assert_training_enabled(environ: Dict[str, str] | None = None) -> None:
    """Raises ``TrainingDisabledError`` when training is disabled (read-only deployment mode)."""
    cfg = load_runtime_env_config(environ=environ)
    if not cfg.enable_training:
        raise TrainingDisabledError(
            f"Training is disabled in read-only mode (VAE_LAB_ENV={cfg.environment!r}, ENABLE_TRAINING=false). "
            "Set ENABLE_TRAINING=true explicitly to allow local experiment runs."
        )


def load_yaml(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def load_platform_config(configs_dir: Path = DEFAULT_CONFIGS_DIR) -> PlatformConfig:
    """Loads validated PlatformConfig from YAML files with safe defaults."""
    base = load_yaml(configs_dir / "base.yaml") if (configs_dir / "base.yaml").is_file() else {}
    vae_y = load_yaml(configs_dir / "vae.yaml") if (configs_dir / "vae.yaml").is_file() else {}
    exp_y = (
        load_yaml(configs_dir / "experiments" / "experiment_b.yaml")
        if (configs_dir / "experiments" / "experiment_b.yaml").is_file()
        else {}
    )

    ds = base.get("dataset", {})
    repro = base.get("reproducibility", {})
    p = base.get("paths", {})
    st = base.get("statistics", {})
    vc = vae_y.get("vae", {})
    sc = vae_y.get("sampling", {})
    fc = vae_y.get("filtering", {})
    cc = exp_y.get("cnn", {})
    ta = exp_y.get("traditional_augmentation", {})

    rt = load_runtime_env_config()
    legacy_out = _resolve_env_dir("VAE_LAB_OUTPUTS_DIR", str(rt.outputs_dir_override) if rt.outputs_dir_override else None, REPO_ROOT / p.get("legacy_outputs_dir", "outputs"), REPO_ROOT)
    reg_dir = _resolve_env_dir("VAE_LAB_REGISTRY_DIR", str(rt.registry_dir_override) if rt.registry_dir_override else None, REPO_ROOT / p.get("registry_dir", "registry"), REPO_ROOT)
    runs_dir = _resolve_env_dir("VAE_LAB_RUNS_DIR", str(rt.runs_dir_override) if rt.runs_dir_override else None, REPO_ROOT / p.get("runs_dir", "runs"), REPO_ROOT)
    analyses_dir = _resolve_env_dir("VAE_LAB_ANALYSES_DIR", str(rt.analyses_dir_override) if rt.analyses_dir_override else None, REPO_ROOT / p.get("analyses_dir", "registry/analyses"), REPO_ROOT)

    return PlatformConfig(
        random_seed=int(repro.get("random_seed", 42)),
        enable_op_determinism=bool(repro.get("enable_op_determinism", True)),
        paths=PathConfig(
            repo_root=REPO_ROOT,
            legacy_outputs_dir=legacy_out,
            registry_dir=reg_dir,
            runs_dir=runs_dir,
            analyses_dir=analyses_dir,
        ),
        dataset=DatasetConfig(
            image_shape=tuple(ds.get("image_shape", [28, 28, 1])),  # type: ignore[arg-type]
            num_classes=int(ds.get("num_classes", 10)),
            val_size=int(ds.get("val_size", 6000)),
            stratified=bool(ds.get("stratified", True)),
        ),
        vae=VAEConfig(
            latent_dim=int(vc.get("latent_dim", 16)),
            beta=float(vc.get("beta", 1.0)),
            epochs=int(vc.get("epochs", 10)),
            batch_size=int(vc.get("batch_size", 128)),
            learning_rate=float(vc.get("learning_rate", 0.001)),
            shuffle=bool(vc.get("shuffle", True)),
        ),
        sampling=SamplingConfig(
            synthetic_per_class=int(sc.get("synthetic_per_class", 500)),
            noise_mean=float(sc.get("noise_mean", 0.0)),
            noise_stddev=float(sc.get("noise_stddev", 0.5)),
            use_full_pool=bool(sc.get("use_full_pool", True)),
            legacy_pool_cap_per_class=int(sc.get("legacy_pool_cap_per_class", 500)),
            interpolation_steps=int(sc.get("interpolation_steps", 10)),
        ),
        filtering=FilteringConfig(
            confidence_threshold=float(fc.get("confidence_threshold", 0.80)),
            require_label_match=bool(fc.get("require_label_match", True)),
            balance_per_class=bool(fc.get("balance_per_class", False)),
        ),
        cnn=CNNConfig(
            epochs=int(cc.get("epochs", 5)),
            batch_size=int(cc.get("batch_size", 128)),
            dropout_rate=float(cc.get("dropout_rate", 0.3)),
            optimizer=str(cc.get("optimizer", "adam")),
            loss=str(cc.get("loss", "sparse_categorical_crossentropy")),
            use_best_val_checkpoint=bool(cc.get("use_best_val_checkpoint", False)),
            step_matched=bool(cc.get("step_matched", False)),
        ),
        traditional_aug=TraditionalAugConfig(
            rotation_factor=float(ta.get("rotation_factor", 0.03)),
            translation_height_factor=float(ta.get("translation_height_factor", 0.08)),
            translation_width_factor=float(ta.get("translation_width_factor", 0.08)),
            zoom_factor=tuple(ta.get("zoom_factor", [-0.05, 0.05])),  # type: ignore[arg-type]
            fill_mode=str(ta.get("fill_mode", "constant")),
            fill_value=float(ta.get("fill_value", 0.0)),
        ),
        statistics=StatsConfig(
            mcnemar_exact=bool(st.get("mcnemar_exact", True)),
            significance_alpha=float(st.get("significance_alpha", 0.05)),
            bootstrap_samples=int(st.get("bootstrap_samples", 2000)),
        ),
    )


def ensure_run_dirs(base_dir: Path, subdirs: List[str] | None = None) -> Dict[str, Path]:
    """Creates a standardized run directory structure and returns subdir mapping.

    Replaces duplicated ensure_*_directories() helpers from legacy config.py.
    """
    names = subdirs or ["models", "data", "plots", "results"]
    base_dir.mkdir(parents=True, exist_ok=True)
    result: Dict[str, Path] = {"root": base_dir}
    for name in names:
        p = base_dir / name
        p.mkdir(parents=True, exist_ok=True)
        result[name] = p
    return result
