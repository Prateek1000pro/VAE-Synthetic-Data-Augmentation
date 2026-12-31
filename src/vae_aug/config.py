"""Validated configuration dataclasses and YAML loader."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Tuple
import yaml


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


@dataclass(frozen=True)
class VAEConfig:
    latent_dim: int = 16
    beta: float = 1.0
    epochs: int = 10
    batch_size: int = 128
    learning_rate: float = 0.001
    shuffle: bool = True


@dataclass(frozen=True)
class SamplingConfig:
    synthetic_per_class: int = 500
    noise_mean: float = 0.0
    noise_stddev: float = 0.5
    use_full_pool: bool = True
    legacy_pool_cap_per_class: int = 500
    interpolation_steps: int = 10


@dataclass(frozen=True)
class FilteringConfig:
    confidence_threshold: float = 0.80
    require_label_match: bool = True
    balance_per_class: bool = False


@dataclass(frozen=True)
class CNNConfig:
    epochs: int = 5
    batch_size: int = 128
    dropout_rate: float = 0.3
    optimizer: str = "adam"
    loss: str = "sparse_categorical_crossentropy"
    use_best_val_checkpoint: bool = False
    step_matched: bool = False


@dataclass(frozen=True)
class TraditionalAugConfig:
    rotation_factor: float = 0.03
    translation_height_factor: float = 0.08
    translation_width_factor: float = 0.08
    zoom_factor: Tuple[float, float] = (-0.05, 0.05)
    fill_mode: str = "constant"
    fill_value: float = 0.0


@dataclass(frozen=True)
class StatsConfig:
    mcnemar_exact: bool = True
    significance_alpha: float = 0.05
    bootstrap_samples: int = 2000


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

    return PlatformConfig(
        random_seed=int(repro.get("random_seed", 42)),
        enable_op_determinism=bool(repro.get("enable_op_determinism", True)),
        paths=PathConfig(
            repo_root=REPO_ROOT,
            legacy_outputs_dir=REPO_ROOT / p.get("legacy_outputs_dir", "outputs"),
            registry_dir=REPO_ROOT / p.get("registry_dir", "registry"),
            runs_dir=REPO_ROOT / p.get("runs_dir", "runs"),
            analyses_dir=REPO_ROOT / p.get("analyses_dir", "registry/analyses"),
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
