"""Unified CLI for the upgraded VAE Synthetic Data Augmentation platform."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from vae_aug.config import load_platform_config  # noqa: E402
from vae_aug.pipelines.runner import run_controlled_experiment  # noqa: E402
from vae_aug.registry.manager import write_registry_index  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="VAE Synthetic Data Augmentation Platform CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("index", help="Build read-only registry/index.json from existing outputs/ and runs/")

    run_p = sub.add_parser("run", help="Run a new isolated experiment under runs/<run_id>/")
    run_p.add_argument("--smoke-test", action="store_true")
    run_p.add_argument("--seeds", type=int, nargs="+", default=None)
    run_p.add_argument("--variants", nargs="+", default=["A", "B", "C", "D", "E"])
    run_p.add_argument("--step-matched", action="store_true")
    run_p.add_argument("--best-val-ckpt", action="store_true")
    run_p.add_argument("--legacy-pool-cap", action="store_true", help="Cap source pool at 500/class (legacy behavior)")
    run_p.add_argument("--balance-filter", action="store_true")
    run_p.add_argument("--threshold", type=float, default=None)
    run_p.add_argument("--prefix", type=str, default="exp")

    args = parser.parse_args()
    cfg = load_platform_config()

    if args.command == "index":
        dest = write_registry_index(repo_root=ROOT)
        print(f"Indexed artifacts to {dest}")
    elif args.command == "run":
        res = run_controlled_experiment(
            cfg=cfg,
            seeds=args.seeds,
            variants=args.variants,
            run_prefix=args.prefix,
            smoke_test=args.smoke_test,
            step_matched=args.step_matched,
            use_best_val_checkpoint=args.best_val_ckpt,
            use_full_pool=not args.legacy_pool_cap,
            balance_per_class=args.balance_filter,
            confidence_threshold=args.threshold,
        )
        print(res["summary_df"].to_string(index=False))
        print(f"\nSaved isolated run under: {res['run_dir']}")
        write_registry_index(repo_root=ROOT)


if __name__ == "__main__":
    main()
