"""Unified CLI for the upgraded VAE Synthetic Data Augmentation platform."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from vae_aug.config import TrainingDisabledError, assert_training_enabled, load_platform_config  # noqa: E402
from vae_aug.health import build_health_report  # noqa: E402
from vae_aug.registry.hydration import hydrate_artifacts_from_local  # noqa: E402
from vae_aug.registry.manager import (  # noqa: E402
    LockAcquisitionError,
    load_registry_index,
    resolve_run_split_config,
    validate_run_prefix,
    write_registry_index,
)


def resolve_cli_run(run_id: str, repo_root: Path = ROOT, runs_dir: Path | None = None) -> dict:
    """Resolves a registered or dynamically discovered completed run by ``run_id``."""
    if not isinstance(run_id, str) or not run_id.strip():
        raise ValueError("--run-id must be a non-empty string.")
    index = load_registry_index(repo_root=repo_root, discover_runs=True, runs_dir=runs_dir)
    runs = index.get("runs", [])
    for entry in runs:
        if entry.get("run_id") == run_id:
            return entry
    available = [str(r.get("run_id")) for r in runs]
    raise ValueError(f"Unknown run_id {run_id!r}. Available runs: {available}")


def format_health_summary(report: dict) -> str:
    """Formats a health report dict into a concise human-readable terminal summary."""
    reg = report.get("registry") or {}
    app_status = str(report.get("app_status", "unknown")).upper()
    artifact_status = str(report.get("artifact_status", "unknown")).upper()
    run_count = int(reg.get("run_count", 0))
    models_expected = int(reg.get("models_expected", 0))
    data_expected = int(reg.get("data_files_expected", 0))
    mismatches = len(report.get("hash_mismatches") or [])
    missing_models = len(report.get("missing_models") or [])
    missing_data = len(report.get("missing_data") or [])
    training = "ENABLED" if report.get("training_enabled") else "DISABLED"
    lines = [
        "VAE LAB HEALTH",
        f"Application: {app_status}",
        f"Artifacts: {artifact_status}",
        f"Runs: {run_count}",
        f"Models: {models_expected}",
        f"Data files: {data_expected}",
        f"Mismatches: {mismatches}",
    ]
    if missing_models or missing_data:
        lines.append(f"Missing: {missing_models} models, {missing_data} data files")
    if report.get("hashes_verified"):
        d_ver = int(report.get("data_hashes_verified_count", 0))
        d_unt = int(report.get("data_hashes_untracked_count", 0))
        if d_unt:
            lines.append(f"Data hashes: {d_ver} verified, {d_unt} untracked")
        else:
            lines.append(f"Data hashes: {d_ver} verified")
    mnist_cache = report.get("mnist_cache")
    if isinstance(mnist_cache, dict) and mnist_cache.get("status"):
        lines.append(f"MNIST cache: {str(mnist_cache['status']).upper()}")
    lines.append(f"Training: {training}")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="VAE Synthetic Data Augmentation Platform CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    index_p = sub.add_parser("index", help="Build registry/index.json from existing outputs/ and runs/")
    index_p.add_argument(
        "--allow-write",
        action="store_true",
        help="Explicitly allow rewriting registry/index.json in read-only/production mode",
    )

    sub.add_parser("list", help="List archived and dynamically discovered completed runs")

    inspect_p = sub.add_parser("inspect", help="Inspect metadata and resolved split configuration for a run")
    inspect_p.add_argument("--run-id", required=True, help="Registered or discovered run_id to inspect")

    health_p = sub.add_parser("health", help="Report lightweight app status and research-artifact readiness")
    health_p.add_argument("--verify-hashes", action="store_true", help="Also verify SHA-256 checksums of present artifacts")
    health_p.add_argument("--strict", action="store_true", help="Exit non-zero if artifact_status is not ready")
    health_p.add_argument("--summary", action="store_true", help="Print a concise human-readable summary instead of JSON")

    hydrate_p = sub.add_parser("hydrate", help="Hydrate missing artifacts from a local mounted directory with SHA-256 checks")
    hydrate_p.add_argument("--source-dir", required=True, help="Local directory containing archived outputs/ or registry/analyses/")
    hydrate_p.add_argument("--dry-run", action="store_true", help="Verify and report without copying files")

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
    return parser


def main(
    argv: list[str] | None = None,
    repo_root: Path = ROOT,
    configs_dir: Path | None = None,
) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "index":
        if not args.allow_write:
            try:
                assert_training_enabled()
            except TrainingDisabledError as exc:
                print(
                    f"Error: {exc} Pass --allow-write to explicitly refresh registry/index.json in read-only mode.",
                    file=sys.stderr,
                )
                return 3
        dest = write_registry_index(repo_root=repo_root)
        print(f"Indexed artifacts to {dest}")
        return 0
    if args.command == "list":
        index = load_registry_index(repo_root=repo_root, discover_runs=True)
        for r in index.get("runs", []):
            tag = "ARCHIVED" if r.get("read_only", False) else "NEW"
            print(f"[{tag}] {r['run_id']}  |  {r.get('integrity_badge', '')}  |  {r.get('display_name', '')}")
        diags = index.get("discovery_diagnostics", [])
        if diags:
            print(f"\nDiscovery diagnostics ({len(diags)} skipped):")
            for d in diags:
                print(f"  - {d['path']}: {d['reason']}")
        return 0
    if args.command == "inspect":
        try:
            entry = resolve_cli_run(args.run_id, repo_root=repo_root)
        except ValueError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 2
        try:
            split_info = resolve_run_split_config(entry)
        except ValueError as exc:
            split_info = {"error": str(exc)}
        payload = {
            "run_id": entry["run_id"],
            "display_name": entry.get("display_name"),
            "integrity_badge": entry.get("integrity_badge"),
            "read_only": entry.get("read_only", False),
            "source_dir": entry.get("source_dir"),
            "split_config": split_info,
            "model_count": len(entry.get("models", [])),
            "data_file_keys": sorted((entry.get("data_files") or {}).keys()),
            "summary_rows": entry.get("summary_rows", []),
        }
        print(json.dumps(payload, indent=2))
        return 0
    if args.command == "health":
        report = build_health_report(repo_root=repo_root, verify_hashes=args.verify_hashes)
        if args.summary:
            print(format_health_summary(report))
        else:
            print(json.dumps(report, indent=2))
        if args.strict and report["artifact_status"] != "ready":
            return 1
        return 0
    if args.command == "hydrate":
        try:
            summary = hydrate_artifacts_from_local(
                source_dir=args.source_dir,
                repo_root=repo_root,
                dry_run=args.dry_run,
            )
        except (ValueError, FileNotFoundError, OSError) as exc:
            print(f"Hydration error: {type(exc).__name__}: {exc}", file=sys.stderr)
            return 2
        print(json.dumps(summary, indent=2))
        return 0 if summary["ok"] else 1
    if args.command == "run":
        try:
            assert_training_enabled()
            safe_prefix = validate_run_prefix(args.prefix)
            cfg = load_platform_config(configs_dir=configs_dir) if configs_dir is not None else load_platform_config()
        except TrainingDisabledError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 3
        except Exception as exc:
            print(f"Configuration error: {type(exc).__name__}: {exc}", file=sys.stderr)
            return 2
        try:
            from vae_aug.pipelines.runner import run_controlled_experiment

            res = run_controlled_experiment(
                cfg=cfg,
                seeds=args.seeds,
                variants=args.variants,
                run_prefix=safe_prefix,
                smoke_test=args.smoke_test,
                step_matched=args.step_matched,
                use_best_val_checkpoint=args.best_val_ckpt,
                use_full_pool=not args.legacy_pool_cap,
                balance_per_class=args.balance_filter,
                confidence_threshold=args.threshold,
            )
        except TrainingDisabledError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 3
        except LockAcquisitionError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 3
        print(res["summary_df"].to_string(index=False))
        print(f"\nSaved isolated run under: {res['run_dir']}")
        try:
            write_registry_index(repo_root=repo_root)
        except (LockAcquisitionError, OSError, ValueError, RuntimeError) as idx_exc:
            print(
                f"Warning: Experiment completed successfully and was saved under {res['run_dir']}, "
                f"but post-run registry indexing failed ({type(idx_exc).__name__}: {idx_exc}).",
                file=sys.stderr,
            )
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
