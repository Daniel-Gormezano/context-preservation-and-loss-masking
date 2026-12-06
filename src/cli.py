"""One command for the complete, resumable study."""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import platform
import sys
from pathlib import Path

from .schema import CONDITIONS, digest, load_config, read_json, write_json


def _message(event, **details):
    print(json.dumps({"event": event, **details}, ensure_ascii=False), flush=True)


def _ensure_prepared(config, out, force=False):
    from .audit import audit_prepared
    from .prepare import prepare_dataset
    path = Path(out)
    if (path / "manifest.json").exists() and not force:
        manifest = read_json(path / "manifest.json")
        if manifest.get("requested_config_hash", manifest["config_hash"]) != digest(config):
            raise ValueError("Existing prepared data use another configuration. Choose a new --out directory.")
        audit_prepared(path, raise_on_error=True)
        _message("prepared_data_verified", path=str(path))
        return manifest
    manifest = prepare_dataset(config, path, force=force)
    _message("prepared_data_created", path=str(path), dataset_fingerprint=manifest["dataset_fingerprint"])
    return manifest


def _train_many(prepared, runs, conditions=None, seeds=None, resume=False):
    from .training import train_run
    config = read_json(Path(prepared) / "manifest.json")["config"]
    conditions = conditions or config["experiment"]["conditions"]
    seeds = seeds or config["experiment"]["seeds"]
    results = []
    for condition in conditions:
        for seed in seeds:
            run = Path(runs) / f"{condition}_seed{seed}"
            previous = read_json(run / "run_manifest.json") if (run / "run_manifest.json").exists() else None
            do_resume = bool(previous and (resume or previous.get("status") == "completed"))
            _message("training", condition=condition, seed=seed, resumed=do_resume, path=str(run))
            metrics = train_run(Path(prepared), run, condition, int(seed), config, resume=do_resume)
            _message("training_completed", condition=condition, seed=seed,
                     optimizer_steps=metrics.get("optimizer_steps", metrics.get("global_step")),
                     source_tokens=metrics.get("source_tokens_seen"))
            results.append(metrics)
    return results


def _evaluate_many(prepared, runs, conditions=None, seeds=None, splits=None):
    from .evaluation import evaluate_run
    config = read_json(Path(prepared) / "manifest.json")["config"]
    conditions = conditions or config["experiment"]["conditions"]
    seeds = seeds or config["experiment"]["seeds"]
    summaries = []
    for condition in conditions:
        for seed in seeds:
            run = Path(runs) / f"{condition}_seed{seed}"
            _message("evaluating", condition=condition, seed=seed, path=str(run))
            summary = evaluate_run(run, Path(prepared), config, splits=splits)
            _message("evaluation_completed", condition=condition, seed=seed,
                     splits={k: {m: v.get(m) for m in ("n_examples", "accuracy", "step_accuracy")} for k, v in summary["splits"].items()})
            summaries.append(summary)
    return summaries


def run_pipeline(config_path, output=None, resume=False):
    from .analysis import analyze_runs
    from .demo import build_demo
    config = load_config(config_path)
    root = Path(output or config["output"]["root"])
    if output:
        config["output"]["root"] = str(root)
    prepared, runs = root / "prepared", root / "runs"
    manifest = _ensure_prepared(config, prepared)
    resolved = manifest["config"]
    _train_many(prepared, runs, resume=resume)
    _evaluate_many(prepared, runs)
    summary = analyze_runs(runs, root / "analysis", resolved)
    try:
        from .analysis import analyze_preparation
        analyze_preparation(prepared, root / "data_audit")
    except ImportError:
        pass
    build_demo(prepared, runs, root / "demo.html")
    _message("pipeline_completed", mode=resolved["experiment"]["mode"], root=str(root),
             report=str(root / "analysis" / "results.html"), demo=str(root / "demo.html"), analysis_status=summary["status"])
    return summary


def doctor():
    info = {"python": sys.version.split()[0], "platform": platform.platform(), "packages": {}}
    for package in ("torch", "transformers", "peft", "accelerate", "tokenizers", "numpy", "pandas", "matplotlib"):
        try:
            info["packages"][package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            info["packages"][package] = "not installed"
    try:
        import torch
        info["cuda_available"] = torch.cuda.is_available()
        info["cuda_devices"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    except ImportError:
        info["cuda_available"] = False
        info["cuda_devices"] = []
    print(json.dumps(info, indent=2))
    return info


def submission_check(config_path, project_root):
    root, record = Path(project_root), read_json(config_path)
    checks = {}
    authors = record.get("authors", [])
    checks["two_named_authors"] = len(authors) == 2 and all((a.get("name", "").strip() if isinstance(a, dict) else str(a).strip()) for a in authors)
    checks["video_link"] = str(record.get("video_url", "")).startswith("https://")
    duration = record.get("video_minutes")
    checks["video_duration"] = isinstance(duration, (int, float)) and 10 <= duration <= 15
    checks["repository_link"] = str(record.get("repository_url", "")).startswith("https://")
    checks["instructor_access_confirmed"] = record.get("access_confirmed") is True
    contribution = root / record.get("contributions_file", "docs/CONTRIBUTIONS.md")
    checks["contribution_record_exists"] = contribution.is_file()
    analysis_path = root / record.get("research_results_dir", "artifacts/research/analysis") / "analysis_summary.json"
    analysis = read_json(analysis_path) if analysis_path.is_file() else {}
    checks["research_analysis_completed"] = analysis.get("mode") == "research" and analysis.get("status") == "completed"
    expected = {(c, s) for c in CONDITIONS for s in (17, 29, 43)}
    actual = set()
    for path in (root / "artifacts" / "research" / "runs").glob("*/run_manifest.json"):
        run = read_json(path)
        if run.get("status") == "completed" and run.get("mode") == "research":
            actual.add((run.get("condition"), run.get("seed")))
    checks["all_prespecified_training_runs"] = expected <= actual
    required = ["README.md", "LICENSE", "references.bib", "docs/PROTOCOL.md", "docs/DATASET_CARD.md", "docs/MODEL_CARD.md", "docs/GENAI_USE.md", "presentation/RECORDING_SCRIPT.md"]
    checks["repository_documents"] = all((root / p).is_file() for p in required)
    result = {"ready": all(checks.values()), "checks": checks}
    print(json.dumps(result, indent=2))
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(prog="ci-study", description="Context integrity in reasoning fine-tuning")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("generate", "prepare", "verify", "run"):
        command = sub.add_parser(name)
        command.add_argument("--config", default="configs/smoke.json")
        command.add_argument("--out")
        if name == "prepare":
            command.add_argument("--force", action="store_true")
        if name == "run":
            command.add_argument("--resume", action="store_true")
    command = sub.add_parser("audit")
    command.add_argument("--prepared", required=True)
    for name in ("train", "evaluate"):
        command = sub.add_parser(name)
        command.add_argument("--prepared", required=True)
        command.add_argument("--runs", required=True)
        command.add_argument("--conditions", nargs="+", choices=CONDITIONS)
        command.add_argument("--seeds", nargs="+", type=int)
        if name == "train":
            command.add_argument("--resume", action="store_true")
        else:
            command.add_argument("--splits", nargs="+", choices=("dev", "test_id", "test_ood_template", "test_ood_length"))
    command = sub.add_parser("analyze")
    command.add_argument("--runs", required=True)
    command.add_argument("--out", required=True)
    command.add_argument("--config", default="configs/research.json")
    command = sub.add_parser("data-report")
    command.add_argument("--prepared", required=True)
    command.add_argument("--out", required=True)
    command = sub.add_parser("demo")
    command.add_argument("--prepared", required=True)
    command.add_argument("--runs")
    command.add_argument("--out", required=True)
    command = sub.add_parser("status")
    command.add_argument("--runs", required=True)
    sub.add_parser("doctor")
    command = sub.add_parser("submit-check")
    command.add_argument("--config", default="configs/submission.json")
    command.add_argument("--project-root", default=".")
    args = parser.parse_args(argv)
    try:
        if args.command == "doctor":
            doctor()
        elif args.command == "run":
            run_pipeline(args.config, args.out, args.resume)
        elif args.command in ("generate", "prepare", "verify"):
            config = load_config(args.config)
            if args.command == "generate":
                from .generate import generate_dataset
                out = Path(args.out or Path(config["output"]["root"]) / "raw")
                _message("generated", **generate_dataset(config, out))
            else:
                out = Path(args.out or Path(config["output"]["root"]) / "prepared")
                _ensure_prepared(config, out, getattr(args, "force", False))
                if args.command == "verify":
                    _message("verified", path=str(out))
        elif args.command == "audit":
            from .audit import audit_prepared
            result = audit_prepared(args.prepared, raise_on_error=True)
            _message("audit_passed", checks=len(result["checks"]))
        elif args.command == "train":
            _train_many(args.prepared, args.runs, args.conditions, args.seeds, args.resume)
        elif args.command == "evaluate":
            _evaluate_many(args.prepared, args.runs, args.conditions, args.seeds, args.splits)
        elif args.command == "analyze":
            from .analysis import analyze_runs
            summary = analyze_runs(Path(args.runs), Path(args.out), load_config(args.config))
            _message("analysis", status=summary["status"], out=args.out)
        elif args.command == "data-report":
            from .analysis import analyze_preparation
            _message("data_report", **analyze_preparation(Path(args.prepared), Path(args.out)))
        elif args.command == "demo":
            from .demo import build_demo
            build_demo(Path(args.prepared), Path(args.runs) if args.runs else None, Path(args.out))
            _message("demo_created", path=args.out)
        elif args.command == "status":
            rows = []
            for path in sorted(Path(args.runs).rglob("run_manifest.json")):
                run = read_json(path)
                evaluation = read_json(path.parent / "evaluation.json") if (path.parent / "evaluation.json").exists() else {}
                rows.append({"path": str(path.parent), "condition": run.get("condition"), "seed": run.get("seed"), "mode": run.get("mode"), "training": run.get("status"), "evaluation": evaluation.get("status", "not_run")})
            print(json.dumps(rows, indent=2))
        elif args.command == "submit-check":
            return 0 if submission_check(args.config, args.project_root)["ready"] else 1
    except (ValueError, RuntimeError, FileNotFoundError, FileExistsError, ImportError) as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 0

