"""Paired analysis of completed runs, with strict separation of study modes.

The bootstrap resamples training seeds and, independently, template clusters
followed by examples within each selected template.  The same sampled cases
and seeds are used for both conditions in every paired contrast.  With one
training seed the interval is conditional on that seed; it is not an estimate
of run-to-run training uncertainty.  Confidence intervals are descriptive and
unadjusted for the two planned primary and three secondary contrasts.
"""

from __future__ import annotations

import csv
import hashlib
import html
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

from .evaluation import (DEFAULT_SPLITS, PARSER_VERSION, _atomic_json, _completed, _hash_file, _mode,
                         identity_hash, scientific_config, summarize_predictions)

CONDITION_NAMES = {
    "A": "Fixed token cuts",
    "B": "Paragraph-aware cuts",
    "C": "Complete-example packing",
    "D": "Fixed cuts + matched random mask",
    "E": "Fixed cuts + dependency mask",
    "BASE": "Unadapted reference",
}
CONTRASTS = (("C", "A", "primary"), ("E", "D", "primary"),
             ("B", "A", "secondary"), ("E", "A", "secondary"), ("C", "E", "secondary"))


def _read_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def _read_rows(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _write_csv(path: Path, rows: list[dict[str, Any]], columns: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if columns is None:
        columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _percentile(values: list[float], quantile: float) -> float:
    ordered = sorted(values)
    if not ordered:
        raise ValueError("Cannot calculate a percentile without samples")
    location = (len(ordered) - 1) * quantile
    lower, upper = math.floor(location), math.ceil(location)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (location - lower)


def _stable_seed(text: str, base: int = 314159) -> int:
    return int.from_bytes(hashlib.sha256(f"{base}:{text}".encode()).digest()[:8], "big")


def _index_cases(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    indexed: dict[str, dict[str, Any]] = {}
    for row in rows:
        key = str(row["example_id"])
        if key in indexed:
            raise ValueError(f"Duplicate evaluation example {key!r}")
        if not isinstance(row.get("correct"), bool):
            raise ValueError(f"Accuracy requires a boolean correct field: {key!r}")
        indexed[key] = row
    return indexed


def _verify_same_cases(left: dict[str, dict[str, Any]], right: dict[str, dict[str, Any]]) -> None:
    if set(left) != set(right):
        left_only, right_only = sorted(set(left) - set(right)), sorted(set(right) - set(left))
        raise ValueError(
            "Paired analysis requires exactly matching example IDs; "
            f"left-only={left_only[:3]}, right-only={right_only[:3]}"
        )
    for key in left:
        for field in ("split", "family", "template_id", "difficulty", "gold_answer", "prompt_sha256"):
            if left[key].get(field) != right[key].get(field):
                raise ValueError(f"Paired metadata mismatch for {key!r}: {field}")


def hierarchical_bootstrap(
    values_by_seed: dict[int, dict[str, float]],
    templates: dict[str, str],
    samples: int = 2000,
    seed: int = 314159,
) -> dict[str, Any]:
    """Bootstrap a case-weighted mean with seed and template/example pairing.

    Supply per-example paired differences for an effect, or 0/1 outcomes for
    accuracy.  All seeds must have the exact same case IDs.  Template IDs are
    cluster labels, not independent copies of repeated individual questions.
    """
    if samples < 1:
        raise ValueError("bootstrap_samples must be positive")
    seeds = sorted(values_by_seed)
    if not seeds:
        raise ValueError("At least one matched training seed is required")
    cases = sorted(values_by_seed[seeds[0]])
    if not cases:
        raise ValueError("At least one paired example is required")
    if set(templates) != set(cases):
        raise ValueError("Template assignments must exactly cover paired cases")
    for training_seed in seeds:
        if set(values_by_seed[training_seed]) != set(cases):
            raise ValueError("Each seed must contain the exact same paired examples")
    groups: dict[str, list[int]] = defaultdict(list)
    for index, case in enumerate(cases):
        groups[str(templates[case])].append(index)
    group_names = sorted(groups)
    matrix = [[float(values_by_seed[s][case]) for case in cases] for s in seeds]
    point = sum(sum(row) / len(cases) for row in matrix) / len(seeds)
    rng = random.Random(seed)
    draws: list[float] = []
    # Numpy is an acceleration, not a requirement for core scoring/tests.
    try:
        import numpy as np
    except ImportError:
        np = None
    array = np.asarray(matrix, dtype=float) if np is not None else None
    for _ in range(samples):
        selected_seeds = [rng.randrange(len(seeds)) for _ in seeds]
        selected_cases: list[int] = []
        for _group in group_names:
            selected_group = groups[rng.choice(group_names)]
            selected_cases.extend(rng.choice(selected_group) for _ in selected_group)
        if array is not None:
            value = float(array[selected_seeds][:, selected_cases].mean())
        else:
            value = sum(matrix[s][case] for s in selected_seeds for case in selected_cases)
            value /= len(selected_seeds) * len(selected_cases)
        draws.append(value)
    method = "paired seed bootstrap + template-cluster/example bootstrap"
    if len(seeds) == 1:
        method += "; conditional on one training seed"
    if len(groups) == 1:
        method += "; one template cluster"
    return {
        "effect": point, "ci_low": _percentile(draws, 0.025), "ci_high": _percentile(draws, 0.975),
        "n_seeds": len(seeds), "n_templates": len(groups), "n_examples": len(cases),
        "bootstrap_samples": samples, "ci_method": method,
    }


def paired_effect(
    left: dict[int, list[dict[str, Any]]],
    right: dict[int, list[dict[str, Any]]],
    samples: int = 2000,
    seed: int = 314159,
) -> dict[str, Any]:
    """Pair common seeds exactly; expose excluded seeds rather than pooling."""
    matched_seeds = sorted(set(left) & set(right))
    if not matched_seeds:
        raise ValueError("No matched seeds for paired comparison")
    differences: dict[int, dict[str, float]] = {}
    reference = None
    for training_seed in matched_seeds:
        lhs, rhs = _index_cases(left[training_seed]), _index_cases(right[training_seed])
        _verify_same_cases(lhs, rhs)
        if reference is not None:
            _verify_same_cases(reference, lhs)
        reference = lhs
        differences[training_seed] = {
            key: float(lhs[key]["correct"]) - float(rhs[key]["correct"]) for key in lhs
        }
    templates = {key: str(row["template_id"]) for key, row in reference.items()}
    result = hierarchical_bootstrap(differences, templates, samples, seed)
    result["matched_seeds"] = matched_seeds
    result["excluded_left_seeds"] = sorted(set(left) - set(matched_seeds))
    result["excluded_right_seeds"] = sorted(set(right) - set(matched_seeds))
    return result


def _validate_scientific_settings(manifest: dict[str, Any], config: dict[str, Any]) -> str:
    if not isinstance(manifest.get("config"), dict):
        raise ValueError("Completed run is missing its scientific configuration")
    model_info = manifest.get("model_info", {})
    actual = scientific_config(manifest["config"], model_info)
    actual_precision = actual.get("training", {}).get("precision")
    expected = scientific_config(config, precision_override=actual_precision)
    if expected.get("model", {}).get("backend") == "hf":
        wanted_revision = expected["model"].get("revision")
        resolved_revision = actual["model"].get("revision")
        if wanted_revision != resolved_revision and wanted_revision in {None, "main", model_info.get("requested_revision")}:
            expected["model"]["revision"] = resolved_revision
    if actual != expected:
        differing = [key for key in actual if actual[key] != expected.get(key)]
        raise ValueError("Run scientific settings differ from requested study configuration: " + ", ".join(differing))
    return identity_hash(actual)


def _load_prepared_counts(run_dir: Path, manifest: dict[str, Any], runs_dir: Path) -> dict[str, Any]:
    candidates = []
    if manifest.get("prepared_dir"):
        candidates.append(Path(manifest["prepared_dir"]) / "manifest.json")
    candidates.append(runs_dir.parent / "prepared" / "manifest.json")
    for path in candidates:
        if path.is_file():
            prepared = _read_json(path)
            if prepared.get("dataset_fingerprint") != manifest.get("dataset_fingerprint"):
                raise ValueError(f"Prepared dataset fingerprint disagrees with run: {run_dir.name}")
            expected_hash = prepared.get("condition_hashes", {}).get(str(manifest["condition"]))
            if expected_hash and expected_hash != manifest.get("condition_sha256"):
                raise ValueError(f"Prepared condition contents disagree with run: {run_dir.name}")
            return prepared.get("conditions", {}).get(str(manifest["condition"]), {})
    return {}


def _validate_training_exposure(
    manifest: dict[str, Any], metrics: dict[str, Any] | None, prepared_counts: dict[str, Any],
) -> tuple[dict[str, Any] | None, list[str]]:
    """Check full passes, common updates, and each condition's intended labels."""
    label = f"{manifest['condition']}/seed={manifest['seed']}"
    if metrics is None:
        return None, [f"{label}: train_metrics.json is missing; exposure cannot be verified."]
    for key in ("condition", "seed", "mode"):
        if key in metrics and metrics[key] != manifest.get(key):
            raise ValueError(f"Training metrics metadata mismatch in {label}: {key}")
    required = ("epochs_completed", "optimizer_steps", "source_tokens_seen", "active_labels_seen",
                "input_tokens_processed", "nonpad_tokens_seen", "padded_tokens_seen")
    missing = [key for key in required if key not in metrics]
    warnings = [f"{label}: missing training counters {missing}; exposure cannot be fully verified."] if missing else []
    for key in required:
        if key in metrics and (not isinstance(metrics[key], (int, float)) or metrics[key] < 0):
            raise ValueError(f"Invalid nonnegative training counter {key} in {label}")
    epochs = int(manifest["config"].get("training", {}).get("epochs", 1))
    if "epochs_completed" in metrics and metrics["epochs_completed"] != epochs:
        raise ValueError(f"Completed epoch count disagrees with planned source passes: {label}")
    expected_source_per_epoch = prepared_counts.get("source_tokens", metrics.get("source_tokens_per_epoch"))
    expected_active_per_epoch = prepared_counts.get("supervised_tokens", metrics.get("active_labels_per_epoch"))
    expected_updates = manifest.get("optimizer_updates_per_epoch", metrics.get("optimizer_updates_per_epoch"))
    expected = {
        "source_tokens_seen": epochs * expected_source_per_epoch if expected_source_per_epoch is not None else None,
        "active_labels_seen": epochs * expected_active_per_epoch if expected_active_per_epoch is not None else None,
        "optimizer_steps": epochs * expected_updates if expected_updates is not None else None,
        "input_tokens_processed": epochs * prepared_counts["processed_tokens"] if "processed_tokens" in prepared_counts else None,
    }
    for key, value in expected.items():
        if value is not None and key in metrics and metrics[key] != value:
            raise ValueError(f"Training exposure mismatch in {label}: {key}={metrics[key]}, expected {value}")
    if any(expected[key] is None for key in ("source_tokens_seen", "active_labels_seen", "optimizer_steps")):
        warnings.append(f"{label}: per-epoch exposure expectations are missing; total counters alone are insufficient.")
    if all(key in metrics for key in ("input_tokens_processed", "nonpad_tokens_seen", "padded_tokens_seen")):
        if metrics["input_tokens_processed"] != metrics["nonpad_tokens_seen"] + metrics["padded_tokens_seen"]:
            raise ValueError(f"Processed/nonpadding/padding token accounting disagrees in {label}")
    row = {"mode": manifest["mode"], "condition": manifest["condition"], "seed": int(manifest["seed"]),
           **{key: value for key, value in metrics.items() if isinstance(value, (str, int, float, bool)) or value is None},
           **{f"expected_{key}": value for key, value in expected.items()},
           "exposure_verified": not warnings}
    return row, warnings


def _cross_condition_exposure_checks(costs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    for training_seed in sorted({int(row["seed"]) for row in costs}):
        by_condition = {row["condition"]: row for row in costs if int(row["seed"]) == training_seed and row["condition"] != "BASE"}
        for field in ("source_tokens_seen", "optimizer_steps", "epochs_completed"):
            observed = {condition: row[field] for condition, row in by_condition.items() if field in row}
            if len(observed) >= 2:
                passed = len(set(observed.values())) == 1
                checks.append({"seed": training_seed, "check": f"matched_{field}", "passed": passed, "values": observed})
                if not passed:
                    raise ValueError(f"Conditions have unmatched {field} for seed {training_seed}: {observed}")
        for name, conditions in (("baseline_supervised_labels", ("A", "B", "C")), ("D_E_supervised_labels", ("D", "E"))):
            observed = {condition: by_condition[condition]["active_labels_seen"] for condition in conditions
                        if condition in by_condition and "active_labels_seen" in by_condition[condition]}
            if len(observed) >= 2:
                passed = len(set(observed.values())) == 1
                checks.append({"seed": training_seed, "check": name, "passed": passed, "values": observed})
                if not passed:
                    raise ValueError(f"Unmatched {name} for seed {training_seed}: {observed}")
        if all(condition in by_condition and "active_labels_seen" in by_condition[condition] for condition in ("A", "D", "E")):
            if by_condition["D"]["active_labels_seen"] > by_condition["A"]["active_labels_seen"]:
                raise ValueError(f"Masking increased supervised-label exposure for seed {training_seed}")
    return checks


def _plot_figures(out_dir: Path, summary: dict[str, Any], costs: list[dict[str, Any]]) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    paths: list[str] = []
    rows = summary["aggregate_metrics"]
    splits = sorted({row["split"] for row in rows})
    if rows:
        figure, axes = plt.subplots(1, len(splits), figsize=(max(6, 4 * len(splits)), 4.5), squeeze=False)
        for axis, split in zip(axes[0], splits):
            selected = [row for row in rows if row["split"] == split]
            xs = list(range(len(selected)))
            heights = [100 * row["accuracy"] for row in selected]
            errors = [[100 * max(0.0, row["accuracy"] - row["ci_low"]) for row in selected],
                      [100 * max(0.0, row["ci_high"] - row["accuracy"]) for row in selected]]
            axis.bar(xs, heights, color=["#147D92" if row["condition"] in {"C", "E"} else "#77849A" for row in selected])
            axis.errorbar(xs, heights, yerr=errors, fmt="none", color="#172334", capsize=4)
            axis.set(xticks=xs, xticklabels=[row["condition"] for row in selected], ylim=(0, 105),
                     ylabel="Exact final-answer accuracy (%)", title=split.replace("test_", "").replace("_", " "))
            for x, value in zip(xs, heights):
                axis.text(x, value + 2, f"{value:.1f}", ha="center", fontsize=9)
        figure.suptitle(f"{summary['mode'].upper()} | matched-seed accuracy; 95% descriptive intervals")
        figure.tight_layout()
        for suffix in ("png", "pdf"):
            name = f"accuracy_by_condition.{suffix}"
            figure.savefig(out_dir / name, dpi=180, bbox_inches="tight")
            paths.append(name)
        plt.close(figure)
    effects = summary["paired_effects"]
    if effects:
        figure, axis = plt.subplots(figsize=(9, max(4.5, 0.38 * len(effects) + 1.5)))
        labels = [f"{row['contrast']} | {row['split']} ({row['priority']})" for row in effects]
        for y, row in enumerate(effects):
            color = "#147D92" if row["priority"] == "primary" else "#77849A"
            axis.plot([100 * row["ci_low"], 100 * row["ci_high"]], [y, y], color=color, linewidth=2)
            axis.plot(100 * row["effect"], y, "o", color=color)
        axis.axvline(0, color="#999999", linewidth=1, linestyle="--")
        axis.set(yticks=list(range(len(effects))), yticklabels=labels,
                 xlabel="Paired accuracy difference (percentage points)",
                 title=f"{summary['mode'].upper()} | paired effects; unadjusted 95% intervals")
        axis.invert_yaxis()
        figure.tight_layout()
        for suffix in ("png", "pdf"):
            name = f"paired_effects.{suffix}"
            figure.savefig(out_dir / name, dpi=180, bbox_inches="tight")
            paths.append(name)
        plt.close(figure)
    if costs and any(isinstance(row.get("wall_seconds"), (float, int)) for row in costs):
        selected = [row for row in costs if isinstance(row.get("wall_seconds"), (float, int))]
        figure, axes = plt.subplots(1, 2, figsize=(10, 4))
        labels = [f"{row['condition']} / {row['seed']}" for row in selected]
        axes[0].bar(labels, [row["wall_seconds"] for row in selected], color="#77849A")
        axes[0].set(ylabel="Training wall time (seconds)", title="Measured cost")
        axes[1].bar(labels, [row.get("active_labels_seen", 0) for row in selected], color="#147D92")
        axes[1].set(ylabel="Active next-token labels", title="Actual supervision exposure")
        for axis in axes:
            axis.tick_params(axis="x", rotation=45)
        figure.suptitle(f"{summary['mode'].upper()} | completed runs")
        figure.tight_layout()
        for suffix in ("png", "pdf"):
            name = f"training_costs.{suffix}"
            figure.savefig(out_dir / name, dpi=180, bbox_inches="tight")
            paths.append(name)
        plt.close(figure)
    return paths


def _render_reports(out_dir: Path, summary: dict[str, Any]) -> None:
    mode = summary["mode"]
    lines = [f"# Context Integrity: {mode} results", "", f"**Status:** {summary['status']}.", ""]
    lines += [
        f"Configured coverage: **{summary.get('completed_run_count', 0)}/{summary.get('expected_run_count', 0)} training runs** and "
        f"**{summary.get('completed_eval_count', 0)}/{summary.get('expected_eval_count', 0)} run/split evaluations**. "
        "A descriptive table from a subset does not complete the planned study.", "",
    ]
    if mode != "research":
        lines += [f"These are **{mode} runs**, not the final research study. They establish only what was executed at this scale; they do not establish a general benefit of a method.", ""]
    if not summary["aggregate_metrics"]:
        lines += ["No complete matched evaluation panel is available for this mode. No accuracy or effect size has been invented.", ""]
    else:
        lines += ["## Exact final-answer accuracy", "",
                  "Accuracy is the mean across matched training seeds, each evaluated on the same intact held-out prompts. A valid final `Answer:` line is required; fractions and decimals are compared exactly.", "",
                  "| Split | Condition | Seeds | Cases per seed | Accuracy | 95% interval |",
                  "|---|---|---:|---:|---:|---:|"]
        for row in summary["aggregate_metrics"]:
            lines.append(f"| {row['split']} | {row['condition']} | {row['n_seeds']} | {row['n_examples']} | {100*row['accuracy']:.2f}% | [{100*row['ci_low']:.2f}, {100*row['ci_high']:.2f}]% |")
        lines += ["", "## Paired contrasts", "",
                  "The primary contrasts are **C-A** (preserving whole examples versus fixed cuts) and **E-D** (dependency-based versus matched random masking). Positive differences favor the first condition. Other contrasts are secondary.", "",
                  "| Split | Contrast | Priority | Difference (pp) | 95% interval (pp) |",
                  "|---|---|---|---:|---:|"]
        for row in summary["paired_effects"]:
            lines.append(f"| {row['split']} | {row['contrast']} | {row['priority']} | {100*row['effect']:+.2f} | [{100*row['ci_low']:+.2f}, {100*row['ci_high']:+.2f}] |")
        lines += ["", "## What the recorded results establish", ""]
        for row in summary["paired_effects"]:
            if row["priority"] == "primary":
                overlap = "includes zero" if row["ci_low"] <= 0 <= row["ci_high"] else "does not include zero"
                lines.append(f"- On `{row['split']}`, **{row['contrast']}** is {100*row['effect']:+.2f} percentage points; its descriptive 95% interval {overlap}. This is an observed contrast for the evaluated model, data, and training budget.")
        if all(row["accuracy"] == 0 for row in summary["aggregate_metrics"]):
            lines += ["", "All recorded exact-answer accuracies are zero. This floor prevents a useful ranking of the interventions. Format-validity and intermediate-step scores in the exported tables help diagnose whether the model failed to generate the required structure or failed the calculations."]
    lines += ["", "## Uncertainty and claim boundaries", "",
              "The paired bootstrap resamples training seeds and template clusters, then examples within selected templates. Both conditions use identical resampled cases and seeds. Intervals are percentile intervals and are **not adjusted for multiple comparisons**. With one seed they measure only test-sample uncertainty conditional on that training run; with one template they cannot estimate variation across template families.", "",
              "Evaluation always supplies the complete problem prompt. These results measure adaptation to intact tasks; they do not demonstrate calibrated abstention on incomplete prompts, broad mathematical reasoning, or performance on real student work. Numerical dependency annotations are defined by the synthetic generator. Packing, supervised-label exposure, and compute costs must be interpreted together.", ""]
    lines += ["## Training exposure checks", "",
              f"Counter verification status: **{summary.get('training_integrity', {}).get('status', 'not_available')}**. "
              "For a common epoch budget, source tokens and optimizer updates must match across conditions. "
              "A/B/C retain the same solution labels; D/E intentionally retain fewer labels, and their counts must match each other exactly. "
              "Each run is also compared with its recorded per-condition, per-epoch expectations. "
              "Padding, processed tensor slots, and wall time may differ; those differences are reported rather than treated as equal compute.", ""]
    if summary["warnings"]:
        lines += ["## Execution notes", ""] + [f"- {warning}" for warning in summary["warnings"]] + [""]
    lines += ["## Artifact index", "",
              "- [Per-seed metrics](per_seed_metrics.csv)",
              "- [Aggregate metrics](aggregate_metrics.csv)",
              "- [Paired effects](paired_effects.csv)",
              "- [Family/difficulty breakdown](strata_metrics.csv)",
              "- [All scored predictions](predictions.csv)",
              "- [Measured training exposure and cost](training_costs.csv)",
              "- [Exposure invariants](exposure_checks.csv)",
              "- [Missing planned training runs](missing_run_cells.csv)",
              "- [Missing planned evaluations](missing_eval_cells.csv)",
              "- [Machine-readable analysis](analysis_summary.json)"]
    for name in summary.get("figures", []):
        lines.append(f"- [{name}]({name})")
    markdown = "\n".join(lines) + "\n"
    (out_dir / "results.md").write_text(markdown, encoding="utf-8")
    # Keep the standalone HTML readable without optional Markdown packages.
    table_rows = "".join(
        f"<tr><td>{html.escape(row['split'])}</td><td>{html.escape(row['condition'])}</td>"
        f"<td>{row['n_seeds']}</td><td>{row['n_examples']}</td><td>{100*row['accuracy']:.2f}%</td>"
        f"<td>[{100*row['ci_low']:.2f}, {100*row['ci_high']:.2f}]%</td></tr>"
        for row in summary["aggregate_metrics"]
    )
    figure_markup = "".join(f'<figure><img src="{html.escape(name)}" alt="{html.escape(name)}"></figure>' for name in summary.get("figures", []) if name.endswith(".png"))
    body = f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Context Integrity — {html.escape(mode)} results</title>
<style>body{{font:16px/1.55 system-ui,sans-serif;color:#18283a;background:#f6f8fb;margin:0}}main{{max-width:1100px;margin:auto;padding:40px 24px}}h1{{font-size:34px}}.badge{{background:#173e54;color:white;padding:6px 12px;border-radius:4px;display:inline-block}}table{{border-collapse:collapse;width:100%;background:white}}td,th{{padding:10px;border-bottom:1px solid #dce3eb;text-align:left}}img{{max-width:100%;height:auto}}pre{{white-space:pre-wrap;font:14px/1.6 ui-monospace,monospace;background:white;padding:24px;border:1px solid #dce3eb}}a{{color:#126b84}}</style>
<main><span class="badge">{html.escape(mode.upper())} · {html.escape(summary['status'])}</span><h1>Context Integrity</h1>
<p>Observed results from completed runs. Smoke, pilot, and research modes are analyzed separately.</p>
<table><thead><tr><th>Split</th><th>Condition</th><th>Seeds</th><th>Cases/seed</th><th>Accuracy</th><th>95% interval</th></tr></thead><tbody>{table_rows}</tbody></table>
{figure_markup}<h2>Complete analysis record</h2><pre>{html.escape(markdown)}</pre><p><a href="analysis_summary.json">Download analysis JSON</a> · <a href="results.md">Markdown report</a></p></main></html>"""
    (out_dir / "results.html").write_text(body, encoding="utf-8")


def analyze_runs(runs_dir: Path, out_dir: Path, config: dict[str, Any]) -> dict[str, Any]:
    runs_dir, out_dir = Path(runs_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mode = config.get("experiment", {}).get("mode", "research")
    requested = list(config.get("experiment", {}).get("conditions", ["A", "B", "C", "D", "E"]))
    expected_seeds = sorted({int(seed) for seed in config.get("experiment", {}).get("seeds", [config.get("training", {}).get("seed", 17)])})
    expected_splits = list(config.get("evaluation", {}).get("splits") or DEFAULT_SPLITS)
    if not requested or not expected_seeds or not expected_splits:
        raise ValueError("Analysis requires nonempty conditions, seeds, and evaluation splits")
    # Invalidate an earlier completed summary before inspecting changed artifacts.
    _atomic_json(out_dir / "analysis_summary.json", {"schema_version": 2, "mode": mode, "status": "running"})
    samples = int(config.get("evaluation", {}).get("bootstrap_samples", 2000))
    bootstrap_seed = int(config.get("evaluation", {}).get("bootstrap_seed", 314159))
    grouped: dict[tuple[str, str], dict[int, list[dict[str, Any]]]] = defaultdict(dict)
    all_predictions: list[dict[str, Any]] = []
    per_seed: list[dict[str, Any]] = []
    costs: list[dict[str, Any]] = []
    warnings: list[str] = []
    available_modes: set[str] = set()
    seen_runs: set[tuple[str, int]] = set()
    completed_eval_cells: set[tuple[str, int, str]] = set()
    dataset_identity = study_identity = prepared_config_identity = None
    condition_identities: dict[str, str] = {}
    split_identities: dict[str, str] = {}
    exposure_warnings: list[str] = []
    for manifest_path in sorted(runs_dir.rglob("run_manifest.json")) if runs_dir.exists() else []:
        run_dir = manifest_path.parent
        manifest = _read_json(manifest_path)
        run_mode = _mode(manifest)
        if run_mode:
            available_modes.add(run_mode)
        if run_mode != mode:
            continue
        if not _completed(manifest):
            warnings.append(f"Skipped incomplete run: {run_dir.name}.")
            continue
        condition, training_seed = str(manifest["condition"]), int(manifest["seed"])
        if condition not in requested and condition != "BASE":
            continue
        if training_seed not in expected_seeds:
            warnings.append(f"Excluded unplanned seed {training_seed} for condition {condition}.")
            continue
        key = (condition, training_seed)
        if key in seen_runs:
            raise ValueError(f"Duplicate completed run for condition/seed {key} in mode {mode}")
        seen_runs.add(key)
        current_study = _validate_scientific_settings(manifest, config)
        current_dataset = manifest.get("dataset_fingerprint")
        if not current_dataset:
            raise ValueError(f"Missing dataset identity in completed run: {run_dir.name}")
        if study_identity is not None and current_study != study_identity:
            raise ValueError("Completed runs use different model-base or training settings")
        if dataset_identity is not None and current_dataset != dataset_identity:
            raise ValueError("Completed runs use different prepared dataset fingerprints")
        study_identity, dataset_identity = current_study, current_dataset
        condition_hash = manifest.get("condition_sha256")
        if not condition_hash:
            raise ValueError(f"Missing prepared-condition identity in {run_dir.name}")
        if condition in condition_identities and condition_identities[condition] != condition_hash:
            raise ValueError(f"Condition {condition} changed across training seeds")
        condition_identities[condition] = condition_hash
        evaluation_path = run_dir / "evaluation.json"
        evaluation = _read_json(evaluation_path) if evaluation_path.exists() else {}
        local_counts = _load_prepared_counts(run_dir, manifest, runs_dir)
        recorded_counts = evaluation.get("prepared_condition_counts", {})
        if local_counts and recorded_counts and local_counts != recorded_counts:
            raise ValueError(f"Evaluated preparation counts disagree with audited preparation in {run_dir.name}")
        prepared_counts = local_counts or recorded_counts
        metrics_path = run_dir / "train_metrics.json"
        metrics = _read_json(metrics_path) if metrics_path.exists() else None
        cost, missing_exposure = _validate_training_exposure(manifest, metrics, prepared_counts)
        if cost is not None:
            costs.append(cost)
        exposure_warnings.extend(missing_exposure)
        if not _completed(evaluation):
            warnings.append(f"Completed training lacks a completed evaluation: {run_dir.name}.")
            continue
        for field, expected in (("condition", condition), ("seed", training_seed), ("mode", mode),
                                ("prepared_fingerprint", current_dataset), ("study_config_fingerprint", current_study),
                                ("parser_version", PARSER_VERSION), ("decoding", "greedy"),
                                ("max_new_tokens", int(config.get("evaluation", {}).get("max_new_tokens", 256)))):
            if evaluation.get(field) != expected:
                raise ValueError(f"Evaluation provenance mismatch in {run_dir.name}: {field}")
        if not evaluation.get("model_fingerprint"):
            raise ValueError(f"Missing evaluated-model fingerprint in {run_dir.name}")
        if manifest.get("model_fingerprint") != evaluation.get("trained_model_fingerprint"):
            raise ValueError(f"Evaluated model differs from completed training artifact in {run_dir.name}")
        current_prepared_config = evaluation.get("prepared_config_hash")
        if prepared_config_identity is not None and current_prepared_config != prepared_config_identity:
            raise ValueError("Prepared study configuration changed across evaluated conditions")
        if not current_prepared_config:
            raise ValueError(f"Missing prepared configuration identity in {run_dir.name}")
        prepared_config_identity = current_prepared_config
        for split, split_metrics in evaluation.get("splits", {}).items():
            if split not in expected_splits:
                warnings.append(f"Excluded unplanned evaluation split {split} for {condition}/seed={training_seed}.")
                continue
            source_hash = split_metrics.get("source_sha256")
            if not source_hash or not split_metrics.get("signature"):
                raise ValueError(f"Missing split identity in {run_dir.name}/{split}")
            if split in split_identities and split_identities[split] != source_hash:
                raise ValueError(f"Held-out source data changed across conditions or seeds: {split}")
            split_identities[split] = source_hash
            prediction_path = Path(split_metrics.get("path", f"predictions/{split}.jsonl"))
            if not prediction_path.is_absolute():
                prediction_path = run_dir / prediction_path
            rows = _read_rows(prediction_path)
            if len(rows) != int(split_metrics.get("n_examples", len(rows))):
                raise ValueError(f"Incomplete predictions for {run_dir.name}/{split}")
            planned_count = config.get("data", {}).get(f"n_{split}")
            if planned_count is not None and len(rows) != int(planned_count):
                raise ValueError(f"Evaluated case count differs from planned {split} size in {run_dir.name}")
            _index_cases(rows)
            for row in rows:
                if any(row.get(k) != v for k, v in (("mode", mode), ("condition", condition), ("seed", training_seed), ("split", split),
                                                   ("prepared_fingerprint", current_dataset), ("study_config_fingerprint", current_study),
                                                   ("model_fingerprint", evaluation["model_fingerprint"]),
                                                   ("evaluation_signature", split_metrics["signature"]))):
                    raise ValueError(f"Prediction metadata disagrees with run: {prediction_path}")
                if not row.get("prompt_sha256"):
                    raise ValueError(f"Prediction lacks intact-prompt provenance: {prediction_path}")
            grouped[(split, condition)][training_seed] = rows
            completed_eval_cells.add((condition, training_seed, split))
            all_predictions.extend(rows)
            per_seed.append({"mode": mode, "condition": condition, "seed": training_seed, "split": split,
                             **summarize_predictions(rows)})
    exposure_checks = _cross_condition_exposure_checks(costs)
    warnings.extend(exposure_warnings)
    missing_run_cells = [{"condition": condition, "seed": seed} for condition in requested for seed in expected_seeds
                         if (condition, seed) not in seen_runs]
    missing_eval_cells = [{"condition": condition, "seed": seed, "split": split}
                          for condition in requested for seed in expected_seeds for split in expected_splits
                          if (condition, seed, split) not in completed_eval_cells]
    if missing_run_cells:
        warnings.append(f"{len(missing_run_cells)} planned condition/seed training runs are incomplete or absent.")
    if missing_eval_cells:
        warnings.append(f"{len(missing_eval_cells)} planned condition/seed/split evaluations are incomplete or absent.")
    available_conditions = sorted({condition for _, condition in grouped})
    missing_conditions = [condition for condition in requested if condition not in available_conditions]
    if missing_conditions:
        warnings.append("No completed evaluations for requested conditions: " + ", ".join(missing_conditions) + ".")
    aggregates: list[dict[str, Any]] = []
    effects: list[dict[str, Any]] = []
    strata: list[dict[str, Any]] = []
    matched_by_split: dict[str, list[int]] = {}
    for split in sorted({split for split, _ in grouped}):
        conditions = [condition for condition in requested if (split, condition) in grouped]
        if not conditions:
            continue
        matched = sorted(set.intersection(*(set(grouped[(split, condition)]) for condition in conditions)))
        matched_by_split[split] = matched
        if not matched:
            warnings.append(f"No common seeds across available conditions on {split}; no pooled accuracy table was created.")
        reference = None
        for condition in conditions:
            excluded = sorted(set(grouped[(split, condition)]) - set(matched))
            if excluded:
                warnings.append(f"{split}/{condition}: excluded unpaired seeds {excluded} from aggregate accuracy; retained them in per-seed CSV.")
            if not matched:
                continue
            values: dict[int, dict[str, float]] = {}
            for training_seed in matched:
                indexed = _index_cases(grouped[(split, condition)][training_seed])
                if reference is not None:
                    _verify_same_cases(reference, indexed)
                reference = indexed
                values[training_seed] = {key: float(row["correct"]) for key, row in indexed.items()}
            if not reference:
                warnings.append(f"{split} is empty; no accuracy interval was calculated.")
                continue
            interval = hierarchical_bootstrap(values, {key: row["template_id"] for key, row in reference.items()},
                                             samples, _stable_seed(f"{mode}:{split}:{condition}", bootstrap_seed))
            paired_rows = [row for s in matched for row in grouped[(split, condition)][s]]
            auxiliary = summarize_predictions(paired_rows)
            aggregates.append({"mode": mode, "split": split, "condition": condition,
                               "condition_name": CONDITION_NAMES.get(condition, condition),
                               "accuracy": interval.pop("effect"), **interval,
                               "format_valid_rate": auxiliary["format_valid_rate"],
                               "step_accuracy": auxiliary["step_accuracy"]})
            for stratum in ("family", "difficulty"):
                for value in sorted({str(row[stratum]) for row in paired_rows}):
                    metrics_by_seed = []
                    for s in matched:
                        selected = [row for row in grouped[(split, condition)][s] if str(row[stratum]) == value]
                        if selected:
                            metrics_by_seed.append(summarize_predictions(selected))
                    strata.append({"mode": mode, "split": split, "condition": condition,
                                   "stratum": stratum, "value": value, "n_seeds": len(metrics_by_seed),
                                   "n_examples_per_seed": metrics_by_seed[0]["n_examples"],
                                   "accuracy": sum(row["accuracy"] for row in metrics_by_seed) / len(metrics_by_seed)})
        for left, right, priority in CONTRASTS:
            if (split, left) not in grouped or (split, right) not in grouped:
                continue
            if not (set(grouped[(split, left)]) & set(grouped[(split, right)])):
                warnings.append(f"Skipped {left}-{right} on {split}: no matched seeds.")
                continue
            if not any(grouped[(split, left)].values()):
                continue
            result = paired_effect(grouped[(split, left)], grouped[(split, right)], samples,
                                   _stable_seed(f"{mode}:{split}:{left}-{right}", bootstrap_seed))
            effects.append({"mode": mode, "split": split, "contrast": f"{left}-{right}",
                            "left": left, "right": right, "priority": priority, **result})
    if any(row["n_seeds"] == 1 for row in aggregates):
        warnings.append("At least one interval is conditional on a single training seed and cannot quantify training-seed variability.")
    if any(row["output_budget_capped_examples"] for row in per_seed):
        warnings.append("Some generation allowances were capped by context capacity. Prompts remained intact; counts are recorded per run.")
    complete_grid = not missing_run_cells and not missing_eval_cells and not exposure_warnings
    status = "completed" if aggregates and complete_grid else "partial" if seen_runs or all_predictions else "no_completed_runs"
    summary: dict[str, Any] = {
        "schema_version": 2, "mode": mode, "status": status,
        "research_status": status if mode == "research" else "not_run_in_this_report",
        "available_modes": sorted(available_modes), "requested_conditions": requested,
        "expected_seeds": expected_seeds, "expected_splits": expected_splits,
        "expected_run_count": len(requested) * len(expected_seeds),
        "completed_run_count": sum(condition in requested for condition, _seed in seen_runs),
        "expected_eval_count": len(requested) * len(expected_seeds) * len(expected_splits),
        "completed_eval_count": sum(condition in requested for condition, _seed, _split in completed_eval_cells),
        "missing_run_cells": missing_run_cells, "missing_eval_cells": missing_eval_cells,
        "available_conditions": available_conditions, "missing_conditions": missing_conditions,
        "dataset_fingerprint": dataset_identity, "study_config_fingerprint": study_identity,
        "prepared_config_hash": prepared_config_identity, "condition_identities": condition_identities,
        "split_identities": split_identities,
        "training_integrity": {"status": "verified" if costs and not exposure_warnings else "unverified" if seen_runs else "not_available",
                               "checks": exposure_checks, "warnings": exposure_warnings},
        "matched_seeds": matched_by_split, "warnings": warnings,
        "aggregate_metrics": aggregates, "paired_effects": effects, "figures": [],
    }
    _write_csv(out_dir / "per_seed_metrics.csv", per_seed, list(per_seed[0]) if per_seed else ["mode", "condition", "seed", "split", "n_examples", "accuracy"])
    _write_csv(out_dir / "aggregate_metrics.csv", aggregates, list(aggregates[0]) if aggregates else ["mode", "condition", "split", "accuracy", "ci_low", "ci_high"])
    _write_csv(out_dir / "paired_effects.csv", effects, list(effects[0]) if effects else ["mode", "split", "contrast", "effect", "ci_low", "ci_high"])
    _write_csv(out_dir / "strata_metrics.csv", strata, list(strata[0]) if strata else ["mode", "split", "condition", "stratum", "value", "accuracy"])
    _write_csv(out_dir / "predictions.csv", all_predictions, list(all_predictions[0]) if all_predictions else ["mode", "condition", "seed", "split", "example_id", "correct"])
    _write_csv(out_dir / "training_costs.csv", costs, list(dict.fromkeys(key for row in costs for key in row)) if costs else ["mode", "condition", "seed", "wall_seconds", "active_labels_seen"])
    _write_csv(out_dir / "missing_run_cells.csv", missing_run_cells, ["condition", "seed"])
    _write_csv(out_dir / "missing_eval_cells.csv", missing_eval_cells, ["condition", "seed", "split"])
    _write_csv(out_dir / "exposure_checks.csv", [{**row, "values": json.dumps(row["values"], sort_keys=True)} for row in exposure_checks], ["seed", "check", "passed", "values"])
    if config.get("analysis", {}).get("make_figures", True) and aggregates:
        try:
            summary["figures"] = _plot_figures(out_dir, summary, costs)
        except ImportError as exc:
            warnings.append(f"Figures unavailable because an optional plotting dependency is missing: {exc}")
    _atomic_json(out_dir / "analysis_summary.json", summary)
    _render_reports(out_dir, summary)
    return summary


def analyze_preparation(prepared_dir: Path, out_dir: Path, make_figures: bool = True) -> dict[str, Any]:
    """Export exact preprocessing evidence without implying trained-model results.

    The saved passing audit and manifest must agree. Counts describe this finite
    synthetic corpus, so no sampling intervals or model-accuracy claims appear.
    Use token-based breakage rates: a cut inside a multi-token numeric span can
    create extra span fragments, whereas original numeric-token counts remain
    directly comparable across conditions.
    """
    prepared_dir, out_dir = Path(prepared_dir), Path(out_dir)
    manifest = _read_json(prepared_dir / "manifest.json")
    audit = _read_json(prepared_dir / "audit.json")
    if audit.get("passed") is not True:
        raise ValueError("Preparation analysis requires a passing audit")
    if audit.get("dataset_fingerprint") != manifest.get("dataset_fingerprint"):
        raise ValueError("Preparation audit belongs to a different dataset")
    if audit.get("counts") != manifest.get("conditions"):
        raise ValueError("Preparation manifest and saved audit counts disagree")
    mode = _mode(manifest) or "research"
    rows: list[dict[str, Any]] = []
    for condition, counts in sorted(manifest["conditions"].items()):
        numeric_tokens = int(counts.get("numeric_target_tokens", 0))
        examples = int(counts.get("examples", 0))
        rows.append({
            "mode": mode, "condition": condition, "condition_name": CONDITION_NAMES.get(condition, condition),
            "examples": examples, "source_tokens": int(counts["source_tokens"]),
            "numeric_target_tokens": numeric_tokens,
            "unsupported_numeric_tokens": int(counts.get("unsupported_target_tokens", 0)),
            "unsupported_numeric_token_fraction": counts.get("unsupported_target_tokens", 0) / numeric_tokens if numeric_tokens else None,
            "fragmented_examples": int(counts.get("fragmented_examples", 0)),
            "fragmented_example_fraction": counts.get("fragmented_examples", 0) / examples if examples else None,
            "active_solution_labels": int(counts["supervised_tokens"]),
            "masked_numeric_tokens": int(counts.get("masked_target_tokens", 0)),
            "processed_tensor_slots": int(counts["processed_tokens"]),
            "padding_tokens": int(counts["padding_tokens"]),
            "padding_fraction": float(counts["padding_fraction"]),
            "rows": int(counts["rows"]),
        })
    if len({row["source_tokens"] for row in rows}) != 1:
        raise ValueError("Preparation does not preserve identical source-token exposure")
    if len({row["numeric_target_tokens"] for row in rows}) != 1:
        raise ValueError("Preparation numeric target-token counts differ across conditions")
    matching = []
    for record in manifest.get("random_mask_matching", []):
        family, difficulty, target_type, target_length = record["stratum"]
        matching.append({"family": family, "difficulty": difficulty, "target_type": target_type,
                         "target_length": target_length, **{key: value for key, value in record.items() if key != "stratum"}})
    checks = [{"check": name, "passed": value.get("passed") is True, "detail": value.get("detail", "")}
              for name, value in audit.get("checks", {}).items()]
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(out_dir / "preparation_audit.csv", rows)
    _write_csv(out_dir / "preparation_checks.csv", checks, ["check", "passed", "detail"])
    _write_csv(out_dir / "mask_strata.csv", matching,
               ["family", "difficulty", "target_type", "target_length", "candidate_spans", "masked_spans", "masked_tokens"])
    summary: dict[str, Any] = {
        "schema_version": 1, "mode": mode, "status": "audited_preparation_only",
        "model_performance_available": False, "dataset_fingerprint": manifest["dataset_fingerprint"],
        "config_hash": manifest.get("config_hash"), "context_length": manifest["context_length"],
        "manifest_sha256": _hash_file(prepared_dir / "manifest.json"),
        "audit_sha256": _hash_file(prepared_dir / "audit.json"),
        "conditions": rows, "checks": checks, "figures": [], "warnings": [],
        "interpretation": "Exact counts verify experimental treatments on the saved corpus. They are not trained-model results or evidence that an intervention improves accuracy.",
    }
    if make_figures and rows:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            figure, axes = plt.subplots(2, 2, figsize=(10.5, 7.5))
            labels = [row["condition"] for row in rows]
            colors = ["#147D92" if row["condition"] in {"C", "E"} else "#77849A" for row in rows]
            panels = (
                ("unsupported_numeric_token_fraction", 100, "Numerical targets missing required context", "Numeric target tokens (%)"),
                ("active_solution_labels", .001, "Retained solution supervision", "Active labels per source pass (thousands)"),
                ("fragmented_example_fraction", 100, "Examples split across isolated segments", "Training examples (%)"),
                ("padding_fraction", 100, "Padding cost of each construction", "Processed tensor slots (%)"),
            )
            for axis, (key, scale, title, ylabel) in zip(axes.flat, panels):
                values = [(row[key] or 0) * scale for row in rows]
                axis.bar(labels, values, color=colors)
                axis.set(title=title, ylabel=ylabel)
                axis.spines["top"].set_visible(False)
                axis.spines["right"].set_visible(False)
                maximum = max(values) if values else 1
                axis.set_ylim(0, max(1, maximum * 1.18))
                for index, value in enumerate(values):
                    axis.text(index, value + max(0.2, maximum * .025), f"{value:.1f}", ha="center", fontsize=9)
            figure.suptitle(f"{mode.upper()} PREPARATION AUDIT | no model-performance claims", fontsize=14, fontweight="bold")
            figure.tight_layout(rect=(0, 0, 1, .95))
            for suffix in ("png", "pdf"):
                name = f"preparation_audit.{suffix}"
                figure.savefig(out_dir / name, dpi=180, bbox_inches="tight")
                summary["figures"].append(name)
            plt.close(figure)
        except ImportError as exc:
            summary["warnings"].append(f"Figure dependency unavailable: {exc}")
    lines = [f"# {mode.title()} preparation audit", "",
             "**This is preprocessing evidence, not a trained-model result.** The following exact counts come from the complete saved corpus and its passing audit.", "",
             f"Context window: **{manifest['context_length']} tokens**. Every condition retains **{rows[0]['source_tokens']:,} source tokens per pass** across **{rows[0]['examples']:,} training examples**." if rows else "No preparation conditions are present.", "",
             "| Condition | Unsupported numeric tokens | Fraction | Fragmented examples | Active solution labels | Masked numeric labels | Padding |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for row in rows:
        lines.append(f"| {row['condition']} | {row['unsupported_numeric_tokens']:,} | {100*(row['unsupported_numeric_token_fraction'] or 0):.2f}% | {row['fragmented_examples']:,} | {row['active_solution_labels']:,} | {row['masked_numeric_tokens']:,} | {100*row['padding_fraction']:.2f}% |")
    lines += ["", "## Interpretation", "",
              "C preserves complete worked examples. E leaves A's input construction unchanged and removes loss terms for annotated unsupported numerical targets. D removes a matched quantity of numerical supervision within the recorded strata, without using support status to choose the targets. D and E therefore have identical aggregate label counts, but need not mask the same targets.", "",
              "The unsupported-token rate describes the input context before loss masking. It remains the same in A, D, and E; an equal structural rate does not mean their loss functions are the same. The active-label column records the intended supervision difference. Padding and processed tensor slots are reported separately from source exposure.", "",
              "These counts verify that the intended experimental treatments exist and expose their cost. They do not show whether a trained model benefits. That conclusion requires completed matched-seed evaluations and the paired analysis.", "",
              "## Files", "", "- [Condition counts](preparation_audit.csv)", "- [Individual audit checks](preparation_checks.csv)",
              "- [Matched masking strata](mask_strata.csv)", "- [Machine-readable evidence](preparation_audit.json)"]
    lines.extend(f"- [{name}]({name})" for name in summary["figures"])
    (out_dir / "preparation_audit.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    _atomic_json(out_dir / "preparation_audit.json", summary)
    return summary
