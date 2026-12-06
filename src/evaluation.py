"""Exact, resumable evaluation of intact held-out reasoning examples.

Only an explicit final ``Answer: <number>.`` line is scored as an answer.
Model text is never executed.  A missing answer is incorrect, not silently
recovered from the last number in a rationale.  Every prompt is passed intact;
when necessary only the *generation* allowance is reduced to the available
context space and that reduction is recorded in the prediction row.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from collections import Counter
from fractions import Fraction
from pathlib import Path
from typing import Any

PARSER_VERSION = "exact-answer-v1"
DEFAULT_SPLITS = ("test_id", "test_ood_template", "test_ood_length")
_NUMBER = r"[+-]?(?:\d+\s*/\s*[+-]?\d+|\d+(?:\.\d+)?|\.\d+)"
_NUMBER_RE = re.compile(rf"^{_NUMBER}$")
_ANSWER_RE = re.compile(rf"^Answer:\s*({_NUMBER})\s*\.?\s*$", re.IGNORECASE)
_ANSWER_MARKER = re.compile(r"^\s*Answer\s*:", re.IGNORECASE)
_STEP_RE = re.compile(
    rf"^Step\s+(\d+):\s*([A-Za-z][A-Za-z0-9_]*)\s*=\s*({_NUMBER})\s*\.?\s*$",
    re.IGNORECASE,
)


def parse_fraction(value: Any) -> Fraction | None:
    """Parse a bounded integer, decimal, or rational; reject all other syntax."""
    if isinstance(value, Fraction):
        return value
    if isinstance(value, bool):
        return None
    text = str(value).strip()
    if len(text) > 256 or not _NUMBER_RE.fullmatch(text):
        return None
    try:
        return Fraction(re.sub(r"\s+", "", text))
    except (ValueError, ZeroDivisionError, OverflowError):
        return None


def canonical_fraction(value: Fraction | str | int) -> str:
    number = parse_fraction(value)
    if number is None:
        raise ValueError(f"Not an exact rational: {value!r}")
    return str(number)


def parse_final_answer(text: str) -> Fraction | None:
    """Require exactly one answer marker, on the final nonempty line."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines or sum(bool(_ANSWER_MARKER.match(line)) for line in lines) != 1:
        return None
    match = _ANSWER_RE.fullmatch(lines[-1])
    return parse_fraction(match.group(1)) if match else None


def parse_steps(text: str) -> dict[tuple[int, str], Fraction]:
    """Read numbered result lines; ambiguous repeated indices/names earn no credit."""
    candidates: list[tuple[int, str, Fraction]] = []
    for line in text.splitlines():
        match = _STEP_RE.fullmatch(line.strip())
        if match:
            value = parse_fraction(match.group(3))
            if value is not None:
                candidates.append((int(match.group(1)), match.group(2), value))
    indices = Counter(index for index, _, _ in candidates)
    names = Counter(name for _, name, _ in candidates)
    return {
        (index, name): value
        for index, name, value in candidates
        if indices[index] == 1 and names[name] == 1
    }


def score_prediction(prediction_text: str, example: dict[str, Any]) -> dict[str, Any]:
    gold = parse_fraction(example["answer"])
    if gold is None:
        raise ValueError(f"Invalid gold answer in example {example.get('id')!r}")
    answer = parse_final_answer(prediction_text)
    predicted_steps = parse_steps(prediction_text)
    step_correct = 0
    for index, step in enumerate(example.get("steps", []), 1):
        expected = parse_fraction(step["value"])
        if expected is None:
            raise ValueError(f"Invalid gold step in example {example.get('id')!r}")
        step_correct += predicted_steps.get((index, step["name"])) == expected
    return {
        "gold_answer": str(gold),
        "predicted_answer": str(answer) if answer is not None else None,
        "correct": answer is not None and answer == gold,
        "format_valid": answer is not None,
        "step_correct": int(step_correct),
        "step_total": len(example.get("steps", [])),
    }


def _read_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _model_fingerprint(run_dir: Path) -> str:
    """Content hashes survive moving/copying artifacts, unlike file mtimes."""
    inventory: list[tuple[str, str]] = []
    manifest = run_dir / "run_manifest.json"
    if manifest.is_file():
        inventory.append((manifest.name, _hash_file(manifest)))
    model_dir = run_dir / "model"
    if model_dir.is_dir():
        inventory.extend(
            (path.relative_to(run_dir).as_posix(), _hash_file(path))
            for path in sorted(model_dir.rglob("*"))
            if path.is_file()
        )
    return hashlib.sha256(json.dumps(inventory, sort_keys=True).encode()).hexdigest()


def _mode(metadata: dict[str, Any]) -> str | None:
    return metadata.get("mode") or metadata.get("config", {}).get("experiment", {}).get("mode")


def _completed(metadata: dict[str, Any]) -> bool:
    return metadata.get("status") in {"complete", "completed"} or metadata.get("completed") is True


def scientific_config(
    config: dict[str, Any], model_info: dict[str, Any] | None = None,
    precision_override: str | None = None,
) -> dict[str, Any]:
    """Canonical scientific settings; exclude run seeds and execution logistics.

    Seeds are paired explicitly by analysis. Device, logging, output paths, and
    the requested list of runs are not scientific interventions. Resolved model
    revisions and actual numerical precision remain part of the identity.
    """
    model = json.loads(json.dumps(config.get("model", {})))
    training = json.loads(json.dumps(config.get("training", {})))
    for key in ("seed", "device", "threads", "checkpoint_every", "eval_every"):
        training.pop(key, None)
    if model_info and model_info.get("resolved_revision"):
        model["revision"] = model_info["resolved_revision"]
    precision = training.get("precision")
    if precision == "auto" and precision_override:
        precision = precision_override
    if precision is not None:
        training["precision"] = {"float32": "fp32", "float16": "fp16", "bfloat16": "bf16"}.get(precision, precision)
    experiment = config.get("experiment", {})
    return {
        "experiment": {"name": experiment.get("name", ""), "mode": experiment.get("mode", "research")},
        "data": config.get("data", {}), "model": model, "training": training,
    }


def identity_hash(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _load_examples(path: Path, split: str) -> list[dict[str, Any]]:
    examples: list[dict[str, Any]] = []
    seen: set[str] = set()
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            example = json.loads(line)
            example_id = str(example["id"])
            if example_id in seen:
                raise ValueError(f"Duplicate example {example_id!r} in {path}")
            if example.get("split", split) != split:
                raise ValueError(f"Split mismatch at {path}:{line_number}")
            if not isinstance(example.get("prompt"), str) or not example["prompt"]:
                raise ValueError(f"Missing intact prompt in {example_id!r}")
            parse_gold = parse_fraction(example["answer"])
            if parse_gold is None:
                raise ValueError(f"Invalid exact answer in {example_id!r}")
            seen.add(example_id)
            examples.append(example)
    return examples


def _resume_rows(path: Path) -> list[dict[str, Any]]:
    """Recover only an interrupted, unterminated final JSONL write."""
    if not path.exists():
        return []
    data = path.read_bytes()
    lines = data.splitlines(keepends=True)
    rows: list[dict[str, Any]] = []
    offset = 0
    for index, line in enumerate(lines):
        if not line.strip():
            offset += len(line)
            continue
        try:
            row = json.loads(line)
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            if index == len(lines) - 1 and not line.endswith(b"\n"):
                with path.open("r+b") as handle:
                    handle.truncate(offset)
                return rows
            raise ValueError(f"Corrupt completed prediction line in {path}") from exc
        if not isinstance(row, dict):
            raise ValueError(f"Prediction row must be an object in {path}")
        rows.append(row)
        offset += len(line)
    if data and not data.endswith(b"\n"):
        with path.open("ab") as handle:
            handle.write(b"\n")
    return rows


def summarize_predictions(rows: list[dict[str, Any]]) -> dict[str, Any]:
    count = len(rows)
    steps = sum(int(row.get("step_total", 0)) for row in rows)
    return {
        "n_examples": count,
        "accuracy": sum(bool(row["correct"]) for row in rows) / count if count else None,
        "format_valid_rate": sum(bool(row["format_valid"]) for row in rows) / count if count else None,
        "step_accuracy": sum(int(row.get("step_correct", 0)) for row in rows) / steps if steps else None,
        "step_total": steps,
        "generation_tokens": sum(int(row.get("generation_tokens", 0)) for row in rows),
        "generation_seconds": sum(float(row.get("latency_s", 0.0)) for row in rows),
        "output_budget_capped_examples": sum(bool(row.get("output_budget_capped")) for row in rows),
    }


def evaluate_run(
    run_dir: Path,
    prepared_dir: Path,
    config: dict[str, Any],
    splits: list[str] | tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """Evaluate a completed run, resuming verified per-example JSONL records."""
    run_dir, prepared_dir = Path(run_dir), Path(prepared_dir)
    prepared = _read_json(prepared_dir / "manifest.json")
    run_manifest = _read_json(run_dir / "run_manifest.json")
    if not _completed(run_manifest):
        raise ValueError(f"Evaluation requires a completed training run: {run_dir}")
    mode = _mode(run_manifest) or _mode(prepared) or config.get("experiment", {}).get("mode", "research")
    for origin, value in (("prepared", _mode(prepared)), ("config", config.get("experiment", {}).get("mode"))):
        if value is not None and value != mode:
            raise ValueError(f"Refusing to mix {mode!r} run with {origin} mode {value!r}")
    condition = str(run_manifest["condition"])
    seed = int(run_manifest["seed"])
    settings = config.get("evaluation", {})
    max_new_tokens = int(settings.get("max_new_tokens", 256))
    if max_new_tokens < 1:
        raise ValueError("evaluation.max_new_tokens must be positive")
    requested_splits = list(splits or settings.get("splits") or DEFAULT_SPLITS)
    raw_dir = Path(prepared.get("paths", {}).get("raw_dir", "raw"))
    if not raw_dir.is_absolute():
        raw_dir = prepared_dir / raw_dir
    sources = {split: raw_dir / f"{split}.jsonl" for split in requested_splits}
    for path in sources.values():
        if not path.is_file():
            raise FileNotFoundError(f"Missing evaluation split: {path}")
    identity = {
        "parser_version": PARSER_VERSION,
        "model_fingerprint": _model_fingerprint(run_dir),
        "prepared_fingerprint": prepared.get("dataset_fingerprint"),
        "prepared_config_hash": prepared.get("config_hash"),
        "study_config_fingerprint": identity_hash(scientific_config(run_manifest.get("config", config), run_manifest.get("model_info"))),
        "trained_model_fingerprint": run_manifest.get("model_fingerprint"),
        "condition": condition,
        "seed": seed,
        "mode": mode,
        "max_new_tokens": max_new_tokens,
        "decoding": "greedy",
    }
    output_dir = run_dir / "predictions"
    output_dir.mkdir(parents=True, exist_ok=True)
    previous_report_path = run_dir / "evaluation.json"
    previous_report = _read_json(previous_report_path) if previous_report_path.exists() else {}
    previous_splits = previous_report.get("splits", {})
    if previous_splits and any(previous_report.get(key) != value for key, value in identity.items()):
        raise ValueError("Evaluation identity changed; do not combine saved splits from different models or settings")
    preserved_splits = {key: value for key, value in previous_splits.items() if key not in requested_splits}
    for split, previous in preserved_splits.items():
        previous_source = raw_dir / f"{split}.jsonl"
        previous_identity = {**identity, "split": split, "source_sha256": _hash_file(previous_source)}
        previous_signature = hashlib.sha256(json.dumps(previous_identity, sort_keys=True).encode()).hexdigest()
        if previous.get("signature") != previous_signature:
            raise ValueError(f"Previously evaluated source changed for {split}; use a new evaluation directory")
    report: dict[str, Any] = {
        "schema_version": 1,
        "status": "running",
        **identity,
        "splits": preserved_splits,
        "prepared_condition_counts": prepared.get("conditions", {}).get(condition, {}),
    }
    model = tokenizer = metadata = modeling = None
    for split, source in sources.items():
        examples = _load_examples(source, split)
        expected = {str(example["id"]): example for example in examples}
        split_identity = {**identity, "split": split, "source_sha256": _hash_file(source)}
        signature = hashlib.sha256(json.dumps(split_identity, sort_keys=True).encode()).hexdigest()
        predictions_path = output_dir / f"{split}.jsonl"
        state_path = output_dir / f"{split}.state.json"
        if state_path.exists():
            previous = _read_json(state_path)
            if previous.get("signature") != signature:
                raise ValueError(
                    f"Evaluation identity changed for {split}; use a new run/output directory "
                    "instead of mixing predictions from different models or settings"
                )
        elif predictions_path.exists() and predictions_path.stat().st_size:
            raise ValueError(f"Unverifiable predictions without state: {predictions_path}")
        else:
            _atomic_json(state_path, {"signature": signature, **split_identity})
        rows = _resume_rows(predictions_path)
        seen: set[str] = set()
        for row in rows:
            example_id = str(row.get("example_id"))
            if example_id not in expected or example_id in seen:
                raise ValueError(f"Unknown or duplicate resumed example {example_id!r}")
            for key, value in (("condition", condition), ("seed", seed), ("split", split), ("mode", mode),
                               ("prepared_fingerprint", identity["prepared_fingerprint"]),
                               ("study_config_fingerprint", identity["study_config_fingerprint"]),
                               ("model_fingerprint", identity["model_fingerprint"]), ("evaluation_signature", signature)):
                if row.get(key) != value:
                    raise ValueError(f"Resumed prediction metadata mismatch: {key}")
            expected_score = score_prediction(row["prediction_text"], expected[example_id])
            if any(row.get(key) != value for key, value in expected_score.items()):
                raise ValueError(f"Resumed scores do not match exact parser for {example_id!r}")
            seen.add(example_id)
        _atomic_json(run_dir / "evaluation.json", report)
        remaining = [example for example in examples if str(example["id"]) not in seen]
        if remaining and model is None:
            from . import modeling as modeling_module

            modeling = modeling_module
            device = settings.get("device") or config.get("training", {}).get("device")
            model, tokenizer, metadata = modeling.load_run(run_dir, device=device)
        with predictions_path.open("a", encoding="utf-8") as handle:
            for example in remaining:
                prompt = example["prompt"]
                prompt_tokens = len(tokenizer.encode(prompt, add_special_tokens=False))
                model_config = getattr(model, "config", None)
                context_limit = getattr(model, "_ci_context_length", None)
                if context_limit is None and isinstance(metadata, dict):
                    context_limit = metadata.get("context_length") or metadata.get("config", {}).get("model", {}).get("context_length")
                if context_limit is None:
                    context_limit = getattr(model_config, "max_position_embeddings", None)
                context_limit = int(context_limit or prepared.get("context_length") or config["model"]["context_length"])
                # Generation API receives this exact string; no slicing/truncation.
                special_tokens = int((metadata or {}).get("generation_prompt_special_tokens", int(getattr(tokenizer, "bos_token_id", None) is not None)))
                available = context_limit - prompt_tokens - special_tokens
                if available < 1:
                    raise ValueError(
                        f"Intact prompt {example['id']} uses {prompt_tokens + special_tokens} "
                        f"tokens in a {context_limit}-token context; truncation is forbidden"
                    )
                effective_budget = min(max_new_tokens, available)
                started = time.perf_counter()
                if hasattr(modeling, "generate_completion"):
                    generated = modeling.generate_completion(
                        model, tokenizer, prompt, effective_budget,
                        device=settings.get("device") or config.get("training", {}).get("device"),
                    )
                    if not isinstance(generated, dict) or "text" not in generated:
                        raise TypeError("generate_completion must return a dict containing text")
                    prediction_text = generated["text"]
                    generation_tokens = int(generated.get("generation_tokens", len(tokenizer.encode(prediction_text, add_special_tokens=False))))
                    latency = float(generated.get("latency_s", time.perf_counter() - started))
                    token_count_approximate = "generation_tokens" not in generated
                else:
                    prediction_text = modeling.predict_text(
                        model, tokenizer, prompt, effective_budget,
                        device=settings.get("device") or config.get("training", {}).get("device"),
                    )
                    generation_tokens = len(tokenizer.encode(prediction_text, add_special_tokens=False))
                    latency = time.perf_counter() - started
                    token_count_approximate = True
                row = {
                    "condition": condition, "seed": seed, "example_id": str(example["id"]),
                    "split": split, "family": example["family"], "template_id": example["template_id"],
                    "difficulty": example["difficulty"], "mode": mode,
                    "prepared_fingerprint": identity["prepared_fingerprint"],
                    "study_config_fingerprint": identity["study_config_fingerprint"],
                    "model_fingerprint": identity["model_fingerprint"],
                    "evaluation_signature": signature,
                    "prediction_text": prediction_text, **score_prediction(prediction_text, example),
                    "generation_tokens": generation_tokens, "generation_tokens_approximate": token_count_approximate,
                    "latency_s": latency, "prompt_tokens": prompt_tokens,
                    "effective_max_new_tokens": effective_budget,
                    "output_budget_capped": effective_budget < max_new_tokens,
                    "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                }
                handle.write(json.dumps(row, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
                rows.append(row)
        report["splits"][split] = {
            **summarize_predictions(rows), "path": predictions_path.relative_to(run_dir).as_posix(),
            "signature": signature, "source_sha256": split_identity["source_sha256"],
        }
        _atomic_json(run_dir / "evaluation.json", report)
    report["status"] = "completed"
    _atomic_json(run_dir / "evaluation.json", report)
    return report
