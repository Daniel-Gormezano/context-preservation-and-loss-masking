"""Audited full-pass training with exact accumulation and resumable checkpoints."""
from __future__ import annotations

import contextlib
import copy
import hashlib
import importlib.metadata
import json
import math
import os
import random
import platform
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

from .modeling import (build_model, checkpoint_model_state, model_forward,
                       require_torch, resolve_device, restore_model_state,
                       save_model_bundle, shifted_loss_sum)


def _now():
    return datetime.now(timezone.utc).isoformat()


def _runtime_metadata(device):
    torch = require_torch()
    software = {"python": sys.version.split()[0], "torch": str(torch.__version__),
                "cuda_build": torch.version.cuda}
    for package in ("transformers", "peft", "tokenizers", "numpy"):
        try:
            software[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            software[package] = None
    hardware = {"device": str(device), "platform": platform.platform(),
                "machine": platform.machine(), "cpu_count": os.cpu_count(),
                "torch_threads": torch.get_num_threads(),
                "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else (platform.processor() or platform.machine()),
                "deterministic_algorithms": torch.are_deterministic_algorithms_enabled()}
    return software, hardware


def _read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _json_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _file_hash(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def _directory_hash(path):
    result = hashlib.sha256()
    for item in sorted(Path(path).rglob("*")):
        if item.is_file():
            result.update(item.relative_to(path).as_posix().encode())
            result.update(_file_hash(item).encode())
    return result.hexdigest()


def _atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix="." + path.name + "-", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_name, path)
    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)


def _save_checkpoint(path, state):
    """An atomic file named checkpoints/latest; no partial directory is valid."""
    torch = require_torch()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=".checkpoint-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            torch.save(state, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_name, path)
    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)


def _capture_rng():
    torch = require_torch()
    result = {"python": random.getstate(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        result["cuda"] = torch.cuda.get_rng_state_all()
    try:
        import numpy as np
        state = np.random.get_state()
        result["numpy"] = [state[0], state[1].tolist(), state[2], state[3], state[4]]
    except ImportError:
        pass
    return result


def _restore_rng(state):
    torch = require_torch()
    random.setstate(state["python"])
    torch.set_rng_state(state["torch"].cpu())
    if "cuda" in state and torch.cuda.is_available():
        if len(state["cuda"]) != torch.cuda.device_count():
            raise ValueError("Resume CUDA device count differs from the checkpoint.")
        torch.cuda.set_rng_state_all([item.cpu() for item in state["cuda"]])
    if "numpy" in state:
        import numpy as np
        value = state["numpy"]
        np.random.set_state((value[0], np.asarray(value[1], dtype=np.uint32), *value[2:]))


def _set_seed(seed, training_config):
    torch = require_torch()
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed % (2**32))
    except ImportError:
        pass
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    threads = int(training_config.get("threads", min(4, os.cpu_count() or 1)))
    if threads < 1:
        raise ValueError("training.threads must be positive.")
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(bool(training_config.get("deterministic", True)))
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.benchmark = False


def _resolve_prepared_path(prepared_dir, value):
    path = Path(value)
    return path if path.is_absolute() else Path(prepared_dir) / path


def _load_rows(path, length):
    rows = []
    with Path(path).open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            for key in ("input_ids", "labels", "segment_ids", "position_ids"):
                if len(row.get(key, [])) != length:
                    raise ValueError(f"{path}:{line_number}: {key} does not have context_length elements.")
            if len(row.get("source_ids", [])) != length:
                raise ValueError(f"{path}:{line_number}: source_ids must align with all token positions.")
            previous = None
            for index, (token, label, segment, position) in enumerate(zip(
                    row["input_ids"], row["labels"], row["segment_ids"], row["position_ids"])):
                if label != -100 and label != token:
                    raise ValueError("Active labels must equal their unshifted input token IDs.")
                if segment < 0:
                    if label != -100 or row["source_ids"][index]:
                        raise ValueError("Padding cannot carry supervised labels or source coordinates.")
                elif index == 0 or segment != previous:
                    if label != -100 or position != 0:
                        raise ValueError("Every segment must start at position zero with label -100.")
                elif position != row["position_ids"][index - 1] + 1:
                    raise ValueError("Position IDs must increase within each segment.")
                previous = segment
            row["_active"] = sum(label != -100 for label in row["labels"][1:])
            row["_source"] = sum(bool(value) for value in row["source_ids"])
            row["_nonpad"] = sum(value >= 0 for value in row["segment_ids"])
            if int(row.get("nonpad_tokens", row["_nonpad"])) != row["_nonpad"]:
                raise ValueError("Prepared nonpad_tokens disagrees with segment IDs.")
            rows.append(row)
    if not rows:
        raise ValueError("Training condition contains no rows.")
    return rows


def epoch_update_groups(row_count, updates_per_epoch, seed, epoch):
    """Partition one permutation into nearly equal groups, without drop or repeat."""
    if updates_per_epoch < 1 or updates_per_epoch > row_count:
        raise ValueError("optimizer_updates_per_epoch must be between one and the condition row count.")
    indices = list(range(row_count))
    random.Random(int(seed) + 1_000_003 * int(epoch)).shuffle(indices)
    return [indices[group * row_count // updates_per_epoch:(group + 1) * row_count // updates_per_epoch]
            for group in range(updates_per_epoch)]


def _collate(rows, device):
    torch = require_torch()
    return {key: torch.tensor([row[key] for row in rows], dtype=torch.long, device=device)
            for key in ("input_ids", "labels", "segment_ids", "position_ids")}


def _autocast(device, precision):
    torch = require_torch()
    if precision in ("fp32", "float32", "no", "none"):
        return contextlib.nullcontext()
    if precision in ("fp16", "float16"):
        if device.type != "cuda":
            raise ValueError("fp16 training is supported only on CUDA; use fp32 on CPU.")
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    if precision in ("bf16", "bfloat16"):
        if device.type not in ("cpu", "cuda"):
            raise ValueError("bf16 training requires CPU or CUDA.")
        if device.type == "cuda" and not torch.cuda.is_bf16_supported():
            raise ValueError("This CUDA device does not support bf16.")
        return torch.autocast(device_type=device.type, dtype=torch.bfloat16)
    raise ValueError(f"Unknown training precision: {precision!r}")


def _resolve_precision(device, precision):
    torch = require_torch()
    if precision == "auto":
        return "bf16" if device.type == "cuda" and torch.cuda.is_bf16_supported() else "fp32"
    return precision


def _append_history(path, record):
    with Path(path).open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def _reconcile_history(path, completed_groups):
    path = Path(path)
    records = []
    if path.exists():
        lines = path.read_text(encoding="utf-8").splitlines()
        for index, line in enumerate(lines):
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                if index == len(lines) - 1:
                    break  # An interrupted final append is beyond the checkpoint.
                raise
            if item["group_step"] <= completed_groups:
                records.append(item)
    if [item["group_step"] for item in records] != list(range(1, completed_groups + 1)):
        raise ValueError("History is missing committed checkpoint updates; refusing an incomplete record.")
    fd, name = tempfile.mkstemp(prefix=".history-", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            for item in records:
                stream.write(json.dumps(item, sort_keys=True, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def _dev_rows(prepared_dir, manifest, tokenizer, context_length):
    raw_dir = _resolve_prepared_path(prepared_dir, manifest.get("paths", {}).get("raw_dir", "raw"))
    path = raw_dir / "dev.jsonl"
    if not path.exists():
        return []
    result = []
    bos, eos = getattr(tokenizer, "bos_token_id", None), getattr(tokenizer, "eos_token_id", None)
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        example = json.loads(line)
        ids = list(tokenizer.encode(example["text"], add_special_tokens=False))
        if bos is not None:
            ids.insert(0, int(bos))
        if eos is not None:
            ids.append(int(eos))
        if len(ids) > context_length:
            raise ValueError("A dev example exceeds the context window; no silent truncation is allowed.")
        result.append(ids)
    return result


def _evaluate_dev_nll(model, rows, device, precision):
    torch = require_torch()
    if not rows:
        return None
    training = model.training
    model.eval()
    numerator, denominator = 0.0, 0
    try:
        with torch.no_grad():
            for ids in rows:
                inputs = torch.tensor([ids], dtype=torch.long, device=device)
                positions = torch.arange(len(ids), device=device).unsqueeze(0)
                labels = inputs.clone()
                labels[:, 0] = -100
                with _autocast(device, precision):
                    logits = model_forward(model, inputs, torch.zeros_like(inputs), positions)
                    loss, count = shifted_loss_sum(logits, labels)
                numerator += float(loss.item())
                denominator += count
    finally:
        model.train(training)
    return numerator / denominator if denominator else None


def train_run(prepared_dir: Path, run_dir: Path, condition: str, seed: int,
              config: dict, resume: bool = False) -> dict:
    """Train all configured source passes and publish only a completed final model.

    Resume is from an atomic *optimizer-boundary* checkpoint. Model, optimizer,
    scheduler, scaler, RNGs, shuffle cursor, counters, and history are restored.
    Checkpoint pickle files must be trusted locally generated study artifacts.
    """
    torch = require_torch()
    prepared_dir, run_dir = Path(prepared_dir).resolve(), Path(run_dir).resolve()
    config = copy.deepcopy(config)
    training = config.setdefault("training", {})
    training["seed"] = int(seed)
    if condition not in ("A", "B", "C", "D", "E"):
        raise ValueError("condition must be one of A, B, C, D, E.")
    audit = _read_json(prepared_dir / "audit.json")
    if audit.get("passed") is not True:
        raise ValueError("Preparation has not passed its audit; training is forbidden.")
    manifest = _read_json(prepared_dir / "manifest.json")
    prepared_model = manifest.get("config", {}).get("model", {})
    if prepared_model.get("backend", config["model"]["backend"]) != config["model"]["backend"]:
        raise ValueError("Training model backend differs from the audited tokenizer.")
    if config["model"]["backend"] == "hf" and prepared_model:
        if config["model"].get("name") != prepared_model.get("name"):
            raise ValueError("Training model name differs from the audited preparation.")
        # Preparation resolved moving Hub references and saved the tokenizer.
        # The corresponding model must use that same immutable revision.
        config["model"]["revision"] = prepared_model["revision"]
    context_length = int(config["model"]["context_length"])
    if context_length != int(manifest["context_length"]):
        raise ValueError("Training context length differs from the audited preparation.")
    mode = config.get("experiment", {}).get("mode", "research")
    if manifest.get("mode", mode) != mode:
        raise ValueError("Prepared mode and training mode differ; smoke and research must remain separate.")
    condition_path = _resolve_prepared_path(prepared_dir, manifest["paths"]["conditions"][condition])
    condition_hash = _file_hash(condition_path)
    info = manifest.get("conditions", {}).get(condition, {})
    recorded_hash = info.get("sha256", info.get("file_sha256", manifest.get("condition_hashes", {}).get(condition)))
    if recorded_hash is not None and recorded_hash != condition_hash:
        raise ValueError("Condition contents changed after preparation.")
    rows = _load_rows(condition_path, context_length)
    epochs = int(training.get("epochs", 1))
    batch_size = int(training.get("batch_size", 1))
    accumulation = int(training.get("gradient_accumulation_steps", 1))
    if min(epochs, batch_size, accumulation) < 1:
        raise ValueError("epochs, batch_size, and gradient_accumulation_steps must be positive.")
    updates_per_epoch = int(manifest.get("optimizer_updates_per_epoch", math.ceil(len(rows) / (batch_size * accumulation))))
    groups_by_epoch = [epoch_update_groups(len(rows), updates_per_epoch, seed, epoch) for epoch in range(epochs)]
    for groups in groups_by_epoch:
        if any(sum(rows[index]["_active"] for index in group) == 0 for group in groups):
            raise ValueError("An entire update group has no active labels; reduce the common update-group count.")
    total_updates = updates_per_epoch * epochs
    device = resolve_device(training.get("device", "auto"))
    precision = _resolve_precision(device, training.get("precision", "fp32"))
    training["precision"] = precision
    fingerprint_config = copy.deepcopy(config)
    fingerprint_config.pop("output", None)
    for key in ("device", "threads"):
        fingerprint_config["training"].pop(key, None)
    source_hashes = {name: _file_hash(Path(__file__).with_name(name))
                     for name in ("modeling.py", "training.py")}
    identity_fields = {"config_hash": _json_hash(fingerprint_config), "condition": condition, "seed": int(seed),
                       "dataset_fingerprint": manifest["dataset_fingerprint"],
                       "condition_sha256": condition_hash, "optimizer_updates_per_epoch": updates_per_epoch,
                       "source_hashes": source_hashes}
    run_identity = _json_hash(identity_fields)
    run_manifest_path = run_dir / "run_manifest.json"
    checkpoint_path = run_dir / "checkpoints" / "latest"
    history_path = run_dir / "history.jsonl"
    previous_manifest = None
    if run_manifest_path.exists():
        previous_manifest = _read_json(run_manifest_path)
        if not resume:
            raise FileExistsError(f"Run already exists; use --resume explicitly: {run_dir}")
        if previous_manifest.get("run_identity") != run_identity:
            raise ValueError("Resume identity mismatch: data, condition, seed, or training configuration changed.")
        if previous_manifest.get("status") == "completed":
            if not (run_dir / "model").is_dir():
                raise ValueError("Completed run is missing its final model.")
            if _directory_hash(run_dir / "model") != previous_manifest.get("model_fingerprint"):
                raise ValueError("Completed model files differ from their recorded fingerprint.")
            return _read_json(run_dir / "train_metrics.json")
    elif resume:
        raise FileNotFoundError(f"No run exists to resume: {run_dir}")
    elif run_dir.exists() and any(run_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite a nonempty directory without a run manifest: {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=True)
    _set_seed(int(seed), training)
    with _autocast(device, precision):
        pass  # Validate precision before loading a model or writing checkpoints.
    from .tokenization import load_tokenizer
    tokenizer = load_tokenizer(config, prepared_dir=prepared_dir)
    checkpoint = None
    if resume:
        if not checkpoint_path.is_file():
            raise FileNotFoundError("Run has no complete optimizer-boundary checkpoint to resume.")
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if checkpoint.get("run_identity") != run_identity:
            raise ValueError("Checkpoint identity does not match the requested run.")
    revision = checkpoint.get("model_info", {}).get("resolved_revision") if checkpoint else None
    model, model_info = build_model(config, tokenizer, device, for_training=True, resolved_revision=revision)
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not parameters:
        raise ValueError("Model has no trainable parameters.")
    optimizer = torch.optim.AdamW(parameters, lr=float(training.get("learning_rate", 3e-4)),
                                  weight_decay=float(training.get("weight_decay", 0.0)))
    warmup_ratio = float(training.get("warmup_ratio", 0.0))
    if not 0 <= warmup_ratio < 1:
        raise ValueError("warmup_ratio must be in [0,1).")
    warmup_steps = int(total_updates * warmup_ratio)

    def lr_multiplier(step):
        if warmup_steps and step < warmup_steps:
            return (step + 1) / warmup_steps
        return max(0.0, (total_updates - step) / max(1, total_updates - warmup_steps))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_multiplier)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and precision in ("fp16", "float16"))
    counters = {"source_tokens_seen": 0, "nonpad_tokens_seen": 0, "padded_tokens_seen": 0,
                "input_tokens_processed": 0, "active_labels_seen": 0, "rows_seen": 0}
    state = {"next_epoch": 0, "next_group": 0, "next_row_cursor": 0, "global_step": 0,
             "group_step": 0, "loss_sum": 0.0, "counters": counters, "wall_seconds": 0.0,
             "per_epoch": [], "epoch_open": {"loss_sum": 0.0, "active_labels": 0, "rows": 0}}
    if checkpoint is not None:
        restore_model_state(model, checkpoint["model_state"], model_info)
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        scaler.load_state_dict(checkpoint["scaler"])
        state = checkpoint["training_state"]
        counters = state["counters"]
        if not (0 <= state["next_epoch"] <= epochs and 0 <= state["next_group"] < updates_per_epoch):
            raise ValueError("Checkpoint epoch/group cursor is invalid.")
        if state["next_epoch"] == epochs and state["next_group"] != 0:
            raise ValueError("Completed checkpoint has an invalid group cursor.")
        if state["next_row_cursor"] != state["next_group"] * len(rows) // updates_per_epoch:
            raise ValueError("Checkpoint row cursor and update-group cursor disagree.")
        if state["global_step"] != state["group_step"]:
            raise ValueError("Checkpoint does not preserve the required optimizer-update schedule.")
        _reconcile_history(history_path, state["group_step"])
        _restore_rng(checkpoint["rng"])
    else:
        history_path.write_text("", encoding="utf-8")
    software, hardware = _runtime_metadata(device)
    run_manifest = {
        "schema_version": 1, "status": "running", "completed": False,
        "mode": mode, "condition": condition, "seed": int(seed), "config": config,
        "run_identity": run_identity, **identity_fields, "prepared_dir": str(prepared_dir),
        "model_info": model_info, "started_at": (previous_manifest or {}).get("started_at", _now()),
        "updated_at": _now(), "resumed": bool(resume), "device": str(device),
        "generation_prompt_special_tokens": int(getattr(tokenizer, "bos_token_id", None) is not None),
        "optimizer_updates_per_epoch": updates_per_epoch, "planned_optimizer_updates": total_updates,
        "checkpoint_path": "checkpoints/latest", "model_path": "model",
        "software": software, "hardware": hardware,
    }
    _atomic_json(run_manifest_path, run_manifest)
    segment_start = time.perf_counter()
    prior_wall = float(state["wall_seconds"])

    def checkpoint_now():
        state["wall_seconds"] = prior_wall + time.perf_counter() - segment_start
        _save_checkpoint(checkpoint_path, {
            "schema_version": 1, "run_identity": run_identity, "model_info": model_info,
            "model_state": checkpoint_model_state(model, model_info), "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
            "training_state": copy.deepcopy(state), "rng": _capture_rng(),
        })

    checkpoint_every = int(training.get("checkpoint_every", 50))
    eval_every = int(training.get("eval_every", 0))
    if checkpoint_every < 1 or eval_every < 0:
        raise ValueError("checkpoint_every must be positive and eval_every nonnegative.")
    dev = _dev_rows(prepared_dir, manifest, tokenizer, context_length) if eval_every else []
    try:
        if checkpoint is None:
            checkpoint_now()
        first_epoch = state["next_epoch"]
        first_group = state["next_group"]
        for epoch in range(first_epoch, epochs):
            groups = groups_by_epoch[epoch]
            begin = first_group if epoch == first_epoch else 0
            for group_number in range(begin, updates_per_epoch):
                group = groups[group_number]
                group_active = sum(rows[index]["_active"] for index in group)
                optimizer.zero_grad(set_to_none=True)
                group_loss = 0.0
                microbatches = 0
                for offset in range(0, len(group), batch_size):
                    minibatch = [rows[index] for index in group[offset:offset + batch_size]]
                    tensors = _collate(minibatch, device)
                    with _autocast(device, precision):
                        logits = model_forward(model, tensors["input_ids"], tensors["segment_ids"], tensors["position_ids"])
                        loss_sum, count = shifted_loss_sum(logits, tensors["labels"])
                    if not torch.isfinite(loss_sum):
                        raise FloatingPointError("Nonfinite training loss; no partial update is committed.")
                    if count != sum(row["_active"] for row in minibatch):
                        raise AssertionError("Model loss and prepared active-label counts disagree.")
                    scaler.scale(loss_sum / group_active).backward()
                    group_loss += float(loss_sum.detach().item())
                    microbatches += int(count > 0)
                scaler.unscale_(optimizer)
                max_norm = float(training.get("max_grad_norm", 1.0))
                if max_norm > 0:
                    torch.nn.utils.clip_grad_norm_(parameters, max_norm, error_if_nonfinite=not scaler.is_enabled())
                used_lr = float(optimizer.param_groups[0]["lr"])
                old_scale = float(scaler.get_scale())
                scaler.step(optimizer)
                scaler.update()
                if scaler.is_enabled() and float(scaler.get_scale()) < old_scale:
                    raise FloatingPointError("AMP skipped an update; use bf16 or fp32 in a new run. The last valid checkpoint is retained.")
                scheduler.step()
                state["global_step"] += 1
                state["group_step"] += 1
                state["loss_sum"] += group_loss
                counters["source_tokens_seen"] += sum(rows[index]["_source"] for index in group)
                counters["nonpad_tokens_seen"] += sum(rows[index]["_nonpad"] for index in group)
                counters["input_tokens_processed"] += len(group) * context_length
                counters["padded_tokens_seen"] += sum(context_length - rows[index]["_nonpad"] for index in group)
                counters["active_labels_seen"] += group_active
                counters["rows_seen"] += len(group)
                state["epoch_open"]["loss_sum"] += group_loss
                state["epoch_open"]["active_labels"] += group_active
                state["epoch_open"]["rows"] += len(group)
                epoch_end = group_number + 1 == updates_per_epoch
                state["next_epoch"] = epoch + 1 if epoch_end else epoch
                state["next_group"] = 0 if epoch_end else group_number + 1
                state["next_row_cursor"] = state["next_group"] * len(rows) // updates_per_epoch
                history = {"group_step": state["group_step"], "optimizer_step": state["global_step"],
                           "epoch": epoch + 1, "group_in_epoch": group_number + 1, "rows": len(group),
                           "microbatches_with_loss": microbatches,
                           "microbatches_processed": math.ceil(len(group) / batch_size), "active_labels": group_active,
                           "loss_sum": group_loss, "nll": group_loss / group_active, "learning_rate": used_lr,
                           "source_tokens_seen": counters["source_tokens_seen"],
                           "active_labels_seen": counters["active_labels_seen"]}
                if eval_every and state["global_step"] % eval_every == 0:
                    history["dev_next_token_nll"] = _evaluate_dev_nll(model, dev, device, precision)
                if epoch_end:
                    summary = state["epoch_open"]
                    state["per_epoch"].append({"epoch": epoch + 1, **summary,
                                               "nll": summary["loss_sum"] / summary["active_labels"]})
                    state["epoch_open"] = {"loss_sum": 0.0, "active_labels": 0, "rows": 0}
                _append_history(history_path, history)
                if state["group_step"] % checkpoint_every == 0 or epoch_end:
                    checkpoint_now()
        if state["next_epoch"] != epochs or state["global_step"] != total_updates:
            raise AssertionError("The run did not complete the specified source passes and optimizer updates.")
        expected_source = epochs * sum(row["_source"] for row in rows)
        expected_active = epochs * sum(row["_active"] for row in rows)
        if counters["source_tokens_seen"] != expected_source or counters["active_labels_seen"] != expected_active:
            raise AssertionError("Full-epoch token accounting failed.")
        checkpoint_now()
        save_model_bundle(model, tokenizer, run_dir / "model", config, model_info)
        model_fingerprint = _directory_hash(run_dir / "model")
        metrics = {
            "schema_version": 1, "status": "completed", "completed": True, "mode": mode,
            "condition": condition, "seed": int(seed), "epochs_completed": epochs,
            "optimizer_steps": state["global_step"], "accumulation_groups": state["group_step"],
            "optimizer_updates_per_epoch": updates_per_epoch, **counters,
            "source_tokens_per_epoch": sum(row["_source"] for row in rows),
            "active_labels_per_epoch": sum(row["_active"] for row in rows),
            "source_passes_completed": epochs, "training_nll": state["loss_sum"] / counters["active_labels_seen"],
            "mean_loss_per_active_label": state["loss_sum"] / counters["active_labels_seen"],
            "loss_sum": state["loss_sum"], "wall_seconds": prior_wall + time.perf_counter() - segment_start,
            "per_epoch": state["per_epoch"], "model_fingerprint": model_fingerprint,
            "total_parameters": model_info["total_parameters"], "trainable_parameters": model_info["trainable_parameters"],
            "device": str(device), "precision": precision,
            "normalization": "summed shifted CE / total active labels in each effective update group",
            "counter_note": "Source counts follow nonempty prepared source_ids; input counts include every tensor slot, including special tokens and padding.",
        }
        _atomic_json(run_dir / "train_metrics.json", metrics)
        run_manifest.update(status="completed", completed=True, updated_at=_now(), completed_at=_now(),
                            model_fingerprint=model_fingerprint, optimizer_steps=state["global_step"], epochs_completed=epochs)
        _atomic_json(run_manifest_path, run_manifest)
        return metrics
    except BaseException as error:
        # Only checkpoints already committed at an update boundary are resumable.
        # Saving an in-progress group here would corrupt the RNG/gradient cursor.
        run_manifest.update(status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                            completed=False, updated_at=_now(), error=f"{type(error).__name__}: {error}")
        _atomic_json(run_manifest_path, run_manifest)
        raise
