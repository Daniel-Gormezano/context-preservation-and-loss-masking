"""Shared, dependency-light file formats and deterministic utilities."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Iterable

SCHEMA_VERSION = 1
CONDITIONS = ("A", "B", "C", "D", "E")
CONDITION_NAMES = {
    "A": "Fixed token boundaries",
    "B": "Paragraph boundaries",
    "C": "Complete worked examples",
    "D": "Fixed boundaries + matched random masking",
    "E": "Fixed boundaries + dependency masking",
}
SPLITS = ("train", "dev", "test_id", "test_ood_template", "test_ood_length")


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def digest(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def file_digest(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: str | Path, value: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def read_jsonl(path: str | Path) -> list[dict]:
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_jsonl(path: str | Path, rows: Iterable[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    os.replace(temporary, path)


def load_config(path: str | Path) -> dict:
    config = read_json(path)
    for section in ("experiment", "data", "model", "training", "evaluation", "output"):
        if section not in config:
            raise ValueError(f"Config is missing {section!r}")
    if config["experiment"]["mode"] not in ("smoke", "pilot", "research"):
        raise ValueError("experiment.mode must be smoke, pilot, or research")
    if not set(config["experiment"]["conditions"]).issubset(CONDITIONS):
        raise ValueError("Unknown experimental condition")
    if config["model"]["context_length"] < 64:
        raise ValueError("context_length must be at least 64")
    if config["model"]["backend"] == "tiny" and config["experiment"]["mode"] == "research":
        raise ValueError("The random tiny model is a verification backend, not the pretrained research study")
    return config


def resolve_path(root: str | Path, value: str) -> Path:
    value_path = Path(value)
    return value_path if value_path.is_absolute() else Path(root) / value_path

