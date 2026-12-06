"""Fast-tokenizer offsets for research; deterministic offline bytes for verification."""
from __future__ import annotations

import json
from pathlib import Path


class ByteTokenizer:
    """An ASCII-friendly, reversible tokenizer. No vocabulary is learned from test data."""

    pad_token_id = 0
    bos_token_id = 1
    eos_token_id = 2
    vocab_size = 259
    model_max_length = 1_000_000
    name_or_path = "context-integrity-byte-v1"
    is_fast = True
    padding_side = "right"

    def __len__(self):
        return self.vocab_size

    def encode(self, text, add_special_tokens=False, **kwargs):
        ids = [b + 3 for b in text.encode("utf-8")]
        return [self.bos_token_id] + ids if add_special_tokens else ids

    def decode(self, ids, skip_special_tokens=True, **kwargs):
        values = ids.tolist() if hasattr(ids, "tolist") else ids
        return bytes(int(v) - 3 for v in values if 3 <= int(v) < 259).decode("utf-8", errors="replace")

    def __call__(self, text, return_offsets_mapping=False, add_special_tokens=False, **kwargs):
        if not isinstance(text, str):
            raise TypeError("ByteTokenizer accepts a single string")
        ids, offsets = [], []
        if add_special_tokens:
            ids.append(self.bos_token_id)
            offsets.append((0, 0))
        for i, char in enumerate(text):
            for byte in char.encode("utf-8"):
                ids.append(byte + 3)
                offsets.append((i, i + 1))
        result = {"input_ids": ids, "attention_mask": [1] * len(ids)}
        if return_offsets_mapping:
            result["offset_mapping"] = offsets
        return result

    def save_pretrained(self, path):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        (path / "byte_tokenizer.json").write_text(json.dumps({"type": "byte-v1", "vocab_size": 259}))
        return (str(path / "byte_tokenizer.json"),)


def load_tokenizer(config: dict, prepared_dir=None):
    if config["model"]["backend"] == "tiny":
        return ByteTokenizer()
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise RuntimeError("Install the training extras: python -m pip install -e '.[train]'") from exc
    local = Path(prepared_dir) / "tokenizer" if prepared_dir is not None else None
    if local is not None and (local / "tokenizer_config.json").exists():
        tokenizer = AutoTokenizer.from_pretrained(local, use_fast=True, local_files_only=True)
    else:
        tokenizer = AutoTokenizer.from_pretrained(
            config["model"]["name"], revision=config["model"].get("revision", "main"),
            use_fast=True, trust_remote_code=False,
        )
    if not tokenizer.is_fast:
        raise ValueError("A fast tokenizer with character offsets is required")
    if tokenizer.eos_token_id is None:
        raise ValueError("The tokenizer must define an EOS token")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    if tokenizer.bos_token_id is None:
        tokenizer.bos_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    return tokenizer


def resolve_model_revision(config: dict) -> dict:
    """Resolve a moving Hub reference once; persist the immutable commit in preparation."""
    import copy
    resolved = copy.deepcopy(config)
    model = resolved["model"]
    if model["backend"] == "hf" and not Path(model["name"]).exists():
        revision = model.get("revision", "main")
        if not (len(revision) == 40 and all(c in "0123456789abcdef" for c in revision.lower())):
            from huggingface_hub import HfApi
            model["requested_revision"] = revision
            model["revision"] = HfApi().model_info(model["name"], revision=revision).sha
    return resolved
