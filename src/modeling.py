"""Models, isolated packed attention, and reproducible greedy generation.

The tiny backend is a real, offline causal transformer.  The HF backend uses
eager attention so the explicit four-dimensional segment mask is respected.
Neither backend delegates label shifting or loss normalization to transformers.
"""
from __future__ import annotations

import copy
import json
import os
import shutil
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

try:
    import torch
    from torch import nn
    from torch.nn import functional as F
except ImportError:  # Data preparation intentionally does not require torch.
    torch = None
    nn = None
    F = None


def require_torch():
    if torch is None:
        raise ImportError("Training requires PyTorch; install the project's training dependencies.")
    return torch


def resolve_device(device=None):
    require_torch()
    name = str(device or "auto")
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    result = torch.device(name)
    if result.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable; use training.device='cpu'.")
    return result


def build_attention_mask(segment_ids, pad_token_id=None, dtype=None, *, input_ids=None):
    """Return additive [batch, 1, query, key] causal, same-segment attention.

    Negative segment IDs identify padding. ``pad_token_id`` is used only when
    ``input_ids`` is supplied; a segment numbered zero is never a padding ID.
    A padding query may attend to its own diagonal to avoid all-masked softmax
    rows. Active queries can never attend to padding or another segment.
    """
    require_torch()
    segments = torch.as_tensor(segment_ids)
    if segments.ndim == 1:
        segments = segments.unsqueeze(0)
    if segments.ndim != 2 or segments.shape[1] == 0:
        raise ValueError("segment_ids must have shape [batch, nonempty sequence].")
    dtype = dtype or torch.float32
    if not torch.empty((), dtype=dtype).is_floating_point():
        raise TypeError("The additive attention mask must have floating-point dtype.")
    valid = segments.ge(0)
    if input_ids is not None and pad_token_id is not None:
        inputs = torch.as_tensor(input_ids, device=segments.device)
        if inputs.ndim == 1:
            inputs = inputs.unsqueeze(0)
        if inputs.shape != segments.shape:
            raise ValueError("input_ids and segment_ids must have the same shape.")
        valid = valid & inputs.ne(pad_token_id)
    length = segments.shape[1]
    causal = torch.ones((length, length), dtype=torch.bool, device=segments.device).tril()
    allowed = (
        segments.unsqueeze(2).eq(segments.unsqueeze(1))
        & valid.unsqueeze(2)
        & valid.unsqueeze(1)
        & causal.unsqueeze(0)
    )
    diagonal = torch.eye(length, dtype=torch.bool, device=segments.device).unsqueeze(0)
    allowed = allowed | ((~valid).unsqueeze(2) & diagonal)
    mask = torch.zeros(allowed.shape, dtype=dtype, device=segments.device)
    return mask.masked_fill(~allowed, torch.finfo(dtype).min).unsqueeze(1)


def shifted_loss_sum(logits, labels):
    """Sum next-token CE over active labels, returning (sum, label_count).

    ``labels[t]`` is predicted by ``logits[t-1]``. Segment-start and padding
    labels must therefore be -100. An entirely ignored batch returns a
    differentiable zero rather than NaN.
    """
    require_torch()
    if logits.ndim != 3 or labels.ndim != 2 or logits.shape[:2] != labels.shape:
        raise ValueError("Expected logits [B,L,V] and labels [B,L].")
    targets = labels[:, 1:].contiguous()
    count = int(targets.ne(-100).sum().item())
    if count == 0:
        return logits.sum() * 0.0, 0
    loss = F.cross_entropy(
        logits[:, :-1, :].contiguous().float().view(-1, logits.shape[-1]),
        targets.view(-1), ignore_index=-100, reduction="sum",
    )
    return loss, count


class _TinyAttention(nn.Module if nn is not None else object):
    def __init__(self, width, heads, dropout):
        require_torch()
        super().__init__()
        self.heads = heads
        self.head_width = width // heads
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.out = nn.Linear(width, width, bias=False)
        self.dropout = float(dropout)

    def forward(self, x, mask):
        batch, length, width = x.shape
        qkv = self.qkv(x).view(batch, length, 3, self.heads, self.head_width)
        query, key, value = qkv.unbind(dim=2)
        query, key, value = (v.transpose(1, 2) for v in (query, key, value))
        attended = F.scaled_dot_product_attention(
            query, key, value, attn_mask=mask.to(query.dtype),
            dropout_p=self.dropout if self.training else 0.0,
        )
        return self.out(attended.transpose(1, 2).contiguous().view(batch, length, width))


class _TinyBlock(nn.Module if nn is not None else object):
    def __init__(self, width, heads, dropout):
        require_torch()
        super().__init__()
        self.attn_norm = nn.LayerNorm(width)
        self.attn = _TinyAttention(width, heads, dropout)
        self.mlp_norm = nn.LayerNorm(width)
        self.mlp = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask):
        x = x + self.dropout(self.attn(self.attn_norm(x), mask))
        return x + self.dropout(self.mlp(self.mlp_norm(x)))


class TinyCausalLM(nn.Module if nn is not None else object):
    """Small pre-norm decoder with explicit packed-segment isolation."""
    def __init__(self, *, vocab_size=259, context_length=1024, hidden_size=64,
                 num_hidden_layers=2, num_attention_heads=4, dropout=0.0, pad_token_id=0):
        require_torch()
        super().__init__()
        if hidden_size <= 0 or num_attention_heads <= 0 or hidden_size % num_attention_heads:
            raise ValueError("hidden_size must be a positive multiple of num_attention_heads.")
        if context_length < 2 or num_hidden_layers < 1:
            raise ValueError("The tiny model needs context_length >= 2 and at least one layer.")
        self.config = SimpleNamespace(
            model_type="context_integrity_tiny", vocab_size=int(vocab_size),
            max_position_embeddings=int(context_length), hidden_size=int(hidden_size),
            num_hidden_layers=int(num_hidden_layers), num_attention_heads=int(num_attention_heads),
            dropout=float(dropout), pad_token_id=int(pad_token_id), use_cache=False,
        )
        self.token_embeddings = nn.Embedding(vocab_size, hidden_size, padding_idx=pad_token_id)
        self.position_embeddings = nn.Embedding(context_length, hidden_size)
        self.blocks = nn.ModuleList(
            [_TinyBlock(hidden_size, num_attention_heads, dropout) for _ in range(num_hidden_layers)]
        )
        self.final_norm = nn.LayerNorm(hidden_size)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
        self.lm_head.weight = self.token_embeddings.weight
        self.apply(self._initialize)
        with torch.no_grad():
            self.token_embeddings.weight[pad_token_id].zero_()
        self._ci_context_length = int(context_length)

    @staticmethod
    def _initialize(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if getattr(module, "bias", None) is not None:
                nn.init.zeros_(module.bias)

    @property
    def device(self):
        return next(self.parameters()).device

    def forward(self, input_ids, attention_mask=None, position_ids=None, **kwargs):
        if kwargs.get("labels") is not None:
            raise ValueError("Compute shifted_loss_sum explicitly; do not pass labels to the model.")
        if input_ids.ndim != 2 or input_ids.shape[1] > self._ci_context_length:
            raise ValueError("Input exceeds the configured context length or has the wrong shape.")
        if position_ids is None:
            position_ids = torch.arange(input_ids.shape[1], device=input_ids.device).unsqueeze(0)
        if attention_mask is None:
            attention_mask = build_attention_mask(torch.zeros_like(input_ids), dtype=self.token_embeddings.weight.dtype)
        if attention_mask.ndim != 4:
            raise ValueError("TinyCausalLM requires an additive four-dimensional attention mask.")
        x = self.token_embeddings(input_ids) + self.position_embeddings(position_ids)
        for block in self.blocks:
            x = block(x, attention_mask)
        return SimpleNamespace(logits=self.lm_head(self.final_norm(x)))


def model_forward(model, input_ids, segment_ids, position_ids):
    dtype = next(model.parameters()).dtype
    attention = build_attention_mask(segment_ids, dtype=dtype)
    return model(input_ids=input_ids, attention_mask=attention,
                 position_ids=position_ids, use_cache=False).logits


def build_model(config, tokenizer, device=None, *, for_training=True,
                apply_lora=True, resolved_revision=None):
    """Build an offline tiny model or pinned HF model; return model and metadata."""
    require_torch()
    model_config = config.get("model", {})
    backend = model_config.get("backend", "tiny")
    device = resolve_device(device or config.get("training", {}).get("device", "auto"))
    context_length = int(model_config.get("context_length", 1024))
    if backend == "tiny":
        model = TinyCausalLM(
            vocab_size=len(tokenizer), context_length=context_length,
            hidden_size=int(model_config.get("hidden_size", 64)),
            num_hidden_layers=int(model_config.get("num_hidden_layers", 2)),
            num_attention_heads=int(model_config.get("num_attention_heads", 4)),
            dropout=float(model_config.get("dropout", 0.0)),
            pad_token_id=int(tokenizer.pad_token_id),
        )
        info = {"backend": "tiny", "name": "offline-tiny-transformer", "adapter": False,
                "architecture": dict(vars(model.config)), "resolved_revision": None}
    elif backend == "hf":
        from transformers import AutoModelForCausalLM
        name = model_config.get("name", "HuggingFaceTB/SmolLM2-360M")
        revision = resolved_revision or model_config.get("revision", "main")
        precision = config.get("training", {}).get("precision", "fp32")
        dtype = torch.float32
        if device.type == "cuda":
            if precision in ("bf16", "bfloat16"):
                dtype = torch.bfloat16
            elif precision in ("fp16", "float16"):
                dtype = torch.float16
        model = AutoModelForCausalLM.from_pretrained(
            name, revision=revision, trust_remote_code=False,
            attn_implementation="eager", torch_dtype=dtype,
        )
        if context_length > int(model.config.max_position_embeddings):
            raise ValueError("Configured context exceeds the pretrained model's supported context.")
        if len(tokenizer) != model.get_input_embeddings().num_embeddings:
            model.resize_token_embeddings(len(tokenizer))
        model.config.use_cache = False
        if getattr(model.config, "_attn_implementation", "eager") != "eager":
            raise RuntimeError("Explicit segment isolation requires the eager HF attention implementation.")
        commit = getattr(model.config, "_commit_hash", None) or revision
        lora = model_config.get("lora", {})
        use_adapter = bool(apply_lora and lora.get("enabled", True))
        if use_adapter:
            from peft import LoraConfig, TaskType, get_peft_model
            model = get_peft_model(model, LoraConfig(
                task_type=TaskType.CAUSAL_LM, r=int(lora.get("r", 8)),
                lora_alpha=int(lora.get("alpha", 16)), lora_dropout=float(lora.get("dropout", 0.0)),
                target_modules=lora.get("target_modules", ["q_proj", "k_proj", "v_proj", "o_proj"]),
                bias="none",
            ))
        info = {"backend": "hf", "name": name, "requested_revision": revision,
                "resolved_revision": commit, "adapter": use_adapter,
                "attention_implementation": "eager"}
    else:
        raise ValueError(f"Unknown model backend: {backend!r}")
    model._ci_context_length = context_length
    model._ci_model_info = info
    model.to(device)
    model.train(bool(for_training))
    info["total_parameters"] = sum(p.numel() for p in model.parameters())
    info["trainable_parameters"] = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return model, info


def checkpoint_model_state(model, model_info):
    if model_info.get("adapter"):
        from peft import get_peft_model_state_dict
        return get_peft_model_state_dict(model)
    return model.state_dict()


def restore_model_state(model, state, model_info):
    if model_info.get("adapter"):
        from peft import set_peft_model_state_dict
        result = set_peft_model_state_dict(model, state)
        if result.unexpected_keys:
            raise ValueError(f"Unexpected adapter checkpoint keys: {result.unexpected_keys[:5]}")
    else:
        model.load_state_dict(state, strict=True)


def save_model_bundle(model, tokenizer, directory, config, model_info):
    """Write a complete final model directory, replacing only this run's bundle."""
    directory = Path(directory)
    directory.parent.mkdir(parents=True, exist_ok=True)
    recovery = directory.with_name(directory.name + ".previous")
    if recovery.exists():
        if directory.exists():
            shutil.rmtree(recovery)  # A completed replacement was interrupted before cleanup.
        else:
            os.replace(recovery, directory)
    temp = Path(tempfile.mkdtemp(prefix=".model-", dir=directory.parent))
    backup = None
    try:
        if model_info["backend"] == "tiny":
            torch.save(model.state_dict(), temp / "pytorch_model.bin")
        else:
            model.save_pretrained(temp, safe_serialization=True)
        tokenizer.save_pretrained(temp / "tokenizer")
        (temp / "model_metadata.json").write_text(json.dumps({
            "schema_version": 1, "config": config, "model_info": model_info,
        }, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        if directory.exists():
            backup = directory.with_name(directory.name + ".previous")
            if backup.exists():
                raise FileExistsError(f"Unresolved previous model bundle: {backup}")
            os.replace(directory, backup)
        os.replace(temp, directory)
        if backup is not None:
            shutil.rmtree(backup)
    except BaseException:
        if backup is not None and backup.exists() and not directory.exists():
            os.replace(backup, directory)
        raise
    finally:
        if temp.exists():
            shutil.rmtree(temp)
    return directory


def load_run(run_dir, device=None):
    """Load the final artifact of a completed run, never a partial checkpoint."""
    require_torch()
    run_dir = Path(run_dir)
    metadata = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
    if metadata.get("status") != "completed" or not metadata.get("completed", False):
        raise ValueError(f"Run is incomplete: {run_dir}")
    model_dir = run_dir / "model"
    bundle = json.loads((model_dir / "model_metadata.json").read_text(encoding="utf-8"))
    config = bundle["config"]
    info = bundle["model_info"]
    if config.get("training", {}).get("threads") is not None:
        torch.set_num_threads(int(config["training"]["threads"]))
    from .tokenization import load_tokenizer
    tokenizer = load_tokenizer(config, prepared_dir=model_dir)
    target_device = resolve_device(device or config.get("training", {}).get("device", "auto"))
    if info["backend"] == "tiny":
        model, _ = build_model(config, tokenizer, target_device, for_training=False)
        model.load_state_dict(torch.load(model_dir / "pytorch_model.bin", map_location="cpu", weights_only=True))
    elif info.get("adapter"):
        from peft import PeftModel
        base, _ = build_model(config, tokenizer, target_device, for_training=False,
                              apply_lora=False, resolved_revision=info["resolved_revision"])
        model = PeftModel.from_pretrained(base, model_dir, is_trainable=False)
    else:
        from transformers import AutoModelForCausalLM
        model = AutoModelForCausalLM.from_pretrained(
            model_dir, trust_remote_code=False, attn_implementation="eager", torch_dtype=torch.float32,
        ).to(target_device)
    model._ci_context_length = int(config["model"]["context_length"])
    model._ci_model_info = info
    model.eval()
    metadata["model_info"] = info
    metadata["generation_prompt_special_tokens"] = int(getattr(tokenizer, "bos_token_id", None) is not None)
    return model, tokenizer, metadata


def load_base_model(config, tokenizer, device=None):
    """Unadapted reference; tiny BASE uses the configured initialization seed."""
    require_torch()
    torch.manual_seed(int(config.get("training", {}).get("seed", 0)))
    model, _ = build_model(config, tokenizer, device, for_training=False, apply_lora=False)
    return model


def generate_completion(model, tokenizer, prompt, max_new_tokens, device=None):
    """Greedy generation with no truncation and an explicit full-context budget."""
    require_torch()
    if not isinstance(prompt, str):
        raise TypeError("prompt must be a string.")
    max_new_tokens = int(max_new_tokens)
    if max_new_tokens <= 0:
        raise ValueError("max_new_tokens must be positive.")
    prompt_ids = list(tokenizer.encode(prompt, add_special_tokens=False))
    bos = getattr(tokenizer, "bos_token_id", None)
    if bos is not None:
        prompt_ids.insert(0, int(bos))
    if not prompt_ids:
        raise ValueError("Generation needs a nonempty prompt or a BOS token.")
    context_limit = int(getattr(model, "_ci_context_length", model.config.max_position_embeddings))
    if len(prompt_ids) + max_new_tokens > context_limit:
        raise ValueError(
            f"Prompt ({len(prompt_ids)} tokens) plus reserved completion ({max_new_tokens}) "
            f"exceeds context length {context_limit}; prompt truncation is forbidden."
        )
    actual_device = next(model.parameters()).device
    target_device = resolve_device(device) if device is not None else actual_device
    if target_device != actual_device:
        raise ValueError(f"Model is on {actual_device}, but generation requested {target_device}.")
    sequence = torch.tensor([prompt_ids], dtype=torch.long, device=actual_device)
    generated = []
    eos = getattr(tokenizer, "eos_token_id", None)
    was_training = model.training
    model.eval()
    if actual_device.type == "cuda":
        torch.cuda.synchronize(actual_device)
    start = time.perf_counter()
    try:
        with torch.inference_mode():
            for _ in range(max_new_tokens):
                segments = torch.zeros_like(sequence)
                positions = torch.arange(sequence.shape[1], device=actual_device).unsqueeze(0)
                logits = model_forward(model, sequence, segments, positions)
                next_id = int(logits[0, -1].argmax().item())
                generated.append(next_id)
                if eos is not None and next_id == eos:
                    break
                sequence = torch.cat((sequence, sequence.new_tensor([[next_id]])), dim=1)
        if actual_device.type == "cuda":
            torch.cuda.synchronize(actual_device)
        latency = time.perf_counter() - start
    finally:
        model.train(was_training)
    return {"text": tokenizer.decode(generated, skip_special_tokens=True),
            "generation_tokens": len(generated), "prompt_tokens": len(prompt_ids),
            "latency_s": latency, "context_limit": context_limit}


def predict_text(model, tokenizer, prompt, max_new_tokens, device=None):
    return generate_completion(model, tokenizer, prompt, max_new_tokens, device)["text"]
