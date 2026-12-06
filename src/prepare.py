"""Build five exposure-matched conditions with explicit observable dependencies."""
from __future__ import annotations

import bisect
import collections
import copy
import math
import random
from pathlib import Path

from .generate import generate_dataset, validate_example
from .schema import CONDITIONS, SCHEMA_VERSION, SPLITS, digest, file_digest, read_jsonl, write_json, write_jsonl
from .tokenization import load_tokenizer, resolve_model_revision


def tokenize_example(example, tokenizer):
    encoded = tokenizer(example["text"], return_offsets_mapping=True, add_special_tokens=False)
    ids = list(encoded["input_ids"])
    offsets = [tuple(pair) for pair in encoded["offset_mapping"]]
    labels = [token if end > example["prompt_end"] else -100 for token, (start, end) in zip(ids, offsets)]
    text_token_count = len(ids)
    ids.append(int(tokenizer.eos_token_id))
    offsets.append((len(example["text"]), len(example["text"])))
    labels.append(int(tokenizer.eos_token_id))
    span_tokens = {}
    target_by_token = {}
    spans_by_id = {span["id"]: span for span in example["spans"]}
    for span in example["spans"]:
        positions = [i for i, (start, end) in enumerate(offsets[:text_token_count])
                     if start < span["end"] and end > span["start"]]
        if not positions:
            raise ValueError(f"Tokenizer lost annotation {example['id']}:{span['id']}")
        span_tokens[span["id"]] = positions
        if span["kind"] == "target":
            for i in positions:
                if i in target_by_token:
                    raise ValueError("One token overlaps multiple numeric targets; revise the template")
                target_by_token[i] = span["id"]
    starts = [pair[0] for pair in offsets[:text_token_count]]
    paragraphs = sorted({bisect.bisect_left(starts, end) for _, end in example["paragraphs"]} | {len(ids)})
    return {
        "example": example, "ids": ids, "labels": labels, "offsets": offsets,
        "span_tokens": span_tokens, "spans_by_id": spans_by_id,
        "target_by_token": target_by_token, "paragraph_ends": paragraphs,
        "text_token_count": text_token_count,
    }


def dependency_status(tokenized, span_id, fragment_start, target_start):
    """Use only complete supporting spans in this fragment's actual causal prefix."""
    span = tokenized["spans_by_id"][span_id]
    options = span.get("alternatives") or [span.get("requires", [])]
    misses = []
    for parents in options:
        missing = []
        for parent in parents:
            positions = tokenized["span_tokens"][parent]
            if min(positions) < fragment_start or max(positions) >= target_start:
                missing.append(parent)
        if not missing:
            return True, []
        misses.append(missing)
    return False, min(misses, key=len)


def _make_chunk(source, chunk_id, tokenized_by_id, tokenizer):
    """A physical chunk can contain multiple isolated original-example fragments."""
    ids, labels, sources, segments, positions = [int(tokenizer.bos_token_id)], [-100], [""], [0], [0]
    groups = collections.OrderedDict()
    segment = 0
    segment_position = 1
    previous_example = None
    fragment_start = 0
    for example_id, index in source:
        record = tokenized_by_id[example_id]
        if example_id != previous_example:
            fragment_start = index
            if previous_example is not None:
                segment += 1
                segment_position = 0
            previous_example = example_id
        pos = len(ids)
        ids.append(record["ids"][index])
        labels.append(record["labels"][index] if segment_position > 0 else -100)
        sources.append(f"{example_id}:{index}")
        segments.append(segment)
        positions.append(segment_position)
        segment_position += 1
        target_id = record["target_by_token"].get(index)
        if target_id is not None and labels[-1] != -100:
            key = (example_id, target_id, segment)
            if key not in groups:
                supported, missing = dependency_status(record, target_id, fragment_start, index)
                target = record["spans_by_id"][target_id]
                groups[key] = {
                    "example_id": example_id, "span_id": target_id,
                    "token_positions": [], "source_token_indices": [],
                    "target_type": target.get("target_type", "result"),
                    "supported": supported, "missing_dependencies": missing,
                    "family": record["example"]["family"], "difficulty": record["example"]["difficulty"],
                    "masked_by": "none", "segment_id": segment,
                }
            groups[key]["token_positions"].append(pos)
            groups[key]["source_token_indices"].append(index)
    return {"chunk_id": chunk_id, "input_ids": ids, "labels": labels,
            "source_ids": sources, "segment_ids": segments, "position_ids": positions,
            "target_meta": list(groups.values())}


def split_training(records, policy, context_length, tokenizer):
    capacity = context_length - 1  # One BOS per physical chunk.
    by_id = {r["example"]["id"]: r for r in records}
    tutorials = collections.OrderedDict()
    for record in records:
        tutorials.setdefault(record["example"]["tutorial_id"], []).append(record)
    chunks = []
    for tutorial_id, examples in tutorials.items():
        if policy == "example":
            for record in examples:
                if len(record["ids"]) > capacity:
                    raise ValueError(f"Example {record['example']['id']} exceeds the complete-example budget")
                source = [(record["example"]["id"], i) for i in range(len(record["ids"]))]
                chunks.append(_make_chunk(source, f"{tutorial_id}_example_{len(chunks)}", by_id, tokenizer))
            continue
        stream, boundaries = [], []
        for record in examples:
            offset = len(stream)
            stream.extend((record["example"]["id"], i) for i in range(len(record["ids"])))
            boundaries.extend(offset + b for b in record["paragraph_ends"])
        cursor = 0
        while cursor < len(stream):
            end = min(cursor + capacity, len(stream))
            if policy == "paragraph" and end < len(stream):
                j = bisect.bisect_right(boundaries, end) - 1
                if j >= 0 and boundaries[j] > cursor:
                    end = boundaries[j]
            if end <= cursor:
                raise AssertionError("Non-progressing chunk split")
            chunks.append(_make_chunk(stream[cursor:end], f"{tutorial_id}_chunk_{len(chunks)}", by_id, tokenizer))
            cursor = end
    return chunks


def pack_chunks(chunks, context_length, pad_token_id):
    """Deterministic best-fit decreasing without rejoining independent fragments."""
    bins, remaining = [], []
    for chunk in sorted(chunks, key=lambda c: (-len(c["input_ids"]), c["chunk_id"])):
        size = len(chunk["input_ids"])
        if size > context_length:
            raise ValueError("Oversized chunk cannot be packed")
        choices = [i for i, free in enumerate(remaining) if free >= size]
        index = min(choices, key=lambda i: (remaining[i] - size, i)) if choices else len(bins)
        if index == len(bins):
            bins.append([])
            remaining.append(context_length)
        bins[index].append(chunk)
        remaining[index] -= size
    rows = []
    for i, items in enumerate(bins):
        row = {"row_id": f"packed_{i:06d}", "input_ids": [], "labels": [], "segment_ids": [],
               "position_ids": [], "source_ids": [], "target_meta": [], "chunk_ids": []}
        next_segment = 0
        for chunk in items:
            offset = len(row["input_ids"])
            row["input_ids"].extend(chunk["input_ids"])
            row["labels"].extend(chunk["labels"])
            row["source_ids"].extend(chunk["source_ids"])
            row["position_ids"].extend(chunk["position_ids"])
            row["segment_ids"].extend(s + next_segment for s in chunk["segment_ids"])
            for original in chunk["target_meta"]:
                target = copy.deepcopy(original)
                target["token_positions"] = [p + offset for p in target["token_positions"]]
                target["segment_id"] += next_segment
                row["target_meta"].append(target)
            next_segment += max(chunk["segment_ids"]) + 1
            row["chunk_ids"].append(chunk["chunk_id"])
        row["nonpad_tokens"] = len(row["input_ids"])
        padding = context_length - row["nonpad_tokens"]
        for key, fill in (("input_ids", int(pad_token_id)), ("labels", -100), ("segment_ids", -1), ("position_ids", 0), ("source_ids", "")):
            row[key].extend([fill] * padding)
        rows.append(row)
    return rows


def _stratum(target):
    return (target["family"], target["difficulty"], target["target_type"], len(target["token_positions"]))


def loss_conditions(base_rows, random_seed):
    random_rows, dependency_rows = copy.deepcopy(base_rows), copy.deepcopy(base_rows)
    candidates, required = collections.defaultdict(list), collections.Counter()
    for r, row in enumerate(base_rows):
        for t, target in enumerate(row["target_meta"]):
            key = _stratum(target)
            candidates[key].append((r, t))
            if not target["supported"]:
                required[key] += 1
                dependency_rows[r]["target_meta"][t]["masked_by"] = "dependency"
                for position in target["token_positions"]:
                    dependency_rows[r]["labels"][position] = -100
    rng = random.Random(random_seed)
    selections = []
    for key in sorted(candidates):
        count = required[key]
        for r, t in rng.sample(candidates[key], count):
            target = random_rows[r]["target_meta"][t]
            target["masked_by"] = "random"
            for position in target["token_positions"]:
                random_rows[r]["labels"][position] = -100
        selections.append({"stratum": list(key), "candidate_spans": len(candidates[key]), "masked_spans": count,
                           "masked_tokens": count * key[-1]})
    return random_rows, dependency_rows, selections


def condition_statistics(rows):
    counts = collections.Counter()
    subgroup = collections.defaultdict(collections.Counter)
    examples_by_segments = collections.defaultdict(set)
    for row in rows:
        counts["rows"] += 1
        counts["processed_tokens"] += len(row["input_ids"])
        counts["nonpad_tokens"] += row["nonpad_tokens"]
        counts["source_tokens"] += sum(bool(s) for s in row["source_ids"])
        counts["supervised_tokens"] += sum(v != -100 for v in row["labels"])
        counts["bos_tokens"] += sum(not s and seg >= 0 for s, seg in zip(row["source_ids"], row["segment_ids"]))
        for source, segment in zip(row["source_ids"], row["segment_ids"]):
            if source:
                example_id = source.rsplit(":", 1)[0]
                examples_by_segments[example_id].add((row["row_id"], segment))
        for target in row["target_meta"]:
            counts["numeric_target_spans"] += 1
            counts["numeric_target_tokens"] += len(target["token_positions"])
            counts["unsupported_spans"] += int(not target["supported"])
            counts["unsupported_target_tokens"] += len(target["token_positions"]) * int(not target["supported"])
            counts["masked_spans"] += int(target["masked_by"] != "none")
            counts["masked_target_tokens"] += len(target["token_positions"]) * int(target["masked_by"] != "none")
            key = f"{target['family']}|difficulty={target['difficulty']}"
            subgroup[key]["spans"] += 1
            subgroup[key]["unsupported"] += int(not target["supported"])
            subgroup[key]["masked"] += int(target["masked_by"] != "none")
    counts["examples"] = len(examples_by_segments)
    counts["fragmented_examples"] = sum(len(v) > 1 for v in examples_by_segments.values())
    result = dict(counts)
    result["padding_tokens"] = result["processed_tokens"] - result["nonpad_tokens"]
    result["padding_fraction"] = result["padding_tokens"] / max(result["processed_tokens"], 1)
    result["unsupported_fraction"] = result.get("unsupported_spans", 0) / max(result.get("numeric_target_spans", 0), 1)
    result["subgroups"] = {key: dict(value) for key, value in sorted(subgroup.items())}
    return result


def prepare_dataset(config, out_dir, *, force=False):
    out_dir = Path(out_dir)
    if (out_dir / "manifest.json").exists() and not force:
        raise FileExistsError(f"Prepared data already exist at {out_dir}; use --force only to regenerate")
    out_dir.mkdir(parents=True, exist_ok=True)
    resolved = resolve_model_revision(config)
    data_manifest = generate_dataset(resolved, out_dir / "raw")
    tokenizer = load_tokenizer(resolved)
    tokenizer.save_pretrained(out_dir / "tokenizer")
    length = int(resolved["model"]["context_length"])
    train = read_jsonl(out_dir / "raw" / "train.jsonl")
    records = [tokenize_example(example, tokenizer) for example in train]
    lengths = {}
    for split in SPLITS:
        items = records if split == "train" else [tokenize_example(e, tokenizer) for e in read_jsonl(out_dir / "raw" / f"{split}.jsonl")]
        sizes = [len(record["ids"]) + 1 for record in items]
        if sizes and max(sizes) > length:
            offending = next(record["example"]["id"] for record in items if len(record["ids"]) + 1 > length)
            raise ValueError(f"Complete example {offending} needs {max(sizes)} tokens including BOS/EOS, budget {length}")
        lengths[split] = {"min": min(sizes, default=0), "max": max(sizes, default=0), "mean": sum(sizes) / max(len(sizes), 1)}
    prepared = {}
    for condition, policy in (("A", "fixed"), ("B", "paragraph"), ("C", "example")):
        chunks = split_training(records, policy, length, tokenizer)
        prepared[condition] = pack_chunks(chunks, length, tokenizer.pad_token_id)
    prepared["D"], prepared["E"], match = loss_conditions(prepared["A"], int(resolved["data"]["seed"]) + 913)
    statistics = {}
    paths, hashes = {}, {}
    for condition in CONDITIONS:
        file = out_dir / "conditions" / f"{condition}.jsonl"
        write_jsonl(file, prepared[condition])
        paths[condition] = f"conditions/{condition}.jsonl"
        hashes[condition] = file_digest(file)
        statistics[condition] = condition_statistics(prepared[condition])
    nominal_rows_per_update = int(resolved["training"]["batch_size"]) * int(resolved["training"]["gradient_accumulation_steps"])
    updates = math.ceil(max(len(v) for v in prepared.values()) / nominal_rows_per_update)
    updates = min(updates, min(len(v) for v in prepared.values()))
    manifest = {
        "schema_version": SCHEMA_VERSION, "config": resolved, "config_hash": digest(resolved),
        "requested_config_hash": digest(config), "mode": resolved["experiment"]["mode"],
        "dataset_fingerprint": data_manifest["fingerprint"], "context_length": length,
        "tokenizer": {"name": getattr(tokenizer, "name_or_path", "byte"), "vocab_size": len(tokenizer),
                      "pad_token_id": tokenizer.pad_token_id, "bos_token_id": tokenizer.bos_token_id,
                      "eos_token_id": tokenizer.eos_token_id, "revision": resolved["model"].get("revision", "builtin")},
        "paths": {"raw_dir": "raw", "conditions": paths, "tokenizer": "tokenizer"},
        "condition_hashes": hashes, "conditions": statistics, "example_lengths": lengths,
        "optimizer_updates_per_epoch": updates, "random_mask_seed": int(resolved["data"]["seed"]) + 913,
        "random_mask_matching": match,
        "attention_policy": "causal; isolated original examples and independently split fragments",
        "source_exposure_unit": "one pass over every tokenized training example including its EOS",
        "mask_policy": "numeric target spans; whole-span matching by family, difficulty, target type and token length",
    }
    write_json(out_dir / "manifest.json", manifest)
    from .audit import audit_prepared
    audit_prepared(out_dir, raise_on_error=True)
    return manifest
