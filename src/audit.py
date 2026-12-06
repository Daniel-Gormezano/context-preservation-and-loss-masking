"""Independent preparation gates: coverage, visibility, labels, pairing and splits."""
from __future__ import annotations

import collections
from pathlib import Path

from .generate import validate_example
from .schema import CONDITIONS, SCHEMA_VERSION, SPLITS, file_digest, read_json, read_jsonl, resolve_path, write_json
from .tokenization import load_tokenizer


def audit_prepared(prepared_dir, raise_on_error=False):
    from .prepare import tokenize_example
    root = Path(prepared_dir)
    manifest = read_json(root / "manifest.json")
    checks, errors = {}, []

    def check(name, success, detail=""):
        checks[name] = {"passed": bool(success), "detail": detail}
        if not success:
            errors.append(name + (": " + detail if detail else ""))

    tokenizer = load_tokenizer(manifest["config"], root)
    raw = {split: read_jsonl(resolve_path(root, manifest["paths"]["raw_dir"]) / f"{split}.jsonl") for split in SPLITS}
    fingerprints = [e["fingerprint"] for split in SPLITS for e in raw[split]]
    check("semantic_split_disjointness", len(fingerprints) == len(set(fingerprints)))
    train_templates = {e["template_id"] for e in raw["train"]}
    for split in ("test_ood_template", "test_ood_length"):
        check(f"{split}_templates_held_out", not train_templates.intersection(e["template_id"] for e in raw[split]))
    validation_errors = []
    for examples in raw.values():
        for example in examples:
            try:
                validate_example(example)
            except ValueError as exc:
                validation_errors.append(f"{example['id']}: {exc}")
    check("exact_math_and_annotations", not validation_errors, "; ".join(validation_errors[:5]))
    tokenized = {example["id"]: tokenize_example(example, tokenizer) for example in raw["train"]}
    expected = collections.Counter(f"{example_id}:{i}" for example_id, record in tokenized.items() for i in range(len(record["ids"])))
    datasets = {c: read_jsonl(resolve_path(root, manifest["paths"]["conditions"][c])) for c in CONDITIONS}
    L = manifest["context_length"]
    for condition, rows in datasets.items():
        check(f"{condition}_file_hash", file_digest(resolve_path(root, manifest["paths"]["conditions"][condition])) == manifest["condition_hashes"][condition])
        observed = collections.Counter(source for row in rows for source in row["source_ids"] if source)
        check(f"{condition}_complete_source_coverage", observed == expected,
              f"expected={sum(expected.values())}, observed={sum(observed.values())}; no duplication or dropped tails")
        shape_ok = all(all(len(row[k]) == L for k in ("input_ids", "labels", "source_ids", "segment_ids", "position_ids")) for row in rows)
        check(f"{condition}_row_shapes", shape_ok)
        value_errors, attention_errors, visibility_errors = [], [], []
        for row in rows:
            if not shape_ok:
                break
            segment_sources = collections.defaultdict(list)
            for i, (source, segment, label, token, position) in enumerate(zip(row["source_ids"], row["segment_ids"], row["labels"], row["input_ids"], row["position_ids"])):
                if segment < 0:
                    if label != -100 or source or position != 0:
                        value_errors.append("Padding has a label/source/position")
                    continue
                if i == 0 or row["segment_ids"][i - 1] != segment:
                    if position != 0 or label != -100:
                        attention_errors.append("A new segment lacks a reset position or ignored first label")
                elif position != row["position_ids"][i - 1] + 1:
                    attention_errors.append("Non-consecutive within-segment positions")
                if source:
                    example_id, index_text = source.rsplit(":", 1)
                    index = int(index_text)
                    record = tokenized[example_id]
                    if token != record["ids"][index]:
                        value_errors.append("Source token was altered")
                    if label not in (-100, token):
                        value_errors.append("Label is neither its source token nor ignored")
                    if record["labels"][index] == -100 and label != -100:
                        value_errors.append("Prompt token unexpectedly supervised")
                    segment_sources[segment].append((example_id, index, i))
                elif token != tokenizer.bos_token_id or label != -100:
                    value_errors.append("Unexpected non-source nonpadding token")
            for entries in segment_sources.values():
                ids = {entry[0] for entry in entries}
                indices = [entry[1] for entry in entries]
                if len(ids) != 1 or indices != list(range(indices[0], indices[0] + len(indices))):
                    attention_errors.append("A segment mixes original examples or noncontiguous fragments")
            for target in row["target_meta"]:
                example_id = target["example_id"]
                record = tokenized[example_id]
                positions = target["token_positions"]
                first = positions[0]
                segment = row["segment_ids"][first]
                visible = {source for i, source in enumerate(row["source_ids"][:first]) if source and row["segment_ids"][i] == segment}
                span = record["spans_by_id"][target["span_id"]]
                sets = span.get("alternatives") or [span.get("requires", [])]
                supported = any(all(all(f"{example_id}:{token}" in visible for token in record["span_tokens"][parent]) for parent in parents) for parents in sets)
                if supported != target["supported"]:
                    visibility_errors.append(f"Wrong visibility at {example_id}:{target['span_id']}")
                if any(row["segment_ids"][p] != segment for p in positions):
                    visibility_errors.append("A target group crosses segments")
                if any(row["labels"][p] == -100 for p in positions) != (target["masked_by"] != "none"):
                    value_errors.append("Mask metadata disagrees with labels")
        check(f"{condition}_token_label_integrity", not value_errors, "; ".join(value_errors[:4]))
        check(f"{condition}_attention_isolation", not attention_errors, "; ".join(attention_errors[:4]))
        check(f"{condition}_dependency_visibility", not visibility_errors, "; ".join(visibility_errors[:4]))
    base = datasets["A"]
    for condition in ("D", "E"):
        same = len(base) == len(datasets[condition]) and all(
            all(a[k] == b[k] for k in ("input_ids", "source_ids", "segment_ids", "position_ids"))
            for a, b in zip(base, datasets[condition]))
        check(f"{condition}_inputs_equal_A", same)
    def masked_by_stratum(rows):
        counter = collections.Counter()
        for row in rows:
            for target in row["target_meta"]:
                if target["masked_by"] != "none":
                    key = (target["family"], target["difficulty"], target["target_type"], len(target["token_positions"]))
                    counter[key] += len(target["token_positions"])
        return counter
    check("D_E_exact_matched_mask_strata", masked_by_stratum(datasets["D"]) == masked_by_stratum(datasets["E"]))
    numeric = [target for row in datasets["E"] for target in row["target_meta"]]
    check("E_masks_exactly_unsupported_targets", all((target["masked_by"] == "dependency") == (not target["supported"]) for target in numeric))
    check("C_has_no_broken_dependencies", all(target["supported"] for row in datasets["C"] for target in row["target_meta"]))
    check("A_contains_experimental_signal", any(not target["supported"] for row in datasets["A"] for target in row["target_meta"]), "At least one annotated dependency must cross a boundary")
    check("matched_optimizer_update_capacity", 0 < manifest["optimizer_updates_per_epoch"] <= min(len(rows) for rows in datasets.values()))
    # Unchanged input labels are an especially important guarantee of loss-only treatments.
    for condition in ("D", "E"):
        only_drops = all(all(new == old or (old != -100 and new == -100) for old, new in zip(a["labels"], b["labels"])) for a, b in zip(base, datasets[condition]))
        check(f"{condition}_only_removes_supervision", only_drops)
    result = {"schema_version": SCHEMA_VERSION, "passed": not errors, "checks": checks,
              "errors": errors, "counts": {c: manifest["conditions"][c] for c in CONDITIONS},
              "dataset_fingerprint": manifest["dataset_fingerprint"], "mode": manifest["mode"]}
    write_json(root / "audit.json", result)
    if errors and raise_on_error:
        raise ValueError("Preparation audit failed: " + "; ".join(errors))
    return result
