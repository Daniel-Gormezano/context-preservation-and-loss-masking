"""Generate exact, annotated worked mathematics without an LLM or external data."""
from __future__ import annotations

import random
from fractions import Fraction
from pathlib import Path

from .schema import SCHEMA_VERSION, SPLITS, digest, write_json, write_jsonl

INSTRUCTION = (
    "Use the rules below. Show numbered steps with named values. "
    "Use simplified fractions or integers. End with Answer: value.\n\n"
)
CHAIN_TRAIN = (
    ("rule", "double"), ("rule", "add"), ("double", "rule"),
    ("add", "rule"), ("rule", "double", "add"), ("double", "rule", "add"),
)
CHAIN_OOD = (("rule", "add", "double"), ("add", "rule", "double"), ("double", "add", "rule"))
CHAIN_LONG = (("rule", "double", "add", "rule"), ("double", "rule", "add", "double", "rule"))


def exact(value) -> str:
    value = Fraction(value)
    return str(value.numerator) if value.denominator == 1 else f"{value.numerator}/{value.denominator}"


class AnnotatedText:
    def __init__(self):
        self.text = ""
        self.spans = []

    def add(self, text: str, span_id=None, kind="scaffold", **metadata):
        start = len(self.text)
        self.text += text
        if span_id is not None:
            self.spans.append({"id": span_id, "start": start, "end": len(self.text), "kind": kind, **metadata})
        return start, len(self.text)

    def bind_result(self, step: int, name: str, value, requires: list[str], operation: str, input_values: list[str], alternatives=None):
        self.add(f"Step {step}: ")
        bind_start = len(self.text)
        self.add(f"{name} = ")
        self.add(exact(value), f"target:{name}", "target", value=exact(value), requires=requires,
                 alternatives=alternatives or [requires], target_type="result")
        bind_end = len(self.text)
        self.spans.append({"id": f"value:{name}", "start": bind_start, "end": bind_end, "kind": "intermediate", "value": exact(value)})
        self.add(".\n\n")
        return {"name": name, "value": exact(value), "operation": operation, "input_values": input_values, "dependencies": requires}

    def final(self, value, support: str):
        self.add("Answer: ")
        self.add(exact(value), "target:answer", "target", value=exact(value), requires=[support], target_type="answer")
        self.add(".\n")


def _finish(builder, prompt_end, family, template_id, semantic, steps):
    text = builder.text
    paragraphs = []
    start = 0
    while True:
        stop = text.find("\n\n", start)
        if stop == -1:
            if start < len(text):
                paragraphs.append([start, len(text)])
            break
        stop += 2
        paragraphs.append([start, stop])
        start = stop
    return {
        "family": family, "template_id": template_id, "difficulty": len(steps),
        "text": text, "prompt": text[:prompt_end], "completion": text[prompt_end:],
        "answer": steps[-1]["value"], "steps": steps, "spans": builder.spans,
        "paragraphs": paragraphs, "prompt_end": prompt_end, "semantic": semantic,
        "fingerprint": digest(semantic),
    }


def _chain(rng, split):
    choices = CHAIN_OOD if split == "test_ood_template" else CHAIN_LONG if split == "test_ood_length" else CHAIN_TRAIN
    operations = rng.choice(choices)
    a, b, x, c = rng.randint(2, 6), rng.randint(-5, 7), rng.randint(-15, 25), rng.randint(1, 9)
    alias = rng.choice(("f", "g", "h", "r"))
    builder = AnnotatedText()
    builder.add(INSTRUCTION)
    builder.add(f"Rule: {alias}(z) = {a}*z + ({b}).", "rule", "given", value={"a": a, "b": b})
    builder.add("\n\nInput: ")
    builder.add(f"x = {x}", "input:x", "given", value=exact(x))
    builder.add(".\n\n")
    names = {"rule": f"apply {alias}", "double": "double the value", "add": f"add {c}"}
    builder.add("Task: " + ", then ".join(names[op] for op in operations) + ".\n\nSolution:\n")
    prompt_end = len(builder.text)
    value, previous, support = Fraction(x), "x", "input:x"
    steps = []
    for index, operation in enumerate(operations, 1):
        before = value
        if operation == "rule":
            instruction = f"Apply {alias} to {previous}:\n"
            value = a * value + b
            extra = ["rule"]
        elif operation == "double":
            instruction = f"Double {previous}:\n"
            value *= 2
            extra = []
        else:
            instruction = f"Add {c} to {previous}:\n"
            value += c
            extra = []
        call = f"call:u{index}"
        builder.add(instruction, call, "scaffold")
        name = f"u{index}"
        requires = [support, call] + extra
        steps.append(builder.bind_result(index, name, value, requires, operation, [exact(before)]))
        previous, support = name, f"value:{name}"
    builder.final(value, support)
    semantic = {"family": "rule_chain", "a": a, "b": b, "x": x,
                "c": c if "add" in operations else 0, "operations": list(operations)}
    return _finish(builder, prompt_end, "rule_chain", "chain_" + "_".join(operations), semantic, steps)


def _probability(rng, split):
    red, blue = rng.randint(4, 40), rng.randint(4, 40)
    replacement = bool(rng.getrandbits(1))
    if split == "test_ood_template":
        colors = rng.choice((("red", "blue"), ("blue", "red")))
    elif split == "test_ood_length":
        colors = tuple([rng.choice(("red", "blue"))] * rng.choice((3, 4)))
    else:
        colors = tuple([rng.choice(("red", "blue"))] * 2)
    builder = AnnotatedText()
    builder.add(INSTRUCTION)
    builder.add(f"Bag: {red} red balls and {blue} blue balls.", "bag", "given", value={"red": red, "blue": blue})
    builder.add("\n\n")
    policy = "with replacement" if replacement else "without replacement"
    builder.add(f"Draws are {policy}.", "sampling", "given", value=policy)
    builder.add("\n\nTask: Find the probability of this exact color order: " + ", ".join(colors) + ".\n\nSolution:\n")
    prompt_end = len(builder.text)
    current = {"red": red, "blue": blue}
    probabilities, steps = [], []
    for i, color in enumerate(colors, 1):
        probability = Fraction(current[color], sum(current.values()))
        call = f"call:p{i}"
        builder.add(f"Conditional probability for draw {i} ({color}):\n", call, "scaffold")
        requires = ["bag", call] + (["sampling"] + [f"call:p{j}" for j in range(1, i)] if i > 1 else [])
        alternatives = [requires]
        if replacement:
            for j, earlier_color in enumerate(colors[:i - 1], 1):
                if earlier_color == color:
                    alternatives.append([f"value:p{j}", "sampling", f"call:p{j}", call])
        steps.append(builder.bind_result(i, f"p{i}", probability, requires, "conditional_probability",
                                         [str(current[color]), str(sum(current.values()))], alternatives))
        probabilities.append(probability)
        if not replacement:
            current[color] -= 1
    joint = Fraction(1)
    for probability in probabilities:
        joint *= probability
    builder.add("Multiply " + " and ".join(f"p{i}" for i in range(1, len(colors) + 1)) + ":\n", "call:joint", "scaffold")
    dependencies = [f"value:p{i}" for i in range(1, len(colors) + 1)] + ["call:joint"]
    steps.append(builder.bind_result(len(colors) + 1, "joint", joint, dependencies, "product", [exact(p) for p in probabilities]))
    builder.final(joint, "value:joint")
    semantic = {"family": "probability", "red": red, "blue": blue, "replacement": replacement, "colors": list(colors)}
    template = "prob_" + ("replace_" if replacement else "no_replace_") + "_".join(colors)
    return _finish(builder, prompt_end, "probability", template, semantic, steps)


def validate_example(example):
    """Check annotations and arithmetic independently of tokenization or models."""
    text, spans = example["text"], example["spans"]
    by_id = {span["id"]: span for span in spans}
    if len(by_id) != len(spans):
        raise ValueError("Duplicate annotation IDs")
    if example["prompt"] + example["completion"] != text:
        raise ValueError("Prompt/completion do not reconstruct the example")
    for span in spans:
        if not 0 <= span["start"] < span["end"] <= len(text):
            raise ValueError("Invalid character span")
        if span["kind"] == "target":
            if Fraction(text[span["start"]:span["end"]]) != Fraction(span["value"]):
                raise ValueError("Target text disagrees with exact answer")
            for support_set in span.get("alternatives") or [span.get("requires", [])]:
                for parent in support_set:
                    if parent not in by_id or by_id[parent]["end"] > span["start"]:
                        raise ValueError("Dependencies must be visible earlier in the unsplit example")
    if Fraction(example["answer"]) != Fraction(example["steps"][-1]["value"]):
        raise ValueError("Wrong final answer")
    semantic = example["semantic"]
    if semantic["family"] == "rule_chain":
        value = Fraction(semantic["x"])
        for operation, step in zip(semantic["operations"], example["steps"]):
            value = semantic["a"] * value + semantic["b"] if operation == "rule" else value * 2 if operation == "double" else value + semantic["c"]
            if Fraction(step["value"]) != value:
                raise ValueError("Arithmetic validation failed")
    else:
        remaining = {"red": semantic["red"], "blue": semantic["blue"]}
        joint = Fraction(1)
        for color, step in zip(semantic["colors"], example["steps"]):
            probability = Fraction(remaining[color], sum(remaining.values()))
            if probability != Fraction(step["value"]):
                raise ValueError("Probability validation failed")
            joint *= probability
            if not semantic["replacement"]:
                remaining[color] -= 1
        if joint != Fraction(example["answer"]):
            raise ValueError("Joint probability validation failed")


def generate_dataset(config: dict, out_dir: str | Path) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    seed = int(config["data"]["seed"])
    seen, split_records = set(), {}
    for split_index, split in enumerate(SPLITS):
        rng = random.Random(seed + 100_003 * split_index)
        n = int(config["data"][f"n_{split}"])
        records = []
        for i in range(n):
            factory = _chain if i % 2 == 0 else _probability
            for attempt in range(100_000):
                example = factory(rng, split)
                bucket = int(example["fingerprint"][:8], 16) % 100
                assigned = "train" if bucket < 70 else "dev" if bucket < 85 else "test_id"
                allowed = split not in ("train", "dev", "test_id") or split == assigned
                if example["fingerprint"] not in seen and allowed:
                    break
            else:
                raise ValueError("Requested dataset exhausts the unique semantic task space")
            seen.add(example["fingerprint"])
            example.update({"id": f"{split}_{i:06d}", "split": split,
                            "tutorial_id": f"{split}_tutorial_{i // int(config['data']['examples_per_tutorial']):06d}"})
            validate_example(example)
            records.append(example)
        write_jsonl(out_dir / f"{split}.jsonl", records)
        split_records[split] = records
    train_templates = {r["template_id"] for r in split_records["train"]}
    for split in ("test_ood_template", "test_ood_length"):
        if train_templates & {r["template_id"] for r in split_records[split]}:
            raise ValueError("Held-out operation templates overlap training")
    manifest = {
        "schema_version": SCHEMA_VERSION, "seed": seed, "generator": "exact-math-v1",
        "counts": {s: len(v) for s, v in split_records.items()},
        "fingerprint": digest({s: [r["fingerprint"] for r in v] for s, v in split_records.items()}),
        "split_fingerprints": {s: digest([r["fingerprint"] for r in v]) for s, v in split_records.items()},
        "train_templates": sorted(train_templates),
        "ood_templates": {s: sorted({r["template_id"] for r in split_records[s]}) for s in ("test_ood_template", "test_ood_length")},
        "license": "CC0-1.0 (project-generated synthetic data)",
        "private_data": False,
        "semantic_split_routing": "sha256 semantic fingerprint modulo 100: train 0-69, dev 70-84, test_id 85-99; OOD operation templates disjoint",
    }
    write_json(out_dir / "data_manifest.json", manifest)
    return manifest
