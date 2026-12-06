"""Scientific invariants of generated examples, boundaries, and loss policies."""
import collections
import copy
import json
import random
import tempfile
import unittest
from pathlib import Path

from context_integrity.audit import audit_prepared
from context_integrity.generate import _chain, _probability, generate_dataset, validate_example
from context_integrity.prepare import dependency_status, prepare_dataset, tokenize_example
from context_integrity.schema import read_json, read_jsonl, write_jsonl
from context_integrity.tokenization import ByteTokenizer

ROOT = Path(__file__).resolve().parents[1]


class GeneratorTests(unittest.TestCase):
    def test_exact_answers_and_support_graphs_for_many_instances(self):
        rng = random.Random(2026)
        for split in ("train", "test_ood_template", "test_ood_length"):
            for factory in (_chain, _probability):
                for _ in range(50):
                    validate_example(factory(rng, split))

    def test_wrong_gold_is_detected(self):
        example = _chain(random.Random(9), "train")
        example["steps"][0]["value"] = "999999"
        with self.assertRaises(ValueError):
            validate_example(example)

    def test_visible_intermediate_recovers_a_later_step(self):
        rng = random.Random(42)
        while True:
            example = _chain(rng, "train")
            if example["semantic"]["operations"][:2] == ["rule", "double"]:
                break
        example["id"] = "example"
        record = tokenize_example(example, ByteTokenizer())
        fragment_start = min(record["span_tokens"]["value:u1"])
        target_start = min(record["span_tokens"]["target:u2"])
        self.assertLess(max(record["span_tokens"]["rule"]), fragment_start)
        self.assertEqual(dependency_status(record, "target:u2", fragment_start, target_start), (True, []))
        first_start = min(record["span_tokens"]["target:u1"])
        self.assertFalse(dependency_status(record, "target:u1", fragment_start, first_start)[0])

    def test_replacement_probability_uses_visible_prior_probability(self):
        rng = random.Random(5)
        while True:
            example = _probability(rng, "train")
            if example["semantic"]["replacement"]:
                break
        example["id"] = "example"
        record = tokenize_example(example, ByteTokenizer())
        fragment_start = min(record["span_tokens"]["sampling"])
        self.assertLess(max(record["span_tokens"]["bag"]), fragment_start)
        self.assertFalse(dependency_status(record, "target:p1", fragment_start, min(record["span_tokens"]["target:p1"]))[0])
        self.assertTrue(dependency_status(record, "target:p2", fragment_start, min(record["span_tokens"]["target:p2"]))[0])

    def test_nonreplacement_cannot_reuse_probability_as_identical(self):
        rng = random.Random(6)
        while True:
            example = _probability(rng, "train")
            if not example["semantic"]["replacement"]:
                break
        example["id"] = "example"
        record = tokenize_example(example, ByteTokenizer())
        start = min(record["span_tokens"]["sampling"])
        self.assertFalse(dependency_status(record, "target:p2", start, min(record["span_tokens"]["target:p2"]))[0])

    def test_byte_tokenizer_round_trip_and_offsets(self):
        tokenizer = ByteTokenizer()
        text = "x = -3/7.\nAnswer: 2."
        encoding = tokenizer(text, return_offsets_mapping=True)
        self.assertEqual(tokenizer.decode(encoding["input_ids"]), text)
        for token, (start, end) in zip(encoding["input_ids"], encoding["offset_mapping"]):
            self.assertEqual(tokenizer.decode([token]), text[start:end])


class PreparationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temporary.name)
        cls.config = read_json(ROOT / "configs/smoke.json")
        cls.manifest = prepare_dataset(cls.config, cls.root / "prepared")
        cls.prepared = cls.root / "prepared"
        cls.rows = {c: read_jsonl(cls.prepared / "conditions" / f"{c}.jsonl") for c in "ABCDE"}

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def test_all_independent_audit_gates_pass(self):
        audit = audit_prepared(self.prepared)
        self.assertTrue(audit["passed"], audit["errors"])
        self.assertGreaterEqual(len(audit["checks"]), 35)

    def test_every_source_token_is_retained_exactly_once(self):
        def sources(rows):
            return collections.Counter(s for row in rows for s in row["source_ids"] if s)
        expected = sources(self.rows["A"])
        self.assertTrue(all(count == 1 for count in expected.values()))
        for condition in "BCDE":
            self.assertEqual(expected, sources(self.rows[condition]))

    def test_loss_treatments_have_identical_inputs(self):
        for condition in "DE":
            for base, row in zip(self.rows["A"], self.rows[condition]):
                for key in ("input_ids", "source_ids", "position_ids", "segment_ids"):
                    self.assertEqual(base[key], row[key])

    def test_example_preservation_eliminates_measured_breaks(self):
        self.assertGreater(self.manifest["conditions"]["A"]["unsupported_spans"], 0)
        self.assertEqual(self.manifest["conditions"]["C"]["unsupported_spans"], 0)

    def test_random_control_matches_each_mask_stratum(self):
        def masked(rows):
            answer = collections.Counter()
            for row in rows:
                for t in row["target_meta"]:
                    if t["masked_by"] != "none":
                        answer[t["family"], t["difficulty"], t["target_type"], len(t["token_positions"])] += len(t["token_positions"])
            return answer
        self.assertEqual(masked(self.rows["D"]), masked(self.rows["E"]))
        self.assertGreater(sum(masked(self.rows["E"]).values()), 0)
        self.assertNotEqual([r["labels"] for r in self.rows["D"]], [r["labels"] for r in self.rows["E"]])

    def test_split_roles_are_stable_when_sample_counts_change(self):
        config = copy.deepcopy(self.config)
        config["data"]["n_train"] = 80
        generate_dataset(config, self.root / "more")
        for directory in (self.prepared / "raw", self.root / "more"):
            for split in ("train", "dev", "test_id"):
                for example in read_jsonl(directory / f"{split}.jsonl"):
                    bucket = int(example["fingerprint"][:8], 16) % 100
                    role = "train" if bucket < 70 else "dev" if bucket < 85 else "test_id"
                    self.assertEqual(role, split)

    def test_tampered_condition_is_rejected(self):
        path = self.prepared / "conditions" / "A.jsonl"
        original = path.read_bytes()
        try:
            changed = copy.deepcopy(self.rows["A"])
            changed[0]["input_ids"][10] += 1
            write_jsonl(path, changed)
            audit = audit_prepared(self.prepared)
            self.assertFalse(audit["passed"])
            self.assertFalse(audit["checks"]["A_file_hash"]["passed"])
        finally:
            path.write_bytes(original)
            audit_prepared(self.prepared, raise_on_error=True)

    def test_overlong_examples_fail_instead_of_clipping(self):
        config = copy.deepcopy(self.config)
        config["model"]["context_length"] = 64
        with self.assertRaisesRegex(ValueError, "Complete example"):
            prepare_dataset(config, self.root / "too_short")


if __name__ == "__main__":
    unittest.main()
