"""Meaningful correctness tests independent of Torch or network access."""

import csv
import json
import sys
import tempfile
import types
import unittest
from fractions import Fraction
from pathlib import Path
from unittest import mock

from context_integrity.analysis import analyze_preparation, analyze_runs, hierarchical_bootstrap, paired_effect
from context_integrity.demo import _collect_chunks, render_demo_html
from context_integrity.evaluation import (PARSER_VERSION, evaluate_run, identity_hash, parse_final_answer,
                                         parse_fraction, parse_steps, scientific_config, score_prediction)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def example(index=0):
    return {
        "id": f"case_{index}", "split": "test_id", "family": "arithmetic", "template_id": f"template_{index % 2}",
        "difficulty": 1, "prompt": f"Case {index}: add 2 and 3.\nSolution:\n",
        "completion": "Step 1: total = 5.\nAnswer: 5.\n", "answer": "5",
        "steps": [{"name": "total", "value": "5"}],
    }


def prediction(index, condition, seed, correct=True, mode="research"):
    ex = example(index)
    text = "Step 1: total = 5.\nAnswer: 5." if correct else "Answer: 0."
    return {
        "condition": condition, "seed": seed, "mode": mode, "example_id": ex["id"], "split": ex["split"],
        "family": ex["family"], "template_id": ex["template_id"], "difficulty": ex["difficulty"],
        "prediction_text": text, **score_prediction(text, ex), "generation_tokens": len(text), "latency_s": 0.001,
        "prompt_sha256": identity_hash(ex["prompt"]),
    }


def analysis_config(conditions=None, seeds=None, splits=None):
    return {
        "experiment": {"mode": "research", "conditions": conditions or ["A", "C"], "seeds": seeds or [17]},
        "data": {"n_test_id": 4}, "model": {"backend": "tiny", "context_length": 256},
        "training": {"epochs": 1},
        "evaluation": {"bootstrap_samples": 20, "max_new_tokens": 64, "splits": splits or ["test_id"]},
        "analysis": {"make_figures": False},
    }


def completed_run(root, config, condition, seed=17, correct=True, dataset="fixture-dataset", active=None, mode=None):
    run_config = json.loads(json.dumps(config))
    mode = mode or config["experiment"]["mode"]
    run_config["experiment"]["mode"] = mode
    run_config["training"]["seed"] = seed
    run = root / "runs" / f"{mode}_{condition}_{seed}"
    study_fingerprint = identity_hash(scientific_config(run_config))
    weights = f"weights-{condition}-{seed}"
    active = active if active is not None else 90 if condition in {"D", "E"} else 100
    counts = {"source_tokens": 200, "supervised_tokens": active, "processed_tokens": 256}
    manifest = {"status": "completed", "completed": True, "mode": mode, "condition": condition, "seed": seed,
                "config": run_config, "dataset_fingerprint": dataset, "condition_sha256": f"condition-{condition}",
                "model_fingerprint": weights, "optimizer_updates_per_epoch": 2}
    write_json(run / "run_manifest.json", manifest)
    write_json(run / "train_metrics.json", {"mode": mode, "condition": condition, "seed": seed,
               "epochs_completed": 1, "optimizer_steps": 2, "source_tokens_seen": 200, "active_labels_seen": active,
               "input_tokens_processed": 256, "nonpad_tokens_seen": 240, "padded_tokens_seen": 16,
               "source_tokens_per_epoch": 200, "active_labels_per_epoch": active, "optimizer_updates_per_epoch": 2})
    signature = f"evaluation-{condition}-{seed}"
    rows = [{**prediction(i, condition, seed, correct, mode), "prepared_fingerprint": dataset,
             "study_config_fingerprint": study_fingerprint, "model_fingerprint": "eval-" + weights,
             "evaluation_signature": signature} for i in range(4)]
    write_jsonl(run / "predictions" / "test_id.jsonl", rows)
    write_json(run / "evaluation.json", {"status": "completed", "mode": mode, "condition": condition, "seed": seed,
               "prepared_fingerprint": dataset, "prepared_config_hash": "prepared-config", "study_config_fingerprint": study_fingerprint,
               "model_fingerprint": "eval-" + weights, "trained_model_fingerprint": weights,
               "prepared_condition_counts": counts, "parser_version": PARSER_VERSION, "decoding": "greedy", "max_new_tokens": 64,
               "splits": {"test_id": {"n_examples": 4, "path": "predictions/test_id.jsonl", "signature": signature,
                                      "source_sha256": "held-out-source"}}})
    return run


class ExactParserTests(unittest.TestCase):
    def test_exact_rational_decimal_equivalence(self):
        self.assertEqual(parse_final_answer("Step 1: x = 1/2.\nAnswer: 0.50."), Fraction(1, 2))
        self.assertEqual(parse_final_answer("Answer: -6/8."), Fraction(-3, 4))
        self.assertEqual(parse_fraction(".125"), Fraction(1, 8))

    def test_does_not_extract_arbitrary_last_number(self):
        for text in ("I think it is 5", "Step 1: total = 5.", "Answer: 5.\nMore explanation",
                     "Answer: 5.\nAnswer: 0.", "Answer: 1/0.", "Answer: __import__('os').system('x')",
                     "Answer: NaN", "Answer: 1e3", "Answer: [5]", "Answer: 5 or 6"):
            with self.subTest(text=text):
                self.assertIsNone(parse_final_answer(text))

    def test_no_approximate_numeric_credit(self):
        ex = example()
        ex["answer"] = "1/3"
        self.assertFalse(score_prediction("Answer: 0.3333333333.", ex)["correct"])
        self.assertTrue(score_prediction("Answer: 2/6.", ex)["correct"])

    def test_step_values_and_ambiguity(self):
        ex = example()
        score = score_prediction("Step 1: total = 10/2.\nAnswer: 5.", ex)
        self.assertEqual(score["step_correct"], 1)
        self.assertEqual(score["step_total"], 1)
        self.assertEqual(parse_steps("Step 1: total = 5.\nStep 1: total = 0."), {})
        self.assertEqual(score_prediction("Step 2: total = 5.\nAnswer: 5.", ex)["step_correct"], 0)

    def test_invalid_gold_is_rejected(self):
        ex = example()
        ex["answer"] = "undefined"
        with self.assertRaises(ValueError):
            score_prediction("Answer: 5.", ex)


class ResumeEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.prepared, self.run = self.root / "prepared", self.root / "run"
        self.config = {"experiment": {"mode": "smoke"}, "model": {"context_length": 1000},
                       "evaluation": {"max_new_tokens": 100}, "training": {"device": "cpu"}}
        write_json(self.prepared / "manifest.json", {"config": self.config, "mode": "smoke", "context_length": 1000,
                   "paths": {"raw_dir": "raw"}, "dataset_fingerprint": "fixture"})
        write_json(self.run / "run_manifest.json", {"status": "completed", "completed": True, "condition": "A", "seed": 17,
                   "mode": "smoke", "config": self.config})
        self.examples = [example(0), example(1)]
        write_jsonl(self.prepared / "raw" / "test_id.jsonl", self.examples)
        self.calls = []
        self.context_limit = 1000
        self.fail_at = None
        self.fake = types.ModuleType("context_integrity.modeling")
        tokenizer = types.SimpleNamespace(encode=lambda text, add_special_tokens=False: list(text.encode()), bos_token_id=1)

        def load_run(run_dir, device=None):
            model = types.SimpleNamespace(config=types.SimpleNamespace(max_position_embeddings=100000), _ci_context_length=self.context_limit)
            return model, tokenizer, {"generation_prompt_special_tokens": 1, "config": self.config}

        def generate(model, tokenizer, prompt, max_new_tokens, device=None):
            self.calls.append((prompt, max_new_tokens))
            if self.fail_at == len(self.calls):
                raise RuntimeError("simulated interruption")
            self.assertLessEqual(len(prompt.encode()) + 1 + max_new_tokens, self.context_limit)
            return {"text": "Step 1: total = 5.\nAnswer: 5.", "generation_tokens": 28, "latency_s": .01}

        self.fake.load_run = load_run
        self.fake.generate_completion = generate
        self.modules_patch = mock.patch.dict(sys.modules, {"context_integrity.modeling": self.fake})
        self.modules_patch.start()
        import context_integrity
        self.attribute_patch = mock.patch.object(context_integrity, "modeling", self.fake, create=True)
        self.attribute_patch.start()

    def tearDown(self):
        self.attribute_patch.stop()
        self.modules_patch.stop()
        self.temporary.cleanup()

    def test_resume_preserves_completed_examples_and_intact_prompts(self):
        self.fail_at = 2
        with self.assertRaisesRegex(RuntimeError, "interruption"):
            evaluate_run(self.run, self.prepared, self.config, ["test_id"])
        self.assertEqual(len((self.run / "predictions" / "test_id.jsonl").read_text().splitlines()), 1)
        self.fail_at = None
        report = evaluate_run(self.run, self.prepared, self.config, ["test_id"])
        self.assertEqual(report["status"], "completed")
        self.assertEqual(report["splits"]["test_id"]["accuracy"], 1)
        self.assertEqual([call[0] for call in self.calls], [self.examples[0]["prompt"], self.examples[1]["prompt"], self.examples[1]["prompt"]])
        calls_before = len(self.calls)
        evaluate_run(self.run, self.prepared, self.config, ["test_id"])
        self.assertEqual(len(self.calls), calls_before)

    def test_recovers_partial_tail_but_rejects_completed_corruption(self):
        evaluate_run(self.run, self.prepared, self.config, ["test_id"])
        path = self.run / "predictions" / "test_id.jsonl"
        with path.open("ab") as handle:
            handle.write(b'{"example_id":')
        evaluate_run(self.run, self.prepared, self.config, ["test_id"])
        self.assertEqual(len(path.read_text().splitlines()), 2)
        with path.open("ab") as handle:
            handle.write(b'not-json\n')
        with self.assertRaisesRegex(ValueError, "Corrupt completed"):
            evaluate_run(self.run, self.prepared, self.config, ["test_id"])

    def test_changed_settings_cannot_reuse_predictions(self):
        evaluate_run(self.run, self.prepared, self.config, ["test_id"])
        changed = {**self.config, "evaluation": {"max_new_tokens": 99}}
        with self.assertRaisesRegex(ValueError, "identity changed"):
            evaluate_run(self.run, self.prepared, changed, ["test_id"])

    def test_loss_of_prompt_context_is_never_silent(self):
        self.context_limit = 10
        with self.assertRaisesRegex(ValueError, "truncation is forbidden"):
            evaluate_run(self.run, self.prepared, self.config, ["test_id"])
        self.assertEqual(self.calls, [])

    def test_only_output_budget_is_capped(self):
        self.context_limit = 60
        report = evaluate_run(self.run, self.prepared, self.config, ["test_id"])
        self.assertEqual(report["splits"]["test_id"]["output_budget_capped_examples"], 2)
        self.assertEqual(self.calls[0][0], self.examples[0]["prompt"])
        self.assertEqual(self.calls[0][1], 60 - len(self.examples[0]["prompt"]) - 1)

    def test_cannot_mix_modes(self):
        changed = {**self.config, "experiment": {"mode": "research"}}
        with self.assertRaisesRegex(ValueError, "Refusing to mix"):
            evaluate_run(self.run, self.prepared, changed, ["test_id"])

    def test_configured_splits_and_later_split_evaluation_are_preserved(self):
        config = {**self.config, "evaluation": {"max_new_tokens": 100, "splits": ["test_id"]}}
        report = evaluate_run(self.run, self.prepared, config)
        self.assertEqual(set(report["splits"]), {"test_id"})
        dev_examples = [{**ex, "id": "dev_" + ex["id"], "split": "dev"} for ex in self.examples]
        write_jsonl(self.prepared / "raw" / "dev.jsonl", dev_examples)
        report = evaluate_run(self.run, self.prepared, config, ["dev"])
        self.assertEqual(set(report["splits"]), {"test_id", "dev"})


class PairedAnalysisTests(unittest.TestCase):
    def test_hierarchical_bootstrap_is_paired_and_reproducible(self):
        values = {17: {"a": 1.0, "b": 1.0}, 29: {"a": 1.0, "b": 1.0}}
        result = hierarchical_bootstrap(values, {"a": "t1", "b": "t2"}, samples=40, seed=3)
        self.assertEqual((result["effect"], result["ci_low"], result["ci_high"]), (1.0, 1.0, 1.0))
        self.assertEqual(result, hierarchical_bootstrap(values, {"a": "t1", "b": "t2"}, 40, 3))

    def test_missing_cases_are_not_silently_intersected(self):
        left = {17: [prediction(0, "C", 17), prediction(1, "C", 17)]}
        right = {17: [prediction(0, "A", 17)]}
        with self.assertRaisesRegex(ValueError, "exactly matching"):
            paired_effect(left, right, samples=10)

    def test_unmatched_seeds_are_reported_and_single_seed_is_labeled(self):
        left = {17: [prediction(0, "C", 17)], 29: [prediction(0, "C", 29)]}
        right = {17: [prediction(0, "A", 17, False)]}
        result = paired_effect(left, right, samples=10)
        self.assertEqual(result["effect"], 1)
        self.assertEqual(result["excluded_left_seeds"], [29])
        self.assertIn("conditional on one training seed", result["ci_method"])

    def test_completed_reports_separate_modes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = analysis_config()
            for mode, condition, correct in (("smoke", "A", True), ("research", "A", False), ("research", "C", True)):
                completed_run(root, config, condition, correct=correct, mode=mode)
            result = analyze_runs(root / "runs", root / "analysis", config)
            self.assertEqual(result["status"], "completed")
            self.assertEqual(result["available_modes"], ["research", "smoke"])
            accuracies = {row["condition"]: row["accuracy"] for row in result["aggregate_metrics"]}
            self.assertEqual(accuracies, {"A": 0.0, "C": 1.0})
            self.assertEqual(result["paired_effects"][0]["effect"], 1.0)
            self.assertTrue((root / "analysis" / "results.html").exists())
            with (root / "analysis" / "predictions.csv").open(newline="") as handle:
                self.assertEqual(len(list(csv.DictReader(handle))), 8)

    def test_missing_planned_seeds_make_a_descriptive_report_partial(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = analysis_config(seeds=[17, 29, 43])
            for condition in ("A", "C"):
                completed_run(root, config, condition)
            result = analyze_runs(root / "runs", root / "analysis", config)
            self.assertEqual(result["status"], "partial")
            self.assertEqual(len(result["missing_run_cells"]), 4)
            self.assertEqual(len(result["missing_eval_cells"]), 4)
            self.assertTrue(result["aggregate_metrics"])

    def test_missing_test_splits_do_not_complete_research(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = analysis_config(splits=["test_id", "test_ood_template", "test_ood_length"])
            for condition in ("A", "C"):
                completed_run(root, config, condition)
            result = analyze_runs(root / "runs", root / "analysis", config)
            self.assertEqual(result["status"], "partial")
            self.assertEqual(result["missing_run_cells"], [])
            self.assertEqual(len(result["missing_eval_cells"]), 4)

    def test_dataset_or_model_changes_cannot_be_pooled(self):
        for change in ("dataset", "model"):
            with self.subTest(change=change), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                config = analysis_config()
                completed_run(root, config, "A")
                changed_config = json.loads(json.dumps(config))
                if change == "model":
                    changed_config["model"]["hidden_size"] = 123
                completed_run(root, changed_config, "C", dataset="different" if change == "dataset" else "fixture-dataset")
                with self.assertRaisesRegex(ValueError, "different prepared dataset|scientific settings"):
                    analyze_runs(root / "runs", root / "analysis", config)
                self.assertEqual(json.loads((root / "analysis" / "analysis_summary.json").read_text())["status"], "running")

    def test_random_and_dependency_masks_must_match_actual_supervision(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = analysis_config(conditions=["D", "E"])
            completed_run(root, config, "D", active=90)
            completed_run(root, config, "E", active=89)
            with self.assertRaisesRegex(ValueError, "D_E_supervised_labels"):
                analyze_runs(root / "runs", root / "analysis", config)

    def test_prediction_provenance_is_checked(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = analysis_config()
            completed_run(root, config, "A")
            run = completed_run(root, config, "C")
            path = run / "predictions" / "test_id.jsonl"
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            rows[0]["prepared_fingerprint"] = "wrong-dataset"
            write_jsonl(path, rows)
            with self.assertRaisesRegex(ValueError, "Prediction metadata"):
                analyze_runs(root / "runs", root / "analysis", config)

    def test_missing_training_counters_prevent_completed_status(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = analysis_config()
            completed_run(root, config, "A")
            run = completed_run(root, config, "C")
            (run / "train_metrics.json").unlink()
            result = analyze_runs(root / "runs", root / "analysis", config)
            self.assertEqual(result["status"], "partial")
            self.assertEqual(result["training_integrity"]["status"], "unverified")

    def test_no_results_are_invented(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            result = analyze_runs(root / "missing", root / "analysis", {"experiment": {"mode": "research"}})
            self.assertEqual(result["status"], "no_completed_runs")
            self.assertEqual(result["aggregate_metrics"], [])
            self.assertIn("No accuracy or effect size has been invented", (root / "analysis" / "results.md").read_text())


class DemoSafetyTests(unittest.TestCase):
    def test_shared_pad_bos_eos_id_does_not_hide_active_special_tokens(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "rows.jsonl"
            write_jsonl(path, [{"row_id": "row0", "input_ids": [0, 3, 0, 0], "labels": [-100, 3, 0, -100],
                               "segment_ids": [0, 0, 0, -1], "source_ids": ["", "case:0", "case:1", ""]}])
            tokenizer = types.SimpleNamespace(pad_token_id=0, bos_token_id=0, eos_token_id=0,
                                              decode=lambda ids, skip_special_tokens=True: "a")
            chunks = _collect_chunks(path, "C", {"case"}, tokenizer)
            self.assertEqual([token["text"] for token in chunks["case"][0]["tokens"]], ["⟨BOS⟩", "a", "⟨EOS⟩"])

    def test_embedded_source_cannot_escape_json_script(self):
        payload = {"source": "</script><script>alert('x')</script>"}
        rendered = render_demo_html(payload)
        embedded = rendered.split('<script id="studyData" type="application/json">', 1)[1].split("</script>", 1)[0]
        self.assertNotIn("</script>", embedded)
        self.assertEqual(json.loads(embedded), payload)


class PreparationEvidenceTests(unittest.TestCase):
    def test_audit_export_is_explicitly_not_model_performance(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            counts = {"A": {"source_tokens": 200, "numeric_target_tokens": 20, "unsupported_target_tokens": 5,
                      "examples": 4, "fragmented_examples": 2, "supervised_tokens": 100, "masked_target_tokens": 0,
                      "processed_tokens": 256, "padding_tokens": 16, "padding_fraction": 16/256, "rows": 1}}
            write_json(root / "prepared" / "manifest.json", {"mode": "research", "conditions": counts,
                       "dataset_fingerprint": "fixture", "context_length": 256})
            write_json(root / "prepared" / "audit.json", {"passed": True, "counts": counts,
                       "dataset_fingerprint": "fixture", "checks": {"coverage": {"passed": True}}})
            result = analyze_preparation(root / "prepared", root / "analysis", make_figures=False)
            self.assertEqual(result["status"], "audited_preparation_only")
            self.assertFalse(result["model_performance_available"])
            self.assertEqual(result["conditions"][0]["unsupported_numeric_token_fraction"], .25)
            self.assertIn("not a trained-model result", (root / "analysis" / "preparation_audit.md").read_text())


if __name__ == "__main__":
    unittest.main()
