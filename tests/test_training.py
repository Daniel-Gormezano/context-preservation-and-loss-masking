"""Numerical and lifecycle checks for the actual training implementation."""
import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

try:
    import torch
except ImportError:
    torch = None

from context_integrity import modeling, training


@unittest.skipIf(torch is None, "PyTorch training dependencies are not installed")
class ModelingTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(91)

    def tiny(self, context=12, dropout=0.0):
        return modeling.TinyCausalLM(vocab_size=259, context_length=context, hidden_size=16,
                                     num_hidden_layers=1, num_attention_heads=2, dropout=dropout)

    def test_mask_causal_isolated_and_padding_safe(self):
        segments = torch.tensor([[0, 0, 1, 1, -1]])
        mask = modeling.build_attention_mask(segments)
        self.assertEqual(tuple(mask.shape), (1, 1, 5, 5))
        self.assertEqual(mask[0, 0, 3, 2].item(), 0.0)
        self.assertLess(mask[0, 0, 3, 1].item(), -1e20)
        self.assertLess(mask[0, 0, 2, 3].item(), -1e20)
        self.assertEqual(mask[0, 0, 4, 4].item(), 0.0)
        self.assertLess(mask[0, 0, 3, 4].item(), -1e20)

    def test_auto_precision_resolves_for_cpu(self):
        self.assertEqual(training._resolve_precision(torch.device("cpu"), "auto"), "fp32")

    def test_preceding_segment_cannot_change_following_logits(self):
        model = self.tiny().eval()
        first = torch.tensor([[1, 11, 12, 13, 1, 14, 15, 16, 0, 0, 0, 0]])
        changed = first.clone()
        changed[:, :4] = torch.tensor([21, 22, 23, 24])
        segments = torch.tensor([[0, 0, 0, 0, 1, 1, 1, 1, -1, -1, -1, -1]])
        positions = torch.tensor([[0, 1, 2, 3, 0, 1, 2, 3, 0, 0, 0, 0]])
        with torch.no_grad():
            original = modeling.model_forward(model, first, segments, positions)
            modified = modeling.model_forward(model, changed, segments, positions)
        torch.testing.assert_close(original[:, 4:8], modified[:, 4:8], rtol=0, atol=0)
        self.assertGreater(float((original[:, :4] - modified[:, :4]).abs().max()), 0)
        self.assertTrue(torch.isfinite(original).all())

    def test_summed_label_normalization_matches_one_large_batch(self):
        reference = self.tiny(context=8)
        accumulated = copy.deepcopy(reference)
        ids = torch.tensor([[1, 7, 8, 9, 10, 11, 12, 2], [1, 20, 21, 22, 23, 24, 25, 2]])
        segments = torch.zeros_like(ids)
        positions = torch.arange(8).unsqueeze(0).expand_as(ids)
        labels = ids.clone()
        labels[:, 0] = -100
        labels[1, 1:6] = -100  # Deliberately unequal numbers of active labels.
        logits = modeling.model_forward(reference, ids, segments, positions)
        loss, count = modeling.shifted_loss_sum(logits, labels)
        (loss / count).backward()
        for index in range(2):
            part = slice(index, index + 1)
            logits = modeling.model_forward(accumulated, ids[part], segments[part], positions[part])
            subtotal, _ = modeling.shifted_loss_sum(logits, labels[part])
            (subtotal / count).backward()
        for reference_parameter, accumulated_parameter in zip(reference.parameters(), accumulated.parameters()):
            torch.testing.assert_close(reference_parameter.grad, accumulated_parameter.grad, atol=2e-7, rtol=2e-5)

    def test_all_ignored_loss_is_zero_with_finite_gradient(self):
        logits = torch.randn(2, 5, 7, requires_grad=True)
        loss, count = modeling.shifted_loss_sum(logits, torch.full((2, 5), -100))
        self.assertEqual(count, 0)
        self.assertEqual(float(loss), 0)
        loss.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertEqual(float(logits.grad.abs().sum()), 0)

    def test_generation_is_greedy_and_never_truncates_prompt(self):
        from context_integrity.tokenization import ByteTokenizer
        tokenizer = ByteTokenizer()
        model = self.tiny(context=12)
        with self.assertRaisesRegex(ValueError, "truncation is forbidden"):
            modeling.generate_completion(model, tokenizer, "abcdefgh", 4)
        result = modeling.generate_completion(model, tokenizer, "abc", 3)
        repeated = modeling.generate_completion(model, tokenizer, "abc", 3)
        self.assertEqual(result["text"], repeated["text"])
        self.assertEqual(result["prompt_tokens"], 4)
        self.assertLessEqual(result["generation_tokens"], 3)
        self.assertTrue(model.training)

    def test_hf_eager_lora_respects_the_same_segment_mask(self):
        try:
            from transformers import LlamaConfig, LlamaForCausalLM
            from peft import LoraConfig, get_peft_model
        except ImportError:
            self.skipTest("Optional transformers/PEFT dependencies are not installed")
        config = LlamaConfig(vocab_size=259, hidden_size=16, intermediate_size=32,
                             num_hidden_layers=1, num_attention_heads=2,
                             num_key_value_heads=2, max_position_embeddings=12)
        config._attn_implementation = "eager"
        base = LlamaForCausalLM(config)
        model = get_peft_model(base, LoraConfig(r=2, lora_alpha=4, target_modules=["q_proj", "v_proj"],
                                               task_type="CAUSAL_LM", lora_dropout=0.0)).eval()
        original = torch.tensor([[1, 7, 8, 1, 9, 10]])
        changed = original.clone()
        changed[:, :3] = torch.tensor([21, 22, 23])
        segments = torch.tensor([[0, 0, 0, 1, 1, 1]])
        positions = torch.tensor([[0, 1, 2, 0, 1, 2]])
        with torch.no_grad():
            before = modeling.model_forward(model, original, segments, positions)
            after = modeling.model_forward(model, changed, segments, positions)
        torch.testing.assert_close(before[:, 3:], after[:, 3:], atol=0, rtol=0)
        labels = original.clone()
        labels[:, [0, 3]] = -100
        loss, count = modeling.shifted_loss_sum(modeling.model_forward(model, original, segments, positions), labels)
        (loss / count).backward()
        self.assertTrue(any(parameter.grad is not None and parameter.grad.abs().sum() > 0
                            for name, parameter in model.named_parameters() if "lora_" in name))


@unittest.skipIf(torch is None, "PyTorch training dependencies are not installed")
class TrainingLifecycleTests(unittest.TestCase):
    def fixture(self, root):
        prepared = root / "prepared"
        (prepared / "conditions").mkdir(parents=True)
        config = {
            "experiment": {"name": "unit-test", "mode": "smoke", "conditions": ["A"], "seeds": [17]},
            "model": {"backend": "tiny", "context_length": 12, "hidden_size": 16,
                      "num_hidden_layers": 1, "num_attention_heads": 2, "dropout": 0.1},
            "training": {"epochs": 2, "batch_size": 1, "gradient_accumulation_steps": 2,
                         "learning_rate": 0.001, "weight_decay": 0.01, "warmup_ratio": 0.1,
                         "max_grad_norm": 1.0, "device": "cpu", "precision": "fp32",
                         "checkpoint_every": 1, "eval_every": 0, "threads": 1},
        }
        rows = []
        for index in range(5):
            content = [40 + index, 50 + index, 60 + index, 70 + index]
            ids = [1] + content + [2]
            labels = [-100, -100] + ids[2:]
            if index == 2:
                labels = [-100] * len(ids)  # All-ignore microbatch inside a valid update group.
            rows.append({"row_id": f"row-{index}", "input_ids": ids + [0] * 6,
                         "labels": labels + [-100] * 6, "segment_ids": [0] * 6 + [-1] * 6,
                         "position_ids": list(range(6)) + [0] * 6,
                         "source_ids": [""] + [f"example-{index}:{j}" for j in range(4)] + [""] * 7,
                         "nonpad_tokens": 6})
        condition_path = prepared / "conditions" / "A.jsonl"
        condition_path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        manifest = {"schema_version": 1, "mode": "smoke", "context_length": 12, "config": config,
                    "dataset_fingerprint": "test-corpus", "optimizer_updates_per_epoch": 2,
                    "paths": {"conditions": {"A": "conditions/A.jsonl"}, "raw_dir": "raw"},
                    "conditions": {"A": {}},
                    "condition_hashes": {"A": hashlib.sha256(condition_path.read_bytes()).hexdigest()}}
        (prepared / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        (prepared / "audit.json").write_text(json.dumps({"passed": True}), encoding="utf-8")
        return prepared, config, rows

    def test_epoch_groups_cover_every_row_and_keep_tail(self):
        groups = training.epoch_update_groups(7, 3, 17, 0)
        self.assertEqual(sorted(index for group in groups for index in group), list(range(7)))
        self.assertEqual([len(group) for group in groups], [2, 2, 3])
        self.assertEqual(groups, training.epoch_update_groups(7, 3, 17, 0))
        self.assertNotEqual(groups, training.epoch_update_groups(7, 3, 17, 1))

    def test_full_pass_counts_and_completed_model_reload(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            prepared, config, rows = self.fixture(root)
            run = root / "run"
            result = training.train_run(prepared, run, "A", 17, config)
            self.assertEqual(result["rows_seen"], 10)
            self.assertEqual(result["source_tokens_seen"], 40)
            self.assertEqual(result["nonpad_tokens_seen"], 60)
            self.assertEqual(result["padded_tokens_seen"], 60)
            self.assertEqual(result["input_tokens_processed"], 120)
            self.assertEqual(result["active_labels_seen"], 32)
            self.assertEqual(result["optimizer_steps"], 4)
            self.assertEqual(result["epochs_completed"], 2)
            model, tokenizer, metadata = modeling.load_run(run, "cpu")
            self.assertEqual(model._ci_context_length, 12)
            self.assertEqual(metadata["generation_prompt_special_tokens"], 1)
            self.assertEqual(len(tokenizer), 259)
            self.assertEqual(training.train_run(prepared, run, "A", 17, config, resume=True), result)
            with self.assertRaises(FileExistsError):
                training.train_run(prepared, run, "A", 17, config)
            with (prepared / "conditions" / "A.jsonl").open("a") as stream:
                stream.write("\n")
            with self.assertRaisesRegex(ValueError, "changed after preparation"):
                training.train_run(prepared, run, "A", 17, config, resume=True)

    def test_interrupted_resume_is_exactly_equivalent(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            prepared, config, _ = self.fixture(root)
            reference = root / "reference"
            resumed = root / "resumed"
            expected = training.train_run(prepared, reference, "A", 17, config)
            save = training._save_checkpoint

            def save_then_interrupt(path, state):
                save(path, state)
                if state["training_state"]["global_step"] == 1:
                    raise KeyboardInterrupt("controlled test interruption")

            with mock.patch.object(training, "_save_checkpoint", side_effect=save_then_interrupt):
                with self.assertRaises(KeyboardInterrupt):
                    training.train_run(prepared, resumed, "A", 17, config)
            self.assertEqual(json.loads((resumed / "run_manifest.json").read_text())["status"], "interrupted")
            self.assertFalse((resumed / "model").exists())
            actual = training.train_run(prepared, resumed, "A", 17, config, resume=True)
            self.assertEqual(actual["training_nll"], expected["training_nll"])
            self.assertEqual(actual["active_labels_seen"], expected["active_labels_seen"])
            self.assertEqual(actual["optimizer_steps"], expected["optimizer_steps"])
            expected_weights = torch.load(reference / "model" / "pytorch_model.bin", weights_only=True)
            actual_weights = torch.load(resumed / "model" / "pytorch_model.bin", weights_only=True)
            for key in expected_weights:
                torch.testing.assert_close(actual_weights[key], expected_weights[key], rtol=0, atol=0)
            self.assertEqual((reference / "history.jsonl").read_text(), (resumed / "history.jsonl").read_text())

    def test_resume_rejects_changed_config_and_failed_audit(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            prepared, config, _ = self.fixture(root)
            run = root / "run"
            training.train_run(prepared, run, "A", 17, config)
            changed = copy.deepcopy(config)
            changed["training"]["learning_rate"] = 0.2
            with self.assertRaisesRegex(ValueError, "identity mismatch"):
                training.train_run(prepared, run, "A", 17, changed, resume=True)
            (prepared / "audit.json").write_text(json.dumps({"passed": False}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "audit"):
                training.train_run(prepared, root / "other", "A", 17, config)

    def test_local_hf_adapter_checkpoint_and_final_reload(self):
        """Exercise the real HF/PEFT persistence path without a network download."""
        try:
            from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast
            from tokenizers import Tokenizer, models
            import peft  # noqa: F401
        except ImportError:
            self.skipTest("Optional transformers/PEFT dependencies are not installed")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            prepared, config, _ = self.fixture(root)
            base_dir = root / "local-base"
            torch.manual_seed(7)
            base_config = LlamaConfig(vocab_size=259, hidden_size=16, intermediate_size=32,
                                      num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2,
                                      max_position_embeddings=12, pad_token_id=0, bos_token_id=1, eos_token_id=2)
            LlamaForCausalLM(base_config).save_pretrained(base_dir)
            vocabulary = {"[PAD]": 0, "[BOS]": 1, "[EOS]": 2, "[UNK]": 3,
                          **{f"token{index}": index for index in range(4, 259)}}
            fast = PreTrainedTokenizerFast(
                tokenizer_object=Tokenizer(models.WordLevel(vocabulary, unk_token="[UNK]")),
                pad_token="[PAD]", bos_token="[BOS]", eos_token="[EOS]", unk_token="[UNK]",
            )
            fast.save_pretrained(base_dir)
            config["model"] = {"backend": "hf", "name": str(base_dir), "revision": "main", "context_length": 12,
                               "lora": {"enabled": True, "r": 2, "alpha": 4, "dropout": 0.1,
                                        "target_modules": ["q_proj", "v_proj"]}}
            manifest = json.loads((prepared / "manifest.json").read_text())
            manifest["config"] = config
            (prepared / "manifest.json").write_text(json.dumps(manifest))
            reference, resumed = root / "hf-reference", root / "hf-resumed"
            expected = training.train_run(prepared, reference, "A", 17, config)
            save = training._save_checkpoint

            def save_then_interrupt(path, state):
                save(path, state)
                if state["training_state"]["global_step"] == 1:
                    raise KeyboardInterrupt("controlled HF interruption")

            with mock.patch.object(training, "_save_checkpoint", side_effect=save_then_interrupt):
                with self.assertRaises(KeyboardInterrupt):
                    training.train_run(prepared, resumed, "A", 17, config)
            actual = training.train_run(prepared, resumed, "A", 17, config, resume=True)
            self.assertEqual(actual["training_nll"], expected["training_nll"])
            expected_model, _, _ = modeling.load_run(reference, "cpu")
            actual_model, _, metadata = modeling.load_run(resumed, "cpu")
            self.assertTrue(metadata["model_info"]["adapter"])
            self.assertTrue((resumed / "model" / "adapter_model.safetensors").exists())
            self.assertTrue((resumed / "model" / "tokenizer" / "tokenizer_config.json").exists())
            expected_parameters = dict(expected_model.named_parameters())
            for name, parameter in actual_model.named_parameters():
                torch.testing.assert_close(parameter, expected_parameters[name], rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
