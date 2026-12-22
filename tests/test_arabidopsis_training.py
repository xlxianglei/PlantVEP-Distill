"""Offline checks for the reconstructed Arabidopsis training protocol."""

import contextlib
import importlib.util
import io
import json
import math
import os
import pickle
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer, models, pre_tokenizers, processors
from transformers import (
    AutoModelForMaskedLM,
    AutoTokenizer,
    BertConfig,
    BertForMaskedLM,
    PreTrainedTokenizerFast,
)

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "code" / "distillation" / "train_cod_plantcaduceus_arabidopsis.py"
spec = importlib.util.spec_from_file_location("ath_train", SCRIPT)
train = importlib.util.module_from_spec(spec)
spec.loader.exec_module(train)


def fake_segment(chrom, start, length=8):
    return {
        "chr": str(chrom),
        "start": start,
        "sequence": ("ACGT" * math.ceil(length / 4))[:length],
        "llrs": np.tile(np.array([0, -1, -2, -3], dtype=np.float32), (length, 1)),
    }


class ProtocolTests(unittest.TestCase):
    def test_full_genome_defaults(self):
        args = train.parse_args([])
        self.assertEqual((args.chrs, args.max_epochs, args.save_every_epochs), ("all", 3, 0.5))
        self.assertEqual((args.window_size, args.stride_size, args.warmup_steps), (512, 256, 1000))
        self.assertEqual((args.val_chrs, args.eval_steps, args.early_stopping_patience), (None, 0, 0))

    def test_all_study_subsets(self):
        for chrs in ("1", "1,2", "1,2,3", "1,2,3,4"):
            args = train.parse_args(["--chrs", chrs])
            self.assertEqual((args.val_chrs, args.val_start), ("5", 13_487_751))
            self.assertEqual((args.eval_steps, args.early_stopping_patience), (500, 2))
            self.assertEqual(args.save_every_epochs, 0)
        args = train.parse_args(["--chrs", "1", "--val_chrs", "5", "--val_start", "0"])
        self.assertEqual(args.val_start, 0)

    def test_overlapping_chromosomes_are_rejected(self):
        for chrs in ("all", "1,5"):
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                train.parse_args(["--chrs", chrs, "--val_chrs", "5"])

    def test_held_out_windows_respect_coordinates_and_gaps(self):
        mid = 13_487_751
        edge = (mid // 512) * 512
        starts = [0, 512, edge - 512, edge, edge + 512, edge + 1024, edge + 2048]
        data = {s: fake_segment("5", s, 512) for s in starts}
        data["other"] = fake_segment("1", edge + 512, 512)
        windows = train.build_stride_windows(data, allowed_chrs=["5"], min_start=mid, is_main=False)
        self.assertEqual([w["start"] - edge for w in windows], [256, 512, 768, 1024, 2048])
        self.assertTrue(all(w["chr"] == "5" and w["start"] >= mid for w in windows))

    def test_snapshots_follow_optimizer_boundaries(self):
        self.assertEqual(train.epoch_snapshot_batches(10, 1, 0.5), {5: 0.5, 10: 1.0})
        self.assertEqual(train.epoch_snapshot_batches(9, 2, 0.5), {6: 0.5, 9: 1.0})
        self.assertEqual(train.epoch_snapshot_batches(8, 3, 0.5), {6: 0.5, 8: 1.0})
        self.assertEqual(train.epoch_snapshot_batches(1, 1, 1), {1: 1.0})
        self.assertEqual(train.epoch_snapshot_batches(1, 1, 0), {})
        with self.assertRaises(ValueError):
            train.epoch_snapshot_batches(1, 1, 0.5)

    def test_standardized_loss_excludes_reference_unknown_and_missing(self):
        logits = torch.tensor([[[0.0, 2.0, -1.0, 5.0, 1.0], [0.0, 0.0, 0.0, 0.0, 0.0]]])
        targets = torch.tensor([[[99.0, 1.0, 2.0, float("nan")], [99.0, 99.0, 99.0, 99.0]]])
        loss = train.distill_loss(logits, torch.tensor([[0, 4]]), targets, torch.arange(4), -1, 1, 2)
        self.assertAlmostEqual(loss.item(), (1.5**2 + 0.5**2) / 2, places=5)


def tiny_model(directory):
    """A local CPU stand-in for testing optimizer steps and Hugging Face exports."""
    vocab = {token: i for i, token in enumerate(("[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", *"ACGT"))}
    backend = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.Split("", behavior="isolated")
    backend.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]", special_tokens=[("[CLS]", 2), ("[SEP]", 3)]
    )
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        pad_token="[PAD]",
        unk_token="[UNK]",
        cls_token="[CLS]",
        sep_token="[SEP]",
        mask_token="[MASK]",
    )
    tokenizer.save_pretrained(directory)
    torch.manual_seed(42)
    config = BertConfig(
        vocab_size=len(vocab),
        hidden_size=8,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=16,
        max_position_embeddings=16,
    )
    BertForMaskedLM(config).save_pretrained(directory)


def read_state(directory):
    return json.loads((directory / "distill_state.json").read_text(encoding="utf-8"))


class TrainingSmokeTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.work = Path(temp.name)
        tiny_model(self.work / "model")
        # Five windows on Chr1 and one on each of Chr2 through Chr5.
        segments = [fake_segment(1, i * 8) for i in range(3)]
        segments.extend(
            [fake_segment(2, 0), fake_segment(3, 0), fake_segment(4, 0), fake_segment(5, 13_487_752)]
        )
        with (self.work / "targets.pkl").open("wb") as handle:
            pickle.dump(dict(enumerate(segments)), handle)

    def run_training(self, *options):
        command = [
            sys.executable,
            str(SCRIPT),
            "--model_path",
            str(self.work / "model"),
            "--data_path",
            str(self.work / "targets.pkl"),
            "--output_dir",
            str(self.work / "run"),
            "--window_size",
            "8",
            "--stride_size",
            "4",
            "--batch_size",
            "1",
            "--num_workers",
            "0",
            "--mixed_precision",
            "no",
            "--warmup_steps",
            "0",
            *options,
        ]
        env = dict(
            os.environ,
            HF_HUB_OFFLINE="1",
            ACCELERATE_USE_CPU="true",
            OMP_NUM_THREADS="1",
            TOKENIZERS_PARALLELISM="false",
            PYTHONUTF8="1",
            CUDA_VISIBLE_DEVICES="",
        )
        result = subprocess.run(
            command, cwd=self.work, env=env, capture_output=True, encoding="utf-8", timeout=120, check=False
        )
        self.assertEqual(result.returncode, 0, (result.stdout + result.stderr)[-3000:])

    def test_three_epochs_and_six_reloadable_snapshots(self):
        self.run_training("--grad_accum", "2")
        run = self.work / "run_chr_all"
        paths = sorted((run / "checkpoints").iterdir())
        fractions = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
        self.assertEqual([p.name for p in paths], [f"epoch_{e:.1f}" for e in fractions])
        previous = None
        for path, fraction, step in zip(paths, fractions, [3, 5, 8, 10, 13, 15]):
            state = read_state(path)
            self.assertEqual((state["target_epoch"], state["global_step"]), (fraction, step))
            self.assertEqual((state["batches_per_epoch"], state["steps_per_epoch"]), (9, 5))
            self.assertTrue(math.isfinite(state["train_loss"]))
            tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
            self.assertEqual(tokenizer.encode("ACGT"), [2, 5, 6, 7, 8, 3])
            model = AutoModelForMaskedLM.from_pretrained(path, local_files_only=True)
            weights = model.get_input_embeddings().weight.detach()
            self.assertTrue(torch.isfinite(weights).all())
            if previous is not None:
                self.assertFalse(torch.equal(previous, weights))
            previous = weights
        self.assertEqual(read_state(run)["global_step"], 15)
        final = AutoModelForMaskedLM.from_pretrained(run, local_files_only=True)
        self.assertTrue(torch.equal(previous, final.get_input_embeddings().weight))

    def test_early_stopping_keeps_best_and_final_separate(self):
        # Constant parameters give one best validation followed by two ties.
        self.run_training("--chrs", "1", "--eval_steps", "1", "--lr", "0")
        run = self.work / "run_chr_1"
        best = read_state(run / "best_model")
        final = read_state(run / "final_model")
        self.assertEqual((best["global_step"], final["global_step"]), (1, 3))
        self.assertTrue(final["stopped_early"])
        self.assertEqual((best["train_windows"], best["val_windows"]), (5, 1))
        self.assertEqual(best["val_loss"], final["best_val_loss"])
        self.assertFalse((run / "checkpoints").exists())

    def test_shared_projections_survive_safetensors_export(self):
        # Mimic forward/reverse projections shared outside the HF configuration.
        model = AutoModelForMaskedLM.from_pretrained(self.work / "model", local_files_only=True)
        tokenizer = AutoTokenizer.from_pretrained(self.work / "model", local_files_only=True)
        attention = model.bert.encoder.layer[0].attention.self
        attention.query.weight = attention.key.weight
        path = self.work / "snapshot"
        train.save_checkpoint(train.Accelerator(cpu=True), model, tokenizer, path, {"global_step": 3})
        self.assertIs(attention.query.weight, attention.key.weight)
        self.assertTrue((path / "model.safetensors").is_file())
        self.assertEqual(read_state(path)["global_step"], 3)
        restored = AutoModelForMaskedLM.from_pretrained(path, local_files_only=True)
        reloaded = restored.state_dict()
        for name, value in model.state_dict().items():
            self.assertTrue(torch.equal(value, reloaded[name]), name)


if __name__ == "__main__":
    unittest.main()
