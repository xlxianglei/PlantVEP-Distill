#!/usr/bin/env python3
"""Reconstructed Arabidopsis whole-genome and chromosome-subset distillation.

The whole-genome run exports six half-epoch snapshots for downstream scoring.
Chromosome-subset runs select the model with the lowest held-out loss.
"""

import argparse
import json
import logging
import math
import os
import pickle
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from accelerate import Accelerator
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoModelForMaskedLM, AutoTokenizer

logger = logging.getLogger(__name__)
NUC_ORDER = ["A", "C", "G", "T"]
TAIR10_CHR5_LENGTH = 26_975_502  # INSDC CP002688.1. Coordinates are 0-based, half-open.
REPO = Path(os.environ.get("PLANTVEP_REPO_ROOT", Path(__file__).resolve().parents[2]))
DEFAULT_DATA_PATH = os.environ.get(
    "PLANTVEP_ATH_TOP4_Q75", str(REPO / "huggingface/Ath/unmask_llr/Q75_k4_ath_512bp/Q75_k4_llrs.pkl")
)
DEFAULT_MODEL_PATH = str(REPO / "PlantCaduceus_l28")
DEFAULT_OUTPUT_DIR = os.environ.get(
    "PLANTVEP_ATH_TRAIN_OUTPUT", str(REPO / "temp/ath_train_outputs/PlantVEP-Distill-Ath")
)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", help="GPU identifier for single-process runs.")
    parser.add_argument(
        "--model_path", default=DEFAULT_MODEL_PATH, help="Initial PlantCaduceus_l28 checkpoint."
    )
    parser.add_argument("--data_path", default=DEFAULT_DATA_PATH, help="Trusted Q75 teacher-label pickle.")
    parser.add_argument(
        "--output_dir", default=DEFAULT_OUTPUT_DIR, help="Output prefix, followed by _chr_<selection>."
    )
    parser.add_argument("--chrs", default="all", help="Training chromosomes: all, 1, 1,2, 1,2,3 or 1,2,3,4.")

    parser.add_argument("--seed", type=int, default=113, help="Random seed.")
    parser.add_argument("--lr", type=float, default=2e-4, help="Peak learning rate.")
    parser.add_argument("--warmup_steps", type=int, default=1000, help="Linear warmup in optimizer updates.")
    parser.add_argument("--weight_decay", type=float, default=0.01, help="AdamW weight decay.")
    # Retain the old argument for callers that explicitly pass the single supported rate.
    parser.add_argument("--head_lr_mult", type=float, choices=(1.0,), default=1.0, help=argparse.SUPPRESS)
    parser.add_argument("--window_size", type=int, default=512, help="Training window length in bp.")
    parser.add_argument("--stride_size", type=int, default=256, help="Training window stride in bp.")

    parser.add_argument("--mu_base", type=float, default=-3.147299, help="Center for predicted LLRs.")
    parser.add_argument("--mu_target", type=float, default=-2.736050, help="Center for teacher LLRs.")
    parser.add_argument("--sig", type=float, default=2.801774, help="Scale shared by both LLR distributions.")

    parser.add_argument("--max_epochs", type=int, default=3, help="Maximum training epochs.")
    parser.add_argument(
        "--save_every_epochs",
        type=float,
        choices=(0, 0.5, 1),
        help="Export interval in epochs. Full genome: 0.5, subsets: 0 (off).",
    )
    parser.add_argument(
        "--val_chrs", help="Held-out chromosomes. Study subsets use 5. Use 'none' to disable."
    )
    parser.add_argument(
        "--val_start", type=int, help="Inclusive 0-based start. Study subsets use the Chr5 midpoint."
    )
    parser.add_argument(
        "--eval_steps", type=int, help="Optimizer updates per validation check (500 by default)."
    )
    parser.add_argument(
        "--early_stopping_patience",
        type=int,
        help="Stop after this many checks without improvement (2 by default, 0 disables).",
    )
    parser.add_argument(
        "--early_stopping_min_delta", type=float, default=0.0, help="Minimum drop in validation loss."
    )

    parser.add_argument("--batch_size", type=int, default=64, help="Training windows per process per batch.")
    parser.add_argument("--grad_accum", type=int, default=1, help="Batches per optimizer update.")
    parser.add_argument("--num_workers", type=int, default=4, help="Data loader workers per process.")
    parser.add_argument(
        "--mixed_precision", default="bf16", choices=["no", "fp16", "bf16"], help="Precision mode."
    )
    parser.add_argument("--compile", action="store_true", help="Enable torch.compile.")
    parser.add_argument(
        "--log_freq", type=int, default=100, help="Log every N optimizer updates (0 disables)."
    )

    args = parser.parse_args(argv)
    args.chrs = ",".join(part.strip() for part in args.chrs.split(","))
    if args.chrs.lower() == "all":
        args.chrs = "all"
    training = set(args.chrs.split(","))
    if "" in training or ("all" in training and len(training) > 1):
        parser.error("Use --chrs all or a comma-separated list of chromosome names.")
    study_subset = training.issubset({"1", "2", "3", "4"})
    if args.val_chrs is None and study_subset:
        args.val_chrs = "5"
    if args.val_chrs is not None:
        args.val_chrs = ",".join(part.strip() for part in args.val_chrs.split(","))
        if args.val_chrs.lower() == "none":
            args.val_chrs = None
    if args.val_chrs is not None:
        validation = set(args.val_chrs.split(","))
        if "" in validation or args.chrs == "all" or training & validation:
            parser.error("Training and validation must use disjoint chromosome sets.")
        if args.val_start is None:
            args.val_start = TAIR10_CHR5_LENGTH // 2 if study_subset and args.val_chrs == "5" else 0
        if args.val_start < 0 or (args.val_start and len(validation) != 1):
            parser.error("--val_start must be nonnegative and refer to a single validation chromosome.")
        if args.eval_steps is None:
            args.eval_steps = 500
        if args.early_stopping_patience is None:
            args.early_stopping_patience = 2
        if args.eval_steps <= 0 or args.early_stopping_patience < 0 or args.early_stopping_min_delta < 0:
            parser.error("Use positive --eval_steps and nonnegative early-stopping parameters.")
    else:
        if args.val_start is not None or args.eval_steps or args.early_stopping_patience:
            parser.error("Validation options require held-out chromosomes.")
        args.eval_steps = args.early_stopping_patience = 0
    if args.save_every_epochs is None:
        args.save_every_epochs = 0.5 if args.chrs == "all" else 0.0
    if min(args.max_epochs, args.batch_size, args.grad_accum, args.window_size, args.stride_size) < 1:
        parser.error("Epoch count, batch size, accumulation, window and stride must be positive.")
    if args.num_workers < 0 or args.warmup_steps < 0 or not math.isfinite(args.sig) or args.sig <= 0:
        parser.error("Workers and warmup must be nonnegative and the LLR scale must be positive.")
    return args


def set_all_seeds(seed):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def setup_numpy_pickle_compat():
    if int(np.__version__.split(".")[0]) >= 2:
        return
    import numpy.core

    sys.modules.setdefault("numpy._core", numpy.core)
    sys.modules.setdefault("numpy._core.multiarray", numpy.core.multiarray)
    sys.modules.setdefault("numpy._core.numeric", numpy.core.numeric)


def detect_nuc_token_ids(tokenizer):
    vocab = tokenizer.get_vocab()
    nuc_token_ids = {}
    for nuc in NUC_ORDER:
        for candidate in (nuc.lower(), nuc, f"▁{nuc.lower()}", f"▁{nuc}", f"Ġ{nuc.lower()}", f"Ġ{nuc}"):
            if candidate in vocab:
                nuc_token_ids[nuc] = int(vocab[candidate])
                break
        if nuc not in nuc_token_ids:
            for trial in (nuc.lower(), nuc):
                encoded = tokenizer.encode(trial, add_special_tokens=False)
                if len(encoded) == 1:
                    nuc_token_ids[nuc] = int(encoded[0])
                    break
    if len(nuc_token_ids) != 4:
        raise ValueError(f"Incomplete nucleotide token mapping: {nuc_token_ids}")
    return nuc_token_ids


def detect_special_tokens(tokenizer):
    test_seq = "acgt"
    with_special = tokenizer.encode(test_seq, add_special_tokens=True)
    without_special = tokenizer.encode(test_seq, add_special_tokens=False)
    n_prefix = 0
    for i in range(min(len(with_special), 4)):
        if len(without_special) == 0 or with_special[i] != without_special[0]:
            n_prefix += 1
        else:
            break
    n_suffix = (len(with_special) - len(without_special)) - n_prefix
    return n_prefix, n_suffix


def detect_lowercase(tokenizer):
    vocab = tokenizer.get_vocab()
    return ("a" in vocab or "c" in vocab) and not ("A" in vocab or "C" in vocab)


def split_decay_params(module):
    decay, no_decay = [], []
    for name, param in module.named_parameters():
        if not param.requires_grad:
            continue
        lname = name.lower()
        if name.endswith("bias") or "norm" in lname or "ln" in lname:
            no_decay.append(param)
        else:
            decay.append(param)
    return decay, no_decay


def setup_trainable_params(model, args):
    """Fine-tune the full student, excluding biases and norms from weight decay."""
    for param in model.parameters():
        param.requires_grad = True

    decay, no_decay = split_decay_params(model)
    groups = []
    if decay:
        groups.append({"params": decay, "lr": args.lr, "weight_decay": args.weight_decay})
    if no_decay:
        groups.append({"params": no_decay, "lr": args.lr, "weight_decay": 0.0})

    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Full fine-tuning: {n_trainable:,} trainable parameters")
    return groups


def build_stride_windows(
    data_dct,
    window_size=512,
    stride_size=256,
    source_segment_size=None,
    allowed_chrs=None,
    is_main=True,
    min_start=0,
):
    sample_key = next(iter(data_dct))
    if source_segment_size is None:
        source_segment_size = int(data_dct[sample_key]["llrs"].shape[0])

    coord_to_seg = {}
    chr_to_starts = {}
    for seg_id, item in data_dct.items():
        seq = item["sequence"]
        llrs = item["llrs"]
        if len(seq) != source_segment_size or llrs.shape[0] != source_segment_size:
            continue
        chrom = str(item["chr"])
        if allowed_chrs is not None and chrom not in allowed_chrs:
            continue
        start = int(item["start"])
        coord_to_seg[(chrom, start)] = seg_id
        chr_to_starts.setdefault(chrom, []).append(start)

    def chrom_sort_key(chrom):
        return (0, int(chrom)) if str(chrom).isdigit() else (1, str(chrom))

    records = []
    skipped = 0
    if allowed_chrs is not None:
        missing = set(allowed_chrs) - set(chr_to_starts)
        if missing:
            raise ValueError(f"No complete input segments for chromosomes: {sorted(missing)}")

    for chrom in sorted(chr_to_starts.keys(), key=chrom_sort_key):
        starts = sorted(set(chr_to_starts[chrom]))
        for source_start in starts:
            for offset in range(0, source_segment_size, stride_size):
                win_start = source_start + offset
                # Compare genomic coordinates, not the number of cached windows.
                # Keep the original stride grid and exclude windows spanning the split.
                if win_start < min_start:
                    continue
                cur = win_start
                remaining = int(window_size)
                pieces = []
                ok = True

                while remaining > 0:
                    seg_start = (cur // source_segment_size) * source_segment_size
                    seg_id = coord_to_seg.get((chrom, seg_start))
                    if seg_id is None:
                        ok = False
                        break
                    in_seg = cur - seg_start
                    take = min(remaining, source_segment_size - in_seg)
                    pieces.append((seg_id, int(in_seg), int(in_seg + take)))
                    cur += take
                    remaining -= take

                if ok:
                    records.append(
                        {
                            "win_id": f"{chrom}_{win_start}_{window_size}bp_stride{stride_size}",
                            "chr": chrom,
                            "start": int(win_start),
                            "end": int(win_start + window_size),
                            "pieces": pieces,
                        }
                    )
                else:
                    skipped += 1

    if is_main:
        chr_info = allowed_chrs if allowed_chrs else "All"
        print(
            f"Chromosomes {chr_info}, start >= {min_start:,}: {len(records):,} windows, {skipped:,} gaps skipped"
        )
    return records


class GenomeLLRWindowDataset(Dataset):
    def __init__(self, data_dct, window_records, max_token_length, n_prefix, n_suffix):
        self.data_dct = data_dct
        self.window_records = list(window_records)
        self.max_token_length = int(max_token_length)
        self.n_prefix = int(n_prefix)
        self.n_suffix = int(n_suffix)

    def __len__(self):
        return len(self.window_records)

    def __getitem__(self, idx):
        record = self.window_records[idx]
        seq_parts = []
        llr_parts = []
        for seg_id, start, end in record["pieces"]:
            item = self.data_dct[seg_id]
            seq_parts.append(item["sequence"][start:end])
            llr_parts.append(item["llrs"][start:end].astype(np.float32, copy=False))

        seq = "".join(seq_parts)
        llrs = np.concatenate(llr_parts, axis=0)
        n_nucs = llrs.shape[1]

        parts = []
        if self.n_prefix > 0:
            parts.append(np.zeros((self.n_prefix, n_nucs), dtype=np.float32))
        parts.append(llrs)
        if self.n_suffix > 0:
            parts.append(np.zeros((self.n_suffix, n_nucs), dtype=np.float32))
        padded = np.concatenate(parts, axis=0)

        if padded.shape[0] < self.max_token_length:
            pad = np.zeros((self.max_token_length - padded.shape[0], n_nucs), dtype=np.float32)
            padded = np.concatenate([padded, pad], axis=0)
        elif padded.shape[0] > self.max_token_length:
            padded = padded[: self.max_token_length]

        return {
            "row_id": record["win_id"],
            "sequence": seq,
            "llrs": torch.from_numpy(padded).float(),
        }


def compute_model_llrs(logits, input_ids, nuc_ids):
    log_probs = torch.log_softmax(logits.float(), dim=-1)
    wt_lp = log_probs.gather(-1, input_ids.unsqueeze(-1))
    llrs_full = log_probs - wt_lp
    return llrs_full[:, :, nuc_ids]


def distill_loss(logits, input_ids, target_llrs, nuc_ids, mu_base, mu_target, sig):
    pred_llrs = compute_model_llrs(logits, input_ids, nuc_ids)
    target = target_llrs[:, : pred_llrs.shape[1], :].to(pred_llrs.dtype)

    one_hot_nuc = F.one_hot(input_ids, num_classes=logits.shape[-1])[:, :, nuc_ids].to(pred_llrs.dtype)
    non_wt_mask = 1.0 - one_hot_nuc
    nuc_mask = (input_ids.unsqueeze(-1) == nuc_ids).any(dim=-1)
    finite_mask = torch.isfinite(target)
    loss_mask = finite_mask & (non_wt_mask > 0) & nuc_mask.unsqueeze(-1)

    pred_norm = (pred_llrs - mu_base) / sig
    target_safe = torch.where(finite_mask, target, torch.zeros_like(target))
    target_norm = (target_safe - mu_target) / sig
    sq_error = (pred_norm - target_norm).pow(2)

    loss_mask = loss_mask.to(pred_llrs.dtype)
    valid_count = loss_mask.sum().clamp(min=1.0)
    return (sq_error * loss_mask).sum() / valid_count


def tokenize_batch(tokenizer, sequences, max_token_length, use_lowercase):
    if use_lowercase:
        sequences = [seq.lower() for seq in sequences]
    else:
        sequences = list(sequences)
    return tokenizer(
        sequences,
        padding="max_length",
        truncation=True,
        max_length=max_token_length,
        return_tensors="pt",
        return_attention_mask=False,
        return_token_type_ids=False,
    )


def scalar_mean_for_logging(accelerator, value):
    tensor = torch.tensor([float(value)], device=accelerator.device)
    gathered = accelerator.gather_for_metrics(tensor)
    return float(gathered.mean().item())


def epoch_snapshot_batches(num_batches, grad_accum, interval):
    """Map 1-based local batch numbers to nominal epoch fractions.

    Accelerator shards the loader before we count batches. A short final
    accumulation group still performs an update. Round an odd midpoint up
    to the next optimizer boundary, then start afresh each epoch.
    """
    if not interval:
        return {}
    updates = math.ceil(num_batches / grad_accum)
    if interval == 1:
        return {num_batches: 1.0}
    if interval != 0.5:
        raise ValueError("Supported snapshot intervals are 0, 0.5 and 1 epoch.")
    if updates < 2:
        raise ValueError(
            "Half-epoch snapshots need at least two updates per epoch. "
            "Lower batch_size or grad_accum, or use --save_every_epochs 1."
        )
    midpoint = ((updates + 1) // 2) * grad_accum
    return {midpoint: 0.5, num_batches: 1.0}


@torch.no_grad()
def validate(
    model,
    tokenizer,
    loader,
    accelerator,
    nuc_ids,
    mu_base,
    mu_target,
    sig,
    max_token_length,
    use_lowercase,
    is_main=True,
):
    model.eval()
    total_loss = 0.0
    n_batches = 0

    for batch in tqdm(loader, desc="Validating", disable=not is_main):
        tokens = tokenize_batch(tokenizer, batch["sequence"], max_token_length, use_lowercase)
        input_ids = tokens["input_ids"].to(accelerator.device)
        target_llrs = batch["llrs"].to(accelerator.device)

        outputs = model(input_ids=input_ids, return_dict=True)
        loss = distill_loss(outputs.logits, input_ids, target_llrs, nuc_ids, mu_base, mu_target, sig)
        total_loss += scalar_mean_for_logging(accelerator, loss.detach().item())
        n_batches += 1

    model.train()
    return total_loss / max(n_batches, 1)


def load_data_dict(data_path, is_main=True):
    setup_numpy_pickle_compat()
    if is_main:
        print(f"Loading teacher LLRs from {data_path}")
    with open(data_path, "rb") as f:
        data_dct = pickle.load(f)
    return data_dct


def save_checkpoint(accelerator, model, tokenizer, output_path, metadata):
    """Export weights and tokenizer for scoring. Only rank zero writes files."""
    accelerator.wait_for_everyone()
    unwrapped = accelerator.unwrap_model(model)
    # When torch.compile is enabled, save the underlying Hugging Face model.
    unwrapped = getattr(unwrapped, "_orig_mod", unwrapped)
    if accelerator.is_main_process:
        # PlantCaduceus ties the forward and reverse projections without
        # declaring all aliases to Transformers. Give safetensors independent
        # storage for each key while preserving the live model's weight ties.
        state = unwrapped.state_dict()
        for name, tensor in state.items():
            state[name] = tensor.to("cpu", copy=True).contiguous()
        unwrapped.save_pretrained(output_path, state_dict=state, safe_serialization=True)
        tokenizer.save_pretrained(output_path)
        state_file = Path(output_path) / "distill_state.json"
        state_file.write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    accelerator.wait_for_everyone()


def main(argv=None):
    args = parse_args(argv)
    if args.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    torch.set_float32_matmul_precision("high")

    accelerator = Accelerator(
        mixed_precision=args.mixed_precision,
        gradient_accumulation_steps=args.grad_accum,
        # The schedule is expressed in global updates, not per-process batches.
        step_scheduler_with_optimizer=False,
    )
    device = accelerator.device
    is_main = accelerator.is_main_process
    output_dir = Path(f"{args.output_dir}_chr_{args.chrs.replace(',', '_')}")
    set_all_seeds(args.seed)

    if is_main:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "run_args.json").write_text(
            json.dumps(vars(args), indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        print(f"PlantVEP-Distill-Ath on {device} ({accelerator.num_processes} processes)")
        print(f"Output directory: {output_dir}")

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    model = AutoModelForMaskedLM.from_pretrained(args.model_path, trust_remote_code=True)

    if args.compile:
        model = torch.compile(model)

    nuc_token_ids = detect_nuc_token_ids(tokenizer)
    n_prefix, n_suffix = detect_special_tokens(tokenizer)
    use_lowercase = detect_lowercase(tokenizer)
    nuc_ids = torch.tensor([nuc_token_ids[n] for n in NUC_ORDER], device=device, dtype=torch.long)

    data_dct = load_data_dict(args.data_path, is_main=is_main)
    if not data_dct:
        raise ValueError("The teacher LLR cache is empty.")
    # The first shard may happen to be a trimmed chromosome-end segment.
    source_segment_size = max(item["llrs"].shape[0] for item in data_dct.values())
    max_token_length = args.window_size + n_prefix + n_suffix

    allowed_chrs = None if args.chrs.lower() == "all" else args.chrs.split(",")
    val_allowed_chrs = None if args.val_chrs is None else args.val_chrs.split(",")
    has_validation = val_allowed_chrs is not None

    train_windows = build_stride_windows(
        data_dct=data_dct,
        window_size=args.window_size,
        stride_size=args.stride_size,
        source_segment_size=source_segment_size,
        allowed_chrs=allowed_chrs,
        is_main=is_main,
    )

    if not train_windows:
        raise RuntimeError(f"No complete training windows on chromosomes {args.chrs}.")

    val_windows = []
    if has_validation:
        val_windows = build_stride_windows(
            data_dct=data_dct,
            window_size=args.window_size,
            stride_size=args.stride_size,
            source_segment_size=source_segment_size,
            allowed_chrs=val_allowed_chrs,
            min_start=args.val_start,
            is_main=is_main,
        )
        if not val_windows:
            raise RuntimeError(f"No validation windows on {args.val_chrs} at or beyond {args.val_start}.")

    train_ds = GenomeLLRWindowDataset(data_dct, train_windows, max_token_length, n_prefix, n_suffix)
    val_ds = (
        GenomeLLRWindowDataset(data_dct, val_windows, max_token_length, n_prefix, n_suffix)
        if has_validation
        else None
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=args.num_workers > 0,
        prefetch_factor=2 if args.num_workers > 0 else None,
    )
    val_loader = None
    if has_validation:
        val_loader = DataLoader(
            val_ds,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=torch.cuda.is_available(),
            persistent_workers=args.num_workers > 0,
            prefetch_factor=2 if args.num_workers > 0 else None,
        )

    param_groups = setup_trainable_params(model, args)
    optimizer = AdamW(param_groups, betas=(0.9, 0.999), eps=1e-8)

    train_loader = accelerator.prepare_data_loader(train_loader)
    if has_validation:
        val_loader = accelerator.prepare_data_loader(val_loader)
    max_epochs = args.max_epochs
    effective_batch = args.batch_size * accelerator.num_processes * args.grad_accum
    batches_per_epoch = len(train_loader)
    steps_per_epoch = math.ceil(batches_per_epoch / args.grad_accum)
    total_steps = steps_per_epoch * max_epochs
    snapshot_batches = epoch_snapshot_batches(batches_per_epoch, args.grad_accum, args.save_every_epochs)
    if has_validation and args.eval_steps > total_steps:
        raise ValueError(f"First validation at step {args.eval_steps} exceeds {total_steps} planned updates.")

    def cosine_lr(step):
        if step < args.warmup_steps:
            return step / max(1, args.warmup_steps)
        progress = (step - args.warmup_steps) / max(1, total_steps - args.warmup_steps)
        return 0.01 + 0.99 * 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=cosine_lr)
    model, optimizer, scheduler = accelerator.prepare(model, optimizer, scheduler)

    if is_main:
        logging.basicConfig(
            filename=output_dir / "train.log",
            filemode="w",
            level=logging.INFO,
            format="%(asctime)s - %(message)s",
            force=True,
            encoding="utf-8",
        )
        logging.getLogger().addHandler(logging.StreamHandler())

    def log(message):
        if is_main:
            logger.info(message)

    log(f"Chromosomes={args.chrs}, epochs={max_epochs}, lr={args.lr}, warmup={args.warmup_steps}")
    log(f"Windows={len(train_windows):,}, window={args.window_size}, stride={args.stride_size}")
    log(
        f"Effective batch={effective_batch}, batches/epoch={batches_per_epoch}, "
        f"updates/epoch={steps_per_epoch}, total updates={total_steps}"
    )
    log(f"Checkpoint interval={args.save_every_epochs} epochs, snapshot batches={snapshot_batches}")
    if has_validation:
        log(
            f"Validation chromosomes={args.val_chrs}, start={args.val_start}, "
            f"windows={len(val_windows):,}, eval_steps={args.eval_steps}, "
            f"patience={args.early_stopping_patience}, min_delta={args.early_stopping_min_delta}"
        )

    global_step = 0
    best_val = None
    no_improve = 0
    stop_training = False
    best_dir = output_dir / "best_model"
    final_dir = output_dir / "final_model" if has_validation else output_dir
    run_info = {
        "chromosomes": args.chrs,
        "val_chromosomes": args.val_chrs,
        "val_start": args.val_start,
        "eval_steps": args.eval_steps,
        "train_windows": len(train_windows),
        "val_windows": len(val_windows),
        "max_epochs": max_epochs,
        "save_every_epochs": args.save_every_epochs,
        "batches_per_epoch": batches_per_epoch,
        "steps_per_epoch": steps_per_epoch,
        "effective_batch_size": effective_batch,
    }

    def export(path, kind, **extra):
        metadata = {
            **run_info,
            "kind": kind,
            "epoch": (epoch - 1) + n_batches / batches_per_epoch,
            "batch_idx": n_batches - 1,
            "global_step": global_step,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "train_loss": epoch_loss / n_batches,
            "best_val_loss": best_val,
            "stopped_early": stop_training,
            **extra,
        }
        save_checkpoint(accelerator, model, tokenizer, path, metadata)
        log(f"Saved {kind} at step {global_step}: {path}")

    start_time = time.monotonic()
    for epoch in range(1, max_epochs + 1):
        epoch_loss = 0.0
        model.train()
        pbar = tqdm(train_loader, desc=f"Training epoch {epoch}/{max_epochs}", disable=not is_main)
        for n_batches, batch in enumerate(pbar, start=1):
            updated = False
            with accelerator.accumulate(model):
                tokens = tokenize_batch(tokenizer, batch["sequence"], max_token_length, use_lowercase)
                input_ids = tokens["input_ids"].to(device)
                target_llrs = batch["llrs"].to(device)
                outputs = model(input_ids=input_ids, return_dict=True)
                loss = distill_loss(
                    outputs.logits, input_ids, target_llrs, nuc_ids, args.mu_base, args.mu_target, args.sig
                )
                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    updated = not accelerator.optimizer_step_was_skipped
                    if updated:
                        scheduler.step()
                        global_step += 1
                    optimizer.zero_grad(set_to_none=True)

            epoch_loss += scalar_mean_for_logging(accelerator, loss.detach().item())
            if is_main:
                pbar.set_postfix(loss=f"{epoch_loss / n_batches:.4f}", step=global_step)
            if updated and args.log_freq > 0 and global_step % args.log_freq == 0:
                log(
                    f"Epoch {epoch}, step {global_step}: loss={epoch_loss / n_batches:.4f}, "
                    f"lr={optimizer.param_groups[0]['lr']:.2e}"
                )

            if n_batches in snapshot_batches:
                target_epoch = (epoch - 1) + snapshot_batches[n_batches]
                export(
                    output_dir / "checkpoints" / f"epoch_{target_epoch:.1f}",
                    "periodic",
                    target_epoch=target_epoch,
                )

            if has_validation and updated and global_step % args.eval_steps == 0:
                val_loss = validate(
                    model,
                    tokenizer,
                    val_loader,
                    accelerator,
                    nuc_ids,
                    args.mu_base,
                    args.mu_target,
                    args.sig,
                    max_token_length,
                    use_lowercase,
                    is_main,
                )
                if not math.isfinite(val_loss):
                    raise ValueError(f"Non-finite validation loss at step {global_step}.")
                log(f"Validation step {global_step}: loss={val_loss:.6f}")
                if best_val is None or val_loss < best_val - args.early_stopping_min_delta:
                    best_val = val_loss
                    no_improve = 0
                    export(best_dir, "best", val_loss=val_loss)
                else:
                    no_improve += 1
                    log(f"Validation checks without improvement: {no_improve}")
                    if args.early_stopping_patience and no_improve >= args.early_stopping_patience:
                        stop_training = True
                        log(f"Early stopping at step {global_step}")
                        break

        log(f"Epoch {epoch}: mean training loss={epoch_loss / n_batches:.6f}, step={global_step}")
        if stop_training:
            break

    # Preserve the existing final export for callers that load the run directory.
    # Selection by enrichment is a separate analysis of the periodic snapshots.
    export(final_dir, "final")
    log(f"Finished in {time.monotonic() - start_time:.1f} s")


if __name__ == "__main__":
    main()
