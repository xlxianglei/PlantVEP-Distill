#!/usr/bin/env python3
"""
train_plantcaduceus_ablation.py

Ablation study script supporting training on selected chromosome combinations,
optional validation, step-based validation, and early stopping.
Hyperparameters are defined in the script and can be overridden via command-line
arguments; no JSON configuration is required.
Use --chrs to specify the chromosome combination for training.
"""

import argparse
import json
import logging
import math
import os
import pickle
import random
import shutil
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from accelerate import Accelerator
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoModelForMaskedLM, AutoTokenizer


NUC_ORDER = ["A", "C", "G", "T"]
REPO = os.environ.get('PLANTVEP_REPO_ROOT', '/root/private_data/xlxiang/PlantVEP_Distill')
DEFAULT_DATA_PATH = os.environ.get("PLANTVEP_ATH_TOP4_Q75", REPO + r'/huggingface/Ath/unmask_llr/Q75_k4_ath_512bp/Q75_k4_llrs.pkl')
DEFAULT_MODEL_PATH = "/autodl-fs/data/xlxiang/PlantCaduceus_l28"
DEFAULT_OUTPUT_DIR = os.environ.get("PLANTVEP_ATH_TRAIN_OUTPUT", REPO + r'/temp/ath_train_outputs/PlantVEP-Distill-Ath')


def parse_args():
    parser = argparse.ArgumentParser(description="Ablation study for PlantCaduceus_l28 co-distillation.")
    
    # Basic path and device settings
    parser.add_argument("--gpu", type=str, default=None, help="GPU for single-GPU mode")
    parser.add_argument("--model_path", type=str, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--data_path", type=str, default=DEFAULT_DATA_PATH)
    parser.add_argument("--output_dir", type=str, default=DEFAULT_OUTPUT_DIR)
    
    # Core: chromosome filtering for ablation studies
    parser.add_argument("--chrs", type=str, default="all", 
                        help="Chromosomes for training, separated by commas, e.g. '1', '1,2', '1,2,3', or 'all'")

    # Training hyperparameters (integrated from the original JSON configuration)
    parser.add_argument("--seed", type=int, default=113, help="Global random seed")
    parser.add_argument("--lr", type=float, default=2e-4, help="Base learning rate")
    parser.add_argument("--warmup_steps", type=int, default=1000, help="Number of learning rate warmup steps")
    parser.add_argument("--weight_decay", type=float, default=0.01, help="Weight decay")
    parser.add_argument("--head_lr_mult", type=float, default=1.0, help="LM head learning rate multiplier")
    
    # Window construction settings
    parser.add_argument("--window_size", type=int, default=512, help="Training window size")
    parser.add_argument("--stride_size", type=int, default=256, help="Window stride")
    
    # LLR loss normalization parameters
    parser.add_argument("--mu_base", type=float, default=-3.147299, help="Mean baseline for predicted LLRs")
    parser.add_argument("--mu_target", type=float, default=-2.736050, help="Mean baseline for target LLRs")
    parser.add_argument("--sig", type=float, default=2.801774, help="Standard deviation for LLR normalization")
    
    # Training workflow controls
    parser.add_argument("--max_epochs", type=int, default=3, help="Maximum number of training epochs")
    parser.add_argument("--val_chrs", type=str, default=None, help="Validation chromosomes, separated by commas; validation is disabled if omitted")
    parser.add_argument("--eval_steps", type=int, default=0, help="Validation interval in optimizer steps; 0 disables step-based validation")
    parser.add_argument("--early_stopping_patience", type=int, default=0, help="Consecutive validations without loss improvement before early stopping; 0 disables early stopping")
    parser.add_argument("--early_stopping_min_delta", type=float, default=0.0, help="Minimum validation loss decrease required to count as an improvement")

    # Hardware and acceleration settings
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--grad_accum", type=int, default=1)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--mixed_precision", type=str, default="bf16", choices=["no", "fp16", "bf16"])
    parser.add_argument("--compile", action="store_true", help="Enable torch.compile")
    parser.add_argument("--log_freq", type=int, default=100, help="Logging frequency (in steps)")

    return parser.parse_args()


def set_all_seeds(seed):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def setup_numpy_pickle_compat():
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
        raise ValueError(f"Incomplete nucleotide token set: {nuc_token_ids}")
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
    """Fine-tune all model parameters by default."""
    for param in model.parameters():
        param.requires_grad = True
        
    decay, no_decay = split_decay_params(model)
    groups = []
    if decay:
        groups.append({"params": decay, "lr": args.lr, "weight_decay": args.weight_decay})
    if no_decay:
        groups.append({"params": no_decay, "lr": args.lr, "weight_decay": 0.0})
        
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"📊 Full finetune mode: {n_trainable:,} parameters trainable")
    return groups


def build_stride_windows(data_dct, window_size=512, stride_size=256, source_segment_size=None, allowed_chrs=None, is_main=True):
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
        start = int(item["start"])
        coord_to_seg[(chrom, start)] = seg_id
        chr_to_starts.setdefault(chrom, []).append(start)

    def chrom_sort_key(chrom):
        return (0, int(chrom)) if str(chrom).isdigit() else (1, str(chrom))

    records = []
    skipped = 0
    filtered_out = 0
    
    for chrom in sorted(chr_to_starts.keys(), key=chrom_sort_key):
        # Core: chromosome filtering logic
        if allowed_chrs is not None and chrom not in allowed_chrs:
            filtered_out += len(chr_to_starts[chrom])
            continue
            
        starts = sorted(set(chr_to_starts[chrom]))
        for source_start in starts:
            for offset in range(0, source_segment_size, stride_size):
                win_start = source_start + offset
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
                    records.append({
                        "win_id": f"{chrom}_{win_start}_{window_size}bp_stride{stride_size}",
                        "chr": chrom,
                        "start": int(win_start),
                        "end": int(win_start + window_size),
                        "pieces": pieces,
                    })
                else:
                    skipped += 1

    if is_main:
        chr_info = allowed_chrs if allowed_chrs else "All"
        print(f"🔧 Building sliding windows (Chrs: {chr_info}): extracted {len(records):,}, skipped {skipped:,} across gaps, and filtered out {filtered_out:,} segments")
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
            padded = padded[:self.max_token_length]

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
    target = target_llrs[:, :pred_llrs.shape[1], :].to(pred_llrs.dtype)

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


def train_one_epoch(model, tokenizer, loader, optimizer, scheduler, accelerator, nuc_ids,
                    mu_base, mu_target, sig, max_token_length, use_lowercase,
                    log_freq=100, is_main=True):
    model.train()
    total_loss = 0.0
    n_batches = 0
    global_step = 0

    for batch_idx, batch in enumerate(tqdm(loader, desc="Training", disable=not is_main)):
        with accelerator.accumulate(model):
            tokens = tokenize_batch(tokenizer, batch["sequence"], max_token_length, use_lowercase)
            input_ids = tokens["input_ids"].to(accelerator.device)
            target_llrs = batch["llrs"].to(accelerator.device)

            outputs = model(input_ids=input_ids, return_dict=True)
            loss = distill_loss(outputs.logits, input_ids, target_llrs, nuc_ids, mu_base, mu_target, sig)
            accelerator.backward(loss)

            if accelerator.sync_gradients:
                accelerator.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

        loss_value = scalar_mean_for_logging(accelerator, loss.detach().item())
        total_loss += loss_value
        n_batches += 1

        if is_main and log_freq > 0 and batch_idx > 0 and batch_idx % log_freq == 0:
            lr = optimizer.param_groups[0]["lr"]
            logging.info(f"  [batch {batch_idx} | step {global_step}] train_loss={total_loss / n_batches:.4f}  lr={lr:.2e}")

    return total_loss / max(n_batches, 1), global_step


@torch.no_grad()
def validate(model, tokenizer, loader, accelerator, nuc_ids, mu_base, mu_target, sig,
             max_token_length, use_lowercase, is_main=True):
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
        print(f"📥 Loading LLR data: {data_path}")
    with open(data_path, "rb") as f:
        data_dct = pickle.load(f)
    return data_dct


def save_checkpoint(accelerator, model, tokenizer, output_path, state_dict):
    unwrapped = accelerator.unwrap_model(model)
    os.makedirs(output_path, exist_ok=True)
    unwrapped.save_pretrained(
        output_path,
        is_main_process=accelerator.is_main_process,
        save_function=accelerator.save,
    )
    if accelerator.is_main_process:
        tokenizer.save_pretrained(output_path)
        state_file = os.path.join(output_path, "distill_state.json")
        with open(state_file, "w") as f:
            json.dump(state_dict, f, indent=2, ensure_ascii=False)


def main():
    args = parse_args()
    if args.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    torch.set_float32_matmul_precision("high")

    accelerator = Accelerator(
        mixed_precision=args.mixed_precision,
        gradient_accumulation_steps=args.grad_accum,
    )
    device = accelerator.device
    is_main = accelerator.is_main_process

    # Dynamically append a chromosome identifier to the output directory
    chr_suffix = "all" if args.chrs.lower() == "all" else args.chrs.replace(",", "_")
    output_dir = f"{args.output_dir}_chr_{chr_suffix}"

    set_all_seeds(args.seed)

    if is_main:
        os.makedirs(output_dir, exist_ok=True)
        # Save runtime args as a dictionary instead of the original config.json record
        args_dict = vars(args)
        with open(os.path.join(output_dir, "run_args.json"), "w") as f:
            json.dump(args_dict, f, indent=2, ensure_ascii=False)
            
        print(f"🚀 Ablation Study -> Device: {device}, CPUs: {accelerator.num_processes}")
        print(f"📁 Output Dir: {output_dir}")

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    model = AutoModelForMaskedLM.from_pretrained(args.model_path, trust_remote_code=True)

    if args.compile:
        model = torch.compile(model)

    nuc_token_ids = detect_nuc_token_ids(tokenizer)
    n_prefix, n_suffix = detect_special_tokens(tokenizer)
    use_lowercase = detect_lowercase(tokenizer)
    nuc_ids = torch.tensor([nuc_token_ids[n] for n in NUC_ORDER], device=device, dtype=torch.long)

    data_dct = load_data_dict(args.data_path, is_main=is_main)
    seg_ids = list(data_dct.keys())
    source_segment_size = int(data_dct[seg_ids[0]]["llrs"].shape[0])
    
    max_token_length = args.window_size + n_prefix + n_suffix

    # Parse the requested chromosomes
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
        raise RuntimeError(f"No trainable windows found for the specified chromosomes ({args.chrs}); check the data.")

    val_windows = []
    if has_validation:
        train_chr_set = set(allowed_chrs or [])
        val_chr_set = set(val_allowed_chrs or [])
        overlap = sorted(train_chr_set & val_chr_set)
        if overlap:
            raise RuntimeError(f"Training and validation chromosomes overlap: {overlap}")
        val_windows = build_stride_windows(
            data_dct=data_dct,
            window_size=args.window_size,
            stride_size=args.stride_size,
            source_segment_size=source_segment_size,
            allowed_chrs=val_allowed_chrs,
            is_main=is_main,
        )
        if not val_windows:
            raise RuntimeError(f"No validation windows found for the specified chromosomes ({args.val_chrs}); check the data.")

    train_ds = GenomeLLRWindowDataset(data_dct, train_windows, max_token_length, n_prefix, n_suffix)
    val_ds = GenomeLLRWindowDataset(data_dct, val_windows, max_token_length, n_prefix, n_suffix) if has_validation else None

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

    max_epochs = max(1, int(args.max_epochs))
    effective_batch = args.batch_size * accelerator.num_processes * args.grad_accum
    steps_per_epoch = math.ceil(len(train_ds) / max(effective_batch, 1))
    steps_per_epoch = math.ceil(steps_per_epoch / max(args.grad_accum, 1))
    total_steps = max(steps_per_epoch * max_epochs, 1)

    def cosine_lr(step):
        if step < args.warmup_steps:
            return step / max(1, args.warmup_steps)
        progress = (step - args.warmup_steps) / max(1, total_steps - args.warmup_steps)
        return 0.01 + 0.99 * 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=cosine_lr)

    if has_validation:
        model, optimizer, train_loader, val_loader, scheduler = accelerator.prepare(
            model, optimizer, train_loader, val_loader, scheduler
        )
    else:
        model, optimizer, train_loader, scheduler = accelerator.prepare(
            model, optimizer, train_loader, scheduler
        )

    if is_main:
        log_path = os.path.join(output_dir, "train.log")
        logging.basicConfig(filename=log_path, filemode="w", level=logging.INFO, format="%(asctime)s - %(message)s", force=True)
        logging.getLogger().addHandler(logging.StreamHandler())

    def log(message):
        if is_main:
            logging.info(message)

    log("=" * 80)
    log(f"🚀 Starting ablation study: chromosome combination [{args.chrs}]")
    log(f"   LR={args.lr}, Warmup={args.warmup_steps}, WinSize={args.window_size}, Stride={args.stride_size}")
    log(f"   output_dir={output_dir}")
    log(f"   max_epochs={max_epochs}, total_steps={total_steps}, batch_size={effective_batch} (Effective)")
    log(f"   train_windows={len(train_windows):,}")
    if has_validation:
        log(f"   val_chrs={args.val_chrs}, val_windows={len(val_windows):,}, eval_steps={args.eval_steps}")
        log(f"   early_stopping_patience={args.early_stopping_patience}, min_delta={args.early_stopping_min_delta}")
    else:
        log("❗ Settings: no validation set or early stopping")
    log("=" * 80)

    t0 = time.time()
    global_step = 0
    best_val = float("inf")
    no_improve = 0
    stop_training = False
    last_train_loss = float("nan")
    best_dir = os.path.join(output_dir, "best_model")
    final_dir = os.path.join(output_dir, "final_model") if has_validation else output_dir

    for epoch in range(1, max_epochs + 1):
        epoch_t0 = time.time()
        epoch_loss = 0.0
        n_batches = 0
        model.train()

        pbar = tqdm(train_loader, desc=f"Training epoch {epoch}/{max_epochs}", disable=not is_main)
        for batch_idx, batch in enumerate(pbar):
            with accelerator.accumulate(model):
                tokens = tokenize_batch(tokenizer, batch["sequence"], max_token_length, use_lowercase)
                input_ids = tokens["input_ids"].to(accelerator.device)
                target_llrs = batch["llrs"].to(accelerator.device)

                outputs = model(input_ids=input_ids, return_dict=True)
                loss = distill_loss(outputs.logits, input_ids, target_llrs, nuc_ids, args.mu_base, args.mu_target, args.sig)
                accelerator.backward(loss)

                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                    global_step += 1

            loss_value = scalar_mean_for_logging(accelerator, loss.detach().item())
            epoch_loss += loss_value
            n_batches += 1
            last_train_loss = epoch_loss / max(n_batches, 1)

            if is_main:
                pbar.set_postfix(loss=f"{last_train_loss:.4f}", step=global_step)

            if is_main and args.log_freq > 0 and batch_idx > 0 and batch_idx % args.log_freq == 0:
                lr = optimizer.param_groups[0]["lr"]
                log(f"  [epoch {epoch} batch {batch_idx} | step {global_step}] train_loss={last_train_loss:.4f}  lr={lr:.2e}")

            if (
                has_validation
                and accelerator.sync_gradients
                and args.eval_steps > 0
                and global_step > 0
                and global_step % args.eval_steps == 0
            ):
                val_loss = validate(
                    model=model,
                    tokenizer=tokenizer,
                    loader=val_loader,
                    accelerator=accelerator,
                    nuc_ids=nuc_ids,
                    mu_base=args.mu_base,
                    mu_target=args.mu_target,
                    sig=args.sig,
                    max_token_length=max_token_length,
                    use_lowercase=use_lowercase,
                    is_main=is_main,
                )
                log(
                    f"  [eval step {global_step} | epoch {epoch} batch {batch_idx}] "
                    f"train_loss={last_train_loss:.5f}  val_loss={val_loss:.5f}  best_val={best_val:.5f}"
                )

                if val_loss < best_val - args.early_stopping_min_delta:
                    best_val = val_loss
                    no_improve = 0
                    save_checkpoint(
                        accelerator,
                        model,
                        tokenizer,
                        best_dir,
                        {
                            "chromosomes": args.chrs,
                            "val_chromosomes": args.val_chrs,
                            "epoch": epoch,
                            "batch_idx": batch_idx,
                            "global_step": global_step,
                            "train_loss": last_train_loss,
                            "val_loss": val_loss,
                            "best_val_loss": best_val,
                            "train_windows": len(train_windows),
                            "val_windows": len(val_windows),
                            "max_epochs": max_epochs,
                            "eval_steps": args.eval_steps,
                        },
                    )
                    accelerator.wait_for_everyone()
                    log(f"  ✅ Saved best model: {best_dir}")
                else:
                    if epoch == 1:
                        log("  Validation did not improve, but epoch 1 is incomplete; skipping the early-stopping increment")
                    else:
                        no_improve += 1
                        log(f"  no_improve={no_improve}/{args.early_stopping_patience}")
                        if args.early_stopping_patience > 0 and no_improve >= args.early_stopping_patience:
                            stop_training = True
                            log(f"⏹ Early stopping at step={global_step}, best_val={best_val:.5f}")
                            break

        elapsed_epoch = time.time() - epoch_t0
        log(f"🏁 Epoch {epoch}/{max_epochs} complete: train_loss={last_train_loss:.5f}  step={global_step}  elapsed={elapsed_epoch:.0f}s")

        if stop_training:
            break

    elapsed = time.time() - t0
    log(f"🏁 Training complete: train_loss={last_train_loss:.5f}  step={global_step}  total_elapsed={elapsed:.0f}s")
    if has_validation:
        log(f"   best_val_loss={best_val:.5f}, best_model={best_dir}")

    save_checkpoint(
        accelerator,
        model,
        tokenizer,
        final_dir,
        {
            "chromosomes": args.chrs,
            "val_chromosomes": args.val_chrs,
            "global_step": global_step,
            "train_loss": last_train_loss,
            "best_val_loss": None if best_val == float("inf") else best_val,
            "train_windows": len(train_windows),
            "val_windows": len(val_windows),
            "max_epochs": max_epochs,
            "stopped_early": stop_training,
        },
    )
    accelerator.wait_for_everyone()
    log(f"💾 Final model saved to → {final_dir}")

if __name__ == "__main__":
    main()