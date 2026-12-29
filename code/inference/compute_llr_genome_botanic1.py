#!/usr/bin/env python3
"""
compute_llr_genome_botanic1.py

Compute genome-wide LLR for Arabidopsis using Botanic1-S (318M, BiMamba2,
single-nucleotide tokenizer).
Uses non-overlapping 8192bp windows and supports multi-GPU execution with
accelerate. Adapted from compute_llr_genome_planthelixseek.py, using the same
"unmasked single-forward" convention as the existing 18 score columns:

    log_probs = log_softmax(logits, dim=-1)      # Full vocabulary
    LLR[i, alt] = log P(alt | context) - log P(ref_i | context)

⚠️ Convention: Botanic1's official zero_shot_llr.py uses masked-marginal scoring
(a forward pass after masking each variant), which is infeasible for dense
whole-genome tensors. This script instead uses an unmasked single forward pass
to match the scale of the existing teachers; therefore, this column **must not**
be directly compared with the AUROC 0.711 reported in the paper.

Usage:
  python compute_llr_genome_botanic1.py --model_path <path> --probe
  python compute_llr_genome_botanic1.py --model_path <path> --gpu 0 --self_test
  python compute_llr_genome_botanic1.py --model_path <path> --gpu 0 \
      --batch_size 1 --chromosomes 1 --limit_segments 4 \
      --output_dir /tmp/bot1_smoke
  python compute_llr_genome_botanic1.py --model_path <path> --gpu 0 \
      --batch_size 1 > bot1_llr.log 2>&1 &
"""

import argparse
import gc
import os
import pickle
import shutil
import sys
import time
from datetime import timedelta
from pathlib import Path

import numpy as np
import torch
from pyfaidx import Fasta
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

NUC_ORDER = ['A', 'C', 'G', 'T']

DEFAULT_MODEL = '/root/private_data/xlxiang/MTEDF/huggingface/Botanic1-S'
DEFAULT_GENOME = ('/root/private_data/xlxiang/MTEDF/huggingface/'
                  'mtedf-arabidopsis-vep/reference_genome/'
                  'TAIR10_Arabidopsis_thaliana.fa')
DEFAULT_OUTDIR = ('/root/private_data/xlxiang/MTEDF/github/experiments/'
                  'arabidopsis_vep/results/Botanic1-S_ath_8192bp')

# Whitelist of root directories permitted for writes (absolute paths with trailing separators)
ALLOWED_OUTPUT_ROOTS = (
    '/root/private_data/xlxiang/MTEDF/',
    '/tmp/',
)


def resolve_out_dir(user_dir):
    """Validate and create the output directory, returning the resolved Path.

    user_dir comes from --output_dir. It must be absolute, contain no '..', and
    resolve to a location within ALLOWED_OUTPUT_ROOTS.
    """
    if '..' in Path(user_dir).parts:
        raise ValueError("Output directory must not contain '..': %r" % user_dir)
    p = Path(user_dir)
    if not p.is_absolute():
        raise ValueError("Output directory must be absolute: %r" % user_dir)
    real = p.resolve()
    real_s = str(real) + os.sep
    if not any(real_s.startswith(root) for root in ALLOWED_OUTPUT_ROOTS):
        raise ValueError("Output directory is outside the allowed roots: %s" % real)
    real.mkdir(parents=True, exist_ok=True)
    return real


def out_file(out_dir, filename):
    """Resolve a plain filename under the validated out_dir, rejecting directory components."""
    name = str(filename)
    if name != os.path.basename(name) or name in ("", ".", ".."):
        raise ValueError("Invalid output filename: %r" % name)
    target = out_dir / name
    if target.parent != out_dir:
        raise ValueError("Refusing to write outside out_dir: %s" % target)
    return target


def parse_args():
    p = argparse.ArgumentParser(
        description="Genome-wide LLR with Botanic1-S (8192bp, non-overlapping)")
    p.add_argument('--genome_fasta', type=str, default=DEFAULT_GENOME)
    p.add_argument('--model_path', type=str, default=DEFAULT_MODEL)
    p.add_argument('--output_dir', type=str, default=DEFAULT_OUTDIR)
    p.add_argument('--window_size', type=int, default=8192)
    p.add_argument('--stride', type=int, default=8192,
                   help="Downstream ensemble assumes non-overlapping windows; keep == window_size")
    p.add_argument('--batch_size', type=int, default=1,
                   help="Batch size per GPU (8192bp context; start with 1 on 24GB)")
    p.add_argument('--num_workers', type=int, default=4)
    p.add_argument('--gpu', type=str, default=None)
    p.add_argument('--chromosomes', type=str, default='1,2,3,4,5')
    p.add_argument('--max_n_ratio', type=float, default=0.8)
    p.add_argument('--precision', type=str, default='fp32',
                   choices=['fp32', 'fp16', 'bf16'],
                   help="The official Botanic1 implementation uses fp32 only; mixed precision is disabled by default")
    p.add_argument('--limit_segments', type=int, default=None)
    p.add_argument('--probe', action='store_true',
                   help="Load the model only and print architecture/tokenizer diagnostics")
    p.add_argument('--self_test', action='store_true',
                   help="Numerical assertions on a short sequence + 8192bp throughput benchmark")
    return p.parse_args()


_fasta_cache = {}


def _get_fasta_handle(fasta_path):
    key = (os.getpid(), str(Path(fasta_path).resolve()))
    if key not in _fasta_cache:
        _fasta_cache[key] = Fasta(key[1], as_raw=True,
                                  sequence_always_upper=True, rebuild=False)
    return _fasta_cache[key]


def normalize_dna_sequence(sequence):
    return "".join(b if b in "ACGTN" else "N" for b in sequence.upper())


# ============================================================================
# Model / tokenizer loading
# ============================================================================
def _patch_dynamic_module_cache(model_path, is_main=True):
    """Synchronize all .py files from the local model directory into the
    trust_remote_code dynamic module cache.

    transformers' get_relative_import_files only parses relative modules directly
    imported by the entry module; indirect dependencies are not copied, causing
    FileNotFoundError during loading. Idempotent.
    """
    try:
        from transformers.utils import HF_MODULES_CACHE
    except Exception:
        HF_MODULES_CACHE = os.path.expanduser("~/.cache/huggingface/modules")

    src = Path(model_path)
    if not src.is_dir():
        return
    py_files = sorted(src.glob("*.py"))
    if not py_files:
        return

    dst = Path(HF_MODULES_CACHE) / "transformers_modules" / src.name
    dst.mkdir(parents=True, exist_ok=True)
    (dst / "__init__.py").touch(exist_ok=True)

    copied = []
    for f in py_files:
        target = dst / f.name
        if (not target.exists()) or target.stat().st_size != f.stat().st_size:
            shutil.copy2(f, target)
            copied.append(f.name)
    if copied and is_main:
        print("🔧 Synchronized dynamic module cache %s: %s" % (dst, ', '.join(copied)))


def _load_model_and_tokenizer(model_path, is_main=True, probe=False):
    import transformers

    tokenizer = transformers.AutoTokenizer.from_pretrained(
        model_path, trust_remote_code=True)
    _patch_dynamic_module_cache(model_path, is_main)

    model = None
    errs = []
    for cls_name in ("Botanic1ForMaskedLM", "AutoModelForMaskedLM", "AutoModel"):
        cls = getattr(transformers, cls_name, None)
        if cls is None:
            continue
        try:
            model = cls.from_pretrained(model_path, trust_remote_code=True)
            if is_main:
                print("✅ Loaded successfully with %s" % cls_name)
            break
        except Exception as e:                       # noqa: BLE001
            errs.append("%s: %s: %s" % (cls_name, type(e).__name__, str(e)[:180]))
            if is_main:
                print("⚠️  %s failed: %s" % (cls_name, type(e).__name__))
    if model is None:
        raise RuntimeError("Model loading failed:\n  " + "\n  ".join(errs))

    model.eval()
    if is_main:
        n = sum(p.numel() for p in model.parameters())
        print("✅ Parameters: {:,}".format(n))
        print("✅ Weight dtype: %s" % next(model.parameters()).dtype)

    if probe:
        _probe_report(model, tokenizer)
    return tokenizer, model


def _probe_report(model, tokenizer):
    print("\n" + "=" * 60)
    print("PROBE: tokenizer")
    print("=" * 60)
    vocab = tokenizer.get_vocab()
    print("Vocabulary size: %d" % len(vocab))
    print("Vocabulary contents: %s" % sorted(vocab.items(), key=lambda kv: kv[1]))
    print("all_special_tokens: %s" % tokenizer.all_special_tokens)
    for s in ["ACGT", "acgt"]:
        ws = tokenizer.encode(s, add_special_tokens=True)
        wo = tokenizer.encode(s, add_special_tokens=False)
        print("encode(%r): with_sp=%s %s" % (s, ws, tokenizer.convert_ids_to_tokens(ws)))
        print("            without_sp=%s %s" % (wo, tokenizer.convert_ids_to_tokens(wo)))

    print("\n" + "=" * 60)
    print("PROBE: model architecture")
    print("=" * 60)
    names = [n for n, _ in model.named_modules()]
    print("Top-level modules: %s" % [n for n in names if '.' not in n])
    for kw in ("head", "lm", "logit", "score", "embed"):
        hit = [n for n in names if kw in n.lower()][:12]
        if hit:
            print("  Containing %r: %s" % (kw, hit))
    print("Public methods: %s" % [m for m in dir(model)
                            if not m.startswith('_')
                            and callable(getattr(model, m, None))][:40])

    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(dev)
    ids = tokenizer.encode("ACGTACGTACGT", add_special_tokens=True)
    print("\nTrial forward input_ids=%s len=%d" % (ids, len(ids)))
    with torch.inference_mode():
        try:
            out = model(input_ids=torch.tensor([ids], device=dev))
            print("forward OK, output type: %s" % type(out).__name__)
            if getattr(out, "logits", None) is not None:
                print("  logits shape: %s" % (tuple(out.logits.shape),))
            elif isinstance(out, dict):
                print("  dict keys: %s" % list(out.keys()))
            else:
                print("  Fields: %s" % [a for a in dir(out) if not a.startswith('_')][:25])
        except Exception as e:                       # noqa: BLE001
            print("forward failed: %s %s" % (type(e).__name__, str(e)[:400]))
    print("\nPROBE complete. Use this to confirm forward_logits / prefix-suffix slicing.")


def forward_logits(model, input_ids):
    """Return vocabulary logits. Supports dataclass, dict, and hidden-state-only outputs."""
    out = model(input_ids=input_ids)
    if getattr(out, "logits", None) is not None:
        return out.logits
    if isinstance(out, dict) and out.get("logits") is not None:
        return out["logits"]
    for attr in ("lm_head", "score", "decoder"):
        head = getattr(model, attr, None)
        if head is not None:
            hidden = getattr(out, "last_hidden_state", None)
            if hidden is None and isinstance(out, dict):
                hidden = out.get("last_hidden_state")
            if hidden is not None:
                return head(hidden)
    raise RuntimeError("Could not obtain logits — run --probe first to determine how to access the LM head")


def inspect_tokenizer(tokenizer, is_main=True):
    vocab = tokenizer.get_vocab()
    nuc_token_ids = {}
    for nuc in NUC_ORDER:
        for cand in [nuc, nuc.lower(), "▁" + nuc, "▁" + nuc.lower()]:
            if cand in vocab:
                nuc_token_ids[nuc] = vocab[cand]
                break
    if len(nuc_token_ids) < 4:
        for nuc in NUC_ORDER:
            if nuc not in nuc_token_ids:
                for trial in [nuc, nuc.lower()]:
                    enc = tokenizer.encode(trial, add_special_tokens=False)
                    if len(enc) == 1:
                        nuc_token_ids[nuc] = enc[0]
                        break
    assert len(nuc_token_ids) == 4, "Incomplete nucleotide tokens: %s" % nuc_token_ids
    if is_main:
        print("✅ Nucleotide tokens: %s" % nuc_token_ids)
    return nuc_token_ids


def detect_lowercase(tokenizer):
    vocab = tokenizer.get_vocab()
    return ('a' in vocab or 'c' in vocab) and not ('A' in vocab or 'C' in vocab)


def detect_special_tokens(tokenizer, use_lowercase=False, is_main=True):
    """Detect prefix/suffix token counts introduced by add_special_tokens=True (verified token by token)."""
    test_seq = "acgt" if use_lowercase else "ACGT"
    toks = tokenizer.convert_ids_to_tokens(
        tokenizer.encode(test_seq, add_special_tokens=True))
    without_sp = tokenizer.encode(test_seq, add_special_tokens=False)
    specials = set(tokenizer.all_special_tokens)

    n_prefix = 0
    for t in toks:
        if t in specials:
            n_prefix += 1
        else:
            break
    n_suffix = 0
    for t in reversed(toks):
        if t in specials:
            n_suffix += 1
        else:
            break
    if is_main:
        print("🔍 Special tokens: prefix=%d, suffix=%d (with_sp=%s, without_sp=%d tokens)"
              % (n_prefix, n_suffix, toks, len(without_sp)))
    return n_prefix, n_suffix


# ============================================================================
# Segment construction (matches existing teachers: slide the final short segment backward to fill it; no zero-padding)
# ============================================================================
def build_segments(fasta_path, window_size, stride, max_n_ratio, chromosomes=None):
    fasta = Fasta(fasta_path, as_raw=True, sequence_always_upper=True,
                  rebuild=False)
    chr_names = list(fasta.keys())
    if chromosomes:
        chr_list = [c.strip() for c in chromosomes.split(',')]
        chr_names = [c for c in chr_names if c in chr_list]
        if not chr_names:
            print("❌ Specified chromosomes were not found in the FASTA")
            sys.exit(1)

    segments, genome_info = [], {}
    for chr_name in chr_names:
        chr_len = len(fasta[chr_name])
        genome_info[chr_name] = chr_len
        start = 0
        while start < chr_len:
            end = min(start + window_size, chr_len)
            is_last_pad, overlap_len = False, 0
            if end - start < window_size:
                if chr_len < window_size:
                    break
                pad_start = chr_len - window_size
                overlap_len = start - pad_start
                start, end, is_last_pad = pad_start, chr_len, True
            seq = fasta[chr_name][start:end]
            n_count = seq.count('N') + seq.count('n')
            if n_count <= len(seq) * max_n_ratio:
                if is_last_pad:
                    segments.append(("%s_%d_pad" % (chr_name, start), chr_name,
                                     start, end, overlap_len))
                else:
                    segments.append(("%s_%d" % (chr_name, start), chr_name,
                                     start, end, 0))
            if is_last_pad:
                break
            start += stride
    fasta.close()
    return segments, genome_info


class GenomeLLRDataset(Dataset):
    def __init__(self, fasta_path, tokenizer, segments, lowercase=False,
                 num_special_tokens=0):
        self.fasta_path = str(Path(fasta_path).resolve())
        self.tokenizer = tokenizer
        self.segments = segments
        self.lowercase = lowercase
        self.num_special_tokens = num_special_tokens

    def __len__(self):
        return len(self.segments)

    def __getitem__(self, idx):
        _, chr_name, start, end, _ = self.segments[idx]
        fasta = _get_fasta_handle(self.fasta_path)
        sequence = normalize_dna_sequence(fasta[chr_name][start:end])
        seq_for_tok = sequence.lower() if self.lowercase else sequence
        tokens = self.tokenizer(
            seq_for_tok, add_special_tokens=True,
            padding=False, truncation=False, return_tensors="pt",
            return_token_type_ids=False, return_attention_mask=False,
            return_special_tokens_mask=False)
        input_ids = tokens["input_ids"][0]
        expected = len(sequence) + self.num_special_tokens
        if len(input_ids) != expected:
            raise RuntimeError(
                "Tokenizer length mismatch at %s:%d-%d: %d bp -> %d tokens, expected %d"
                % (chr_name, start, end, len(sequence), len(input_ids), expected))
        return {"input_ids": input_ids, "seg_idx": idx,
                "seq_bp_len": len(sequence)}


# ============================================================================
# LLR computation (matches the existing 18 columns line by line)
# ============================================================================
def compute_llr_batch(logits, input_ids, nuc_token_ids, n_prefix, n_suffix,
                      seq_bp_lens):
    device = logits.device
    log_probs = torch.log_softmax(logits.float(), dim=-1)
    nuc_ids = torch.tensor([nuc_token_ids[n] for n in NUC_ORDER], device=device)
    nuc_log_probs = log_probs[:, :, nuc_ids]

    results = []
    for i in range(logits.shape[0]):
        seq_bp_len = seq_bp_lens[i]
        ids_i, nlp_i = input_ids[i], nuc_log_probs[i]
        if n_suffix > 0:
            content_ids, content_nlp = ids_i[n_prefix:-n_suffix], nlp_i[n_prefix:-n_suffix]
        else:
            content_ids, content_nlp = ids_i[n_prefix:], nlp_i[n_prefix:]

        actual_len = min(content_ids.shape[0], seq_bp_len)
        llr_matrix = content_nlp[:actual_len]

        ref_idx = torch.full((actual_len,), -1, device=device, dtype=torch.long)
        for j, nuc in enumerate(NUC_ORDER):
            ref_idx[content_ids[:actual_len] == nuc_token_ids[nuc]] = j
        valid = (ref_idx >= 0)
        wt_lp = torch.zeros(actual_len, device=device)
        if valid.any():
            wt_lp[valid] = llr_matrix[
                torch.arange(actual_len, device=device)[valid], ref_idx[valid]]
        results.append((llr_matrix - wt_lp.unsqueeze(-1)).cpu().numpy().astype(np.float16))
    return results


# ============================================================================
# Self-test
# ============================================================================
def run_self_test(args):
    print("=" * 60 + "\nSelf-test mode\n" + "=" * 60)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    tk, model = _load_model_and_tokenizer(args.model_path, True)
    model = model.to(dev)
    nuc_ids = inspect_tokenizer(tk, True)
    low = detect_lowercase(tk)
    n_pre, n_suf = detect_special_tokens(tk, low, True)
    print("🔤 Tokenizer requires lowercase: %s" % low)

    seq = ("ATGCGATCGATCGGCTAGCTAGCTAGCATCGATCGATTTACGCATCGACTG"
           "GCATCGATCGGATCCTAGCTAAGCTTGCATGCATCGATCGATCGGGATCCA")
    input_ids = tk(seq, add_special_tokens=True, return_tensors='pt',
                   padding=False, truncation=False, return_token_type_ids=False,
                   return_attention_mask=False,
                   return_special_tokens_mask=False)['input_ids'].to(dev)
    print("[0] bp=%d -> tokens=%d (prefix=%d, suffix=%d)"
          % (len(seq), input_ids.shape[1], n_pre, n_suf))
    with torch.inference_mode():
        logits = forward_logits(model, input_ids)
    print("[1] logits shape=%s" % (tuple(logits.shape),))
    assert logits.shape[-1] >= 5

    llr = compute_llr_batch(logits, input_ids, nuc_ids, n_pre, n_suf, [len(seq)])[0]
    print("[2] LLR shape=%s (expected (%d, 4))" % (llr.shape, len(seq)))
    assert llr.shape == (len(seq), 4), "Invalid shape: %s" % (llr.shape,)

    llr32 = llr.astype(np.float32)
    ref_col = np.array([NUC_ORDER.index(b) for b in seq])
    ref_vals = llr32[np.arange(len(seq)), ref_col]
    print("[3] Reference-base column |max| = %.6f (expected 0)" % np.abs(ref_vals).max())
    assert np.abs(ref_vals).max() < 1e-3, "Reference-base column is not zero; indices are incorrect"
    print("[4] Fraction of non-reference-base LLR<=0 = %.3f"
          % float((llr32[llr32 != 0] <= 0).mean()))
    n_nan, n_inf = int(np.isnan(llr32).sum()), int(np.isinf(llr32).sum())
    print("[5] NaN=%d Inf=%d (expected 0, 0)" % (n_nan, n_inf))
    assert n_nan == 0 and n_inf == 0, "NaN/Inf encountered"
    print("[6] mean=%.4f std=%.4f min=%.4f max=%.4f"
          % (llr32.mean(), llr32.std(), llr32.min(), llr32.max()))

    print("\n[7] 8192bp throughput benchmark (batch_size=%d)" % args.batch_size)
    big = torch.randint(0, min(logits.shape[-1], 5),
                        (args.batch_size, args.window_size + n_pre + n_suf),
                        device=dev)
    if dev.type == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        for _ in range(2):
            forward_logits(model, big)
        if dev.type == 'cuda':
            torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(3):
            forward_logits(model, big)
        if dev.type == 'cuda':
            torch.cuda.synchronize()
        dt = (time.time() - t0) / 3
    if dev.type == 'cuda':
        peak = torch.cuda.max_memory_allocated() / 1024 ** 3
        print("    %.3fs per batch -> %.2f windows/s, peak memory %.2f GB"
              % (dt, args.batch_size / dt, peak))
        print("    Estimated %.2f hours for ~14544 whole-genome windows"
              % (14544 * dt / args.batch_size / 3600))
    print("\n✅ All self-tests passed\n" + "=" * 60)


# ============================================================================
# Main workflow
# ============================================================================
def main():
    args = parse_args()
    if args.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    if args.probe:
        _load_model_and_tokenizer(args.model_path, True, probe=True)
        return
    if args.self_test:
        run_self_test(args)
        return

    out_dir = resolve_out_dir(args.output_dir)     # Validate early to avoid discovering an invalid path after the run
    if args.stride != args.window_size:
        print("⚠️  stride(%d) != window_size(%d); this breaks the downstream non-overlap assumption"
              % (args.stride, args.window_size))

    from accelerate import Accelerator, InitProcessGroupKwargs

    mp = {"fp32": "no", "fp16": "fp16", "bf16": "bf16"}[args.precision]
    accelerator = Accelerator(
        mixed_precision=mp,
        kwargs_handlers=[InitProcessGroupKwargs(timeout=timedelta(seconds=86400))])
    is_main = accelerator.is_main_process
    if is_main:
        print("🚀 Device: %s, Processes: %d" % (accelerator.device, accelerator.num_processes))
        print("🎯 precision: %s" % args.precision)
        print("📥 Loading model: %s" % args.model_path)

    tokenizer, model = _load_model_and_tokenizer(args.model_path, is_main)
    nuc_token_ids = inspect_tokenizer(tokenizer, is_main)
    use_lowercase = detect_lowercase(tokenizer)
    n_prefix, n_suffix = detect_special_tokens(tokenizer, use_lowercase, is_main)
    if is_main:
        print("🔤 Tokenizer requires lowercase: %s" % use_lowercase)
        print("\n📂 Building segments: %s" % args.genome_fasta)

    segments, genome_info = build_segments(
        args.genome_fasta, args.window_size, args.stride,
        args.max_n_ratio, args.chromosomes)
    if args.limit_segments:
        segments = segments[:args.limit_segments]
    if is_main:
        for name, length in genome_info.items():
            print("   %s: %12d bp" % (name, length))
        print("   Total segments: %d (window=%d, stride=%d)"
              % (len(segments), args.window_size, args.stride))

    dataset = GenomeLLRDataset(args.genome_fasta, tokenizer, segments,
                               use_lowercase, n_prefix + n_suffix)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, pin_memory=True,
                        prefetch_factor=2 if args.num_workers > 0 else None,
                        persistent_workers=args.num_workers > 0)
    model, loader = accelerator.prepare(model, loader)
    if is_main:
        print("📦 batch_size=%d/GPU × %d GPUs"
              % (args.batch_size, accelerator.num_processes))

    local_results, n_oom = {}, 0
    fasta_for_seq = Fasta(str(Path(args.genome_fasta).resolve()), as_raw=True,
                          sequence_always_upper=True, rebuild=False)
    total_start = time.time()
    if is_main:
        print("\n🔥 Starting inference...")

    with torch.inference_mode():
        for batch in tqdm(loader, desc="Computing LLR (Botanic1-S)",
                          disable=not is_main):
            input_ids = batch["input_ids"]
            seg_indices = batch["seg_idx"]
            try:
                logits = forward_logits(model, input_ids)
                llr_list = compute_llr_batch(logits, input_ids, nuc_token_ids,
                                             n_prefix, n_suffix,
                                             batch["seq_bp_len"].tolist())
                for k in range(len(seg_indices)):
                    seg_id, chr_name, start, end, overlap_len = \
                        segments[seg_indices[k].item()]
                    sequence = normalize_dna_sequence(
                        fasta_for_seq[chr_name][start:end])
                    llrs = llr_list[k]
                    if overlap_len > 0:
                        sequence, llrs = sequence[overlap_len:], llrs[overlap_len:]
                        start += overlap_len
                        seg_id = "%s_%d" % (chr_name, start)
                    local_results[seg_id] = {"sequence": sequence, "llrs": llrs,
                                             "chr": chr_name, "start": start,
                                             "end": end}
            except RuntimeError as e:
                if "out of memory" in str(e).lower():
                    n_oom += len(seg_indices)
                    print("\n⚠️  [GPU %d] OOM! Discarded %d segments; reduce --batch_size"
                          % (accelerator.process_index, len(seg_indices)))
                    torch.cuda.empty_cache()
                    gc.collect()
                else:
                    raise
    fasta_for_seq.close()

    accelerator.wait_for_everyone()
    model_name = os.path.basename(os.path.normpath(args.model_path))
    rank = accelerator.process_index
    rank_path = out_file(out_dir, "%s_llrs_rank%d.pkl" % (model_name, rank))
    print("\n💾 [GPU %d] Saved %d segments → %s"
          % (rank, len(local_results), rank_path))
    if n_oom:
        print("⚠️  Lost %d segments due to OOM; coverage for this rank is incomplete!" % n_oom)
    rank_path.write_bytes(pickle.dumps(local_results,
                                       protocol=pickle.HIGHEST_PROTOCOL))

    accelerator.wait_for_everyone()
    if is_main:
        print("\n✅ Completed! Elapsed %.1fs" % (time.time() - total_start))
        meta = {
            "model": model_name,
            "genome": args.genome_fasta,
            "window_size": args.window_size,
            "stride": args.stride,
            "nuc_order": NUC_ORDER,
            "num_gpus": accelerator.num_processes,
            "lowercase_tokenizer": use_lowercase,
            "n_prefix": n_prefix,
            "n_suffix": n_suffix,
            "precision": args.precision,
            "scoring": "unmasked_single_forward",
            "scoring_note": (
                "Botanic1's official zero_shot_llr.py uses masked-marginal scoring; "
                "this script uses an unmasked single forward pass to match the scale "
                "of the existing 18 teacher columns. Therefore, this column cannot be "
                "directly compared with the paper's reported AUROC 0.711."),
        }
        meta_path = out_file(out_dir, "%s_meta.pkl" % model_name)
        meta_path.write_bytes(pickle.dumps(meta))


if __name__ == "__main__":
    main()
