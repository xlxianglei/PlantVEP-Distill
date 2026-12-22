#!/usr/bin/env python3
"""
compute_llr_genome_botanic1.py

用 Botanic1-S (318M, BiMamba2, 单核苷酸 tokenizer) 算拟南芥全基因组 LLR。
8192bp 非重叠窗口, 支持 accelerate 多卡。改编自
compute_llr_genome_planthelixseek.py, 保持与现有 18 个分数列一致的
"不掩码单次前向" 口径:

    log_probs = log_softmax(logits, dim=-1)      # 全词表
    LLR[i, alt] = log P(alt | context) - log P(ref_i | context)

⚠️ 口径: Botanic1 官方 zero_shot_llr.py 用 masked-marginal (每个变异 mask 后
前向), 对全基因组稠密张量不可行。本脚本改用不掩码单次前向以与既有 teacher 同
尺度 —— 因此本列**不可**与论文报告的 AUROC 0.711 直接对照。

用法:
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

# 允许写盘的根目录白名单 (绝对路径, 末尾带分隔符)
ALLOWED_OUTPUT_ROOTS = (
    '/root/private_data/xlxiang/MTEDF/',
    '/tmp/',
)


def resolve_out_dir(user_dir):
    """校验并创建输出目录, 返回 resolve 后的 Path。

    user_dir 来自 --output_dir。要求: 是绝对路径、不含 '..'、且 resolve 后
    落在 ALLOWED_OUTPUT_ROOTS 之内。
    """
    if '..' in Path(user_dir).parts:
        raise ValueError("输出目录不允许包含 '..': %r" % user_dir)
    p = Path(user_dir)
    if not p.is_absolute():
        raise ValueError("输出目录必须是绝对路径: %r" % user_dir)
    real = p.resolve()
    real_s = str(real) + os.sep
    if not any(real_s.startswith(root) for root in ALLOWED_OUTPUT_ROOTS):
        raise ValueError("输出目录不在允许的根目录内: %s" % real)
    real.mkdir(parents=True, exist_ok=True)
    return real


def out_file(out_dir, filename):
    """在已校验的 out_dir 下定位一个纯文件名, 拒绝任何目录成分。"""
    name = str(filename)
    if name != os.path.basename(name) or name in ("", ".", ".."):
        raise ValueError("非法输出文件名: %r" % name)
    target = out_dir / name
    if target.parent != out_dir:
        raise ValueError("拒绝写到 out_dir 之外: %s" % target)
    return target


def parse_args():
    p = argparse.ArgumentParser(
        description="Genome-wide LLR with Botanic1-S (8192bp, non-overlapping)")
    p.add_argument('--genome_fasta', type=str, default=DEFAULT_GENOME)
    p.add_argument('--model_path', type=str, default=DEFAULT_MODEL)
    p.add_argument('--output_dir', type=str, default=DEFAULT_OUTDIR)
    p.add_argument('--window_size', type=int, default=8192)
    p.add_argument('--stride', type=int, default=8192,
                   help="下游 ensemble 假设非重叠, 请保持 == window_size")
    p.add_argument('--batch_size', type=int, default=1,
                   help="每张 GPU 的 batch size (8192 上下文, 24GB 先试 1)")
    p.add_argument('--num_workers', type=int, default=4)
    p.add_argument('--gpu', type=str, default=None)
    p.add_argument('--chromosomes', type=str, default='1,2,3,4,5')
    p.add_argument('--max_n_ratio', type=float, default=0.8)
    p.add_argument('--precision', type=str, default='fp32',
                   choices=['fp32', 'fp16', 'bf16'],
                   help="Botanic1 官方实现纯 fp32; 默认不启用混合精度")
    p.add_argument('--limit_segments', type=int, default=None)
    p.add_argument('--probe', action='store_true',
                   help="只加载模型并打印架构/tokenizer 诊断")
    p.add_argument('--self_test', action='store_true',
                   help="小序列数值断言 + 8192bp 吞吐基准")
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
# 模型 / tokenizer 加载
# ============================================================================
def _patch_dynamic_module_cache(model_path, is_main=True):
    """把本地模型目录下所有 .py 同步进 trust_remote_code 动态模块缓存。

    transformers 的 get_relative_import_files 只解析入口模块直接 import 的
    相对模块, 间接依赖不会被复制, 加载时报 FileNotFoundError。幂等。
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
        print("🔧 已补齐动态模块缓存 %s: %s" % (dst, ', '.join(copied)))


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
                print("✅ 用 %s 加载成功" % cls_name)
            break
        except Exception as e:                       # noqa: BLE001
            errs.append("%s: %s: %s" % (cls_name, type(e).__name__, str(e)[:180]))
            if is_main:
                print("⚠️  %s 失败: %s" % (cls_name, type(e).__name__))
    if model is None:
        raise RuntimeError("模型加载失败:\n  " + "\n  ".join(errs))

    model.eval()
    if is_main:
        n = sum(p.numel() for p in model.parameters())
        print("✅ 参数量: {:,}".format(n))
        print("✅ 权重 dtype: %s" % next(model.parameters()).dtype)

    if probe:
        _probe_report(model, tokenizer)
    return tokenizer, model


def _probe_report(model, tokenizer):
    print("\n" + "=" * 60)
    print("PROBE: tokenizer")
    print("=" * 60)
    vocab = tokenizer.get_vocab()
    print("词表大小: %d" % len(vocab))
    print("词表内容: %s" % sorted(vocab.items(), key=lambda kv: kv[1]))
    print("all_special_tokens: %s" % tokenizer.all_special_tokens)
    for s in ["ACGT", "acgt"]:
        ws = tokenizer.encode(s, add_special_tokens=True)
        wo = tokenizer.encode(s, add_special_tokens=False)
        print("encode(%r): with_sp=%s %s" % (s, ws, tokenizer.convert_ids_to_tokens(ws)))
        print("            without_sp=%s %s" % (wo, tokenizer.convert_ids_to_tokens(wo)))

    print("\n" + "=" * 60)
    print("PROBE: model 结构")
    print("=" * 60)
    names = [n for n, _ in model.named_modules()]
    print("顶层模块: %s" % [n for n in names if '.' not in n])
    for kw in ("head", "lm", "logit", "score", "embed"):
        hit = [n for n in names if kw in n.lower()][:12]
        if hit:
            print("  含 %r: %s" % (kw, hit))
    print("公开方法: %s" % [m for m in dir(model)
                            if not m.startswith('_')
                            and callable(getattr(model, m, None))][:40])

    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(dev)
    ids = tokenizer.encode("ACGTACGTACGT", add_special_tokens=True)
    print("\n试前向 input_ids=%s len=%d" % (ids, len(ids)))
    with torch.inference_mode():
        try:
            out = model(input_ids=torch.tensor([ids], device=dev))
            print("forward OK, 输出类型: %s" % type(out).__name__)
            if getattr(out, "logits", None) is not None:
                print("  logits shape: %s" % (tuple(out.logits.shape),))
            elif isinstance(out, dict):
                print("  dict keys: %s" % list(out.keys()))
            else:
                print("  字段: %s" % [a for a in dir(out) if not a.startswith('_')][:25])
        except Exception as e:                       # noqa: BLE001
            print("forward 失败: %s %s" % (type(e).__name__, str(e)[:400]))
    print("\nPROBE 完成。请据此确认 forward_logits / 前后缀切法。")


def forward_logits(model, input_ids):
    """取词表维 logits。兼容 dataclass / dict / 仅有 hidden states。"""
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
    raise RuntimeError("取不到 logits —— 先跑 --probe 查明 LM head 的取法")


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
    assert len(nuc_token_ids) == 4, "碱基 token 不完整: %s" % nuc_token_ids
    if is_main:
        print("✅ 碱基 token: %s" % nuc_token_ids)
    return nuc_token_ids


def detect_lowercase(tokenizer):
    vocab = tokenizer.get_vocab()
    return ('a' in vocab or 'c' in vocab) and not ('A' in vocab or 'C' in vocab)


def detect_special_tokens(tokenizer, use_lowercase=False, is_main=True):
    """探测 add_special_tokens=True 引入的前/后缀 token 数 (逐 token 复核)。"""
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
        print("🔍 特殊 token: 前缀=%d, 后缀=%d (with_sp=%s, without_sp=%d tokens)"
              % (n_prefix, n_suffix, toks, len(without_sp)))
    return n_prefix, n_suffix


# ============================================================================
# 片段构建 (与既有 teacher 逐行一致: 末尾短片段向前滑动补齐, 不 zero-padding)
# ============================================================================
def build_segments(fasta_path, window_size, stride, max_n_ratio, chromosomes=None):
    fasta = Fasta(fasta_path, as_raw=True, sequence_always_upper=True,
                  rebuild=False)
    chr_names = list(fasta.keys())
    if chromosomes:
        chr_list = [c.strip() for c in chromosomes.split(',')]
        chr_names = [c for c in chr_names if c in chr_list]
        if not chr_names:
            print("❌ 指定的染色体未在 FASTA 中找到")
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
                "Tokenizer 长度不符 at %s:%d-%d: %d bp -> %d tokens, 期望 %d"
                % (chr_name, start, end, len(sequence), len(input_ids), expected))
        return {"input_ids": input_ids, "seg_idx": idx,
                "seq_bp_len": len(sequence)}


# ============================================================================
# LLR 计算 (与既有 18 列逐行一致)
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
# 自检
# ============================================================================
def run_self_test(args):
    print("=" * 60 + "\n自检模式\n" + "=" * 60)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    tk, model = _load_model_and_tokenizer(args.model_path, True)
    model = model.to(dev)
    nuc_ids = inspect_tokenizer(tk, True)
    low = detect_lowercase(tk)
    n_pre, n_suf = detect_special_tokens(tk, low, True)
    print("🔤 tokenizer 需要小写: %s" % low)

    seq = ("ATGCGATCGATCGGCTAGCTAGCTAGCATCGATCGATTTACGCATCGACTG"
           "GCATCGATCGGATCCTAGCTAAGCTTGCATGCATCGATCGATCGGGATCCA")
    input_ids = tk(seq, add_special_tokens=True, return_tensors='pt',
                   padding=False, truncation=False, return_token_type_ids=False,
                   return_attention_mask=False,
                   return_special_tokens_mask=False)['input_ids'].to(dev)
    print("[0] bp=%d -> tokens=%d (前缀=%d, 后缀=%d)"
          % (len(seq), input_ids.shape[1], n_pre, n_suf))
    with torch.inference_mode():
        logits = forward_logits(model, input_ids)
    print("[1] logits shape=%s" % (tuple(logits.shape),))
    assert logits.shape[-1] >= 5

    llr = compute_llr_batch(logits, input_ids, nuc_ids, n_pre, n_suf, [len(seq)])[0]
    print("[2] LLR shape=%s (期望 (%d, 4))" % (llr.shape, len(seq)))
    assert llr.shape == (len(seq), 4), "形状错误: %s" % (llr.shape,)

    llr32 = llr.astype(np.float32)
    ref_col = np.array([NUC_ORDER.index(b) for b in seq])
    ref_vals = llr32[np.arange(len(seq)), ref_col]
    print("[3] 参考碱基列 |max| = %.6f (期望 0)" % np.abs(ref_vals).max())
    assert np.abs(ref_vals).max() < 1e-3, "参考碱基列不为 0, 索引有误"
    print("[4] 非参考碱基 LLR<=0 比例 = %.3f"
          % float((llr32[llr32 != 0] <= 0).mean()))
    n_nan, n_inf = int(np.isnan(llr32).sum()), int(np.isinf(llr32).sum())
    print("[5] NaN=%d Inf=%d (期望 0, 0)" % (n_nan, n_inf))
    assert n_nan == 0 and n_inf == 0, "出现 NaN/Inf"
    print("[6] mean=%.4f std=%.4f min=%.4f max=%.4f"
          % (llr32.mean(), llr32.std(), llr32.min(), llr32.max()))

    print("\n[7] 8192bp 吞吐基准 (batch_size=%d)" % args.batch_size)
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
        print("    每 batch %.3fs -> %.2f 窗口/s, 峰值显存 %.2f GB"
              % (dt, args.batch_size / dt, peak))
        print("    全基因组 ~14544 窗口预计 %.2f 小时"
              % (14544 * dt / args.batch_size / 3600))
    print("\n✅ 自检全部通过\n" + "=" * 60)


# ============================================================================
# 主流程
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

    out_dir = resolve_out_dir(args.output_dir)     # 提前校验, 免跑完才发现非法
    if args.stride != args.window_size:
        print("⚠️  stride(%d) != window_size(%d); 下游非重叠假设会被破坏"
              % (args.stride, args.window_size))

    from accelerate import Accelerator, InitProcessGroupKwargs

    mp = {"fp32": "no", "fp16": "fp16", "bf16": "bf16"}[args.precision]
    accelerator = Accelerator(
        mixed_precision=mp,
        kwargs_handlers=[InitProcessGroupKwargs(timeout=timedelta(seconds=86400))])
    is_main = accelerator.is_main_process
    if is_main:
        print("🚀 Device: %s, 进程数: %d" % (accelerator.device, accelerator.num_processes))
        print("🎯 precision: %s" % args.precision)
        print("📥 加载模型: %s" % args.model_path)

    tokenizer, model = _load_model_and_tokenizer(args.model_path, is_main)
    nuc_token_ids = inspect_tokenizer(tokenizer, is_main)
    use_lowercase = detect_lowercase(tokenizer)
    n_prefix, n_suffix = detect_special_tokens(tokenizer, use_lowercase, is_main)
    if is_main:
        print("🔤 tokenizer 需要小写: %s" % use_lowercase)
        print("\n📂 构建片段: %s" % args.genome_fasta)

    segments, genome_info = build_segments(
        args.genome_fasta, args.window_size, args.stride,
        args.max_n_ratio, args.chromosomes)
    if args.limit_segments:
        segments = segments[:args.limit_segments]
    if is_main:
        for name, length in genome_info.items():
            print("   %s: %12d bp" % (name, length))
        print("   总片段数: %d (窗口=%d, 步长=%d)"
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
        print("\n🔥 开始推理...")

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
                    print("\n⚠️  [GPU %d] OOM! 丢弃 %d 个片段, 请减小 --batch_size"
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
    print("\n💾 [GPU %d] 保存 %d 个片段 → %s"
          % (rank, len(local_results), rank_path))
    if n_oom:
        print("⚠️  因 OOM 丢失 %d 个片段, 该 rank 覆盖不完整!" % n_oom)
    rank_path.write_bytes(pickle.dumps(local_results,
                                       protocol=pickle.HIGHEST_PROTOCOL))

    accelerator.wait_for_everyone()
    if is_main:
        print("\n✅ 完成! 耗时 %.1fs" % (time.time() - total_start))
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
                "Botanic1 官方 zero_shot_llr.py 用 masked-marginal 打分; 本脚本为与"
                "既有 18 个 teacher 列同尺度, 改用不掩码单次前向。因此本列不可与"
                "论文报告的 AUROC 0.711 直接对照。"),
        }
        meta_path = out_file(out_dir, "%s_meta.pkl" % model_name)
        meta_path.write_bytes(pickle.dumps(meta))


if __name__ == "__main__":
    main()
