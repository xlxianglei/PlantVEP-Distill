#!/usr/bin/env python3
"""
compute_llr_genome_plantcaduceus.py

使用 PlantCaduceus_l28 模型对拟南芥基因组计算全基因组 LLR。
支持多卡并行 (accelerate)。

=== 与 GPN 版的区别 ===
- PlantCaduceus tokenizer 使用小写字母 (a, c, g, t)
- 使用 AutoModelForMaskedLM + trust_remote_code=True

=== 用法 ===
# 单卡
python compute_llr_genome_plantcaduceus.py --gpu 0

# 多卡
accelerate launch --num_processes=4 compute_llr_genome_plantcaduceus.py --batch_size 512
"""

import os
import sys
import argparse
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from pyfaidx import Fasta
from pathlib import Path
from tqdm import tqdm
import pickle
import time
import gc

from transformers import AutoTokenizer, AutoModelForMaskedLM
from accelerate import Accelerator, InitProcessGroupKwargs
from datetime import timedelta
from accelerate.utils import gather_object


# ============================================================================
# 参数解析
# ============================================================================
def parse_args():
    parser = argparse.ArgumentParser(
        description="Compute genome-wide LLR using PlantCaduceus (512bp, non-overlapping, multi-GPU)"
    )
    parser.add_argument('--genome_fasta', type=str,
                        default=os.path.join(os.environ.get("PLANTVEP_LEGACY_ROOT", "/root/private_data/xlxiang/MTEDF"), 'co_distill/data/ref_genome/ath/ath.fas'))
    parser.add_argument('--model_path', type=str,
                        default=os.environ.get('PLANTVEP_CADUCEUS_MODEL', '/root/private_data/xlxiang/MTEDF/models/PlantCaduceus_l24'))
    parser.add_argument('--output_dir', type=str,
                        default=os.path.join(os.environ.get("PLANTVEP_LEGACY_ROOT", "/root/private_data/xlxiang/MTEDF"), 'co_distill/results/PlantCaduceus_l24_ath_512bp'))

    parser.add_argument('--window_size', type=int, default=512)
    parser.add_argument('--stride', type=int, default=512)

    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--num_workers', type=int, default=8)
    parser.add_argument('--gpu', type=str, default=None,
                        help="单卡模式指定 GPU, 多卡由 accelerate 控制")

    parser.add_argument('--chromosomes', type=str, default='1,2,3,4,5')
    parser.add_argument('--max_n_ratio', type=float, default=0.8)

    return parser.parse_args()


# ============================================================================
# 常量
# ============================================================================
NUC_ORDER = ['A', 'C', 'G', 'T']


# ============================================================================
# 进程级 FASTA 句柄缓存
# ============================================================================
_fasta_cache = {}

def _get_fasta_handle(fasta_path):
    key = (os.getpid(), str(Path(fasta_path).resolve()))
    if key not in _fasta_cache:
        _fasta_cache[key] = Fasta(key[1], as_raw=True, sequence_always_upper=True, rebuild=False)
    return _fasta_cache[key]


# ============================================================================
# Dataset
# ============================================================================
class GenomeLLRDataset(Dataset):
    def __init__(self, fasta_path, tokenizer, segments, lowercase=False):
        self.fasta_path = str(Path(fasta_path).resolve())
        self.tokenizer = tokenizer
        self.segments = segments
        self.lowercase = lowercase  # PlantCaduceus 需要小写

    def __len__(self):
        return len(self.segments)

    def __getitem__(self, idx):
        seg_id, chr_name, start, end, overlap_len = self.segments[idx]
        fasta = _get_fasta_handle(self.fasta_path)
        sequence = fasta[chr_name][start:end]  # 始终大写 (pyfaidx 设置)

        # PlantCaduceus 需要小写输入
        seq_for_tokenizer = sequence.lower() if self.lowercase else sequence

        tokens = self.tokenizer(
            seq_for_tokenizer, padding=False, truncation=False,
            return_tensors="pt",
            return_token_type_ids=False,
            return_attention_mask=False,
            return_special_tokens_mask=False,
        )

        return {
            "input_ids": tokens["input_ids"][0],
            "seg_idx": idx,
            "seq_bp_len": len(sequence),
        }


# ============================================================================
# 片段构建
# ============================================================================
def build_segments(fasta_path, window_size, stride, max_n_ratio, chromosomes=None):
    fasta = Fasta(fasta_path, as_raw=True, sequence_always_upper=True, rebuild=False)
    chr_names = list(fasta.keys())

    if chromosomes:
        chr_list = [c.strip() for c in chromosomes.split(',')]
        chr_names = [c for c in chr_names if c in chr_list]
        if not chr_names:
            print("❌ 指定的染色体未在 FASTA 中找到")
            sys.exit(1)

    segments = []
    genome_info = {}

    for chr_name in chr_names:
        chr_len = len(fasta[chr_name])
        genome_info[chr_name] = chr_len
        start = 0
        while start < chr_len:
            end = min(start + window_size, chr_len)
            
            is_last_pad = False
            overlap_len = 0
            
            if end - start < window_size:
                if chr_len < window_size:
                    break
                pad_start = chr_len - window_size
                overlap_len = start - pad_start
                start = pad_start
                end = chr_len
                is_last_pad = True

            seq = fasta[chr_name][start:end]
            n_count = seq.count('N') + seq.count('n')
            if n_count <= len(seq) * max_n_ratio:
                if is_last_pad:
                    segments.append((f"{chr_name}_{start}_pad", chr_name, start, end, overlap_len))
                else:
                    segments.append((f"{chr_name}_{start}", chr_name, start, end, 0))
            
            if is_last_pad:
                break
            start += stride

    fasta.close()
    return segments, genome_info


# ============================================================================
# Tokenizer 诊断
# ============================================================================
def inspect_tokenizer(tokenizer, is_main=True):
    """找到 A/C/G/T 对应的 token ID (兼容大写和小写 tokenizer)"""
    vocab = tokenizer.get_vocab()
    if is_main:
        print(f"📖 词表大小: {len(vocab)}")

    nuc_token_ids = {}
    # 按优先级尝试: 小写 → 大写 → 带前缀 → encode 回退
    for nuc in NUC_ORDER:
        for candidate in [nuc.lower(), nuc, f"▁{nuc.lower()}", f"▁{nuc}", f"Ġ{nuc}"]:
            if candidate in vocab:
                nuc_token_ids[nuc] = vocab[candidate]
                break

    if len(nuc_token_ids) < 4:
        for nuc in NUC_ORDER:
            if nuc not in nuc_token_ids:
                for trial in [nuc.lower(), nuc]:
                    try:
                        enc = tokenizer.encode(trial, add_special_tokens=False)
                        if len(enc) == 1:
                            nuc_token_ids[nuc] = enc[0]
                            break
                    except Exception:
                        pass

    assert len(nuc_token_ids) == 4, f"碱基 token 不完整: {nuc_token_ids}"
    if is_main:
        print(f"✅ 碱基 token: {nuc_token_ids}")
    return nuc_token_ids


def detect_special_tokens(tokenizer, is_main=True):
    """检测首尾特殊 token 数量"""
    test_seq = "acgt"  # 小写 (兼容 PlantCaduceus)
    with_sp = tokenizer.encode(test_seq, add_special_tokens=True)
    without_sp = tokenizer.encode(test_seq, add_special_tokens=False)
    n_prefix = 0
    for i in range(min(len(with_sp), 3)):
        if len(without_sp) == 0 or with_sp[i] != without_sp[0]:
            n_prefix += 1
        else:
            break
    n_suffix = (len(with_sp) - len(without_sp)) - n_prefix
    if is_main:
        print(f"🔍 特殊 token: 前缀={n_prefix}, 后缀={n_suffix}")
    return n_prefix, n_suffix


def detect_lowercase(tokenizer):
    """检测 tokenizer 是否需要小写输入"""
    vocab = tokenizer.get_vocab()
    has_lower = 'a' in vocab or 'c' in vocab
    has_upper = 'A' in vocab or 'C' in vocab
    if has_lower and not has_upper:
        return True
    return False


# ============================================================================
# LLR 计算
# ============================================================================
def compute_llr_batch(logits, input_ids, nuc_token_ids, n_prefix, n_suffix, seq_bp_lens):
    device = logits.device
    log_probs = torch.log_softmax(logits.float(), dim=-1)
    nuc_ids = torch.tensor([nuc_token_ids[n] for n in NUC_ORDER], device=device)
    nuc_log_probs = log_probs[:, :, nuc_ids]

    results = []
    for i in range(logits.shape[0]):
        seq_bp_len = seq_bp_lens[i]
        ids_i = input_ids[i]
        nlp_i = nuc_log_probs[i]

        if n_suffix > 0:
            content_ids = ids_i[n_prefix:-n_suffix]
            content_nlp = nlp_i[n_prefix:-n_suffix]
        else:
            content_ids = ids_i[n_prefix:]
            content_nlp = nlp_i[n_prefix:]

        actual_len = min(content_ids.shape[0], seq_bp_len)
        llr_matrix = content_nlp[:actual_len]

        ref_idx = torch.full((actual_len,), -1, device=device, dtype=torch.long)
        for j, nuc in enumerate(NUC_ORDER):
            mask = (content_ids[:actual_len] == nuc_token_ids[nuc])
            ref_idx[mask] = j

        valid = (ref_idx >= 0)
        wt_lp = torch.zeros(actual_len, device=device)
        if valid.any():
            wt_lp[valid] = llr_matrix[
                torch.arange(actual_len, device=device)[valid],
                ref_idx[valid]
            ]

        llr = llr_matrix - wt_lp.unsqueeze(-1)
        results.append(llr.cpu().numpy().astype(np.float16))

    return results


# ============================================================================
# 主函数
# ============================================================================
def main():
    args = parse_args()

    if args.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

    # 抑制 tokenizer fork 警告
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    kwargs = InitProcessGroupKwargs(timeout=timedelta(seconds=86400))
    accelerator = Accelerator(mixed_precision="fp16", kwargs_handlers=[kwargs])
    device = accelerator.device
    is_main = accelerator.is_main_process

    if is_main:
        print(f"🚀 Device: {device}, 进程数: {accelerator.num_processes}")

    # ------------------------------------------------------------------
    # 1. 加载模型
    # ------------------------------------------------------------------
    if is_main:
        print(f"📥 加载模型: {args.model_path}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    model = AutoModelForMaskedLM.from_pretrained(args.model_path, trust_remote_code=True)
    model.eval()

    if is_main:
        print(f"✅ 参数量: {sum(p.numel() for p in model.parameters()):,}")

    # ------------------------------------------------------------------
    # 2. 诊断
    # ------------------------------------------------------------------
    nuc_token_ids = inspect_tokenizer(tokenizer, is_main)
    n_prefix, n_suffix = detect_special_tokens(tokenizer, is_main)
    use_lowercase = detect_lowercase(tokenizer)
    if is_main:
        print(f"🔤 Tokenizer 需要小写: {use_lowercase}")

    # ------------------------------------------------------------------
    # 3. 构建片段
    # ------------------------------------------------------------------
    if is_main:
        print(f"\n📂 构建片段: {args.genome_fasta}")
    segments, genome_info = build_segments(
        args.genome_fasta, args.window_size, args.stride,
        args.max_n_ratio, args.chromosomes
    )
    if is_main:
        for name, length in genome_info.items():
            print(f"   {name}: {length:>12,} bp")
        print(f"   总片段数: {len(segments)} (窗口={args.window_size}, 步长={args.stride})")

    # ------------------------------------------------------------------
    # 4. Dataset + DataLoader
    # ------------------------------------------------------------------
    dataset = GenomeLLRDataset(
        fasta_path=args.genome_fasta,
        tokenizer=tokenizer,
        segments=segments,
        lowercase=use_lowercase,
    )

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        prefetch_factor=2 if args.num_workers > 0 else None,
        persistent_workers=args.num_workers > 0,
    )

    model, loader = accelerator.prepare(model, loader)

    if is_main:
        print(f"📦 DataLoader: batch_size={args.batch_size}/GPU × {accelerator.num_processes} GPUs")

    # ------------------------------------------------------------------
    # 5. 推理
    # ------------------------------------------------------------------
    local_results = {}
    fasta_for_seq = Fasta(
        str(Path(args.genome_fasta).resolve()),
        as_raw=True, sequence_always_upper=True, rebuild=False
    )

    total_start = time.time()
    if is_main:
        print(f"\n🔥 开始推理...")

    with torch.inference_mode():
        for batch in tqdm(loader, desc="Computing LLR (PlantCaduceus)",
                          disable=not is_main):
            input_ids = batch["input_ids"]
            seg_indices = batch["seg_idx"]
            seq_bp_lens = batch["seq_bp_len"]

            try:
                outputs = model(input_ids=input_ids)
                logits = outputs.logits

                llr_list = compute_llr_batch(
                    logits, input_ids,
                    nuc_token_ids, n_prefix, n_suffix,
                    seq_bp_lens.tolist()
                )

                for k in range(len(seg_indices)):
                    idx = seg_indices[k].item()
                    seg_id, chr_name, start, end, overlap_len = segments[idx]
                    sequence = fasta_for_seq[chr_name][start:end]
                    llrs = llr_list[k]

                    if overlap_len > 0:
                        sequence = sequence[overlap_len:]
                        llrs = llrs[overlap_len:]
                        start += overlap_len
                        seg_id = f"{chr_name}_{start}"

                    local_results[seg_id] = {
                        "sequence": sequence,
                        "llrs": llrs,
                        "chr": chr_name,
                        "start": start,
                        "end": end,
                    }

            except RuntimeError as e:
                if "out of memory" in str(e).lower():
                    print(f"\n⚠️  [GPU {accelerator.process_index}] OOM! 减小 --batch_size")
                    torch.cuda.empty_cache()
                    gc.collect()
                else:
                    print(f"\n❌ [GPU {accelerator.process_index}] 错误: {e}")

    fasta_for_seq.close()

    # ------------------------------------------------------------------
    # 6. 收集所有进程的结果
    # ------------------------------------------------------------------
    accelerator.wait_for_everyone()
    os.makedirs(args.output_dir, exist_ok=True)
    model_name = os.path.basename(os.path.normpath(args.model_path))
    
    # 分进程保存独立文件避免 OOM
    output_path = os.path.join(args.output_dir, f"{model_name}_llrs_rank{accelerator.process_index}.pkl")
    print(f"\n💾 [GPU {accelerator.process_index}] 保存 {len(local_results)} 个片段 → {output_path}")
    with open(output_path, 'wb') as f:
        pickle.dump(local_results, f, protocol=pickle.HIGHEST_PROTOCOL)

    accelerator.wait_for_everyone()

    if is_main:
        total_time = time.time() - total_start

        print(f"\n{'=' * 60}")
        print(f"✅ 完成! 分进程已保存")
        print(f"   GPU 数: {accelerator.num_processes}")
        print(f"   耗时: {total_time:.1f}s")
        print(f"{'=' * 60}")

        meta = {
            "model": model_name,
            "genome": args.genome_fasta,
            "window_size": args.window_size,
            "stride": args.stride,
            "nuc_order": NUC_ORDER,
            "num_gpus": accelerator.num_processes,
            "lowercase_tokenizer": use_lowercase,
        }
        meta_path = os.path.join(args.output_dir, f"{model_name}_meta.pkl")
        with open(meta_path, 'wb') as f:
            pickle.dump(meta, f)


"""
# 使用示例

# 单卡
python compute_llr_genome_plantcaduceus.py --gpu 0

# 多卡
accelerate launch --num_processes=4 compute_llr_genome_plantcaduceus.py --batch_size 512

# 指定 GPU
CUDA_VISIBLE_DEVICES=0,1 accelerate launch --num_processes=2 compute_llr_genome_plantcaduceus.py

# 只跑部分染色体
accelerate launch --num_processes=2 compute_llr_genome_plantcaduceus.py --chromosomes 1,2
"""

if __name__ == "__main__":
    main()
