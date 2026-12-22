#!/usr/bin/env python3
import pickle
import numpy as np
import os

# ==============================================================================
# 配置
# ==============================================================================
# 刚才生成的集成目标文件
ENsemble_PKL = os.path.join(os.environ.get("PLANTVEP_LEGACY_ROOT", "/root/private_data/xlxiang/MTEDF"), 'co_distill/results/Q75_k4.pkl')

# PlantCaduceus_l28 的原始 LLR 目录 (用于提取 base 分数)
BASE_MODEL_DIR = os.path.join(os.environ.get("PLANTVEP_LEGACY_ROOT", "/root/private_data/xlxiang/MTEDF"), 'co_distill/results/PlantCaduceus_l28_ath_512bp')
BASE_PREFIX = "PlantCaduceus_l28"

def load_base_model_llrs(input_dir, prefix):
    import glob
    pkl_files = sorted(glob.glob(os.path.join(input_dir, f'{prefix}_llrs*.pkl')))
    data = {}
    print(f"📥 正在加载基准模型分片: {len(pkl_files)} 个文件...")
    for pkl_path in pkl_files:
        with open(pkl_path, 'rb') as f:
            data.update(pickle.load(f))
    return data

def main():
    # 1. 加载集成后的 Common Segment IDs
    print(f"📖 读取集成目标文件: {ENsemble_PKL}")
    with open(ENsemble_PKL, 'rb') as f:
        target_data = pickle.load(f)
    common_ids = set(target_data.keys())
    print(f"✅ 目标片段数: {len(common_ids)}")

    # 2. 加载 l28 的原始数据
    base_data = load_base_model_llrs(BASE_MODEL_DIR, BASE_PREFIX)

    # 3. 提取交集部分的 LLR 并计算统计量
    all_llrs = []
    
    print("🔄 正在提取重合位点的 LLR...")
    for seg_id in common_ids:
        if seg_id in base_data:
            # 转换为 float32 避免溢出，并处理可能的异常值
            llr = base_data[seg_id]['llrs'].astype(np.float32)
            llr = np.nan_to_num(llr, nan=0.0, posinf=0.0, neginf=-100.0)
            all_llrs.append(llr.flatten())
    
    # 合并为一个巨大的数组进行统计
    all_llrs = np.concatenate(all_llrs)
    
    mu = np.mean(all_llrs)
    var = np.var(all_llrs)
    std = np.std(all_llrs)

    print("\n" + "="*50)
    print(f"📊 PlantCaduceus_l28 基准统计结果")
    print("="*50)
    print(f"片段总数: {len(common_ids):,}")
    print(f"有效位点: {len(all_llrs):,}")
    print("-" * 50)
    print(f"均值 (mu_base):  {mu:.6f}")
    print(f"方差 (Variance): {var:.6f}")
    print(f"标准差 (Sig):    {std:.6f}")
    print("="*50)

    # 打印对比建议
    print(f"\n📋 训练配置建议 (填入你的 config 文件):")
    print(f"\"mu_target\": -3.165483")
    print(f"\"mu_base\":   {mu:.6f}")
    print(f"\"sig\":       2.8149")

if __name__ == "__main__":
    main()