#!/usr/bin/env python3
import pickle
import numpy as np
import os

# ==============================================================================
# Configuration
# ==============================================================================
# Previously generated ensemble target file
ENsemble_PKL = os.path.join(os.environ.get("PLANTVEP_LEGACY_ROOT", "/root/private_data/xlxiang/MTEDF"), 'co_distill/results/Q75_k4.pkl')

# Original LLR directory for PlantCaduceus_l28 (used to extract base scores)
BASE_MODEL_DIR = os.path.join(os.environ.get("PLANTVEP_LEGACY_ROOT", "/root/private_data/xlxiang/MTEDF"), 'co_distill/results/PlantCaduceus_l28_ath_512bp')
BASE_PREFIX = "PlantCaduceus_l28"

def load_base_model_llrs(input_dir, prefix):
    import glob
    pkl_files = sorted(glob.glob(os.path.join(input_dir, f'{prefix}_llrs*.pkl')))
    data = {}
    print(f"📥 Loading base model shards: {len(pkl_files)} files...")
    for pkl_path in pkl_files:
        with open(pkl_path, 'rb') as f:
            data.update(pickle.load(f))
    return data

def main():
    # 1. Load common segment IDs from the ensemble output
    print(f"📖 Reading ensemble target file: {ENsemble_PKL}")
    with open(ENsemble_PKL, 'rb') as f:
        target_data = pickle.load(f)
    common_ids = set(target_data.keys())
    print(f"✅ Target segments: {len(common_ids)}")

    # 2. Load the original l28 data
    base_data = load_base_model_llrs(BASE_MODEL_DIR, BASE_PREFIX)

    # 3. Extract LLRs for shared segments and calculate statistics
    all_llrs = []
    
    print("🔄 Extracting LLRs for overlapping sites...")
    for seg_id in common_ids:
        if seg_id in base_data:
            # Convert to float32 to prevent overflow and handle potential invalid values
            llr = base_data[seg_id]['llrs'].astype(np.float32)
            llr = np.nan_to_num(llr, nan=0.0, posinf=0.0, neginf=-100.0)
            all_llrs.append(llr.flatten())
    
    # Concatenate into a single large array for statistical analysis
    all_llrs = np.concatenate(all_llrs)
    
    mu = np.mean(all_llrs)
    var = np.var(all_llrs)
    std = np.std(all_llrs)

    print("\n" + "="*50)
    print(f"📊 PlantCaduceus_l28 base statistics")
    print("="*50)
    print(f"Total segments: {len(common_ids):,}")
    print(f"Valid sites: {len(all_llrs):,}")
    print("-" * 50)
    print(f"Mean (mu_base):  {mu:.6f}")
    print(f"Variance:        {var:.6f}")
    print(f"Std dev (Sig):   {std:.6f}")
    print("="*50)

    # Print configuration recommendations
    print(f"\n📋 Recommended training configuration (add to your config file):")
    print(f"\"mu_target\": -3.165483")
    print(f"\"mu_base\":   {mu:.6f}")
    print(f"\"sig\":       2.8149")

if __name__ == "__main__":
    main()