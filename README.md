# PlantVEP-Distill

[![License](https://img.shields.io/badge/license-MIT-blue.svg)](./LICENSE)
[![Python Version](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)

PlantVEP-Distill predicts the functional impact of single-nucleotide variants in plants. Each species model is a PlantCaduceus-l28 backbone distilled from the per-variant log-likelihood-ratio (LLR) ensemble of several plant genomic foundation models, and is evaluated zero-shot on rare-vs-common enrichment, missense-vs-synonymous discrimination and experimentally validated causal mutations.

## Data & Model Download 💾

Model weights and genome-wide score caches are hosted on Hugging Face:

| Resource | Repository | Contents |
| :--- | :--- | :--- |
| Model | [`xxl0001/PlantVEP-Distill-Ath`](https://huggingface.co/xxl0001/PlantVEP-Distill-Ath) | Arabidopsis student checkpoint |
| Model | [`xxl0001/PlantVEP-Distill-Rice`](https://huggingface.co/xxl0001/PlantVEP-Distill-Rice) | rice student checkpoint |
| Model | [`xxl0001/PlantVEP-Distill-Maize`](https://huggingface.co/xxl0001/PlantVEP-Distill-Maize) | maize student checkpoint |
| Dataset | [`xxl0001/PlantVEP-Distill-Ath-vep`](https://huggingface.co/datasets/xxl0001/PlantVEP-Distill-Ath-vep) | TAIR10 reference, 1001G variants, conservation tracks, per-model LLR caches, `result_all.parquet` |
| Dataset | [`xxl0001/PlantVEP-Distill-Rice-vep`](https://huggingface.co/datasets/xxl0001/PlantVEP-Distill-Rice-vep) | IRGSP-1.0 reference, 3K Rice Genomes variants, conservation tracks, LLR caches, `result_all.parquet` |
| Dataset | [`xxl0001/PlantVEP-Distill-Maize-vep`](https://huggingface.co/datasets/xxl0001/PlantVEP-Distill-Maize-vep) | B73 v5 reference, MaizeGDB variants, conservation tracks, LLR caches, `result_all.parquet` |

## 1. Install 🚀

Clone the repository once, then use a separate virtual environment for each model family:

```bash
git clone https://github.com/xlxianglei/PlantVEP-Distill.git
cd PlantVEP-Distill
```

A single environment is not recommended for all teacher models. GPN, PlantCaduceus/PlantVEP-Distill, PlantCAD2, NTv3, PlantBiMoE and Botanic1 can require different Python, PyTorch, Transformers, Triton and CUDA versions. Install only the dependencies required by the model you plan to run, following that model's checkpoint documentation.

For PlantCaduceus and PlantVEP-Distill, use Python 3.10+, a CUDA-compatible PyTorch 2.6+ installation and Transformers 4.57.3. Install the PyTorch build appropriate for your CUDA version, then install the remaining reference dependencies:

```bash
pip install "transformers==4.57.3" accelerate mamba-ssm triton pyfaidx numpy pandas pyarrow tqdm
```

For GPN, PlantCAD2, NTv3, PlantBiMoE and Botanic1, create independent environments and use the versions specified by their respective model documentation. The commands above are reference requirements for PlantCaduceus/PlantVEP-Distill, not a common version lock for every teacher.

## 2. Genome-wide LLR scoring ✒️

Score every SNV in non-overlapping windows (512 bp for PlantCaduceus/GPN, 8,192 bp for PlantCAD2/NTv3/PlantBiMoE/Botanic1) and write per-model LLR shards:

```bash
python code/inference/compute_llr_genome_PlantCaduceus.py \
    --genome_fasta ./reference_genome/TAIR10_Arabidopsis_thaliana.fa \
    --model_path ./PlantCaduceus_l28 \
    --output_dir ./unmask_llr/PlantCaduceus_l28_ath_512bp \
    --window_size 512 --stride 512 --gpu 0
```

**Key Arguments:**
* `--genome_fasta`: Reference FASTA; per-variant LLRs are extracted at the coordinates of that assembly.
* `--model_path`: HF checkpoint directory of the teacher (or the distilled student).
* `--output_dir`: Where the `*_llrs.pkl` shards and metadata are written.
* `--window_size` / `--stride`: Window geometry (8,192 for PlantCAD2, NTv3, PlantBiMoE and Botanic1 scripts).
* `--chromosomes`: Chromosome set to score (defaults to the five Arabidopsis chromosomes).

The other teacher scripts (`compute_llr_genome_{plantcad2,gpn,ntv3,botanic1}.py`) share this interface, and the released `*-vep` datasets already contain their outputs, so re-scoring is only needed when changing the model or the variant set.

**Performance Reference:**
* **Hardware**: 2x NVIDIA GeForce RTX 4090
* Scoring and distillation for all three species fit comfortably on this single workstation.

## 3. Distillation (Arabidopsis student) ⚡

Distil the teacher-ensemble LLRs into a PlantCaduceus-l28 student with a mean-squared-error loss:

```bash
python code/distillation/train_cod_plantcaduceus_arabidopsis.py \
    --data_path ./unmask_llr/Q75_k4_ath_512bp/Q75_k4_llrs.pkl \
    --model_path ./PlantCaduceus_l28 \
    --output_dir ./ath_train_outputs/PlantVEP-Distill-Ath \
    --chrs all --lr 2e-4 --warmup_steps 1000
```

**Key Arguments:**
* `--data_path`: Per-variant soft labels (the ensemble LLR pickle; the released `Q75_k4` cache in the Ath dataset reproduces the manuscript).
* `--model_path`: Initial weights (pretrained PlantCaduceus-l28).
* `--output_dir`: Checkpoints are written every 0.5 epoch for student selection.
* `--chrs`: Chromosome subset for the ablation students reported in the paper.

## 4. Reproduce figures & tables 📊

All analysis figures and case-study tables are reproduced in the species notebooks:

| Notebook | Description |
| :--- | :--- |
| [`notebooks/Ath/arabidopsis_variant_analysis.ipynb`](./notebooks/Ath/arabidopsis_variant_analysis.ipynb) | Arabidopsis panels: rare-variant enrichment, AUROC, GPN-Star benchmark, 19 EMS mutations. |
| [`notebooks/Rice/rice_variant_analysis.ipynb`](./notebooks/Rice/rice_variant_analysis.ipynb) | Rice panels: enrichment, AUROC, 19 causal mutations with paired Wilcoxon statistics. |
| [`notebooks/Maize/maize_variant_analysis.ipynb`](./notebooks/Maize/maize_variant_analysis.ipynb) | Maize panels: enrichment, AUROC, 15 causal mutations. |
| [`notebooks/CrossSpecies/cross_species_transfer.ipynb`](./notebooks/CrossSpecies/cross_species_transfer.ipynb) | Cross-species transfer matrix (odds ratios and AUROCs). |

The `data/` directory contains three precomputed case-study tables:

- `ath_validated_19_percentiles_long.csv`: scores and genome-wide percentiles for 19 candidate Arabidopsis EMS mutations.
- `rice_validated_19_percentiles_long.csv`: scores and percentiles for 19 validated rice causal mutations.
- `maize_validated_15_percentiles_long.csv`: scores and percentiles for 15 validated maize causal mutations.

Here, `*-vep` refers to the Hugging Face dataset repositories listed above, not a file format. Download the dataset required for a species, set `PLANTVEP_RAW_ROOT` to the corresponding species directory (for example, `/path/to/huggingface/Ath`), and run the notebook. Figures are written next to each notebook.

## Paths and optional settings

| Variable | Purpose |
| :--- | :--- |
| `PLANTVEP_REPO_ROOT` | Local repository root containing `code/`, `data/`, and `notebooks/`. The training script detects it automatically; the Rice and Maize notebooks use it to locate the case-study CSV files. |
| `PLANTVEP_RAW_ROOT` | Species-specific dataset directory containing `unmask_llr/`, such as `/path/to/huggingface/Ath` or `/path/to/huggingface/Rice`. |
| `PLANTVEP_ARIAL_PATH` | Optional path to an Arial `.ttf` file. This only changes the figure font and does not affect analysis results. |

## Citation

Manuscript in preparation.

## License

MIT. See [LICENSE](./LICENSE).
