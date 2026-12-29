# PlantVEP-Distill

[![License](https://img.shields.io/badge/license-MIT-blue.svg)](./LICENSE)
[![Python Version](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)

PlantVEP-Distill predicts the functional impact of single-nucleotide variants in plants. Each species model uses a PlantCaduceus_l28 backbone distilled from an ensemble of per-variant log-likelihood ratios (LLRs). The notebooks evaluate rare-variant enrichment, missense-versus-synonymous discrimination and the ranking of experimentally validated causal mutations.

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
git clone --single-branch --branch release/plantvep-distill https://github.com/xlxianglei/PlantVEP-Distill.git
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
* `--output_dir`: Where the PlantCaduceus scorer writes `*_llrs_rank<N>.pkl` shards and `*_meta.pkl`.
* `--window_size` / `--stride`: Window geometry (8,192 for PlantCAD2, NTv3, PlantBiMoE and Botanic1 scripts).
* `--chromosomes`: Chromosome set to score (defaults to the five Arabidopsis chromosomes).

The other teacher scripts (`compute_llr_genome_{plantcad2,gpn,ntv3,botanic1}.py`) share this interface, and the released `*-vep` datasets already contain their outputs, so re-scoring is only needed when changing the model or the variant set.

**Performance Reference:**
* **Hardware**: 2x NVIDIA GeForce RTX 4090
* Scoring and distillation for all three species fit comfortably on this single workstation.

## 3. Distillation (Arabidopsis student) ⚡

The [Arabidopsis training script](./code/distillation/train_cod_plantcaduceus_arabidopsis.py) implements the Arabidopsis distillation protocol described in the manuscript. Released model weights and archived evaluation tables are provided as reference artifacts; outputs from new runs require independent evaluation.

### Whole-genome training

Run from the repository root with the pretrained [PlantCaduceus_l28](https://huggingface.co/kuleshov-group/PlantCaduceus_l28) model and the Arabidopsis `Q75_k4` teacher cache. The student minimizes the mean squared error between standardized per-base LLRs and teacher targets. Training uses 512-bp windows, a 256-bp stride and bf16 precision. Use trusted sources for the model code and pickled labels.

To download just the training inputs with the Hugging Face CLI, run

```bash
hf download kuleshov-group/PlantCaduceus_l28 --local-dir ./PlantCaduceus_l28
hf download xxl0001/PlantVEP-Distill-Ath-vep unmask_llr/Q75_k4_ath_512bp/Q75_k4_llrs.pkl \
    --repo-type dataset --local-dir .
```

Start training with

```bash
python code/distillation/train_cod_plantcaduceus_arabidopsis.py \
    --data_path ./unmask_llr/Q75_k4_ath_512bp/Q75_k4_llrs.pkl \
    --model_path ./PlantCaduceus_l28 \
    --output_dir ./ath_train_outputs/PlantVEP-Distill-Ath \
    --chrs all --lr 2e-4 --warmup_steps 1000 \
    --max_epochs 3 --save_every_epochs 0.5
```

For two GPUs, replace `python` with `accelerate launch --multi_gpu --num_processes 2`. Batch size is per process. Each learning-rate step corresponds to one optimizer update across all processes.

The run directory is `./ath_train_outputs/PlantVEP-Distill-Ath_chr_all/`. It contains `run_args.json`, `train.log`, the final model and the six evaluation snapshots in `checkpoints/epoch_{0.5,1.0,1.5,2.0,2.5,3.0}/`. Each snapshot contains model weights, tokenizer files and `distill_state.json`. The JSON records both the target epoch and actual training progress. For an odd number of updates, the midpoint rounds up to the next update within that epoch. These exports support evaluation and omit optimizer state.

**Model selection.** Score each snapshot separately with the PlantCaduceus scorer in Section 2, passing its directory as `--model_path` and a distinct `--output_dir`. Use 512-bp non-overlapping windows for scoring. The [Arabidopsis notebook](./notebooks/Ath/arabidopsis_variant_analysis.ipynb) provides the variant mapping and rare-variant enrichment calculation. The reported Arabidopsis model was selected at epoch 1.0. New runs require their own enrichment evaluation. The trainer exports the last epoch at the run root for compatibility.

For single-GPU scoring, copy each `*_llrs_rank0.pkl` to `*_llrs.pkl` in the same new output directory as its `*_meta.pkl`. The notebook's `load_ablation_llrs` function looks for the latter naming convention. Use `map_ablation_scores` and `compute_odds_ratio` with the variant table and masks initialized in the notebook. Keep these new scores separate from the archived tables. For multi-GPU scoring, combine all shards and check for duplicate segment IDs before evaluation.

### Chromosome-subset ablations

The four subset runs use the same teacher cache. They hold out the second half of TAIR10 chromosome 5 for validation, beginning at zero-based position 13,487,751 on [CP002688.1](https://www.ebi.ac.uk/ena/browser/view/CP002688.1). Only complete windows starting at or beyond that coordinate are eligible. The training and validation chromosomes must be disjoint.

```bash
for subset in 1 1,2 1,2,3 1,2,3,4; do
    python code/distillation/train_cod_plantcaduceus_arabidopsis.py \
        --data_path ./unmask_llr/Q75_k4_ath_512bp/Q75_k4_llrs.pkl \
        --model_path ./PlantCaduceus_l28 \
        --output_dir ./ath_train_outputs/ablation \
        --chrs "$subset" --val_chrs 5 --val_start 13487751 \
        --eval_steps 500 --early_stopping_patience 2
done
```

Validation runs every 500 optimizer updates. Two consecutive checks without a lower validation loss trigger early stopping. Use `best_model/` for subset evaluation. The last weights remain in `final_model/`. Each subset has its own directory, for example `ablation_chr_1_2/`. To use all of a separate validation chromosome in a custom run, set `--val_start 0`.

### Offline checks

Run `python -m unittest discover -s tests -v` with PyTorch, Accelerate, Transformers, tokenizers, NumPy and tqdm installed. The tests use a tiny local masked language model and synthetic sequences to verify scheduling, validation and checkpoint reloads, including export of shared weights. The CPU checks used Python 3.12, PyTorch 2.8.0, Transformers 4.57.3 and Accelerate 1.16.0. These versions describe the tests only. The checks do not reproduce the biological benchmarks.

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
