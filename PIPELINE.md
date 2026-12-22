# Pipeline coverage (mirrors panel A of the main figure)

Panel A describes five stages. This repository ships the **Arabidopsis
reference pipeline** as runnable code; the rice and maize analyses are
reproduced through the species notebooks together with the published
Hugging Face `*-vep` datasets and checkpoints.

Status: **present** = runnable script included, **notebook** = implemented
inside the species notebook, **dataset** = genome-wide caches or weights
shipped on Hugging Face rather than in this repository.

All script paths below are relative to `code/`.

## Stage 1 - Genome-wide LLR computation

| Species | Where | Status |
|---|---|---|
| Arabidopsis (all five teacher scripts) | `inference/compute_llr_genome_{PlantCaduceus,plantcad2,gpn,ntv3,botanic1}.py` | present |
| Rice | genome-wide caches in `xxl0001/PlantVEP-Distill-Rice-vep`; evaluation in `notebooks/Rice/` | dataset |
| Maize | genome-wide caches in `xxl0001/PlantVEP-Distill-Maize-vep`; evaluation in `notebooks/Maize/` | dataset |
| cross-species transfer | student scores in the `*-vep` datasets; matrix in `notebooks/CrossSpecies/` | dataset |

Convention: non-overlapping windows of 512 bp (PlantCaduceus, GPN) or 8,192 bp
(PlantCAD2, NTv3, PlantBiMoE, Botanic1); `LLR[i,a] = logP(a|ctx) - logP(ref|ctx)`
using the log-softmax values for the alternate and reference tokens. Per-model caches are merged into
`result_all.parquet`; the merged tables ship in the `*-vep` datasets. The Ath
student reuses the PlantCaduceus scorer with the distilled checkpoint.

## Stage 2 - Single-model benchmark and choice of the student backbone

`notebooks/Ath/arabidopsis_variant_analysis.ipynb` (odds-ratio and AUROC panels,
GPN-Star benchmark, EMS loci) with the ensemble-search record in
`notebooks/Ath/ath_bestperk.tsv`. Among the ten eligible teachers, PlantCaduceus_l28
had the highest individual rare-variant enrichment and served as the student backbone.

## Stage 3 - Ensemble strategy selection (K x aggregation)

The species notebooks read the archived search results in
`notebooks/<species>/*_bestperk.tsv` and display the maximum odds ratio for
each combination of ensemble size and aggregation rule. The selected teachers were

- Arabidopsis, Q75 of PlantCaduceus_l28, PlantCaduceus_l32, PlantCAD2-S and PlantCAD2-L.
- Rice, mean of PlantVEP-Distill-Ath, PlantCAD2-L and NTv3-650M (Pre).
- Maize, mean of PlantCaduceus_l20, PlantCAD2-M and PlantCAD2-L.

## Stage 4 - Soft label and distillation

| Species | Distillation / training | Status |
|---|---|---|
| Arabidopsis | `distillation/train_cod_plantcaduceus_arabidopsis.py` | present |
| Rice | checkpoint published as `xxl0001/PlantVEP-Distill-Rice` | dataset |
| Maize | checkpoint published as `xxl0001/PlantVEP-Distill-Maize` | dataset |

The [Arabidopsis trainer](./code/distillation/train_cod_plantcaduceus_arabidopsis.py)
is a reconstruction of the reported procedure. It reads precomputed Q75 labels
and uses the fixed `--mu_base`, `--mu_target` and `--sig` values in the training
configuration. It minimizes the mean squared difference between standardized
predictions and targets for finite, non-reference substitutions at A/C/G/T sites.
The older `inference/cal_mu_sig.py` utility summarizes base-model scores only.
The original estimation of both centers and the shared scale is not fully
documented in this repository.

The full run exports six half-epoch snapshots over three epochs for downstream
enrichment evaluation. Subset runs evaluate loss on the second half of TAIR10
chromosome 5 every 500 optimizer updates and retain the best model, with a
patience of two checks. See [training commands](./README.md#whole-genome-training).

## Stage 5 - Evaluation panels

| Panel | Content | Where |
|---|---|---|
| Fig 1B-D | Arabidopsis OR, AUROC, GPN-Star benchmark | `notebooks/Ath/` |
| Fig 1E, Table 1 | 19 Arabidopsis EMS mutations | `notebooks/Ath/`, `data/ath_validated_19_percentiles_long.csv` |
| Fig 1F-G | rice OR, AUROC | `notebooks/Rice/` |
| Fig 1H-I, Table 2 | 19 rice causal mutations, paired Wilcoxon | `notebooks/Rice/`, `data/rice_validated_19_percentiles_long.csv` |
| SI Fig 5-7, Table 3 | maize OR, AUROC, 15 causal mutations | `notebooks/Maize/`, `data/maize_validated_15_percentiles_long.csv` |
| SI Fig 8 | cross-species transfer matrix | `notebooks/CrossSpecies/` |

## Stage 6 - Figures

The notebooks render every analysis figure into `notebooks/<species>/`.
Manuscript artboards (fixed-size panels) are assembled from these renders
outside this repository.

## Known gaps

1. Rice and maize genome-wide scoring and distillation scripts are not
   included in this repository; their outputs are published as the `*-vep`
   datasets and the PlantVEP-Distill model checkpoints.
2. Standalone ensemble-search scripts are not included; the notebook cells and
   the shipped `*_bestperk.tsv` tables are the record of those searches.
