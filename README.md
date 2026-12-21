# PlantVEP-Distill: Distilling multiple genomic foundation models for variant effect prediction in plants

PlantVEP-Distill predicts the functional impact of single-nucleotide variants in plants.
Each species model is a PlantCaduceus-l28 backbone fine-tuned (distilled) on the
per-variant log-likelihood-ratio (LLR) ensemble of several plant genomic language
models, and is evaluated zero-shot on rare-vs-common enrichment, missense-vs-
synonymous discrimination and experimentally validated causal mutations.

## Models and datasets (Hugging Face)

Weights and genome-wide score caches are not redistributed in this repository;
they are published on Hugging Face:

| Type | Repository | Contents |
|---|---|---|
| model | `xxl0001/PlantVEP-Distill-Ath` | Arabidopsis student checkpoint (HF format) |
| model | `xxl0001/PlantVEP-Distill-Rice` | rice student checkpoint |
| model | `xxl0001/PlantVEP-Distill-Maize` | maize student checkpoint |
| dataset | `xxl0001/PlantVEP-Distill-Ath-vep` | TAIR10 reference, 1001G variants, conservation tracks, per-model genome-wide LLR caches, `result_all.parquet` |
| dataset | `xxl0001/PlantVEP-Distill-Rice-vep` | IRGSP-1.0 reference, 3K Rice Genomes variants, conservation tracks, LLR caches, `result_all.parquet` |
| dataset | `xxl0001/PlantVEP-Distill-Maize-vep` | B73 v5 reference, MaizeGDB variants, conservation tracks, LLR caches, `result_all.parquet` |

Evaluation headlines (rare-variant enrichment odds ratio / missense-vs-synonymous
AUROC): Ath 10.96 / 0.705, Rice 13.69 / 0.598, Maize 6.23 / 0.639.

## Repository layout

```
data/         flat case-study tables: ath_validated_19, rice_validated_19,
              maize_validated_15 percentiles (one row per variant x model)
notebooks/    Ath/ Rice/ Maize/ CrossSpecies/ analysis notebooks; every
              analysis figure and case-study table is rendered here
code/
  inference/      genome-wide LLR scoring for the Arabidopsis teacher models
  distillation/   Arabidopsis soft-label distillation and training
  preprocessing/  variant filtering for the Arabidopsis variant panel
PIPELINE.md   stage-by-stage map from manuscript panel A to these files
LICENSE       Apache-2.0
```

## Paths and environment

Scripts and notebooks take their roots from environment variables and fall back
to the author's cluster layout:

- `PLANTVEP_REPO_ROOT` - repository root used by `code/` entry points
- `PLANTVEP_RAW_ROOT` - per-notebook raw cache root (the `huggingface/<species>`
  layout published as the `*-vep` datasets)
- `PLANTVEP_ARIAL_PATH` - optional Arial font for figure rendering; without it
  matplotlib's default font is used

The notebooks derive the repository root from their own location
(`Path.cwd().parents[1]`) and read the case-study tables from `data/`.

## Reproduction

1. Score every variant with each teacher model:
   `code/inference/compute_llr_genome_*.py` (512 bp or 8,192 bp non-overlapping
   windows, `LLR = logP(alt) - logP(ref)` after the A/C/G/T softmax).
2. Standardization constants for distillation: `code/inference/cal_mu_sig.py`.
3. Distil the students: `code/distillation/train_cod_plantcaduceus_arabidopsis.py`
   (Arabidopsis), `code/distillation/distill_cod_top3mean_full5ep.py` (rice),
   `code/distillation/distill_cod_maize_top3mean.py` (maize).
4. Evaluate and render figures: the notebooks read `data/*.csv` plus the `*-vep`
   datasets and write every analysis figure into `notebooks/<species>/`.

## What is not in this repository

- Model weights and genome-wide caches: see the Hugging Face table above.
- Standalone ensemble-search and panel-rendering scripts from earlier
  iterations: superseded by the notebook cells; the shipped `*_bestperk.tsv`
  tables record the ensemble-search results.

## License

Apache-2.0.

## Citation

Manuscript in preparation.
