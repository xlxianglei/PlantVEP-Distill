# Active code

This directory contains the supported training, inference and preprocessing
entrypoints for the Arabidopsis reference pipeline of PlantVEP-Distill.

Runtime contract:

- Set `PLANTVEP_REPO_ROOT` for a non-default checkout.
- Cluster-path defaults are overridable per script through the `PLANTVEP_*`
  environment variables named in each entry point's constants.
- Caduceus inference requires CUDA, Triton, `mamba_ssm`, and the project model
  remote code; CPU is not a supported path for these fused layers.
- The shipped `result_all.parquet` score columns are already minor-allele
  fold-corrected. Raw cache pickles remain ALT-vs-REF inputs.

The [reconstructed Arabidopsis trainer](./distillation/train_cod_plantcaduceus_arabidopsis.py)
defaults to three epochs with half-epoch snapshots for the full genome. The
chromosome-subset runs use the second half of TAIR10 chromosome 5 for validation.
See the [training commands](../README.md#whole-genome-training) for inputs,
step counting, early stopping and model selection. The rice and maize analysis
notebooks use previously computed scores.

Historical figure, evaluation and ensemble-search scripts are not shipped; the
species notebooks are the supported regeneration path for every analysis figure
and case-study table.
