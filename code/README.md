# Active code

This directory contains the supported training, inference and preprocessing
entrypoints for the Arabidopsis reference pipeline of PlantVEP-Distill.

Runtime contract:

- Set `PLANTVEP_REPO_ROOT` for a non-default checkout.
- Cluster-path defaults are overridable per script through the `PLANTVEP_*`
  environment variables named in each entry point's constants.
- Caduceus inference requires CUDA, Triton, `mamba_ssm`, and the project model
  remote code; CPU is not a supported path for these fused layers.
- Maize inference defaults to NC_050096.1 through NC_050105.1 only; pass
  `--chromosomes` explicitly when changing the target set.
- The shipped `result_all.parquet` score columns are already minor-allele
  fold-corrected. Raw cache pickles remain ALT-vs-REF inputs.

Rice student inference uses only `inference/compute_llr_rice.py`, which loads
the released `xxl0001/PlantVEP-Distill-Rice` 2.0-epoch checkpoint from
Hugging Face.

Historical figure, evaluation and ensemble-search scripts are not shipped; the
species notebooks are the supported regeneration path for every analysis figure
and case-study table.
