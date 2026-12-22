#!/usr/bin/env python3
import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

BASE = Path("/root/private_data/xlxiang/MTEDF/github/experiments/maize_vep").resolve()
DATA = (BASE / "data").resolve()
RESULTS = (BASE / "results" / "conservation").resolve()
SOURCE = (DATA / "input_variants" / "variants.parquet").resolve()
OUTPUT = (DATA / "input_variants" / "variants_conservation_complete.parquet").resolve()
TEMPORARY_OUTPUT = (DATA / "input_variants" / "variants_conservation_complete.parquet.tmp").resolve()
METADATA_OUTPUT = (RESULTS / "variants_conservation_complete.metadata.json").resolve()
CACHE = (DATA / "conservation_scores" / "agpv3_numpy").resolve()
LIFTOVER_SCRIPT = (BASE / "scripts" / "maize_conservation_odds.py").resolve()


def require_within(path, root):
    if os.path.commonpath((str(path), str(root))) != str(root):
        raise ValueError(f"Path is outside the permitted directory: {path}")
    return path


for candidate, allowed_root in (
    (SOURCE, DATA), (OUTPUT, DATA), (TEMPORARY_OUTPUT, DATA),
    (METADATA_OUTPUT, RESULTS), (CACHE, DATA), (LIFTOVER_SCRIPT, BASE),
):
    require_within(candidate, allowed_root)


def load_liftover_module():
    spec = importlib.util.spec_from_file_location("maize_conservation", LIFTOVER_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    source = pq.ParquetFile(SOURCE)
    phastcons = {str(c): np.load(CACHE / f"PhastCons.chr{c}.npy", mmap_mode="r") for c in range(1, 11)}
    phylop = {str(c): np.load(CACHE / f"PhyloP.chr{c}.npy", mmap_mode="r") for c in range(1, 11)}
    liftover = load_liftover_module()
    chain_v5_v4 = liftover.chain(liftover.C54)
    chain_v4_v3 = liftover.chain(liftover.C43)
    writer = None
    stats = {"input_rows": 0, "v5_to_v4": 0, "v4_to_v3": 0, "conservation_complete": 0, "cross_chromosome_complete": 0}

    for row_group in range(source.metadata.num_row_groups):
        table = source.read_row_group(row_group)
        chrom = np.asarray(table["chrom"].to_pylist(), dtype=np.int16)
        pos0 = table["pos"].to_numpy(zero_copy_only=False).astype(np.int64) - 1
        chrom4, pos4 = liftover.lift(chrom, pos0, chain_v5_v4)
        chrom3, pos3 = liftover.lift(chrom4, pos4, chain_v4_v3)
        mapped = pos3 >= 0
        phastcons_score = np.full(len(table), np.nan, dtype=np.float32)
        phylop_score = np.full(len(table), np.nan, dtype=np.float32)

        for chromosome in np.unique(chrom3[mapped]):
            key = str(chromosome)
            if key not in phastcons:
                continue
            indices = np.flatnonzero(mapped & (chrom3 == chromosome))
            indices = indices[pos3[indices] < len(phastcons[key])]
            phastcons_score[indices] = phastcons[key][pos3[indices]]
            phylop_score[indices] = phylop[key][pos3[indices]]

        keep = np.isfinite(phastcons_score) & np.isfinite(phylop_score)
        filtered = table.filter(pa.array(keep))
        filtered = filtered.append_column("PhastCons", pa.array(-phastcons_score[keep]))
        filtered = filtered.append_column("PhyloP", pa.array(-phylop_score[keep]))
        if writer is None:
            writer = pq.ParquetWriter(TEMPORARY_OUTPUT, filtered.schema, compression="zstd")
        if len(filtered):
            writer.write_table(filtered)

        stats["input_rows"] += len(table)
        stats["v5_to_v4"] += int((pos4 >= 0).sum())
        stats["v4_to_v3"] += int(mapped.sum())
        stats["conservation_complete"] += int(keep.sum())
        stats["cross_chromosome_complete"] += int((keep & (chrom3 != chrom)).sum())
        print("row_group", row_group + 1, "of", source.metadata.num_row_groups, stats, flush=True)

    writer.close()
    TEMPORARY_OUTPUT.replace(OUTPUT)
    metadata = {
        "source": str(SOURCE), "output": str(OUTPUT),
        "score_direction": "negative raw; lower is more conserved",
        "assembly_mapping": "RefGen_v5 -> RefGen_v4 -> AGPv3",
        "columns_added": ["PhastCons", "PhyloP"], **stats,
    }
    with METADATA_OUTPUT.open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)
    print(json.dumps(metadata, indent=2), flush=True)


if __name__ == "__main__":
    main()
