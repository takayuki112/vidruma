"""ReefNet-1.0 (ReefNet/ReefNet-1.0 on Hugging Face): ~5.9M point annotations from 86 CoralNet sources.

Licence: CC-BY-NC-SA-4.0. Paper: https://arxiv.org/abs/2510.16822
Images are not included; they come from CoralNet (see ``vidruma.data.coralnet``).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.csv as pcsv
import pyarrow.parquet as pq

HF_REPO = "ReefNet/ReefNet-1.0"
CSV_NAME = "All_ReefNet_annotations.csv"
COLUMNS = [
    "CoralNet_source", "Image_name", "Row", "Column", "CoralNet_label", "Sorted_ReefNet_label",
    "Condition_indication", "Growthform", "Taxonomic_rank_CoralNet_label", "Broad_category",
    "Train_or_Test", "Ecoregion", "Province", "Realm", "Resolution", "Sourcelink",
]


def download(root: Path = Path("data/reefnet")) -> Path:
    from huggingface_hub import snapshot_download

    snapshot_download(HF_REPO, repo_type="dataset", local_dir=root)
    return root


def to_parquet(root: Path = Path("data/reefnet")) -> Path:
    """Stream the 3 GB CSV into a ~30 MB zstd Parquet with the useful columns (about 10 s)."""
    out = root / "annotations.parquet"
    if out.exists():
        return out
    reader = pcsv.open_csv(
        root / CSV_NAME,
        read_options=pcsv.ReadOptions(block_size=1 << 26),
        convert_options=pcsv.ConvertOptions(include_columns=COLUMNS, null_values=["NA", "NANA", ""],
                                            column_types={"Row": pa.int32(), "Column": pa.int32()}),
    )
    writer = None
    tmp = out.with_suffix(".tmp")
    for batch in reader:
        table = pa.Table.from_batches([batch])
        writer = writer or pq.ParquetWriter(tmp, table.schema, compression="zstd")
        writer.write_table(table)
    writer.close()
    tmp.rename(out)
    return out


def load(root: Path = Path("data/reefnet")) -> pd.DataFrame:
    df = pd.read_parquet(to_parquet(root))
    # The source CSV mixes non-breaking spaces into region names ("Western\xa0Indian\xa0Ocean").
    for col in ("Realm", "Province", "Ecoregion", "CoralNet_source", "Broad_category"):
        df[col] = df[col].str.replace("\xa0", " ", regex=False).str.strip()
    df["source_id"] = df["Sourcelink"].str.extract(r"/source/(\d+)/")[0].astype("Int64")
    return df


def sources(root: Path = Path("data/reefnet")) -> pd.DataFrame:
    """Per-source metadata (one row per CoralNet source), with the numeric CoralNet id."""
    md = pd.read_excel(root / "Metadata_ReefNet_by_CoralNet_sources.xlsx", sheet_name="CoralNet sources")
    md["source_id"] = md["link"].str.extract(r"/source/(\d+)/")[0].astype(int)
    return md
