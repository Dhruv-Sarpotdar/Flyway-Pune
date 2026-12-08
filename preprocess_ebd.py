from pathlib import Path
import sys
import zipfile
import pandas as pd

RAW_DIR = Path("data/raw")
OUT_PATH = Path("data/processed/pune_ebd_2021_2025.parquet")

USECOLS = [
    "SAMPLING EVENT IDENTIFIER",
    "COMMON NAME",
    "SCIENTIFIC NAME",
    "CATEGORY",
    "OBSERVATION COUNT",
    "OBSERVATION DATE",
    "LOCALITY",
    "LOCALITY TYPE",
    "LATITUDE",
    "LONGITUDE",
    "PROTOCOL NAME",
    "DURATION MINUTES",
    "EFFORT DISTANCE KM",
    "ALL SPECIES REPORTED",
    "APPROVED",
    "REVIEWED",
]


def find_source_file(explicit_path: str | None = None) -> Path:
    if explicit_path:
        p = Path(explicit_path)
        if not p.exists():
            raise FileNotFoundError(f"Specified file not found: {p}")
        return p

    zips = sorted(RAW_DIR.glob("*.zip"), key=lambda p: p.stat().st_mtime, reverse=True)
    if zips:
        return zips[0]

    txts = sorted(RAW_DIR.glob("*.txt"), key=lambda p: p.stat().st_mtime, reverse=True)
    if txts:
        return txts[0]

    raise FileNotFoundError(
        f"No .zip or .txt eBird file found in {RAW_DIR}. Drop your new download there first."
    )


def process_dataframe(reader) -> pd.DataFrame:
    chunks = []
    for chunk in reader:
        df = chunk[chunk["CATEGORY"] == "species"].copy()
        dates = pd.to_datetime(df["OBSERVATION DATE"], errors="coerce")
        df["year"] = dates.dt.year
        df["month"] = dates.dt.month
        df["obs_count_num"] = pd.to_numeric(
            df["OBSERVATION COUNT"].replace("X", pd.NA), errors="coerce"
        )
        df["is_complete"] = df["ALL SPECIES REPORTED"] == 1
        chunks.append(df)
    return pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame()


def preprocess_ebd(source_path: Path | None = None, out_path: Path = OUT_PATH) -> Path:
    src = source_path or find_source_file()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if src.suffix.lower() == ".zip":
        with zipfile.ZipFile(src, "r") as zf:
            txt_members = [n for n in zf.namelist() if n.lower().endswith(".txt")]
            if not txt_members:
                raise ValueError(f"No .txt file found inside archive: {src}")
            with zf.open(txt_members[0]) as handle:
                reader = pd.read_csv(
                    handle,
                    sep="\t",
                    usecols=lambda c: c in USECOLS,
                    chunksize=250_000,
                    low_memory=False,
                )
                cleaned = process_dataframe(reader)
    else:
        reader = pd.read_csv(
            src,
            sep="\t",
            usecols=lambda c: c in USECOLS,
            chunksize=250_000,
            low_memory=False,
        )
        cleaned = process_dataframe(reader)

    try:
        cleaned.to_parquet(out_path, index=False)
        return out_path
    except ImportError:
        fallback = out_path.with_suffix(".csv")
        cleaned.to_csv(fallback, index=False)
        return fallback


if __name__ == "__main__":
    arg_file = sys.argv[1] if len(sys.argv) > 1 else None
    saved = preprocess_ebd(Path(arg_file) if arg_file else None)
    print(f"Saved processed dataset to: {saved} ({saved.stat().st_size / (1024*1024):.1f} MB)")