from pathlib import Path
import pandas as pd
from config_local import JSONL_DIR, MERGED_DIR

def main():
    files = sorted(JSONL_DIR.glob("results_worker_*.jsonl"))
    if not files:
        raise FileNotFoundError("No worker result files found")

    dfs = []
    for fp in files:
        df = pd.read_json(fp, lines=True)
        dfs.append(df)

    merged = pd.concat(dfs, ignore_index=True)
    merged = merged.drop_duplicates(subset=["photo_id"], keep="last")

    out_parquet = MERGED_DIR / "qwen_classified.parquet"
    out_csv = MERGED_DIR / "qwen_classified.csv"

    merged.to_parquet(out_parquet, index=False)
    merged.to_csv(out_csv, index=False, encoding="utf-8-sig")

    print("[OK] merged:", out_parquet)
    print("[OK] merged:", out_csv)
    print(merged["ok"].value_counts(dropna=False))

if __name__ == "__main__":
    main()