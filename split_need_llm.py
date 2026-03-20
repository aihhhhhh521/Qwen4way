from pathlib import Path
import pyarrow as pa
import pyarrow.parquet as pq
import pandas as pd
from config_local import NEED_LLM_FILE, SHARD_DIR, NUM_SHARDS, PARQUET_BATCH_SIZE

def main():
    pf = pq.ParquetFile(NEED_LLM_FILE)

    writers = [None] * NUM_SHARDS
    global_row_id = 0

    for batch in pf.iter_batches(batch_size=PARQUET_BATCH_SIZE):
        df = batch.to_pandas()
        n = len(df)
        df["_row_id"] = range(global_row_id, global_row_id + n)
        df["_shard_id"] = df["_row_id"] % NUM_SHARDS
        global_row_id += n

        for shard_id in range(NUM_SHARDS):
            part = df[df["_shard_id"] == shard_id].drop(columns=["_row_id", "_shard_id"])
            if len(part) == 0:
                continue

            table = pa.Table.from_pandas(part, preserve_index=False)
            out_path = SHARD_DIR / f"need_llm_part_{shard_id}.parquet"

            if writers[shard_id] is None:
                writers[shard_id] = pq.ParquetWriter(out_path, table.schema, compression="zstd")
            else:
                table = table.cast(writers[shard_id].schema)

            writers[shard_id].write_table(table)

    for w in writers:
        if w is not None:
            w.close()

    print("[OK] split done")
    for shard_id in range(NUM_SHARDS):
        print(SHARD_DIR / f"need_llm_part_{shard_id}.parquet")

if __name__ == "__main__":
    main()