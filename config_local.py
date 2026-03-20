from pathlib import Path

NEED_LLM_FILE = Path("./need_llm.parquet")
OUTPUT_DIR = Path("./outputs")
SHARD_DIR = OUTPUT_DIR / "shards"
JSONL_DIR = OUTPUT_DIR / "jsonl"
MERGED_DIR = OUTPUT_DIR / "merged"

for p in [OUTPUT_DIR, SHARD_DIR, JSONL_DIR, MERGED_DIR]:
    p.mkdir(parents=True, exist_ok=True)

MODEL_NAME = "/data2/szz2026/Qwen4way/models/Qwen2.5-7B-Instruct5-7B-Instruct"

NUM_SHARDS = 4
PARQUET_BATCH_SIZE = 4096
PROMPT_BATCH_SIZE = 8
MAX_INPUT_CHARS = 600
MAX_NEW_TOKENS = 256

QUANT_MODE = "4bit"
RETURN_REASON = False