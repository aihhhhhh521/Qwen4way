#!/usr/bin/env bash
set -euo pipefail

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TRANSFORMERS_NO_ADVISORY_WARNINGS=1

CUDA_VISIBLE_DEVICES=1 python worker_qwen_classify.py --worker-id 1 --input outputs/shards/need_llm_part_1.parquet > worker1.log 2>&1 &
PID1=$!

CUDA_VISIBLE_DEVICES=2 python worker_qwen_classify.py --worker-id 2 --input outputs/shards/need_llm_part_2.parquet > worker2.log 2>&1 &
PID2=$!

wait $PID1 $PID2
echo "[OK] all workers finished"