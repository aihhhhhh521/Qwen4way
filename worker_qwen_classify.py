import argparse
import json
import re
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from config_local import (
    MODEL_NAME,
    JSONL_DIR,
    PARQUET_BATCH_SIZE,
    PROMPT_BATCH_SIZE,
    MAX_INPUT_CHARS,
    MAX_NEW_TOKENS,
    QUANT_MODE,
    RETURN_REASON,
)

LABELS = ["城市、建筑", "室内", "自然", "静物", "人像"]


def build_prompt(items):
    lines = []
    for i, item in enumerate(items, start=1):
        pid = str(item["photo_id"])
        txt = str(item.get("text_for_cls", "") or "").strip()[:MAX_INPUT_CHARS]
        lines.append(f"[{i}] photo_id={pid}\n{txt}")
    samples = "\n\n".join(lines)

    reason_clause = ', "reason": "..."' if RETURN_REASON else ""

    return f"""请把下面每条 Unsplash 图片元数据归为 5 类之一：
城市、建筑 / 室内 / 自然 / 静物 / 人像

判定优先级：
人像 > 室内 > 城市、建筑 > 自然 > 静物

要求：
1. 每条输入都必须返回一项结果
2. photo_id 必须原样回填
3. 只输出 JSON，不要输出任何解释
4. 输出格式必须是：
{{
  "items": [
    {{
      "photo_id": "...",
      "label": "自然",
      "confidence": 0.91{reason_clause}
    }}
  ]
}}

待分类样本：
{samples}
""".strip()


def load_model():
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME,
        trust_remote_code=True,
        local_files_only=True,
    )

    if QUANT_MODE == "4bit":
        from transformers import BitsAndBytesConfig
        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
        )
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME,
            quantization_config=quant_config,
            device_map={"": 0},
            trust_remote_code=True,
            local_files_only=True,
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME,
            torch_dtype=torch.bfloat16,
            device_map={"": 0},
            trust_remote_code=True,
            local_files_only=True,
        )

    model.eval()
    return tokenizer, model


def generate_json(tokenizer, model, prompt):
    messages = [
        {"role": "system", "content": "你是严格的图片元数据分类器，只输出 JSON。"},
        {"role": "user", "content": prompt},
    ]

    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    inputs = tokenizer([text], return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            temperature=0.0,
            pad_token_id=tokenizer.eos_token_id,
        )

    new_tokens = outputs[:, inputs.input_ids.shape[1]:]
    out_text = tokenizer.batch_decode(new_tokens, skip_special_tokens=True)[0]
    return out_text


def parse_json_result(raw_text):
    m = re.search(r"\{.*\}", raw_text, re.S)
    if not m:
        raise ValueError("No JSON object found")
    obj = json.loads(m.group(0))
    items = obj.get("items", [])
    if not isinstance(items, list):
        raise ValueError("items is not a list")
    return items


def classify_batch(tokenizer, model, rows):
    prompt = build_prompt(rows)
    raw = generate_json(tokenizer, model, prompt)
    parsed = parse_json_result(raw)

    got = {}
    for x in parsed:
        pid = str(x.get("photo_id", "")).strip()
        label = x.get("label", "")
        conf = float(x.get("confidence", 0.0))
        reason = str(x.get("reason", "")).strip() if RETURN_REASON else ""

        if label not in LABELS:
            continue
        got[pid] = {
            "photo_id": pid,
            "label": label,
            "confidence": max(0.0, min(1.0, conf)),
            "reason": reason,
            "ok": True,
            "error": "",
        }

    expected = [str(x["photo_id"]) for x in rows]
    if len(got) != len(expected):
        raise ValueError(f"missing results: expected={len(expected)}, got={len(got)}")

    return [got[pid] for pid in expected]


def classify_with_fallback(tokenizer, model, rows):
    try:
        return classify_batch(tokenizer, model, rows)
    except Exception as e:
        if len(rows) == 1:
            pid = str(rows[0]["photo_id"])
            return [{
                "photo_id": pid,
                "label": None,
                "confidence": 0.0,
                "reason": "",
                "ok": False,
                "error": str(e)[:1000],
            }]

        mid = len(rows) // 2
        left = classify_with_fallback(tokenizer, model, rows[:mid])
        right = classify_with_fallback(tokenizer, model, rows[mid:])
        return left + right


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, required=True)
    parser.add_argument("--worker-id", type=int, required=True)
    args = parser.parse_args()

    input_path = Path(args.input)
    out_jsonl = JSONL_DIR / f"results_worker_{args.worker_id}.jsonl"

    tokenizer, model = load_model()

    pf = pq.ParquetFile(input_path)

    with out_jsonl.open("w", encoding="utf-8") as f:
        micro_batch = []

        for batch in tqdm(pf.iter_batches(batch_size=PARQUET_BATCH_SIZE), desc=f"worker-{args.worker_id}"):
            df = batch.to_pandas()
            rows = df[["photo_id", "text_for_cls"]].to_dict(orient="records")

            for row in rows:
                micro_batch.append(row)
                if len(micro_batch) >= PROMPT_BATCH_SIZE:
                    results = classify_with_fallback(tokenizer, model, micro_batch)
                    for r in results:
                        f.write(json.dumps(r, ensure_ascii=False) + "\n")
                    f.flush()
                    micro_batch = []

        if micro_batch:
            results = classify_with_fallback(tokenizer, model, micro_batch)
            for r in results:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
            f.flush()

    print(f"[OK] worker {args.worker_id} done: {out_jsonl}")


if __name__ == "__main__":
    main()