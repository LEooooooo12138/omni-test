#!/usr/bin/env python3
"""clean_corpus.py — 4-stage Russian Wiki cleaning pipeline
Input:  resource/data/text/wiki_ru.jsonl ({"text": "..."})
Output: resource/data/text/ru_corpus_clean.jsonl ({"text": "..."})
CPU-only, streaming, memory <2GB
"""
import json
import os
import re
from pathlib import Path
from tqdm import tqdm

BASE = Path(__file__).resolve().parent.parent
INPUT_PATH = BASE / "resource" / "data" / "text" / "wiki_ru.jsonl"
OUTPUT_PATH = BASE / "resource" / "data" / "text" / "ru_corpus_clean.jsonl"
FASTTEXT_MODEL = BASE / "resource" / "data" / "models" / "lid.176.bin"

LANG_CONFIDENCE = 0.9
MIN_LENGTH = 50
MAX_LENGTH = 32768

# Cyrillic range + basic punctuation allowed
CYRILLIC_RE = re.compile(
    r"[^\u0400-\u04FF"
    r"\u0020-\u002F\u003A-\u0040\u005B-\u0060\u007B-\u007E"
    r"\u00AB\u00BB\u2010-\u2015\u2018-\u201D\u2026\u20BD\n]"
)


def count_lines(path):
    with open(path, "rb") as f:
        return sum(1 for _ in f)


# ---- Stage 1: fastText language detection ----
def stage_lang_filter(input_path, output_path, model_path, confidence):
    import fasttext
    model = fasttext.load_model(str(model_path))
    with open(input_path, "r", encoding="utf-8") as fin, \
         open(output_path, "w", encoding="utf-8") as fout:
        for line in tqdm(fin, desc="Stage 1: lang filter", unit=" lines"):
            try:
                obj = json.loads(line)
                text = obj.get("text", "").strip()
                if not text:
                    continue
                flat = text.replace("\n", " ")
                pred = model.predict(flat, k=1)
                lang = pred[0][0].replace("__label__", "")
                score = pred[1][0]
                if lang == "ru" and score >= confidence:
                    fout.write(json.dumps({"text": text}, ensure_ascii=False) + "\n")
            except (json.JSONDecodeError, Exception):
                continue


# ---- Stage 2: MinHash LSH dedup ----
def stage_dedup(input_path, output_path):
    from datasketch import MinHash, MinHashLSH
    lsh = MinHashLSH(threshold=0.8, num_perm=128)
    kept = []
    with open(input_path, "r", encoding="utf-8") as f:
        for i, line in enumerate(tqdm(f, desc="Stage 2a: build index", unit=" lines")):
            text = json.loads(line)["text"]
            m = MinHash(num_perm=128)
            for word in text.split():
                m.update(word.encode("utf-8"))
            if not lsh.query(m):
                kept.append(i)
                lsh.insert(i, m)
    kept_set = set(kept)
    total = len(kept_set)
    with open(input_path, "r", encoding="utf-8") as fin, \
         open(output_path, "w", encoding="utf-8") as fout:
        for i, line in enumerate(tqdm(fin, desc="Stage 2b: write deduped", total=total, unit=" lines")):
            if i in kept_set:
                fout.write(line)


# ---- Stage 3: length + character quality filter ----
def stage_quality_filter(input_path, output_path):
    with open(input_path, "r", encoding="utf-8") as fin, \
         open(output_path, "w", encoding="utf-8") as fout:
        for line in tqdm(fin, desc="Stage 3: quality filter", unit=" lines"):
            obj = json.loads(line)
            text = obj["text"].strip()
            if len(text) < MIN_LENGTH or len(text) > MAX_LENGTH:
                continue
            non_cyrillic = len(CYRILLIC_RE.findall(text))
            if non_cyrillic / max(len(text), 1) > 0.05:
                continue
            fout.write(json.dumps({"text": text}, ensure_ascii=False) + "\n")


# ---- Main ----
if __name__ == "__main__":
    print(f"Input:  {INPUT_PATH}")
    print(f"Output: {OUTPUT_PATH}")
    print(f"Model:  {FASTTEXT_MODEL}\n")

    stage1_out = OUTPUT_PATH.parent / "ru_stage1_lang.jsonl"
    stage2_out = OUTPUT_PATH.parent / "ru_stage2_dedup.jsonl"

    print("=== Stage 1: Language filtering ===")
    stage_lang_filter(INPUT_PATH, stage1_out, FASTTEXT_MODEL, LANG_CONFIDENCE)

    print("\n=== Stage 2: Deduplication ===")
    stage_dedup(stage1_out, stage2_out)

    print("\n=== Stage 3: Quality filtering ===")
    stage_quality_filter(stage2_out, OUTPUT_PATH)

    for tmp in [stage1_out, stage2_out]:
        if tmp.exists():
            tmp.unlink()

    input_lines = count_lines(INPUT_PATH)
    output_lines = count_lines(OUTPUT_PATH)
    pct = output_lines / max(input_lines, 1) * 100
    print(f"\nDone. {input_lines} -> {output_lines} lines ({pct:.1f}% retained)")
