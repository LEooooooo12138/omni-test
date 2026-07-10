#!/usr/bin/env python3
import json, os, glob
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
DATA = BASE / "resource" / "data"

def ct(p, cpt=4):
    if not p.exists(): return 0,0
    s = p.stat().st_size; return s, s/cpt

print("="*55); print("TEXT DATA"); print("="*55)
tt = 0
for n,p in [("wiki_ru.jsonl", DATA/"text"/"wiki_ru.jsonl"),
    ("ru_corpus_clean.jsonl", DATA/"text"/"ru_corpus_clean.jsonl"),
    ("saiga_ru.jsonl", DATA/"text"/"saiga_ru.jsonl")]:
    sz,tk = ct(p); tt += tk
    print(f"  {n:<28s} {sz/1e9:5.1f}GB ~{tk/1e6:7.0f}M tokens")
print(f"  TOTAL:                 ~{tt/1e6:7.0f}M tokens")
sc = sum(1 for _ in open(DATA/"text"/"saiga_ru.jsonl",encoding="utf-8"))
print(f"  Saiga samples: {sc}")

print("\nSPEECH DATA"); print("="*55)
fl = len(glob.glob(str(DATA / "speech" / "fleurs_ru" / "*.wav")))
print(f"  Fleurs RU WAVs: {fl}")
st = 0
for n,p in [("sft_a2a_ru.parquet", DATA/"speech"/"sft_a2a_ru.parquet"),
    ("sft_dialog_ru.parquet", DATA/"speech"/"sft_dialog_ru.parquet"),
    ("sft_dialog_ru_clean.parquet", DATA/"speech"/"sft_dialog_ru_clean.parquet"),
    ("sft_fleurs_talker.parquet", DATA/"speech"/"sft_fleurs_talker.parquet")]:
    if p.exists():
        try:
            import pyarrow.parquet as pq
            r = pq.read_metadata(str(p)).num_rows; st += r
            print(f"  {n:<28s} {r:>6} rows")
        except:
            print(f"  {n:<28s} {p.stat().st_size/1e6:6.1f}MB")
print(f"  Total speech: ~{st} samples")

print("\n1.5B TOKEN GAPS"); print("="*55)
tg = max(0,1000000000-tt); sg = max(0,200000000-sc*200); ag = max(0,300000000-st*500)
print(f"  Thinker Pretrain gap: ~{tg/1000000:.0f}M tokens")
print(f"  Thinker SFT gap:      ~{sg/1000000:.0f}M tokens (~{sg/200:.0f} samples)")
print(f"  Talker speech gap:    ~{ag/1000000:.0f}M tokens (~{ag/500:.0f} samples)")