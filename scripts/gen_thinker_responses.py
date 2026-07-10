#!/usr/bin/env python3
"""Step 1: Generate Thinker responses for saiga prompts (BATCHED, fast).
Groups prompts into batches for ~10-20x speedup on 5080.
"""
import os, sys, json, torch
from pathlib import Path
from tqdm import tqdm

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE / "resource" / "minimind"))

from transformers import AutoTokenizer
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM

DEVICE = "cuda"
TOK_DIR = BASE / "resource" / "minimind" / "model"
SFT_WEIGHT = BASE / "resource" / "minimind-o" / "out" / "sft_ru_768.pth"
SAIGA_PATH = BASE / "resource" / "data" / "text" / "saiga_ru.jsonl"
OUT_PATH = BASE / "resource" / "data" / "speech" / "thinker_responses.jsonl"

MAX_SAMPLES = 30000
MAX_NEW_TOKENS = 256
MAX_INPUT_LEN = 1024
TEMPERATURE = 0.7
BATCH_SIZE = 32
SAVE_EVERY = 500

print(f"Loading tokenizer from {TOK_DIR}")
tokenizer = AutoTokenizer.from_pretrained(str(TOK_DIR))
tokenizer.pad_token = tokenizer.eos_token

print(f"Loading Thinker from {SFT_WEIGHT}")
config = MiniMindConfig(hidden_size=768, num_hidden_layers=8)
model = MiniMindForCausalLM(config)
state = torch.load(str(SFT_WEIGHT), map_location=DEVICE)
model.load_state_dict(state, strict=False)
model = model.half().to(DEVICE).eval()
print(f"Model on {DEVICE}")

# Read saiga prompts
print(f"Reading {SAIGA_PATH}")
prompts = []
with open(SAIGA_PATH, "r", encoding="utf-8") as f:
    for line in f:
        data = json.loads(line)
        convs = data.get("conversations", [])
        user_msg = next((c["content"] for c in convs if c["role"] == "user"), None)
        if user_msg and len(user_msg) > 10 and any(0x0400 <= ord(ch) <= 0x04FF for ch in user_msg):
            prompts.append(user_msg)
        if len(prompts) >= MAX_SAMPLES:
            break

print(f"Found {len(prompts)} Russian prompts")

# Resume
results = []
if os.path.exists(OUT_PATH):
    with open(OUT_PATH, "r", encoding="utf-8") as f:
        for line in f:
            results.append(json.loads(line))
    print(f"Resuming from {len(results)} / {len(prompts)}")
else:
    print("Starting from 0")

# Pre-tokenize remaining prompts
remaining = prompts[len(results):]
print(f"Tokenizing {len(remaining)} prompts...")
tokenized = []
for p in tqdm(remaining, desc="Tokenizing"):
    msgs = [{"role": "user", "content": p}]
    text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    tokens = tokenizer.encode(text, add_special_tokens=False)
    tokenized.append((p, tokens[-MAX_INPUT_LEN:]))  # truncate to RoPE limit

# Group by length buckets to minimize padding waste
buckets = {}
for prompt, tokens in tokenized:
    bucket_key = min(len(tokens) // 64, 16)  # 64-token buckets, max 16 (1024/64)
    buckets.setdefault(bucket_key, []).append((prompt, tokens))

# Generate in batches within each bucket
total_batches = sum((len(v) + BATCH_SIZE - 1) // BATCH_SIZE for v in buckets.values())
pbar = tqdm(total=len(remaining), desc="Generating")

for bucket_key in sorted(buckets.keys()):
    bucket = buckets[bucket_key]
    for i in range(0, len(bucket), BATCH_SIZE):
        batch = bucket[i:i + BATCH_SIZE]
        batch_prompts = [b[0] for b in batch]
        batch_tokens = [b[1] for b in batch]
        
        # Pad to max length in this batch
        max_len = max(len(t) for t in batch_tokens)
        padded = torch.full((len(batch), max_len), tokenizer.pad_token_id, dtype=torch.long, device=DEVICE)
        mask = torch.zeros(len(batch), max_len, dtype=torch.long, device=DEVICE)
        orig_lens = []
        for j, tokens in enumerate(batch_tokens):
            padded[j, :len(tokens)] = torch.tensor(tokens, device=DEVICE)
            mask[j, :len(tokens)] = 1
            orig_lens.append(len(tokens))
        
        with torch.no_grad():
            gen = model.generate(
                input_ids=padded,
                attention_mask=mask,
                max_new_tokens=MAX_NEW_TOKENS,
                temperature=TEMPERATURE, top_p=0.9, do_sample=True,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id
            )
        
        # Decode each output (strip the input prefix)
        for j, (prompt, tokens) in enumerate(zip(batch_prompts, batch_tokens)):
            new_ids = gen[j][orig_lens[j]:].tolist()
            response = tokenizer.decode(new_ids, skip_special_tokens=True).strip()
            if len(response) > 20:
                results.append({"prompt": prompt, "response": response})
        
        pbar.update(len(batch))
        
        if len(results) % SAVE_EVERY < BATCH_SIZE:
            with open(OUT_PATH, "w", encoding="utf-8") as f:
                for r in results:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")

pbar.close()

# Final save
with open(OUT_PATH, "w", encoding="utf-8") as f:
    for r in results:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")

print(f"Done. {len(results)} responses saved to {OUT_PATH}")
print("Next: run build_thinker_speech_parquet.py to synthesize audio")
