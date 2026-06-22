"""Verify SFT weight, tokenizer, and run inference with exact training alignment."""
import torch, sys, json
sys.path.insert(0, "E:/omni-proj/resource/minimind")
from transformers import AutoTokenizer
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
from datetime import datetime

DEVICE = "cuda:0"
MODEL_DIR = r"E:\omni-proj\resource\minimind\model"
WEIGHT_PATH = r"E:\omni-proj\outputs\sft\sft_ru_768.pth"

# 1. Weight freshness
import os
mtime = os.path.getmtime(WEIGHT_PATH)
print(f"1. SFT weight: {datetime.fromtimestamp(mtime)}")
print(f"   Size: {os.path.getsize(WEIGHT_PATH)} bytes")

# 2. Tokenizer
tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
print(f"2. Tokenizer: vocab={len(tokenizer)}, bos={tokenizer.bos_token!r}, eos={tokenizer.eos_token!r}")

# 3. Prompt format verification (show what the model sees during inference)
msg = [{"role": "user", "content": "Привет!"}]
prompt = tokenizer.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
print(f"3. Prompt template:")
print(f"   {prompt!r}")

# 4. Load model and check weight keys
config = MiniMindConfig(hidden_size=768, num_hidden_layers=8)
model = MiniMindForCausalLM(config)
state = torch.load(WEIGHT_PATH, map_location=DEVICE)
print(f"4. Weight keys: {list(state.keys())[:3]}... (total {len(state)})")
missing, unexpected = model.load_state_dict(state, strict=False)
if missing: print(f"   Missing: {missing}")
if unexpected: print(f"   Unexpected: {unexpected}")
model = model.half().eval().to(DEVICE)
print(f"   Model on: {next(model.parameters()).device}")

# 5. Inference
print("\n5. Inference:")
questions = [
    "Привет! Как дела?",
    "Что такое машинное обучение?",
    "Как приготовить блины?",
]
for q in questions:
    msg = [{"role": "user", "content": q}]
    prompt = tokenizer.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        outputs = model.generate(**inputs, max_new_tokens=256, temperature=0.7, top_p=0.9,
                                  do_sample=True, pad_token_id=tokenizer.pad_token_id,
                                  eos_token_id=tokenizer.eos_token_id)
    new = outputs[0][inputs.input_ids.shape[1]:]
    response = tokenizer.decode(new, skip_special_tokens=True)
    print(f"\nQ: {q}")
    print(f"A: {response.strip()}")
