"""Quick sanity check before pretraining — verifies model init, tokenizer, data loading, one forward pass."""
import os, sys
sys.path.insert(0, r"E:\omni-proj\resource\minimind")

import torch
from model.model_minimind import MiniMindConfig
from dataset.lm_dataset import PretrainDataset
from trainer.trainer_utils import init_model

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
print(f"Device: {DEVICE}")

# 1. Config
print("\n1. MiniMindConfig...")
config = MiniMindConfig(hidden_size=768, num_hidden_layers=8, use_moe=False)
print(f"   hidden={config.hidden_size}, layers={config.num_hidden_layers}, vocab={config.vocab_size}")

# 2. Model + Tokenizer
print("\n2. init_model (from scratch)...")
model, tokenizer = init_model(config, "none", device=DEVICE)
model = model.to(DEVICE)
print(f"   model device: {next(model.parameters()).device}")
print(f"   tokenizer vocab: {len(tokenizer)}")

# 3. Data
print("\n3. PretrainDataset...")
data_path = r"E:\omni-proj\resource\data\text\ru_corpus_clean.jsonl"
ds = PretrainDataset(data_path, tokenizer, max_length=512)
input_ids, labels = ds[0]
print(f"   dataset size: {len(ds)}")
print(f"   sample shape: {input_ids.shape}, labels shape: {labels.shape}")

# 4. Forward pass
print("\n4. Forward pass...")
input_ids = input_ids.unsqueeze(0).to(DEVICE)
labels = labels.unsqueeze(0).to(DEVICE)
with torch.cuda.amp.autocast(dtype=torch.bfloat16):
    out = model(input_ids, labels=labels)
print(f"   loss: {out.loss.item():.4f}")
print(f"   VRAM: {torch.cuda.memory_allocated()/1e9:.2f} GB")

print("\n=== ALL CHECKS PASSED — ready to pretrain ===")
