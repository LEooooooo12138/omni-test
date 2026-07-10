"""Diagnose: Talker audio code accuracy via teacher forcing."""
import torch, json, numpy as np, sys, os
from pathlib import Path
sys.path.insert(0, str(Path(r"E:\omni-proj\resource\minimind-o")))
from model.model_omni import OmniConfig, MiniMindOmni
from dataset.omni_dataset import OmniDataset
from transformers import AutoTokenizer

DEVICE = "cuda"
OUT_DIR = Path(r"E:\omni-proj\resource\minimind-o\out")
MODEL_DIR = Path(r"E:\omni-proj\resource\minimind-o\model")

config = OmniConfig(hidden_size=768, num_hidden_layers=8, num_talker_hidden_layers=4, talker_hidden_size=768)
tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR))
model = MiniMindOmni(config).to(DEVICE)
w = torch.load(str(OUT_DIR / "sft_omni_v12_joint_768.pth"), map_location=DEVICE)
model.load_state_dict(w, strict=False)
model.eval()

ds = OmniDataset(
    str(Path(r"E:\omni-proj\resource\data\speech\sft_dialog_ru.parquet")),
    tokenizer,
    audio_processor=model.audio_processor,
    max_length=512
)

for idx in range(min(200, len(ds))):
    input_ids, labels, audio_labels, audio_inputs, audio_lens, pixel_values, spk_emb = ds[idx]
    if audio_labels.ne(-100).any() and audio_labels.ne(-100).sum() > 100:
        break

# Add batch dim where needed
input_ids = input_ids.unsqueeze(0).to(DEVICE)
audio_labels = audio_labels.unsqueeze(0).to(DEVICE)
spk_emb = spk_emb.unsqueeze(0).to(DEVICE)
labels = labels.unsqueeze(0).to(DEVICE)

with torch.no_grad():
    out = model(input_ids, audio_inputs=None, audio_lens=None, spk_emb=spk_emb)

al = audio_labels[0]
n_codes = (al != -100).sum().item()
print(f"Sample idx={idx}, audio codes: {n_codes}")

print("\n=== Per-layer audio code accuracy (teacher forcing) ===")
for i in range(8):
    layer_al = al[i]
    valid = layer_al != -100
    n = valid.sum().item()
    if n == 0:
        print(f"  Layer {i}: no labels")
        continue
    pred = out.audio_logits[i][0].argmax(dim=-1)
    acc = (pred[valid] == layer_al[valid]).float().mean().item()
    top5 = torch.topk(out.audio_logits[i][0], 5, dim=-1).indices
    top5_correct = sum(1 for j in range(len(layer_al)) if valid[j] and layer_al[j].item() in top5[j].tolist())
    print(f"  Layer {i}: top1={acc:.3f}, top5={top5_correct/max(1,n):.3f}, n={n}")

tl = labels[0]
tv = tl != -100
if tv.sum() > 0:
    tp = out.logits[0].argmax(dim=-1)
    ta = (tp[tv] == tl[tv]).float().mean().item()
    print(f"\nText top1: {ta:.3f} (n={tv.sum().item()})")
