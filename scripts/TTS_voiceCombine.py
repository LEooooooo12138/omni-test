@'
#!/usr/bin/env python3
import json, os, argparse, time
from pathlib import Path
import numpy as np
import torch
from tqdm import tqdm

BASE = Path(__file__).resolve().parent.parent
SFT_PATH = BASE / "resource" / "data" / "text" / "saiga_ru.jsonl"
AUG_PATH = BASE / "resource" / "data" / "text" / "sft_augmented_ru.jsonl"
XTTS_PATH = BASE / "resource" / "data" / "models" / "XTTS-v2"
OUTPUT = BASE / "resource" / "data" / "speech" / "sft_synthesized_talker.parquet"
PROGRESS = BASE / "resource" / "data" / "speech" / ".synth_progress.json"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
NC = 8

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max_samples", type=int, default=50000)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--use_augmented", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    dp = AUG_PATH if args.use_augmented else SFT_PATH
    print(f"Loading: {dp.name}")
    samples = []
    with open(dp, "r", encoding="utf-8") as f:
        for line in f:
            try:
                d = json.loads(line)
                t = d.get("output", d.get("content", ""))
                if 20 < len(t) < 2000: samples.append(t)
            except: continue
    print(f"  {len(samples)} valid texts")
    done = set()
    if args.resume and PROGRESS.exists():
        done = set(json.loads(open(PROGRESS).read()).get("done",[]))
        print(f"  Resuming: {len(done)} done")
    samples = samples[:args.max_samples]

    print(f"Loading XTTS-v2 on {DEVICE}...")
    from TTS.tts.configs.xtts_config import XttsConfig
    from TTS.tts.models.xtts import Xtts
    cfg = XttsConfig(); cfg.load_json(str(XTTS_PATH/"config.json"))
    model = Xtts.init_from_config(cfg)
    model.load_checkpoint(cfg, checkpoint_dir=str(XTTS_PATH), eval=True)
    model.to(DEVICE)

    print("Loading Mimi...")
    from transformers import MimiModel
    mimi = MimiModel.from_pretrained("kyutai/mimi").eval().to(DEVICE)

    refs = sorted(Path(BASE/"resource"/"data"/"speech"/"fleurs_ru").glob("*.wav"))
    ref_wav = str(refs[0]) if refs else None
    print(f"  Ref speaker: {ref_wav}")
    gpt_latent, spk_emb = model.get_conditioning_latents(audio_path=ref_wav) if ref_wav else (None,None)

    rows = []; st = time.time()
    for i, text in enumerate(tqdm(samples, desc="Synth")):
        if i in done: continue
        try:
            out = model.inference(text, "ru", gpt_latent, spk_emb,
                temperature=0.7, length_penalty=1.0, repetition_penalty=5.0, top_k=50, top_p=0.85)
            wav = out["wav"]
            if isinstance(wav, torch.Tensor): wav = wav.cpu().numpy()
            wav = wav.squeeze()
            wav_t = torch.from_numpy(wav).float().unsqueeze(0).to(DEVICE)
            with torch.no_grad():
                codes = mimi.encode(wav_t).audio_codes[:NC]
            rows.append({
                "conversations": json.dumps([
                    {"role":"user","content":"Прочитай следующий текст"},
                    {"role":"assistant","content":text}], ensure_ascii=False),
                "answer_audios": codes.cpu().numpy().astype(np.int16).tobytes(),
                "num_frames": codes.shape[-1], "text": text,
            })
            done.add(i)
        except Exception as e:
            tqdm.write(f"  [{i}] {e}"); continue
        if len(rows) % 500 == 0:
            json.dump({"done":list(done),"rows":len(rows)}, open(PROGRESS,"w"))
            tqdm.write(f"  {len(rows)} rows, {len(rows)/max(time.time()-st,1):.1f}/s")

    import pyarrow as pa, pyarrow.parquet as pq
    pq.write_table(pa.table({k:[r[k] for r in rows] for k in rows[0]}), str(OUTPUT))
    print(f"\nDone: {len(rows)} samples in {(time.time()-st)/60:.1f}min -> {OUTPUT}")
    json.dump({"done":list(done),"rows":len(rows)}, open(PROGRESS,"w"))
if __name__ == "__main__": main()
'@ | Out-File -Encoding utf8 E:\omni-proj\scripts\synthesize_speech.py