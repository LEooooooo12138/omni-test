#!/usr/bin/env python3
"""Download FLEURS ru_ru — direct HTTP download + tar extract, retries built-in."""
import os, shutil, tempfile, tarfile, time, requests
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
OUTPUT = BASE / "resource" / "data" / "speech" / "fleurs_ru"
OUTPUT.mkdir(parents=True, exist_ok=True)
CACHE = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub" / "datasets--google--fleurs"
MIRROR = "https://hf-mirror.com"

SPLITS = [
    ("train", "2562_rows_skipped"),  # already done
    ("dev", "https://hf-mirror.com/datasets/google/fleurs/resolve/main/data/ru_ru/audio/dev.tar.gz"),
    ("test", "https://hf-mirror.com/datasets/google/fleurs/resolve/main/data/ru_ru/audio/test.tar.gz"),
]

# TSV mirror URL
TSV_BASE = "https://hf-mirror.com/datasets/google/fleurs/resolve/main/data/ru_ru"

def download_with_retry(url, dest, max_retries=3):
    for attempt in range(max_retries):
        try:
            print(f"    Downloading {Path(dest).name} (attempt {attempt+1})...")
            resp = requests.get(url, stream=True, timeout=(30, 300))
            resp.raise_for_status()
            total = int(resp.headers.get("content-length", 0))
            downloaded = 0
            with open(dest, "wb") as f:
                for chunk in resp.iter_content(chunk_size=8192):
                    f.write(chunk)
                    downloaded += len(chunk)
            actual = Path(dest).stat().st_size
            print(f"    Done: {actual/1e6:.1f} MB")
            return dest
        except Exception as e:
            print(f"    Failed: {e}")
            if attempt < max_retries - 1:
                time.sleep(5)
    raise RuntimeError(f"Failed to download {url} after {max_retries} attempts")

count = 0
for split_name, url_or_skip in SPLITS:
    if split_name == "train":
        # Already done — skip to count
        count = 2562
        continue

    print(f"\n=== {split_name} ===")
    
    # Download TSV
    tsv_url = f"{TSV_BASE}/{split_name}.tsv"
    tsv_path = CACHE / f"{split_name}.tsv"
    download_with_retry(tsv_url, tsv_path)

    # Download tar.gz
    tar_path = CACHE / f"{split_name}.tar.gz"
    download_with_retry(url_or_skip, tar_path)

    # Parse TSV
    rows = []
    with open(tsv_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) >= 4:
                rows.append({"wav_name": parts[1], "text": parts[3]})
    print(f"  {len(rows)} rows")

    # Extract
    with tempfile.TemporaryDirectory() as tmpdir:
        print("  Extracting...")
        with tarfile.open(tar_path, "r:gz") as tar:
            tar.extractall(path=tmpdir)
        
        src_dir = Path(tmpdir) / split_name
        matched = 0
        for row in rows:
            src = src_dir / row["wav_name"]
            if not src.exists():
                continue
            dst_wav = OUTPUT / f"{count:06d}.wav"
            dst_txt = OUTPUT / f"{count:06d}.txt"
            shutil.copy2(src, dst_wav)
            dst_txt.write_text(row["text"].strip(), encoding="utf-8")
            count += 1
            matched += 1
        print(f"  Matched {matched} / {len(rows)}, total: {count}")

print(f"\nDone. {count} samples saved to {OUTPUT}")
