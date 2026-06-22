"""Check Russian speech dataset availability (config-only, no data iteration)."""
import os
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
from datasets import get_dataset_config_names, get_dataset_split_names

tests = [
    ("FLEURS", "google/fleurs"),
    ("Multilingual LibriSpeech", "facebook/multilingual_librispeech"),
    ("Common Voice 11", "mozilla-foundation/common_voice_11_0"),
    ("Common Voice 13", "mozilla-foundation/common_voice_13_0"),
    ("M-AILABS", "m-AILABS/speech"),
]

for name, repo in tests:
    try:
        configs = get_dataset_config_names(repo)
        ru_configs = [c for c in configs if "ru" in c.lower()]
        if ru_configs:
            splits = get_dataset_split_names(repo, ru_configs[0])
            print(f"{name}: AVAILABLE — ru configs: {ru_configs}, splits: {splits}")
        else:
            all_langs = [c for c in configs if len(c) <= 10][:8]
            print(f"{name}: NO RU CONFIG — available: {all_langs}...")
    except Exception as e:
        msg = str(e)[:120].replace("\n", " ")
        print(f"{name}: FAILED — {msg}")
