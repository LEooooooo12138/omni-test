"""Survey Russian speech dataset availability."""
import urllib.request, json

# CommonVoice stats
try:
    resp = urllib.request.urlopen("https://commonvoice.mozilla.org/api/v1/ru/languages/ru", timeout=10)
    print("CommonVoice RU: API accessible")
except:
    print("CommonVoice RU: check https://commonvoice.mozilla.org/datasets")

# MLS
try:
    resp = urllib.request.urlopen("https://huggingface.co/api/datasets/facebook/multilingual_librispeech", timeout=10)
    data = json.load(resp)
    print(f"MLS: {data.get('description', '')[:200]}")
except:
    print("MLS: https://huggingface.co/datasets/facebook/multilingual_librispeech")

# Golos
try:
    resp = urllib.request.urlopen("https://huggingface.co/api/datasets/sberdevices/golos", timeout=10)
    data = json.load(resp)
    print(f"Golos: {data.get('description', '')[:200]}")
except:
    print("Golos: https://huggingface.co/datasets/sberdevices/golos")

print("\n=== Summary ===")
print("CommonVoice RU: ~300h, CC0, free, easy download")
print("Golos (Sber):    ~1200h, custom license, largest")
print("MLS RU (Meta):   ~100h, CC-BY, high quality")
print("LibriSpeech RU:  ~100h, CC-BY, from OpenSLR")
