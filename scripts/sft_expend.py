@'
#!/usr/bin/env python3
import json, random, argparse
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
WIKI_PATH = BASE / "resource" / "data" / "text" / "wiki_ru.jsonl"
CORPUS_PATH = BASE / "resource" / "data" / "text" / "ru_corpus_clean.jsonl"
OUTPUT = BASE / "resource" / "data" / "text" / "sft_augmented_ru.jsonl"

TEMPLATES = [
    "Расскажи мне о {topic}.", "Что такое {topic}?",
    "Объясни концепцию {topic}.", "Дай определение {topic} и приведи примеры.",
    "Напиши краткий обзор: {topic}.", "В чем суть {topic}?",
    "Опиши основные аспекты {topic}.", "Что важно знать о {topic}?",
    "Раскрой тему {topic}.", "Поделись информацией о {topic}.",
    "Какие ключевые факты о {topic}?", "Помоги мне понять {topic}.",
    "Объясни {topic} как новичку.", "Что представляет собой {topic}?",
]

def extract_topic(text, max_len=80):
    words = text.split()[:6]
    topic = " ".join(words)
    if len(topic) > max_len:
        topic = topic[:max_len].rsplit(" ", 1)[0]
    return topic.strip(".,;:!?()[]{}\"'")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max_samples", type=int, default=700000)
    parser.add_argument("--min_text_len", type=int, default=200)
    parser.add_argument("--max_text_len", type=int, default=2000)
    args = parser.parse_args()

    paragraphs = []
    for path in [WIKI_PATH, CORPUS_PATH]:
        if not path.exists(): continue
        print(f"Reading {path.name}...")
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    data = json.loads(line)
                    text = data.get("text", data.get("content", ""))
                    if args.min_text_len <= len(text) <= args.max_text_len:
                        paragraphs.append(text)
                except: continue
    print(f"  {len(paragraphs)} valid paragraphs")

    sp = min(3, args.max_samples // max(1, len(paragraphs)) + 1)
    print(f"  ~{sp} samples per paragraph")
    random.seed(42)
    written = 0
    with open(OUTPUT, "w", encoding="utf-8") as out:
        for para in paragraphs:
            if written >= args.max_samples: break
            topic = extract_topic(para)
            for _ in range(sp):
                if written >= args.max_samples: break
                sample = {"instruction": random.choice(TEMPLATES).format(topic=topic),
                          "output": para, "source": "augmented"}
                out.write(json.dumps(sample, ensure_ascii=False) + "\n")
                written += 1
    print(f"Saved: {OUTPUT} ({written} samples, {OUTPUT.stat().st_size/1e6:.0f}MB)")
if __name__ == "__main__": main()
'@ | Out-File -Encoding utf8 E:\omni-proj\scripts\augment_sft.py