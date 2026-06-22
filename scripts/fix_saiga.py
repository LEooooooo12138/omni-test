import json

path = r"E:\omni-proj\resource\data\text\saiga_ru.jsonl"
with open(path, "r", encoding="utf-8") as f:
    data = f.read()

fixed = data.replace('"role": "bot"', '"role": "assistant"')
with open(path, "w", encoding="utf-8") as f:
    f.write(fixed)

# Verify
with open(path, "r", encoding="utf-8") as f:
    sample = json.loads(f.readline())
roles = [m["role"] for m in sample["conversations"]]
print(f"Roles: {roles}")
print("Done.")
