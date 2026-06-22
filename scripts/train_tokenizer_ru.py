#!/usr/bin/env python3
"""train_tokenizer_ru.py — Train BPE 6400 tokenizer on cleaned Russian corpus.
Loads chat_template from existing tokenizer_config.json to avoid quoting issues.
"""
import json, os
from pathlib import Path
from tokenizers import decoders, models, pre_tokenizers, trainers, Tokenizer

BASE = Path(__file__).resolve().parent.parent
DATA_PATH = BASE / "resource" / "data" / "text" / "ru_corpus_clean.jsonl"
MODEL_DIR = BASE / "resource" / "minimind" / "model"
TOKENIZER_NAME = "tokenizer_ru"
VOCAB_SIZE = 6400
SPECIAL_TOKENS_NUM = 36

# Load chat_template from existing config
with open(MODEL_DIR / "tokenizer_config.json", "r", encoding="utf-8") as f:
    CHAT_TEMPLATE = json.load(f)["chat_template"]


def get_texts(data_path):
    with open(data_path, "r", encoding="utf-8") as f:
        for line in f:
            try:
                obj = json.loads(line)
                text = obj.get("text", "").strip()
                if text:
                    yield text
            except json.JSONDecodeError:
                continue


def train_tokenizer(data_path, model_dir, tokenizer_name, vocab_size):
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)

    special_tokens_list = [
        "<|endoftext|>", "<|im_start|>", "<|im_end|>",
        "<|object_ref_start|>", "<|object_ref_end|>",
        "<|box_start|>", "<|box_end|>",
        "<|quad_start|>", "<|quad_end|>",
        "<|vision_start|>", "<|vision_end|>", "<|vision_pad|>",
        "<|image_pad|>", "<|video_pad|>",
        "<|audio_start|>", "<|audio_end|>", "<|audio_pad|>",
        "<tts_pad>", "<tts_text_bos>", "<tts_text_eod>", "<tts_text_bos_single>"
    ]
    additional_tokens_list = [
        "<tool_call>", "</tool_call>",
        "<tool_response>", "</tool_response>",
        "<think>", "</think>"
    ]
    num_buffer = SPECIAL_TOKENS_NUM - len(special_tokens_list + additional_tokens_list)
    buffer_tokens = [f"<|buffer{i}|>" for i in range(1, num_buffer + 1)]
    all_special_tokens = special_tokens_list + additional_tokens_list + buffer_tokens

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        show_progress=True,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        special_tokens=all_special_tokens
    )

    texts = get_texts(data_path)
    tokenizer.train_from_iterator(texts, trainer=trainer)
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.add_special_tokens(special_tokens_list)

    os.makedirs(model_dir, exist_ok=True)
    tokenizer_json_path = os.path.join(model_dir, f"{tokenizer_name}.json")
    tokenizer.save(tokenizer_json_path)
    tokenizer.model.save(str(model_dir), tokenizer_name)

    # Fix added_tokens special flags
    with open(tokenizer_json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    for info in data.get("added_tokens", []):
        if info["content"] not in special_tokens_list:
            info["special"] = False
    with open(tokenizer_json_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    # tokenizer_config.json
    added_tokens_decoder = {}
    for token in all_special_tokens:
        idx = tokenizer.token_to_id(token)
        added_tokens_decoder[str(idx)] = {
            "content": token, "lstrip": False, "normalized": False,
            "rstrip": False, "single_word": False,
            "special": token in special_tokens_list
        }

    config = {
        "add_bos_token": False,
        "add_eos_token": False,
        "add_prefix_space": False,
        "added_tokens_decoder": added_tokens_decoder,
        "additional_special_tokens": [t for t in special_tokens_list if t != "<|endoftext|>"],
        "bos_token": "<|im_start|>",
        "clean_up_tokenization_spaces": False,
        "eos_token": "<|im_end|>",
        "legacy": True,
        "model_max_length": 131072,
        "pad_token": "<|endoftext|>",
        "sp_model_kwargs": {},
        "spaces_between_special_tokens": False,
        "unk_token": "<|endoftext|>",
        "image_token": "<|image_pad|>",
        "audio_token": "<|audio_pad|>",
        "video_token": "<|video_pad|>",
        "vision_bos_token": "<|vision_start|>",
        "vision_eos_token": "<|vision_end|>",
        "audio_bos_token": "<|audio_start|>",
        "audio_eos_token": "<|audio_end|>",
        "chat_template": CHAT_TEMPLATE,
        "tokenizer_class": "PreTrainedTokenizerFast"
    }
    with open(os.path.join(model_dir, "tokenizer_config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=4)
    print(f"Tokenizer saved to {tokenizer_json_path}")


def verify_tokenizer(model_dir, tokenizer_name):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(model_dir))
    test = "Privet, kak dela? Eto test russkogo teksta."
    ids = tok.encode(test)
    decoded = tok.decode(ids)
    print(f"Test: {test!r} -> {decoded!r}")
    print(f"Vocab size: {len(tok)}")
    if len(ids) > 0:
        print(f"Compression: {len(test)} chars / {len(ids)} tokens = {len(test)/len(ids):.2f}")


if __name__ == "__main__":
    print(f"Data: {DATA_PATH}")
    print(f"Output dir: {MODEL_DIR}")
    train_tokenizer(str(DATA_PATH), str(MODEL_DIR), TOKENIZER_NAME, VOCAB_SIZE)
    print("\nVerifying...")
    verify_tokenizer(str(MODEL_DIR), TOKENIZER_NAME)
