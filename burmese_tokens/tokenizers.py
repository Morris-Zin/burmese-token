"""Tokenizers and token counters. A counter maps a string to a number of units."""
import re
from pathlib import Path
from typing import Callable

import mistral_common
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

TokenCounter = Callable[[str], int]

# Both ship inside the mistral-common pip package, so they work offline.
MISTRAL = {
    "Mistral 32k (SentencePiece)": "tokenizer.model.v1",
    "Mistral Tekken 131k (BPE)": "tekken_240911.json",
}
_DATA = Path(mistral_common.__file__).parent / "data"
_BYTE_PIECE = re.compile(r"<0x([0-9A-F]{2})>")


def load_mistral(label: str):
    return MistralTokenizer.from_file(str(_DATA / MISTRAL[label])).instruct_tokenizer.tokenizer


def encode(tok, text: str) -> list[int]:
    return tok.encode(text, bos=False, eos=False)


def token_bytes(tok, token_id: int) -> bytes:
    """The raw bytes one token stands for (SentencePiece or Tekken)."""
    if hasattr(tok, "id_to_byte_piece"):  # Tekken: byte-level BPE
        return tok.id_to_byte_piece(token_id)
    piece = tok.id_to_piece(token_id)    # SentencePiece: text pieces plus byte fallback
    if match := _BYTE_PIECE.fullmatch(piece):
        return bytes([int(match.group(1), 16)])
    return piece.replace("▁", " ").encode()


def default_counters() -> dict[str, TokenCounter]:
    counters: dict[str, TokenCounter] = {
        "Characters (code points)": len,
        "UTF-8 bytes": lambda text: len(text.encode("utf-8")),
    }
    for label in MISTRAL:
        tok = load_mistral(label)
        counters[label] = lambda text, tok=tok: len(encode(tok, text))
    return counters


def optional_counters() -> dict[str, TokenCounter]:
    """Tokenizers that need a download, e.g. in Colab. Skipped if unavailable."""
    counters: dict[str, TokenCounter] = {}
    try:
        import tiktoken
        for name, label in [("cl100k_base", "GPT-4 (cl100k)"), ("o200k_base", "GPT-4o (o200k)")]:
            enc = tiktoken.get_encoding(name)
            counters[label] = lambda text, enc=enc: len(enc.encode(text))
    except Exception as err:
        print(f"Skipping OpenAI tokenizers: {type(err).__name__}")
    for repo, label in [("Qwen/Qwen2.5-7B", "Qwen 2.5")]:  # add any Hugging Face repo here
        try:
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained(repo)
            counters[label] = lambda text, tok=tok: len(tok.encode(text, add_special_tokens=False))
        except Exception as err:
            print(f"Skipping {repo}: {type(err).__name__}")
    return counters
