"""Why Burmese costs more: how a tokenizer cuts up Burmese syllables."""
import re

import pyidaungsu

from .data import Corpus
from .tokenizers import encode, token_bytes

MYANMAR = re.compile("[က-႟]")
ENGLISH_WORD = re.compile(r"[A-Za-z0-9]+")


def syllables(text: str) -> list[str]:
    return [s for s in pyidaungsu.tokenize(text, form="syllable") if MYANMAR.search(s)]


def is_fragment(piece: bytes) -> bool:
    """A non-ASCII token shorter than one Myanmar letter (3 bytes in UTF-8)."""
    return len(piece) < 3 and any(b >= 0x80 for b in piece)


def is_single_token(tok, char: str) -> bool:
    pieces = [token_bytes(tok, i) for i in encode(tok, char)]
    return [p.strip() for p in pieces if p.strip()] == [char.encode()]


def breakdown(corpus: Corpus, tok) -> dict[str, float]:
    burmese_ids = [i for line in corpus.burmese for i in encode(tok, line)]
    english_tokens = sum(len(encode(tok, line)) for line in corpus.english)
    n_syllables = sum(len(syllables(line)) for line in corpus.burmese)
    n_words = sum(len(ENGLISH_WORD.findall(line)) for line in corpus.english)
    chars = sorted({c for line in corpus.burmese for c in line if MYANMAR.match(c)})
    return {
        "tokens per Burmese syllable": len(burmese_ids) / n_syllables,
        "tokens per English word": english_tokens / n_words,
        "fragment share": sum(is_fragment(token_bytes(tok, i)) for i in burmese_ids) / len(burmese_ids),
        "Myanmar characters seen": len(chars),
        "characters with their own token": sum(is_single_token(tok, c) for c in chars),
    }
