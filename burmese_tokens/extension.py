"""Lower Burmese token counts by adding Burmese tokens to an existing tokenizer.

Added tokens are matched first, longest first, and the rest of the text goes
through the original tokenizer, as with added tokens in Hugging Face. Text
always decodes back exactly, so nothing is lost.
"""
import re
from collections import Counter

import sentencepiece as spm
from sentencepiece import sentencepiece_model_pb2 as model_pb2

from .data import Corpus
from .experiment import train_bpe
from .lm import bits_per_character
from .syllables import LETTER, MYANMAR, syllables
from .tokenizers import encode


def is_clean(syllable: str) -> bool:
    """Starts with a letter and has no Shan digits: drops Zawgyi conversion leftovers."""
    return bool(LETTER.match(syllable)) and not re.search(r"[\u1090-\u1099]", syllable)


def frequent_syllables(lines: list[str], k: int) -> list[str]:
    """The k most frequent multi-character Burmese syllables."""
    counts = Counter(s for line in lines for s in syllables(line) if len(s) > 1 and is_clean(s))
    return [s for s, _ in counts.most_common(k)]


def bpe_pieces(lines: list[str], k: int, vocab_size: int = 8000) -> list[str]:
    """The first k multi-character Burmese pieces a BPE tokenizer learns (for comparison)."""
    sp = train_bpe(lines, vocab_size)
    pieces = (sp.id_to_piece(i).lstrip("\u2581") for i in range(sp.get_piece_size()))
    return [p for p in dict.fromkeys(pieces) if len(p) > 1 and MYANMAR.search(p)][:k]


def missing_characters(sp: spm.SentencePieceProcessor) -> list[str]:
    """Myanmar characters with no token of their own (they fall back to 3 byte tokens)."""
    have = {sp.id_to_piece(i) for i in range(sp.get_piece_size())}
    return [chr(c) for c in range(0x1000, 0x10A0) if chr(c).isprintable() and chr(c) not in have]


def extend_sentencepiece(sp: spm.SentencePieceProcessor, added: list[str]) -> spm.SentencePieceProcessor:
    """A copy of a SentencePiece model with extra whole tokens (user-defined pieces)."""
    proto = model_pb2.ModelProto()
    proto.ParseFromString(sp.serialized_model_proto())
    have = {p.piece for p in proto.pieces}
    for text in dict.fromkeys(added):
        if text not in have:
            piece = proto.pieces.add()
            piece.piece, piece.score, piece.type = text, 0.0, model_pb2.ModelProto.SentencePiece.USER_DEFINED
    extended = spm.SentencePieceProcessor()
    extended.LoadFromSerializedProto(proto.SerializeToString())
    return extended


def extend_tekken(tok, added: list[str]):
    """Encode with Tekken plus extra whole tokens; returns a function text -> pieces."""
    pattern = re.compile("|".join(map(re.escape, sorted(set(added), key=len, reverse=True))))
    known = {text: ids[0] for text in added if len(ids := encode(tok, text)) == 1}

    def pieces(text: str) -> list:
        out, start = [], 0
        for match in pattern.finditer(text) if added else ():
            out += encode(tok, text[start:match.start()]) if match.start() > start else []
            out.append(known.get(match.group(), match.group()))
            start = match.end()
        return out + (encode(tok, text[start:]) if start < len(text) else [])

    return pieces


def compare(train: Corpus, test: Corpus, sp: spm.SentencePieceProcessor, tekken,
            order: int = 3, discount: float = 0.75) -> list[dict]:
    """Burmese premium and bits per character for each way of extending both tokenizers.

    Added tokens are chosen on the training corpus; everything is measured on
    the test corpus. Mistral 32k first gets its missing Myanmar characters.
    """
    syllable_tokens = frequent_syllables(train.burmese, 1024)
    bpe_tokens = bpe_pieces(train.burmese, 4096)
    choices = [("Original", None), ("Missing characters only", []),
               ("+ 256 syllables", syllable_tokens[:256]), ("+ 1,024 syllables", syllable_tokens),
               ("+ 1,024 BPE pieces", bpe_tokens[:1024]), ("+ 4,096 BPE pieces", bpe_tokens)]
    english = {"32k": sum(len(sp.encode(t)) for t in test.english),
               "Tekken": sum(len(encode(tekken, t)) for t in test.english)}
    chars = missing_characters(sp)
    rows = []
    for name, added in choices:
        sp_ext = extend_sentencepiece(sp, chars + added) if added is not None else sp
        tokenizers = {"32k": (sp_ext.encode, sp_ext.get_piece_size()),
                      "Tekken": (extend_tekken(tekken, added or []), tekken.n_words + len(added or []))}
        row = {"method": name}
        for label, (cut, vocab_size) in tokenizers.items():
            if label == "Tekken" and added == []:
                continue  # Tekken is byte-level: no characters are missing
            test_tokens = [cut(t) for t in test.burmese]
            row[f"{label} premium"] = sum(map(len, test_tokens)) / english[label]
            row[f"{label} bits/char"] = bits_per_character(
                [cut(t) for t in train.burmese], test_tokens, test.burmese, vocab_size, order, discount)
        rows.append(row)
    return rows
