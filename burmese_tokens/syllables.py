"""Lossless Burmese syllable segmentation (after Ye Kyaw Thu's sylbreak rule).

Conventions: a stacked consonant (virama, U+1039), kinzi and the great sa
(U+103F) join the syllable before them, so ကမ္ဘာ stays whole and ပြဿနာ splits
as ပြဿ|နာ. Digits, punctuation and other scripts are separate pieces.
"""
import re

_START = re.compile(
    # A consonant or independent vowel starts a syllable, unless it is stacked
    # under a virama or is itself a final (followed by asat, virama or dot below).
    r"(?<!္)[က-ဪ၌-၏](?![ျှ]?[့္်])"
    r"|[၀-၉]+|[၊။]|[^က-႟]+"
)
_NON_BURMESE = re.compile(r"[^က-႟]+|[၊။]")
MYANMAR = re.compile(r"[က-႟]")
LETTER = re.compile(r"[က-ဪ၌-၏]")
PUNCTUATION = ("၊", "။")


def segments(text: str) -> list[str]:
    """Split text into syllables and the pieces between them. Joins back to text."""
    cuts = {0, len(text)} | {m.start() for m in _START.finditer(text)}
    cuts |= {m.end() for m in _NON_BURMESE.finditer(text)}
    edges = sorted(cuts)
    return [text[a:b] for a, b in zip(edges, edges[1:])]


def syllables(text: str) -> list[str]:
    """The Burmese syllables in text (punctuation, digits and other scripts left out)."""
    return [s for s in segments(text) if MYANMAR.search(s) and not s.isdigit() and s not in PUNCTUATION]
