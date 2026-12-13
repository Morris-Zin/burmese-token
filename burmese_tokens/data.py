"""Load parallel English-Burmese corpora and fix Zawgyi-encoded Burmese."""
from dataclasses import dataclass
from pathlib import Path
from urllib.request import urlretrieve

import re

import pyidaungsu
from myanmartools import ZawgyiDetector

CACHE = Path(__file__).resolve().parent.parent / "data"
MYANMAR = re.compile("[\u1000-\u109f]")

NTREX = "https://raw.githubusercontent.com/MicrosoftTranslator/NTREX/main/NTREX-128/"
TALPCO = "https://raw.githubusercontent.com/matbahasa/TALPCo/master/"

_detector = ZawgyiDetector()


@dataclass
class Corpus:
    name: str
    english: list[str]
    burmese: list[str]      # Unicode Burmese, ready to tokenize
    burmese_raw: list[str]  # Burmese exactly as the source ships it


def _download(url: str, name: str) -> str:
    path = CACHE / name
    if not path.exists():
        CACHE.mkdir(exist_ok=True)
        urlretrieve(url, path)
    return path.read_text(encoding="utf-8-sig")


def is_zawgyi(text: str) -> bool:
    return _detector.get_zawgyi_probability(text) > 0.95


def zawgyi_share(lines: list[str]) -> float:
    return sum(map(is_zawgyi, lines)) / len(lines) if lines else 0.0


def to_unicode(lines: list[str]) -> list[str]:
    """Convert a whole corpus to Unicode if most of it is Zawgyi.

    Decided per corpus, not per line: on short lines the detector has false
    positives, and converting real Unicode corrupts it.
    """
    if zawgyi_share(lines) > 0.5:
        return [pyidaungsu.cvt2uni(line) for line in lines]
    return lines


def load_ntrex() -> Corpus:
    """NTREX-128: 1,997 news sentences (CC BY-SA 4.0). Its Burmese ships in Zawgyi."""
    en = _download(NTREX + "newstest2019-ref.eng-GB.txt", "ntrex_eng.txt").splitlines()
    my = _download(NTREX + "newstest2019-ref.mya.txt", "ntrex_mya.txt").splitlines()
    # One NTREX pair (line 681) is French on both sides; keep only real Burmese.
    pairs = [(e, m) for e, m in zip(en, my, strict=True) if MYANMAR.search(m)]
    en, my = [e for e, _ in pairs], [m for _, m in pairs]
    return Corpus("NTREX-128 (news)", en, to_unicode(my), my)


def _read_talpco(lang: str) -> dict[str, str]:
    text = _download(f"{TALPCO}{lang}/data_{lang}.txt", f"talpco_{lang}.txt")
    rows = (line.split("\t", 1) for line in text.splitlines() if "\t" in line)
    return {sid: sentence.strip() for sid, sentence in rows}


def load_talpco() -> Corpus:
    """TALPCo: 1,372 everyday sentences (CC BY 4.0), aligned by sentence ID."""
    en, my = _read_talpco("eng"), _read_talpco("myn")
    ids = sorted(en.keys() & my.keys(), key=int)
    burmese = [my[i] for i in ids]
    return Corpus("TALPCo (everyday)", [en[i] for i in ids], to_unicode(burmese), burmese)
