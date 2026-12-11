"""Token premium: how many units Burmese needs per unit of the same English text."""
import statistics

import pandas as pd

from .data import Corpus
from .tokenizers import TokenCounter


def premium(english: list[str], burmese: list[str], count: TokenCounter) -> dict[str, float]:
    pairs = [(count(e), count(m)) for e, m in zip(english, burmese, strict=True)]
    pairs = [(e, m) for e, m in pairs if e]  # skip empty English lines
    en, my = [e for e, _ in pairs], [m for _, m in pairs]
    q1, median, q3 = statistics.quantiles([m / e for e, m in pairs], n=4)
    return {"english": sum(en), "burmese": sum(my), "premium": sum(my) / sum(en),
            "median": median, "q1": q1, "q3": q3}


def premium_table(corpus: Corpus, counters: dict[str, TokenCounter], raw: bool = False) -> pd.DataFrame:
    """One row per counter. raw=True measures Burmese as the source ships it."""
    burmese = corpus.burmese_raw if raw else corpus.burmese
    rows = {name: premium(corpus.english, burmese, count) for name, count in counters.items()}
    table = pd.DataFrame(rows).T.round(2)
    table.insert(0, "corpus", corpus.name + (" as shipped" if raw else ""))
    return table
