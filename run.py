"""Reproduce every number and figure in the README: python run.py [--extra] [--robustness]"""
import sys
from pathlib import Path

import pandas as pd

from burmese_tokens.anatomy import breakdown
from burmese_tokens.data import Corpus, load_ntrex, load_talpco, zawgyi_share
from burmese_tokens.experiment import burmese_share_sweep
from burmese_tokens.extension import compare
from burmese_tokens.measure import premium_table
from burmese_tokens.plots import extension_tradeoff, premium_bars, share_curve
from burmese_tokens.tokenizers import MISTRAL, default_counters, load_mistral, optional_counters

OUT = Path(__file__).resolve().parent / "results"


def main(extra: bool = False, robustness: bool = False) -> None:
    OUT.mkdir(exist_ok=True)
    ntrex, talpco = load_ntrex(), load_talpco()
    for corpus in (ntrex, talpco):
        print(f"{corpus.name}: {len(corpus.english)} pairs, "
              f"{zawgyi_share(corpus.burmese_raw):.1%} of Burmese lines look like Zawgyi")

    # 1. How many more tokens does Burmese need?
    counters = default_counters() | (optional_counters() if extra else {})
    table = pd.concat([
        premium_table(ntrex, counters),
        premium_table(ntrex, counters, raw=True),
        premium_table(talpco, counters),
    ])
    table.to_csv(OUT / "premiums.csv")
    premium_bars(table, OUT / "premiums.png")
    print(table[["corpus", "premium", "median"]].to_string(), "\n")

    # 2. Why: how each tokenizer cuts up Burmese syllables.
    anatomy = pd.DataFrame(
        {(corpus.name, label): breakdown(corpus, load_mistral(label))
         for corpus in (ntrex, talpco) for label in MISTRAL}
    ).T.round(2)
    anatomy.to_csv(OUT / "anatomy.csv")
    print(anatomy.to_string(), "\n")

    # 3. What drives it: train tokenizers that see less and less Burmese.
    sweep = pd.DataFrame(burmese_share_sweep(ntrex, talpco, keep=[1, 0.3, 0.1, 0.03, 0.01, 0.003, 0.001]))
    sweep.round(4).to_csv(OUT / "share_sweep.csv", index=False)
    share_curve(sweep, OUT / "share_sweep.png")
    print(sweep.round(2).to_string(index=False), "\n")

    # 4. A fix: add Burmese tokens to the existing tokenizers. Chosen on NTREX, measured on TALPCo.
    sp, tekken = load_mistral("Mistral 32k (SentencePiece)")._model, load_mistral("Mistral Tekken 131k (BPE)")
    rows = pd.DataFrame(compare(ntrex, talpco, sp, tekken))
    rows.round(3).to_csv(OUT / "extension.csv", index=False)
    extension_tradeoff(rows, OUT / "extension.png")
    print(rows.round(2).to_string(index=False))

    if robustness:  # other n-gram orders, and an in-domain split of NTREX
        news_train = Corpus("NTREX lines 1-1500", ntrex.english[:1500], ntrex.burmese[:1500], [])
        news_test = Corpus("NTREX lines 1501+", ntrex.english[1500:], ntrex.burmese[1500:], [])
        grid = [pd.DataFrame(compare(train, test, sp, tekken, order=order)).assign(test=test.name, order=order)
                for train, test in [(ntrex, talpco), (news_train, news_test)] for order in (2, 3, 4, 5)]
        pd.concat(grid).round(3).to_csv(OUT / "extension_robustness.csv", index=False)


if __name__ == "__main__":
    main(extra="--extra" in sys.argv, robustness="--robustness" in sys.argv)
