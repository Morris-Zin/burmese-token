"""Train small tokenizers to see what drives the Burmese premium.

Trained on NTREX news and measured on TALPCo everyday sentences, so the
test text is never seen in training.
"""
import random
import tempfile
from pathlib import Path

import sentencepiece as spm

from .data import Corpus
from .measure import premium


def train_bpe(lines: list[str], vocab_size: int) -> spm.SentencePieceProcessor:
    with tempfile.TemporaryDirectory() as tmp:
        text_file, prefix = Path(tmp) / "train.txt", Path(tmp) / "bpe"
        text_file.write_text("\n".join(lines), encoding="utf-8")
        spm.SentencePieceTrainer.train(
            input=str(text_file), model_prefix=str(prefix), model_type="bpe",
            vocab_size=vocab_size, character_coverage=1.0, byte_fallback=True,
            hard_vocab_limit=False, minloglevel=2,
        )
        return spm.SentencePieceProcessor(model_file=f"{prefix}.model")


def burmese_share_sweep(train: Corpus, test: Corpus, keep: list[float],
                        vocab_size: int = 4000, seeds: int = 3) -> list[dict]:
    """Train on all English plus a sample of the Burmese; measure on unseen text.

    English text and vocabulary size stay fixed; only the amount of Burmese
    changes (so the total training text shrinks a little as it falls).
    """
    results = []
    for fraction in keep:
        n = max(1, round(fraction * len(train.burmese)))
        scores = []
        for seed in range(seeds if n < len(train.burmese) else 1):  # all of it: no sampling
            burmese = random.Random(seed).sample(train.burmese, n)
            sp = train_bpe(train.english + burmese, vocab_size)
            scores.append(premium(test.english, test.burmese, lambda s: len(sp.encode(s)))["premium"])
        results.append({"burmese_sentence_share": n / (n + len(train.english)),
                        "premium": sum(scores) / len(scores),
                        "min": min(scores), "max": max(scores)})
    return results
