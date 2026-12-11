"""A small Kneser-Ney n-gram language model, to compare tokenizations fairly.

Bits per character does not depend on how text is cut into tokens, so a
tokenization that saves tokens but makes text harder to predict shows up as
a higher score.
"""
import math
from collections import Counter


class KneserNey:
    def __init__(self, sentences: list[list], vocab_size: int, order: int = 3, discount: float = 0.75):
        self.order, self.discount, self.vocab_size = order, discount, vocab_size
        raw = Counter(g for s in sentences for g in self._ngrams(s))
        left_contexts = Counter(g[1:] for g in raw if len(g) > 1)
        self.count, self.total, self.types = Counter(), Counter(), Counter()
        for gram, n in raw.items():
            # Lower orders count distinct left contexts (Kneser-Ney continuation counts).
            if len(gram) < order and gram[0] != "<s>":
                n = left_contexts[gram]
            self.count[gram] = n
            self.total[gram[:-1], len(gram)] += n
            self.types[gram[:-1], len(gram)] += 1

    def _pad(self, sentence: list) -> list:
        return ["<s>"] * (self.order - 1) + list(sentence) + ["</s>"]

    def _ngrams(self, sentence: list):
        s = self._pad(sentence)
        for i in range(self.order - 1, len(s)):
            for k in range(1, self.order + 1):
                yield tuple(s[i - k + 1:i + 1])

    def prob(self, history: tuple, word) -> float:
        p = 1 / self.vocab_size
        for k in range(1, self.order + 1):
            context = history[len(history) - k + 1:] if k > 1 else ()
            total = self.total[context, k]
            if total:
                seen = max(self.count[context + (word,)] - self.discount, 0)
                p = seen / total + self.discount * self.types[context, k] / total * p
        return p

    def bits(self, sentences: list[list]) -> float:
        total = 0.0
        for sentence in sentences:
            s = self._pad(sentence)
            for i in range(self.order - 1, len(s)):
                total -= math.log2(self.prob(tuple(s[i - self.order + 1:i]), s[i]))
        return total


def bits_per_character(train: list[list], test: list[list], test_text: list[str], vocab_size: int,
                       order: int = 3, discount: float = 0.75) -> float:
    lm = KneserNey(train, vocab_size, order, discount)
    return lm.bits(test) / sum(len(line) + 1 for line in test_text)  # +1: end of sentence
