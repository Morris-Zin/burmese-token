"""The three measures, kept small so each can be read and tested on its own."""
import math
import statistics


def zawgyi_share(loglik_unicode, loglik_zawgyi):
    """Share of the probability that a unigram tokenizer gives to the Zawgyi spelling.

    A unigram SentencePiece model stores log P(piece), learned from its training
    text. For one word we compare the best-segmentation log-likelihood of its two
    spellings:  share = P(zawgyi) / (P(zawgyi) + P(unicode)).
    If the training text spelled the word in Zawgyi 70% of the time, the share
    should be near 0.7.
    """
    return 1.0 / (1.0 + math.exp(loglik_unicode - loglik_zawgyi))


def zawgyi_only(used_zawgyi, used_elsewhere):
    """Token ids produced by Zawgyi text but never by Unicode Burmese, Shan, Mon or Karen."""
    return sorted(set(used_zawgyi) - set(used_elsewhere))


def fertility_ratio(tokens_zawgyi, tokens_unicode):
    """Tokens needed for the Zawgyi copy divided by tokens for the Unicode copy.

    About 1.0 means the tokenizer handles Zawgyi as well as Unicode, which it can
    only do if its training text had plenty of Zawgyi.
    """
    return tokens_zawgyi / tokens_unicode


def bootstrap_median(values, rng, n=2000):
    """95% interval for the median, by resampling words with replacement."""
    meds = sorted(statistics.median(rng.choices(values, k=len(values))) for _ in range(n))
    return meds[int(0.025 * n)], meds[int(0.975 * n) - 1]
