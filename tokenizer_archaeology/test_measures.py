import math
import random

from measures import bootstrap_median, fertility_ratio, zawgyi_only, zawgyi_share


def test_share_is_half_when_spellings_equally_likely():
    assert zawgyi_share(-10.0, -10.0) == 0.5


def test_share_recovers_known_ratio():
    # Zawgyi spelling 7x as likely as Unicode -> share 7/8
    assert math.isclose(zawgyi_share(math.log(1), math.log(7)), 7 / 8)


def test_zawgyi_only_excludes_tokens_seen_elsewhere():
    assert zawgyi_only({1: 5, 2: 3, 9: 1}, {2, 3}) == [1, 9]


def test_fertility_ratio():
    assert fertility_ratio(150, 100) == 1.5


def test_bootstrap_interval_contains_median_of_constant_data():
    lo, hi = bootstrap_median([0.7] * 50, random.Random(0), n=200)
    assert lo == hi == 0.7
