from burmese_tokens.data import is_zawgyi, to_unicode
from burmese_tokens.measure import premium

ZAWGYI = "ကိုယ္စားလွယ္မ်ားသည္"      # NTREX-128 line, Zawgyi encoding
UNICODE = "ကိုယ်စားလှယ်များသည်"     # the same words in Unicode
RAIN = "မိုးရွာမလိုပဲ။"            # valid Unicode that the detector flags


def test_zawgyi_corpus_is_converted():
    assert is_zawgyi(ZAWGYI)
    assert to_unicode([ZAWGYI, ZAWGYI]) == [UNICODE, UNICODE]


def test_unicode_corpus_is_left_alone_despite_false_positive():
    assert is_zawgyi(RAIN)  # a short-line false positive
    lines = [RAIN, UNICODE, UNICODE]
    assert to_unicode(lines) == lines


def test_premium_is_ratio_of_totals():
    result = premium(["ab", "abcd"], ["abcd", "abcdefgh"], len)
    assert result["premium"] == 2
    assert result["burmese"] == 12


def test_empty_english_lines_are_skipped_everywhere():
    result = premium(["", "ab"], ["abc", "abcd"], len)
    assert result["burmese"] == 4 and result["premium"] == 2


def test_a_syllable_is_split_into_byte_fragments():
    from burmese_tokens.anatomy import is_fragment, syllables
    from burmese_tokens.tokenizers import encode, load_mistral, token_bytes

    thanks = "ကျေးဇူးတင်ပါတယ်"  # "thank you"
    assert syllables(thanks) == ["ကျေး", "ဇူး", "တင်", "ပါ", "တယ်"]
    tok = load_mistral("Mistral 32k (SentencePiece)")
    pieces = [token_bytes(tok, i) for i in encode(tok, thanks)]
    assert b"".join(pieces).strip() == thanks.encode()
    assert len(pieces) == 26 and sum(map(is_fragment, pieces)) == 15


def test_trained_tokenizer_reaches_its_vocab_size():
    from burmese_tokens.experiment import train_bpe

    lines = [f"sentence number {i} about topic {i % 7}" for i in range(300)]
    assert train_bpe(lines, vocab_size=300).get_piece_size() == 300
