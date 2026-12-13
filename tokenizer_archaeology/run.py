"""Tokenizer archaeology: can a tokenizer's vocabulary tell us how much of its
training text was Zawgyi-encoded Burmese?

    pip install -r requirements.txt
    python3 -I run.py            # downloads pinned files, writes results/

Every input is fetched from a pinned GitHub commit or Google Cloud Storage path
and checked against a SHA-256 hash, so the inputs cannot silently change.
"""
import collections
import csv
import hashlib
import json
import random
import statistics
import sys
import unicodedata
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from measures import bootstrap_median, fertility_ratio, zawgyi_only, zawgyi_share  # noqa: E402

DATA = HERE / "data"
OUT = HERE / "results"

# --------------------------------------------------------------------------
# 1. Inputs: local name -> (url, sha256)
# --------------------------------------------------------------------------
RAW = "https://raw.githubusercontent.com"
GCS = "https://storage.googleapis.com"
SIB = f"{RAW}/dadelani/sib-200/efad32e0fc601cfbfdf5ca80672f29697f6f401f/data/data"
XNLI = f"{RAW}/akhtet/myXNLI/397fce4c163213dc132966ee5692b245b80886d3"
TALPCO = f"{RAW}/matbahasa/TALPCo/eb4746249830e2c0a8b192a464a74616da3e0453"
MYPAR = f"{RAW}/ye-kyaw-thu/myPar/0cc676679edb7de56e62ca80565cb9342fc7c07f"
MYPOS = f"{RAW}/ye-kyaw-thu/myPOS/f1a620ba271cae3d8658441eb626450fca09cdfa"
RL = f"{RAW}/kaunghtetsan275/corpus/2e599bedac165583ec1d2e95b38a3491c02af90f"

TEXT = {
    "sib_mya_train.tsv": (f"{SIB}/mya_Mymr/train.tsv", "188573e16d26e0f2e55b01e5754eb3b5962de6947d408968d08127dcfd2ea01c"),
    "sib_mya_dev.tsv": (f"{SIB}/mya_Mymr/dev.tsv", "2251da34777afa9b544a6930da56d8c7ed49b7bee1280e74f6c493b3203d94f8"),
    "sib_mya_test.tsv": (f"{SIB}/mya_Mymr/test.tsv", "bf077645e2b7582e9456d3f16f9de3fdc39d2b00076d9476aed56da8c57563a6"),
    "sib_shn_train.tsv": (f"{SIB}/shn_Mymr/train.tsv", "84a19de8792c3496abd5f16390ef3db8bdd56be8ae572695d498efba1d703425"),
    "sib_shn_dev.tsv": (f"{SIB}/shn_Mymr/dev.tsv", "2313f1a5a2bf0f0eb9e9ae51f5e8761ff6ba92da207e79195e56814270f80df9"),
    "sib_shn_test.tsv": (f"{SIB}/shn_Mymr/test.tsv", "99bff024ce991c492d40122c1a208c627138b56d972dc2bd23b5ac3fcc41d361"),
    "myxnli_genre_test.tsv": (f"{XNLI}/output/my/my.genre.test.tsv", "ead04036e960d05990e4a9d70cf1d7ecf96d72f4e5d172dc0fcc2dfba0e944f1"),
    "talpco_myn.txt": (f"{TALPCO}/myn/data_myn.txt", "4558bb66fb9df8c1ecd26793e12e51a037af9aabf5290ca29b386dcfc7fdafd5"),
    "mypar_dev.my": (f"{MYPAR}/my-rk/ver-0.1/dev.my", "b5517ba378d7a72dabfa9029377987b9b5981575068af07b156291b7c05926db"),
    "mypar_test.my": (f"{MYPAR}/my-rk/ver-0.1/test.my", "e3c93678816b0cf03b42f99e157d822e4d2ee32e5408c55b71c334e6efec782a"),
    "mypos.txt": (f"{MYPOS}/corpus-ver-3.0/corpus/mypos-ver.3.0.shuf.notag.nopunc.txt", "a1dff68a8eeeab0b1c578d68e204e1182ef3df60cc65203f1acd6dc6fdbccd76"),
    "rl_mya_jsw.txt": (f"{RL}/data/mya_jsw.txt", "cd2b868b08ce712fe6893c6063d6746d3e9a170bad9647b2fd478509a0b1210a"),
    "rl_mya_mmtimes.txt": (f"{RL}/data/mya_mmtimes.txt", "fc584404202cc5d4ce373b4cd6ed4647bc21aac0142b4e56886c774e051943fe"),
    "rl_mnw_wikipedia.txt": (f"{RL}/data/mnw_wikipedia.txt", "57e4326d4e46abc412e8ef417f3cb3b818533c64e4ac12de52bea8352d796b28"),
    "rl_ksw_youversion.txt": (f"{RL}/data/ksw_youversion.txt", "583d0f7c4f5b1fcabf8142e6236ccbf513588d2d59ed011048d89a6e8709aa7b"),
}

# SentencePiece tokenizers, from the model makers' own public storage.
SPM = {
    "mT5": (f"{GCS}/t5-data/vocabs/mc4.250000.100extra/sentencepiece.model", "ef78f86560d809067d12bac6c09f19a462cb3af3f54d2b8acbba26e1433125d6"),
    "umT5": (f"{GCS}/t5-data/vocabs/umt5.256000/sentencepiece.model", "e3909a67b780650b35cf529ac782ad2b6b26e6d1f849d3fbb6a872905f452458"),
    "MADLAD-400 256k": (f"{GCS}/madlad-400-checkpoints/vocabulary/256k_vocab/spm.model", "ef11ac9a22c7503492f56d48dce53be20e339b63605983e9f27d2cd0e0f3922c"),
    "MADLAD-400 128k": (f"{GCS}/madlad-400-checkpoints/vocabulary/128k_vocab/spm.model", "df65ad942bf9646454eaaff5bdb08e155b6b4e105ae8e2dac96d0ebb2e455073"),
    "Gemma 2": (f"{GCS}/gemma-data/tokenizers/tokenizer_gemma2.model", "61a7b147390c64585d6c3543dd6fc636906c9af3865a5548f27f31aee1d4c8e2"),
    "Gemma 3": (f"{GCS}/gemma-data/tokenizers/tokenizer_gemma3.model", "1299c11d7cf632ef3b4e11937501358ada021bbdf7c47638d13c0ee982f2e79c"),
    "Gemma 4": (f"{GCS}/gemma-data/tokenizers/tokenizer_gemma4.model", "9f318ac4dc02f8580e3f65ff0b37286e7c3d1e5d664737bb2c8ca812b5453162"),
}
# Mistral tokenizers ship inside the mistral-common package (PyPI), no download.
MISTRAL = ["Mistral v1 (32k)", "Mistral Tekken (131k)"]

# What other sources report about the training data (used only for the chart/README).
REFERENCE = {
    "mT5": "mC4 Burmese validation: 68.6-69.8% of lines flagged Zawgyi (knayi-myscript PR #59)",
    "MADLAD-400 256k": "MADLAD-400 paper: Zawgyi documents converted to Unicode",
    "MADLAD-400 128k": "MADLAD-400 paper: Zawgyi documents converted to Unicode",
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(name, url, digest):
    path = DATA / name
    if not path.exists():
        DATA.mkdir(exist_ok=True)
        print("downloading", url)
        urllib.request.urlretrieve(url, path)
    got = sha256(path)
    if got != digest:
        raise SystemExit(f"{name}: SHA-256 mismatch ({got}); the upstream file changed")
    return path


# --------------------------------------------------------------------------
# 2. Corpora: the same Burmese sentences in Unicode and in Zawgyi
# --------------------------------------------------------------------------
def read_lines(p):
    with open(p, encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def tsv_column(p, col):
    with open(p, encoding="utf-8", newline="") as f:
        return [r[col].strip() for r in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE) if r.get(col)]


def fasttext_lines(p):  # ricelang corpus lines look like "__label__mya <text>"
    return [line.split(" ", 1)[1].strip() for line in read_lines(p) if " " in line]


def myanmar_chars(t):
    return sum("က" <= c <= "႟" for c in t)


def build_corpora(rng, max_sentences=30000):
    from myanmar import converter
    from myanmartools import ZawgyiDetector

    detector = ZawgyiDetector()
    d = DATA
    mypos = read_lines(d / "mypos.txt")  # word-segmented with spaces
    raw = []
    for split in ("train", "dev", "test"):
        raw += tsv_column(d / f"sib_mya_{split}.tsv", "text")
    raw += tsv_column(d / "myxnli_genre_test.tsv", "sentence2_my")
    raw += [line.split("\t", 1)[1] for line in read_lines(d / "talpco_myn.txt") if "\t" in line]
    raw += read_lines(d / "mypar_dev.my") + read_lines(d / "mypar_test.my")
    raw += fasttext_lines(d / "rl_mya_jsw.txt") + fasttext_lines(d / "rl_mya_mmtimes.txt")
    raw += [line.replace(" ", "") for line in mypos]

    # Keep clean Unicode Burmese only (NFC, detector very sure it is not Zawgyi).
    unicode_lines = sorted({unicodedata.normalize("NFC", t) for t in raw if myanmar_chars(t) >= 5})
    unicode_lines = [t for t in unicode_lines if detector.get_zawgyi_probability(t) < 0.05]
    if len(unicode_lines) > max_sentences:
        unicode_lines = rng.sample(unicode_lines, max_sentences)

    # Convert each sentence to Zawgyi; keep pairs where the result really reads as Zawgyi.
    pairs = []
    for u in unicode_lines:
        z = converter.convert(u, "unicode", "zawgyi")
        if z != u and detector.get_zawgyi_probability(z) > 0.95:
            pairs.append((u, z))

    other = {
        "shan": [t for s in ("train", "dev", "test") for t in tsv_column(d / f"sib_shn_{s}.tsv", "text")],
        "mon": fasttext_lines(d / "rl_mnw_wikipedia.txt")[:20000],
        "karen": fasttext_lines(d / "rl_ksw_youversion.txt")[:20000],
    }

    # The 500 most frequent myPOS words whose Zawgyi spelling differs.
    counts = collections.Counter(w for line in mypos for w in line.split())
    words = []
    for w, c in counts.most_common():
        w = unicodedata.normalize("NFC", w)
        if myanmar_chars(w) == 0:
            continue
        z = converter.convert(w, "unicode", "zawgyi")
        if z != w:
            words.append((w, z, c))
        if len(words) == 500:
            break
    return pairs, other, words


# --------------------------------------------------------------------------
# 3. Tokenizers: one tiny wrapper so SentencePiece and Mistral look the same
# --------------------------------------------------------------------------
class SentencePieceTok:
    def __init__(self, name, path):
        import sentencepiece as spm
        from sentencepiece import sentencepiece_model_pb2 as pb

        self.name = name
        self.sp = spm.SentencePieceProcessor(model_file=str(path))
        proto = pb.ModelProto()
        proto.ParseFromString(path.read_bytes())
        self.kind = pb.TrainerSpec.ModelType.Name(proto.trainer_spec.model_type)
        self.vocab = self.sp.get_piece_size()

    def encode(self, text):
        return self.sp.encode(text)

    def piece(self, i):
        return self.sp.id_to_piece(i)

    def loglik(self, text):
        """Best-segmentation log-likelihood (meaningful for UNIGRAM models only)."""
        return sum(self.sp.get_score(i) for i in self.sp.encode(text))


class MistralTok:
    def __init__(self, name):
        from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

        self.name = name
        mt = MistralTokenizer.v1() if "v1" in name else MistralTokenizer.v3(is_tekken=True)
        self.tok = mt.instruct_tokenizer.tokenizer
        self.kind = "BPE"
        self.vocab = self.tok.n_words

    def encode(self, text):
        return self.tok.encode(text, bos=False, eos=False)

    def piece(self, i):
        return self.tok.id_to_piece(i)


# --------------------------------------------------------------------------
# 4. Run
# --------------------------------------------------------------------------
def analyse(tok, pairs, other, words, rng):
    corpora = {"unicode": [u for u, _ in pairs], "zawgyi": [z for _, z in pairs], **other}
    used, n_tokens = {}, {}
    for name, sentences in corpora.items():
        c = collections.Counter()
        for s in sentences:
            c.update(tok.encode(s))
        used[name] = c
        n_tokens[name] = sum(c.values())
    elsewhere = set(used["unicode"]) | set(used["shan"]) | set(used["mon"]) | set(used["karen"])
    only = zawgyi_only(used["zawgyi"], elsewhere)
    burmese_tokens = set(used["unicode"]) | set(used["zawgyi"])
    row = {
        "tokenizer": tok.name,
        "type": tok.kind,
        "vocab_size": tok.vocab,
        "burmese_tokens_used": len(burmese_tokens),
        "zawgyi_only_tokens": len(only),
        "zawgyi_only_pct": round(100 * len(only) / len(burmese_tokens), 1),
        "tokens_per_sentence_unicode": round(n_tokens["unicode"] / len(pairs), 1),
        "tokens_per_sentence_zawgyi": round(n_tokens["zawgyi"] / len(pairs), 1),
        "fertility_ratio_zawgyi_over_unicode": round(fertility_ratio(n_tokens["zawgyi"], n_tokens["unicode"]), 3),
    }
    word_rows = []
    if tok.kind == "UNIGRAM":
        shares = []
        for w, z, c in words:
            lu, lz = tok.loglik(w), tok.loglik(z)
            s = zawgyi_share(lu, lz)
            shares.append(s)
            word_rows.append([tok.name, w, z, c, round(lu, 3), round(lz, 3), round(s, 4)])
        lo, hi = bootstrap_median(shares, rng)
        row.update(estimated_zawgyi_share_median=round(statistics.median(shares), 3),
                   ci95_low=round(lo, 3), ci95_high=round(hi, 3),
                   words_preferring_zawgyi=sum(s > 0.5 for s in shares),
                   words_compared=len(shares),
                   # How many of the 500 words are a single piece in at least one spelling:
                   # with few multi-character Burmese pieces the comparison carries little signal.
                   words_single_piece=sum(len(tok.encode(w)) <= 2 or len(tok.encode(z)) <= 2 for w, z, _ in words))
    examples = [[tok.name, i, tok.piece(i), " ".join(f"U+{ord(ch):04X}" for ch in tok.piece(i) if ord(ch) > 127), used["zawgyi"][i]]
                for i in sorted(only, key=lambda i: -used["zawgyi"][i])[:15]]
    return row, word_rows, examples


def write_csv(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def chart(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    blue, ink, ink2 = "#257de0", "#191919", "#666666"
    # Only tokenizers where at least half the words are one or two pieces: otherwise
    # most words are spelled out character by character and the comparison says little.
    uni = [r for r in rows if "estimated_zawgyi_share_median" in r and r["words_single_piece"] >= 250]
    fig, ax = plt.subplots(figsize=(7.5, 3.2), dpi=160)
    y = list(range(len(uni)))[::-1]
    for yi, r in zip(y, uni):
        m, lo, hi = (100 * r[k] for k in ("estimated_zawgyi_share_median", "ci95_low", "ci95_high"))
        ax.plot([lo, hi], [yi, yi], color=blue, lw=2, solid_capstyle="round")
        ax.plot([m], [yi], "o", color=blue, ms=8, mec="white", mew=2)
        ax.text(hi + 2, yi, f"{m:.0f}%", va="center", color=ink, fontsize=9)
    ax.axvspan(68.6, 69.8, color="#cce3fd", zorder=0)
    ax.text(69.2, max(y) + 0.6, "mC4 Burmese lines\nflagged Zawgyi: 68.6-69.8%", ha="center", va="bottom", fontsize=8, color=ink2)
    ax.set_yticks(y, [r["tokenizer"] for r in uni], color=ink)
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.6, max(y) + 1.6)
    ax.set_xlabel("Zawgyi share read off the tokenizer (median of 500 words, 95% interval)", color=ink2, fontsize=9)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(left=False, colors=ink2)
    ax.grid(axis="x", color="#e6e6e6", lw=0.8)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(path)


def main():
    rng = random.Random(0)
    OUT.mkdir(exist_ok=True)
    for name, (url, digest) in TEXT.items():
        fetch(name, url, digest)
    toks = [SentencePieceTok(n, fetch(f"{n.replace(' ', '_')}.model", u, h)) for n, (u, h) in SPM.items()]
    toks += [MistralTok(n) for n in MISTRAL]

    pairs, other, words = build_corpora(rng)
    print(f"{len(pairs)} paired sentences; " + ", ".join(f"{k} {len(v)}" for k, v in other.items()) + f"; {len(words)} words")
    rows, all_words, all_examples = [], [], []
    for tok in toks:
        row, word_rows, examples = analyse(tok, pairs, other, words, rng)
        print(json.dumps(row, ensure_ascii=False))
        rows.append(row)
        all_words += word_rows
        all_examples += examples

    header = list(dict.fromkeys(k for r in rows for k in r))
    write_csv(OUT / "summary.csv", header, [[r.get(k, "") for k in header] for r in rows])
    write_csv(OUT / "paired_words.csv", ["tokenizer", "unicode", "zawgyi", "mypos_count", "loglik_unicode", "loglik_zawgyi", "zawgyi_share"], all_words)
    write_csv(OUT / "zawgyi_only_examples.csv", ["tokenizer", "id", "piece", "codepoints", "count_in_zawgyi_corpus"], all_examples)
    write_csv(OUT / "corpus_sizes.csv", ["set", "sentences"], [["paired unicode/zawgyi", len(pairs)]] + [[k, len(v)] for k, v in other.items()] + [["words compared", len(words)]])
    chart(rows, OUT / "zawgyi_share.png")


if __name__ == "__main__":
    main()
