# Tokenizer archaeology: reading Zawgyi out of a model's vocabulary

A separate study in this repo. It builds on finding 4 of the [main README](../README.md) (NTREX-128's Burmese is Zawgyi) and has its own code and requirements.

**Question.** Model makers rarely publish exactly what text their models were trained on. For Burmese, one hidden property matters a lot: how much of the text was in **Zawgyi**, the non-standard font encoding that most Burmese phones and websites used until about 2019. Zawgyi uses the same Unicode code points as standard Burmese but in a different order, with different meanings, so the same word has two different byte spellings (for example the plural marker တွေ is `တ ွ ေ` in Unicode and `ေ တ ြ` in Zawgyi).

A tokenizer is trained on a sample of the model's training text, and its vocabulary keeps a record of that sample. **Can we read the Zawgyi share of a model's training text off its tokenizer alone, with no access to the data?**

![Zawgyi share read off the tokenizer](results/zawgyi_share.png)

## Method

We take 29,751 clean Unicode Burmese sentences from six public sources, convert each one to Zawgyi, and keep the pairs where Google's detector (`myanmartools`) is sure the converted copy is Zawgyi. Then, for each tokenizer:

1. **Zawgyi-only tokens:** these are tokens that the Zawgyi copies produce but that the Unicode copies never produce. Shan, Mon and S'gaw Karen text never produce them either. Those languages are excluded because Zawgyi borrows their code points.
2. **Fertility ratio:** the number of tokens per sentence for the Zawgyi copy divided by the number for the Unicode copy. A ratio near 1 means the tokenizer learned Zawgyi spellings as well as Unicode ones.
3. **Paired-spelling share (unigram tokenizers only).** A unigram SentencePiece tokenizer stores a log-probability for every piece, learned from its training text. For the 500 most frequent myPOS words whose spellings differ, we compare the likelihood of the two spellings:
   `share = P(Zawgyi spelling) / (P(Zawgyi) + P(Unicode))`.
   If the training text spelled a word in Zawgyi 70% of the time, its share should be near 0.7. The study reports the median over the 500 words, with a 95% bootstrap interval.

We tested nine tokenizers, all downloaded from the model makers' own public storage or package:
- mT5 (trained on mC4)
- umT5
- MADLAD-400 at 256k and 128k
- Gemma 2, 3 and 4
- Mistral v1 and Mistral Tekken

## Results

| Tokenizer | Type | Zawgyi-only tokens (% of Burmese tokens used) | Fertility Zawgyi / Unicode | Zawgyi share read off tokenizer (95% interval) |
|---|---|---|---|---|
| mT5 | unigram | 1,049 (20.1%) | 0.95 | **69.2%** (67.9–71.4) |
| umT5 | unigram | 45 (1.5%) | 1.01 | inconclusive (see below) |
| MADLAD-400 256k | unigram | 166 (3.8%) | 1.23 | **1.5%** (0.2–4.3) |
| MADLAD-400 128k | unigram | 96 (2.7%) | 1.20 | **1.0%** (0.2–5.4) |
| Gemma 2 | BPE | 0 | 1.19 | n/a (BPE) |
| Gemma 3 / Gemma 4 | BPE | 0 | 1.85 | n/a (BPE) |
| Mistral v1 (32k) | BPE | 0 | 1.13 | n/a (BPE) |
| Mistral Tekken (131k) | BPE | 0 | 1.54 | n/a (BPE) |

All numbers are in `results/summary.csv`. Per-word values are in `results/paired_words.csv`, and the most frequent Zawgyi-only tokens are in `results/zawgyi_only_examples.csv`.

## What the results show

1. **The mT5 estimate matches an independent count.** Read off mT5's tokenizer alone, the Zawgyi share comes out at 69% (95% interval 68–71%). Separately, detectors flag 68.6% (knayi) and 69.8% (myanmar-tools) of the lines in the mC4 Burmese validation set as Zawgyi ([knayi-myscript PR #59](https://github.com/greenlikeorange/knayi-myscript/pull/59)). mC4 is the corpus mT5 was trained on. 428 of the 500 words are more likely in their Zawgyi spelling.
2. **MADLAD-400 reads as almost Zawgyi-free (1–2%).** This matches the MADLAD-400 paper, which says Zawgyi documents were converted to Unicode before training. The two cases act as a positive control (mT5) and a negative control (MADLAD).
3. **mT5 spends a fifth of its Burmese vocabulary on Zawgyi.** 1,049 of the Burmese tokens it uses appear only in Zawgyi text. Some are among its most common tokens: id 7746 is `မ်ား`, the Zawgyi spelling of the plural များ. Text in modern Unicode never reaches these tokens, so fine-tuning on Unicode data never updates them.
4. **The BPE tokenizers (Gemma, Mistral) have no Zawgyi-only tokens.** Zawgyi copies also cost them 13–85% more tokens. That fits training text with little Zawgyi, but it does not prove the text had none. BPE merges carry no probabilities, so measure 3 does not apply to them.
5. **The umT5 result is inconclusive.** umT5 has few multi-character Burmese pieces, so only 154 of the 500 words are one or two pieces long. Most words get spelled out character by character, which gives both spellings nearly the same likelihood, so the median sits at 50% by construction. The chart leaves out any tokenizer where fewer than half the words are one or two pieces.

## Limitations

- There is only **one positive control**, mT5. The match with the mC4 count could be partly coincidence. Also, mT5's tokenizer was trained on its own sample of mC4 (with language re-weighting), not on the validation split that PR #59 counted. A second positive control is needed, such as XLM-R, which was trained on CC-100 with its separate Zawgyi split. Its files are on hosts this environment cannot reach.
- The Zawgyi copies are **machine-converted** with `python-myanmar`. A second converter (ricelang's `cvt2zg`) gave nearly the same estimates: 69.4% for mT5 and 0.9% for MADLAD 256k. Real Zawgyi text can still differ from converted text in places.
- Measure 3 uses the **best-segmentation** likelihood, not the full marginal likelihood, and it treats every word on its own.
- "Zawgyi-only" means never produced by the Unicode, Shan, Mon or Karen text **in our sample**. A larger Unicode sample could reach a few of these tokens.
- The study did not test whether these tokens are under-trained in the models themselves. That needs model weights, for example embedding norms, as in Land & Bartolo 2024.

## Related work and novelty

- Hayase et al., "Data Mixture Inference: What do BPE Tokenizers Reveal about their Training Data?", NeurIPS 2024 ([arXiv 2407.16607](https://arxiv.org/abs/2407.16607)), infer *which languages* are in the training data from BPE merge order.
- Land & Bartolo, "Fishing for Magikarp", EMNLP 2024 ([link](https://aclanthology.org/2024.emnlp-main.649)), find unreachable and under-trained tokens.
- The MADLAD-400 paper (Kudugunta et al. 2023, [arXiv 2309.04662](https://arxiv.org/abs/2309.04662)) converts Zawgyi but reports no share.
- A literature search on 11 December 2026 found no prior work that reads a *text encoding* such as Zawgyi off a tokenizer, or that uses a unigram tokenizer's piece probabilities to estimate it. The search covered arXiv, the ACL Anthology and GitHub through web search. This is a statement about that search only.

## Next steps

1. **Add more positive controls in Colab, where Hugging Face is reachable.** Candidates are XLM-R (CC-100 includes Zawgyi), BLOOM, NLLB, and Llama and Qwen tokenizers.
2. **Extend the share estimate to BPE.** Merge order could stand in for probability, as in Hayase et al.
3. **Check whether the mT5 Zawgyi-only tokens are under-trained** in the released mT5 and Flan-T5 weights.
4. **Apply the same idea to other legacy fonts:** Kruti Dev for Hindi, Bijoy for Bengali, and FM fonts for Sinhala.

## Rerun

```
pip install -r requirements.txt
cd tokenizer_archaeology
python3 -I run.py      # about 10 minutes on a laptop CPU; downloads ~30 MB into data/
python3 -m pytest -q   # 5 tests for measures.py
```

Every downloaded file is pinned to a commit or storage path and checked by SHA-256. Two runs gave identical CSVs.

## Data and licences

- **SIB-200 / FLORES-200:** Burmese and Shan, CC BY-SA 4.0.
- **myXNLI:** CC BY-NC 4.0.
- **TALPCo:** CC BY 4.0.
- **myPar:** GPL-3.0 (repo LICENSE).
- **myPOS v3:** CC BY-NC-SA 4.0.
- **ricelang corpus:** Burmese news, Mon Wikipedia, and S'gaw Karen Bible text. Check the repo for its licence.
- **Tokenizers:** from Google Cloud Storage (T5, MADLAD-400, Gemma) and the `mistral-common` package.
- **Tools:** Zawgyi detection uses Google's `myanmartools`, and conversion uses `python-myanmar`.

Check each dataset's own repository before you redistribute anything. This folder does not include the downloaded data.
