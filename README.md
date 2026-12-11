# Why Burmese costs more tokens

Language models bill, limit and remember text in tokens. Burmese needs several times more tokens than English for the same meaning, so Burmese speakers pay more per request, fit less into a context window and wait longer for answers. This repo measures that gap, shows where it comes from, and tests what drives it.

![Burmese token premium across tokenizers and corpora](results/premiums.png)

## Findings

1. **Burmese needs 2.5 to 8 times more tokens than the same English.** On 1,996 news sentences (NTREX-128), Mistral's 32k SentencePiece tokenizer uses 7.9x as many tokens for Burmese as for English, and Mistral's newer 131k Tekken tokenizer uses 3.2x. On 1,372 everyday sentences (TALPCo) the figures are 6.0x and 2.5x. Per-sentence medians match the totals, so a few long sentences don't drive the result.

2. **The text itself is not longer.** Burmese uses about as many characters as English (1.27x on news, 0.97x on everyday text). The cost starts with encoding: every Myanmar character takes 3 bytes in UTF-8, so the same text is 2.8x to 3.5x more bytes. A tokenizer that hasn't learned Burmese pieces pays for those bytes.

3. **The tokenizer cuts Burmese below the letter.** English averages 1.2 to 1.35 tokens per word. Burmese needs 4.6 to 4.8 tokens per syllable on Mistral 32k, and over half of its Burmese tokens are fragments smaller than one letter. Mistral 32k has a token of its own for only 17 of the 74 Myanmar characters in the news text; every other one falls back to raw bytes, one token per byte. Tekken does better (1.8 to 1.9 tokens per syllable, about a fifth of them fragments), but its merges still split letters.

   | Text | Mistral 32k | Tekken 131k |
   |---|---|---|
   | ကျေးဇူးတင်ပါတယ် ("thank you", 5 syllables) | 26 tokens | 10 tokens |
   | Thank you | 2 tokens | 2 tokens |

4. **NTREX-128's Burmese is in Zawgyi, and that costs 60% more tokens.** Every Burmese sentence in it is encoded in Zawgyi, the legacy font encoding still common on the Myanmar web, not Unicode. Measured as shipped, Burmese costs 5.2x on Tekken instead of 3.2x after conversion: 60% more tokens, though the raw text is slightly shorter. The tokenizer learned Unicode Burmese, and Zawgyi's different code points don't match its pieces. To our knowledge this hasn't been reported for NTREX-128, though MADLAD-400 and WAT 2019 found Zawgyi mixed into web-crawled Myanmar data. Anyone evaluating on NTREX Burmese should convert it first.

5. **The premium tracks how much Burmese the tokenizer saw.** I trained small BPE tokenizers (vocabulary 4,000) on all NTREX English plus a shrinking sample of NTREX Burmese, then measured them on TALPCo, which training never sees. At an even split Burmese is slightly cheaper than English (0.89x). As Burmese falls to 0.1% of training sentences, the premium rises steadily to 2.87x. Three random samples per point stay within 0.2 of each other, and vocabularies of 2,000 and 8,000 show the same rise, from about 0.9x to 2.8x.

![Premium against the Burmese share of tokenizer training text](results/share_sweep.png)

| Burmese share of training sentences | 50% | 23% | 9.1% | 2.9% | 1% | 0.3% | 0.1% |
|---|---|---|---|---|---|---|---|
| Premium on unseen everyday text | 0.89 | 1.06 | 1.25 | 1.58 | 1.95 | 2.49 | 2.87 |

So the cost is not built into the Burmese script. It comes from how little Burmese tokenizers are trained on, and from Zawgyi text that doesn't match what they learned.

## How it's measured

- **Premium:** total Burmese tokens divided by total English tokens on aligned sentence pairs. The per-sentence median and quartiles are in `results/premiums.csv`.
- **Zawgyi:** detected with Google's [myanmar-tools](https://github.com/google/myanmar-tools) and converted with [pyidaungsu](https://github.com/kaunghtetsan275/pyidaungsu). The decision to convert is made for the whole corpus, not per line, because the detector gives false positives on short Unicode lines and converting those corrupts them (for example မိုးရွာမလိုပဲ။ in TALPCo).
- **Syllables:** pyidaungsu's rule-based syllable segmenter. A fragment is a non-ASCII token shorter than 3 bytes, the size of one Myanmar character.
- **Tokenizers:** both Mistral tokenizers ship inside the `mistral-common` package, so everything runs offline. `python run.py --extra` adds GPT-4, GPT-4o and Qwen 2.5 where they can be downloaded, such as in Colab.

## Related work

- Petrov et al., [Language Model Tokenizers Introduce Unfairness Between Languages](https://arxiv.org/abs/2305.15425) (NeurIPS 2023), measured premiums for many languages on FLORES-200 and found Burmese and Shan among the most expensive for GPT-style tokenizers.
- Ahia et al., [Do All Languages Cost the Same?](https://arxiv.org/abs/2305.13707) (EMNLP 2023), showed that non-Latin scripts can cost up to 5x more through commercial APIs.
- The SeaLLMs report ([arXiv 2312.00738](https://arxiv.org/abs/2312.00738), Table 1) found Burmese about 17x as expensive as English for ChatGPT's tokenizer, and brought it down to about 1.9x by extending the vocabulary.
- Rust et al., [How Good is Your Tokenizer?](https://aclanthology.org/2021.acl-long.243/) (ACL 2021), found that a dedicated tokenizer matters about as much as more pretraining data.
- Zhang et al. ([arXiv 2204.14268](https://arxiv.org/abs/2204.14268), AMTA 2022) varied a language's share of tokenizer training data much like finding 5, but measured translation quality rather than token cost, and didn't include Burmese. Arnett et al. ([arXiv 2510.21909](https://arxiv.org/abs/2510.21909)) and Foroutan et al.'s parity-aware BPE ([arXiv 2508.04796](https://arxiv.org/abs/2508.04796)), both 2025, study how to close these gaps.
- MADLAD-400 ([arXiv 2309.04662](https://arxiv.org/abs/2309.04662), §2.5) and Chen et al. at WAT 2019 ([arXiv 1910.06848](https://arxiv.org/abs/1910.06848)) report Zawgyi mixed into web-crawled Myanmar text.

To our knowledge, the curve in finding 5 hasn't been measured for Burmese before.

## Limitations

- Only the two Mistral tokenizers are measured offline. GPT-4, Gemma or Qwen may differ; `--extra` covers some of them where downloads work.
- The trained tokenizers are small (vocabulary 4,000, about 4,000 training sentences), far from production scale. The trend should hold, but the exact numbers won't transfer.
- In the training experiment English stays fixed and Burmese shrinks, so total training text also shrinks a little as the Burmese share falls.
- Syllable segmentation and Zawgyi conversion are rule-based. Two NTREX lines are still flagged as Zawgyi after conversion, both short false positives.
- NTREX writes the letter wa (ဝ) as the digit zero (၀) 166 times. Fixing that changes Tekken's count by only 21 tokens.
- The premium measures cost, context and speed, not answer quality.

## Reproduce

```
pip install -r requirements.txt
python run.py      # writes results/ in about 15 seconds
pytest             # 6 tests
```

`burmese_token_cost.ipynb` walks through the same steps. To run it in Colab, uncomment its first cell.

Code layout: `burmese_tokens/data.py` loads the corpora and fixes Zawgyi, `tokenizers.py` loads the tokenizers, `measure.py` computes premiums, `anatomy.py` explains them, `experiment.py` trains the small tokenizers, and `plots.py` draws the figures.

## Data

- [NTREX-128](https://github.com/MicrosoftTranslator/NTREX) by Microsoft (Federmann, Kocmi and Xin, [SUMEval 2022](https://aclanthology.org/2022.sumeval-1.4/)), CC BY-SA 4.0. One pair (line 681) is French on both sides and is dropped.
- [TALPCo](https://github.com/matbahasa/TALPCo) (Nomoto et al.), CC BY 4.0.

Both are downloaded on first run into `data/`, which git ignores.
