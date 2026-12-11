# Why Burmese costs more tokens, and how to cut the cost

Language models bill, limit and remember text in tokens. Burmese needs several times more tokens than English for the same meaning, so Burmese speakers pay more per request, fit less into a context window and wait longer for answers. This repo measures that gap, shows where it comes from, tests what drives it, and lowers it without losing any text or making it harder for a model to predict.

![Burmese token premium across tokenizers and corpora](results/premiums.png)

## Findings

1. **Burmese needs 2.5 to 8 times more tokens than the same English.** On 1,996 news sentences (NTREX-128), Mistral's 32k SentencePiece tokenizer uses 7.9x as many tokens for Burmese as for English, and Mistral's newer 131k Tekken tokenizer uses 3.2x. On 1,372 everyday sentences (TALPCo) the figures are 6.0x and 2.5x. Per-sentence medians match the totals, so a few long sentences don't drive the result.

2. **The text itself is not longer.** Burmese uses about as many characters as English (1.27x on news, 0.97x on everyday text). The cost starts with encoding: every Myanmar character takes 3 bytes in UTF-8, so the same text is 2.8x to 3.5x more bytes. A tokenizer that hasn't learned Burmese pieces pays for those bytes.

3. **The tokenizer cuts Burmese below the letter.** English averages 1.2 to 1.35 tokens per word. Burmese needs 5.1 tokens per syllable on Mistral 32k, and over half of its Burmese tokens are fragments smaller than one letter. Mistral 32k has a token of its own for only 17 of the 74 Myanmar characters in the news text; every other one falls back to raw bytes, one token per byte. Tekken does better (1.9 to 2.1 tokens per syllable, about a fifth of them fragments), but its merges still split letters.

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

## Cutting the cost: repair the tokenizer with whole syllables

If the cost comes from missing Burmese pieces, adding the right pieces should remove most of it. The method has three steps, all lossless:

1. **Normalize.** Convert Zawgyi to Unicode before tokenizing. On NTREX this alone cuts Tekken's Burmese tokens by 38%.
2. **Repair characters.** Give each Myanmar character that has no token its own token. Mistral 32k lacks 143 of them, and each one costs 3 byte tokens today. Tekken works on bytes, so it needs no repair.
3. **Add whole syllables.** Add the 1,024 most frequent Burmese syllables as tokens. Text is split into syllables with a small lossless rule-based splitter (`burmese_tokens/syllables.py`), and added tokens are matched first, longest first, as added tokens work in Hugging Face tokenizers.

Tokens are chosen on NTREX news and measured on TALPCo everyday sentences, which never influence the choice.

| Tokenizer | Tokens added | Burmese premium | Burmese tokens saved | Bits per character |
|---|---|---|---|---|
| Mistral 32k, original | 0 | 6.02x | | 3.72 |
| + 143 missing characters | 143 (0.4% of vocab) | 3.92x | 35% | 3.09 |
| + 1,024 syllables | 1,167 (3.6%) | **1.73x** | **71%** | **2.74** |
| Mistral Tekken, original | 0 | 2.54x | | 2.98 |
| + 1,024 syllables | 1,024 (0.8%) | **1.61x** | **37%** | **2.78** |

![Token premium against bits per character for each way of extending the tokenizers](results/extension.png)

### Does it lose anything?

- **No text is lost.** Every extended tokenizer decodes every test sentence back to the exact input, and English is tokenized exactly as before (both checked in `tests/`).
- **Text gets easier to predict, not harder.** Fewer tokens would be no use if the new tokens made text harder to model. To check, I train a small Kneser-Ney n-gram language model on NTREX in each tokenization and score TALPCo in bits per character, a measure that doesn't depend on how text is cut. Adding 1,024 syllables lowers bits per character in all 16 settings tested: both tokenizers, n-gram orders 2 to 5, and two test sets (TALPCo, and NTREX lines the tokens were not chosen on). `python run.py --robustness` writes all 16 to `results/extension_robustness.csv`.
- **Syllables or BPE pieces?** As a comparison I also added the first pieces a BPE tokenizer learns on Burmese. Per added token, BPE pieces save a little more: 1,024 of them give 1.65x and 1.56x instead of 1.73x and 1.61x. But syllables score the best bits per character in 14 of the 16 settings, and 4,096 BPE pieces, the cheapest option, no longer beat the original Tekken on TALPCo at n-gram orders 4 and 5. About 5% of the BPE pieces also start with a combining mark, so they aren't units a reader would recognise. Syllables give nearly all the savings while staying whole, readable units.

What this does and doesn't prove: the check shows that the shorter token sequences are at least as learnable as the originals for a model trained from scratch on them. It doesn't show that an existing model like Mistral 7B keeps its quality after extension, because the new tokens start with untrained embeddings. Yamaguchi et al. (below) show that a small amount of adaptation recovers performance for added tokens, including for Burmese; testing that on a neural model is the next step.

## Related study: reading Zawgyi out of a tokenizer

[`tokenizer_archaeology/`](tokenizer_archaeology/) asks whether a tokenizer's vocabulary reveals how much of its training text was Zawgyi. Read off mT5's tokenizer alone, the Zawgyi share of its Burmese comes out at 69% (95% interval 68 to 71%). Detectors flag 68.6 to 69.8% of mC4 Burmese lines as Zawgyi, and mC4 is the corpus mT5 was trained on. MADLAD-400, which converted Zawgyi before training, reads 1 to 2%. The study has its own code, requirements and 5 tests, which `pytest` at the top level also runs.

## How it's measured

- **Premium:** total Burmese tokens divided by total English tokens on aligned sentence pairs. The per-sentence median and quartiles are in `results/premiums.csv`.
- **Zawgyi:** detected with Google's [myanmar-tools](https://github.com/google/myanmar-tools) and converted with [pyidaungsu](https://github.com/kaunghtetsan275/pyidaungsu). The decision to convert is made for the whole corpus, not per line, because the detector gives false positives on short Unicode lines and converting those corrupts them (for example မိုးရွာမလိုပဲ။ in TALPCo).
- **Syllables:** a rule-based splitter after Ye Kyaw Thu's sylbreak. Stacked consonants, kinzi and the great sa join the syllable before them, so ကမ္ဘာ stays whole. A fragment is a non-ASCII token shorter than 3 bytes, the size of one Myanmar character.
- **Tokenizers:** both Mistral tokenizers ship inside the `mistral-common` package, so everything runs offline. `python run.py --extra` adds GPT-4, GPT-4o and Qwen 2.5 to the premium table where they can be downloaded, such as in Colab.
- **Quality:** an interpolated Kneser-Ney language model (`burmese_tokens/lm.py`, trigram, discount 0.75). Bits per character counts one end-of-sentence symbol per line.

## Related work

- Petrov et al., [Language Model Tokenizers Introduce Unfairness Between Languages](https://arxiv.org/abs/2305.15425) (NeurIPS 2023), measured premiums for many languages on FLORES-200 and found Burmese among the most expensive for GPT-style tokenizers.
- Ahia et al., [Do All Languages Cost the Same?](https://arxiv.org/abs/2305.13707) (EMNLP 2023), showed that non-Latin scripts can cost up to 5x more through commercial APIs.
- **Vocabulary extension for Burmese.** The SeaLLMs report ([arXiv 2312.00738](https://arxiv.org/abs/2312.00738), Table 1) brought Burmese from about 17x English for ChatGPT's tokenizer to about 1.9x by merging in tokens from another tokenizer. Yamaguchi, Villavicencio and Aletras ([Computational Linguistics 2026](https://aclanthology.org/2026.cl-1.9/)) add tokens to Llama models, including for Burmese, and show that light adaptation keeps quality. The repair here differs in what it adds: the characters a tokenizer is missing, then whole syllables, chosen by a Burmese rule rather than by another tokenizer.
- **Syllables and characters as boundaries.** WWHO ([arXiv 2603.25309](https://arxiv.org/abs/2603.25309)) splits Sinhala and Hindi into syllables before BPE, and Land and Arnett ([arXiv 2505.24689](https://arxiv.org/abs/2505.24689)) keep BPE merges from splitting characters. Neither covers Burmese. Burmese machine translation has used syllables as units for years (for example Thazin Myint Oo, Ye Kyaw Thu and Khin Mar Soe, [VarDial 2019](https://aclanthology.org/W19-1408/)), judged by BLEU rather than by token cost.
- **Byte encodings.** MYTE ([ACL 2024](https://aclanthology.org/2024.acl-long.804)) redesigns UTF-8 around morphemes and shortens Burmese more than any of its 99 languages, but it needs a model trained on the new encoding.
- **Judging tokenizers.** Goldman et al. ([Findings ACL 2024](https://aclanthology.org/2024.findings-acl.134)) find that better compression goes with better downstream results, while Schmidt et al. ([EMNLP 2024](https://aclanthology.org/2024.emnlp-main.40)) show that fewer tokens alone doesn't guarantee it, which is why the quality check above matters.
- Zhang et al. ([arXiv 2204.14268](https://arxiv.org/abs/2204.14268), AMTA 2022) varied a language's share of tokenizer training data much like finding 5, but measured translation quality and didn't include Burmese. MADLAD-400 ([arXiv 2309.04662](https://arxiv.org/abs/2309.04662), §2.5) and Chen et al. at WAT 2019 ([arXiv 1910.06848](https://arxiv.org/abs/1910.06848)) report Zawgyi mixed into web-crawled Myanmar text.

To our knowledge, three things here haven't been reported for Burmese before: the curve in finding 5, Zawgyi normalization measured as a token saving, and syllable-based tokenizer repair checked for quality.

## Limitations

- Only the two Mistral tokenizers are measured offline. GPT-4, Gemma or Qwen may differ; `--extra` covers some of them where downloads work.
- The quality check uses n-gram models trained on about 2,000 sentences. It is a fair comparison between tokenizations, but a weak stand-in for a neural model, and it says nothing about how an existing model adapts to new tokens.
- The trained tokenizers in finding 5 are small (vocabulary 4,000, about 4,000 training sentences), far from production scale. English stays fixed while Burmese shrinks, so total training text also shrinks a little as the Burmese share falls.
- Syllable splitting and Zawgyi conversion are rule-based. Conversion leaves a few broken syllables in NTREX; syllables that start with a combining mark or contain Shan digits are left out of the added tokens. NTREX also writes the letter wa (ဝ) as the digit zero (၀) 166 times, which changes Tekken's count by only 21 tokens.
- The premium measures cost, context and speed, not answer quality.

## Reproduce

```
pip install -r requirements.txt
python run.py      # writes results/ in about 20 seconds; add --robustness for the 16-setting check
pytest             # 9 tests
```

`burmese_token_cost.ipynb` walks through the same steps. To run it in Colab, uncomment its first cell.

Code layout, in `burmese_tokens/`: `data.py` loads the corpora and fixes Zawgyi, `tokenizers.py` loads the tokenizers, `measure.py` computes premiums, `syllables.py` splits Burmese into syllables, `anatomy.py` explains the premium, `experiment.py` trains small tokenizers, `extension.py` repairs existing tokenizers, `lm.py` is the quality check, and `plots.py` draws the figures.

## Data

- [NTREX-128](https://github.com/MicrosoftTranslator/NTREX) by Microsoft (Federmann, Kocmi and Xin, [SUMEval 2022](https://aclanthology.org/2022.sumeval-1.4/)), CC BY-SA 4.0. One pair (line 681) is French on both sides and is dropped.
- [TALPCo](https://github.com/matbahasa/TALPCo) (Nomoto et al.), CC BY 4.0.

Both are downloaded on first run into `data/`, which git ignores.
