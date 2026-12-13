# Why does “thank you” take 26 tokens in Burmese?

Before a language model reads a sentence, a **tokenizer** splits it into small pieces called **tokens**. Here’s how one tokenizer, Mistral 32k, splits the same message in two languages.

| English | Burmese |
|---|---|
| Thank you | ကျေးဇူးတင်ပါတယ် |
| 2 tokens | 26 tokens |

The Burmese phrase has just five syllables.

**ကျေး · ဇူး · တင် · ပါ · တယ်**

Mistral sometimes breaks even a single Burmese character into three pieces. I wanted to see what would happen if it could keep common syllables together.

## What changed?

I added 1,024 common syllables from Burmese news stories to two tokenizers. I also added 143 missing characters to Mistral 32k.

I tested the changes on a different set of **1,372 everyday sentences** and their English translations.

**Burmese tokens per 100 English tokens**

| Tokenizer | Before | After | Fewer Burmese tokens |
|---|---:|---:|---:|
| Mistral 32k | 602 | 173 | **71%** |
| Mistral Tekken | 254 | 161 | **37%** |

That matters when a service charges by the token or limits how much text you can send at once.

[See the results](results/README.md) · [Open the notebook](burmese_token_cost.ipynb)

## Why was the gap so large?

**Training examples mattered.** I kept the English sentences the same and trained small tokenizers with [less and less Burmese](results/share_sweep.csv). When I used equal numbers of Burmese and English sentences, Burmese actually took fewer tokens.

| Burmese share of training sentences | Burmese tokens per 100 English tokens |
|---|---:|
| Half | 89 |
| About 1 in 100 | 195 |
| About 1 in 1,000 | 287 |

**The text format mattered too.** The Burmese news stories used Zawgyi, an older way of storing Burmese text. I converted them to Unicode, the standard used today. Tekken then used **38% fewer tokens** for the same stories.

I also tested whether you can [spot signs of Zawgyi in a tokenizer’s vocabulary](tokenizer_archaeology/README.md).

## Try it yourself

Run these commands in the project folder. The first run downloads the data and saves the charts and tables in [results](results/).

```bash
python -m pip install -r requirements.txt
python run.py
python -m pytest tests
```

<details>
<summary>How I checked the results</summary>

- I compared the total number of tokens across matching Burmese and English sentences. [See the counts](results/premiums.csv).
- Of the 74 Myanmar characters in the news sample, Mistral 32k had a separate token for just 17. [See how the text was split](results/anatomy.csv).
- I checked that the original text could be put back together and that English still split the same way. [See the tests](tests/test_core.py).
- I trained small models to predict the next piece of text. With the added syllables, they predicted the text better in all 16 comparisons. Run `python run.py --robustness` to [repeat those checks](results/extension_robustness.csv).
- I also tried adding pieces that a tokenizer picked automatically. Those saved a few more tokens. Whole syllables gave the best prediction scores in 14 of 16 comparisons. [Compare the options](results/extension.csv).

The next step is to test how well a full language model answers questions with the new tokens.

[Token count chart](results/premiums.png) · [Training data chart](results/share_sweep.png) · [Prediction results](results/extension.png)

To run the extra comparisons with GPT-4, GPT-4o and Qwen 2.5, use `python run.py --extra`. These require additional downloads.

</details>

## Data and credits

- [NTREX-128](https://github.com/MicrosoftTranslator/NTREX) by Federmann, Kocmi and Xin. I used 1,996 news sentence pairs and skipped one pair that was in French on both sides. CC BY-SA 4.0.
- [TALPCo](https://github.com/matbahasa/TALPCo) by Nomoto and colleagues. I used 1,372 everyday sentence pairs for testing. CC BY 4.0.
- I used Google’s [myanmar-tools](https://github.com/google/myanmar-tools) to detect Zawgyi and [pyidaungsu](https://github.com/kaunghtetsan275/pyidaungsu) to convert it. The [syllable splitter](burmese_tokens/syllables.py) follows Ye Kyaw Thu’s sylbreak rules.

<details>
<summary>Related research</summary>

- [How token counts vary across languages](https://arxiv.org/abs/2305.15425) and [what that means for cost](https://arxiv.org/abs/2305.13707)
- [SeaLLMs](https://arxiv.org/abs/2312.00738) and [adding new tokens to language models](https://aclanthology.org/2026.cl-1.9/)
- [Burmese syllables in machine translation](https://aclanthology.org/W19-1408/), [syllables in Sinhala and Hindi](https://arxiv.org/abs/2603.25309) and [keeping characters together](https://arxiv.org/abs/2505.24689)
- [How training data affects tokenizers](https://arxiv.org/abs/2204.14268) and [how to evaluate them](https://aclanthology.org/2024.emnlp-main.40)
- [Zawgyi in web text](https://arxiv.org/abs/2309.04662), [Burmese translation data](https://arxiv.org/abs/1910.06848), [alternative ways to store text](https://aclanthology.org/2024.acl-long.804) and [measuring compression](https://aclanthology.org/2024.findings-acl.134)

</details>
