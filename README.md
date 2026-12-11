# Burmese token premium: how much more does Burmese cost an LLM than English?

LLMs bill and fill their context window by tokens. This project measures how many more tokens Burmese needs than English for the **same 1,997 news sentences** (NTREX-128 parallel test set), across byte counts and two real tokenizers.

![Burmese token premium](token_premium.png)

| Unit | Burmese vs English (Unicode) | Burmese vs English (Zawgyi, as shipped) |
|---|---|---|
| Characters | 1.27x | 1.26x |
| UTF-8 bytes | 3.53x | 3.50x |
| Mistral v1 tokenizer (32k vocab) | 7.94x | 9.07x |
| Mistral Tekken tokenizer (131k vocab) | 3.22x | 5.17x |

## Findings

1. **Tokenizer choice dominates cost.** A 32k-vocabulary tokenizer needs about 7.9x the tokens of English for Burmese; a 131k-vocabulary tokenizer needs about 3.2x. At equal per-token prices, that makes Burmese requests less than half the price on the bigger vocabulary.
2. **The public Burmese reference is in Zawgyi, not Unicode.** Google's Zawgyi detector flags 1,996 of 1,997 Burmese lines in NTREX-128. Left unconverted, the same text costs about 60% more tokens on Tekken, and any quality score computed on it compares a model's Unicode output with non-standard text.
3. **Byte-level models start from about 3.5x**, because each Myanmar character is 3 bytes in UTF-8.

## Run it

Open `burmese_token_cost.ipynb` in Jupyter or Google Colab and run all cells. It downloads NTREX-128 from GitHub and needs no API keys.

```
pip install -r requirements.txt
```

## Next steps

- Add GPT-4o (tiktoken), Qwen, Gemma, SEA-LION and SeaLLM tokenizers.
- Measure **cost per correct answer** on a small Burmese QA or translation task, not just cost per request.
- Feed per-language premiums into a router that picks the cheapest good-enough model per request.

## Data and credits

NTREX-128 by Microsoft Translator (Federmann et al., 2022), licensed CC BY-SA 4.0. Zawgyi detection with Google's `myanmartools`; conversion with `pyidaungsu`. Tokenizers from Mistral AI's open `mistral-common` package. Related work: Petrov et al., "Language Model Tokenizers Introduce Unfairness Between Languages" (NeurIPS 2023).
