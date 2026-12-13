# Why does “thank you” take 26 tokens in Burmese?

A tokenizer splits text into small pieces called tokens. Mistral 32k splits **Thank you** into 2 tokens and **ကျေးဇူးတင်ပါတယ်** into 26.

I wanted to know how often that gap shows up and how much I could shrink it.

## What changed when I added Burmese syllables?

I picked 1,024 common syllables from Burmese news sentences. Then I tested them on [1,372 everyday sentences](https://github.com/matbahasa/TALPCo) paired with their English translations.

For every **100 English tokens**, here’s how many tokens the same text took in Burmese.

| Tokenizer | Before | After | Fewer Burmese tokens |
|---|---:|---:|---:|
| Mistral 32k | 602 | 173 | **71%** |
| Mistral Tekken | 254 | 161 | **37%** |

For Mistral 32k, I also added 143 missing characters. Both tokenizers could put every test sentence back together exactly. English token counts stayed the same.

[Sentence totals](premiums.csv) · [Changes tested](extension.csv) · [How much Burmese was in the training text](share_sweep.csv)

## Can a tokenizer tell us how often it saw the same text?

I trained tokenizers in 14 languages. In each test, I used every sentence the same number of times, from one to six. A method I built using the tokenizer’s scores got that number right in **167 of 168 tests**.

Then I tried a different setup with 1,800 Burmese sentences.

| How I prepared the text | Sentences used | Estimate |
|---|---:|---:|
| Two copies of every sentence | 3,600 | Twice |
| Four copies of every sentence | 7,200 | Four times |
| Four copies, then keep half at random | 3,600 | Once |

The first and last tests used **3,600 sentences each**. In the first, every sentence appeared twice. In one random sample, 461 appeared once, 114 appeared four times, and 109 were missing entirely. The estimate dropped from four to one just by changing which sentences reached the tokenizer.

[Project code and setup](../README.md)
