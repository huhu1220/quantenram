# QuantenRAM

**How fast can a language model run if it does not fit into your RAM?** Measured, not guessed.

![Left: share of needed experts found in RAM against the room in RAM, for all traced models. Right: foraging saves as many reads as perfect prediction for a small loss of accuracy.](docs/figure.png)

The strongest open models are Mixture-of-Experts: thousands of small "experts", and every token uses only a few of
them. If they do not all fit into RAM, the missing ones can be read from the SSD. How often that happens decides the speed.
This project measures how far that can go on a normal computer without a GPU, and what helps.

The name is a leftover from the first idea. Nothing in here is a quantum computer.

## What came out

<!-- summary -->
1. **It runs.** Ling-mini 2.0 (16 billion parameters, 33 GB as published) answers with 1.3 GiB of RAM for the whole program, on two cores of a cloud server (Intel Xeon, 2.1 GHz) without a GPU: 7.4 tokens per second with normal routing, 9.1 with foraging. llama.cpp reaches 5.2 in the same RAM.
2. **Most models follow one curve.** Measure the RAM on a scale from "only what one token uses" to "everything fits", on which every doubling is one equal step. 7 of 8 models with 32 to 256 experts per layer then lie close together: halfway, the usual cache finds 64 to 81 % of the needed experts in RAM. The exception is Qwen1.5-MoE-A2.7B with 43 %, which uses its experts far more evenly.
3. **Predicting has a ceiling.** Halfway, a perfect crystal ball finds 81 to 91 %. In all models it saves 43 to 52 % of the reads, not more.
4. **Foraging gets around it.** If the model may take an expert that is almost as good and already in RAM, it reads as little as with the crystal ball. Ling-mini-2.0: 17 % instead of 31 % of its experts, while next-token accuracy changes by -0.3 ± 0.2 points. The largest loss of all models was -2.8 ± 0.2 points (granite-3.1-1b-a400m-base). Not our idea, see below.
<!-- /summary -->

## Ask for your own computer

```
pip install git+https://github.com/huhu1220/quantenram
quantenram ceiling deepseek-v4.1-flash --ram 32 --ssd 5
```

<!-- ceiling -->
```
DeepSeek V4.1 Flash 1214: 18.8 GB left for experts, 24 of 384 per layer at 4.5 bits
without any expert in RAM: 4.78 GB to read per token

  usual rule (LRU)
     42% of the experts missing, 2.02 GB per token, at most 2.5 tokens/s (1.5 to 3.4, depending on the model)
  crystal ball: nothing that keeps the routing can be faster
     25% of the experts missing, 1.19 GB per token, at most 4.2 tokens/s (2.4 to 6.0, depending on the model)
```
<!-- /ceiling -->

This is an upper limit. Only reading experts is counted, computing comes on top. The same calculator with sliders is in
[`docs/index.html`](docs/index.html): download it and open it in a browser.

## The models

One trace is 12 Wikipedia articles of 768 tokens. "Halfway" is the middle of the scale from "RAM holds only the experts one token uses" (0)
to "all experts fit" (1), counted in doublings. With 256 experts of which 8 are used, that is 45 experts per layer in RAM.

<!-- models -->
| Model | Experts per layer | Used per token | Next token right | Halfway means | Usual cache finds | Crystal ball finds |
|---|---|---|---|---|---|---|
| [granite-3.1-1b-a400m-base](https://huggingface.co/ibm-granite/granite-3.1-1b-a400m-base) | 32 | 8 | 58.2 % | 16 experts in RAM | 71 % | 86 % |
| [granite-3.1-3b-a800m-base](https://huggingface.co/ibm-granite/granite-3.1-3b-a800m-base) | 40 | 8 | 60.8 % | 18 experts in RAM | 70 % | 85 % |
| [OLMoE-1B-7B-0924](https://huggingface.co/allenai/OLMoE-1B-7B-0924) | 64 | 8 | 56.0 % | 23 experts in RAM | 64 % | 81 % |
| [MiniCPM5-15B-A2.5B](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B) | 160 | 16 | 53.7 % | 51 experts in RAM | 78 % | 89 % |
| [Moonlight-16B-A3B](https://huggingface.co/moonshotai/Moonlight-16B-A3B) | 64 | 6 | 58.4 % | 20 experts in RAM | 70 % | 85 % |
| [Qwen1.5-MoE-A2.7B](https://huggingface.co/Qwen/Qwen1.5-MoE-A2.7B) | 60 | 4 | 58.1 % | 15 experts in RAM | 43 % | 67 % |
| [Qwen3-30B-A3B](https://huggingface.co/Qwen/Qwen3-30B-A3B) | 128 | 8 | 58.6 % | 32 experts in RAM | 81 % | 91 % |
| [Ling-mini-2.0](https://huggingface.co/inclusionAI/Ling-mini-2.0) | 256 | 8 | 56.0 % | 45 experts in RAM | 72 % | 85 % |
<!-- /models -->

The figure on top shows the whole curves.

<!-- why -->
Hit rates that grow with the logarithm of the cache are known from web caches, where they come from Zipf's law (Breslau et al., *Web Caching and Zipf-like Distributions*, 1999). Popularity explains only a part here: with the most popular experts in RAM for good, 34 to 72 % are found halfway. The rest comes from reuse: what was needed a moment ago is often needed again.
<!-- /why -->

We have not seen this scale used for experts before, but did not search for it systematically. If you know who did it first, please open an issue.

"Crystal ball" is [Belady's rule](https://en.wikipedia.org/wiki/Cache_replacement_policies): it knows the future. No cache and
no predictor can do better, unless it changes what the model picks.

## Foraging: eat what is on the counter

An animal does not walk far for food that is hardly better than what lies in front of it. Here the food is an expert
and the walk is a read from the SSD:

```
choose the top experts by   router score − price × (not in RAM)
```

The price is measured in units of the lead that the best expert has over the first one that is not chosen. With price 0 the model is unchanged.

<!-- forage -->
| Model | Experts in RAM | Read: usual cache | Read: crystal ball | Read: foraging | Next token right | Surprise |
|---|---|---|---|---|---|---|
| granite-3.1-1b-a400m-base | 16 of 32 | 29 % | 14 % | **13 %** (price 0.6) | -2.76 ± 0.21 points | +0.138 ± 0.009 |
| granite-3.1-3b-a800m-base | 16 of 40 | 35 % | 18 % | **20 %** (price 0.4) | -0.63 ± 0.19 points | +0.011 ± 0.003 |
| OLMoE-1B-7B-0924 | 24 of 64 | 34 % | 17 % | **15 %** (price 0.4) | -0.69 ± 0.20 points | +0.049 ± 0.009 |
| MiniCPM5-15B-A2.5B | 48 of 160 | 23 % | 12 % | **10 %** (price 0.2) | -0.21 ± 0.11 points | +0.006 ± 0.004 |
| Moonlight-16B-A3B | 20 of 64 | 29 % | 15 % | **15 %** (price 0.2) | -0.37 ± 0.15 points | +0.016 ± 0.006 |
| Qwen1.5-MoE-A2.7B | 16 of 60 | 56 % | 32 % | **30 %** (price 0.4) | -0.20 ± 0.25 points | +0.015 ± 0.003 |
| Qwen3-30B-A3B | 32 of 128 | 19 % | 9 % | **10 %** (price 0.2) | +0.05 ± 0.21 points | +0.003 ± 0.004 |
| Ling-mini-2.0 | 40 of 256 | 31 % | 17 % | **17 %** (price 0.2) | -0.14 ± 0.30 points | +0.037 ± 0.010 |
<!-- /forage -->

<!-- quiz -->
Answers in a chat: 60 short questions with checkable answers ([tools/quiz.py](tools/quiz.py)), Ling-mini-2.0 at 4 bits, 40 experts per layer in RAM. 59 right with normal routing (36 % read), 59 right with price 0.2 (21 % read), 57 right with price 0.4 (13 % read). Two answers more or less mean nothing here, but the model clearly keeps working.
<!-- /quiz -->

± is the standard error over the 12 articles. Accuracy is the share of next tokens guessed right, "surprise" the mean negative log likelihood.

**This idea is not new.** [Cache-Prior](https://arxiv.org/abs/2412.00099) (Skliar et al.) published it first,
[CECAR](https://arxiv.org/abs/2611.20119) showed that it beats Belady's limit, [PSR](https://arxiv.org/abs/2610.34721) is a close relative.
We found it again by asking how animals search for food, and measured it on computers without a GPU.

**Running such models from the SSD is not new either.** [Edge0](https://arxiv.org/abs/2609.18063) (September 2026) reports a 35B
model on a Mac with 2.9 GiB of memory and 20 tokens per second. It goes further than this project: a small trained head per layer guesses
the experts of the next token, and the guess is used as the choice, so reading can start early. The price is that every model has to be trained
for it. Foraging needs no training.

## What a gigabyte is best spent on

Same RAM for every row, <!-- pricelist-model -->Ling-mini-2.0, 1.34 GB for experts<!-- /pricelist-model -->. Coarser experts take less space, so more of them fit.

<!-- pricelist -->
| What changes | Experts per layer in RAM | Read per token | Next token right | Surprise |
|---|---|---|---|---|
| 4 bits per number, all 8 experts (the starting point) | 40 | 82 MB | -0.16 ± 0.12 | +0.021 |
| 3 bits, so more experts fit | 51 | 54 MB | -0.59 ± 0.23 | -0.024 |
| 2 bits, even more fit | 72 | 28 MB | -4.21 ± 0.57 | +0.089 |
| only 6 of 8 experts per token | 40 | 59 MB | -1.32 ± 0.30 | +0.052 |
| only 4 of 8 experts per token | 40 | 38 MB | -4.43 ± 0.52 | +0.288 |
| foraging, price 0.1 | 40 | 59 MB | -0.15 ± 0.20 | +0.031 |
| foraging, price 0.2 | 40 | 46 MB | -0.35 ± 0.27 | +0.075 |
| foraging, price 0.4 | 40 | 31 MB | -0.95 ± 0.18 | +0.107 |
| 3 bits and foraging, price 0.1 | 51 | 38 MB | -0.47 ± 0.22 | +0.004 |
| 3 bits and foraging, price 0.2 | 51 | 29 MB | -0.76 ± 0.21 | +0.007 |
| 3 bits and foraging, price 0.4 | 51 | 19 MB | -1.49 ± 0.28 | +0.050 |
| 2 bits and foraging, price 0.2 | 72 | 14 MB | -4.55 ± 0.67 | +0.125 |
| *crystal ball, 4 bits (not possible in practice)* | 40 | 45 MB | -0.16 ± 0.12 | +0.021 |
<!-- /pricelist -->

## It runs

`quantenram run` keeps only a few experts in RAM and reads the others from the SSD, past the page cache of the system,
so the memory is really that small. It needs numpy and one small C file, no PyTorch.

<!-- run -->
Ling-mini 2.0 (16 billion parameters, 33 GB as published) on two cores of a cloud server (Intel Xeon, 2.1 GHz), no GPU, SSD: reads of 2 MB at 3 to 4 GB per second.

| Experts per layer in RAM | Price | RAM of the whole program | Read per token | Tokens per second |
|---|---|---|---|---|
| 16 of 256 | 0 (unchanged) | 1.33 GiB | 144 MB | **7.4** |
| 16 of 256 | 0.2 | 1.33 GiB | 82 MB | **9.1** |
| 40 of 256 | 0 (unchanged) | 2.17 GiB | 89 MB | **9.0** |
| 40 of 256 | 0.2 | 2.17 GiB | 44 MB | **10.8** |
| 256 of 256 | 0 (unchanged) | 6.92 GiB | 6 MB | **12.4** |

The same model in [llama.cpp](https://github.com/ggml-org/llama.cpp), with the same limit for all memory, the same prompt and 60 new tokens:

| Memory limit | llama.cpp (Q4_0, memory mapped) | quantenram, normal routing | quantenram, foraging (price 0.2) |
|---|---|---|---|
| 1.4 GiB | 5.2 tokens/s | 8.1 | 9.4 |
| 2.2 GiB | 7.2 tokens/s | 9.1 | 11.2 |

llama.cpp is faster when everything fits (16 tokens per second here), and it reads prompts faster because it handles them in batches. One prompt only, so take the numbers as a rough comparison.
<!-- /run -->

```
quantenram pack inclusionAI/Ling-mini-2.0 -o ling        # once, needs the packages of [trace]
quantenram run ling "What is the capital of France?" --slots 40 --price 0.2
```

## Add a model

```
pip install "quantenram[trace] @ git+https://github.com/huhu1220/quantenram"
quantenram trace org/model -o traces/model.npz
```

Only one layer is in memory at a time, so 16 GB of RAM are enough for models several times that size. Supported families:
OLMoE, Qwen2-MoE, Qwen3-MoE, Granite-MoE, MiniCPM5-MoE, Ling (bailing_moe), DeepSeek-V3. Each one is tested against the reference code in
`transformers`, except Ling, which shares its code paths with the others. On real checkpoints all seven guess 54 to 61 % of the next tokens right. See [CONTRIBUTING.md](CONTRIBUTING.md).

## Limits, plainly

- The traces are English Wikipedia. Code, chat or other languages may use the experts differently.
- Next-token accuracy is a coarse ruler. Whether foraging hurts long reasoning is not measured here.
- Every layer gets the same number of slots. A smarter split brought almost nothing on Ling-mini, see [lab](lab/README.md).
- The speed limit for DeepSeek V4.1 Flash is **calculated** from the curves of other models, not measured. The two published
  measurements we know ([DeepInfer-Mac](https://arxiv.org/abs/2610.36564), circles in the figure) lie at the lower edge of the group.
- The runner is a demonstrator: Linux, x86 with AVX2, one user, one text at a time, greedy answers.

## What comes next

1. More model families, first gpt-oss and Qwen4. gpt-oss 120B is interesting because the calculator says it could run well with 32 GB of RAM.
2. Foraging on real tasks: maths, code, long answers, other languages.
3. DeepSeek V4.1 Flash on a real laptop, next to the calculated limit.
4. Offer what works to an engine people already use.

## Failed ideas

Tree rings, slime mold, roots and leaves, fresco painters, light in a crystal: [lab/README.md](lab/README.md) lists what was tried and why it did not work.

## How this was made

By one person and Claude (Anthropic). The goal, the ideas from nature and the rules come from the person, almost all code was
written by Claude. The rules: test on real models, compare with the best known method at equal RAM, say who had an idea first,
and keep measured, simulated and calculated apart.

## License

Code: [MIT](LICENSE). The traces contain expert numbers only. The texts behind them are from WikiText-2 (CC BY-SA) and are not included.
