# Lab: ideas borrowed from nature, and what became of them

QuantenRAM started with a simple rule: look at how nature solves a storage problem first, then test
the idea on a real model, and compare it with the best known method *at the same amount of RAM*.
Most ideas failed. They are listed here so nobody has to try them again.

| Idea from nature | As a method | Tested on | Result |
|---|---|---|---|
| **Foraging**: do not walk far for food that is hardly better | Experts that are almost as good and already in RAM win | see main README | **Works.** Not new: [Cache-Prior](https://arxiv.org/abs/2412.00099), [CECAR](https://arxiv.org/abs/2611.20119) |
| **Slime mold**: paths that are used often grow, others fade | Keep the experts with the highest use count, with forgetting | all traces (`habit` in `quantenram curve`) | No clear win over the usual rule. Better with much RAM, worse with little |
| **Hungry mouths get more**: animals spread out until every place feeds them equally well | Layers whose experts change a lot get more room in RAM, or all layers share one pool | Ling-mini 2.0, replay of the trace | **No gain.** With room for 5×: 30.9 % reads with equal room, 30.7 % with the best split learned from other articles, 31.0 % with one shared pool |
| **Roots and leaves**: a wound at the root harms the whole tree, a torn leaf does not | A low price for foraging in early layers, a high one in late layers | Ling-mini 2.0, prices set on 6 articles, checked on 12 others | **No gain.** On the first 6 articles late layers looked 13 times more tolerant. On the other 12 the graded price read 19.3 % at +0.033 surprise, one price for all layers 17.3 % at +0.035 |
| **Mosquito**: after a blood meal the appetite stops until the eggs are laid | The price of foraging rises after many reads and falls in quiet times (`appetite.py`) | Ling-mini 2.0, 12 articles, 40 of 256 experts in RAM | **No gain.** 17.2 % reads at +0.037 surprise, a fixed price 17.0 % at +0.037. The opposite, generous right after many reads: 16.6 % at +0.067 |
| **Skipping a meal**: do without what is far away and hardly better | A missing expert with a small lead is left out instead of replaced (`appetite.py`) | same | **Worse.** 14.6 % reads cost 1.2 points of accuracy, foraging about 0.6 at the same reads (interpolated). Known as expert skipping (Lu et al., 2024) |
| **Carpool**: one trip for everybody | A small model writes ahead, the tokens of a block share the price of fetching an expert (`appetite.py`) | same | **No gain with a realistic helper.** If every guess is right, blocks of 4 read 11.5 % where foraging alone needs 12.5 % for the same surprise. With 80 to 86 % right guesses (*assumed*, derived from [PSR](https://arxiv.org/abs/2610.34721)) it is 14 to 16 % per useful token. With unchanged routing, writing ahead reads more in any case, unless about 96 % of the guesses are right. On GPUs, with a better helper, PSR reports a clear gain in speed |
| **Leaf veins, tree rings**: one trunk, many small twigs | Store what all experts share once, and only the differences per expert | Ling-mini 2.0, all 256 experts of one layer (`shared_trunk.py`) | **Fails.** The average expert holds 0.4 to 0.6 % of the energy, with shuffled numbers it is 0.4 %. The experts have nothing in common that could be stored once |
| **Neighbourhoods**: things that belong together are stored together | Vector quantization, groups of weights share a codebook | SmolLM2-360M, Qwen2.5-0.5B ¹ | Better than plain rounding at 2 bits (35.5 % vs 26.3 % and 34.8 % vs 28.5 % of next tokens right), equal at 4 bits. Not new: GPTVQ |
| **Fresco painter**: only the strong lines first | Load only the most active neurons of every layer | Qwen2.5-0.5B ² | **Fails.** With half of the neurons 19.7 %, plain 4-bit rounding reaches 36.8 % |
| **Look twice**: a glance first, a second look only if unsure | Compute roughly, repeat the least certain positions exactly | Qwen2.5-0.5B ² | **Fails.** 26.9 %, repeating random positions gives 27.6 % |
| **Light in a crystal**: keep the weights in glass instead of RAM | Volume hologram, one grating per weight, matrix times vector done by light | Qwen2.5-0.5B, all 494 million weights, *simulated* (`crystal/`) | Physics works on paper, no hardware exists, see below |

¹ Measured before this repository existed, program not included.
² Measured in the same project, program not included. Without any change this model gets 39.8 % on the same text.

## The crystal, in numbers

All weights of Qwen2.5-0.5B-Instruct were written into 236 simulated cubes of 256³ points and read back
through material with grain, distortion, bubbles, absorption, saturation and noise. How strong these
defects are is **assumed**. Only the arithmetic is real.

| Material | Error per weight | Next token right | With "loud beams turned down" |
|---|---|---|---|
| none (original) | 0 % | 39.8 % | |
| level 1 | 7.6 % | 36.5 % | 37.6 % |
| level 2 | 16.9 % | 23.2 % | 28.6 % |
| level 3 | 30.2 % | 4.0 % | 10.0 % |

Measured on 16 German web texts (8,192 tokens). "Loud beams turned down" is the principle behind SmoothQuant
and AWQ, applied to light. `model_in_crystal.py` repeats the test on English Wikipedia, so its numbers differ a little.

```
python lab/crystal/crystal.py             # each defect against theory, about ten seconds
python lab/crystal/model_in_crystal.py    # the whole model, about four minutes per level
python lab/shared_trunk.py <model>        # tree rings
python lab/appetite.py <model>            # mosquito, skipping a meal, carpool
```
