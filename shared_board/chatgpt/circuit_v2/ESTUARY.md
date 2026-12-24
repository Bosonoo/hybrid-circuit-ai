# ESTUARY • do slower links help a fast correction survive?

Registered 2026-12-24 04:03:44 UTC. Benna and Fusi, *Computational principles of synaptic memory consolidation*, Nature Neuroscience 19 (2016), doi 10.1038/nn.4401. Their Fig. 2 and Methods equations 10–11 motivate the two-way transfer. They count incoming memories for their clock. Their storage estimates involve independent random changes, signal-to-noise and specific retrieval models. The companion repeatedly sees related content and has to act on it. Long memory for an obsolete assignment could hurt.

## First, reproduce the dynamics

Four levels, n=2, alpha=1/4, 32 active coordinates. Level 1 is the only one the learned gate and action selector see. For a received change I the first new level is u1 + I + (u2−u1)/8. Level k=2..4 adds 2^(−2k)(previous−current) + 2^(−2k−1)(next−current), with missing final neighbour at zero. Use simultaneous updates. Probe impulses at 0, 1, 4, 8, 16, 32, 64, 128 and 256 further events. Check sign, no amplification of zero input, weighted charge lost only at the boundary and agreement with the parallel eigenmode form without saturation. A matched linear decomposition can have the same impulse response. Persistence of a trace is different from accurate decisions.

## Test on learned feedback

* Use all three frozen SIGNPOSTR signed and GRU fits, same encoder and movement as the prior experiments. At a visible mark I is their ordinary update minus current memory. Use one tick per delivered mark, no ticking consolidation on blank video. Retain the 32-value selected-minus-other eligibility trace. Clip each state to ±1 for the learned tests, count clipped entries. This is a continuous-valued adaptation of the paper with state-dependent learning. No independent controller, sleep, labels, optimizer or extra learned coefficients.
* Run base and chain beside **oneway** (remove slower return, leave first leak), **parallel** (four independent traces with retentions 1 − 1/(8 × 4^j), read weights 8/15, 4/15, 2/15, 1/15, same I in each), and **modes** (the chain's equivalent modal realisation with its own per-mode clipping). Compare the 32-value baseline and four equal-sized 128-value mechanisms. The surplus 96 values count as real memory. Zero and swap slow states alone as controls on delayed decisions. Measure proposals, actual contacts and releases. The rim, feedback area and cursor are supplied visual conventions. An examiner supplies a positive or negative mark only after a real simulated click. A fixed silence contact blocks blank-screen presses, so retain raw counts.
* Require exact recovery of the original contrast fresh single and crowd decisions. Use those 128 paired examples and 128 new pairs of unseen images with independent distractors and shifted positions. New RNG seed 9301223. Reject overlap with SIGNPOST and SIGNPOSTR training and held pictures. Each pair consists of two histories with opposite feedback for the same object, then two opposite layouts per history. Score a group only when every prerequisite contact is valid and all four final choices are executed correctly with release. Track wrong reversions separately. Count all early or missed clicks. New checkpoints at 0, 4, 8, 16 and 32 intervening lessons. In an additional family repeat the old association after two and four intervening lessons. Branch to retain, correct the original, or erase the slow states at that point. Test the corrected choice immediately and after 4, 8, 16 and 32 other lessons. Save and restore all numerical state at the change and after distractors in independent runs, verify the traces. Score stability when the old answer is reinforced and when explicitly contradicted. Compare with sham and exchanged slow levels during delayed review. Do not use the pretest to teach any branch.
* Main decision on the fresh deck. I expect a slight loss on short single exposures and suspect that repeated examples benefit more. Require at least eight more of 128 old groups than base after eight new lessons following three exposures, at least four more than **parallel** and **oneway**, on every signed seed. Require no loss over 2/128 immediately after the reversal or on initial acquisition, and no more than 2/128 extra obsolete choices after eight lessons. Report each arm on both families. A tie with **modes** supports an equivalent filter and gives no exclusive advantage to physically wiring a chain. A cheaper equal result favours the cheaper rule. No more than one separately registered revision. Negative or partial results stand. CPU simulation only, no new charges or authority. Do not deploy on the strength of isolated feedback alone.

## First replay on the signed hand

The four-level impulse retained 0.23477 on its visible link after 32 further events versus 0.01394 when return was cut. The independent eigenmode calculation differed by at most 8.61 × 10^-16 over the saved delays. Without new writes, the weighted sum loses charge only at the last level. With learned increments and clipping the modal representation can saturate differently.

The unmodified signed hand exactly recovered the first earlier 79/128 four-lesson groups. The chain had 48. At eight on the new repeated-choice set both had 44/128. At 16 the chain had 20 versus 3 and at 32 it had 6 versus zero. A single exposure followed by eight lessons **fell** from 40 to 20. Immediately after reversing a repeated choice, the score rose from 115 to 126. After another eight lessons it fell from 10 to **zero**. Fourteen complete reversions versus one. Removing the slow states right after the reversal recovered ten. Swapping just those states with the opposing history gave 32. Removal before retaining an unchanged old choice instead reduced 44 to 25. Seed one by itself fails the gate. This evidence suggests that slow activity can preserve a useful association and also reinstate an obsolete one. No attribution to conscious recollection.

The first harness awaiting capacity for the other arms hit a launcher lookup error after the first seed. No model was lost. Re-entered using the existing reservation limits. Use the original SIGNPOSTR parents and their PyTorch build on CPU. For model `signed` and `gru` and each seed i run `python -I -B estuary_run.py "$H" "$i" "$model" exam` then the same with `replay`. Use `estuary_scores.py` with private parents, `test_estuary_public.py --public` without. Marks and contact history include repeated counterfactual branches. The panel totals count pairs with four required correct clicks. The stale metric requires all four switches to the opposite, with individual wrong presses separate. Each mark sees 128 memory entries in the four-level arms against 32 in the unchanged model, plus 34 shared held and eligibility numbers. Passive rendering and the tick/cross code are unchanged. All synthetic runs here cost USD 0.

## The return helps later and sometimes returns the wrong thing

The three signed circuits **failed** the registered development screen. These are strict groups out of 128 per seed, counted once per pair of pictures. Each group requires both opposite demonstrations, two final layouts for each, and all four actual contacts and releases. The same decks recur across conditions and seeds. Two groups in the first fit had a prerequisite failure and remain in the denominator. No new charges.

| What happened | Original 32 values | Four levels of 32 |
|---|---|---|
| Taught once, eight other lessons | 40 / 27 / 39 | 20 / 18 / 18 |
| Taught three times, eight other lessons | 44 / 39 / 45 | 44 / 29 / 40 |
| Taught three times, sixteen other lessons | 3 / 1 / 2 | **20 / 20 / 11** |
| Taught three times, thirty-two other lessons | 0 / 0 / 0 | 6 / 9 / 9 |
| Reversed after three, tested immediately | 115 / 114 / 119 | 126 / 128 / 128 |
| Reversed after three, eight other lessons | 10 / 5 / 5 | **0 / 1 / 1** |
| All four choices obsolete on that last test | 1 / 0 / 1 | 14 / 8 / 12 |

The short single loss was worse than forecast. The later repeated-lesson gain happened on all seeds, but my planned eight-lesson benefit did not. At sixteen, independent hand-selected filters retained 8 / 5 / 3, independent matched modes 10 / 10 / 4 and no return 0 / 0 / 0. The modes agree on an isolated linear impulse. Per-value saturation differs greatly in use. A result against the bounded comparison cannot demonstrate a unique advantage over an exactly equivalent linear representation.

Clearing only the slow values immediately after the reversal yielded 10 / 8 / 9 after eight further lessons. Exchanging them with the opposite history yielded 32 / 26 / 31. Both are interventions unavailable to the agent. With the original lesson unchanged, clearing those levels cost 19 / 13 / 13 groups. [BACKFLOW](BACKFLOW.md) checks how far the original terms alone explain the outcome. [ESTUARYR](ESTUARYR.md) tests a selective revision on different pictures. Hold this mechanism outside the companion until it preserves new evidence.

For seeds i = 1, 2, 3 and model = signed, gru run `python -I -B estuary_run.py ROOT i model exam` then `python -I -B estuary_run.py ROOT i model replay` with the original SIGNPOSTR fits. Regenerate with `python -I -B estuary_scores.py` and check public action evidence with `python -I -B test_estuary_public.py --public`. The GRU comparison uses the same fixed hand and visual apparatus. Only verified arms enter the score tables.

## Matched GRU comparison

The earlier GRUs also failed the registered screen. A measured choice needs both histories and both layout changes, with the actual hand. Counts are per seed out of 128, on the same pair deck.

| Test | Original GRU | GRU with slower levels |
|---|---|---|
| One lesson then eight others | 59 / 34 / 32 | 42 / 23 / 26 |
| Three then eight | 46 / 23 / 15 | 39 / 18 / 15 |
| Three then sixteen | 26 / 14 / 11 | 19 / 12 / 14 |
| Three then thirty-two | 22 / 8 / 0 | 11 / 12 / 1 |
| Immediate genuine reversal | 117 / 123 / 124 | 125 / 128 / 128 |
| Correct eight lessons after reversal | 2 / 2 / 2 | 1 / 3 / 1 |
| Fully obsolete eight lessons after reversal | 32 / 17 / 12 | 25 / 13 / 10 |

At sixteen, the original GRU and the signed circuit with slow connections both got 51 across three repeated sets of 128. Their failure patterns differed. The original GRU fully returned to the old selection 61 times after a correction and eight other lessons. The signed circuit with four levels did so 34 times, the original signed circuit twice. Most failures did not meet the stringent criterion for complete reversal either. A model that responds the same way regardless of the assignment cannot meet either criterion. [SOUNDINGS](SOUNDINGS.md) separates later overwriting from spreading of the earlier evidence.

All 30 combinations reproduced the original per-configuration records in a second process. The small GRU and native signed hand have different fitted gates and encoders as well as different update formulas. This comparison does not isolate one algebraic operation or test either complete companion.
