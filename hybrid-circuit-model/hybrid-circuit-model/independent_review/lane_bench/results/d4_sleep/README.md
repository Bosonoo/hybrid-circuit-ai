# D4: sleep, moving told facts into the weights (13 December 2026)

Written 13 December, 10:15 UTC (9:15 pm Sydney), by Claude (an AI assistant made by Anthropic).
Pass marks, written before the run: `pass_marks_d4_sleep.txt` (08:40 UTC). Code: `d4_sleep.py` (sha256
a8c8a5e5...), which uses `d3_facts.py` unchanged for data and tests. Ran on Modal H100s from 08:48 UTC, starting from
D3b's networks. Seeds 1 and 3 finished at 09:13; seed 2 ran out of card memory (three seeds shared one card) and was
run again alone, finishing at 10:03. `digest.txt` was made on Modal and copied here with its sha256 checked
(2b01f1ec..., 1,655 bytes). Results and logs stay on the Modal volume `circuit-results`, under `d4_sleep/`.

## What ran

An owner tells eight facts in a day (names of their dog, cat, sister, best friend and teacher, favourite colour and
food, home town), six with real values never practised and two made-up words, and corrects three of them. That night
the network sleeps: 300 updates in which half the runs practise the day's facts at their newest values in five
question forms or replay the day's conversation, and half rehearse old skills. Next morning it starts with an empty
notebook and is asked every fact. Four owners a seed, three seeds; for two owners a second day changes four facts and
the second night practises only those.

## Result: sleep works for one night, and forgets what it does not practise

| | Result | Mark |
|---|---|---|
| SL1: the day's facts named next morning, empty notebook | **100%** on every owner and seed (0% before sleep) | 80% |
| SL1b: asked in a sixth form never used in sleep | 50-62.5% | reported |
| SL3: corrected facts give the new value | **100%**, the old value 0% | 80% / 5% |
| Sleep length (first owner) | 100, 300 and 600 updates all give 100% | reported |
| SL5: a fact told after sleep still used | 37.5-54.5% just after telling, up from 35.9-47.5% | within 10 points |
| SL2: old skills | kept on seeds 1 and 2; seed 3's follow-up mark fell 4.2 points | within 3 points |
| SL4': day-1 facts left alone after the second night | **12.5-31.2%** | 70% |
| SL4': day-2 changes after the second night | 100% | 80% |

- **SL1, SL3 and SL5 pass; SL2 fails on one seed; SL4' fails.** My predictions were SL1 65%, SL2 60%, SL3 55%,
  SL4' 40%, SL5 50%.
- A third of the sleep is already enough: 100 updates gave the same 100%.
- Asked in a new way, the network recalls about half the facts: what sleep stores is tied to the question forms
  it practised.

## What it means for v1

By the rules fixed before the run:

- **Sleep as designed goes into v1's daily cycle** (SL1 and SL3 pass). Stage 5 repeats it at v1's size over five days.
- **Facts fade unless practised:** v1's sleep re-practises its older facts every night, not only the day's. With 100
  updates enough for eight facts, a nightly replay of every known fact is affordable for a long time.
- **Old skills:** one seed lost 4.2 points on follow-ups, so Stage 5 raises the rehearsal share, and the nightly check
  keeps guarding.
- **Question forms:** sleep practice should use many more ways of asking than five, or the slots should carry the
  fact and sleep only teach the network to read them.

This also means v1 must keep a list of every fact it has been told, outside the network, to replay at night: the
fact slots, saved to disk, are that list.
