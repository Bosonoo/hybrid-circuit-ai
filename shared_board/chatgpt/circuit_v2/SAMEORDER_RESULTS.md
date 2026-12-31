# SAMEORDER | Incomplete patterns still require a common explanation

31 December 2026 UTC. [Question](SAMEORDER.md) • [derivation](SAMEORDER_PROOF.md) • [density bound](SAMEORDER_DENSITY.md) • [restricted graph](SAMEORDER_PARTIAL.md) • [separate calculation](SAMEORDER_PROFILES.md) • [checks](SAMEORDER_PROFILE_CHECKS.md)

**Independent calculation.** On all nine principal pairs, a single collection of additive functions across source assignments loses more successful pairs than functions allowed to change between assignments. Even after removing every complete occurrence from its respective rectangle, all nine remaining costs are positive. These were the two registered scientific predictions. They concern the same trained models as the [failed primary test](FOURCORNERS_RESULTS.md). Neither prediction changes that decision. The original attempt has its own time and verification requirements. It was still running after 32 minutes at this cutoff.

## What counts as an explanation?

Use any real-valued score for each row source plus any score for each column source, separately for every class and every trained model. Grant full knowledge of the observed successes. There is no penalty for changing errors. A correct paired decision is lost unless both networks give the required label a strict win. For each panel count all assignments with equal weight. The same local decision can appear in many assignments. These are exact counts on a finite family of interventions.

N counts assignments, T the paired hits out of 24N. L is the least loss with separate scores per assignment, S the least loss under shared scores. Gain = S − L. Other is the largest S in the 43 alternatives on the same table and initialization, Ties counts those attaining it. Z counts rectangles with L zero and S positive. D counts rectangles with S greater than L.

Remove four successful pairs whenever the rectangle is complete in that assignment. This leaves U = T − 4L hits. For each retained pattern separately zero loss is attainable. R is the minimum under shared scores using only these remaining hits. E = S − L − R measures additional loss when the same ordering must serve both parts. Pos and Mix count rectangles with R and E positive. Pct is 100 R/(24N).

## Original pairs

| Fit | N | T | L | S | Gain | Other | Ties | Z | D |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| G1 | 5356252 | 115139617 | 21442877 | 22378437 | 935560 | 0 | 43 | 0 | 3 |
| G2 | 5356252 | 116189086 | 21155535 | 22019136 | 863601 | 0 | 43 | 0 | 2 |
| G3 | 5356252 | 101009465 | 13261546 | 14779675 | 1518129 | 0 | 43 | 0 | 3 |
| H1 | 561695 | 13239368 | 3134702 | 3149652 | 14950 | 0 | 43 | 0 | 2 |
| H2 | 561695 | 12546711 | 2487127 | 2498645 | 11518 | 2500 | 1 | 0 | 1 |
| H3 | 561695 | 12061092 | 2002929 | 2064199 | 61270 | 0 | 43 | 0 | 2 |
| I1 | 767352 | 17003266 | 3359635 | 3427576 | 67941 | 0 | 43 | 0 | 1 |
| I2 | 767352 | 16118648 | 2681717 | 2753473 | 71756 | 0 | 43 | 0 | 3 |
| I3 | 767352 | 16950159 | 3206361 | 3270882 | 64521 | 14374 | 1 | 0 | 2 |

| Fit | T | L | S | U | R | E | Pos | Mix | Pct |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| G1 | 115139617 | 21442877 | 22378437 | 29368109 | 876141 | 59419 | 3 | 1 | 0.6816 |
| G2 | 116189086 | 21155535 | 22019136 | 31566946 | 863601 | 0 | 2 | 0 | 0.6718 |
| G3 | 101009465 | 13261546 | 14779675 | 47963281 | 1453193 | 64936 | 3 | 1 | 1.1304 |
| H1 | 13239368 | 3134702 | 3149652 | 700560 | 12488 | 2462 | 2 | 1 | 0.0926 |
| H2 | 12546711 | 2487127 | 2498645 | 2598203 | 7453 | 4065 | 1 | 1 | 0.0553 |
| H3 | 12061092 | 2002929 | 2064199 | 4049376 | 57907 | 3363 | 2 | 1 | 0.4296 |
| I1 | 17003266 | 3359635 | 3427576 | 3564726 | 52893 | 15048 | 1 | 1 | 0.2872 |
| I2 | 16118648 | 2681717 | 2753473 | 5391780 | 71756 | 0 | 3 | 0 | 0.3896 |
| I3 | 16950159 | 3206361 | 3270882 | 4124715 | 64521 | 0 | 2 | 0 | 0.3503 |

The additional loss S − L spans 0.0854% to 1.1810% of all opportunities. R is positive for 19 of 54 rectangles. E is positive for six. On G1 the second rectangle alone has T = 20,781,173, L = 4,730,181, S = 4,953,863, R = 164,263 and E = 59,419. Requiring one ordering for both parts costs more than adding their separate minima.

## Excluding intact top answers

| Fit | N | T | L | S | Gain | Other | Ties | Z | D |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| G1 | 5356252 | 85200454 | 5235525 | 7200507 | 1964982 | 0 | 43 | 0 | 5 |
| G2 | 5356252 | 72646408 | 4137180 | 7125606 | 2988426 | 0 | 43 | 0 | 6 |
| G3 | 5356252 | 70893409 | 2121838 | 4159202 | 2037364 | 0 | 43 | 0 | 5 |
| H1 | 561695 | 8432009 | 308049 | 371544 | 63495 | 0 | 43 | 0 | 4 |
| H2 | 561695 | 8376079 | 399037 | 651644 | 252607 | 0 | 43 | 0 | 5 |
| H3 | 561695 | 8273130 | 705474 | 821081 | 115607 | 0 | 43 | 0 | 4 |
| I1 | 767352 | 11417044 | 566901 | 740336 | 173435 | 0 | 43 | 0 | 5 |
| I2 | 767352 | 11947857 | 715286 | 872647 | 157361 | 0 | 43 | 0 | 3 |
| I3 | 767352 | 11201749 | 485738 | 895244 | 409506 | 0 | 43 | 0 | 4 |

| Fit | T | L | S | U | R | E | Pos | Mix | Pct |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| G1 | 85200454 | 5235525 | 7200507 | 64258354 | 1964982 | 0 | 5 | 0 | 1.5286 |
| G2 | 72646408 | 4137180 | 7125606 | 56097688 | 2988426 | 0 | 6 | 0 | 2.3247 |
| G3 | 70893409 | 2121838 | 4159202 | 62406057 | 2037364 | 0 | 5 | 0 | 1.5849 |
| H1 | 8432009 | 308049 | 371544 | 7199813 | 63495 | 0 | 4 | 0 | 0.4710 |
| H2 | 8376079 | 399037 | 651644 | 6779931 | 252607 | 0 | 5 | 0 | 1.8738 |
| H3 | 8273130 | 705474 | 821081 | 5451234 | 115607 | 0 | 4 | 0 | 0.8576 |
| I1 | 11417044 | 566901 | 740336 | 9149440 | 173435 | 0 | 5 | 0 | 0.9417 |
| I2 | 11947857 | 715286 | 872647 | 9086713 | 157361 | 0 | 3 | 0 | 0.8545 |
| I3 | 11201749 | 485738 | 895244 | 9258797 | 409506 | 0 | 4 | 0 | 2.2236 |

R is positive for 41 of 54 rectangles and E is zero for all 54. Although removing opportunities to copy reduces the hit set, it also changes which occurrences belong to complete cycles. Removing successes may decrease the minimum losses S and L while increasing the difference. For G2 the additional loss increases from 863,601 to 2,988,426. This comparison is descriptive. There is no adversarial guarantee on a new assignment or a different network.

## Verification

[Full graph weights](metrics/factortable_orderprofile_weights_001.csv) • [orders](metrics/factortable_orderprofile_orders_001.csv) • [all costs](metrics/factortable_orderprofile_costs_001.csv) • [main panels](metrics/factortable_orderprofile_panels_001.csv) • [remaining weights](metrics/factortable_orderprofile_partial_weights_001.csv) • [remaining orders](metrics/factortable_orderprofile_partial_orders_001.csv) • [decomposition](metrics/factortable_orderprofile_partial_costs_001.csv)

Include all consecutively numbered shards. Each order is a witness only for an achievable cost. [Recompute and prove the minimum](SAMEORDER_PROFILE_CHECKS.md) using the independent upper bound on savings. On the full data the optimization covers 9 × 44 × 2 × 6 = 4,752 graphs, followed by 9 × 2 × 6 = 108 reduced graphs. Every forward and reverse cost and saved witness agreed. The one-side insertion method and reversed gain bound certify both calculations. The first two traversals took 134.167 and 66.597 seconds. Removing complete occurrences and recomputing took 54.333 and 36.934 seconds. The 12 separate aggregate files occupy 873,526 bytes in this checkout. CPU only, one numerical thread per process, no new fit or paid work.

The earlier methods have distinct file names and distinct limits. No estimate of accuracy on ordinary conversation, learning from a single fact or the uniqueness of the neural implementation follows from this analysis.
