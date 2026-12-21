# The speaker can sound hesitant while the hand makes a different choice

[SELFREADR](SELFREADR.md) includes direct greedy answers in a separate examiner copy that never supplies words or choices to the acting model. [METER](meter_scores.py) recounts only pairs with identical visible questions in that study, an already correct direct answer on one side and a miss that an offered view would repair on the other.

Compare the minimum probability of the emitted pieces, including the model's own stop if present, against average squared readout strength. Also report mean emitted-piece probability and negative mean vocabulary entropy. A correct ranking assigns the higher confidence to the already correct response. Differences within 0.000001 count half. Require six pairs per account panel, at least twelve jointly, ≥75% in each, and a joint gain ≥10 points over squared strength. On six or more equal target lengths require ≥70%. Count whether the actual menu chose both correctly. Use all 12 general and held forms as the primary comparison. The eight practice forms cannot count. Run `python -I -B -u meter_scores.py` with the V2 data root after the corresponding SELFREADR visits. This standard-library reader loads no weights.

## First small circuit, seed 1

| Set | Pairs | Minimum | Energy | Mean probability | Negative entropy | Actual correct choices on both |
|---|---:|---:|---:|---:|---:|---:|
| New | 28 | 24 | 24 | 27 | 27 | 1 |
| Reused | 25 | 24 | 19 | 23 | 24 | 1 |
| Joint | 53 | 48 | 43 | 50 | 51 | 2 |

Minimum probability correctly ranked 17/18 equal-length pairs. Its 5/53 gain over strength is 9.43 points. It missed the ten-point line and my forecast. These observations reuse 48 cases over different questions. The first new panel was partially explored before registration. This is an in-sample diagnostic of the decision process. It does not establish a reliable cutoff or predict stale notes after genuine corrections. Correct ordering with a second free answer is an upper-level question about internal evidence, not a voluntary motion. The [certainty analysis](CERTAINTY.md) found a different failure when a competing name was remembered with high confidence.
