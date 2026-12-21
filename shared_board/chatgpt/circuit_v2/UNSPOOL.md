# Could the loss on a name teach its first deposit?

[Predeclared question](LEDGER.md) · [Code](unspool.py) · [Evidence](unspool_scores.py) · [Boundary tests](test_unspool.py) · [Writer course](SCRIPTORIUM.md)

When a student is wrong on page six, does the correction reach page one? This analysis counts where the numerical derivative can go. It measures neither actual gradient magnitude nor model quality. The small circuit, larger circuit and GRU receive byte-identical practice for a given seed. Count the common course once.

## Count

Regenerate or verify both packed files in each seed. Verify their digests, row order, identical reset masks, source hashes and reciprocal labels. Every paired target at absolute position j is predicted with inputs through j−1. Write b = floor((j−1)/256) × 256. The current block can send direct feedback to the first distinguishing input a of this story when a ≥ b. Mark a blocked example if a < b. Also check whether **any** prior input differs in the same part of the story since b. A difference at j is the target and cannot help predict itself. A missing path does not prevent later blocks from using information in their incoming state or training the shared readout.

|Seed|Long targets|First difference blocked|No earlier difference in block|Short first blocked|Median contrast / ordinary on long|Long share of contrast weight|
|---|---:|---:|---:|---:|---:|---:|
|1|5,872|5,612|2,900|1,488 / 7,488|7.60|40.1%|
|2|5,406|5,188|2,792|1,544 / 7,472|7.60|38.3%|
|3|5,634|5,370|2,864|1,530 / 7,484|7.74|39.5%|

The ordinary coefficient includes the per-stream maximum of 1 and the weight sum as denominator, then the mean over 16 streams. The contrast penalty uses .15 divided by the number of active paired sites in the batch. They multiply different functions. A large coefficient on a margin that is already satisfied can cause very little change. No gradient comparison follows directly from that ratio.

## Alternative cuts

These are counts on identical packed positions with different hypothetical boundaries. No alternative training run took place here.

|Cut length|Seed 1 blocked|Seed 2|Seed 3|
|---|---:|---:|---:|
|256|95.6%|96.0%|95.3%|
|512|90.6%|92.1%|90.4%|
|1,024|81.3%|83.0%|81.2%|
|2,048|63.6%|63.1%|62.3%|
|4,096|33.0%|32.4%|33.8%|

The early current has a write multiplier below .001 after 28 writer pieces. Of the long targets, 5,816, 5,340 and 5,558 had reached this point. Even when another mention is close, it may be hard to change this trace late. The open current has no such multiplier.

## Replay

```powershell
python -I -B scriptorium_data.py $h 1 2 3 --verify
python -I -B test_unspool.py
python -I -B unspool_scores.py
```

Use private packs under the same root as `report.DATA`. Four boundary and normalization tests passed. An initial expectation missed the floor at one on a synthetic two-piece stream. The script stopped before counting. The test now verifies both sides of the floor. The trainer, audit formula and all three practice packs stayed fixed. See `unspool_episodes` for per-row offsets, `unspool_blocks` and `unspool_coefficients` for totals, `unspool_sources` for decisions and provenance.
