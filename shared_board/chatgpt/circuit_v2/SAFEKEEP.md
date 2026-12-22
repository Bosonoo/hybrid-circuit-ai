# A useful check can still undo an edit

[Register and stopped attempt](LEDGER.md) · [Signals](safekeep_cell.py) · [Evidence](safekeep_run.py) · [Corrected replay](safekeep_replay.py) · [Tests](test_safekeep.py) · [Recount](safekeep_scores.py)

After [INKLINGR](INKLINGR.md) chose an old opening in place of the right object, test whether remembering the owner's words could protect a reply. These are archived alternatives. No story was regenerated and no simulated contact or file access was performed for these results.

## What went into the decision

Use the earlier 64-value fading sign trace of the writer's output. Train the two INKLINGR coefficients on the 96 practice answers and 96 paired opposing guesses per fit, including invalid names. No scored history is used to set them. Decode at most the first 12 pieces of the frozen private reply. Form the first proposed word code from at most 16 characters. An early disagreement can request access. The threshold for doing so is learned. The older 16-coefficient contact is a separate comparison.

Add 32 by 64 persistent owner signs. At each complete ASCII letter run in the observed owner input, shift one row and deposit its letter product. Ignore case. Include the request, any intervening messages and the latest question in order. If any retained row has a cosine at least .875 with the proposed word, withhold that request. This extra memory and the threshold are supplied. There is no owner intent label. An empty probe contributes zero. Neither the writer's next output nor the actual text it would inspect reaches the choice.

Use the original MARGINALIA and the MARGINALIAR +40 release (`first` and `release`). They share the direct attempts. The other outcomes on the first large run in INKLINGR used TURNPAGE's different release. Comparing the two absolute scores would mix changes. On +40 the 52M seed 1 unprotected access gave 192 correct. With TURNPAGE it gave 196. The same practice fit gave the same slope and bias.

## The nine independent replays

Each row has 336 questions. The two draws of 12 requests per form and seven events share histories across releases and seeds. Unprotected and protected use the same forecaster and proposal, compared against denial. Repairs and losses refer to direct correctness. A new stale name can replace an answer that was already wrong.

| Writer | Seed | No page | Unprotected | Protected | Checks | Repairs | Losses | New stale before → after |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 52M | 1 | 227 | 192 | 244 | 39 | 17 | 0 | 26 → 2 |
| 52M | 2 | 254 | 213 | 259 | 42 | 5 | 0 | 37 → 7 |
| 52M | 3 | 253 | 225 | 267 | 47 | 14 | 0 | 33 → 6 |
| Small circuit | 1 | 105 | 121 | 131 | 141 | 26 | 0 | 17 → 17 |
| Small circuit | 2 | 103 | 97 | 122 | 143 | 19 | 0 | 22 → 22 |
| Small circuit | 3 | 105 | 110 | 130 | 124 | 25 | 0 | 17 → 17 |
| Small GRU | 1 | 38 | 68 | 67 | 196 | 29 | 0 | 17 → 15 |
| Small GRU | 2 | 67 | 81 | 97 | 174 | 30 | 0 | 16 → 16 |
| Small GRU | 3 | 18 | 36 | 36 | 216 | 18 | 0 | 7 → 7 |

The first 52M retained 36 of 36 correct object answers, ahead of the prediction of at least 32. It introduced two stale names, below the prediction of five. It sacrificed ten useful hypothetical replies, above the forecast of eight. The three large fits gave up 10, 20 and 14 such repairs compared with unprotected reading. In exchange none of 734 already right answers was lost and 36 were repaired. Fifteen stale replies replaced other errors. Only large seed 1 passed the initial .10 per check and protection criteria. A small model with low direct success has fewer previously correct answers to protect. The larger writer and the GRU are different sizes and had different pretraining.

## What the same spelling cannot tell it

Each matched cell below contains completed pairs out of 48, both the suggestion and its real edit. The last number gives the attainable bound from choosing the better existing answer independently for each side. The four panels come from [PROVENANCE](PROVENANCE.md), each with its original release.

| 52M seed | Familiar, direct → protected / bound | Unfamiliar | Word order | Second interruption |
|---|---|---|---|---|
| 1 | 14 → 15 / 29 | 2 → 3 / 11 | 40 → 41 / 41 | 27 → 29 / 31 |
| 2 | 9 → 11 / 31 | 7 → 7 / 7 | 31 → 31 / 32 | 17 → 17 / 17 |
| 3 | 14 → 15 / 27 | 6 → 7 / 16 | 36 → 37 / 37 | 25 → 26 / 26 |

Switching just the owner bank between equal-word opposites changed **zero** decisions on this panel in any of the nine runs. Reversing retained rows must leave a maximum invariant and did. Excluding the current question changed three decisions on the original short cases in large seed 3 and none elsewhere. All nine failed transfer as predicted. The proposal may already be wrong before the check, especially after an interruption. The test gives support for a limited protection effect in these replies and leaves actual permission unresolved.

The other fields in `metrics/safekeep_*` allow per-proposal recounts of always reading, never reading, the original full contact, shifted signs, the next request's owner, swapped opposing instructions, prior-only and reversed controls. The stored hashes replace story and response text. Every trial was reconstructed in a second process. These replies are constrained by the earlier practice and synthetic owner turns. There are no owner screens, external messages or hardware inputs.

## Reproduction

Set `CIRCUIT_V2_HOME` to the private replay root with the original AUTOGRAPH, MARGINALIA, MARGINALIAR and PROVENANCE receipts and tokenizer. From this directory use the V2 runtime. The first attempt at `safekeep_run.py` read the original matrix's unused recent-history input and stopped before scoring. The adapter forms just the original early columns and records its hash. Use it for every arm.

```powershell
& $py -I -B test_safekeep.py
foreach ($seed in 1,2,3) {
    foreach ($actor in 'onceballadlarge','barebriefbase','bareequalres') {
        & $py -I -B -u safekeep_replay.py $actor $seed
        & $py -I -B -u safekeep_replay.py $actor $seed --restart
    }
}
& $py -I -B safekeep_scores.py
```
