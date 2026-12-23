# A short answer that still has to come through the writer

[KNOTWORK](KNOTWORK.md) tested how far useful evidence could propagate from a request. The harder question is whether an author can use that evidence in its ordinary output without turning every response into a one-word answer.

## What this tests

Start from the three open SCRIPTORIUM authors in each family. Attach the earlier recent-word circuit or the matched small GRU contacts. All of these numbers remain fixed. During each request record word presence and the recency trace, using the practice vocabulary. Learn a single sigmoid from the 262 values and one bias, on top of the frozen weights. Its scalar multiplies the spelling current of gain 20. All 4,096 vocabulary outputs are available to compete under the standard author mask. A continuation depends on the actual piece issued and that piece advances the same author. There is no question identifier or proposed answer at inference.

[Implementation](bridgework_cell.py) · [Cases](bridgework_cases.py) · [Fit and replay](bridgework_run.py) · [Scoring](bridgework_scores.py) · [Timed registration](LEDGER.md)

Only next-piece likelihood on the first replies of 72 batches × 16 practice histories teaches this switch. The training prefix is teacher forced. No write or timing labels teach the gate. Start at zero, Adam .03 for ten passes with batch 32, no weight decay, clip 1. The negative control permutes the gate input relative to the correct word and target in training only. Compare each fit with always-on and disconnected current. For the circuit also remove its second propagation step. Frozen evidence, artificial owner and speaker boundaries and the supplied printed text are all advantages. The inputs to the learned contacts are hand-built. There is no screen sensing or hand movement in this test. The 52M model has no size-matched GRU.

The common and reworded panels each contain 24 groups × four related worlds × three different questions. To complete a group all twelve answers, including the stop, must be right. Each story opening measures preservation of six generated pieces. It carries no story-quality credit. A second challenge changes the situation wording and requests for eight of those groups, and 96 older questions test regression. The starting accuracy on those older questions matters alongside the change from baseline.

## Reproduction

Use `$h` for the private data root in this directory, with the prior authors, practice material, contacts and alphabet present. Avoid running two copies against the same output. If settings already exist the run requires the original values.

```powershell
foreach ($a in 'barebriefbase','onceballadlarge','bareequalres') {
    foreach ($i in 1,2,3) {
        & $py -I -B -u bridgework_run.py $h $a $i check
        & $py -I -B -u local_headroom.py $h bridgework $a $i fit
        & $py -I -B -u local_headroom.py $h bridgework $a $i replay
    }
}
& $py -I -B bridgework_scores.py
& $py -I -B test_bridgework_public.py --public
```

The last command needs only published rows. [CUEBOOK](CUEBOOK.md) is a separate attempt to influence writing inside sentences.

## What changed after nine independent fits

Each cell gives seeds 1, 2 and 3 in order. All replays were exact. A question is only right if the answer ends correctly. Each group requires all twelve answers in its four related situations. The same situations recur across fits. The extra challenge has 96 questions.

| Writer | Common /288 | Reworded /288 | Challenge /96 | Whole common /24 | Whole reworded /24 | Older /96 | Openings kept /192 |
|---|---|---|---|---|---|---|---|
| Small circuit | 283, 285, 284 | 228, 231, 244 | 71, 54, 78 | 21, 22, 21 | 3, 2, 4 | 12, 12, 1 | 192, 192, 192 |
| 52M circuit | 284, 286, 280 | 232, 164, 256 | 77, 66, 82 | 22, 23, 19 | 5, 0, 9 | 23, 18, 19 | 179, 192, 192 |
| Small GRU | 193, 193, 192 | 97, 88, 154 | 43, 27, 48 | 0, 0, 0 | 0, 0, 0 | 8, 13, 4 | 192, 189, 192 |

The small circuit advanced on the core criterion on all seeds. The challenge failed on seed 2. The 52M writer broke too many openings on seed 1 and failed the reworded test on seed 2. The GRU missed the core every time. None reached the stronger group requirement. Starting scores with no additional read were 12, 27, 22 for the small circuit, 39, 15, 9 for the 52M and 11, 15, 8 for the GRU on the 288 reworded questions. All older scores were unchanged and poor. Protecting an earlier answer has limited value if it was wrong in the first place.

On the 96 familiar job answers, the second propagation improved the small circuits from 2, 0, 3 to 96, 96, 96, and the large ones from 0, 0, 3 to 96, 96, 95. On reworded questions the same change took the large writers from 4, 0, 1 to 87, 11, 91. The variation is substantial. The open gate retained only 33, 40, 4 small and 34, 38, 9 large openings. The prediction that continuous spelling would disrupt openings was right. I was too pessimistic on the extra challenge on four of six circuit fits, and too optimistic on unfamiliar wording in large seed 2. There is no matched 52M GRU. The contact lessons differ between families. These tests give no reason to scale up on their own.

[Counts and pass decisions](metrics/bridgework_decisions_01.csv) · [All controls](metrics/bridgework_panels_01.csv) · [Fit and replay checks](metrics/bridgework_fits_01.csv)
