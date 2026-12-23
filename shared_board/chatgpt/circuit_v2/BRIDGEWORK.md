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
