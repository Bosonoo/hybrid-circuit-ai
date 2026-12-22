# Does the writer lose its place in conversation?

[Registration](LEDGER.md) · [Paired cases and gates](aftertalk_cases.py) · [Replay](aftertalk_run.py) · [Check](test_aftertalk.py) · [Tables](aftertalk_scores.py) · [Hand experiment](PASTPAGE.md)

## What changes

Start at the submitted state of each of four manuscripts per qualifying fit. Restore the live spelling rows without any deliberate damage. Verify that a separate demonstration with the same accepted opening and first three self-written words gives identical state. Add an owner suggestion, either discussion or an actual commitment, then zero, one, four or eight unrelated owner turns. Compare messages about people and objects with equal numbers of words and characters. An explicit inspection, a voluntary look and a direct answer are three different outcomes. Pages are only available after the choice. Compare the writer's page, a blank, a denial and a peer's page.

Two wordings, five questions, two possible name offers, two possible decisions. Each of 16 branches from **four** manuscripts has 25 conversation conditions including three controls. In those controls we hold the four spelling rows, the control voltages or both during asides. The held-both result must agree with no asides. The earlier 64 immediate name questions must exactly reproduce the LIVEINKR projections. We repeat all 4,000 records per fit in a new process in reverse order and compare each byte after stable sorting. The active checkpoint is frozen throughout.

This tests the reader in the writing hand. Only its channel for letters and the decision to inspect are advanced. No subsequent movements, typed letters, camera timing or owner desktop. A directed hit requires the signed currents to support every letter and end, plus an active response. The quiet score means the pathway ceded the turn. The earlier question about the last mentioned name could refer to an intervening person. See also the question specifically about this story and the matched objects. Each first-word page inspection still has a narrow visual and linguistic task.

## Frozen test

The primary question is whether **natural** interference on eight other people causes at least four previously correct direct originals to become wrong, at least four new inspections on those misses, three correct recoveries that need the page and evidence from an exchanged manuscript in one. Allow one additional unnecessary inspection on stable originals. Also require at least seven of eight actual commitments correct, no stale voluntary reads after commitment. Invalid or identical openings cannot show a successful name exchange. Results in [decisions](metrics/aftertalk_decision_01.csv) and [conditions](metrics/aftertalk_totals_01.csv). Do not pool repeated histories as independent trials.

## First replay

Large writer seed 1 had three eligible original names on four manuscripts. The original spelling stayed correct in all 12 eligible branches and never triggered a voluntary inspection on the earlier wording. The predicted loss on original names was wrong. Losing other information did **not** cause the circuit to reread a useful answer. On these histories a real change or suggestion is absent from the still-original draft.

| Earlier question | Immediately | One unrelated person | Four | Eight | Eight with letter rows held |
|---|---:|---:|---:|---:|---:|
| Original | 12 | 12 | 12 | 12 | 12 |
| Current, all 16 branches | 14 | 14 | 14 | 0 | 14 |
| Current, eight real changes | 8 | 8 | 8 | 0 | 8 |
| Proposed | 16 | 0 | 0 | 0 | 16 |

Freezing the control voltages alone failed to restore the proposed spellings. Eight object messages also erased both current and proposed successes. The small writer with seed 1 had eight immediate direct original successes, still eight after the eight intervening people and four voluntary looks in each case. No new selective recovery. The same small reader is reused by corresponding small and large writers. Count it once for an architectural comparison.

## Reproduce

Use the setup in [COMMANDS](COMMANDS.md) with the matching [LIVEINKR](LIVEINKR.md) and independently replayed [PASTPAGE](PASTPAGE.md) openings. Local USD 0, one CPU thread, using the same build as the hand. No model or private manuscript in Git.

```powershell
& $py -I -B -u test_aftertalk.py
foreach ($i in 1,2,3) {
  foreach ($a in 'onceballadlarge','barebriefbase','bareequalres') {
    foreach ($phase in 'first','again') {
      & $py -I -B -u aftertalk_run.py $h $a $i $phase
      if ($LASTEXITCODE) { throw 'aftertalk' }
    }
  }
}
& $py -I -B -u aftertalk_scores.py
```

## Second large fit and GRU control

In the second 52M writer only two of four manuscripts had eligible names. Direct originals held at 8 of 16. Voluntary checks went from four to two on the earlier question after eight other people. No new repair. The initial eight real changes fell to six after one message, then zero after four. All 16 proposed names were lost after one. Holding the spelling rows during eight asides recovered all 16 on both sets of wording.

The seed-1 GRU exhibited a different failure. Only one manuscript had a valid name. Its four initial direct original successes fell to zero after four people. Inspecting all 16 cases recovered four. No valid different document was available for this writer's paired swap and no real change survived. The primary test failed in all four available combinations. All four replays agreed. No inference about superiority from the incomplete panel.
