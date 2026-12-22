# Does discouraging repetition make the writer stop too early?

[Registration](LEDGER.md) · [Previous test](WICKLIVE.md) · [Modified contact](wickliver_cell.py) · [Sampler](wickliver_run.py) · [Checks](test_wickliver.py) · [Paired outcomes](wickliver_scores.py)

In [WICKLIVE](WICKLIVE.md), opposing a repeated word reduced the voltage of individual pieces. The relative weight of stopping increased immediately. The second large writer finished eight fewer long stories naturally. This test separates the instantaneous effect from later choices that lead to a different story.

## One revision

Let `A` and `B` be the log of the sum of the exponentials of the allowed non-stop logits divided by temperature, before and after the same repetition pressure. Add `T × (B − A)` to the stop logit. Then its log odds against continuing remain `stop/T − A`. The odds of any two alternatives other than stop are identical to the original pressure intervention. The scrambled control has the same adjustment. This changes the electrical readout, has no trainable weights and cannot pick an ending or inspect the story.

Check the masked distribution in double precision while sampling. Stop is the first permitted category in index order. Require the absolute probability difference to be ≤1e−11 and every stop decision to agree at each encountered prefix given the same uniform draw. Compare the original sequence up to the first difference, which cannot be caused by stop. Different words feed back into the writer and can still change all subsequent probabilities. There is no promise of equal lengths.

## Replay and decision

Retain all 48 visits from each early SCRIPTORIUM checkpoint, all three families and seeds, fixed training-only frequency prior, original temperature and cap, both controls, same 32-piece state and 16-piece restart witness. The restart verifies that witness and recomputes summaries from the protected full generations. The preceding WICKLIVE restart must verify first. Count long natural endings, late name presence, word repetition, role and object answers and the full mechanical screen. The mechanical score alone cannot establish fluent prose.

As before require a gain of four in the screen, at least three above the scrambled comparison, no more than three losses in long endings or late name, and no more than two in name, object or job answers. A separate diagnostic asks whether large seed two recovers at least two long endings over unadjusted pressure.

```powershell
& $py -I -B test_wickliver.py $h
& $py -I -B -u wickliver_run.py $h onceballadlarge 1
& $py -I -B -u wickliver_run.py $h onceballadlarge 1 --restart
& $py -I -B wickliver_scores.py
```

Use the same GPU software, thermal guard and bounded CPU threads as WICKLIVE. The other two families are `barebriefbase` and `bareequalres`. Attempt numbers are separate from seeds. A new attempt following interruption must use a fresh `--attempt` number. All token sequences, raw drafts and binary states stay in the private run root. No paid work.

## First large writer, provisional across seeds

Across 48 assignments the original, adjusted and shuffled trajectories produced 65,252, 65,084 and 66,605 words. The mechanical screen went 4, 14, 5. Adjustment repaired twelve and spoiled two. Long endings were 30, 32, 27 and late names 27, 28, 28. Name questions were 27, 28, 22 and objects 12, 10, 13. Occupations and complete visits were **zero** throughout. This meets the screen on this writer alone. The drop in object answers is exactly at the permitted loss. The second process reproduced the registered 16-piece witnesses from position 32 and rescored the private drafts. It did not regenerate the entire manuscripts. No judgement about eventual fluency or plot follows from the gain.
