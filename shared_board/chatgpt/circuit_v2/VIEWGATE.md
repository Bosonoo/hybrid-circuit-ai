# How much of the writer's uncertainty can influence its hand?

[HESITATE](HESITATE.md) estimates the reliability of a provisional spelling. It can affect an existing choice between answering and looking at Files. The total signal going to these two actions remains unchanged. A second learned signal determines how much the reliability estimate should influence this choice.

## Method

Reuse all completed HESITATE evaluations, including older and reassigned controls where applicable. No new observations and no extra label for the model. Apply the original weights to each saved nine-value vector. Check the existing choices and the sum available to these two actions. Where the proposed mixture endpoints are distinguishable, reconstruct the amount of influence from the observed mixture and check all four probabilities.

1. Score its actual choice using the existing 0.65 confidence threshold.
2. Give the reliability estimate full access to the same two destinations. Preserve the total and the two other signals and keep the threshold.
3. As a diagnostic, remove just the threshold in the previous comparison. Also report a forced choice between just the two responses.
4. Order the two histories with identical questions by the raw signed reliability score. A match requires strictly greater confidence in the history with the correct direct response. An examiner can also count the largest number of pairs that would be correct using a single threshold chosen on the same results. Count open intervals, with neither endpoint winning a tie. This is a ceiling for a single cut of this scalar. Never use this threshold on the device or in a new fit.

Count additional and lost appropriate routes across all answerable primary questions, including those with no comparable partner. For access alone, require at least three extra pairs, at most one lost pair, and two repairs per spoiled route. Otherwise, if at least 80% rank correctly and the examiner can gain three pairs over full access, favour calibration as a research question. Assess three seeds for a decision. No hand is moved in this study. The examiner's changes are unsuitable for use as a controller.

## Initial circuit

Exploratory seed 1. The confidence estimate ranked all 17 pairs correctly. Actual choices got 9 pairs right. Full use alone repaired two and spoiled one for a net total of 10. Removing the threshold gave 12. A single cut chosen by the examiner could have yielded 15. The ranking cleared its forecast and the gain from access alone was small as predicted. With reassigned practice, 16 of 17 ranked correctly and zero pairs got both actual choices. Pre-existing differences between the words can already signal relative difficulty. Ranking alone cannot explain the trained decisions. Neither independent accuracy gains nor generalisation follow.

## Reproduce

Run from this directory after HESITATE. The code checks local private sources. No saved response text is included.

```powershell
& $py -I -B -c "import sys,os,unittest;sys.path.insert(0,os.getcwd());unittest.main(module=None,argv=['test','test_viewgate'])"
& $py -I -B -u viewgate_scores.py
```

[Measurement](viewgate_scores.py) · [Checks](test_viewgate.py)
