# Where the choice to read comes from

The actor in [FOOTNOTE](FOOTNOTE.md) sometimes consults a file after another story but avoids the obsolete file after a correction. A lower confidence in its prior spelling can accompany that change of behaviour. This test asks whether that spelling can actually influence the first choice in this model.

## Inspect the transition

The original [desk region](notepad_cell.py) used by [CODA](coda_fit.py) has the following order. At each printed input, the language body, letter currents and sensory flags produce the context `z`, a row hold `h` and deposit `d`. Call the 96 earlier recent currents `r`, the 32 × 192 spelling bank `B` and the printed sensory flags `e`. Then

```text
B' = h * B + d
r' = tanh(z + interact([z, e, r]))
first logits = route(r')
read weights = softmax([ask(r'), none(r')])
spelling = combine(read weights, B', null, phrase(r'), mix(r'))
```

The four first logits contain no path from the previous spelling bank when the language body and recent currents are fixed. The word output and choice can vary together because both use `r'`. The lexical body's own memory can also affect `z`. A possible indirect effect of an earlier written word on later state is outside this single-transition test. Other experiments, including [HESITATE](HESITATE.md), include an explicit return from a provisional spelling. That change cannot receive credit for the original CODA run.

## Intervention on saved visits

Use the earlier simulated writer frozen in place. Start with each of the 24 held short openings per fit, whether successful or not. Reconstruct the quiet interruptions, compare exact actions and use only cases with a correct opening, both quiet announcements, unchanged document, equal final question pixels and all original forecasts. Keep all 24 in the overall denominator. Require every unchanged menu and unassisted spelling including its terminal to match. Compare the same question under an unrelated story with the real correction, then compare the unrelated story with no interruption at all.

In parallel examination copies change only one of the following groups before the final question. Retain the receiving hand and the rest of the state. No hypothetical action can touch even the simulated editor.

| Group | Intervention |
|---|---|
| Sham | Rewrap a copy of the same history. Check the complete state fingerprint. |
| Zero | Remove the 6,144 spelling values. |
| Bank | Exchange only those 6,144 values in opposite directions. |
| Recent | Exchange the 96 previous context values. |
| Parent | Exchange all earlier lexical body activity, retaining all added memory and motor state. |

Require exact equality of the four probabilities on every bank-only intervention. On an eligible pair with the side story choosing Files and the corrected story choosing Write, count a reversal only if **both** choices flip appropriately. Require ≥12 such original pairs per aligned fit, ≥75% complete reversals on exchanging the recent currents and an advantage of ≥25 percentage points over exchanging only the parent. All seeds must qualify. Count answers recovered and lost separately, including adverse cases. A changed reply is computed from the spelling on a discarded copy without presenting the document. The alternate branch cannot earn a physical action score. A reversal is evidence about the chosen route. It does not imply a general ability to judge when an old page is useful.

No additional fitting. Reuse the original supervised menu practice, lexical and optical conventions, four object forms, fixed device alphabet, keyboard, display geometry and pressure requirements. The three 52M fits have no matched large GRU. Small electrical and residual GRU fits have comparable sizes. The names, repeated questions and openings are shared among comparisons.

## Reproduce

[Registration](LEDGER.md) · [Restore and exchange](telltale_run.py) · [Independent recount](telltale_scores.py) · [Unit checks](test_telltale.py)

Use the original [CODA](CODA.md) papers, trained models, simulator and completed restart receipts. The following shows the first case group. Repeat for seeds 1, 2 and 3 and `barebriefbase`, `bareequalres` and `onceballadlarge`.

```powershell
& $py -I -B -c "import sys,os,unittest;sys.path.insert(0,os.getcwd());unittest.main(module=None,argv=['test','test_telltale'])"
& $py -I -B -u telltale_run.py $h onceballadlarge 1 paper
& $py -I -B -u telltale_run.py $h onceballadlarge 1 shuffled
& $py -I -B -u telltale_scores.py
```

One receipt per completed trial and one per completed 24-case fit under the private data root. Partial visits retain their individual evidence. They cannot qualify a group.

## First aligned 52M fit

Of 24 assigned cases, 19 had a correct opening and all the required checks. Twelve of these chose Files after the other story and Write after the correction. On exchanging the **96 recent currents only**, eleven reversed both choices. On exchanging the **lexical body only**, zero reversed both. On exchanging only the spelling bank zero reversed both. Comparing the other story with no interruption instead gave 12 of 12 reversals under the recent-current exchange. This clears the target for a single fit. Keep the full sample and controls in view before drawing conclusions across training.

These are repeated, overlapping interventions on the same nineteen histories, including failures of the original proposal. A different greedy sequence includes a change in stop status.

| Change | Probes | Changed first choice | Changed greedy sequence | Fixed | Spoiled |
|---|---:|---:|---:|---:|---:|
| Copy | 57 | 0 | 0 | 0 | 0 |
| Erase spelling | 57 | 0 | 47 | 0 | 27 |
| Exchange spelling | 76 | 0 | 33 | 0 | 13 |
| Exchange recent currents | 76 | 49 | 61 | 1 | 22 |
| Exchange lexical parent | 76 | 2 | 23 | 3 | 0 |

Every bank-only intervention left all first probabilities exactly equal. The 96 recent currents are influential in this fit. The full lexical parent exchange can change an individual choice without reversing both branches correctly. The fact that an intervention spoiled answers suggests that the removed information mattered. It does not mean we should run that intervention at deployment. These results support the wiring prediction and do not support claiming that a bad provisional spelling triggered the read. Five unit tests and the independent evidence check passed.

## The first matched control

The original small circuit and the smaller GRU both had 15 usable openings of 24 on aligned practice. They produced the two intended menu choices on eight and six paired histories respectively. Exchanging the 96 recent currents reversed both choices in all eight small circuit pairs and all six GRU pairs. Both miss the registered minimum of twelve qualifying opportunities. The fitted GRU comparison shares the same decision circuit on top of a different lexical parent. This pattern cannot by itself show an advantage for the electrical parent.

Exchanging only the spelling values changed 25 of 60 and 27 of 60 provisional replies, with no change to any menu probability. Removing them changed 36 of 45 and 39 of 45, again without any menu change. Zeroing the values spoiled 18 and 17 correct replies. Exchanging the underlying lexical activity shifted zero and four of the 60 individual choices but did not reverse both choices in any of the qualifying pairs. Individual counts include repeated use of the same initial stories. All these exchanges are tests on copies.
