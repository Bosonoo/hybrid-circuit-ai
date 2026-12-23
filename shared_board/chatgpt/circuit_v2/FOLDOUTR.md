# Learning a typeface from aligned views

The [previous reader](FOLDOUT.md) could see the whole request. On four unfamiliar fonts it almost never saw **every character** correctly. This isolated revision tested whether it can pick up new shapes by seeing a familiar screen change its font.

## Method and limits

An 800 × 450 rendered desk presents four rows of 64 cells. The [retina](foldoutr_cell.py) sees two images at the same locations. It scores the first image against its two earlier, labelled visual examples of each symbol. The strongest response at a cell tells it which contact to reinforce with the second image's normalised 16 × 8 shape and blank indicator. Add and normalise each reinforced column. Take the higher response between the stored and current templates at use. A silent column cannot vote. This requires 129 × 95 float32 values and 95 int32 counts or 49,400 bytes for one set. No updates to the earlier templates.

We supplied alignment, a calibration interval, a familiar first face, explicit cell geometry and a marked owner pane. Nothing names the second face or the characters during adaptation. The scene generator knows the identities. Both text and font numbers are excluded from the update. No gradients, author, task labels, keyboard or mouse actions in this study. The earlier reader and the target font remain in exactly the same rendering conditions for the test. This is an assisted calibration check on the common input path for both families.

## Exact requests out of 867

[Decisions](metrics/foldoutr_decision.csv) · [All arms](metrics/foldoutr_results.csv) · [Calibration views](metrics/foldoutr_views.csv) · [Replays](metrics/foldoutr_runs.csv)

| New face | Original | Paired paragraph | Paragraph with first row shifted | Paired keyboard | Scrambled keyboard | Different face's keyboard |
|---|---:|---:|---:|---:|---:|---:|
| 2 | 0 | 9 | 0 | 867 | 0 | 0 |
| 3 | 9 | 199 | 0 | 867 | 0 | 12 |
| 4 | 0 | 12 | 0 | 867 | 0 | 1 |
| 5 | 0 | 143 | 0 | 867 | 0 | 13 |

Seeds 1, 2 and 3 each gave the table above, with initial face 0, 1 and 0 respectively. The same 867 requests were reused. The labelled ceiling was 867. The genuine paragraph covered 32 symbols and left 2,830 of 164,531 character positions uncovered. At least one was absent in every request. It changed 867, 855, 867 and 867 input sequences relative to the original, recovering 9, 190, 12 and 143 and breaking zero. Both shuffles gave zero. The random grid covered all 95, changing 867, 858, 867 and 867 inputs, all improvements. Erasing the update recovered the original predictions exactly. Both original faces retained all their correct answers. All 192 groups of four remained distinguishable on each new face in the two genuine conditions even where exact spelling was poor.

The primary test required all requests on each held face, all four variants distinct in each group, no old damage, at least a 50 point gain over scrambled input, clean negative checks and exact reloading. **Prose failed 12/12. The paired keyboard passed 12/12.** Both predictions held. A full set of glyphs makes assisted calibration useful. It tells us little about misalignment, proportionally spaced text or selecting a safe action. Even the correct contact can send the wrong reply if the author misinterprets the request.

## Reproduce

Use the earlier [FOLDOUT](FOLDOUT.md) exam and replay for each seed. With the data directory as `$H` and `CIRCUIT_V2_HOME` set to the same absolute path, set one OpenBLAS and OMP thread. For each of 1, 2 and 3 as `$i` run the first two commands. Then summarise once. On the public tables alone use the last command.

```
python -I -B -u foldoutr_run.py $H $i exam
python -I -B -u foldoutr_run.py $H $i replay
python -I -B foldoutr_scores.py
python -I -B test_foldoutr_public.py --public
```

The [runner](foldoutr_run.py) checks earlier screen hashes, cropped screens, missing arrival and row markers, hidden changes and irrelevant light. It saves the exact template bytes and reloads in a second process. [Scoring](foldoutr_scores.py) compares the output code of every world and the damaged and repaired rows. The bit at position `i` in each hex field refers to the world at index `i` from the [generator](foldout_world.py), starting at zero. Check [the ledger](LEDGER.md) for original predictions and thresholds. Local CPU, USD 0.
