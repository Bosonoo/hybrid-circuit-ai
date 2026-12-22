# Does the writer's own vocabulary help time a check?

[Registration](LEDGER.md) · [Single change](motifr_cell.py) · [Replay](motifr_run.py) · [Checks](test_motifr.py) · [Audit](motifr_scores.py) · [Summary](metrics/motifr_summary_01.csv)

Keep [MOTIF](MOTIF.md) intact. Reproduce the exact positions and alarms before adding the writer's own input embedding of the tentative word. Normalise the first 64 entries of each row and average over pieces of the pending word with a leading space. Permute vocabulary rows with a fixed seed for a separate control. The contact still has to spend its first opportunity on that word. The same gates apply plus three extra first catches over the permuted vocabulary at no extra unscheduled cost.

## First eight restored tests

| Writer | First catches / eligible by seed | Unscheduled drafts of 48 | Permuted first catches | Permuted unscheduled |
| --- | --- | --- | --- | --- |
| 52M | 0/33 · 2/30 · pending | 1 / 15 / pending | 0 / 0 / pending | 0 / 2 / pending |
| Small | 0/7 · 0/3 · 0/7 | 2 / 2 / 0 | 0 / 0 / 0 | 1 / 2 / 0 |
| Small GRU | 0/1 · 0/1 · 0/0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |

No fit met the criteria. Both large fits distinguished some raw scores, and both used the early trace. On the second, exchanging it suppressed both isolated alarms. Neither marked the inserted bystanders at the chosen threshold. The second generated many extra unscheduled checks. The first fell short of the predicted four timely hits. Its low unscheduled rate came with no hits. The first and second large fits respectively had 5 and 11 of the changed words used as positive examples in practice, and 28 and 19 present as capitalised words there. The trial files mark both, so new spellings can be isolated. No safety or autonomous correction claim follows from this recorded-text intervention.

The first local table export inherited the earlier list of controls and missed the permutation rows. The scorer now requires exact agreement of all arm lists, checks the revised qualification, and exports all seven arms. The original result and restart receipts remain unchanged.

```powershell
& $py -I -B test_motifr.py
& $py -I -B -u motifr_run.py onceballadlarge 1
& $py -I -B -u motifr_run.py onceballadlarge 1 --restart
& $py -I -B motifr_scores.py
```

Use the settings from MOTIF with the matching original results in place and the approved open writer. Keep its checkpoint, weights, stories and all identifying text outside Git.
