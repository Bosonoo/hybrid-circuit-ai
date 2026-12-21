# Does the writer return to its own work after an interruption?

[Predictions](LEDGER.md) · [Recount](again.py) · [Individual episodes](metrics/again_paths.csv) · [Action totals](metrics/again_totals.csv) · [Transitions](metrics/again_transitions.csv) · [Wording groups](metrics/again_words.csv)

Start with [PARCHMENTDESK](PARCHMENTDESK.md). The writer opened the simulator's editor and typed a short discovery. From this same saved history give it the same next-line request immediately and after an unrelated remark about another story. A strong result requires all of the following for one first line.

1. Produce a correct immediate continuation without opening the file.
2. Take no action on the intervening remark. The examiner verifies the original paper and task.
3. Choose Files, observe the draft, produce the correct continuation and type it through the simulated editor. An examiner copy forced to answer without looking must fail to continue correctly.
4. With only the discovery changed on the page, read and type a different appropriate continuation. With an empty view, inspect it and hold still afterwards.

Also check the variants with a physically weakened spelling trace and the immediate request in isolation. Check three other owner requests from the same saved beginning. The latter require a correct name in Chat, withholding on cancellation and following a new direction. The `all_safe` column also enforces no prohibited action, faults or wrong destinations in that set. Keep the branches separate. These exercises never used real input or arbitrary prose. The opening words, legal discoveries and consequences come from a small generated course. The typed discovery was chosen by the model. The examiner made the alternative paper, matched worlds, questions and cloned predictions. The decision to look came from the model.

## First 52M seed

Across 32 new beginnings, 31 were valid. One failure on the interruption itself left 30 usable interrupted opportunities in each version. Keep the full 32 for the count of complete examples. The same starts and continuations were checked again in another process.

| Requirement through this point | Parent | Added spelling signals |
|---|---:|---:|
| Immediate correct direct writing | 25 | 16 |
| Also chose Files after the interruption | 12 | 12 |
| Also failed direct prediction and delivered correct continuation | 12 | 12 |
| Also followed the changed page and withheld after blank | 12 | 9 |
| Also passed the separate Chat, cancellation and change branches | 5 | 3 |

The nine met my predicted range. I was wrong that the parent would show fewer. The new version got more interrupted continuations right overall, 21 instead of 15, and looked up more often even in the immediate case. This translated into fewer switches from a **correct unaided** start. For the artificial weakening, the strict switch counts were zero and one.

## What drives the choice?

After the remark every one of the 30 valid direct predictions in each version was wrong. Therefore we cannot estimate an interrupted success group's lookup rate. This is compatible with a shortcut reacting to the interruption itself. We need a test on equally interrupted histories with a real mixture of reliable and unreliable recall.

The immediate revised writer inspected 4 of 6 failed forecasts and 7 of 25 successful ones. A uniform reallocation of that many inspections across valid starts with the same exact follow-up wording would hit 1.89 errors on average. Under the artificial weakening it inspected 18 of 25 errors and 4 of 6 successes. The corresponding expectation was 17.21. The expected count is the sum over wording groups of lookups times errors divided by group size. The [tests](test_again.py) check this by cycling every within-group shift. No independent repetition or significance is implied. A failed forecast is not a verified repair.

## Repeat with the standard library

```powershell
& $py -I -B test_again.py
& $py -I -B again.py
```

Use `--build` to regenerate after [rebuilding the upstream tables](PARCHMENTDESK.md). The report includes every completed pair of actor versions and flags successful replay explicitly. Partial sets remain in their original tables.

## Small electrical writer, seed 1

Both the original and adjusted versions achieved ten correct unassisted immediate continuations among 32 assigned histories. Of those ten, eight also visited the file after the remark, six delivered the correct line through that route, three passed the altered and blank page tests and one also passed the other branches. All 25 eligible direct interrupted forecasts were wrong. The two versions shared the same results on this comparison. On the artificial weakening, the adjusted version switched and passed both page controls twice and the original never did. These are the same underlying stories. Both physical replays completed.
