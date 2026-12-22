# Is mixing the wrong words ruining a good selection?

[UNDERLINE](UNDERLINE.md) gave the right half of the memory more total current on 767/768 questions in a new panel. The same fit spelled only 475 words correctly. Each of the 64 cases has two opposing histories and six questions. We ask whether a single intended word was already on top before voltage mixing.

[Diagnostic](loupe.py) · [Tests](test_loupe.py) · [Scoring](loupe_scores.py) · [Summary](metrics/loupe_summary_01.csv) · [Controls](metrics/loupe_controls_01.csv) · [Pairs](metrics/loupe_pairs_01.csv)

## Controls

Restore the four frozen readers of each UNDERLINE comparison and reproduce the earlier exact and source-side bits from the original query, keys, bank and spelling currents. Require identical ordinary values from the independent weighted sum, unchanged bank, exactly one spelling match per label, same stop and full vocabulary. The observer finds the intended word on each surface after the prediction. It has no path into the ordinary, squared, fourth-power or single-contact prediction.

Given shares `a`, preserve total mass `m = sum(a)`. For powers `p = 2, 4` use `m a^p / sum(a^p)`. Hard selection assigns that mass to the strongest row, with a tie within a millionth scored as failure. The deliberately privileged control gives the same total mass to the correct contact. This bounds what the fixed spelling connection can express. No refitting. No change to the physical controller.

The low-order bit is the request name answer for the first history. Then job, object, page name, job, object, followed by the corresponding six bits for the reversed history. The numeric sequences give slots, rank and share in millionths in that same order. Corresponding summaries on real drafts are the `peak`, `visible` and `hit` columns in [the draft tables](metrics/underline_transfers_01.csv). The first two serve as diagnostic indicators. Only the last is a word score.

## First large replay

On the guided role deck, 482/768 correct strongest contacts. Of 293 wrong spellings, 286 had the wrong top contact. In 214 the reader chose a different role from the right surface, 70 chose a word outside all six and two chose the opposite role counterpart. Seven correct strongest contacts were lost when combined. No ties. The correct word was among the first three 690 times. All three sharpening controls stayed at 9/64 full pairs. On the style deck the strongest contact was correct 426 times and 419 words survived. All controls stayed at two pairs. The examiner control could express every spelling.

With spelling-only lessons, hardest selection raised 6/64 exact pairs to 7 on the role deck. No rule reached the prespecified gain of five pairs on each new set, subject to at most five words spoiled and two ordinary pairs lost. On the actual paper histories the 36, 40 and 38 correct guided name, job and item answers exactly matched the individual strongest-contact indicators. Where the role was visible, the evidence favours improving how an answer is chosen.

## Run

Requires the matching UNDERLINE fit and replay. Use the same private root, seeds, family and reader settings as that study. The CPU diagnostic itself has no optimizer.

```powershell
& $py -I -B test_loupe.py
& $py -I -B -u loupe.py $h onceballadlarge 1 local
& $py -I -B -u loupe.py $h onceballadlarge 1 local --restart
& $py -I -B loupe_scores.py
```
