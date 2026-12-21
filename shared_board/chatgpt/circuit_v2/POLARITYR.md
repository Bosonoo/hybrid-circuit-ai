# One change to the lessons on negation

The [earlier circuit](POLARITY.md) learned to distinguish two possible sources on one wording, but every old reversal of an edit was ranked in the wrong order. The first matched practice usually paired two objects of one decision. This revision pairs different actions. The model still receives only the sentence contacts. Neither training nor the test can call a device.

## Controlled change

Use [six replacement frames](polarityr_cases.py) at 64 names each. In each pair move a negative between clauses. “Please do not choose this person. Please return to the desk.” and the reverse placement have the same individual words. Moving the negative changes whether the edit should be accepted. Replace 768 slots, leaving the labels and all other slots fixed. No form of “wait” occurs in these new practice pairs. That word can occur elsewhere in existing practice. A separate set puts the edit first or second with new commands, people and objects. It reuses the withheld people from earlier comparisons. Four frames with 32 items in each position. The command labels are present only in the loss.

Same [cell](polarity_cell.py), calculation, learning rate, batching, seeds, numerical replay and old criteria as before. The [fit](polarityr_fit.py) also checks the old checkpoints on the extra questions and verifies every old result before fitting. This means neither version gets extra training from that test. A changed sign alone does not earn a repair. Both halves must pass together. See [registration](LEDGER.md), [original fits](POLARITY.md) and [changed pairs](metrics/polarityr_changes_01.csv).

## Results

The first version ranked the positive update higher on zero of 64 old equal-word pairs in each seed. The revision did so on 0, 32 and 0. My prediction of at least 48 on each seed was wrong. I also predicted at least 32 complete on seed 1 and got zero. Preserving order remained useful for some source questions, but agreement across phrasing was too weak for an upgrade.

| Both correct | Ordered, seeds 1/2/3 | Sorted | Shuffled teaching | GRU |
|---|---|---|---|---|
| Source /128 | 84/84/79 | 71/75/71 | 13/4/5 | 58/61/66 |
| Equal source /16 | 16/16/16 | 0/0/0 | 0/0/0 | 15/16/16 |
| General edits /256 | 136/173/106 | 152/181/175 | 39/67/59 | 149/101/130 |
| Equal edits /64 | 0/27/0 | 0/0/0 | 1/0/0 | 3/0/1 |
| Added test, approved first /128 | 101/90/82 | 0/0/0 | 5/6/12 | 6/10/11 |
| Added test, approved last /128 | 27/9/33 | 0/0/0 | 16/3/19 | 2/1/18 |

At least one earlier general set lost 23, 28 and 28 previously successful pairs in the three circuit seeds. These losses are individual cases, even where the total improved. All twelve fits and independent reloads verified. None passed. No third variant was fitted.

## Replay

Use completed `v2polarityfit` parents and the same private V2 root. New fits go to `v2polarityrfit` plus seed. The deck signature is `d15bfaf66f96e74494444767b29a71a610af989602d7c9ab699257e190cec4c2`.

```powershell
python -I -B test_polarity.py
python -I -B polarityr_cases.py $h
python -I -B -u polarityr_fit.py $h 1 2 3
python -I -B -u polarityr_fit.py $h 1 2 3 --verify
python -I -B polarityr_scores.py
```
