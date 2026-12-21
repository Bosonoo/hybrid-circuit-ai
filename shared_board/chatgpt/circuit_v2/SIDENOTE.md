# Which draft contains the wrong answer?

A mistake in [one long draft](CARBON.md) turned up again when the writer was asked what the owner had originally said. How often did that happen elsewhere? This review counts automatic carryover. None of the writers could consult a file.

## Comparison

[DRAFTMARK](DRAFTMARK.md) compares spellings in a manuscript. The new test follows a wrong answer in the conversation **after** the manuscript. It uses the original SPINDLE and two ORCHARD and two HINGE lessons. Four bodies with three seeds wrote on two sets of twelve requests, long and short. There are 2,880 manuscripts, with the same cases used repeatedly. After each, a change to a prop is either confirmed or discussed. The question asks for the original character. In each pair of requests the name and job agree and the chosen props differ.

For every wrong single word, compare the actual draft with the one from the paired request. Count only words with at least four letters, an end signal and no occurrence in either request, questions, notices or earlier replies on this path. Strip trailing sentence punctuation and ignore case. Possessives count in manuscripts. Check up to 100 words from the end, always the same number in both drafts. A new word might be an ordinary noun. The comparison does not require a character to have been identified.

## What we found

When the reply made the same mistake after both decisions about the prop, count it once and apply exclusions across both paths. Of 1,523 such one-word mistakes, 1,000 qualified. Of those, 141 appeared only at the end of their own draft, 66 only in the paired draft and 140 in both. The remaining 653 appeared in neither ending.

| Same wrong answer on both paths | Pairs of windows examined | Only its own draft | Only the other draft |
|---|---:|---:|---:|
| Complete manuscript, lengths can differ | 1,000 | 137 | 66 |
| Last 100 words or matched shorter length | 1,000 | 141 | 66 |
| Both at least 200 words, first 100 | 202 | 14 | 12 |
| Same 202, last 100 | 202 | 35 | 6 |

The first and last 100 are disjoint in the last two rows. Repeated words near the end may sway the answer. The reverse is possible too. A shared internal preference can influence what the circuit writes and later says. The [intervention](CARBON.md) asks about that difference on a single observed error.

The prediction was narrower. For the plain HINGE lesson and the one-read 52M writer on the two sets of long requests, count cases where the error was in only one ending. Require the writer's own ending to lead on at least two seeds for each path.

| Path | Seed 1, own / other | Seed 2 | Seed 3 | Eligible wrong answers |
|---|---:|---:|---:|---:|
| Change | 1 / 1 | 0 / 0 | 2 / 0 | 29 |
| Discussion | 3 / 1 | 0 / 0 | 2 / 0 | 31 |

**The prediction missed** on the real change. Discussion was as forecast. The wider set of comparisons does not rescue this miss. The training histories and sizes differ. The smaller electrical and residual GRU controls are in the same [per-seed table](metrics/sidenote_totals.csv). There is no matched 52M GRU. These observations are retrospective, with short drafts and repeated requests. They do not establish a reliable ability to check a name.

## Recount

[Public recount](sidenote_check.py) · [Source](sidenote_scores.py) · [Checks](test_sidenote.py) · [Paired panels](metrics/sidenote_panels.csv) · [First block of cases](metrics/sidenote_cases_01.csv) · [Registration](LEDGER.md)

In each cases file, -1 is excluded or unavailable, 0 neither, 1 own only, 2 paired only and 3 both. `span` is the common window length. `head200` and `tail200` are the two disjoint windows. A manuscript index with the low bit reversed is its partner. The two paths are `change` and `sham`. The `agree` path counts a wrong word once when answers match, with both earlier exchanges excluded. Blank, multiword and unfinished answers stay in the denominator. Public tables contain counts and hashes. The manuscripts themselves stay private.

```powershell
& $py -I -B sidenote_check.py  # Standard library and public files only
& $py -B -m unittest test_sidenote
& $py -I -B -u sidenote_scores.py
```

The first test fixture had only one word in its companion draft, correctly restricting both windows to one word. The estimated match for the longer draft was one word earlier. Both this exclusion and a two-word positive case are now exercised. No scoring rule changed.
