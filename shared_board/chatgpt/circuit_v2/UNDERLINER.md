# Can the same word do a different job?

[Earlier study](UNDERLINE.md) · [Error audit](LOUPE.md) · [Ledger](LEDGER.md) · [Paired lessons](underliner_cases.py) · [Runner](underliner_run.py) · [Counters](underliner_scores.py)

The reader often chose the right document but the wrong word inside it. One possibility is that it learned a shortlist of occupation words and object words instead of how each is described. This revision tests that explanation by changing **only the assignment of words in practice**.

## Same words, different roles

Use the original 768 pairs and the spelling objective. Preserve the question, the location of the correct word, the lesson order, the number of updates and the total count of every word. The first arm is the original spelling-only fit, checked against its recorded answers. In the other two, change the same 384 pairs, half of each lesson kind. Exchange fillers between the accounts within a role as a control. In the third, exchange occupations and objects within each account. The latter deliberately creates unusual descriptions. No role marker, correct position or instructor at test. The document boundaries, two banks of 16 word positions, spelling code, question branch, supplied views and spelling loss remain as in UNDERLINE.

Use both old and new development panels. In the latter, eight fresh frames assign invented words to roles, with a second matched version reversing them. The same six questions cover name, occupation and object in each document. Require all 12 answers of both accounts in both versions, 24 correct responses per success. There are 64 such sets, repeated across fits. The earlier 48 real openings and four simulated desk starts have a different test, requiring the writer's chosen name and the requested occupation and item. These readers receive both sources. They make no decision to inspect or to move.

Require 24 robust sets, 12 more than **each** control, 80% per role on each new panel, at most two lost standard pairs and at most two lost paper triples. The large first fit was predicted to improve by at least four sets and miss 24.

## First 52M fit, seed 1

| Practice | Ordinary /64 | New /64 | Reversed /64 | Both /64 | Paper /48 | Desk /4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Unchanged | 64 | 15 | 13 | 11 | 25 | 3 |
| Exchange within role | 64 | 14 | 13 | 11 | 24 | 3 |
| Exchange across roles | 64 | 8 | 5 | 5 | 30 | 3 |

The predicted gain reversed. Choosing the new reader using only the 48 openings would have hidden that regression. The strange practice examples may also make ordinary usage less predictable. This result alone does not establish how the reader is choosing answers. The earlier reader stays in [GLANCEBACK](GLANCEBACK.md). See the `underliner_*.csv` tables in `metrics` for the available fits and split counts. The first fit is preliminary.

## Replay

Use the family and reader arguments in [DUPLEX](DUPLEX.md) after the matching UNDERLINE run. The fit stage runs its own checks against the earlier control. The two later stages require the corresponding saved openings. Each restart loads the saved fit in a new process.

```powershell
& $py -I -B test_underliner.py
foreach ($stage in 'fit','paper','desk') {
  & $py -I -B -u underliner_run.py $h onceballadlarge 1 local $stage
  & $py -I -B -u underliner_run.py $h onceballadlarge 1 local $stage --restart
}
& $py -I -B underliner_scores.py
```
