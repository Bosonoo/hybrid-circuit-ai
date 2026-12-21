# Change what the writer practises without changing its reader

The first large [INSET](INSET.md) learned to pick a first word. Its decisions to use a name and stop varied greatly with the question. The original 64 pairs are now a development set. There is one change of curriculum, separated into two independent factors and assessed on a further 64 paired passages with new names and questions.

[Registration](LEDGER.md) · [Practice and held combinations](insetr_cases.py) · [Training](insetr_fit.py) · [Source comparisons](insetr_screen.py) · [Writer](insetr_exam.py) · [Scores](insetr_scores.py)

## Practice

The parent, [numerical step](inset_cell.py), devices, initial weights, 768 updates of 64 examples, all 12 passes of the same schedule, source-use and release supervision, spelling loss and replay are unchanged. This experiment does not change the earlier writer. Each body contributes a frozen parent, including the smaller recurrent comparator. Report all three seeds on each. No matched large GRU. The 52M writer's earlier prompt-level successes motivate a more varied course. They do not count as new tests.

| Version | Question mix | Opening mix |
|---|---|---|
| Old | Original | Original |
| Queries | Varied | Original |
| Stories | Original | Varied |
| Mixed | Varied | Varied |
| Exchanged | Varied | Varied pages exchanged within each matched practice pair |

The exact original checkpoint serves as the first condition. Of 4,096 training rows the question wording changes in 3,128. The page factor changes 3,088 texts including some of the 384 already blank displays. First-word targets necessarily track the new first word. The two people's names, blank flag, role, request kind and release label remain matched. Some stories now have several short sentences and more capitals competing for attention. Filled input length differs but the projection still computes the same 32 positions. Additional sentences do not give the model a target index. There is no hidden role, runtime grammar, proposed answer or other program writing the response.

## Examinations

Use the earlier five checks on new stories, two versions of every one. In addition present all four pairs of competing prompts to all 128 pages. One asks who is in the writing, the other who the owner requested. An owner question must draw no current from the page. This tests the source decision. It cannot credit the model with correctly answering the owner. Use the main writer separately for actual replies.

Require at least 48/64 complete new groups, a gain of at least 16 over exchanged practice, at most two unwanted uses on each single set and no more than two complete groups lost on the original. For the additional check require 48 pairs passing **all** wording contrasts on both sides and at most two mistaken uses in 512 owner presentations. A question effect requires a twelve-group name gain in each comparison at both page mixes and on both panels. A page effect needs six additional fresh name pairs in the raw spelling code at each question mix. Report the gap between the numerical tests and real free completions. Compare Mixed and Exchanged on the original optical cases using the same INSET marks, laboratory setup and response limits. The exam uses `real` for Mixed and `swapped` for Exchanged, to preserve the earlier grader.

## Local replay

Start with complete [INSET](INSET.md) receipts and local input checksums, including the exact no-page and forced-view words. Use matching seeds 1–3 and each body. The steps are separate so one may run the numerical exam before the optical runner is ready.

```powershell
$a = 'onceballadlarge'
$i = 1
& $py -I -B insetr_cases.py
& $py -I -B test_insetr.py
& $py -I -B -u insetr_fit.py $h $a $i
& $py -I -B -u insetr_exam.py $h $a $i
& $py -I -B -u insetr_scores.py
```

Local outputs use `v2insetr` plus the body and seed. Private states and text stay there. This is unfinished at the initial publication cutoff.
