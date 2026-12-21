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

## First two electrical panels • seed 1

| Body | Version | Complete earlier /64 | Complete new /64 | New paired name mode /64 | Wrong uses on 512 owner questions | All four source comparisons /64 |
|---|---|---:|---:|---:|---:|---:|
| 52M | Old | 10 | 0 | 11 | 0 | 0 |
| 52M | Queries | 22 | 0 | 25 | 242 | 0 |
| 52M | Stories | 24 | 1 | 27 | 60 | 0 |
| 52M | Mixed | 34 | 5 | 43 | 242 | 0 |
| 52M | Exchanged | 0 | 0 | 0 | 128 | 0 |
| Small circuit | Old | 5 | 0 | 3 | 0 | 0 |
| Small circuit | Queries | 1 | 2 | 5 | 0 | 3 |
| Small circuit | Stories | 1 | 4 | 20 | 0 | 9 |
| Small circuit | Mixed | 8 | 12 | 36 | 83 | 1 |
| Small circuit | Exchanged | 0 | 0 | 0 | 0 | 0 |

On the 52M writer I predicted at least eight more name pairs in the earlier panel from the wording change. It got 17 → 30. The smallest of the four required changes was nine, short of twelve. Both sizes passed the isolated new-page spelling change, neither passed the complete screen. The smaller circuit also lost 19 earlier pairs on Queries. Blank or silent controls can avoid every wrong use by declining to use the page. Check both halves of the contrast.

## On openings that the large writer actually produced

Only four of six pairs had the required unambiguous characters on both drafts. Mixed practice made the writer follow the displayed name in two of those four pairs after a revision and after a discussion, against zero under the exchanged practice. My prediction of at least two held. The original INSET got zero. The new first-word score was five pairs at worst versus six earlier. One group followed both printed names and preserved the requested person's name on both sides in each history. This particular group measure does not include the object reply. The minimum net gain on the original view was one, below three. Worse, even holding the older state through the inspection, **21 previously correct current-object replies were lost** across 24 presentations. None was correct afterward. The protected requested-person answers lost zero. Running the ordinary state during reading lost three of those in addition. I was wrong to predict at most one newly spoiled owner answer. [VERB](VERB.md) tests the role of the first word in the object question.

On the next sentence the trained writer began with the right name on 6/12 original, 6/12 changed and 2/12 blank views. Four, three and one respectively were also complete and on topic. With exchanged practice that was two, one and one. Mixed got two of four eligible pairs right on the opening name but zero complete sentence pairs. I predicted at least one. Both this and the full question screen failed. These tests supply the view. There is no evidence here for deciding independently to inspect it.

## First small comparator and second large calibration

The matched residual GRU setup completed 4, 12, 12, 38 and 0 earlier pairs in Old, Queries, Stories, Mixed and Exchanged respectively on seed 1. On the new pairs it got 0, 4, 4, 32 and 0. The all-wording source check gave 0, 8, 0, 40 and 0, with zero mistaken returns on the 512 crossed owner presentations in all five. Mixed still fell short of 48. On 52M seed 2, Mixed increased earlier completion from 6 to 62 but on new pairs from 0 to just 10. Stories alone got 13. Mixed had zero wrong owner activations and zero groups passing all crossed comparisons. The small and large parents differ in more than width.

These numbers compare the 32-coordinate inputs to the reader. No recurrent parent executes during this part of the test. [PINMAP](PINMAP.md) checks whether those contacts alone can explain the apparent parent difference.
