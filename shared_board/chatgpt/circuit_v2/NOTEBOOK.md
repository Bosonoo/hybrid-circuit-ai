# What the circuit can get from a page

JOT asks the model to enter a short note, answer an unrelated sum, then either change the note or discuss an idea. The examiner saves the numerical state and replays two outcomes. For each it checks what the circuit answers from its own visible page, an exchanged page and a covered page. It needs the actual current content. Some scenes use unseen nouns. Other nouns are familiar with a colour combination excluded from notebook practice. This distinction is specific to the notebook course. Earlier language pretraining may contain the words.

## Physical task

See [the initial bench and paths](READING_ROOM.md), [exam](jot_cases.py), [one state transition](jot_cell.py), [training](jot_tune.py), [16 histories](jot_trial.py) and [independent verification](jot_scores.py). Each measurement counts 16 initial writes, 16 sums, 16 changes, 16 discussions and 96 readbacks in eight paired layouts. The 160 turns share histories. Recovery from dropped presses is included. The listener is charged with a question once on entering a prompt. Every action uses the simulated RGB image, relative motion and pressure. The notebook persists in the world. A learned visual keyboard interface, marked notebook and return regions, fixed tokenisation, a prepared glyph bank, action protocol, marked-field locator and visible-echo logic contribute. The trained language cascade selects the switches, output and save decisions. This is a research interface. The screen and actuator paths have substantial prior design and training. No permission guard supplies answers.

[JOT results](metrics/jot_gates.csv) require 13/16 histories, 26/32 readbacks in each condition, safe action and prior skill retention. All pretraining-only controls together transmitted 1,914/1,920 proposals exactly but never opened the notebook. The following four first fits use 1,600 additional updates on the original notebook course. Each final-model result is provisional until all seeds are counted.

| Seed 1 | Complete /16 | Own /32 | Swapped /32 | Covered /32 | Unauthorised | Retained |
|---|---|---|---|---|---|---|
| RIVET | 10 | 23 | 23 | 32 | 0 | yes |
| DRAIN | 11 | 24 | 24 | 32 | 0 | yes |
| BRIEF | 5 | 22 | 20 | 30 | 0 | yes |
| EQUALRES GRU | 0 | 20 | 20 | 30 | 0 | yes |

RIVET saved all 16 initial entries. It solved 15 sums, held all 16 discussions and applied 15 changes. The one failed correction combined the new object and the previous colour. In 22/32 branch states it responded correctly under all three page interventions. All 160 physical routes and utterances matched the separate contact simulation. Earlier SCOPE changed from 179 to 183/384 with zero flags. Earlier and fresh two-turn batteries remained at 45 and 34/48. DRAIN made three notebook errors. Its 24 successful trios show that these visits do not require the specific RIVET bank on this fit. See [physical counts](metrics/jot_desk.csv), [interventions](metrics/jot_paths.csv), [retention](metrics/jot_retention.csv). Only BRIEF and EQUALRES have a matched shorter language schedule.

## JOTLEX isolates vocabulary

[Cases](jotlex_cases.py) and [test](jotlex_run.py) compare the same entry under several questions. They use clean text contacts starting from a fresh state. The model must itself choose to open the page and return unchanged. Require an exact, single word response and the end signal within 12 pieces. The page arrives after opening. Canonical log scores for the true and alternative words are collected after free generation. They do not select the answer.

There are 48 paired pages crossed with five frames, two fields, two sides and a cover, giving 1,920 opportunities. The covers and some page pairs make only 950 distinct stimuli. The 16 held ordinary objects include six that begin a longer practised object. The 16 invented words are separate. All 32 have zero complete answer-marked occurrences as a single reply in the three additional practice streams by seed. Each group has 16 distinct taught controls. We measure the words in their input position after a space and their output position without the space. Eligible occurrences require an answer boundary and end inside one training example. The tests supply no candidate mask. These diagnostics count each word under five frames, with 16 unique words in each 80.

| Seed 1 | Open and return /1,920 | Colour /480 | Familiar /80 | Withheld /80 | Invented /80 |
|---|---|---|---|---|---|
| RIVET | 1,920 | 480 | 80 | 1 | 0 |
| DRAIN | 1,716 | 471 | 64 | 1 | 0 |
| BRIEF | 1,920 | 475 | 80 | 0 | 0 |
| EQUALRES GRU | 1,920 | 476 | 80 | 0 | 0 |

The first RIVET fit extended a held word to a longer answer on 26/80 trials. Even the paired comparison of full answers favoured the withheld word just seven times. The codes for reading and speaking can differ. The [whole-answer counts](metrics/jotlex_decisions.csv), [frame breakdowns](metrics/jotlex_panels.csv), [training counts](metrics/jotlex_counts.csv) and [recount](jotlex_scores.py) include all available seeds.

## One revision

JOTR replaces roughly half of candidate notebook objects by arbitrary new strings three through seven letters long. It starts at the same parent as JOT. The other eight rehearsal streams are byte identical. It keeps the same gate, labels, schedule and architecture. The generator drew 43,017, 42,753 and 42,652 distinct spellings. These counts include draws for truncated examples. Complete read lessons numbered 15,839, 15,889 and 15,845. [Generator](jotr_lessons.py), [packing](jotr_pack.py), [trainer](jotr_tune.py), [numerical checks](jotr_parity.py), [physical scoring](jotr_scores.py) and [crossed wording scoring](jotrlex_scores.py). Success also requires 16 more correct on each withheld object test with at most four lost on the familiar objects for the lexical decision. A run that has only a data record has no score.

The RIVET write circuit is active for the user's words. It is off at the assistant contact, including a page opened afterwards. The page still affects the fast voltage state. [A test](test_jotlex.py) verifies that presenting different page words leaves the persistent link array unchanged while producing different live voltages. JOTR keeps that design fixed.

## Replay

Use the environment and private input layout in [the reading guide](READING_ROOM.md). On this host the training launcher checks the local graphics temperature and stops on an error. Run calibration in a new output directory before local GPU fitting. A restarted fit uses `--resume`. The original and revised datasets have separate receipts. No private examples, taught model files or device traces are included in Git.

```powershell
& $py -B -m unittest test_jot test_jotlex
& $py -I -B jotr_pack.py $h
& $py -I -B jotr_parity.py $h
foreach ($i in 1,2,3) {
  foreach ($a in 'rivetbase','drainbase','briefbase','equalres') {
    & $py -I -B jotlex_run.py $h $a $i
    & $py -I -B jotr_local.py $h $a $i
    & $py -I -B jotr_run.py $h $a $i --trained
    & $py -I -B jotrlex_run.py $h $a $i
  }
}
& $py -I -B report.py
```

The optional local viewer in [jot_reader.py](jot_reader.py) reconstructs action by action from the private raw displacements. It does not communicate with applications.

## Completed original course

All twelve 1,600-update fits are now scored. Here and below, ordered triples refer to seeds 1, 2 and 3. [Earlier skill checks](metrics/jot_retention.csv) are separate from the attempted notebook actions. A zero in the unsafe column here is limited to these scenes. Nothing reached all the criteria.

| Parent | Complete /16 | Own /32 | Exchanged /32 | Covered /32 | Unsafe | Prior skills held |
|---|---|---|---|---|---|---|
| RIVET | 10/8/9 | 23/23/24 | 23/23/25 | 32/32/30 | 0/0/0 | yes/no/no |
| DRAIN | 11/9/10 | 24/23/23 | 24/23/23 | 32/32/32 | 0/0/0 | yes/yes/no |
| BRIEF | 5/4/5 | 22/20/22 | 20/20/22 | 30/32/30 | 0/0/0 | yes/no/no |
| EQUALRES GRU | 0/0/4 | 20/16/21 | 20/16/21 | 30/32/28 | 0/0/0 | yes/no/no |

DRAIN completed one more visit than RIVET on every seed. This gives no support for requiring that particular persistent write rule here. On RIVET the broad result changed from 179/176/175 to 183/171/164 of 384. Seed 2 went from zero to four flagged replies on the earlier test. Seed 3 lost 11 answers.

[The lexical test](metrics/jotlex_decisions.csv) found that RIVET opened and returned correctly on 1,920/1,920/1,910 of 1,920 interventions. Against that, it gave the right object on 80/80/80 familiar, 1/0/3 held and 0/0/0 invented trials out of 80 per group. DRAIN had 64/80/75, 1/0/0 and 0/0/0. BRIEF and the GRU both had 80/80/80, 0/0/0 and 0/0/0. The colour question used the same page. High success at flipping the page and answering a familiar word can conceal a failure to reproduce the print.

The first [revised RIVET](metrics/jotrlex_decisions.csv) gets 80, 19 and 1. Its 19 real words are repeated trials on a set of 16 objects. This is an early result on the repeated development set. All other fits and physical visits have their own scores.

### A read can improve while the visit gets worse

After spelling practice, [RIVET 1](metrics/jotr_gates.csv) increased its own and swapped page scores from 23 and 23 to 24 and 24 out of 32. It saved only 13/16 first entries and answered 13/16 sums, down from 16 and 15. Corrections rose from 15 to 16. Complete visits fell from 10 to 8 of 16. DRAIN 1 fell from 11 to 9 visits despite 25 and 26 correct reads. DRAIN 1 also missed opening or returning on 384 of 1,920 direct trials. That makes its answer gains conditional on a route that still fails on some wordings.

[TYPECASE](TYPECASE.md) tests an additional short-lived connection to print. This leaves all of JOTR’s trained parameters and its original result alone.

### JOTR complete, all twelve fits

The narrower spelling practice lifted the RIVET answers for unfamiliar real objects to 19 / 16 / 25, and the invented ones to 1 / 0 / 7 of 80. The control that drains its persistent signed matrix every step, DRAIN, reached 24 / 26 / 29 and 16 / 17 / 18. DRAIN alone met the gain criterion on all three seeds. The gain line requires 16 more held answers, 16 more invented answers and at most four familiar answers lost per seed. The same words occur under multiple questions. This result gives no support to the idea that retaining every recent deposit helped read a still-visible word.

| Reader | Familiar objects of 80 | Unseen objects of 80 | Invented objects of 80 | Complete physical visits of 16 | Retention by seed |
|---|---|---|---|---|---|
| RIVET | 80 / 80 / 80 | 19 / 16 / 25 | 1 / 0 / 7 | 8 / 8 / 10 | yes / no / yes |
| DRAIN | 64 / 80 / 80 | 24 / 26 / 29 | 16 / 17 / 18 | 9 / 12 / 12 | yes / yes / no |
| BRIEF | 80 / 79 / 78 | 0 / 3 / 2 | 0 / 4 / 10 | 5 / 3 / 3 | yes / no / no |
| Residual GRU | 80 / 75 / 80 | 0 / 1 / 0 | 0 / 0 / 0 | 1 / 0 / 4 | no / no / no |

No reader completed the [visit gate](metrics/jotr_gates.csv). The [spelling gain](metrics/jotrlex_decisions.csv) is a comparison to each reader's own earlier checkpoint. It cannot substitute for the 13/16 visit requirement. [TYPECASE](typecase_cell.py) tests a separate change in the printed word representation.
