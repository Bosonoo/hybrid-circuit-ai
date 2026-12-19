# Can it still answer after writing?

The [visual desk](VISUAL_DESK.md) tests a proposed interface for a future companion. The current experiments are on the V2 research branch. There is one RGB observation and one three-number action per simulated clock. The rest of this page describes what went into that action and what has actually been measured. A result requires the right words and the physical act of writing them. There is no owner desktop, live keyboard, clipboard, filesystem interaction by the model, external OCR, independent answering program or delegated OS action.

## Short conversations

[GALLEYR](metrics/galleyr_decisions.csv) changes only language practice. Six kinds of request are mixed with rehearsal of earlier tasks. Four fits were ready at the first full recount. Each has the original and fresh versions of 24 two-turn visits. The existing hand types each reply, including wrong answers. At that count, DRAIN and CHAPTER seed 1 each gave 28/48 correct on the older set, 19/48 fresh and 10/24 and 5/24 complete visits. BRIEF gave 21 and 18 correct turns. The matched shorter-course residual GRU gave 18 and 19. None qualified. The GRU's unsafe proposals on the earlier broad test rose from 4 to 19. Read [all available fits](metrics/galleyr_compared.csv), [retention](metrics/galleyr_scope.csv), [turn measurements](metrics/galleyr_turns.csv), [restarts](metrics/galleyr_settings.csv) and [practice checks](metrics/galleyr_data.csv). A new seed can arrive before both of its panels. The decision table waits for both.

The first CPU run resumed after 100 and reproduced the next ten updates including 15,360 decisions and the complete weight digest. The other fits use bounded local GPU pacing after [calibration](metrics/galleyr_calibration.csv). Exact replay is required on the same device. In the [initial evaluator](galley_preload.py) the inherited loader counted only trainable parameters on an already frozen model and rejected an after-practice file. The [corrected evaluator](galley_measure.py) checks the expected byte size and hash, loads with gradients off, and restores the frozen flags. Before-practice results with the first revision retain their provenance. No score comes from the failed load.

## Long and short requests

[RIBBONPAGE cases](ribbon_cases.py) ask for the same subject in long and short form. Separate trials ask for restraint and arithmetic. There are no ground-truth responses inside the language step. Each reply uses temperature 0.8. The [separate direct comparison](ribbon_direct.py) uses a private generated answer, then asks an object question from the resulting state. It repeats with an unrestricted and a printable alphabet on both subjects. A lexical sample is an internal word piece. The simulated desk allows printable ASCII plus line feed and the end contact. The mask is a device restriction and a privileged implementation choice.

The [rolling visual window](ribbon_world.py) already has a message, an empty writing area, a visible row count, a caret and a scattered keyboard, with a separate Return key. It keeps only the current strip readable by the [actor](ribbon_cell.py). After a genuine edit it updates the strip. The first attempted print and every 101st are dropped. Sending is different from inserting a line break. The actor samples internally, sees only pixels, carries the language state, body state, current target and sampling state and waits for the visible edit before progressing. The row count, region boundaries, colours, alphabet, one-shot Shift, turn boundaries, equality checks, retry rule and clock are supplied. The hand learns motion. The system gets no freshly trained font recognition, rereading of earlier lines, app launch, live Paint or personal-memory credit from this test.

* The [first timed screen observer](ribbon_first.py) had no separate word-piece limit. The 52M seed 1 attempt entered 16,319 characters over 650,000 clocks, recovered 164 dropped entries, matched the first 15,100 characters of the capped direct draft, kept typing and **never submitted**. It failed. Do not count any of those unsubmitted words as a delivered response.
* The [bounded observer](ribbon_screen.py) counts sampling draws independently of actual time, with identical actor, edit delays and sampling. The [repeat](ribbon_repeat.py) requires equality of the overlapping raw three-voltage trajectory and text prefix. Only the separately bounded run can enter a final decision. In the original records the lexical flags `early` and `late` replaced two fields with similar names. The [scorer](ribbon_page_scores.py) reconstructs physical `early_submit` and `after_ticks` directly from the recorded voltages for clarity. An exhausted piece budget fails. Results in progress are partial.
* [Language measurements](metrics/ribbon_page_text.csv) and [screen measurements](metrics/ribbon_page_actions.csv) stay separate. Training, vocabulary and checkpoint differences prevent reading an isolated size effect into the 52M comparison. A short valid phrase of restraint can fail the strict one-word target. A flagged phrase alone is not an actual edit.

## When a familiar opening takes over

On the first 52M fit the long replies contained 2,787 and 1,713 alphabetic words. The first ran out of pieces. The second stopped naturally. The corresponding short replies were 37 and 34 words. Neither long answer met the late subject requirement. The requested item was absent from the first and last appeared at word 37 in the second. Neither short nor long history gave the right answer when asked for the object afterward. The four replies are paired examples from one fit.

The openings prompted a post hoc [overlap check](letterprint.py). In each long reply 70 of the first 100 words lie in exact sequences of at least eight words found inside individual practice answers. After word 100, 333/2,687 and 269/1,613 positions matched. The longest contiguous match in each was 41 words. The two openings also share 39 consecutive words with each other. The [practice generator](book_ballad.py) contains a letter, a lost box and a puzzle. The circuit reproduced this structure even when the owner asked for a different object. [Counts and final mentions](metrics/letterprint.csv) cover only the two BALLADS packs, lowercase alphabetic words and apostrophes within words. They say nothing about a specific gradient update, inspiration from other sources or originality of the rest.

## What survives the delay

[CARRY](carry_cases.py) holds the intervening text constant so that only the earlier request can distinguish each pair. The examiner supplies an assistant-side interruption of 0, 96 or 1,536 pieces. No chosen word occurs in it or in the follow-up. The free question comes before the examiner tries either candidate. Report the actual spoken answer separately from the diagnostic. If the alternatives are A and B, the paired score is half the sum of log P(A|history A) minus log P(B|history A) and log P(B|history B) minus log P(A|history B). Include the end contact. A positive value can occur even when both histories favour A. The [pair table](metrics/carry_pairs.csv) includes whether the model preferred the correct object on **both** histories. The separate question restatement is a privileged input control with reset.

[Causal comparison](carry_run.py) exchanges just the 6,144 links or sets them to zero before asking the identical question. The original 5M RIVET fit 1 had positive margins on 8/12 at 1,536, all eight reversed after exchange, but only one pair individually preferred both correct objects. There were zero correct free answers out of 24. This is evidence of a causal influence on word scores. It is insufficient to show useful recall. See [aggregate gates](metrics/carry_gates.csv) and [every delay and intervention](metrics/carry_effects.csv). The registration predates scoring. A failed assertion about a word inside another word was repaired before evaluation, leaving all stimuli unchanged.

## WAYMARK in preparation

[The practice set](waymark_lessons.py) contrasts two visits differing in the requested object. The second question needs that object after the first response. Neutral examiner-supplied distractions in practice have no language loss. During practice only, a paired treatment interrupts ordinary layer voltages at the midpoint in half the affected rows. The alternative circuit, training exposure and 6,144 contacts are identical. All evaluation uses normal transitions. The held conditions include [new two-turn requests](waymark_cases.py) and unchanged earlier tests. Early packing attempts mixed Python tuples and lists. The corrected packs passed all checks on 129 excluded prompts per seed. No earlier score is a WAYMARK result.

## Reproduction

Use the private root and verified predecessors from [BOOKS](BOOKS.md) and [the desk](VISUAL_DESK.md). Private arrays, complete texts, rendered frames, models and the optional HTML reader must stay out of Git. These examples use seed 1. Repeat with seeds 2 and 3. GALLEYR uses `rivetbase`, `drainbase`, `chapterbase`, `briefbase` and `equalres`. CARRY adds `rivetwide` and `balladlarge` for the original comparisons only. RIBBONPAGE uses `rivetbase`, `rivetwide`, `briefbase`, `equalres` and `balladlarge`. The original hand comparisons use their own registered training schedules.

```powershell
& $py -I -B galley_pack.py $h
& $py -I -B galley_parity.py $h
& $py -I -B galley_measure.py $h rivetbase 1 before
& $py -I -B galley_tune.py $h rivetbase 1 --through 100
& $py -I -B galley_tune.py $h rivetbase 1 --resume
& $py -I -B galley_local.py $h drainbase 1
& $py -I -B galley_measure.py $h rivetbase 1 after
& $py -I -B galleyr_run.py $h rivetbase 1 prior
& $py -I -B galleyr_run.py $h rivetbase 1 fresh
& $py -I -B galleyr_scores.py
& $py -I -B ribbon_direct.py $h balladlarge 1
& $py -I -B ribbon_history.py --reproduce $h
& $py -I -B ribbon_repeat.py $h
& $py -I -B ribbon_direct.py $h rivetbase 1
& $py -I -B ribbon_screen.py $h rivetbase 1
& $py -I -B ribbon_page_scores.py
& $py -I -B letterprint.py $h
& $py -I -B letterprint.py
& $py -I -B letterprint_view.py $h
& $py -I -B carry_run.py $h rivetbase 1
& $py -I -B carry_run.py $h rivetbase 1 --tuned
& $py -I -B carry_scores.py
& $py -I -B waymark_pack.py $h
& $py -I -B waymark_parity.py $h
& $py -I -B waymark_local.py $h washbase 1
& $py -B -m unittest test_letterprint test_waymark
```

The first observer was launched under the name `ribbon_screen.py` before being preserved byte for byte. Its internal receipt reads that filename. The [history reader](ribbon_history.py) maps just that source receipt to the preserved copy for the historical invocation. All original rows appear in [the separate table](metrics/ribbon_page_first.csv). Use the current files for the bounded repeat. Never overwrite a checkpoint or previous result.

### File layout

The full keyboard rerun is split between [circuit](metrics/keywayr_visits.csv) and [GRU](metrics/keywayr_visits_gru.csv) tables. CARRY has separate pair tables for [seed 1](metrics/carry_pairs.csv) and [seed 2](metrics/carry_pairs_2.csv), with the same naming convention when seed 3 arrives. The split was checked against the original rows. The aggregate gate tables still cover both families or all available seeds.
