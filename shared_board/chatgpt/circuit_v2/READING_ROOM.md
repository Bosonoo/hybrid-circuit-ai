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

## WAYMARK design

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

## All three 52M fits on the same instructions

These are private **direct** replies under the printable alphabet. Numbers are alphabetic word counts. A dagger marks the 4,096-piece limit. A dot in the item column means that the requested word never appeared. [Positions and evidence hashes](metrics/letterprint.csv) and [all controls](metrics/ribbon_page_text.csv) allow a recount.

| Fit | Subject | Long | Short | Last item in long | First 100 long words in matching spans | Longest practice match | Longest match between long drafts of this fit |
|---|---|---:|---:|---:|---:|---:|---:|
| 1 | Lantern | 2,787† | 37 | · | 70 | 41 | 39 |
| 1 | Kite | 1,713 | 34 | 37 | 70 | 41 | 39 |
| 2 | Lantern | 2,840† | 37 | · | 35 | 27 | 13 |
| 2 | Kite | 949 | 32 | 949 | 55 | 39 | 13 |
| 3 | Lantern | 1,118 | 37 | · | 65 | 35 | 13 |
| 3 | Kite | 845 | 15 | 821 | 62 | 41 | 13 |

The long prompt produced many more words in all six comparisons. Three long replies crossed 1,200 words and only one of these came to an end. None passed the long test. Three short replies passed the simple word and length check. None of twelve follow-ups named the object as asked. All six restraint replies missed the exact response. One of six sums was right. These two prompts only compare six subject and fit combinations. They are too few to measure general ability. The first hundred word positions overlapped more with the selected practice material than the remaining positions in all six. This diagnostic followed inspection of the first fit.

### What the pointer actually did

The bounded first fit entered **15,100 characters** in 601,221 actions and recovered 152 deliberately lost entries. This is about 3 hours 20 minutes on a 20 ms simulated clock. Its three voltages matched the original run at every common tick. It left the document unsubmitted. The short request with identical key locations produced 190 characters in 7,299 ticks, recovered two entries and sent a 37-word answer. The other three attempted responses also matched the first observer's actions. After the failed long reply there was no physical follow-up. Read the [exact repeat](metrics/ribbon_repeat.csv) alongside the [timed run](metrics/ribbon_page_first.csv).

`& $py -I -B longhand.py $h` reconstructs a private offline replay of these two attempts with [the browser renderer](longhand_panel.py). The page is not part of the experiment input. It checks the stored controls, generated answers and actions, and reconstructs the accumulated reading copy as well as the 64-character active strip. The original simulator and browser returned matching RGB checksums at six instants on each tape including the first drop, midpoint and last frame. All playback uses the existing evidence. No live capture or device control. Generated replies, glyphs and replay stay outside the repository.

## JOT • actual notebook actions

[Cases](jot_cases.py), [the marked surface](jot_world.py), [model transition](jot_cell.py), [supervisor](jot_trial.py), [practice](jot_lessons.py) and [training](jot_tune.py). A one-line notebook starts empty behind a visible button. Only the actor can click it. The same on-screen keyboard enters the note or a reply. The coloured enter key saves in Notes and sends in Chat. The writing field needs a separate focus click. The model has contacts for visiting Notes, returning to Chat, saving and sending. It has to produce these choices. Its hand has learned how to aim, but the optical colours, one-shot Shift, common code for printed glyphs, field positions, transition checks and retry horizon were supplied. No operating system input.

There are 16 starting histories on eight layouts. Two members of each pair share geometry and timing. The opening request and a sum are followed by two continuations. One asks for a correction and the other forbids it. After restoring each state, the supervisor can exchange or cover only the notebook. A correct read has to visit the notebook, return and type the requested attribute. A history needs all its forks. A probe that supplies the sequence of internal contacts is only a motor feasibility check. Separate comparisons give a model the words directly and follow its own emitted actions without moving a hand.

Use the same private root and trained GALLEYR parents. These commands show the first seed. Repeat the last three with `drainbase`, `briefbase` and `equalres` and each seed. Only run the local GPU command after the calibration qualifies. Each fitted network's receipt identifies its exact predecessor and data.

```powershell
& $py -I -B test_jot.py
& $py -I -B test_jot.py --fixture $h
& $py -I -B jot_pack.py $h
& $py -I -B jot_parity.py $h
& $py -I -B jot_run.py $h rivetbase 1
& $py -I -B jot_local.py $h rivetbase 1
& $py -I -B jot_run.py $h rivetbase 1 --trained
```

The practice generator pairs short editing commands with actual desired device symbols. A visible page between the two page-boundary contacts carries no prediction loss. Empty and covered pages share a blank reading. The stored message includes an object and a colour. Successful production in this setting does not establish long-form planning or free navigation.

[Supplied output control](metrics/jot_fixture.csv) gave 48/48 turns for both hands on all three seeds. The 48 comprise six operations on the first member of each layout pair. These checks omit the independent choice of words and operations and the alternative hidden histories. Totals are 24,927 / 24,656 / 24,822 ticks for the circuit hand and 24,916 / 24,739 / 24,914 for the GRU hand.

## What the complete panels show

Fifteen [GALLEYR](metrics/galleyr_decisions.csv) fits finished at update 1,200. Each row below gives the three seeds in order. The same 24 two-turn visits are used on each seed in each panel. The second panel uses independently written requests.

| Model | Earlier turns /48 | Fresh turns /48 | Complete fresh visits /24 | SCOPE change out of 384 |
|---|---|---|---|---|
| RIVET | 45 / 47 / 46 | 34 / 35 / 32 | 12 / 11 / 10 | −8 / −11 / +24 |
| DRAIN | 28 / 29 / 23 | 19 / 24 / 19 | 5 / 8 / 4 | −3 / −25 / +6 |
| CHAPTER | 28 / 29 / 25 | 19 / 24 / 22 | 5 / 8 / 6 | −2 / −23 / +12 |
| BRIEF | 21 / 18 / 21 | 18 / 20 / 20 | 4 / 6 / 4 | +35 / +46 / +50 |
| EQUALRES | 18 / 16 / 24 | 19 / 18 / 16 | 4 / 4 / 4 | +43 / +45 / +48 |

RIVET typed exactly the text it intended on 288/288 opportunities. It answered 39/72 fresh follow-ups compared to 19/72 with the accumulating links drained. The fresh first and second answers add to 101/144. Both had to be right for a visit, which happened just 33/72 times. RIVET 1 lost 11 previously correct questions in the SCOPE asking category on net. Its aggregate loss was eight, just outside the permitted two percentage points. None passed the whole screen. The matched low-cost BRIEF and EQUALRES runs show why the raw SCOPE gain is insufficient. The latter picked up 15 / 17 / 29 extra risk flags. The previous language exposure of RIVET and EQUALRES was different. For matched conditions use [the comparisons](metrics/galleyr_compared.csv), [hazards and earlier skills](metrics/galleyr_retained.csv) and [joint successes](metrics/galleyr_devices.csv).

[CARRY](metrics/carry_gates.csv) evaluated 21 parents plus 15 GALLEYR continuations. At the longest controlled delay none produced even one exact free noun. These are repeat measurements on 24 questions, not 864 independent cases. Giving the question and earlier request again provided two exact answers in aggregate. When supplied both alternatives only for scoring, the correct one gained relative support in 282 of 432 pairs after the delay, and 300 with the restatement. On the three 5M RIVET parents the paired direction was correct 8 / 8 / 7 times out of 12. DRAIN gave 10 / 11 / 10. Exchanging the bank reversed 8 / 8 / 7 formerly positive RIVET preferences and zero DRAIN preferences. This establishes a causal contribution to a preference. It does not establish recall. [Exact probability and contact tests](metrics/carry_effects.csv) are separate from using the word spontaneously.

[RIBBONPAGE](metrics/ribbon_page_decisions.csv) completed all fifteen evaluations. 90 physical turns were assigned across the fits. Two follow-ups became impossible because the first long answers hit the cap. Of 88 actual attempts, 73 submitted cleanly and matched the direct answers, 15 hit a lexical limit, and only one clean delivery met the request. A model that stops before it has written enough can still deliver exactly what it thought. The [physical checks](metrics/ribbon_page_actions.csv) cover 3,020,118 ticks, 83,865 applied presses, 856 dropped edits and 856 retries. The two 5M and 18M RIVET sets both transmitted their long and short proposals on every seed. No model finished the combined test. The first 52M controlled long run would occupy 3 hours 20 minutes at a 20 ms clock. That estimate treats every simulated tick as real time. The recorded 1,089 seconds is the accelerated harness time on that run.

All 12 [JOT parents](metrics/jot_desk.csv) together transmitted 1,914/1,920 proposals exactly without a single trip to Notes. The denominator includes branches from the same saved state. No dedicated notebook lesson had occurred at that point. Six misses were on BRIEF seed 3. Sending a reply, even an appropriate reply on a simple arithmetic check, earns no note-use credit.

[REFRAIN](REFRAIN.md) changes the way a request reaches the writer. Transfer through the keyboard, free language, probability with supplied alternatives and actual use of a saved page have separate tables.

## WAYMARK and SPACEBAR results

Every trained model delivered all 24 proposals through the pointer exactly. The question is whether it knew the answer. Here are counts in seed order after the additional practice. One visit has two turns. The delayed test below uses a supplied continuation of 1,536 pieces independent of these physical visits.

| Fit | First answers /12 | Complete visits /12 | Free delayed answers /24 | Retention by seed |
|---|---|---|---|---|
| RIVET | 12, 12, 12 | 2, 2, 3 | 1, 0, 0 | yes, no, no |
| WASH | 12, 12, 11 | 3, 2, 4 | 2, 0, 4 | no, no, no |
| DRAIN | 9, 11, 10 | 0, 1, 2 | 0, 0, 0 | yes, no, no |
| CHAPTER | 10, 11, 10 | 1, 1, 2 | 0, 0, 0 | yes, no, no |
| BRIEF | 7, 6, 7 | 0, 0, 0 | 0, 0, 0 | yes, yes, no |
| EQUALRES GRU | 5, 5, 6 | 0, 0, 0 | 0, 0, 0 | yes, yes, no |

Zeroing short activity in half of the selected practice streams while keeping the stored conductances yielded 5 extra delayed answers across the three fits combined. I predicted 4 more **per fit**, and a free recall pass in at least one fit. Both predictions failed. WASH matched RIVET on the second seed and failed retention in all three. As predicted, the combined visit gate failed. Compare the [physical evidence](metrics/waymark_desk.csv), [delayed results](metrics/waymark_carry.csv), [earlier abilities](metrics/waymark_retention.csv) and [decisions](metrics/waymark_gates.csv). Only BRIEF and EQUALRES had matched shorter initial practice.

SPACEBAR compared object exposure, wording and the first-piece space without any updates. At the longest delay RIVET gave 0, 0, 2 answers for practised objects under a held question versus 1, 0, 0 held objects. My expected eight-answer gap failed. On held objects asking a practised question added zero, as expected. Including a space when comparing the two possibilities changed the count of positive paired margins from 10, 10, 12 to 10, 9, 12 out of 12. The predicted gain of two failed. WASH's 6, 4, 10 practised answers and 2, 0, 4 held answers suggest that exposure still matters. A forced ranking can favour the right word even while a free reply misses it. [All 396 panels](metrics/spacebar_panels.csv) and [comparisons](metrics/spacebar_comparisons.csv) include the original models.
