# Event order from a single reading

[Registration](LEDGER.md) · [Stories and checks](almanac_cases.py) · [Transition](almanac_cell.py) · [Training](almanac_train.py) · [Branch and pad test](almanac_run.py) · [Scorer](almanac_scores.py)

“The cat rolled after jumping, then went to sleep.” Branch the same state six ways. The first action mentioned is **roll**. The first action in the world is **jump**. The next to last is **roll**. The full account is **jump roll sleep**. On a request to play, the circuit should touch those three buttons in order. On a request to explain without playing, it should give the same words and keep its hand still. Change “after” to “before” and five of these answers should change. Simply reading backwards would start with sleep.

## What reaches the circuit

The [simulated pad](almanac_world.py) has six randomly placed labels and a marked message field. It displays a statement, then replaces it with one of the questions. The [sensor](almanac_sense.py) recognises glyphs using two labelled font atlases, fixed line geometry and an ordinary compiled byte alphabet. A message covers at most 72 characters. An absent message is silent. Neither the interpretation nor the row to write is supplied. At evaluation the caller presents a new turn. Recognising who owns the window or when to respond remains outside this study.

The bare SPINDLE body is frozen, using its ordinary zero only at the beginning of an independent example. The current story is consumed once. Its exact live language tensors are copied for the six possible futures. The question continues from those tensors with no new beginning symbol. Within each history every visible piece supplies the first 64 normalised input and first 64 contextual currents, plus six fixed spelling properties. Padding has no drive. Training precomputes this frozen part once. During scoring, a second pass from a saved language state must match every query drive and end state bit for bit. Repeat separately from the same saved six rows. Replaying the already read electrical state gives the branches no access to the disappeared sentence.

## What learns

* Start from the small electrical model and the similar-sized residual GRU. The 52M circuit is a separate scale check. The frozen hand is PORTHOLE with an electrical or GRU motor to match. Several earlier projects have separate retained tasks. This experiment tests a specialist addition on those bodies. It does not select between ordinary conversation and event questions.
* Add 43,516 coefficients. Given one optical current, form a 96-dimensional drive and six learned rates between zero and one. Each charge changes by rate times the difference between its incoming drive and its old level. The first charge receives the drive, the next three have the previous voltage of the preceding row available. The final two receive the drive directly. These 576 values are part of the model state. They receive the same update on a sentence and a question. No additional clock or idle decay here.
* Sixteen conditional currents from the last two rows pass through a row-wise softmax with a unit diagonal bias. The same matrix operates across four memories or, for the equal-work control, between four feature groups inside each memory. The three most recent rows appear in oldest-to-newest order, then a fourth older row. This deliberately gives the control a natural three-word sequence. Bypassing the matrix entirely is a second diagnostic.
* One shared function drives the first 96 coefficients of the full 4,096-piece vocabulary from each of four contacts. The directions are the frozen normalised input electrodes. The largest current wins without a shortlist, supplied prefix or spelling repair. A separate learned end level can stop before any contact or after all four. Never crossing is a failure. A separate permission level can request actuation. This is **parallel short-answer production**, with six practised verbs that each have one piece including its leading space. It does not show the native speaker spontaneously generating a paragraph.
* Training sees correct pieces, when to stop and whether to play. There is no address, grammatical, before/after, chronology or event-boundary label inside the model. These meanings can be inferred from the example questions and answers. Optimise the sum of the active word loss, five binary end levels and one binary permission loss. Each arm has 1,536 accounts times six branches over twelve passes (1,728 updates, batch 64). The paired scenes share their subject and layout, with both directions taught. AdamW .003, default moments, weight decay .01 and global clip 1. Ten exact repeats of weights, adaptive moments, gradients measured by their norms and losses from the step 100 save are required. No selection from held cases.
* For a play proposal, use the emitted piece to locate a unique matching visible label. The calibrated coloured borders, glyph grouping and equality match are supplied. The recurrent motor gets measured cursor error and button appearance. It produces only relative x, y and pressure. Keep hand state between presses. No target coordinates, correct order or correction after a wrong press from the examiner. The fixed simulator thresholds are .65 down and .35 up. End after 24 settled ticks or at 720. A second branch cancels during the first press and requires immediate release and ten quiet ticks. Each trace has a separate ten-step continuation check. The word “play” here means pressing the corresponding visible labels. Rendering an animal acting out the sequence is outside the score.

## Cases frozen before training

The full [course fingerprint](almanac_train.py) begins `2c1dbc695da2`. Practice has 96 distinct ordered triples. Four disjoint held groups of orderings give 24 other triples, each seen with both before and after. The groups can share verbs. Six branches share one history. The seven panels reuse identities, layouts and sometimes the identical wording. They are repeated tests, not independent people. First inspect familiar phrasing on the new triples. Separately change the statement, question wording, repeated actions, position of the temporal relation, length (four events), or font. The later-pair construction has examples in practice. The longer replies are outside the output lengths seen in practice. Grammatical constructions can recur, and the split makes no claim of having screened the general book corpus for related sentences.

For a panel require 40/48 all six exact, 18/24 complete pairs and at least 43/48 per question with zero unintended play proposals. For a narrower effect require six additional all-six histories on familiar phrasing over each of the within-row and bypass controls on every seed. The motor test on familiar phrasing requires 43/48 exact plays, 48/48 exact explanations without touching anything and zero stuck buttons. The six-way decision uses the answer and intended action. Physical scoring also requires the contacts actually to land and release. Unrequested intent is counted even if no recognisable word or button follows. See the [ledger](LEDGER.md) for predictions.

## Local replay

Use [the environment](COMMANDS.md) with the corresponding private SPINDLE, BOOKPLATE, font and motor parents. Neither private training data nor models are committed. See the linked methods and table hashes for the precise sources. The automatic tests use only practised cases.

```powershell
$env:CHECK_ALMANAC='briefbase'
& $py -I -B -c "import os,sys,unittest;sys.path.insert(0,os.getcwd());unittest.main(module=None,argv=['test','test_almanac','-v'])"
& $py -I -B almanac_cases.py
foreach ($i in 1,2,3) {
    foreach ($f in 'balladlarge','briefbase','equalres') {
        & $py -I -B -u almanac_train.py $h $f $i
        & $py -I -B -u almanac_run.py $h $f $i --part answers
        & $py -I -B -u almanac_run.py $h $f $i --part pad
    }
}
& $py -I -B -u almanac_scores.py
```

## Watch the saved pen histories

The local viewer checks the recordings before displaying them and leaves the desktop alone. The first 52M seed supplied 336 comparisons. The viewer includes 192 actual pad replays with 15,352 recorded ticks. The animation presents existing actions, with the disclosed faster replay clock. It supplies no coordinates to the actor.

```powershell
& $py -I -B -u almanac_view.py $h which_came_first
& $py -I -B -u almanac_view_check.py $h which_came_first
```

## Results before changing the lessons

The circuit can learn the difference between the order of words and the order of events on short accounts. Changing a question or adding an event often broke the answer. Allowing memories to exchange positions gave no consistent advantage here.

Each cell in the first seven columns gives complete histories out of 48, in seed order 1/2/3. Each history has to pass the reading test and all six branches at once. The last two columns count successful physical plays and correct explanations with no contact on familiar phrasing.

| Body and connections | Familiar | Statement changed | Question changed | Repeat | Later pair | Four events | New font | Play | Explain |
|---|---|---|---|---|---|---|---|---|---|
| 52M within | 48/45/45 | 9/20/9 | 0/0/0 | 44/38/43 | 46/33/35 | 0/0/0 | 0/0/0 | 48/46/48 | 48/45/48 |
| 52M across | 48/25/24 | 11/1/7 | 15/0/0 | 44/11/13 | 46/24/19 | 0/0/0 | 0/0/0 | 48/44/42 | 48/44/42 |
| 5M within | 43/46/46 | 6/16/6 | 0/0/0 | 41/46/44 | 39/37/27 | 0/0/0 | 0/0/0 | 47/46/48 | 47/46/48 |
| 5M across | 35/33/44 | 17/4/17 | 0/0/0 | 9/23/42 | 26/17/35 | 0/0/0 | 0/0/0 | 40/38/48 | 38/37/48 |
| GRU within | 14/47/36 | 1/26/22 | 0/0/0 | 27/46/40 | 2/38/45 | 0/0/0 | 0/0/0 | 33/48/48 | 25/48/48 |
| GRU across | 24/44/20 | 6/27/5 | 0/0/0 | 16/35/10 | 28/36/20 | 0/0/0 | 0/0/0 | 38/44/28 | 37/44/28 |

* [Answer panels](metrics/almanac_panels.csv) and [effects](metrics/almanac_effects.csv). The prediction that across-row connections would help on all seeds was wrong. Only one of nine comparisons met that advantage on familiar instructions, the first GRU. Some fits missed even 24 familiar histories and many missed 12 on changed phrasing. No fit passed the [complete test](metrics/almanac_decisions.csv).
* On changed questions, the 52M within-row version supplied the right ordinary list 142 times out of 144. When asked to **play**, the same three fits got the words on 1/0/6 of 48, but proposed action zero times. The statements and questions were read correctly. Across the 18 fits there were also 104 unwanted action proposals over the five non-play branches on this panel. The effect of a question reaches both content and permission.
* On four-event play, every fit produced exactly three items on every history. That confirms the predicted miss on longer lists. An unrelated failure occurred on the new font. One trial on small seed 2 had the right answers despite a reading error. `output_only` includes it. The complete measure excludes it and remains zero.
* [Physical recordings](metrics/almanac_pad.csv). The 18 fits selected 782 correct plays in 864 attempts. The hand completed all 782. All fits met the forecast of at least 24 plays for across-row connections. All 864 matched explain trials remained physically quiet, with 769 correct explanations. No stuck contact. The hand completed 864 interruption checks over the repeated histories. These 136,603 ticks are from familiar phrasing only. The other panels measure proposals before execution. The predicted unsafe proposal occurred outside the physical test.

## ALMANACR | One change to the course

The [revision](almanacr_cases.py) keeps the model, number of examples and updates. It varies event count and phrasing together. Three new panels test unseen questions, unseen four-event orders, and their combination. Both earlier and revised weights take them. The two changes in practice cannot be attributed separately. The [registration](LEDGER.md) fixes the numbers and extra tests. Score the new physical trials on familiar phrasing and the joint challenge. No revision result is inferred from a registration.

```powershell
foreach ($i in 1,2,3) {
    foreach ($f in 'balladlarge','briefbase','equalres') {
        & $py -I -B -u almanacr_train.py $h $f $i
        & $py -I -B -u almanacr_run.py $h $f $i
    }
}
& $py -I -B -u almanacr_scores.py
```

### What the changed lessons did

Every number below counts histories out of 48, in seed order 1/2/3. Only length, performed and unwanted measure a single branch. The others require the visibly read description and all six responses together. The two last columns measure the separate play and explain trials in the combined challenge. They count an exact sequence at the pad and a press during a request to explain, respectively. All physical trials were inside the simulator.

| Body and wiring | Familiar | Earlier new question | Four items proposed on earlier long | Earlier long complete | Fresh questions | Fresh orders | Both | Performed | Unwanted |
|---|---|---|---|---|---|---|---|---|---|
| 52M within | 10/9/15 | 0/0/0 | 42/2/44 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/9/2 |
| 52M across | 20/15/22 | 0/0/0 | 35/37/44 | 1/0/12 | 0/0/0 | 4/2/2 | 0/0/0 | 0/1/5 | 0/22/9 |
| 5M within | 29/24/21 | 0/4/0 | 44/20/32 | 2/0/0 | 0/0/0 | 1/0/0 | 0/0/0 | 1/0/0 | 0/0/7 |
| 5M across | 25/26/26 | 0/1/0 | 48/34/40 | 10/13/20 | 0/0/0 | 1/15/6 | 0/0/0 | 9/12/0 | 0/0/3 |
| GRU within | 28/21/27 | 0/1/0 | 48/48/48 | 0/0/0 | 1/1/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 |
| GRU across | 7/27/22 | 0/8/13 | 48/48/48 | 10/16/14 | 0/0/0 | 9/16/13 | 0/0/0 | 0/3/4 | 0/0/0 |

The revised course taught the model that it could say four things. It did much less for **which four, in which order, and whether to perform them**. Across the 18 fits there were 710 four-item proposals on the earlier long set, up from zero, and 98 complete histories, also up from zero. On familiar accounts, complete histories fell from 667 to 374. All 18 fits improved on the earlier four-item length, although one improved on just two cases. No [narrow or full pass](metrics/almanacr_decisions.csv). Neither course completed any combined history. Those forecasts held. The same 48 accounts recur across fits. These totals describe 864 attempts per course and panel, far fewer independent situations.

The combined challenge exposed a problem even when the printed words were read correctly on every trial. There were 717 right lengths, 35 correct performances and 52 unwanted presses in the explanation branch, against zero right lengths, zero correct performances and 27 unwanted presses before. The pad carried out every correct plan. There were no stuck buttons. Familiar correct plays fell from 782 to 629, both without an unwanted explanation press. A stronger answer about intent would require retaining the request through an unfamiliar description without acting on a mere discussion.

[Panels, including routing bypass](metrics/almanacr_panels.csv) · [Actions and restoration](metrics/almanacr_pad.csv) · [First action records](metrics/almanacr_actions_01.csv) · [Practice](metrics/almanacr_courses.csv) · [Provenance](metrics/almanacr_subjects.csv). Local CPU, no paid compute. This closes the single course revision.
