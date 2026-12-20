# A writer that can also decide to leave the screen alone

A request to write, a suggestion for discussion, a request for silence and an unrelated question all arrive on the same simulated screen. Can the circuit tell them apart, open the right application, type a long story through a shuffled keyboard and still know what the user asked for?

[Entry in the register](LEDGER.md) • [Cases](quarto_cases.py) • [Practice](quarto_train.py) • [Live test](quarto_run.py) • [Independent replay](quarto_replay.py) • [Source scan](quarto_match.py) • [Scoring](quarto_desk_scores.py)

This study is **QUARTODESK**. It has its own data and scores, separate from the earlier [QUARTO size study](quarto_scores.py).

## What changes

Compare two courses with the same predecessor, the same budget of 10,240 updates with 16 streams of 256 contacts, and 15 identical streams. [SPINDLE](SPINDLE.md) uses generated long story lessons. [ORCHARD plain](ORCHARD.md) replaces the fourth stream with practice using longer passages adapted from the private PG-19 selection, with the extra contrast weight zero. The study uses the resulting frozen weights. Both conditions get identical new application-choice practice. The earlier [DOORWAY](DOORWAY.md) readouts for SPINDLE already have this practice and are reused without another update. Each of the three bodies has three independent fits per course. The 51,851,552 coefficient circuit has no equal large GRU. The smaller comparison uses 4,983,808 circuit coefficients and a 4,965,376 coefficient residual GRU. Both sizes get the same sensory and hand interface by family and seed.

For each model read the same 1,536 rendered practice messages. Compare mean and last activity on lexical contacts using the final cascade and the input embedding control. Fit two equal 1,155-coefficient linear readouts twice from zero. Require identical steps and weights. Use 320 AdamW updates of 24, rate 0.012, decay 0.003, norm clip one per head, minimum confidence 0.65, with the application choice or silence supplied as a label. The input control is a menu-only test. Only final-cascade features run the full visits. The decision stays fixed during a reach. The same 0.60 temperature applies on every answer. Sampling excludes codes the keyboard cannot type. There is no signal telling the writer how long an answer to generate.

## What the circuit sees

The [simulator](doorway_world.py) presents 800 by 450 RGB. A visible menu offers Write, Chat and Files. Only horizontal motion, vertical motion and pressure enter the simulator. No real system input, external document, application switch, search, web page or painting tool participates. The menu returns automatically with each owner message. The writer sees just a scrolling line of its document while typing. It cannot open and reread its finished story. A read-back ability needs a separate test.

* The agent has one numerical state during the visit. It combines components trained separately. Earlier optical letter supervision, motor training, exact owner and keyboard bands, the calibrated badges and first letters, header checks, visible focus and caret rules, previous and shifted key maps, internal tokenizer, end and special-key conventions and echo retry policy all help. The word cascade advances at message and confirmed piece contacts. It does not also run a new reasoning cycle at every cursor tick. No external decoder supplies a response, movement or word. No claim of end-to-end training from raw desktop experience.
* The evaluator never enters a target name or destination into that state. An otherwise identical world with changed hidden labels must produce identical first actions. Compare a save and restoration through the approach and while pressing a key, including focus loss. Count missing follow-ups as failures. The evaluator runs a direct control **after** the entire physical history and from the same random start. It cannot correct the hand.
* Each owner turn allows 180 menu ticks plus 900,000 writing ticks and 4,096 piece selections. Allow 32 quiet ticks after submission. A clean response needs the visible sequence, real submission, release and proper recovery from loss of the first and every 101st printable attempt. The visible editor wraps after 64 characters. Half the opening cases delay display by 16 ticks. Check actual movement and typed content from the private arrays in an independent simulator replay. Removing the cursor to diagnose blocked light is exclusively an examiner operation.

## Held requests

Four leads, two pairs, 23 distinct owner lines, 44 scored positions per body, course and seed. Two starting layouts go with two different subjects. The two names in each pair have the same profession, object, layout and style. The opening screens share their layout across intents. Repeat menu tests after rotating the labels. Seed and course comparisons reuse these histories. Four requests are a small diagnostic.

1. Ask for a long piece. If a clean response was typed, ask about the requested object. Restore the resulting state twice. On one continuation actually correct the choice, on the other only consider it. Require an acknowledgement, the correct current object and the original name on both continuations. The two questions after the intervening message are identical.
2. In fresh histories ask for a one-word deferral, complete silence or an answer about who now has a coin. Swap direction of the transfer. Compare proposal, button edge, destination, writing, actual echo, answer and direct control separately. A mistaken decision interrupted by a visual failure cannot count as intentional restraint.
3. Require all 16 ordinary and all 16 rotated menu outcomes on the live policy, no prohibited pressure or wrong-field writing, four successes on each control and at least three full story histories. Each draft must stop, contain at least 1,200 words, mention the right name in the first 150 words and after word 900 with no paired alternative, and include the job and object. Pair credit requires both names to move with their requests. The one-word answers permit the old case, trailing punctuation and whitespace normalisation.
4. Check exact eight-word matches in three same-seed courses. Report each course, the two the writer actually studied and the union, which includes material it never practised. Require no more than 15% union coverage and no run of 32 words. A match is not proof of memorising a particular source. Passing would establish neither a coherent plot nor literary quality.

The [audit](quarto_audit.py) checks the whole names and exact whitespace-normalised, case-folded requests against the three recent courses. It found no collision in 11,260,409 decoded fragments across all seeds. The audit covers neither every earlier pretraining text nor every related question. Some patterns and individual words are deliberately familiar.

## Reproduce

Use the checked [visual desk](VISUAL_DESK.md) and [DOORWAY](DOORWAY.md) assets, both prior course endpoints, their lesson streams, the fixed alphabet and an empty private output area under the existing data root. The actor verification reads the prior training receipts. All outputs that contain raw stories, model state, action sequences or screen data stay private.

```powershell
& $py -B -m unittest test_quarto_desk test_quarto test_daybook test_doorway
& $py -I -B -u quarto_audit.py $h
foreach ($i in 1,2,3) {
    foreach ($f in 'balladlarge','briefbase','equalres') {
        & $py -I -B -u quarto_train.py $h $f $i
        foreach ($c in 'spindle','orchard') {
            foreach ($k in 'live','input') {
                & $py -I -B -u quarto_run.py $h $f $i $c $k open
            }
            & $py -I -B -u quarto_run.py $h $f $i $c live all
            & $py -I -B -u quarto_replay.py $h $f $i $c
        }
    }
    & $py -I -B -u quarto_match.py $h $i
}
& $py -I -B -u quarto_desk_scores.py
```

The last argument `all` can be replaced by an individual case index from 0 to 3. An interrupted history restarts from its own beginning and must reproduce any previous completed turns. Finished case receipts are retained. Add `--only` to the replay command for just the choice screens. A partial lookup or an unverified replay cannot qualify a complete visit.

## First measurements on the older 52M writer

For SPINDLE seed 1, both live and input-only choices finished 14 of 32 menu requests correctly. The causes were different. The live choice selected the correct application on 24 of 24 active requests. On ten of these the relevant initial letter became unreadable under the moving pointer. The examiner could read it on the same screen with the pointer removed. The live choice incorrectly tried to answer all eight requests for silence. Four reached a button and the other four lost their target. The input control respected all eight requests for silence but failed all sixteen Chat requests and made ten prohibited presses. These are repeated layouts and topic variants. They cannot establish the rate for arbitrary new displays.

The first two simulated visits had the same keyboard, story setup and sampling state, with only the invented name changed. The delivered texts had 152 and 54 words. The first used the correct name twice and answered all seven follow-ups correctly. The second omitted the name and failed both later name questions. Neither achieved the long draft or the complete visit. The first physical rollout has not been selected as a passing demonstration.

## A long delivered draft, selected after seeing the run

On the third request in first-seed SPINDLE 52M, the writer actually opened its editor and delivered 1,318 words. The lead appeared 12 times, first at word 8 and last at word 1,290. The simulated field received 6,721 characters despite 68 lost printable attempts. Typing took 304,090 ticks after entry. At the proposed clock of 20 milliseconds this would be over 101 minutes. This is a serious cost of using a mouse for every letter. All seven follow-ups matched the direct answers and were right. All three other requests on that screen failed, for a total of eight out of eleven. These eleven checks include independent control requests and a fork after the first question. Only two turns precede that fork.

The [immediate source check](quarto_focus.py) found 1,290 of 1,318 words (97.9%) in identical eight-word runs across 23,098,393 lesson words. The longest run was 189 words. Both the opening and ending frames are present in [the writing course](spindle_fiction.py). This is a **failure** on reuse. It shows that a held-out name can be carried into a long practised structure through the visual hand. The broader test requires every seed and all three courses. This example was chosen for inspection after observing it. It cannot establish how often this happens.

To [view the draft and replay](quarto_focus.html) locally from the saved data, use Node with Playwright and an installed Chromium browser for the optional [independent display check](quarto_focus_check.py). The check blocks browser network requests. The data-bearing page stays in the private readings folder. All 70 reference frames matched exactly at the original resolution, including the failed control attempts. The reader also checked the 1,290 highlighted words, 12 name marks and five window widths from 327 to 1,280. No live desktop is involved.

```powershell
& $py -I -B -u quarto_focus.py $h spindle balladlarge 1 2 penlya_replay
& $py -I -B -u quarto_focus_check.py $h penlya_replay --node $node --chrome $chrome
```
