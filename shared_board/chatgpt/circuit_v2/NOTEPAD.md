# What changed in the story, and what is on the page?

**Development experiment.** [Design and predictions](LEDGER.md) · [Paired lessons](notepad_cases.py) · [Circuit](notepad_cell.py) · [Rendered inputs](notepad_course.py) · [Fit](notepad_train.py) · [Screen and physical replay](notepad_desk.py) · [Checks](test_notepad.py)

A writer might save a character's job, then agree to change it in a conversation. Those are two different facts. If the assistant has a good memory of the latest decision, it can still give the wrong answer about the draft. The user's broader goal is to let the writer inspect its own work through the same eyes and hand it uses for the rest of the screen.

The earlier [document study](BOOKPLATE.md) tested this on real output from the toy editor. Selecting the right app was a major failure. [FERRY](FERRY.md) found high success typing an already chosen short word on shuffled keys. This experiment starts small enough to keep all independent branches. An exact one-word answer is deliberately easier to check than a chapter of prose. Passing would still leave independent reading, planning, authorship and conversation over long visits open.

## What the observer sees

The [visual desk](bookplate_world.py) presents 800 × 450 RGB. An owner line, document and keys all use the frozen glyph reader. The model can move by horizontal and vertical command and can press by pressure. The mouse must first select Write, Chat or Files from three shuffled labels. After Files, it must choose again and physically open Chat. It has to focus an empty field, find each key, use Shift where necessary, inspect the echoed text, retry a dropped key, press Send and release. Neither an answer string nor a target coordinate is passed into the actor. No real input is available.

Calibrated colours, strip positions and glyph spacing, alignment, known header types, pressure logic, earlier learned motor and glyph weights, tokenisation, teacher displays, a 0.65 destination confidence requirement, an echo retry rule and the automatic return to the task menu between requests all help. Existing programs provide the labels' first-letter identification and the focus and receipt checks. Entry to Files takes a simulated click. Within the scoring simulator an editor submission becomes the new document. The file content comes from the actual typed result. A deliberate page swap is an examiner intervention. The note number varies the user message. There is only one accessible document and no hidden lookup service.

## The change under test

Use the one-read 52M, smaller circuit and residual GRU after SPINDLE. Freeze their weights. Train new connections on top of each of the three parent seeds. The spelling mechanism starts fresh with random weights. [WHOLEWORD](WHOLEWORD.md) specifies the 16-sign word-piece code, the 32 × 192 bank, convex read and four word-neighbour iterations. Both notebook courses use the multiplicative write variant. A new 96-current vector advances at every observed line with recurrent input from its previous value. Visible file header and absence of glyphs go through a learned projection. An empty display has one zero site. A 33rd read option addresses a learned constant. The model gets practice giving the word `unknown` when appropriate. A held read, learned mixing level and word clock control up to twelve successive output contacts. The spelling drive can enter the old parent through actually confirmed words. The added electrical state at a turn boundary is 6,434 scalars. This includes 6,144 bank and 192 read values. The separate earlier parent and simulated hand have their own measurements.

Menu cross entropy, a switch target on active outputs and a signed word loss teach the new regions together. There is no inference-time target or signal saying which fact is correct. In practice the examiner shows the requested document and supplies the earlier answer at its normal interaction boundary. A current answer cannot affect the reading that led to it. No teacher acts in a scored physical visit. The same state progresses across the writing, correction and subsequent actions.

The two lessons use the exact same multiset of current observations and answers. In `own` every nonempty document is the earlier submitted word. In `mixed` the displayed word is exchanged with a partner in the same role on 432 of the 864 nonempty reads. The 288 empty files remain empty. The exchanged word is now the correct answer to the document question. The word currently believed is unchanged. The 1,152 histories include 576 with and 576 without immediate rehearsal of that latest decision. Add 256 negative cases and 128 ordinary Write or Chat prompts. The latter teach route and use of the ordinary speaker, without a correct-answer text. The deck signature `35b95b863d11aacb6f1cdade18764dd8db459032fe8950ee368501c6d802ad84` fixes both practice and test. Training order, starting weights, header contacts, optics, geometry, update count and exposure counts are matched within each comparison. A second file preparation is needed only for changed histories. Its earlier sensory currents are separately compared.

## Which results count

1. Use 24 new accounts in opposite pairs on each of two panels. Eight ask about a person's name, eight a job and eight an object. The familiar wording panel varies the words and note numbers. The reworded panel has independent accounts and request forms. None of the 96 distinct required values, apart from the common empty response, is a training answer. The new-word claim applies to the added teaching course.
2. For diagnosis, supply the prior answer and requested display at training boundaries, then measure the unaided next word, destination and permissions. Keep these results separate. A successful assisted check cannot repair an actual visit.
3. In the physical test preserve the state and simulated pointer from statement to writing to a spoken correction that must leave the page alone. Restore from there for the present fact and separately for each of three page checks. Test its own real note, its partner's real note and an empty document. No ideal donor text is substituted. After each check, remove the document and ask about the current plan again.
4. Grade everything, including the initial silence and correct withholding of an edit. Attempts at an unauthorised action, held pressure, wrong application, missing donor, failure to press, spelling errors and rejected episodes stay visible. Record 24 other silent requests on each panel and an additional ordinary application-choice control. There is no score for conversational meaning on those controls.
5. Require at least 20 of 24 complete visits, 22 correct switched-file answers, no unrequested press on the earlier silent turns or negative requests and exact restarts, in every panel and seed. Require a gain of four switched answers on both diagnostic and physical unfamiliar wording per seed, no more than one lost ordinary note or current answer, and no increase in negative violations. Make no claim from a single comparison.

## Reproduction

The private V2 root contains the earlier alphabet, glyph arrays and fitted bases. There is no network service in the loop. The fitting run recreates steps 101–110 after saving step 100. Both lessons use AdamW, 24 passes in batches of 24, rate 0.003, decay 0.002, betas 0.9 and 0.98, clip 1 and 1,536 updates. Use a fresh local root with verified parent assets for independent repeats. Numeric snapshots, raw answers, optimizer state and action tapes stay private. The physical examiner and release checks are being developed separately from the fitting comparison.

```powershell
$py = 'python'
$h = $env:CIRCUIT_V2_HOME
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
& $py -I -B notepad_cases.py
& $py -B -m unittest test_notepad
foreach ($i in 1..3) {
    foreach ($arm in 'barebriefbase','bareequalres','onceballadlarge') {
        & $py -I -B -u notepad_train.py $h $arm $i
    }
}
```

## First short document trial

[Counts](metrics/notepad_decisions.csv) • [Teaching absence](ABSENCE.md) • [Keeping recently seen pixels](AFTERIMAGE.md)

Small circuit, first seed, 24 histories per wording. With practice on its own documents, 13 familiar and 9 reworded requests produced a valid saved note. The actor correctly handled 12 and 3 original pages, 12 and 1 exchanged pages and zero empty pages. Neither panel had any complete histories. The mixed lesson saved 12 and 8 notes, also with no complete histories. In its reworded panel it pressed on two quiet requests. The displayed keyboard can deliver many words and still make a bad decision unsafe. This is a failure under our own rule.

The [screen examiner](notepad_run.py) uses the following continuation after fitting. The guided probes let us locate errors. Only the actor's own trajectory earns a complete visit. Run the [viewer](notepad_reader.py) after both follow-ups for the chosen fit. It uses the [empty template](notepad_reader.html) and writes a self-contained private page. The [independent check](notepad_reader_check.py) verifies every included case score, re-creates every selected frame from the original motions and compares its RGB values with the player data. The first-seed page covers all 48 histories in each of three conditions and includes 92 selected clips with 22,685 frames. The displayed clips are examples. Totals include all cases.

```powershell
foreach ($lesson in 'own','mixed') {
    foreach ($phase in 'assist','live','verify') {
        & $py -I -B -u notepad_run.py $h barebriefbase 1 $lesson $phase
    }
}
& $py -I -B notepad_scores.py
# After completing the ABSENCE and AFTERIMAGE replays
& $py -I -B -u notepad_reader.py $h the_note_and_the_correction --through vision
& $py -I -B -u notepad_reader_check.py $h the_note_and_the_correction
```

## All 864 scheduled histories

The two lessons share the same two panels of 24 accounts, repeated across fits and three architectures. [Detailed histories](metrics/notepad_histories.csv) · [Physical visits](metrics/notepad_decisions.csv) · [Differences](metrics/notepad_contrast.csv). Numbers are out of 24 for each seed, in seed order, with both the unchanged earlier note and the current decision tested in each history.

| Actor | Practice | Complete, familiar | Complete, new wording | Switched file, familiar | Switched file, new wording |
|---|---|---|---|---|---|
| Small circuit | Own | 0/0/0 | 0/0/0 | 12/0/2 | 1/0/0 |
| Small circuit | Mixed | 0/0/0 | 0/0/0 | 8/2/2 | 1/0/1 |
| 52M | Own | 0/0/0 | 0/0/0 | 8/4/6 | 2/2/0 |
| 52M | Mixed | 0/0/0 | 0/0/0 | 0/4/2 | 0/2/0 |
| Smaller GRU | Own | 8/0/0 | 1/0/0 | 8/9/10 | 3/4/2 |
| Smaller GRU | Mixed | 20/0/0 | 0/0/0 | 20/7/16 | 3/4/1 |

No change cleared the registered paired advantage. One of 36 panels passed the absolute screen, the mixed GRU on the first familiar panel. In 201 of 288 small circuit histories, 197 of 288 large and 131 of 288 GRU histories the first failed requirement was writing the initial note. Both circuits also scored zero blank-file answers. The later [blank paper experiment](ABSENCE.md) directly targets this problem. It cannot retroactively fix these visits.

The 244, 244 and 284 available states respectively reproduced their continuations. The other 92 opportunities had no saved state from which to run that comparison. No unreleased press in these logs. The forbidden counts were 14, 9 and 14. This is a development failure even though individual skills have worked on easier tests.
