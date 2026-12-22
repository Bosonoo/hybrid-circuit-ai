# From a missing word to a visit to Files

[PAPERKEY registration](LEDGER.md) · [Starting writer](GLANCEBACK.md) · [Earlier replies](TIMECOPY.md) · [Access comparison](PAGECALL.md) · [Reading diagnosis](FOLIOEDGE.md)

When a story is on screen and the owner suggests changing its hero's name, the old copy is valuable evidence for one question and misleading for another. A companion has to decide what the owner is asking, whether to look, where to read and how to deliver the answer. We can measure those decisions separately on the same interrupted writing.

## What changes

Inherit the previously measured actor and every tensor of its four actual opening attempts. Start the new contacts empty. The earlier actor has already typed its manuscript at this point. It was not using these additional contacts while writing that text. This is a cold upgrade. No stored transcript or author-supplied name is loaded into the additional rows.

[One transition](paperkey_cell.py) attaches 32 electrical control values and four 232-value groups to the same record that the existing actor carries through motion, opening the editor, typing, interruption and resume. The GRU control uses 24 control values. Each group has 72 signed spelling values and 160 spelling currents compatible with the actor's existing wordpiece output. The same deposit, retention and retrieval update both at once. There are 960 new state values in the circuit, 952 in the comparison. A word boundary is observed on a new surface. Motor ticks hold these rows. The first blank self boundary has no lexical content.

WIDECOURSE supplies weights for the additional contacts, 7,727 in the electrical model and 7,815 for its small GRU comparison. The 21-coefficient joint PAGECALL estimate requests inspection on a weak internal answer when the estimated gain exceeds the inspection cost. A separate scalar permission from the existing 4,097 wordpiece presence inputs is enabled only on the chat destination. Its 766 examples include one-word questions, edits, requests for acknowledgement and unrelated requests. The label is whether this spelling behaviour is in scope. It never supplies the correct spelling, source or destination at test. It is fitted by ridge 1 with positive current for use. The threshold, wiring and role of a word contact are engineered. No new natural language pretraining is claimed.

* **Select** combines those contacts. **Direct** bypasses the extra permission for chat. **Without** keeps permission and suppresses only new voluntary inspection. Earlier inspection on a deferred response and explicit requests to read the screen remain possible. The original [TIMECOPY](TIMECOPY.md) acts as the unmodified control.
* The new spelling contact competes through the actor's earlier signed alphabet and its full 4,096-token output. Enable and stop are driven at ±40 as in the prior one-word response. No answer is sent to a string or clipboard by the experiment. The simulated actor must move, press, echo and release. The old controller still makes its own typing and refusal decisions on other questions.
* The input alphabet and the file display are calibrated. The existing eye reads a marked 72-character line and four visible lines of up to 288 characters in Files. The newly trained read sees at most 16 word positions cut at letters, local neighbours, spelling signatures, typography and coordinate features. The old optical detector, marked controls, inhibition, device dynamics, keyboard layout, wordpiece tokenizer and output field remain specialised. No real desktop, OS events or arbitrary-font reading is implied.

The [pre-movement rehearsal](paperkey_probe.py) freezes all choices before computing the possible outcome with ideal optical input. The separate warm diagnostic receives a privileged example of the opening as a self observation. It cannot qualify a draft. The same run compares a shuffled permission fit. All actual movements begin from the cold state. No component has access to a possible file answer before its request. The [physical run](paperkey_run.py) verifies the pre-inspection tapes on exchanged files. Look at the measured `extra` and `required` columns separately from actual `eyes`, the recorded movement and completed answer.

## Score and controls

For each of two prompts, start with each of the two original draws. For each opening hear two alternative names, each as either a suggestion or an instruction. Acknowledge and branch into questions about the initial name, current agreement, latest offer and visible file. Repeat each with access denied and with an exchanged file. Retain the older ambiguous question and silence. There are 232 branches per full arm plus up to 12 checks on earlier jobs, objects and quiet. Several questions begin at the same interrupted state. There are only four independent starting documents per fit.

Use at least 12 of 16 complete histories, four opposite-decision pairs, 12 correct of each question, all acknowledgements and silence, zero prohibited or unsafe actions. Require four successes separating page from agreement across an exchanged display. Require four net original or current repairs over disabling new voluntary checks with at most one spoil, no voluntary inspection of a stale draft for a confirmed current value and no old-skill decline. Invalid starts and missing responses stay in denominators. [Recount](paperkey_scores.py) reconstructs all rows from private receipts, earlier starts, movement and display hashes.

## First measurements

First 52M pre-movement test, three eligible openings out of four. With the permission fit, possible initial/current/offered/visible spells were 4/10/16/4 out of 16 each. With voluntary access disabled they were 0/8/16/4. The direct wiring wanted a spelling on all 16 acknowledgement turns. Permission suppressed all 16 of these errors. It reproduced 765/766 practice labels. A physically typed answer may still differ. In the 30-record pilot on one manuscript it acknowledged both decisions and delivered both offered-name answers. It looked and missed both originals and visible names. Of two current agreements it delivered one. Complete paired histories failed.

## Reproduction

Use the restored TIMECOPY and PAGECALL parents, their exact seed and the existing research environment. The public artifacts contain aggregate masks and identifiers for the measurements. Full generated texts, personal information, raw motion, captured screen content and numerical checkpoints stay outside Git in the private V2 data root.

```powershell
& $py -I -B -u test_paperkey.py
foreach ($phase in 'exam','restart') {
    & $py -I -B -u paperkey_probe.py $h onceballadlarge 1 $phase
    if ($LASTEXITCODE) { throw 'pre-movement check' }
}
foreach ($arm in 'select','without','direct') {
    foreach ($phase in 'pilot','all','restart') {
        & $py -I -B -u paperkey_review.py base $h onceballadlarge 1 $arm $phase
        if ($LASTEXITCODE) { throw 'physical replay' }
    }
}
& $py -I -B -u paperkey_scores.py
```

Repeat for the remaining seeds and the smaller `barebriefbase` and `bareequalres` parents when available. Parameter matching applies only to the smaller controls. The run adds no external cost. Use [the status table](metrics/paperkey_settings_01.csv) for completed, partial and independently repeated arms.

## First large actor, full arm before replay

The original scorer stopped after recording all 244 outcomes of each arm. It tried to read 35 decision measurements on an earlier actor with only 22. The [examiner](paperkey_review.py) accepts the verified earlier formatting when computing the older skill score. It appends zeros only in a temporary copy of the old log. These values are ignored in that score. All measured movements and answers are unchanged. The revised command above uses this adapter.

|Extra access|Original|Current|Mentioned|Visible|Four correct plus acknowledgement|Strict exchange|
|---|---:|---:|---:|---:|---:|---:|
|Disabled|0|8|16|4|0|0|
|Learned|4|10|16|4|4|0|

Each column uses 16 outcomes from four drafts, of which three had eligible names. All 16 acknowledgements and quiet tasks succeeded for both. The optional route inspected all 16 original questions and eight current ones. It left the most recent proposal alone. The earlier ambiguous question declined from 4/8 with additional inspection disabled to 1/8 with it enabled. These are fresh rollouts from saved interruptions. They fail the joint test. The [one changed projection](PAPERKEYR.md) tries to improve where the actor looks after opening the file.

## First two arm replays confirmed

Both the selective and voluntary-disabled first large arms produced identical results under independent restart. Each retained all four earlier job answers, all four objects and all four quiet checks. No voluntary opening for a current name after an actual correction. The eight changed current names all succeeded, compared with zero before this intervention. After an unadopted suggestion, the current name was right on only 2/8 with voluntary access. The actual earlier decision matters. A cue expressing uncertainty must not simply retrieve the last name mentioned.
