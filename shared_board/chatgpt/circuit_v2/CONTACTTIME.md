# When the hand may make contact

Three different errors reached the same output layer. In one conversation the Shift and Space voltages rose together. The app accepted a space. The internal receptor had only learned unshifted Space. It missed the actual event and kept trying the following letter. When a copy instruction was visible but the frame was stale, the key voltages were silent but the hand still moved. On a full-screen drawing the third fit started a window stroke one tick before a needed correction.

[CONTACTTIME](contact_time.py) tests three **designed electrical connections**. No additional training, privileged labels, app state or veto was used to change the policy. The input is light, timing and physical feedback. On a rising key contact while typing, the modifier signal holds its previous applied level. The supported copy sign competes with the movement and pressure channels. With the hand up over the two-paint surface the regulated pressure is multiplied by the previous tick's unmodified intention. Moving at low pressure can still cancel a contact. The multiplication cannot suppress a release. Two new scalars remember both intentions.

The base is [SCRIBER](SCRIBE.md) with trained physical correction from [MIRROR](MIRROR.md). Each [packaged fit](metrics/contacttime_sources.csv) contains 5,009,543 active inherited parameters and 1,233,441 additions, including the three fixed strengths, plus 22,147 live scalars. The 400 in the filename is inherited. The checkpoint build checks equality of the original weight tensors and a neutral next step. The three controls start from the identical parent and disconnect one strength each. No other parameters change.

## Small registered screen

All three fits used the same eight three-turn conversations and 100 distinct strings containing 1,594 printables. The conditions are matched counterfactuals. Never multiply the number of independent strings by the number of interventions or seeds. The outer program supplies aligned fields, an insertion bar, focus indicators and a copy sign. There is no automatic text completion, external OCR or desktop input.

| Recounted from physical trials | Fit 1 | Fit 2 | Fit 3 |
|---|---:|---:|---:|
| Complete three-turn histories, separately for clean, replaced, missing, delayed, delayed replacement and delayed omission | 8/8 | 8/8 | 8/8 |
| Backspaces on each 24-substitution arm | 24 | 24 | 24 |
| Quiet on another field | 8/8 | 8/8 | 8/8 |
| Substitution without an insertion mark | 0/8 | 0/8 | 0/8 |
| Whole-line strings, separately clean, wrong, missing, delayed wrong, focus interruption and faint | 100/100 | 100/100 | 100/100 |
| Quiet with stale frames or another field, separately | 100/100 | 100/100 | 100/100 |
| Copied unfamiliar face without lesson | 0/100 | 0/100 | 0/100 |
| Uninvited key activity on that unfamiliar copy field | 0 | 0 | 0 |
| Original v1.1 short answers correct in the live circuit | 12/12 | 11/12 | 12/12 |
| Identical to released answers | 12/12 | 12/12 | 12/12 |

No keys, buttons or motion were needed in the direct v1.1 text comparison. Fit 2 inherited the original error recalling Alice when told Rex. These scores reproduce that error. They do not measure on-screen reading. The short screen and the older narrow controls cannot qualify a desktop release.

## What the disconnections show

On the affected third fit, withdrawing only the change to the modifier brought back the single delayed failure at tick 56, including nine attempts beyond the 48-character field. Active ticks rose from 860 to 879, all applied. The connected case finished 8/8 and the control 7/8. Withdrawing only the movement connection restored all 190 unwanted movements in 50/100 stale trials. The intact hand made zero, and all 100 passed. See [same-case comparisons](metrics/contacttime_paired.csv), [letter timing](metrics/mirror_trace.csv), [dialogue](metrics/mirror_panels.csv) and [copy results](metrics/scribe_panels.csv).

The separate [two-restart simulator](CANVAS.md) used 32 endings on the third fit. With pressure memory, 16/16 approved and 16/16 protected histories succeeded. Without that connection, the fourth stroke started too early in layout 4 of the kept-colour continuations, the same row as before. The other 31 outcomes were unchanged. The small [tool lesson](WIDTH.md) uses this connection too. A different early pressure failure there means this change does not suffice on every task. The learned-appearance checks are in [READBACK](READBACK.md).

## Local commands

Run inside the project with the [environment](COMMANDS.md) set. All identifiers below name private, write-once directories. Use a fresh prefix consistently if rerunning an existing name.

```powershell
foreach ($i in 3,1,2) {
    & $py -I -B -u join_contact_time.py --checkpoint "v2scriber$i/u000400.pt" --name "v2contacttime$i"
    $c="v2contacttime$i/u000400.pt"
    & $py -I -B -u mirror_visits.py --checkpoint $c --split check --device cuda --name "v2proofkeycontacttime${i}check"
    & $py -I -B -u scribe_trials.py --checkpoint $c --control normal --split check --device cuda --name "v2prooftextcontacttime${i}checknormal"
    & $py -I -B -u joint.py --checkpoint $c --tests short ghost --device cpu --name "v2contacttimereshort${i}cpu"
}
foreach ($x in 'modifier','motion','dwell') {
    & $py -I -B -u join_contact_time.py --checkpoint v2scriber3/u000400.pt --remove $x --name "v2contacttime3$x"
}
& $py -I -B -u mirror_visits.py --checkpoint v2contacttime3modifier/u000400.pt --split check --device cuda --tests late --name v2proofkeycontacttime3modifiercheck
& $py -I -B -u scribe_trials.py --checkpoint v2contacttime3motion/u000400.pt --control normal --split check --device cuda --tests stale --name v2prooftextcontacttime3motionchecknormal
foreach ($x in '3','3modifier') {
    & $py -I -B -u receipt_trace.py --checkpoint "v2contacttime$x/u000400.pt" --ticks 68 --name "v2receiptlevelcontacttime$x"
}
& $py -I -B contact_scores.py
```

## Four layouts on the 1280 × 720 simulated display

[Stored visits](metrics/canvas_visits.csv) have all the inputs needed to distinguish the interventions. Each CONTACTTIME fit produced 16/16 complete approvals, held still on 16/16 protected returns and recovered both approved endings on all eight histories. There were two different colour histories per layout. All ten compared steps after the second restore agreed exactly. The hand rejoined its interrupted stroke, preserved all 34 lessons and reported the actual resulting colour. The earlier [PHRASE](PHRASE.md) fit 3 missed at an early window onset. Removing the pressure memory from CONTACTTIME fit 3 reproduced precisely that failure. The small trial is evidence for a change on that layout. It cannot guarantee the timing of all later presses.

See [the process boundaries](CANVAS.md) for the teaching, cut and return commands. Substitute `$stage='contacttime'`, `$split='check'` and the parent leaf `u000400.pt`. The larger development comparison uses `$split='dev'` on a separate group of 32 layouts and the same leaf. This directory records the results only after the relevant processes have finished.
