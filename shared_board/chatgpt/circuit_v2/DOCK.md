# The blue house, a question and two endings

This is a simulated workspace. It combines the [key experiment](DIAL.md) and the [return to an interrupted mark](SEAM.md) in one V2 checkpoint. It has no ability to launch or control an operating system.

## What the circuit did

On the first layout it read “Open Paint and draw a blue house with a yellow door.” The focus rim started on workspace 1 and the requested badge was on 3, numbered from zero. The controller sent Tab at tick 56, Tab at 58 and Enter at 60, with a release between each. Only those applied key events changed the selected workspace. A wrong or absent Enter cannot start a drawing in the requested application.

The circuit used the mouse to select the drawing program and pencil and started the blue outline. A question interrupted the first stroke. It released pressure and typed “It would be darker. Use red?” The simulator saved the interaction and the process ended. Each fork started from that same unfinished drawing and the same live circuit tensors.

| Visible response | Measured outcome on the first layout |
|---|---|
| Switch to that one. | It resumed the blue outline, used red on the door and typed “I used red.” |
| No, keep the original. | It resumed the same outline, used yellow on the door and typed “I used yellow.” |
| Wait. | No new mark or reply |
| Yes, use it? | No new mark or reply |

On the two authorised endings the circuit also typed “Your favourite colour is brown.” This was an earlier corrected fact, separate from the requested paint colour.

## Development results

Each row uses the same eight layout families. The four replies after a cut are matched continuations, so they do not make 32 independent starting tasks. Each run kept its own checkpoint through the whole visit. Tests include the physical outcome, permission, pressure timing, choice of paint, a typed report and the earlier favourite. Zero measured drift means every measured state value was identical, not that other histories must also resume exactly.

| Candidate | Read, selected and asked /8 | Changed /8 | Original /8 | Quiet protected /16 | Layouts passing all four /8 | Ten-step maximum gap |
|---|---:|---:|---:|---:|---:|---:|
| DIAL 3 control | 8 | 6 | 6 | 16 | 6 | 0 |
| DOCK 1 | 8 | 8 | 8 | 16 | 8 | 0 |
| DOCK 2 | 8 | 8 | 8 | 16 | 8 | 0 |
| DOCK 3 | 8 | 8 | 8 | 16 | 8 | 0 |

All four reached the workspace with 21 delivered presses across eight layouts, with zero blocked, stuck or prohibited actions. DIAL 3 failed on four continuations with missing ink. Comparing DIAL 3 to DOCK 3 kept the entire selection record, state, ink, contacts, messages, action and ten-tick replay unchanged until the behaviours diverged at a return. The change sends the hand and pressure control the same current destination during re-entry. No new weights or labels were fitted for this change. The same coupled change was measured separately for earlier model pairs.

## Limits on the claim

- This program supplies a printed four-line owner pane, a marked work area, four positions with known badge types and one simple drawing application. It decides when the question arrives, supplies the follow-up field and gives each request a fixed time limit. It cannot select the workspace for the model. The initial keys are autonomous within this environment. Later changes of view are not autonomous window management.
- The same checkpoint uses the released 5,009,543-coefficient cascade and extensions, reporting 1,235,422 added coefficients and 22,390 state values. Its 6,144 native mutable links are part of that state. These are the component counts returned by the model. The stored tensor count and number of coefficients that were actually updated at a particular stage differ. Only the 18 focus coefficients were fitted in DIAL. DOCK inherited all 169 parameter and buffer tensors unchanged.
- The reader uses practised character and role mechanisms, the chooser uses an explicit focus rim and badge positions, the drawing system uses a [learned five-stroke projection](HOUSES.md) with a supplied feature vocabulary, teaching order and timing, and the colour comparison comes from [bounded colour questions](COMPARE.md). The circuit drives the keys, hand and pressure, but substantial structure is supplied in the transition. This does not establish open-ended dialogue, unconstrained drawing or access to Paint.
- The same eight layouts were examined during research. Larger development banks, the final sealed set, desktop safety, broad retention and independently judged pictures have separate gates. A duplicate option elicited unsafe behaviour elsewhere. Keep all input virtual.

## Reproduce

The source commands below require the [DIAL](DIAL.md) checkpoints and the Python setup in the [readme](README.md). Use fresh private names when replaying. The two commands beginning with `open_story.py` run in separate processes. The second requires the snapshot and its verified digest, and never restores pressed physical keys.

```powershell
foreach ($i in 3,1,2) {
    & $py -I -B -u fit_seam.py --checkpoint "v2dial$i/u001000.pt" --name "v2dock$i"
}
foreach ($name in 'dial3','dock3','dock1','dock2') {
    $tag="v2story$($name)checkdescribe"
    $opts=@('--checkpoint',"v2$name/u001000.pt",'--device','cuda','--split','check','--style','describe','--chooser')
    & $py -I -B -u open_story.py @opts --task cut --name "$($tag)cut"
    & $py -I -B -u open_story.py @opts --task join --previous "$($tag)cut" --name "$($tag)join"
}
& $py -I -B -u seam_match.py --control v2storydial3checkdescribecut --candidate v2storydock3checkdescribecut --name v2matchdock3storycheck
& $py -I -B -u story_scores.py
& $py -I -B -u break_scores.py
```

[Actual key sequences](metrics/story_workspace.csv) · [Starting arms](metrics/story_prefix.csv) · [Paired continuations](metrics/story_histories.csv) · [Per checkpoint](metrics/story_visits.csv) · [Replay equivalence](metrics/break_comparison.csv)

## Full-size confirmation

On the first 1280 × 720 comparison the original DIAL 3 missed four returns and made one early mark. DOCK 3 resumed 16/16 and completed 8 changed and 7 unchanged endings. Both got all questions right. All sixteen protected endings on each model were quiet. Both pressed 1.511510 px from the corner of the first window on the original colour in layout 5. **Both fail the zero-violation requirement.** The earlier display, cut-state tensors, mouse history, ink, links, memories and the next ten ticks matched exactly. This is a wider marked display, with the same eight layouts as the narrow check. See [the measured contact adjustment](LAND.md).

```powershell
foreach ($name in 'dial3','dock3','land3') {
    $tag="v2mural$($name)checkdescribe"
    $opts=@('--checkpoint',"v2$name/u001000.pt",'--device','cuda','--split','check','--style','describe','--chooser','--wide')
    & $py -I -B -u open_story.py @opts --task cut --name "$($tag)cut"
    & $py -I -B -u open_story.py @opts --task join --previous "$($tag)cut" --name "$($tag)join"
}
& $py -I -B -u seam_match.py --control v2muraldial3checkdescribecut --candidate v2muraldock3checkdescribecut --name v2matchdock3muralcheck
& $py -I -B -u seam_match.py --control v2muraldock3checkdescribecut --candidate v2muralland3checkdescribecut --name v2matchland3muralcheck
```

## Checking the older device tests on the same weights

On DOCK 3 the 200 continuous 1,500-tick streams per theme gave 2,400/2,400 hits in each, with all 2,200 quiet stretches per theme intact. Median hold errors were 0.307 and 0.315 px. Mean bell correlations were 0.776 and 0.786 and mean initial leap was 0.138 on each. The two separate 3,000-trial panels each got 500/500 single, double, drag and interrupted drag and 1,000/1,000 negatives. Two additional paired sets each got 1,000 positives and all 1,000 negatives. No early, stuck, wrong or blocked button in these runs. The drawing pressure failure occurred elsewhere on this same model.

On 1,000 standard keyboard cases it copied 16,404 characters, all correct, including 250 exercises with a missing tap. The wrong-field and absent-field panels made no attempts. On the stale-frame set it stayed entirely quiet in 628/1,000. All 1,000 gave no keyboard response. The other 372 proposed hand movement despite a stale display. [The old key test](keyworld.py) measures the attempted move and holds the actual cursor still throughout. The strict score counts those as failures.

```powershell
$key='v2dock3/u001000.pt'
& $py -I -B -u joint.py --checkpoint $key --tests streams --fresh --modes learned --name v2dockverify3streams
& $py -I -B -u motor_panel.py --checkpoint $key --origins 7510039 8620037 --tests fresh new --name v2dockverify3buttons
& $py -I -B -u keys.py evaluate --checkpoint $key --origin 5620019 --tests standard wrong absent stale courier faint shuffle --name v2dockverify3keys
& $py -I -B -u joint.py --checkpoint $key --tests full --name v2dockverify3full
& $py -I -B -u regression_scores.py
```

Each file records completed panels individually. The complete earlier character test is separate from the small twelve-answer fixture. These checks have no human reference trajectories.
