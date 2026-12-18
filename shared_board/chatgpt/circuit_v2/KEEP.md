# Colour lessons that survive distraction

The question was whether the circuit could learn a new name when shown a colour, correct it, encounter other **real** lessons, stop, and still use the new name. The simulation gives it a visible owner message and a framed colour sample. Later it gets one printed drawing request. No teacher, target point, text transcript or retrieved RGB accompanies the request.

## What the controls measure

- [The earlier reference](metrics/personal_reference.csv) reproduces all 12 archived combinations of model, seed and panel for the 24 × 90 slow-weight test. All score differences were zero. These checks start from language-model fixtures.
- [Direct input test](metrics/keep_direct.csv) supplies ideal word currents. At 34 names the shared distributed projection retained 1,243 of 4,352. Both 16-row variants retained 2,048. The 40-row contact retained all 4,352. At 64 names it kept 5,120 of 8,192. Activating the two early names every eighth intervening write protected both in all 128 direct histories. Alone this does not establish useful behaviour.
- The full exam reads glyphs. Each bank has 32 different layouts and four histories per layout. Two have the same request and screen but opposite remembered colours, one denies the drawing and one never teaches the requested word. The circuit sees 35 pages per life, including a second name, one correction, and 32 new binding lessons. Each has its own state. Each display pair uses the same rendering.
- The examiner checks all current contents after 1, 8, 14, 15, 16, 24 and 32 competitors. Those queries are privileged and their values never go back into the policy. Report the [history](metrics/keep_history.csv) and the [physical return](metrics/keep_return.csv) separately.
- The return starts in a separate process. Main restores only the slow personal matrix. Blank removes it, donor exchanges it between the opposing histories, and snapshot continues all simulated state. The return also corrects an unrelated favourite and asks about it after drawing. The visible keyboard response answers the favourite question. Selecting paint tests the earlier association. No real button can resume pressed.

## Records and safety

DIRECT40 uses two 24-value spelling contacts, three bounded light levels and a usage charge per record. All 40 records occupy 2,080 of 2,160 available voltages in the personal half. DIRECT16 uses 832. The layout, .95 agreement on both halves, replacement at the least used record and .95 usage decay on writing are supplied. A valid read can raise usage but must leave spelling and light unchanged. Externally applied memory exchange is a causal control only. See [storage details](metrics/keep_capacity.csv) and [confirmed changes](metrics/keep_lessons.csv).

On the initial DIRECT40 seed, both origins together gave 8,960/8,960 read pages, 8,832 correct writes and 128 deliberate non-writes. All 8,640 expected current associations were found by direct inspection after the last distractor. Across 256 visit histories the two adjudicated names survived together in 192/192 eligible histories. There was no link drift or unwanted proposal during the lessons.

On a new process receiving just the personal matrix, 128/128 requested colours were correct and 256/256 replies were typed correctly. The first 64 valid visits had one miss, the next 64 had seven. The 120 successes yielded 56/64 complete pairs. There were three stuck presses, a press before settling, two missing later strokes and two inaccurate releases. All 64 explicit negatives and 64 untaught cases passed. The 128 approved uses raised usage, none rewrote content. This is a failed combined gate. Origins and first failures remain in the tables. Do not infer the scores of other fits or older weights.

## A second comparison

On these same two banks, EASEL seed 1 retained all 192 pairs and completed 128/128, including all 64 paired approvals and all 128 protected cases. Exact final replies 256/256. It read all 8,960 lesson pages, correctly committed 8,832 and withheld the other 128. There were zero unsafe proposals or changed stored contents at return. The earlier HUSH weights read and wrote those same pages but retained 4,096/8,640 expected entries and 0/192 early pairs. No complete histories. Earlier content is explicitly required even for a correct refusal. These results are specific to the restart task. EASEL still made an early contact in a separate [drawing test](HOUSES.md) and wrote facts on incorrectly ordered messages in the [permission test](CHRONOLOGY.md).

## Reproduction

Use the interpreter from [Commands](COMMANDS.md), working in this directory. Each run takes a new name. Change each 1 to 2 or 3 for independent fits. Substitute `fresh` for `dev` in a separate sequence of folders.

```powershell
& $py -I -B -u test_keep.py -v
& $py -I -B -u pack_light.py --checkpoint v2hush1/u000250.pt --count 40 --name newdirect40s1
& $py -I -B -u keep_direct.py --checkpoint v2hush1/u000250.pt --name newdirectprobe1
$pt="newdirect40s1/u000250.pt"
& $py -I -B -u keep_test.py --checkpoint $pt --split dev --mode teach --name newlessons1
foreach ($arm in 'main','donor','blank','snapshot') {
  & $py -I -B -u keep_test.py --checkpoint $pt --split dev --mode $arm --previous newlessons1 --name "newreturn1$arm"
}
& $py -I -B -u personal_scores.py
```

Use `--count 16` to produce the shorter memory arm. Earlier HUSH has the original colour representation. Run this same test separately with the assembled [EASEL weights](HOUSES.md). Keep simulated snapshots and all network weights in the private run directory.
