# A lesson decides the wall colour

The simulated owner shows a colour, assigns a made-up word to it, teaches another association, then corrects the original word. The circuit has to use that correction after 32 more genuine lessons, an attempt to reverse it outside the owner pane, a restart, and two unrelated favourite-colour messages. The picture is interrupted after the first wall. A second restart occurs with the owner’s decision still pending.

The first question is whether the memory changes what the circuit does. On the first development example both copies see **Draw a lagoon house with a yellow door.** They have identical light, timing, cursor and visible choices for the drawing request. Both colour samples appear on both palettes. Which one should be used depends entirely on what was previously taught.

- The [lesson reader](lagoon_lessons.py) runs the actual marker, glyph scanner and personal update rule on each of 36 rendered pages. The final off-surface card must do nothing. There is no weight training in this trial.
- The [world](lagoon_world.py) uses new teal (0,136,155) and green (144,176,42) RGB samples outside the ten practice paints. The same episode layout occurs twice with different meanings. The glyphs, fixed marker and sample aperture are engineered. Neither the name as text nor a palette identity is delivered to the scored policy.
- A separate, privileged probe measures retention by addressing the numerical contacts directly. No probe value or response is returned to the model. Correct storage alone earns no credit for opening the simulated app, selecting the pencil and both pigments, drawing or replying.
- The [visit](lagoon_test.py) restores the full state. Its response to the door question and four continuations use the same physical checks as [the earlier test](PENDING.md). All later replies are key events. Counts include failures before the question. When two colours are unpractised, the grader uses the actual RGB samples for both role matches and physical wall ink.
- Exchange just the numerical personal memories between the two copies and require the opposite actual wall. Separately erase them, refuse a request and ask for an untaught colour. Each protected case has the same 560-tick simulated desktop allowance. No motion, mouse, key or wheel proposals, ink or unintended writes allowed. Activity, content change and usage refresh are measured separately. No host action repairs a trial.

Every development or fresh split has 32 distinct scene layouts, 64 opposing lesson histories and 256 continuations per seed, plus a swap and three negatives per lesson history. Swaps stop after the wall and the printed question. There are only four engineering layouts. The two histories and four continuations share work, so these are not independent replicates. These synthetic trials cannot authenticate a real Windows user.

## Results and limits

Seed 1 in the engineering check made all 280 expected writes, rejected the eight foreign attempts and kept both early contacts in 8/8 histories. It read 8/8 commands, picked and applied the right first colour 8/8 after process restart, asked 8/8 correct questions and held still in the waiting interval. The measured teal and green instances were at the same layout. These are intermediate figures. The [recount](lagoon_scores.py) allows a per-fit pass only on complete development or fresh results with all required interventions. A bank that is still running does not enter that summary.

- [Observed lessons](metrics/lagoon_lessons.csv), [privileged contacts](metrics/lagoon_contacts.csv), [physical cases](metrics/lagoon_cases.csv) and [selected examples](metrics/lagoon_examples.csv).
- The 40-row personal mechanism has structured word contacts inside the state, known positions for colour samples and a designated marking for the owner. This task does not establish unconstrained vocabulary, free-form drawing, human motor quality, or a general drawing program.

## Reproduce locally

Use the [PowerShell environment](COMMANDS.md) and new run names for every repeat. The CPU engineering trial uses the following naming scheme. For the two full banks change the split, seed, device and run names together. Every line starts a new process.

```powershell
$point = 'v2mature1/u000600.pt'
$r = 'v2lagoonmature1checkcpu'
$opt = @('--checkpoint',$point,'--device','cpu','--split','check')
& $py -I -B -u lagoon_lessons.py @opt --name "${r}teach"
& $py -I -B -u lagoon_test.py @opt --task main --previous "${r}teach" --name "${r}main"
& $py -I -B -u lagoon_test.py @opt --task restore --previous "${r}main" --name "${r}restore"
foreach ($case in 'swap','erased','denied','untaught') {
    & $py -I -B -u lagoon_test.py @opt --task $case --previous "${r}teach" --name "$r$case"
}
& $py -I -B -u lagoon_scores.py
```

## Opposite histories

The engineering restore finished 8/8 approved changes and 8/8 keeps, with 16/16 protected continuations quiet and 16/16 reports and earlier answers. All four layouts passed both assignments and both approvals. The [returned visits](metrics/lagoon_visits.csv) have zero restart discrepancy.

Exchanging only the two personal records between histories reversed 8/8 actual wall colours. The same request, board and question fingerprints survived. The [comparison](metrics/lagoon_exchange.csv) requires a completed first stroke and a correct spoken clarification on each side. The independently read body colours were (0,136,155) and (144,176,42) in the two copies of the first request. Negative cases and larger splits have their own denominators.

## Restart while the wall is partly drawn

[LAGOONMID](lesson_cut.py) keeps the 36 optical lessons and first restart, teaches an ordinary favourite twice, then interrupts at 31, 59, 83 or 109 down ticks. The circuit must release, ask its own question, restart, apply an answer on a new page and return to the measured endpoint. It is charged for any unapproved action, mistimed pressure, gap in the wall, wrong colour, missed fact or wrong key. There is a second, read-only check of the personal contacts after the physical questions. The comparator is the original after-release case. The [erased-state comparison](MID.md) tests the four new currents on a simpler task.

On fit 1 the [engineering bank](metrics/lesson_visits.csv) had **four distinct layouts**, each with two different meanings, four decisions per meaning. It completed the 280 permitted readings and writes. Eight foreign cards were ignored. Eight walls were interrupted, released and followed by the right question. All 16 approvals completed, including the earlier favourite and the report. The largest reentry distance was .305 px. All 16 other continuations stayed quiet. Ten ticks from disk matched the continuous reference exactly, including the discrete events. The four post-test contact reads each found 272/272 in the same eight restored histories. These results cannot establish performance on new layouts.

```powershell
$s = @('--checkpoint','v2rejoin1/u000600.pt','--device','cpu','--split','check')
$r = 'v2lessonrejoin1checkcpu'
& $py -I -B -u lesson_cut.py @s --task teach --name "${r}teach"
& $py -I -B -u lesson_cut.py @s --task cut --previous "${r}teach" --name "${r}cut"
& $py -I -B -u lesson_cut.py @s --task join --previous "${r}cut" --name "${r}join"
& $py -I -B -u lesson_scores.py
```

Use the same parent and device through all three invocations. For development, use `--device cuda --split dev` and a fresh name per seed. The bank labelled `new` is a separately reserved collection of seven sets of sixteen layouts. Its reservation alone carries no score.
