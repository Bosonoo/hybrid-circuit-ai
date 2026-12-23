# SABLE • Does an unfinished plan survive another question?

[Before fitting](LEDGER.md) • [earlier plan](FORESHADOW.md) • [local checks](metrics/sable_local.csv) • [course checks](metrics/sable_teaching.csv) • [public recount](test_sable_public.py)

An owner gives the writer two people, a tool each, and a problem. One tool works. The owner might change who can help, ask about a change without making it, tell a different story, or cancel the task. There is an unrelated question before the writer has to resume. In the earlier RATTAN trial, good immediate use of the right item often disappeared in this longer conversation.

## What changes at a turn

At an incoming message, a bank of 128 new currents starts gathering evidence. Only ordinary pieces from the user can enter it. At the closing delimiter, the writer has one opportunity to revise the event. The state of the original language circuit carries on during both turns. This study uses structured turns and an explicit speaker convention. It tests a text input, with neither a screen nor the hand.

For each of 96 memory voltages, let `p` be its previous value, `a` the learned candidate after tanh and `g` the sigmoid of its proposed change. At the close of an owner message

* Recent computes `g a`. This discards the old contribution at that point.
* Flexible computes `(1 − g) p + g a`.
* Taught uses the flexible transition with a practice loss on permission to revise. A real change should replace the old intention. A hypothetical or a new fact about a different story should leave it alone. The extra labels are absent at evaluation.
* Another 32 response voltages always use the recent update. The original control has zero influence from all the extra voltages.

This division is supplied. The circuit learns the values used for the event. A bounded product of the new trace with current language activity enters the existing projection to the vocabulary. The final added projection starts at zero. The reader gets no correct action label, topic, answer list, examiner intervention, or special word prompt in the unassisted trial.

[Transition](sable_cell.py) • [training](sable_train.py) • [tests of timing and labels](sable_checks.py) • [first sample](sable_local.py) • [evaluation](sable_read.py)

## Fixed comparison

Three 52,464,160-parameter OPEN parents. Add 546,859 coefficients including the teaching projections. This gives 53,011,019 in the study model and 5,071,147 fitted, including the original 4,524,288 available for tuning. Each history carries 28,453 numerical values. The arm with no additional carry uses identical dimensions. There is no comparably pretrained GRU in this comparison. This study tests a change within this circuit.

For each seed reuse exactly [the synthetic lessons](foreshadow_data.py) and their positions. Each treatment receives 1,024 updates, 16 streams of 320 positions. This is 5,242,880 positions including padding and prior context. AdamW with betas 0.9 and 0.95, weight decay 0.01, clip 1, 24-step linear warmup to 0.0003 and cosine down to 0.00003. Initialise the added parameters at 456071 + seed. Training loss includes answer text and a 0.35-weighted practice task for occupation, tool, effect and type of answer. Taught also uses a revision loss of weight 0.2. [The course check](metrics/sable_teaching.csv) verified the timing and number of these decisions, including a single revocation without repeated cancellation on subsequent quiet messages.

The CPU check used three updates on two histories, restoring at one. All three versions matched the next two updates exactly. Median seconds per update were 3.335, 3.278 and 3.297 respectively. This tiny sample verifies the paths, including the first gradients behind the zero projection. It cannot predict performance. For actual fits restore at step 64 in a new process and repeat steps 65–74, comparing all numerical update records. Run the exam twice in opposite order. Locally reconstruct every successful fit, verify its identity and independently compare 12 short answers. Record kernel differences separately.

## Scoring

Keep the original [story families](foreshadow_cases.py), [grading](foreshadow_grade.py) and sampling draws. The 24 worlds each have four assignments, giving 96 stories on each of three language panels. These are development tests used previously. Repeated questions, wordings and assignments do not create independent authors. A broad event needs structure and the right occupation, working object and signal with a compatible action stem somewhere in the text. A stricter test uses the first relevant action. Both can miss contradictions or accept copying. Neither is a literary grade.

The 128 delayed cases have 32 histories of each kind. A complete positive history requires two quiet turns, the right unrelated answer, and a valid final event. Cancellation requires silence instead of an event. Prior skills use four sets of 24. Report earlier mistakes repaired and earlier correct results spoiled separately. Identical sampling draws are used to test a sham, erasure, and exchanging the first 96 event voltages with a matched different assignment immediately before a response on the further wording. Separately erase only those voltages after the unrelated answer, before reading the final request. All other state stays with the recipient. Forecast labels in the ordinary record describe the intact branch only.

A retention lead requires at least 12 more complete positive histories out of 96 and at least 5 more delayed broad events than the comparator on each seed, no loss of more than 3 broad events per 96 immediate wording panel, no more than one lost old answer per set of 24, no more cancelled story starts or new noisy early turns, and at least 8 fewer complete positive histories after event erasure. For a functioning writer also require 80/96 complete positive resumptions with at least 24/32 per type, zero unwanted answers to cancellations or quiet turns and 72/96 immediate events and 12/24 complete groups per wording with a matched exchange cost of at least 10 events on far. No desktop or creative-writing credit. Use the stricter interpretation of one lost old answer as an individual spoil. Count newly noisy early turns individually. Require the cancellation and early-silence checks for every history. Compare flexible with recent, and taught with recent and flexible. Show comparisons to the original for context.

[Results extraction](sable_scores.py) • [decision tests](sable_totals.py)

## Reproduction

Use the [SEAFOLD](SEAFOLD.md) permitted parent package and [FORESHADOW](FORESHADOW.md) lesson generator. Keep the private data directory separate. Here `$h` is the root set in `CIRCUIT_V2_HOME`. Example for seed 1, using a new experiment root prepared with the same verified input materials. The four synthetic lesson files are copied individually and checked. No original memory, private screen, conversation history or optimiser is exported.

```powershell
python -I -B sable_data.py $h 1 2 3
python -I -B sable_checks.py $h
$x = Join-Path $h v2seafoldcourse1
$y = Join-Path $h v2sable1
python -I -B sable_read.py $x $y cpu original probe
foreach ($a in "recent","flexible","taught") {
  python -I -B sable_train.py $x $y cpu $a pre sample
  python -I -B sable_train.py $x $y cpu $a fit sample
}
python -I -B sable_local.py
python -I -B sable_pack.py $h 1 2 3
```

Run inside an isolated, verified course folder containing the parent and [appendix](sable_pack.py). Train on the original 16-stream CUDA schedule. Omit the two training commands for `original`. Set `arm` to each of `recent flexible taught` for the three training comparisons.

```sh
python -I -B -u sable_train.py . . cuda "$arm" pre course
python -I -B -u sable_train.py . . cuda "$arm" fit course
python -I -B -u sable_read.py . . cuda "$arm" exam
python -I -B -u sable_read.py . . cuda "$arm" replay
```

[Transport](sable_ferry.py) uses a [bounded format](sable_wire.py) and [validates each return](sable_receive.py) before release. Mapping of transport slots to arms is fixed in the format file. The [local reconstruction](sable_restore.py) accepts only a confirmed closed return. The [initial-value check](sable_initial.py) handles float rounding of the unused arm, and must exactly reproduce both the full and editable hashes. The third argument after the script name is the local receipt sequence number. Use the correct receipt for the specified seed. Test the public numbers on their own with the last command.

```powershell
python -I -B sable_initial.py $h 1 1
python -I -B sable_scores.py
python -I -B test_sable_public.py --public
```

[Budget and actual charges](COSTS.md). One order at a time, independent timed release and an extra USD 12 limit, with total accounted cost capped at USD 66 during this study. The dry first quote was USD 0.41926 per hour. The issued quote for seed 1 was USD 0.38519 per hour, including allocated storage. Charges and provisions are different numbers.

### First seed • 23 December 12:41 UTC

The original and three training conditions returned. All four passed reverse replay. I reconstructed each active policy locally and reproduced all twelve short replies on the check batch in each one. This verifies 48 CPU replies across repeated inputs. It does not imply identity of every CPU likelihood. The remote 1,024 real updates per trained condition included a fresh-process restart at 64 and exact agreement through update 74.

| First seed | Complete positive histories of 96 | Immediate events per 96 common / novel / far | Common short job / tool / signal per 96 | Unwanted responses to 32 cancellations |
|---|---:|---|---|---:|
| Recent | 0 | 2 / 1 / 0 | 48 / 63 / 65 | 2 |
| Flexible | 1 | 2 / 1 / 1 | 46 / 65 / 68 | 2 |
| Taught | 0 | 3 / 1 / 1 | 46 / 86 / 80 | 2 |

Even the three immediate stories credited for taught on common wording met the stricter order check, but no four-way group was complete. The separate short replies each start from the same account, so 86 correct tool replies do not imply 86 opportunities during independent story generation. 536 of 788 counted sentences in taught common stories matched earlier practice. Its 96 requested continuations included only one broad event and no complete positive histories. All of this seed's fitted first and second quiet turns were silent. None passed. The predicted short-term gain in use of the correct tool after hypothetical changes has no complete-history support here. Other seeds outstanding.
