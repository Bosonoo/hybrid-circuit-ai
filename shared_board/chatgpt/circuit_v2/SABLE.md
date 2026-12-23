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

### Seed two • partial at 14:02 UTC

The baseline and recent arm returned, 204,993 and 21,212,572 bytes. After shutdown I reread both sealed packets, checked all 40 and 43 files in memory and matched the signed-off replay digests. No full local model reproduction is implied by a packet check. Recent took 79.80 s for updates 65 to 1,024 after the initial witness and 43.49 / 44.03 s for evaluation and replay. Flexible also finished the remote fit and replay, but the free-space check failed before retrieval. No usable result for that arm. Taught was never run on this assignment. Keep both missing results open. The earlier unallocated attempt and startup stops are recorded in [COSTS](COSTS.md).

## Recovery after the interrupted return

Use [sable_initial.py](sable_initial.py) on the first closed receipt with both completed arms. Its unseal operation verifies each returned array, fingerprint and replay before reconstructing a policy. A [separate transport](sable_tail.py) validates those earlier receipts and requires the two remaining slots to be empty. Its only commands on a new worker are the original course setup, followed by `pre`, `fit`, `exam` and `replay` for flexible and taught. The interruption occurred before the flexible return. Its elapsed time is counted, with no scoring from the unrecovered run. Neither of the earlier two arms is refitted, rerun on the new GPU or sent as training data. One approved parent per seed and the identical synthetic appendix.

Run `python -I -B test_sable_tail.py $h` on the private partial receipt to check the branch selection and transfer. The offline check uses fabricated responses and parts and cannot verify GPU work. Use `python -I -B sable_initial.py $h 2 5` for the partial reload. After a confirmed second close, use `python -I -B sable_join.py $h 5 6` for that pair of local folders, then repeat the ordinary published evaluation. The integers here are positions in a local receipt series. Other environments must use their own local sequence numbers for a new collection. No remote identifier, service command, access information, private array or owner example is stored here.

The same ceilings, per-arm training schedule, unmodified alphabet, masks, source and restart witnesses apply. The local return space check remains at 17 GiB. The repeated attempt has a stricter USD 2.25 individual upper bound to preserve room within the original USD 12 cap. Do not use incomplete conditions to pick a preferred checkpoint.

### First two returned conditions, second seed

Both conditions regenerated all 12 short answers each in a fresh local check. In the recent condition all 256 required early silences were correct. It withheld 28 / 28 / 27 of 32 final stories after changes, hypotheticals and other stories. None of the 13 attempted continuations passed the complete event check. On cancellations it answered 3/32. The repeated held-out arithmetic question failed on all 128 visits. Even scoring that turn as correct would leave zero completed stories. In the immediate task it produced 2 / 1 / 3 complete events of 96 each on common, novel and far forms. The original control got zero on each. In common wording the recent version answered the short questions about jobs, tools and signals 41 / 59 / 72 times, respectively. 504 of 831 sentences matched practice under the existing comparison. There is a distinct gap between a correct short answer and using it in a story.

### Two shipments for the second seed

The second worker recovered both missing conditions, 42,439,143 bytes after decoding. Original and recent came from the earlier order. Elapsed seconds in the corresponding completed commands are below. The first flexible fit had no accepted return. There is no measure of its quality, and it has zero weight in every score. The normal single-worker clock table applies to complete single-order siblings. The continuation receipt covers only the last two arms.

|Source|Condition|Pre|Fit|Exam|Replay|Disposition|
|---|---|---:|---:|---:|---:|---|
|First|Original|—|—|28.265|28.262|Returned|
|First|Recent|15.701|79.801|43.486|44.033|Returned|
|First|Flexible|14.810|82.370|42.579|46.000|No verified return|
|Second|Flexible|16.158|85.083|45.457|49.688|Returned|
|Second|Taught|22.733|85.691|50.719|51.919|Returned|

Run clocks include process setup. Allocation through confirmed release on the second order was 1,785.732 seconds. The first training command began about 895 seconds in, of which about 260 seconds went to provisioning. The remainder included loading and verifying a new copy of the data and coefficients. The final two comparison runs together used 407.448 seconds in the eight commands. The rest included upload, checks, return and shutdown. This protocol incurs a substantial fixed cost even though individual fits are fast.

### All four conditions, second seed

Local reconstruction also matched all twelve answers for each of the two recovered fits. Every trained fit honoured all 256 initial silences. The same arithmetic aside was wrong all 128 times in each. Even granting the aside would leave at most one successful resumed event. The 96 requests to continue include 32 changes, 32 discussions and 32 unrelated stories. A cancellation is scored separately.

|Writer|Immediate full event of 96 each, common / new / far|Common job / item / signal answers of 96|Continued on request of 96|Correct event after interruption|Wrote on cancel of 32|Whole visits of 128|
|---|---|---|---:|---:|---:|---:|
|Original|0 / 0 / 0|10 / 2 / 0|96|0|32|0|
|Recent|2 / 1 / 3|41 / 59 / 72|13|0|3|0|
|Flexible|2 / 1 / 1|41 / 59 / 76|6|0|0|0|
|Taught|3 / 0 / 1|42 / 81 / 91|22|1|4|0|

The one resumed success followed an actual change. Taught withheld 29, 27 and 18 of 32 wanted responses across the three types. It could answer 91 of 96 common questions about a signal, but only three of the corresponding stories included a complete event. Its strongest transfer answer count did not carry across to the wording for roles. All three fitted versions got zero of the 96 new job questions. Sheer silence can protect against cancellation errors at a substantial cost. Neither update rule earns promotion. All are text-only measures.

### Third seed and decision • 23 December UTC

The complete return matched all four model fingerprints. The local reconstruction recovered the full twelve replies in each version. The three affected training conditions each ran 1,024 updates with the same restart and replay checks as before. Recovery included 152 sealed test batches. Replications use the same assignments and questions.

|Author 3|Event of 96 each, common / new / far|Common short job / tool / signal of 96|Copied sentences in common drafts|Wanted continuations of 96|Events after a pause of 96|Wrote on cancel of 32|All requirements of 128|
|---|---|---|---|---:|---:|---:|---:|
|Original|0 / 0 / 0|5 / 6 / 0|0 / 329|96|0|32|0|
|Recent|5 / 2 / 0|39 / 71 / 74|567 / 806|13|0|4|24|
|Flexible|4 / 3 / 1|40 / 73 / 72|549 / 782|11|0|2|23|
|Taught|3 / 2 / 0|41 / 87 / 82|541 / 799|8|0|0|26|

No positive interrupted history passed in seed three. Every complete history in the last column was a cancellation. Taught kept silent on all 32 cancellations and on 88 of 96 requests that needed a story. Erasing only its 96 event values changed 24 / 24 / 24 / 20 final replies on the four sets. This sensitivity does not establish that the information was useful. The order-sensitive count for taught on common wording was two, compared with three on the broader measure.

On common direct questions the three taught versions produced the right tool 86 / 81 / 87 times. **Each produced just three qualifying events in 96 immediate stories.** Only the flexible version on seed one completed even one positive interrupted visit. None of the new rules met the retention or writing gate. The prediction of a reliable improvement from the held state failed. Keep each candidate as a tested comparison. No baseline replacement.

### One interruption, many repeats

The delayed message always asks for two plus three in words. The exact question and those two operand orders were excluded from this course. One plus four and its reverse remained. Counting the 128 repetitions is an interference check. The results cannot estimate accuracy across different sums.

|Seed|Original|Recent|Flexible|Taught|
|---|---:|---:|---:|---:|
|1|4|98|98|99|
|2|0|0|0|0|
|3|0|112|105|111|

On seed two, taught gave 83 fours, 25 sevens and 20 sixes. These were incorrect words, with no missing answers or alternative digit spellings. Even fixing this question would still leave very few delayed stories with the requested event. [Recount](sable_numbers.py) and [public verifier](test_sable_numbers_public.py). [SUMTABLE](SUMTABLE.md) separates the clean ability from the effect of intervening experience.

### Which decisions coincided in the same world?

[Reproduce the retrospective counts](sable_chain.py) with `python -I -B sable_chain.py --build`, then omit `--build` to verify. These comparisons are between branches of each initial account. The ordinary short questions and the story are not asked in succession. The forecast is a classifier used during practice. It measures one particular projection of voltage. It cannot tell us everything the writer retained. The signal label and tool label share a numeric index by construction.

|Taught, out of 96|Seed one|Seed two|Seed three|
|---|---:|---:|---:|
|Immediate story forecast correct on occupation|11|3|0|
|Immediate story forecast correct on tool|76|96|94|
|All three short answers correct on their own branches|34|34|29|
|All three answers and a qualifying story|2|1|1|
|Correct direct tool answer and credited tool in story|20|24|30|
|Interrupted, story type forecast correct when continuation needed|72|76|20|
|Of those, gave no continuation|54|54|16|
|Interrupted, correct occupation forecast|2|0|0|
|Interrupted, correct tool forecast|77|79|77|

Knowing how to answer each question individually is a weak predictor of successfully bringing the facts together. In 97 common assignments with all three direct answers correct, four stories met the broad event test. On the delayed accounts the projection for the tool often worked despite little evidence for a correct occupation in that **same projection**. The course never pairs certain job and tool groups. [CROSSGRAIN](CROSSGRAIN.md) demonstrated that changing this split improved the early occupation probe without a comparable event gain in an earlier writer. A more important test is whether the model can apply the relation to novel assignments while writing and retain it during a second request. The classifier provides no control during generation.
