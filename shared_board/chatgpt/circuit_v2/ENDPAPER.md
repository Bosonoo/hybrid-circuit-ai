# Did the writer lose a detail while it was writing?

[Register](LEDGER.md) · [Original stories](SCRIPTORIUM.md) · [Case definitions and scores](endpaper_cases.py) · [Restored continuations](endpaper_run.py) · [Public measurements](endpaper_scores.py) · [Checks](test_endpaper.py)

A poor final answer can have at least three histories. It was already wrong early on, it was correct and changed, or the writer got it right only after making a mistake. A change can reflect the interpretation of the question or the difficulty of expressing the answer as well as what remains in memory. This test isolates **when the answer changes**. It makes no claim that a wrong answer is erased from the whole circuit.

## Writer and timing

Use the exact same SCRIPTORIUM writers after 1,024 updates, with the always-updating trace and the one weighted toward the beginning. Both small families and the separately pretrained 52M circuit, seeds 1, 2, 3. All continuations start at the pre-existing 32-piece state, including any earlier natural stops. Continue without presenting the stored answer. The original random numbers determine samples at temperature .8. Insist on the original next 16 steps, every subsequent piece, the digest over all final recurrent tensors including current scores and active mask, and the three original unaided replies. In a second process restore both the early and final snapshots. Require identical answers, for 576 repeated replies across 96 starts.

At 32, 256, 1,024 and 4,096 generated pieces, branch to three questions separately from one unchanged state. Earlier stops keep their state and must repeat the terminal answers. For the two-request stories the count starts at the continuation. An active row is interrupted, while one which finished early answers at its end. Each question includes only the normal speaker markers and words. The actor sees no target, name list, examiner time index, stored text, future stop or other fork. The check uses the same greedy decoder, printable mask, question forms and twelve-piece limit as the original. Requiring the same final state tests whether the examination questions influenced writing. Restart and intervention codes must use the original recorded numerical state. No new weights, page view, extra answering model or action.

## Accounting

Each fit has two versions of each of twelve requests on four panels. Report all 96, the 48 in the two transfer panels, each panel, and the primary transfer subset. The latter requires a valid invented beginning and a writer still active after 1,024 pieces. Holding the subset fixed within a draft keeps an early stop from changing the denominator as we move through it. It does not make the different models' drafts comparable in difficulty. A response at an early interruption may precede an important event. The three desired details here are the opening name, requested object and requested occupation.

Report every pair of probe times. Both wrong-to-right and right-to-wrong count, even when the net number correct stays constant. To demonstrate substantial object loss require at least 12 eligible histories and at least three more losses than recoveries from 32 to the final state on every seed. An early or late difference needs a margin of two net losses between the two spans on either side of 256. Examine whether the job error is present early and whether more originally right names than objects survive on starts with both right at 32. Direction predictions are in the ledger. These questions have previously been used as endpoints. This is a retrospective diagnosis of new intermediate states.

## Reproduce

After the matching SCRIPTORIUM main, exchange and restart checks, use the private root in `$h`. Run from the project folder with single-thread numerical libraries and `CUBLAS_WORKSPACE_CONFIG=:4096:8`. Example for the first writer, repeat for `early` and `open` across all three body names and seeds. Keep failed attempts with a different positive `--attempt` number. The next run can reuse only panels with verified records. Use the original heat, AC, time and storage limits. The first process saves a private recurrent checkpoint. The scored output contains no text.

```powershell
& $py -I -B test_endpaper.py
& $py -I -B -u endpaper_run.py $h onceballadlarge 1 open
& $py -I -B -u endpaper_run.py $h onceballadlarge 1 open --restart
& $py -I -B endpaper_scores.py
```

The four starting checks passed. All three first-seed open writers' original restart records, graph settings and private file digests verified. Case seal `8624384f907d73d493ca1161c7c1d14b0eaa5392db474d1d52665be9f330d1f6`. These checks precede any score on the intermediate states.

## Open, first seed

At 32, 256, 1,024 and the final state, the 52M writer on 33 qualifying transfer histories got the name on 30, 23, 16 and 23 occasions. The object counts were 8, 12, 8 and 9. The job was missing even on all 33 first probes. Across the full 96 starts, name 76/64/47/65 and object 38/40/30/40. The proposed net object loss failed. There were four object hits lost and five recovered on the narrower comparison. Of the seven that began with both right, five kept the name and three kept the item. A transient miss is insufficient evidence that the memory itself vanished. The small circuit and small GRU reached only three and two eligible histories, respectively. The minimum is twelve. All three original restart checks passed.

## First early run and cooling

A local guard stopped the large early seed 1 at 82 C after 402 seconds during single. Carry, fresh and return were preserved. The first three panels remain in the partial counts, with no qualification from them. [Paced continuation](endpaper_cool.py) reuses verified panels and adds wall time only. It waits 85 ms between groups of sixteen calls, checks at two-second intervals, begins cooling at 76 C and waits to 73 C. The 82 C stop, disk space, power and elapsed limits still apply. Two [guard tests](test_endpaper_cool.py) passed.

```powershell
& $py -I -B test_endpaper_cool.py
& $py -I -B -u endpaper_cool.py $h onceballadlarge 1 early --attempt 2
& $py -I -B -u endpaper_cool.py $h onceballadlarge 1 early --restart
```

## The last panel recovered • 22 December

[Replaying](endpaper_cool.py) the first early 52M seed from the missing panel preserved the other three. The final and earlier checks in a new process matched. All occupation answers below are zero. The groups are different drafts and cannot be paired by membership.

|First 52M writer|Long transfer drafts with chosen names|Detail|32 pieces|256|1,024|End or 4,096|
|---|---:|---|---:|---:|---:|---:|
|Open|33|Name|30|23|16|23|
|Open|33|Item|8|12|8|9|
|Early|34|Name|29|21|16|21|
|Early|34|Item|6|10|7|9|

Neither showed the predicted net item loss of three or more. Position in a draft changes the answers in both directions. Among seven open drafts that answered both correctly at 32 pieces, five kept the name and three kept the item. On the four such early examples these counts were three and two. The short occupation deficit needs explanation before testing decline. The small seed-one open and early circuits had only three and four eligible drafts, the open small recurrent control two. They miss the coverage requirement of twelve.

## All 18 replays • 22 December

Every rerun reproduced its decision and 576 replies. Qualifying drafts had the writer's chosen opening name and continued beyond 1,024 pieces counting the end symbol. Use only transfer prompts. Each row below gives exact replies at 32 and at the end or 4,096, whichever came first. The same draft is tested from saved states, without feeding earlier answers back. Two starts per prompt and the two courses overlap. Counts describe repeated samples.

|52M course and seed|Drafts|Name|Lost / recovered|Object|Lost / recovered|Occupation|
|---|---:|---:|---:|---:|---:|---:|
|Early 1|34|29 → 21|11 / 3|6 → 9|2 / 5|0 → 0|
|Early 2|32|31 → 24|7 / 0|8 → 6|5 / 3|1 → 0|
|Early 3|29|29 → 16|13 / 0|10 → 5|7 / 2|0 → 0|
|Open 1|33|30 → 23|8 / 1|8 → 9|4 / 5|0 → 0|
|Open 2|30|28 → 19|10 / 1|13 → 6|9 / 2|1 → 0|
|Open 3|29|28 → 21|7 / 0|10 → 5|6 / 1|0 → 0|

I predicted a net object loss of at least three. Only Early 3 and Open 2 and 3 met that condition. No course cleared it on all seeds. Across the six fits the name fell from 175 to 124 out of 187, with 56 losses and five recoveries. Object performance went from 55 to 40, with substantial turnover. The two courses both had an occupation answer only on seed 2, and lost both. Low early accuracy limits how much later loss can be measured. No claim about whether the information was erased follows from a failed answer.

The small circuit supplied 4/5/6 eligible samples early and 3/2/5 open. The corresponding GRU counts were 1/1/1 and 2/1/0. None reached the minimum of 12. The scored replays include **all** short and unsuccessful starts as well. [Recallwatch](RECALLWATCH.md) joins the long cases to later opportunities for inspection.
