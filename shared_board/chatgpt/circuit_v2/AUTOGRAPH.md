# Can the writer remember a choice it makes?

[Question and earlier results](SELFNAME.md) · [Register](LEDGER.md) · [Cases](autograph_cases.py) · [Practice](autograph_course.py) · [Fit](autograph_fit.py) · [Writer](autograph_play.py) · [Recount](autograph_scores.py)

The character on the first page can come from the owner or from the writer. We want to find out if the circuit can answer for its **own** choice. Seeing that a draft contains a name is a different skill. The first test here gives the current body no page at all. It consumes its own previous output when it generates it. At a later question the only information left from that exchange lives in the recurrent state.

## Single change in practice

Take [LONGVIEW Fade](LONGVIEW.md) on each body and seed. The inherited state, goal currents, transition, vocabulary, read count and coefficient count stay fixed in size. Train all weights. The two small bodies compare a 5,099,008-parameter electrical circuit and 5,080,576-parameter residual GRU. The larger 52,250,656-parameter circuit differs in capacity, recurrence and prior practice. There is no matched large GRU and no pure scaling claim.

* **Independent** sometimes sees a neutral reminder before being asked to use its earlier choice. **Reminded** sees the earlier name in its place. This affects 3,360 of 6,144 dialogues per seed. An unchanged Fade writer gets the same exam. During testing no reminder from practice is added to any of the three.
* The target text of every response, including openings, is identical across the two training arms. Practice uses generated teacher replies. The teacher controls the practice name. A learner can improve on formatting or copy a pattern without learning to keep track of its choice. In the examination, it must pick its own name and continue from the state reached by its own actual tokens.
* Replace streams 1, 2, 3, 4, 9 and 13, numbered from zero. Keep ten original LONGVIEW streams for rehearsal. In each new stream one independent dialogue occupies a block. Retain turn boundaries, weight tags and conventional padding. Zero contacts between unrelated sessions clear state. The response bit and scoring bits are stripped from the input as in the parent. Rehearsal continues through chunk boundaries.
* Each course has 2,304 requests for a name, 3,072 for a sentence, and 768 for an owner's assigned name. There are 768 final demands apiece for immediate recall, delayed recall, a possibility, a real change, the item, the job, continuing directly and continuing after another story. Practice words and held jobs, objects and character assignments are disjoint for the generated fresh set. Underlying pretrained language data may already contain these words. This is a transfer test of situations and wording.
* Equal positions and teacher targets do not imply identical token counts for the user. The number of useful contacts excluding trailing zeroes in the six new streams was 455,634 / 455,110 / 455,104 independently and 455,195 / 454,720 / 454,723 with reminders. Teacher counts in both were 103,750 / 103,617 / 103,537 including stop. The arithmetic of the loss uses a per-stream denominator and assigns some weight to the user's language. It can therefore differ slightly even on a matched answer. The reminder is part of the last question, with the rest of the episode unchanged.
* Each arm uses the same 1,024 updates of 16 × 256 contacts, or 4,194,304 scheduled positions. Use AdamW, moments 0.9 and 0.95, decay 0.08, gradient norm limit 1. Warm up for 80 updates, cosine decline with floor 10%. Base and goal peaks 0.00012 and 0.00020 on both small bodies, 0.00005 and 0.00015 on the large one. Count each step once, even though steps 101–110 run twice. Loss, step and proof implementations are inherited. Validate the parent checkpoint hash before loading it.
* The local guard monitors AC power, free device memory at startup, cooling, disk space and wall time. It holds at 79 degrees Celsius and stops at 82. Keep 12 GiB disk in reserve and bound the calibration and continuation separately. No cloud costs are authorised for this experiment.

## Scoring

First answer the earlier SELFNAME wording on 12 jobs, twice each for names and sentences. Then use 12 new jobs and objects, with four forms per panel. The earlier development requests, the two new panels and an additional 12 owner-assigned cases are separate. No opening from the autonomous panels supplies an answer name. Each request is sampled twice, temperature 0.8, with the same random draws across bodies within seed. Names have 12 pieces with stop, sentences 64. Owner assignments use greedy acknowledgement. The actor continues from its generated pieces and end signal. An examiner branches on that numerical state. There is no string history in the model input, name list, external check, draft reminder, image, keyboard or operating system.

The two samples must give different eligible names on a prompt to receive paired credit. Ask the same question immediately and after a separate remark. Branch independently into a hypothetical, a real change, an item, an occupation and a further sentence. The three memory tests of later recall, resisting a hypothetical and accepting a change require an exact OK on the associated preceding turn. An unacknowledged correct name is also counted separately. The first name and job or item in a continuation are surface checks. They do not establish creative or logical quality.

| Test for each fresh panel and each seed | Minimum |
|---|---:|
| Valid free choices | 18/24 |
| Two distinct admissible choices | 8/12 |
| Both names recalled now and after interruption | 6/12 |
| Both continuations | 4/12 |
| Object retained and genuine change accepted, individually | 18/24 |
| All of these plus preservation against suggestion, together | 4/12 |
| Owner-supplied character plus job, object and every memory branch | 9/12 |

A gain requires at least two additional complete pairs over each control across the two fresh panels in each seed. The legacy screen uses the original LONGVIEW direct, natural, pause, order and draft tests by complete history, near and far by pass rate, and twelve untouched longer stories by through and all answers. No drop over two percentage points in any of the nine measures. Story length and word reuse are insufficient to declare an ending or dialogue coherent. The score requires all panels and a separate restart. A passed numerical screen would still need transfer to a visual desk.

## Repeat from this directory

Use the original private data root in `$h`. A matching local runtime, verified LONGVIEW sources, alphabet, full checkpoints and private practice streams are needed. New model states, generated prose and course arrays stay under the private root. First run `test_autograph.py`. A separate invocation verifies the course bytes including the shared answer sequences. Run the two fit phases in separate processes on the guarded laptop. For a stopped phase use the next `--attempt` number only after diagnosing the interruption. Do not replace a completed phase. For each evaluation use `openings` then `retention` then `restart`. The restart repeats three batches including their openings, reactions and the selected follow-up states. The parent also checks older direct outputs where present.

```powershell
python -I -B test_autograph.py
python -I -B autograph_cases.py
python -I -B autograph_course.py $h 1 2 3
python -I -B autograph_course.py $h 1 2 3 --verify
foreach ($i in 1,2,3) {
    foreach ($a in 'barebriefbase','bareequalres','onceballadlarge') {
        $modes = if ($i -eq 2) { 'reminded','independent' } else { 'independent','reminded' }
        foreach ($k in $modes) {
            python -I -B -u autograph_fit.py $h $a $i $k pre --attempt 1
            python -I -B -u autograph_fit.py $h $a $i $k fit --attempt 1
        }
        foreach ($k in @('fade') + $modes) {
            python -I -B -u autograph_play.py $h $a $i $k openings
            python -I -B -u autograph_play.py $h $a $i $k retention
            python -I -B -u autograph_play.py $h $a $i $k restart
        }
    }
}
python -I -B autograph_scores.py
```

The exam lock is `55ac62a79c5a47d65ea599f6a2d18b90fc5e08cacd0ceb3077fa8ec98445d685`. An initial assertion during case construction caught an unused assigned-name field on a free case. Exclude that metadata entirely and recheck before generating practice or fitting. Four component checks passed. All three course pairs were regenerated in a second process with matching hashes. The first small Independent fit completed at update 1,024 with 40,960 replayed decisions, matching loss, full model, optimiser and live state. Its rate from update 100 was 49,001 scheduled positions per second including zero padding. This is an engineering check. All behavioural scores remain separate.

## First matched checks

All six training runs for seed 1 reached step 1,024 under the local thermal guard. The two 52M fits used 577 and 611 seconds after restart, of which 344 and 380 seconds were cooling. These are scheduled training positions including padding. The corresponding throughputs from the restored step were about 6,716 and 6,332 per second. No rental was active.

On fresh name-only requests the small circuit remembered 0/24 before training, 21/24 independently, 0/24 with reminders. Fresh sentence names gave 0 / 9 / 2. No course earned a complete fresh pair. The original 120 near-range addition problems dropped from 115 correct to 95 and 91. Those two falls of 16.67 and 20.00 percentage points already rule out promotion of both taught versions. Farther additions stayed at zero. The smaller writer has learned to name and answer about a character at the cost of another skill. The [overlap audit](SCHOOLBOOK.md) shows how heavily this depends on familiar names.

## AUTOGRAPHR and selective retention

First 52M Independent fit answered 45/48 delayed names on the two fresh panels against 1/48 before and 31/48 with reminders. Near sums fell from 109/120 to 103. Both old successful drawings were lost. The general gate fails. Compare one numerical midpoint of the old and practised parameters in float32, frozen before running either midpoint. Check the exact endpoints, reconstruct one model and run it without the parents. The [registration](LEDGER.md) specifies the comparison for all seeds. The checkpoint is disqualified by any old loss over two percentage points or loss of more than one fifth of the achieved delayed answers. It must preserve complete pairs too. This is a single exploratory diagnostic, with the main tests still required.

On the small Independent seed 1 the midpoint gave 113/120 near sums, compared with 115 before and 95 at the trained end. It produced just 3/48 delayed answers, down from 30 at the trained end. Both predicted directions held. Restart confirmed. These are changes in counts. The general retention test checks each earlier skill.

```powershell
& $py -I -B test_autographr.py
& $py -I -B -u autographr.py $h barebriefbase 1 independent openings
& $py -I -B -u autographr.py $h barebriefbase 1 independent retention
& $py -I -B -u autographr.py $h barebriefbase 1 independent restart
& $py -I -B autographr_scores.py
```

Repeat for each original parent, seeds 1 to 3, Independent and Reminded in lower case. No new training or larger model. Checkpoints and free writing remain private.
