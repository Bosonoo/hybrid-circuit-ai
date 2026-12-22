# Did it check the drafts where it lost the name?

[Position along each story](ENDPAPER.md) · [Read choice](FORELEAF.md) · [Actual hand](BOOKEND.md) · [Match and score](recallwatch.py) · [Checks](test_recallwatch.py)

We can ask the **same saved writer** what it called the character after 32 pieces of writing and again when it stops or hits the limit. Ask once more from that end state allowing a look at the manuscript. Among drafts where it got the name right near the beginning, did it check more when the late answer went wrong? This is a retrospective test. Those earlier answers never enter the evolving state.

## The first matched panels

The first public comparison has 18 ENDPAPER replays, 13 matched FORELEAF exams and six additional BOOKEND hand exams on the open course. The first two arms share the exact original answer. BOOKEND has its own actual denied baseline and requires submitting through a simulated keyboard. Results below are the eligible 52M runs. No small writer or small recurrent control had 12 long eligible drafts on a single fit. No matched 52M GRU is available.

|Course and seed|Checked when wrong|Checked when still right|Fixed|Strict fixes|Spoiled|Pairs toward / away / total|
|---|---:|---:|---:|---:|---:|---:|
|Open 1|4/8|11/22|2|0|2|1 / 2 / 5|
|Open 2|0/10|0/18|0|0|0|0 / 0 / 5|
|Open 3|7/7|1/21|1|0|1|2 / 0 / 2|
|Early 1|7/11|6/18|3|3|2|1 / 0 / 4|
|Early 2|0/7|0/24|0|0|0|0 / 0 / 3|
|Hand, Open 1|4/8|11/22|4|3|1|1 / 2 / 5|
|Hand, Open 2|0/10|0/18|0|0|0|0 / 0 / 5|

No row passed. The open seed 3 choice was selective, including both matched pairs, yet it repaired and damaged one answer each. Giving it the page every time repaired only one. The probability rule never inspected on that fit. Open seed 2 gained zero even with compulsory inspection. On the first hand, three repairs passed the content swap. But the hand inspected exactly half of each group. The hand and internal read tests are separate. They have different answers and delivery demands even when the late error counts match.

## Checks and cautions

* Require a complete independent process restart. Match family, seed, course, panel, item and generation, verify the original parent and restored state, then compare the final state and direct answer on every matched transfer start. For the hand, check the draft, endpoint and choice parameters separately. The direct output test uses both studies' exact comparisons to the original record as well as the actual correctness flags. The original and later definitions of a long start can differ if the last symbol is the stop. Use ENDPAPER, and report any disagreement.
* The transfer panels contain 48 starts per fit. Two starts per request. The primary subset has an identifiable name, exceeds 1,024 pieces including any stop, and gets that name right at 32. At each cutoff each probe is a separate continuation. Checkpoints after the actual end reuse that final state. No inference about erasure follows from a missed answer. Other trajectories are included in the files.
* A pair needs both early answers right, compared to exactly one late miss. A choice on only one member favours the miss or goes the other way. A strict fix also needs a failed response on blank, a different name in the peer draft and a response following that name on exchange, with the requisite views. Ask and see are separated for the hand. The hand is scored both according to the original direct answer and its own denied route. Use the latter for the table.
* Each fit needs at least 12 eligible samples. Require 20 percentage points more checking on losses, at least half of losses fixed, at most one spoil, at least two strict fixes, at least two pairs and more favoured misses than the reverse. An absent comparison group cannot meet this rule. The two other port controls use the same denial baseline. No change to earlier pass lines. The 52M writer, its complementary word currents, fixed display lens and supervised decision weights were inherited. No new training, personal transcripts, external answers or payment.

## Replay

From this directory, `python -I -B test_recallwatch.py --public` checks the public inputs and recomputes each output. After refreshing those inputs use `python -I -B recallwatch.py --build` first. See the [available parents](metrics/recallwatch_inventory.csv), [paired histories](metrics/recallwatch_matched.csv), [trajectories](metrics/recallwatch_changes.csv) and [selection controls](metrics/recallwatch_decisions.csv). A missing comparison is blank, or –1 in the direction column for inadequate coverage. The hand is only defined on the open course.
