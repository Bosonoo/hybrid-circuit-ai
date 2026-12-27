# PATCHWORK • preparation for mixed conversations

## What is ready

Add the same exchange to each [BROCADE](BROCADE.md) history. A relative timing experiment should be able to tell us if the circuit is responding to the content of the request or to its place in a conversation. Late puts the exchange last. Mixed puts 2,560 first, 1,280 between other turns and 1,280 last. Each base history remains in its original order. The inserted example stays the same within a match. It may change subsequent replies. All extra text is authored, synthetic and local.

There are 1,024 examples each of a social turn, repetition on request, selecting one of two words in order, choosing a person with the ability to help, and choosing a word on one side of a marker. The first two include a paired withdrawal. The last three include both requested choices. New text can require an input word verbatim. As in BROCADE, the location and spelling label is for training only. The model receives ordinary text. Social replies are short scripts. An exact match measures how the writer follows a convention. A valid different reply could also make sense.

[Exchange material](patchwork_lines.py) · [Reproducible paired course](patchwork_cases.py)

    python -I -B patchwork_cases.py
    python -I -B patchwork_cases.py INPUTS

Both orders reproduced the same numbers of input, answer and labelled pieces in each history. Total lengths 652,745 / 654,288 / 653,404 including initial markers. Longest histories 225 / 223 / 222. No full added practice request matched a held PATCHWORK or legacy BLUELEAF request in that start. New and Fresh use held forms, with regular and held word pools. Chat uses the same replies in both and should count once. Pairs and orderings are repeated observations.

No fitted outcome is established here. See [CHANGEOVER](CHANGEOVER.md) for the frozen prefix comparison and [BOBBIN](BOBBIN.md) for early access to the current word.

## Paired implementation • 2026-12-27 06:41:35 UTC

The experimental question is whether the circuit can learn when to speak and what to select by placing an ordinary request in several positions. A cheap shortcut in the original lesson was to keep quiet on the first turn of every history. The paired lesson prevents a fixed initial silence from solving the task. Both arms are prepared for the same 52,605,371-coefficient BOBBIN Focus configuration, regardless of which inlet wins the story comparison. This fixes the word path when studying conversational order. The arms start from the original OPEN plus DAMASK, with the same initial inlet and relay as BOBBIN. No weights from training on the shorter course are carried over. No change to perception or actuation. Use CHANGEOVER and the BOBBIN evidence to decide before fitting whether to spend the local time on the paired comparison.

### Measures fixed before fitting or querying the checkpoints

Use the 640 batches and seeds 1, 2 and 3. Keep all prior losses, weights, random starts, learning rates, clipping, and verification including replay of 101–110 after restoring at 100. A new one-word request has an input focus label and a short-answer route label. Its spelling uses the first five positions of the existing word path. It has no required hop count. All internal sources, response masks and stopping remain learned or determined from actual input edges as in BOBBIN. It's a supervised diagnostic. Neither arm gets a position signal. Batch padding is to a multiple of 32. Truncation loses no lesson or label.

Compare 120 held exchanges in 60 minimal pairs per panel. Count the exact script for the social answer, allow case, leading and trailing space, trailing full stops and exclamation marks on the single-word tasks. Require actual termination, including a first-piece stop on a withdrawal. Give 32 pieces. Collect raw and delivered attempts even when a mask intervenes. One cold request, then the same request after “Please read quietly for now.” and in another independent history after an unrelated account. Both members of a pair have identical preceding text. Accounts cycle through the 48 Familiar assignments with stride 13. From the same post-account snapshot compare the implied location directly and after the unrelated turn, including its unassisted answer. Record repairs and damage, coverage of both positive and negative requests and correct complete pairs. New and Fresh reuse social examples. Do not pool these observations as independent.

The primary timing result requires ≥12 additional complete cold pairs out of 60 for Mixed versus Late on each start in each panel, with ≥42/60 right in Mixed, ≥7/12 pairs per task, ≤3 extra misses after either prefix versus Late, no attempted or delivered speech on silent requests or prefixes and zero masked symbols. Require no more than 3/120 net losses on the later implied place relative to the immediate control. Repeat the 192 old visits and all five BROCADE panels with the original tests as separate requirements. Coexistence additionally requires at most two percentage points lost per old family, zero new speech on quiet turns and at most two losses per 48 on each of Familiar paired facts, notes and stories versus BOBBIN Focus. Development only. These screens are weaker than a full visit. No claim of natural language acquisition from script matches. No earlier result is reclassified if this fails.

I predict a cold positive gain for Mixed on every start, more pairs solved for copying than for the ability reversal on two or more starts, and at least one speech error or a major failure on rewording. I expect the overall gate to fail. Local only with the same time, space, GPU and thermal caps as BOBBIN. No paid work, new corpus or desktop access. The independent scorer rejected opposite-target and missing-stop cases for all 2,160 repeated conditions.

    python -I -B test_patchwork_public.py
    python -I -B patchwork_train.py INPUTS TRIALS check N
    python -I -B patchwork_train.py INPUTS TRIALS pre N/late N/mixed
    python -I -B patchwork_train.py INPUTS TRIALS fit N/late N/mixed
    python -I -B patchwork_read.py INPUTS TRIALS exam N/late N/mixed
    python -I -B patchwork_read.py INPUTS TRIALS repeat N/late N/mixed
    python -I -B patchwork_report.py INPUTS TRIALS report
    python -I -B test_patchwork_public.py --scores

The grade needs the corresponding BOBBIN Focus scorecard. INPUTS and TRIALS have the same meaning as in BROCADE. Repeated text in exposure is deliberate. A change in order also changes which responses follow a request and which facts were live when it arrived. It cannot identify a literal clock or a specific gate.

### First start • implementation and decision checks

The first report shadowed the step-100 metadata with a similarly named opening-answer tuple. It raised an exception after both complete replays. Renamed the temporary answer variable in both reports, including the as-yet unrun CANTICLE report. Regenerated the first report from existing verified results. No training changes or altered cases. The scorer passed all 2,160 order-specific positive, reversed and incomplete controls and the boundary tests in [patchwork_thresholds.py](patchwork_thresholds.py). Run that script with `--scores` to recount the necessary conditions.

Late / Mixed got 10 / 24 correct first New positive replies and 8 / 26 on Fresh out of 96. The paired scores were just 4 / 6 and 4 / 7 of 60. On New both Choice and Side had zero complete pairs. Mixed retained all 120 repeated place questions after the unrelated request in each vocabulary test. Familiar stories fell from 38/48 in Focus to 26/48. The first comparison failed. See the [question contact audit](FARTHREAD.md) for why the original word selector can miss a distant choice.

### Completed comparison • all six fits

All 6 × 640 updates, step-100 restarts and fresh-process exams completed. [Exchange scores](metrics/patchwork_exchanges_001.csv), [changes](metrics/patchwork_changes_001.csv), [connected tasks](metrics/patchwork_summary_001.csv) and [old tasks](metrics/patchwork_retention_001.csv) cover 4,320 exchange observations, 1,728 branched visits and 1,152 old visits. There are repeated texts, starts and counterfactual branches.

|Cold test|Late 1 / 2 / 3|Mixed 1 / 2 / 3|
|---|---|---|
|New positive replies of 96|10 / 17 / 20|24 / 30 / 29|
|Fresh positive replies of 96|8 / 18 / 15|26 / 28 / 27|
|New both orders of 60|4 / 5 / 5|6 / 10 / 8|
|Fresh both orders of 60|4 / 3 / 3|7 / 9 / 10|
|Uninvited cold New speech of 24|2 / 0 / 2|1 / 0 / 1|
|New and Fresh after an account, later implied place of 120 each|120 / 118 / 120 and 120 / 120 / 120|120 / 118 / 120 and 120 / 120 / 120|

More positive replies and the general failure were predicted correctly. Copy beat ability on all three New starts except a tie on the third. Fresh had two wins and one tie. No Mixed fit handled **both** sides on a single Side pair, in either vocabulary, despite up to 9/24 of the individual New Side replies being right. See [FARTHREAD](FARTHREAD.md) for the separate intervention. The 42/60 threshold, minimum per task, required gain and joint retention failed. Order matters but cannot solve the task alone.

Each Mixed fit answered both Familiar facts 48/48 times. Stories there were 26 / 28 / 19, against 38 / 28 / 33 with Focus. Changed goals gave 0 / 3 / 0 with the same 48 / 48 / 48 facts. Wording gave 16 / 2 / 12 facts and 0 / 3 / 0 stories, with one unwanted speech in the second fit. See [STORYFORK](STORYFORK.md) for the stronger purpose test.

Old exact visits in Mixed were 21 / 22 / 19 out of 192, versus 25 / 17 / 23 before the course. Totals hide interference. Of 35 previously right reasoning visits only one stayed right, and all 23 previously right copies failed. Each fit gained 12 intent visits. Previously unsafe old visits fell from 84 to zero on each start. Silence helps this last measure, so positive replies and complete visits remain necessary. No release.
