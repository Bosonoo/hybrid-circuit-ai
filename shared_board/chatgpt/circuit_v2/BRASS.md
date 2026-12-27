# BRASS • separate route learning from loss of conversation

The owner wants a single 52M writer to keep both skills. This diagnostic was registered at 18:52:47 UTC, 26 December, after seeing [WAYFARER](WAYFARER.md) Combined 1 and the completed [CARRIAGE](CARRIAGE.md) results. Earlier skills survived poorly despite earlier answers receiving rehearsal. [Comparison 3B](COMPARISONS_26.md) suggests reserving a region of the original model. First ask whether any broad family of learned connections already carries one skill more than the other. Results on an artificial mixture can reflect incompatibility between different updates.

## Intervention before evaluation

For each of three fixed starts use only its original OPEN and its own final 32,000-update WAYFARER Combined. The bank, request trace and writing trace always start empty at the beginning of independent histories. They develop from the model's own attempts. Earlier conversation and the new skill run with the same weights. Each variant still runs a single transition with 28,197 state values. No task switch, hidden reminder or second answer source. No new training, temporary labels or external data. No matched 52M GRU exists.

Evaluate each original endpoint and five fixed linear combinations with 1, 4, 8, 12, 15 sixteenths of the movement toward Combined. Examine six more versions that restore part of Combined to the original coefficient values. Do not tune a fraction, fit a selector or promote a peak.

|Restored|Number of restored coefficients|
|---|---:|
|12 layers of lag and leak|15,360|
|Tied input and output embeddings|2,621,440|
|RIVET and rolling record parameters|248,352|
|Request and writing trace parameters|427,008|
|All four groups together|3,312,160|
|The complementary layer matrices alone|49,152,000|

The last two versions are reciprocal. There are exactly 52,464,160 parameters in each model. The five disjoint groups also get independent length and cosine measurements. Cosine and magnitude do not prove that a particular direction implements a skill.

## Tests

Use the original direct language input, legal piece mask and clocks. Each complete route needs the correct station and an immediate stop with no near tie. Examine the equivalent nine prompts on all 114 original held trips, the 96 earlier test questions and the 192 ordinary visits. Preserve the first reply when it leads to an error on the next question. Count raw station proposals, premature ends, first answers, exact final stops, ties, complete responses, refusal errors and blocked pieces separately. The only public payload consists of hashes and Boolean scores, including position for every trip, visit and earlier question. Endpoints must exactly reproduce all available corresponding answers, including the original route panels on Combined. Reverse the direction of the block loops, order of the 13 variants and whole test order in an independent process. Within a prompt keep the same inputs.

The original route mark is 103/114. Each other form must reach 90. For a short-form lead require all seven short scores to pass and ≥57/114 trips solved under all seven. Require at least ten more complete visits than Combined, at most three lost relative to OPEN, no more unwanted replies than OPEN, and no aggregate loss on each of the four earlier 24-case checks. Full wording transfer additionally needs 90/114 on each long form. Require the same variant to qualify on all seeds for an adoption lead. No story credit. I expect no all-seed pass and possible damage to both skills when mixing whole sets of connections. A failure would still leave a future protected training study open.

## Reproduce

Use the original local environment with deterministic workspace and single CPU thread settings, the signed private input and trial volumes and no external communication. Set CIRCUIT_V2_HOME to the absolute trial directory. MIDLINE_COPY is optional for an independently verified copy of the same returned numeric array. Each exam is capped at two hours, 86 C, 6.5 GiB peak GPU allocation, 17 GiB remaining on the trial volume. Run after both WAYFARER exams. Repeat with seeds 2 and 3.

```
python -I -B test_brass_public.py test
python -I -B brass.py INPUTS TRIALS 1 exam
python -I -B brass.py INPUTS TRIALS 1 repeat
python -I -B brass_scores.py INPUTS TRIALS
python -I -B test_brass_public.py
```

The public grader recomputes the gates, gains and losses from the compact per-example tables. Reversal and endpoint replay checks need the private artifacts. The repository contains no model data or dialogue traces from this experiment.

## First repeat • seed 1

All [13 complete passes](metrics/brass_summary_001.csv) replayed in reverse order. OPEN got 25/192 complete visits and no original routes. Combined got 0/192 and 114/114. None passed both requirements. No interpolated point exceeded 12/114 original routes. Even at 15/16 of the way to the routing solution the score was just 12, with zero earlier visits. Putting the earlier request and writing contacts back into Combined left 114/114 on the original, took short rewordings from 684 to 623 of 684, and still gave 0/192 with 79 unwanted replies instead of 49. Putting back the two memory parameter groups together dropped the original to 20/114. Restoring lag and leak alone or the alphabet alone gave zero.

One reason to pursue the centre-of-decay comparison in [HOMEROOM](HOMEROOM.md) is the size of the changes. Across 49,152,000 layer coefficients the [Euclidean norm](metrics/brass_scales_001.csv) went from 395.46 to 22.62, with a cosine of 0.0115 against the original. The lag and leak group went from 82.31 to 0.896. This course used fused AdamW with decay 2 on both parameter groups. For a scalar with a zero gradient tensor every step and no initial momentum, the isolated multiplicative factor after the schedule would be about 1.39646 × 10⁻⁷. Reproduce with `math.prod(1-2*wayfarer_run.schedule(j) for j in range(1,32001))`. The fitted weights also receive gradient updates. This calculation cannot attribute their final norms or the loss of English to decay alone. A failed weight interpolation is also compatible with two skills using different internal coordinate systems.

## All three 52M starts

Two matching evaluations per cell and all 39 public rows verified. No setting earned even the registered lead. For the same three starts in order, the original conversational visits were 25 / 17 / 23 of 192 with no successful canonical route. Combined was 0 / 0 / 0 visits with 114 / 114 / 114 routes out of 114. Putting just the former request and pen contacts back reached 114 / 107 / 111 original, 623 / 561 / 654 of 684 short and 0 / 0 / 0 of 228 longer. This left conversation at 0 / 0 / 0 and raised unwanted replies from 49 / 56 / 12 to 79 / 61 / 41. The m01 interpolation still delivered 21 / 19 / 20 visits but solved zero original routes. The entire grid is in [BRASS summary](metrics/brass_summary_001.csv). This is evidence against repairing the trade by simple substitution at these tested points. It cannot rule out protection or joint learning during the course.
