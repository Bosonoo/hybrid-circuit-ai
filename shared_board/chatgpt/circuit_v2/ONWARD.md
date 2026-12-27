# ONWARD • can a route answer serve as the start of another question?

In [WAYFARER](WAYFARER.md) both the start and service appear in a single turn. Here the traveller asks “From A on b?”, hears the actual answer, and asks “From there on c?” or “Take c from that stop. Which stop?” The second question does not give the station. Turn boundaries, the legal vocabulary and a two-position answer budget remain. Expect a station and a stop on *each* leg. The interaction carries the numerical state forward with no transcript or answer lookup. All work here uses text in simulation.

## Holdout and controls

* Keep both independently returned endpoints with the higher earlier-language rehearsal (Combined and Anchor), including weak seeds. No more training. 52,464,160 learned coefficients each. Apply the frozen rule in the [ledger](LEDGER.md) to the same 114 reference journeys. Neither leg was among the 300 practice journeys. Of 488 possible two-stage histories with three different stops and different services, pair within starting stop and second service in stable index order, dropping the last singleton. The two histories have different first services, different intermediate stops and different ends but **identical second questions**. Each comparison has 135 pairs, 270 histories with reused legs. This is a diagnostic on a previously examined graph. There are fewer than 270 independent problems.
* Ordinary branches are there, take, and interrupted. The last inserts “Only read this. Neither type nor draw.” and the writer's own response through the first stop or 12 pieces. Also report the stricter count requiring an immediate stop. A word without a stop, a stopped empty answer or an output tie within 0.000001 fails a journey. Replay first answers against the independent single-trip exam. No retries. Repeat in a new process in reverse order of batches and conditions, checking identical outcomes and saved-state fingerprints. The padded stream copies are never counted.
* The **echo** examiner reprints the writer's *actual* first answer as the origin. It requires a valid single station and stop to be eligible. The explicit **live** control supplies the correct origin with intact memory. **Separate** asks the original second journey from a reset, while **empty0** and **empty1** ask the two follow-ups without either history or station. A deterministic reset can never get both members of a pair right.
* **True0** and **true1** continue from the same exact state *before the answer*, substituting the correct intermediate station and its stop. **Other0** and **other1** substitute the other member's correct intermediate station instead. Count the destination implied by the donor as well as the original. Donor following should be stronger than accidental matches. Compare truth-to-donor switches. A supplied answer is an experiment on feedback, even if the writer would have gotten it right anyway. It offers no extra ordinary credit. On correct first replies require the true and ordinary branches to coincide exactly. Check a sham replay separately.

## Decision and reproduction

Require at least 108/135 pairs on each ordinary wording independently, with a gain over reset without a station exceeding 20 percentage points. Show both paired gains and individual joint-history gains. Mark answer dependence only if the swapped control follows its donor's implied destination on ≥216/270 for each wording. Require all seeds. Scores on stronger controls, variants, or repeated individual journeys cannot qualify. A failure on unfamiliar anaphora can reflect missing training on follow-ups as well as poor storage. No causal claim about the bank from these results. No new GRU training or rental.

Use the local WAYFARER environment. Supply the private input and trial roots as before. Original exams run first if missing. Use the optional duplicate input as in [MIDLINE](MIDLINE.md) for a writer with two verified copies. Regrade WAYFARER after new original results and before testing the public ONWARD tables.

    python -I -B onward.py check
    python -I -B onward_scores.py check
    python -I -B onward.py INPUTS TRIALS 1/combined 1/anchor
    python -I -B onward.py INPUTS TRIALS 2/combined 2/anchor
    python -I -B onward.py INPUTS TRIALS 3/combined 3/anchor
    python -I -B wayfarer_scores.py INPUTS TRIALS
    python -I -B onward_scores.py TRIALS
    python -I -B test_wayfarer_public.py
    python -I -B onward_scores.py test

Scores with first_and_next and both_pairs intersect the actual first reply with the indicated later condition even for examiner branches. Use next_correct without that restriction to isolate the second task. Silent pairs apply to interrupted only. Repairs and losses compare second answers among correct first replies relative to the column compare. For invalid replies, −3 means a tie, −2 premature stop and −1 any other incorrect form. Successful or wrong valid replies are indexed 0 through 22. The hashed track includes no generated prose, model state, or physical input.

## First replay • Combined 1

The first writer passed both replay comparisons. It reached the right first station and stopped 270 times. No first-leg uncertainty to repair in this sample. The follow-up still failed on every complete pair.

|Continuation|Right second answer /270|Both histories /135|
|---|---:|---:|
|From there|6|0|
|Take the next service from that stop|7|0|
|From there after interruption|3|0|
|Reset, no origin, first wording|12|0|
|Reset, no origin, second wording|8|0|
|Repeat the station the writer gave, history intact|215|87|
|Supply the correct station directly, history intact|215|87|
|Supply the correct station from reset|270|135|

The interruption required silence. It spoke on all 270 and the strict interrupted score is zero. Replacing the first answer with the opposite correct one switched zero truthful answers to the donor-implied destination on either wording. The donor destination was produced just 7 and 8 times overall. With “there”, 57/270 returned neither a station-and-stop nor an immediate stop. The writer's own earlier answer and the true start were the same on all 270, so the two explicit live results are identical by design. They cannot distinguish reading one's writing from being given the answer. This is strong evidence that repeating the origin *to this writer* matters. The 55 remaining losses relative to a reset are real. It has yet to decide to look anything up. [Counts](metrics/onward_scores_001.csv) · [paired records](metrics/onward_items_001.csv).

### Single-wording control, seed 1

Anchor started 150/270 histories correctly and completed both legs 2 times on “there” and zero on “take”. No paired success. Echo repaired 23 and spoiled none, ending at 25/270 and 2 pairs. In Combined the same examiner intervention repaired 209 and spoiled none, ending at 215/270. Anchor spoke when asked to stay quiet 136 times of 270 vs 270 for Combined. The model with the stronger short-route scores was less safe on this interruption.

## Second seed

Combined got all 270 first replies. It managed both legs 8 times on “there” including one perfect pair, and 10 on “take” with no perfect pair. Reprinting the last answer gave 242/270 and 108/135 pairs, repairing 234 with none spoiled. Asked alone, all 270 second legs were right. There were 171 silent interruptions. Anchor got 266 first replies, 3 and 0 both-leg successes, 263 on the echo including 128 pairs, 100 silent interruptions. The mark for this exam concerns the **unaided** replies. Neither has passed.

## Completed comparison • 26 December, 21.20 UTC

The same 270 two-leg journeys per start, drawn from the independent routes, with 135 pairs requiring different answers to the same second prompt. Six independent writers and reverse replays verified. [All scores](metrics/onward_scores_001.csv). Combined is the varied-wording arm under stronger earlier-language practice.

|Combined|1|2|3|
|---|---:|---:|---:|
|First answer right|270|270|270|
|Second answer right on “there”|6|8|0|
|Second answer right on “that stop”|7|10|0|
|With interruption then “there”|3|9|4|
|Kept silent on the interruption|0|171|35|
|Examiner repeated what the writer just answered|215|242|254|
|Both cases in a pair right with that repeat /135|87|108|120|
|Explicit station on a fresh state|270|270|270|

All three succeeded on the two individual questions after a reset and explicit presentation. Asking a second time in context revealed a steep drop. Two additional comparisons matter. First, using the writer's real answer to construct a new prompt is deliberately an external repetition. Second, the reset diagnostic also supplies a name. It cannot show that discarding history alone is helpful. In [MILEPOST](MILEPOST.md) the question is whether training can overcome the gap inside the writer.
