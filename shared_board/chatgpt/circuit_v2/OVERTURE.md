# OVERTURE • teach the first commitment to a purpose

## Registration after FIRSTBAR start 1 and inspection of practice targets only

[FOYER](FOYER.md) Slow held the owner current throughout the reply. Changing which need was requested still changed very few complete stories. In [FIRSTBAR](FIRSTBAR.md) the common preference for a continuation was often much larger than the change in preference prompted by the new request. A story gives many gradients for continuing a particular problem **after** it has appeared. How much can a little extra supervision at the point of choosing it buy?

**Hold the author fixed in size and design.** Compare already registered Slow, **Emphasis**, and **Contrast**. Same starting weights, 52,713,110 total with 4,734,929 adjustable, identical 28,325-value writer state plus the usual memory and subject, 1/64 goal, last-layer return, spelling, same eight full histories and Adam update on every step. No extra parameters, answer alternatives, hidden prompt, enforced word or repeated question in use.

### Teaching

Use one pair per update, and a second on odd updates. First two histories have different needs and the same earlier context. The next two on odd updates have exactly the same words in the user request but opposite priorities. Both replies in each pair start the same way, then the first token that distinguishes their problems occurs after 20–32 identical pieces. Find that first difference in the response before the later question. Verify both are ordinary language targets and the preceding generated input pieces coincide. **960 comparisons per start**, 320 with both alternatives present. There are only 21 unique unordered pairs of pieces per start and some are common. They are never supplied to the examiner as choices during free writing. The exact problem and lesson inventory remains small.

* Emphasis adds 0.25 times the mean full vocabulary cross entropy at these 1,920 sites per course.
* Contrast adds 0.125 times the same cost plus 0.125 times mean softplus(−s). For correct minus rival logits x and y from the same training pair, s = (x + y)/2. Each row's rival is its twin's training label. A constant directional preference cancels in s. This cost rewards an effect of the request, even if the preferred answer doesn't flip yet. Use the final, unmasked logits with the ordinary relay and writer still connected. Compute both losses for monitoring, average uniformly over the active pairs in the current update. Training weight matches, gradient scale can differ.
* Use no change to the original tasks, token order, rehearsal, timing or original three loss weights. Author can still decide to stop or say something else. All prompts and replies remain inside the gradient horizon. No extra reinforcement for withdrawal and unspecified examples excluded from the auxiliary loss. Check the initial author and first ordinary losses against Slow, the loss math and target alignment independently over each whole course, finite gradients, ten exact updates after reloading step 100, no teacher access at test, and reverse replay. Keep every start, update 640, no search.

### Held decisions

1. Score **free** responses on the same 24 accounts × nine questions for starts 1–3, plus the previous 48 conversations and 48 changed-purpose cases. Count 192 individual positive branches, 24 full triples in each of two phrasings, 24 pairs in which the same words express opposite priorities, and 24 withdrawals. Retain the earlier PROMPTBOOK and FOYER absolute and retention requirements. The automatic tests can miss paraphrases or credit an implausible solution. Require a separate masked review before claiming purposeful creative writing.
2. For either lesson to be a useful lead require at least 12 **net** additional complete positive branches over Slow, at least four extra reversed pairs, ≥4 extra correct problems in each single-need wording, no new restricted proposals, interruptions of silence or more than two newly wrong older examples per ability, per start. Require ≥4 net more complete positive branches with the trace connected than cut to attribute useful change to it. Require no restricted actions, intact earlier skills and the original absolute gates for promotion. Prefer Emphasis on a tie. Require Contrast to beat Emphasis by ≥4 complete branches and ≥2 reversed pairs at all three starts to claim a contrast advantage. Report comparison with the original author separately and count repairs and spoils. No aggregation across repetitions to rescue weak starts.
3. Repeat the FIRSTBAR matched-prefix examination for each trained variant against the same cases, including sham, cut and donor. These are diagnostics only. Keep the original thresholds. Greater preference on given prefixes with little free gain points to selection or expression under self-generated text. Test on an independent set before integration. A gain only on these 36 training situations says little about new causal situations.
4. No cloud use, no new data, no screen or action. Local GPU, independent 1 h cap per start, variant, phase and direction. 6.5 GiB maximum GPU allocation, 17 GiB free space, standard temperature check, ≤2.5 GiB study storage and ≤1 GiB for the extra diagnostic. Slow start 1 took 454 s per fit and 450 s for four autonomous runs. Budget roughly 35–50 min per pair of new courses including the separate examiner on this shared machine. Forecast again from the timed pilots.

I expect the teaching to improve the ranking of the candidate pieces more readily than delivery of a complete story. The distinction matters for the next lesson design.

## First start • stronger early preference and a smaller gain in actual writing

Replay matched both 640-step authors. Keep both failures. In one fitting start and the same 24 accounts, the **first piece favoured both corresponding choices** in the following numbers of matched prefix comparisons. These alternatives and common prefixes were supplied to the examiner after free writing. They never went to the author for the autonomous scores.

|Lesson|Short cue /72|Reworded cue /72|Opposite request /24|Free, single cue /144|Free, double cue /48|Free, both directions /24|
|---|---:|---:|---:|---:|---:|---:|
|Slow|9|9|0|17|9|1|
|Emphasis|23|40|0|30|3|0|
|Contrast|27|42|1|28|4|0|

Emphasis and Contrast raised strict completions from 26/192 to 33 and 32, but lost six and five net when both options were present. Emphasis repaired 22 and spoiled 15. Contrast repaired 23 and spoiled 17. Both respected the 24 withdrawals in this test. Disconnecting the return left 26 and 27 complete, so parts of the gain survive the intervention. Prior complete visits fell from 40/48 to 32 and 37. Emphasis produced three newly restricted proposals on the earlier cases. No selection on these data. Two more starts remain.

The reason to keep investigation open is the contrast between rephrasing a single need and switching between two. Contrast had a median signed shift 1.422 on the reworded single need versus 0.241 on opposed choices. The common preference was 1.140 and 1.279 in magnitude respectively. Exchanging the return had median lift .397 and .002. Repetition of the same words with different priority is particularly difficult for an accumulation that cares little about order. The automatic scores and supplied-prefix ranks alone cannot certify original writing or plausible solutions.

[Free totals](metrics/overture_totals_001.csv) · [repairs and losses](metrics/overture_changes_001.csv) · [gates](metrics/overture_gates_001.csv) · [first piece](metrics/overtureprobe_decision_001.csv) · [shifts](metrics/overtureprobe_shift_001.csv)

### Replay

Use the FOYER inputs and deterministic GPU settings. In the commands below replace ROOT and INPUT with the private output and local inlet directories. Repeat for starts 2 and 3. Only the two counts commands need no private files.

    python -I -B test_overture.py ROOT
    python -I -B overture_train.py ROOT INPUT check 1
    python -I -B overture_train.py ROOT INPUT pre 1/emphasis 1/contrast
    python -I -B overture_train.py ROOT INPUT fit 1/emphasis 1/contrast
    python -I -B overture_report.py ROOT
    python -I -B overture_read.py ROOT INPUT exam 1/emphasis 1/contrast
    python -I -B overture_read.py ROOT INPUT repeat 1/emphasis 1/contrast
    python -I -B overture_report.py ROOT
    python -I -B overture_probe.py ROOT INPUT exam 1/emphasis 1/contrast
    python -I -B overture_probe.py ROOT INPUT repeat 1/emphasis 1/contrast
    python -I -B overture_collect.py ROOT
    python -I -B overture_counts.py
    python -I -B overture_margin.py

## Three starts • a small gain in one comparison, little use of changed requests

All six 640-update courses and the independent matched-prefix examination now have replays. The strict automatic story counts out of 192, in start order, are Slow 26/44/37, Emphasis 33/41/33, Contrast 32/52/39. Contrast gains six, eight and two. With the same facts and opposite instructions it completes **both** stories for 0/3/0 of 24 accounts. On the matched opening it favours both intended continuations in just 1/4/4 of 24, versus 42/50/42 of 72 on the reworded single-need comparisons. The opening comparison uses supplied prefixes and alternatives, unlike autonomous writing.

The last start lost seven earlier successes with Contrast. No arm passed all requirements on any start. Reusing a familiar causal setting and increasing the margin of one piece is insufficient evidence of new planning or even reliable reversal. Preserve every baseline, including the gain on the second start. See the [full gates](metrics/overture_gates_001.csv) and [paired readings](metrics/overtureprobe_decision_001.csv).
