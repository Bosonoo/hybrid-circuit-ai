# One revision, learn the direction of a write

The first TWOENDS replay gained 91 of 96 complete passive answers. It lost 40 of 96 on joined clauses. With both directions, only two opposite transfer pairs worked. In the same seed the earlier orientation got 94 on taking, the reverse 92 on giving. These are diagnostic results from separate fixed circuits. An examiner choosing the best answer for each case would conceal the error.

Freeze the design now. Finish all three earlier replays before fitting. Move on if every earlier seed shows ≥40 more passive worlds with both directions than normal and fewer than 48 matched successes on give and take. Otherwise keep the idea untested and examine the difference. No further revision of this study. No new paid work.

Keep the original CAESURA links, query, vocabulary and answer heads frozen. Reuse the observed currents for the current word and the three immediately preceding it within a sentence. Predict two permissions on the key, one for binding to the already present event and the other for lingering into later events. Multiply each by twice a sigmoid so both are initially one. This adds a linear map of 386 coefficients and no state. It sees no future words or event boundaries beyond the existing punctuation contact. Use three learned conditions. Train both permissions, tie them by averaging the logits, or allow different permissions seeing only four repeats of the current word. Match coefficients, code paths and practice. As a recurrent comparison, continue the earlier GRU with all parameters available. Its advantage in adjustable weights, and the much larger electrical state, both count. Keep unchanged one-way and both-way references.

Three seeds, 1,024 batches of 16 fresh cross-group examples per fit, same on all arms within a seed. All four owner and usability assignments share a wording in the lesson. Preserve the three categorical losses used in CAESURA. No label on either permission. Include active, passive, joined, earlier reverse and transfer wording. Mix opening and status placement independently. Predict familiar transfer verbs in new frames and keep separate completely new transfer verbs. Compare cue and bank swaps, and switch just the learned permissions between opposite histories. Receiver nouns, question, mark positions and status stay fixed for the permission exchange. An identity exchange must match. Score whole responses on every question and all four assignments.

Require in **every** seed at least 80/96 give and take assignments correct both ways, ≥80 on each of active, passive and joined, ≥38/48 owner pairs and 16/24 groups in all five, and no more than three net lost worlds on any of the twelve older panels versus the original forward direction (normal). An unchanged choice of tool and effect is mandatory in all three frozen-head variants. Require ≥70/96 correct in both directions on fresh held combinations with extra words, and separately ≥70/96 for transfer to unknown verbs. Those 96 include two account orders on each of twelve new unordered worlds. Require ≥20 more matched successes on both known-verb sets than tied, current-only or either untrained reference, plus ≥10 over the GRU, and a decrease of ≥30 after the permission exchange. Inspect the donor's answer as well as a loss. No unqualified gain unless all gates pass. Expect selective gain on verbs known from practice, no reliable transfer to new verbs and some earlier losses. Test the observed-word timing change in isolation before trying it in a writer.

## Exact comparisons

Start from the verified CPU [CAESURA](CAESURA.md) files. The new contacts see only local letter voltages. Each sigmoid feeds a multiplicative key current. Controls share all 386 allocated coefficients, with intentionally restricted effective rank. The earlier circuit and GRU are nearly matched in parameter count. The GRU has many more trainable parameters in this continuation. It also had a poor starting point. The frozen item and signal readout may cap scores on the earlier reverse set even if every person-object binding were correct.

The original take and give questions are reused checks. For the fresh matched set, keep the verbs, change the frame and replace all the unordered job and tool pairings with twelve untouched combinations from the four original groups. A second mention order is a repeated observation. The second transfer set shares those twelve worlds but replaces both verbs. Strings, their opposite counterparts and the teaching schedule will be archived in the case generator before fitting. The decision above holds irrespective of how many templates were already familiar to the earlier fit.

Use Adam at 0.003 with norm clip 1, no weight decay and one CPU thread. Verify unchanged initial behaviour, nonzero gradient, exact training continuation from step 100 for ten updates, one-word and vector implementations, and independent re-evaluation in another process. Do not train until the three earlier locked replays confirm the numerical prerequisite. This study concerns only three-category answers. It cannot establish free-form speech, a generated story, general reasoning or safety.

## Admission and exact runs

On the frozen earlier fits the passive differences were +91 / +92 / +92 of 96 and opposite pairs 2 / 3 / 4. Both conditions for the single revision hold on each seed. The script checks all six earlier conditions on all three seeds again at fitting time. Use the same local CPU bridge as [TWOENDS](TWOENDS.md), setting the experiment root outside the repository. The inspection step discards its test updates. The fit restarts after 100 and must reproduce the next ten.

```powershell
foreach ($i in 1,2,3) {
    foreach ($phase in 'check','pre','fit','exam','replay') {
        python -I -B twoendsr_run.py $env:CIRCUIT_V2_HOME $i $phase
        if ($LASTEXITCODE) {throw $phase}
    }
}
python -I -B twoendsr_scores.py
python -I -B test_twoendsr_public.py --public
```

## First re-evaluation

In the first learned fit, 92 of 96 opposite pairs succeeded with the taught verbs, versus at most 11 in the four simpler comparisons and zero with this continued GRU. On different constructions with those verbs, 88 of 96 versus at most ten and zero. Exchanging the two learned permissions at each word broke every one of those successes. Both opposite answers followed the donor on 91 and 88 pairs respectively. With unfamiliar verbs there were zero paired successes. On individual responses, active was 95, passive 93 and joined 45. The earlier one-direction version had all 96 joined. The broader test fails. Reusing these currents in a writer would require a new test.

## Second re-evaluation

The second learned contact gave both answers on 94/96 opposite assignments versus at most 3/96 in the four simpler comparisons and zero for the continued GRU. With additional unfamiliar phrasing around these same verbs, the figures were 90/96, at most 14 and zero. After exchanging permissions, each earlier paired success failed. The two answers followed the opposite histories on 93 and 90 pairs. New verbs again gave no paired successes. The same fit scored 89 active, 95 passive and 28 joined against 96, 2 and 95 respectively with the basic forward contact. Preserving older answers remains an unsolved part of this test.

## Last fit and decision

On the third fit, the opposite pairs reached 96 and 94 of 96 on familiar and fresh descriptions using practised verbs. The strongest of the four simple alternatives scored 5 and 24 respectively. The small continued GRU had zero on both. Swapping the two permission values moved all 96 and 94 successes to the donor. With unknown verbs the circuit got all 96 individual give questions but zero of the 96 take questions. This is an especially clear example of the risk of scoring just one direction. Joined clauses fell 96 to 40, active 96 to 91, and passive rose 1 to 96.

|Opposite jobs on both questions, of 96|Seed 1|Seed 2|Seed 3|
|---|---:|---:|---:|
|Taught verbs|92|94|96|
|Taught verbs in fresh combinations|88|90|94|
|Unknown verbs|0|0|0|
|Simple alternatives, best in first row|11|3|5|
|Simple alternatives, best in second row|10|14|24|

The test reuses four permutations per underlying record and repeats cases across seeds. All three fits used directional evidence and lost substantially on older constructions. This is a specific improvement with a failed retention gate. It does not establish general understanding of transfers. [TWILL](TWILL.md) separately checks whether freely generated answers benefit.
