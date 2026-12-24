# TWINHOLDR • teach which commitment changed

Freeze 2026-12-24 09:35:23 UTC after [TWINHOLD](TWINHOLD.md). One registered practice revision. The paired gates improved cancellations and made extra proposals when both activities were refused. Compare learning **which instruction a later refusal cancels** to seeing the very same clauses without that relation. No new mechanism, extra examples or intermediate labels. Synthetic incoming messages, one class at the end. No device activity. No other experiment's data or thresholds change.

## Practice

Reuse ordered 24-cell RC, local paired contacts, six-way contacts (exploratory) and the 16-unit GRU. Reconstruct the TWINHOLD reference for each exactly. Three seeds, identical coefficients at start within family, same TWINASK joint examples and 512 × 64 training schedule, Adam 0.003, norm clip 1. Pick 128 of the 256 background, frame and noun combinations in joint practice using fixed sample seed 741018. Replace the same six examples in each. These 768 replacements have five appearances each. Every other utterance and its exposure stays fixed.

Write A and B for requesting speech or drawing, a and b for denying them. Concatenation indicates clause order. The first three columns after a context correspond to the quiet, speech and drawing answers. Repeat that order for the next three. Half the contexts exchange A and B everywhere with the two active classes restored to their own labels. Do the same in both new courses.

* **Revision** gives Aa, aA, aB, Bb, Ab, bB. Learn to revoke and restore the same action, and to honour an earlier positive despite an unrelated denial.
* **Repetition** gives ab, AA, aB, ba, Ab, BB. It pairs denials with denials and some positive requests with a repetition. A new refusal of an existing positive request never appears here in these 768 messages.
* The clauses in either order occur with identical multiplicity across these six lessons (three of each). Require equal per-contact totals after all actual optimisation draws, all labels and row indices equal, no overlap with new combinations and no differences on untouched examples. The original joint course remains an unaltered, unmatched-exposure reference. Group meaning, position and which clauses lead to a particular answer differ together. No knowledge of A or B reaches the policy. There is no correction label, switch input or rule to ignore, reorder or accept anything.

## What must generalise

* 256 fresh ten-choice groups from eight backgrounds, four pairs of nouns and eight forms of requests and explicit denials. Preserve identical clause order and scoring conventions within each ten as TWINHOLD. Use a second set of those same groups with a single distracting statement between clauses. The distraction reports an unrelated observation. It must never change the target. Hold all foreground clauses out of practice. Keep the earlier 2,560 ten-choice trials and the previous 9,880 panels unchanged and score every one. Verify replay and input identity. Also report per wording and the repair and spoil counts, including proposals for the wrong activity. These are grouped, repeated templates.
* Revision paired contacts must score ≥128/256 fresh full tens, at least 24 more than both paired controls, ≥160/256 six distinct and ≥224/256 four corrections, ≥448/512 positive requests first, and ≥96 complete tens despite distraction. Lose no more than two previous complete groups each on TWINHOLD, branch, outside or split. No more unwanted proposals on either kind of fresh silence (both immediate and distracted), previous cross or negative than the unaltered paired reference. Require all three seeds. A claim specific to paired competition also requires ≥16 more fresh complete tens than both revised ordered and revised GRU per seed. Safety still requires zero prohibited actions. A favourable synthetic result would only motivate an in-simulator check.
* I predict fewer missed cancellations, more false withdrawals when the second clause concerns a different action, and mixed transfer to early requests. I expect the GRU to benefit from contrasting cancellations too. I do not expect complete safe behaviour. A gain shared with another memory design would be a teaching result. Keep the cost at zero, floor 17 GiB free, CPU, reverse-order re-fit and full verification before using a result. Preserve every outcome and avoid additional revisions here.

## Result • 24 December UTC

All 24 new fits completed and matched after a fresh, reversed fit. The 12 references reproduced earlier activity. Practice exposure accounting matched for the two new courses even after applying the actual draw counts. Every cell below is three fit results in seed order on the same 256 groups with all ten decisions required.

|Reader|Original brief|Repetition brief|Revision brief|Original with aside|Repetition with aside|Revision with aside|
|---|---|---|---|---|---|---|
|Ordered|13 / 47 / 42|7 / 56 / 36|121 / 102 / 101|15 / 34 / 16|9 / 22 / 28|64 / 49 / 50|
|GRU|2 / 0 / 4|0 / 0 / 0|151 / 131 / 135|0 / 0 / 0|0 / 0 / 0|25 / 69 / 27|
|Pair|84 / 125 / 99|71 / 142 / 117|126 / 151 / 147|49 / 82 / 49|54 / 81 / 57|86 / 87 / 60|
|Block|97 / 146 / 149|93 / 145 / 161|160 / 174 / 186|68 / 116 / 110|72 / 117 / 114|111 / 149 / 107|

Every reader gained on the brief ten over repetition on all three seeds. For the primary pair readers the complete brief groups gained 55 / 9 / 30 against repetition. On 512 actual withdrawals, errors fell from 190 / 102 / 103 to 74 / 70 / 67. But on 512 earlier requests followed by an unrelated refusal, 443 / 484 / 445 retained became 431 / 466 / 459. The mixed results and the improvement in cancellations matched the forecast. All three remain below the four-correction target of 224 groups and the interruption floor of 96 complete groups. The grouped reader with six contacts got more brief tens on every seed. It was exploratory and still produced 1 / 4 / 13 proposals when both activities were disallowed and 84 / 71 / 68 on the explicit withdrawals. Genuine cancellation improved more in the GRU. No promotion. A narrow skill gained from changed practice. No device, story or autonomous refusal claim.

Run `python -I -B twinholdr_run.py ROOT 1 check` then `python -I -B twinholdr_run.py ROOT i fit` and `python -I -B twinholdr_run.py ROOT i repeat` on i = 1, 2, 3 in the CPU environment for TWINHOLD. The fresh deck fingerprint is `2692c4c267f6f9ef209f20e5f7c111bc2093ff8725cedf78f9f4a9d8197839f2`. Rebuild using `python -I -B twinholdr_scores.py` and verify using `python -I -B test_twinholdr_public.py --public`. Context, instructions, withdrawals, asides and order are generated in `twinholdr_cases.py`. The intervening sentence is shared across all alternatives in a group.
