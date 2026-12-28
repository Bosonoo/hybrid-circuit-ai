# STAYSTITCH • can the circuit reconsider an earlier option?

Registered after the same-bank diagnostic in [TWINLAMPR](TWINLAMPR.md). On the third start, the first topic lost nearly all assigned influence by the end of the second topic. The other starts sometimes discarded the rejected option during the choice. Test whether changing the training signal for a retained contribution addresses either effect. A retained alternative must not itself authorise a response.

## What changes

The same eight exposures to each of 5,760 prompts, same 1,440 Adam steps, batch 32, .002, clip 1, starts 1–3, step-100 checkpoint and ten exact resumed steps. The same frozen KEYSTONE 52M piece projection, 8,966 fitted coefficients, two 128-current sums and 32 short traces. No additional inputs, roles, writing rules or thresholds at inference. The model does not receive the answers or when to stop reading. This is an isolated observation of a possible input to the writer, with no motor or story claim. Repeat all 1,944 original exams, including swapped states. Keep prior scores, including failed starts.

Guide from TWINLAMPR is the reference. For an incoming piece belonging to topic j, let g be the incoming amount times the fraction routed to sum j. The effective contribution at time T is g times the product of all subsequent retention rates for j through T. Add training losses only as in Guide. The coefficient on the deposit term and on the final read term stays .5 each. Compute the following versions in the same program. Average each loss across pieces within its span, then across the two spans, then across eligible post-choice examples. The first 4,096 examples get identical supervision in all arms. Withdrawals still train a quiet read.

* Stable evaluates −log g by two softplus operations on logits. This removes the epsilon floor and cancellation error in one minus a rounded probability. It leaves the electrical recurrence unchanged.
* Early adds −log of the product of the subsequent holds up to the end of the second topic. Compute this by summing softplus of negative hold logits. Supervise both input spans equally regardless of which will be chosen.
* Full extends that protection through the last heard piece. The final read is free to select either alternative or neither.
* Shared uses the Full time window, averaging negative log holds over both channels at each step. This tests whether generally longer retention suffices. No extra loss on padding. Keep the same direct ordinal loss as Stable.

## Gates and counterexamples

First reproduce Guide's first 110 updates on seed 1 with the old loss, including optimiser. Check stable gradients when the rounded side saturates, accumulated loss against direct products away from zero, masks, label isolation and one-step serial agreement. Confirm input and training receipts against Guide. Training controls cannot enter a real response.

The original strict mass criterion and TWINLAMPR thresholds stand. Require at least 36/48 complete quartets on After, 30 on Syntax, 24 on Delay, 46/48 withdrawals, at least 24 gains per affirmative panel over both Split and scrambled Guide, and earlier task gates. Separately count a deposit repair if all three starts reach 36/48 After and at least 80/96 robustly reversible ordered pairs before selection. For flexibility require at least 80/96 such pairs **on both final banks** on After, plus at least 24 eligible opposing pairs per affirmative panel with ≥90% both following donor on the read-only swap. Use the original 1e−5 and inclusive bounds. Report repairs and losses against Guide, prefer the simplest passing variant within two groups of the best on each panel. Do not promote a detector based on a theoretical read.

Additional untrained test, frozen before fitting. From each original After prompt branch without resetting into a fresh final instruction to use the same idea, choose the other one, or withdraw. Use the eight existing contrast templates in a different position, giving affirmative instructions the same neutral lead. Include both directions and both mention orders. Give neither a new account nor an answer. Score all four choices per group per branch and the whole group, 48 groups. A candidate should reach 36/48 on repeats, 30/48 on changes, 46/48 on cancellations and 24/48 jointly per start. Passing the bank test while failing the real change asks for revision lessons. These are continuing owner messages with no intervening writer response. They do not test a full conversation.

## Limits and replay

Local CPU only, $0, 17 GiB free floor and 1 GiB local receipts, one hour per start per stage, keep negative results. HOME and ROOT as for TWINLAMPR. New code under the same study name.

```
python -I -B test_staystitch.py HOME ROOT
python -I -B staystitch_fit.py HOME ROOT check 1 2 3
python -I -B staystitch_fit.py HOME ROOT pre 1 2 3
python -I -B staystitch_fit.py HOME ROOT fit 1 2 3
python -I -B staystitch_run.py HOME ROOT exam 1 2 3
python -I -B staystitch_run.py HOME ROOT repeat 1 2 3
python -I -B staystitch_report.py HOME ROOT grade 1 2 3
python -I -B staystitch_counts.py
python -I -B staystitch_revision.py HOME ROOT
python -I -B staystitch_revision.py
```

## Outcome • all arms and starts

Twelve fits finished. Exact restart checks on every arm, forward and reverse exams matched. The continuing questions replayed independently in reverse order, including a separate recomputation from the mid-stream branch. [Training receipts](metrics/staystitch_fits_001.csv) · [original groups](metrics/staystitch_gate_001.csv) · [component exchanges](metrics/staystitch_swaps_001.csv) · [revisions](metrics/staystitch_revision_gate_001.csv).

| Start and method | After | Syntax | Delay | Both choices possible on both final states /96 | Same | Switch | Withdraw after choice | All branches including initial |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|1 Guide|48|10|6|0|34|0|48|0|
|1 Stable|48|10|6|0|34|0|48|0|
|1 Early|0|0|0|0|0|0|48|0|
|1 Full|0|2|0|96|8|8|48|0|
|1 Shared|0|4|3|96|12|10|48|0|
|2 Guide|48|12|4|0|39|0|48|0|
|2 Stable|48|12|4|0|39|0|48|0|
|2 Early|45|12|12|50|37|0|48|0|
|2 Full|44|12|12|92|35|35|48|35|
|2 Shared|42|12|12|94|17|17|48|17|
|3 Guide|0|0|0|0|0|0|48|0|
|3 Stable|0|0|0|0|0|0|48|0|
|3 Early|48|12|3|0|0|0|48|0|
|3 Full|47|12|8|93|26|30|48|26|
|3 Shared|48|12|4|96|39|40|48|39|

All columns except support count groups out of 48. Same, Switch and Withdraw score the final branch alone. Initial included in the last column. The four decisions in a group include both topic orders and both goals. Continued withdrawals are different from the immediate withdrawal set where Shared on start 3 got only 24/48.

Improved deposit arithmetic alone reproduced Guide's group scores. On Full, swapping just the final read transferred 92/92 and 95/95 eligible familiar pairs on starts 2 and 3. Guide did not transfer any. On start 1 of Full **all** the familiar pairs were still reachable in both directions in both banks, but no pair was eligible for this read swap. Of the 96 instructions requiring the second idea on that start, none had its strongest piece in that idea, despite all having a second-idea piece with sufficient absolute activation. This is a selection problem that further storage alone need not solve. The examiner never supplies a read during ordinary use.

No full pass. All variants scored ≤12/48 on the changed ending and ≤12/48 with the additional interruption. The prior narrow results for earlier decisions also regress. Keep the original Full fits for a controlled test of the readout because their final banks can still support opposite answers on ≥92/96 pairs in every start. These are component findings, with no keyboard or prose metric here.
