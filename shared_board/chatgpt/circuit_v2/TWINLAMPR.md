# TWINLAMPR • teaching the two parts of a delayed choice

Registered before training. In [TWINLAMP](TWINLAMP.md), providing two independent sums did little when the user decided after presenting two options. Test whether **training feedback** on when to separate and when to select resolves the problem, keeping Split's electrical recurrence, state, tokens and inference identical.

## Comparison

Original Split is the no-extra-loss control. Add four fits per start. All are Split, with identical initial weights and stream, same 8,966 trainable coefficients, frozen 52M KEYSTONE input projection, 32 hidden values and two 128-value sums. All crossed arms perform the same calculations. Only loss coefficients or target assignments vary.

* Store adds a loss on contributions when first seeing the two options. For pieces in the first span, encourage total incoming weight and the first side. For the second, encourage the same amount and the second side. Mean negative log incoming weight for each of the two spans, then mean over examples. This teaches order before the decision, never knowledge of that future decision.
* Choose adds binary cross entropy at the final read. Use (1,0) if the owner chose the first idea, (0,1) for the second, (0,0) on withdrawal. Average over both currents, then over examples. Use raw logits to allow repair of saturated rates.
* Guide adds both losses, each with coefficient .5 (the same .5 for its isolated arm). Shuffle uses both with a balanced random permutation of side identities, common within each four-way group but independent across groups. This preserves timing, amount and complementarity while breaking consistent roles. No extra training examples. Only the 1,536 training post-choices receive these terms, plus the 128 withdrawals for Choose. Earlier tasks keep their original loss. All labels, indices, and sentence lengths are excluded from the single-step input. The final state can be sampled at any padding length without advancing a contact.
* Audit all 384 quartets, 128 withdrawals, identical order, tokens, exposure, labels and common initial weights. Preserve Split's 1,440 steps × 32, eight epochs, learning rate .002, Adam, norm clip 1, step 100 and restart 101–110. Three starts (1,2,3). Require identical first hundred and ten histories across the original and an auxiliary-disabled test path on start 1. No inference-time targets. Use the identical 1,944 prompts, true causal read, interventions, reverse replay, exact pass rules, training hash receipts, 1 h per start per stage, <1 GiB artifacts, 17 GiB local reserve and no rental.

## Decision

Use the earlier thresholds per start (After 36/48, Syntax 30/48, Delay 24/48, withdrawal 46/48), ≥24 complete group gains over both the old Split and Shuffle on each of the three affirmative panels. Demand the old gates too for readiness, including cancellations and early role reversals. In the read-only exchange, require at least 24 originally correct opposing pairs per post-choice panel and ≥90% to follow the donor in both directions for a read mechanism. Keep the separate evidence exchange, sham and whole exchange. Also report the mean absolute reversal change in the first read and the count with larger contribution for the correct topic. Prefer the simpler single auxiliary if it qualifies and loses at most two groups per panel versus Guide. No claim about deployment until ordinary spontaneous writing, ability to refrain, prior skills and combined sessions survive.

```
python -I -B test_twinlampr.py HOME ROOT
python -I -B twinlampr_fit.py HOME ROOT check 1 2 3
python -I -B twinlampr_fit.py HOME ROOT pre 1 2 3
python -I -B twinlampr_fit.py HOME ROOT fit 1 2 3
python -I -B twinlampr_run.py HOME ROOT exam 1 2 3
python -I -B twinlampr_run.py HOME ROOT repeat 1 2 3
python -I -B twinlampr_report.py HOME ROOT grade 1 2 3
python -I -B twinlampr_counts.py
```

Here HOME is the private root and ROOT its input bundle as for TWINLAMP.

## Result • all three starts

All 12 fits and both evaluations per fit finished. The disabled auxiliary reproduced the existing 110-update trace before fitting. On the same 48 groups, the original Split, Choose alone and Shuffle each scored zero after the choice, on every start. Store alone gave 11/6/0.

| Guide | After | Syntax | Delay | New withdrawals | Mean absolute change in first read on After |
|---|---|---|---|---|---|
| 1 | 48 | 10 | 6 | 35 | .543 |
| 2 | 48 | 12 | 4 | 48 | .763 |
| 3 | 0 | 0 | 0 | 48 | .818 |

The standard After ending follows known patterns. All 192 individual requests met the strict criterion for starts 1 and 2. The third start got 57 individual requests correct and never chose the first topic correctly. Its read current changed the most. On the two passing After sets, exchanging just the read between two good opposing histories transferred **zero of 96** eligible pairs on either start. Individual donor-directed successes were 85 and 89 out of 192, respectively. Exchanging both retained evidence and final read reproduced all 96 pairs per start. This distinguishes storing useful alternatives until an instruction, and being able to reverse the decision by changing only the read after the instruction has been processed. None meets the transfer or the mechanism threshold.

[Numeric screens](metrics/twinlampr_gate_001.csv) · [breakdown](metrics/twinlampr_summary_001.csv) · [swaps](metrics/twinlampr_swaps_001.csv).

### Frozen diagnostic after this result

Check where a second answer becomes unavailable. Same Guide fits on the original paired cases, no new fitting. Hold incoming pieces, model and readout fixed. Record the two nonnegative retained contributions for every piece **before** the final choice instruction (end of the second topic) and **after** the whole question. From this single bank, ask whether any bounded pair of nonnegative read factors could satisfy the complete criterion for either alternative, then count how often **both** are possible. Separately try the assigned pure ordinal reads and the two actual reads on the same pre-choice state. Compare relative contribution to each channel when writing and the attenuation during the command. Trace the final read and the reversed donor's read with the original observer. Reproduce the existing input, state and current hashes. Use deterministic CPU only. These are privileged observations, never author inputs. Count robust solutions at minimum separation 1e-5, possible solutions including boundaries separately, and replay the strict examiner test on each robust witness. If ≥80 of 96 ordered pairs support both readings before instruction and ≤24 after, test protecting the two alternatives. If fewer than 48 support both even before, revisit the deposit first. A later structural explanation remains a hypothesis. Local only, one hour per start, $0.

## Where a choice becomes unreachable

The [first screen](metrics/twinlampr_support_001.csv) measures each instruction against **its own intended topic**. Before the instruction the two source states are necessarily identical, verified piece for piece. Once the instruction is processed the two banks can differ. Counting two right answers on those two different states overestimates continued flexibility. The [stricter follow-up](metrics/twinlampr_same_001.csv) therefore tests both topics on each individual bank. For a potential strongest piece, the remaining constraints are linear on either edge of the two-channel read square with maximum coefficient one. Scaling up to an edge preserves strict rank, majority and the lower threshold. Intersect all the resulting half-lines for each candidate. Recheck the witness. Boundary-inclusive and robust counts agree on dual support here. A mathematical read is privileged. It can differ from anything attainable by the actual hidden state.

| Start | Before, both possible | End, both possible on each side of the pair | End, both possible on each side, Syntax | End, both possible on each side, Delay |
|---|---|---|---|---|
| 1 | 96 | 0 | 72 | 56 |
| 2 | 96 | 0 | 72 | 29 |
| 3 | 0 | 0 | 0 | 0 |

Out of 96 ordered pairs on each set. The Before column holds on all three sets. On familiar After, both working starts still support both choices if the first idea was selected (96/96). They never support both when the second was selected (0/96). Changing the final read alone cannot reverse those choices. Each actual choice can still be right. This asymmetry accounts for the zero-pair result without assuming the final read is unused. The instruction itself may be selectively discarding a rejected idea. The cost concerns later revisions. Preserving an option after a choice is not permission to use it.

On start 3, the mean assigned **first** topic contribution is 2.137 at deposit, 1.003 by the end of that topic and below the recorded precision at the end of the second topic (starts 1 and 2 retain 6.880 and 6.957). The mean minimum intervening hold on this channel is .00132, against .99958 and .99540. Both weak initial routing and severe attenuation are present before selection. This locates a failure on this readout. It says nothing about absolute erasure of information elsewhere in the writer. Counts use the original attention-mass observer. They do not measure authored stories.

```
python -I -B twinlampr_access.py HOME ROOT
python -I -B twinlampr_same.py HOME ROOT
python -I -B twinlampr_access.py
python -I -B twinlampr_same.py
```

Last two commands recheck public receipts without private checkpoints. To reconstruct the table, group the capacity shards on seed and panel at time after. Sum dual on even indices multiplied by dual on the immediate following odd index. All values for strengths and holds are scaled by 100,000,000. The contact receipts and archived pre/post read replays were checked, including alternative thresholds on ties and a 250-case comparison with a numerical grid.
