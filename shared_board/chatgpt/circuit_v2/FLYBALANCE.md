# FLYBALANCE • do the particular contacts matter once stronger changes are possible?

Registered 2026-12-24 16:03:54 UTC after [FLYMAP](FLYMAP.md). Only the two previously verified input tables and published ordering. The originally registered equal-weight edge switches moved too little mass, so there is no inference about exact anatomical wiring from that study. This further study leaves the original failure and thresholds in place and explicitly relaxes the preservation of each individual raw contact count. No other connectome, search for a favourable seed or new data.

## Three controlled changes

Work on the directed raw-count matrices separately. One contact is a unit of weight. One edge is a positive cell in a directed matrix. Keep dimensions, sign, total contacts, both endpoint degrees, every receiving total, the receiver normalisation and the supplied ordering in all three alternatives. Use seeded draws, 256 attempts per positive edge in each direction. No evaluation guides any switch.

* **Balance** exchanges two nonzero edges for two zero positions across different senders and receivers. Keep their weights with their receivers. With unequal weights compensate the change to the two senders via other receivers with both contacts, never taking a positive cell below one. Skip an impossible exchange. Randomly transpose for half the attempts, so either sender or receiver can supply the compensating contacts. Exact *both* strength totals and *both* degree sequences. This can alter the distribution of individual edge weights. Track the change as well as support.
* **Weights** keeps all links in place and redistributes counts around fully occupied rectangles. A bounded equal and opposite change on each corner preserves both node strengths and both degrees. This measures the importance of the strengths with the original topology. The overall distribution of edge weights can again change.
* **Inputs** uses degree-preserving edge swaps with each weight following its receiver. Each receiver retains its incoming weight multiset. Outgoing strengths may change. This checks whether movement of strong links, hard under all the other constraints, is consequential. This is a looser control. Preserve the original weak, equal-weight switch in the comparison as well.

For each diagnostic report half the raw L1 difference divided by total contact count, edge count, overlapping support, old mass now at empty locations, incoming and outgoing changes and normalised discrepancies. Mark balance and inputs weak if **either** direction moves <15% of the original mass off the original support or <15% of the edges off support on any seed. For weights check ≥15% normalised raw L1 movement on each direction. No proof of uniform sampling of all possible wiring. Treat these as perturbations rather than a random-graph significance test.

## Task, held exam and decision

Retain the six identities and matched synthetic 512 updates. Model and scoring are the same as FLYMAP. Compare all three new arms, the original measured, sham remapping, equal switches, readdress, one-sided return and the six FLYFOLD comparators. Fit three seeds under deterministic one-thread CPU, no spending or physical actions, keep 17 GiB free. New arms have 346 trainable coefficients and 49 changing values each, same starts outside the fixed wiring, no new reader, and the same ten-update recovery test. Verify the old saved parameters by hash and reproduce their held predictions. Check held endings never used by FLYMAP or in practice, indices 448–575 with the same shuffled list, new prefix seed 2431209. Test the new three-event ending alone, with 21 extra preceding events and with 45. Require six starting owners and both orders right for one of 128 complete groups. Preserve every error and compare the groups fixed and broken on each contrast. Earlier 24 and 48 results remain diagnostic.

A topology signal here needs ≥12 extra measured groups over both balance and inputs, readdress and return on both new long panels on every seed, with strong controls and at most 2 groups different under coherent relabelling. A benefit of the particular weights separately needs ≥12 over weights on both lengths and every seed with strong weight movement. Require 96 correct groups on both new long panels and ≥12 above the smooth, island and both matched GRU baselines at each length on each seed for an engineering preference. Lose at most 2 groups on the short panel relative to smooth. Report controls even when movement is weak. I predict stronger changes in support and a decline in the least constrained variant, no reproducible engineering preference. Even a pass could only support a particular wiring in this small supplied-symbol task. It would need to transfer to the 52M writer before any claim of a reasoning improvement.

## Pre-fit movement check

All nine seeded perturbations passed on the first draw. Balance moved 69.41 / 72.48 / 80.21% of original mass away from the original outgoing support, and 69.61 / 79.59 / 70.13% on the reverse. Every total and degree was exact. Inputs moved 73.69 / 71.90 / 71.64% and 68.01 / 78.43 / 67.12%, changing outgoing strengths. Weights held every edge in place and moved 47.58 / 40.35 / 45.27% and 46.41 / 41.22 / 43.52% of contact mass. These controls meet the movement check. A changed connection does not imply a changed decision. Verified all 256 fresh endings against the practice and preceding study decks.

From the V2 directory use `python -I -B flybalance_cell.py SOURCE` and `python -I -B flybalance_cases.py`, then `python -I -B flybalance_run.py fixture`. For the actual private replay use `python -I -B flybalance_run.py ROOT SOURCE fit 1 2 3` then `python -I -B flybalance_run.py ROOT SOURCE repeat 3 2 1`. Use the same private source folder as FLYMAP. Fitted comparators are hash-verified and retested against the original held predictions. No original training or study files are modified.

## Result • 24 December 2026 UTC

All 42 attempts have matching replays, including nine new fits. Each number counts one of the same 128 paired histories, requiring the whole set of 12 owner decisions to be correct. The short, long and double columns have 3, 24 and 48 events. Values are seeds 1 / 2 / 3.

| Wiring | Short | Long | Double |
|---|---|---|---|
| Measured | 128 / 128 / 128 | 64 / 65 / 18 | 2 / 3 / 0 |
| Consistent relabelling | 128 / 128 / 128 | 64 / 65 / 18 | 2 / 3 / 0 |
| Weak equal-weight switches | 128 / 128 / 128 | 10 / 77 / 1 | 0 / 11 / 0 |
| Address order changed | 114 / 128 / 128 | 0 / 0 / 5 | 0 / 0 / 0 |
| Mismatched return | 128 / 128 / 128 | 4 / 4 / 7 | 0 / 0 / 0 |
| Balance | 128 / 128 / 128 | 12 / 1 / 8 | 0 / 0 / 0 |
| Weights | 128 / 128 / 128 | 2 / 13 / 21 | 0 / 0 / 0 |
| Inputs | 128 / 128 / 128 | 1 / 28 / 45 | 0 / 0 / 1 |
| Smooth neighbourhood | 128 / 128 / 128 | 38 / 71 / 19 | 2 / 12 / 0 |
| Islands | 128 / 128 / 128 | 0 / 52 / 0 | 0 / 11 / 0 |
| Hybrid | 128 / 128 / 128 | 0 / 10 / 11 | 0 / 0 / 0 |
| Six slots | 128 / 128 / 128 | 7 / 48 / 0 | 0 / 8 / 0 |
| Tied GRU | 128 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| Plain 49-state GRU | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |

**No preference passed.** The measured circuit led Balance by 52 / 64 / 10 groups at 24 changes. This is interesting evidence that a particular arrangement can help against one which has the same number and weight of links at each end. Yet smooth beat it on seeds two and three at 24, and the registered lead over Inputs reversed on seed three. My expectation of a consistent cost for that looser control was wrong. Changing only contact counts on fixed edges sometimes helped as well. The 48-change result is too close to zero to prefer any design. We measured an exact relabelling control, substantial perturbations and a failure to meet the engineering threshold, as predicted. See [all comparisons](metrics/flybalance_panels_001.csv) and [tests of the separate claims](metrics/flybalance_decision_001.csv).

The learner received clean currents naming the people and the type of event. This task grants the hard part of reading a story. The connection tables give the counts between two sets of cells, without the shape of individual branches inside a neuron. [FLYSTITCH](FLYSTITCH.md) changes the length of practice with the same raw exchanges before making a further architectural decision.
