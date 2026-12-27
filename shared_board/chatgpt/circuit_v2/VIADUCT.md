# VIADUCT • how long can an electrical association carry a request?

## Frozen component question

The original [mixer](LOOM.md) follows a signed 64-current header to a second row of spelling evidence. [BRIDGEWORK](BRIDGEWORK.md) earlier found two reads useful. [LATCHKEY](LATCHKEY.md) uses familiarity of a current word before deciding what it refers to. None establishes whether longer paths are available to a writer or how to stop when a path ends. A two-query writer cannot tell us by itself what a third query would have found.

This is an examiner study of the existing 64 × 256 binding memory in the three PATCHWORK Mixed parents. No fitting or modification of an existing checkpoint. Each key is the normal unit-length signed word address. Every value contains a 64-sign header and six 32-sign spelling segments. Decode by maximising the ordinary unmasked score over all 4,096 pieces, with an end included. A tie within 1e-6 is a failure. No list of names or destinations is offered to the reader. No partial marks for the right first piece.

## Controlled scenes

Two objects travelling in distinct chains of nested locations. One to six edges per chain, 48 matched pairs per depth. 24 pairs with ordinary words, 24 using invented addresses for intermediate places. Final locations ordinary, at least two different outcomes possible. Reverse one contact on each of two roads between a pair of accounts. Keep all the words and number of contacts. This should exchange the actual destinations. Independently shuffle statements within a history, with matched ordering across versions. Both objects queried independently from the same retained contents. Count all four answers together. Test each of the three seed-specific trained contact maps on this same set. Do not count repeated stories as independent histories.

* Learned deposits. Ordinary location claims, on short lines with at most four facts per turn. The bank alone changes during this diagnostic. No dialogue turn, reply or answer is provided. Include literal nested phrases, plus a more familiar “at” version. Both are constructed language. They may fall outside the trained pattern. Report one-edge recall from the same retained bank for **every** source and the fraction of complete chains with every link available separately.
* Exact contact diagnostic. Bypass the learned location detection, give one unit of deposition to each actual connection, using the identical input spellings and keys. The arrangement of links is a privileged examiner input in this arm. The examiner supplies the initial word address throughout. Compare the original bounded residual update to four simultaneous correction sweeps within each submitted line. For the latter start at the original retained bank and apply four half-sized residual pulses using the **same** computed write strengths. Carry no external history, temporary row index or shadow bank between lines. Multiple pulses are extra computation, can affect weak deposits and can damage earlier memory. No additional fitted parameters.
* Trace the ordinary normalised return and a saturating version that applies tanh at gain 3 to the header before normalisation. Both read only the actual matrix. Hold commitments unchanged while reading. A fixed end at the true depth is a privileged upper diagnostic, not a deployment policy. Separately compare one, two, six, and a blind electrical stop after the last nonempty return. For this stop, read the next candidate and continue while its raw header RMS is ≥0.55, limited to six useful hops. Retain the preceding spelling at the first weak look-ahead. Use an empty response if the first is weak. Count all probes including the one needed to stop. Track early and late stops and incorrect but determined choices. This threshold is a hand-set hypothesis, not a learned initiative claim.
* Strong propagation screen. For each start require 36/48 four-way successes with the **blind** stop, at every length 1–4 in both language versions. Require ≥12 net additional four-way successes over two passes at lengths 3 and 4. For an incremental improvement to pursue on the current writer require at least 12 net four-way gains over the unaltered blind path at depth 4 in the same language version for each start and at most two losses each on depths 1 and 2. Do not use ideal contacts to earn either gate. Report longer failures. An ideal recovery coupled with poor learned links calls for better writing. Isolated links surviving while complete paths break calls for better propagation. Failure after the examiner supplies the links cannot alone establish that a different native memory would fail.
* CPU single thread, 3,600 s per seed and phase, local only, 17 GiB reserve. Repeat with independent batch order. Match activation hashes and integer decisions. The alternatives are algebraic controls on these same learned banks. No matched 52M GRU is available. This test measures evidence before interpretation, generation or device output.

Prediction. Two passes should remain competitive at two edges. I expect a pronounced decline by four, with most of the loss on novel language in the deposit step. A saturating header might repair drift with good links, at some risk to borderline reads. I expect failure at the unassisted stop on the longest chains. No increase in scale or commitment to a mechanism on the strength of a component result.

## Checks and implementation

The 576 accounts and all 84 synthetic location, item and container words were frozen before scoring. All three tokenisers supplied distinct addresses in the spelling vocabulary with at most four pieces per word. Three cards are required for the longest history, each with at most 24 words. The first trial stopped in a parity check before a file was scored. Reading two positions at once did not reproduce the original single-question decoder at all six positions. Use the original one-at-a-time arithmetic on the same matrix for **every** query and heading. Compare the first two probes for both sides to the original read function at every spelling value before decoding and again after decoding. The target, threshold, masks and cases are unchanged. A call count for the blind alternative is the cost up to a weak probe or the sixth pass. All six probes are always measured for the fixed-depth controls.

    python -I -B viaduct_cases.py INPUTS
    python -I -B viaduct_probe.py INPUTS exam 1 2 3
    python -I -B viaduct_probe.py INPUTS repeat 1 2 3
    python -I -B viaduct_probe.py INPUTS grade
    python -I -B viaduct_counts.py

## Results

All three frozen models and independent reverse replay passed the numerical checks. There are 48 opposite-account pairs per row and depth. Success here requires all four final spellings to be right, including stop. A first word address was supplied by the examiner. The blind electrical rule had to decide when to stop. These are component diagnostics, with no generated text or hand action.

| Form, four edges | Original | Four pulses and saturating return | Given exact depth after both changes | Every edge separately after both changes |
|---|---|---|---|---|
| in | 14 / 5 / 19 | 43 / 11 / 40 | 47 / 31 / 46 | 47 / 24 / 46 |
| at | 6 / 3 / 17 | 38 / 7 / 35 | 48 / 14 / 45 | 47 / 13 / 45 |
| supplied contacts | 28 | 46 | 47 | 47 |

Identical supplied-contact values across starts count once. The second start in particular both failed to write some relations and stopped too early. With “in”, even when it had encoded every edge exactly, it missed 13 of 24 groups after the changes. Of 192 individual paths, 74 stopped too soon. With “at” this happened on 113 paths. On start 1 “in”, a four-edge gain of 29 breaks down into 21 for changing the deposits alone and eight more for saturating the heading. At five edges both changes yielded 43 / 16 / 44 for “in”. At six they reached 45 / 7 / 41, aided by the hard six-read ceiling. The prediction of uniformly poor longest chains was wrong. Supplying just the right **depth** still leaves substantial errors on start 2. It is possible to arrive at a destination even when a single isolated link's spelling is not exact, since the next read uses the 64-value header.

Both registered gates failed for all four methods as an all-start decision. The two strongest starts getting far more right is reason for a controlled revision. The weak start stays in all tests. See `metrics/viaduct_summary_001.csv` for all lengths, matched controls, losses and novel intermediate labels.
