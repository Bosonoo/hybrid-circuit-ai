# INKVEIL • what does the writing trace contribute?

[CABSHIFT](CABSHIFT.md) located a large effect in an entire group of 258 numbers. [This test](inkveil.py) separates the 128-value trace from its delayed projection, speaker and availability. It uses the same final two MILEPOST writers per seed, the same 270 histories and the same opposite pairs. The outcome is a second station **and stop**. The explicit question already supplies the origin. The implicit question contains “there” instead. The gate still needs correct responses on the same model without examiner interventions.

## Fixed questions before scoring

1. Can we reproduce the stored writing trace for a single station without any previous request? Run a blank request and one ordinary single-station reply for each of the 23 practised station codes, all weighted equally. Compare a held history carrying a valid output with the corresponding stored vector. Record exact agreements and whether the vectors are distinguishable. Their distinguishability does not show the writer can use them.
2. Is it the average trace, the difference between letters or some other value in that group? Keep the normal trace, set only the 128 values to zero, set the other 130 to their reset values, replace the 128 by the practice mean, halve them, or subtract the mean and halve. Both half versions remain in bounds. The difference between the two half versions specifically tests removal of the common component at identical scale. The initial prediction for Implied is at least 243 explicit successes on resetting the 128 alone, at most 27 on resetting the other values or supplying the mean, at least 216 with centring, and a ≥54-answer advantage over halving alone. Require the effect on all three starts. Include the Named results.
3. Does the time of reading matter? During the next request hold the writing memory and show its signal everywhere, nowhere, only on the one location where the prompts differ, or only outside that location. Verify it was held during every question segment and restore its full value before processing the first emitted token. Check the segmented sham against the original method bit for bit. Exact word location here comes from the examiner. There is no learned rule for where to read yet.
4. Repeat the above on the paired donor's 128 values. The other 28,069 numbers stay in place before starting the question. For evidence of using “there” require ≥216/270 correct second answers, ≥108/135 complete opposite pairs and at least 100 of those switching to both donor destinations on exchange. The first spoken answers have to have been correct for the pair to count. Include stops, invalid responses, ties, repairs and spoils. An examiner-made change to the trace cannot qualify as a deployment improvement.

This is a frozen diagnostic, no training, device access, personal data or rental. Keep the CABSHIFT resource limits and exact conditions. Use the same environment, repeat both exams in fresh processes with reversed condition and batch order, then reduce the two identical tapes. Repeat with seed 2 and 3. The optional MIDLINE_COPY input is identical to the canonical model and does not supply a reply. Preserve the earlier MILEPOST and CABSHIFT replays.

```
python -I -B test_inkveil_public.py test
python -I -B inkveil.py INPUTS TRIALS 1 named implied
python -I -B inkveil_scores.py INPUTS TRIALS
python -I -B test_inkveil_public.py
```

The last check uses only outcome tables and the public scoring programs. The items table has one symbol per result in TESTS order. Its indices use the same tie, stop, invalid and 23 station alphabet as [CABSHIFT](CABSHIFT.md). The 40 readings per history are related interventions, never 40 independent histories.

## First paired result, 26 December at 20.43 UTC

Every valid first station reply in both conditions left exactly the same 128 numbers as the same isolated letter after a blank request (270/270 each). All 253 unordered letter pairs were distinguishable in both. For a uniform draw over the 23 letters the squared length of the mean, divided by the mean squared length, was 99.62% in Named and 99.72% in Implied. Both share a large common component. The writer's response to it is different.

|Writing intervention|Named explicit|Implied explicit|Named “there”|Implied “there”|
|---|---:|---:|---:|---:|
|Native and sham|269|7|4|10|
|Zero the 128 stored values|270|252|5|7|
|Reset the other 130 numbers only|269|7|4|10|
|Mean of the 23 contacts|268|7|3|10|
|Half the stored values|270|140|1|10|
|Half the difference from their mean|270|253|5|7|
|Mute during the question only|270|252|5|7|
|Allow during the reference only|270|226|4|7|
|Allow everywhere except the reference|270|6|3|11|

Each score out of 270 second journeys. Two identical 10,151-tick proofs per condition. In Implied, removing the shared component at half scale repaired 247 explicit answers and spoiled one relative to the original. Swapping the writing values changed 8/270 original implicit answer codes. No access gate. On the explicit diagnostic the mean test met all single-seed predictions. The common part carries no station identity under this comparison. It can still carry useful information about the kind of turn. Removing it permanently, or picking the correct location by hand, could damage other tasks. The reach of any conclusion here is one seed, one-letter replies and this pair of lessons.

[Calibration](metrics/inkveil_runs_001.csv) · [answers and changes](metrics/inkveil_effects_001.csv) · [gates](metrics/inkveil_decisions_001.csv).
