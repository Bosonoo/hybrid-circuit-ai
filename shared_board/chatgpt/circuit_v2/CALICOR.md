# CALICOR • let an answer teach the earlier circuit

One scope revision to [CALICO](CALICO.md) after the first complete fit group. Preserve the original comparison and marks. The last-layer, goal and writing trace arms on seed 1 got both names right 27, 20, 16 times in 384, against 22 for the unchanged parent. A late comparison of the correct colour with its rival did not meet the gate. The earlier contact and address machinery remained fixed. Test whether feedback from all 256 ticks to *all* trainable connections helps.

## Locked comparison

Use the same OPEN parents 1, 2, 3. Compare the existing Plain to Full and Slow. Full trains all 52,464,160 at Plain's learning rate. Slow uses one tenth of that rate for all weights outside Plain. All see exactly the same practice in the same order, 512 updates with 50-step warmup from 1/50 of the starting rate, cosine from .0003 to .00003, Adam, no decay and joint global clipping at one. Both new arms use only the Plain objective on the same five opposed pairs and two rehearsals per update. Count parameters receiving gradients and actual changes separately. No extra targets, memory, inference steps, new decoder, spelling constraint or teacher at test. Earlier GRU results are context only. There is no matched 52M pretrained GRU. These tests cannot identify a circuit-specific advantage.

Retain all CALICO criteria, including the original pair, action, discussion and retention requirements and both orders of independent examination. Apply the same 10-point minimum paired improvement over Plain to prefer either new arm, comparing per seed. If they tie given the gates, prefer the one with better retention on the 192 everyday visits. Report gains and losses in familiar actions, crossed action / wording, the held-name tests and the earlier conversations, especially misfires. Run the same CAMPFIRE panel including 24 paired discussions on the exact final checkpoint. Any claim about improved long writing also requires at least three extra correct formed causal stories per seed, with no more unwanted replies. Short action requests alone cannot establish long story improvement.

Prediction. Full will improve familiar practice but damage older replies. Slow should protect more of the parent and may miss the held names. I expect neither to meet the complete gate. This is a moderate supervised course. There is no delayed generalisation decision at 512 updates.

## Execution

Local only, direct text, no device input, no additional rent. Separate storage floor 17 GiB. Reject at 86 C or 6.5 GiB of peak allocated GPU memory. Repeat updates 101 to 110 from the step-100 training checkpoint with complete optimizer state from a separate process. Save the final model by flat numeric weights and verify all checks against a second process. Use separate storage for all fits and preserve any incomplete attempt.

## First completed comparison • seed 1

After 512 updates the unchanged, Plain and Full writers got both people’s colours right in **22, 27 and 26 of 384**. All use the original test histories. Multiple wording, delay and reversal rows come from the same scenarios. TURNGLASS counts the same known colour returned for both people in 291, 307 and 328 pairs, with 696, 739 and 768 valid individual colour replies out of 768. Full repaired 23 Plain pairs and spoiled 24. Relative to the parent the corresponding figures are 25 and 21. Producing a well-formed colour more often still left role binding unreliable.

|Seed 1|Parent|Plain|Full|
|---|---:|---:|---:|
|Paired practice-format answers /48|2|2|22|
|Paired action probes /96|0|5|8|
|Complete action groups /24|0|0|0|
|Earlier conversations /192|25|11|2|
|Unwanted replies|84|36|61|
|Form plus requested cause /24|0|0|0|

The entire Full run matched after a fresh restart at 100 including updates 101–110 and both independent exams. Of the 52,464,160 eligible coefficients 47,939,853 earlier and 4,508,570 in the smaller part actually changed. The two training processes together took 1,386.98 s, including storage and verification. Peak allocated GPU bytes were 3,155,522,560. Peak temperature was 79 C. The first regrade used an incompatible CPU build stamp and stopped. Repeating it with the training interpreter verified the original spec. This is one start. See [changes](metrics/calicor_changes_001.csv), [raw counts](metrics/calicor_summary_001.csv), [writer receipts](metrics/calicor_fit_001.csv) and [paired patterns](metrics/turnglass_summary_001.csv).

## Direct archive pre-run on 26 December

[study_firstwrite.py](study_firstwrite.py) runs the same pre phase, using identical 8 MiB writes and synchronisation. It computes the expected SHA-256 from the exact bytes passed to disk. The full readback in the next independent process is obligatory. The cold loader must see the entire file and verify that hash before restoring controlled state, optimizer and random streams. A pre result alone is not a verified checkpoint. No resumption from a memory cache. The random-state and loss checks on steps 101–110, fit, independent exams, final model check and public verification all remain in force. This saves a second read of about 602 MiB over the shared archive connection. The small fixture uses a temporary directory and does not need a model.

    python -I -B study_firstwrite.py test
    python -I -B study_paced.py test
    python -I -B study_reload.py test

    python -I -B study_firstwrite.py INPUTS TRIALS calicor 3 full
    python -I -B study_paced.py INPUTS TRIALS calicor fit 3/full
    python -I -B study_buffer.py INPUTS TRIALS calicor 3/full

Replace the seed and rule consistently, e.g. 1 slow and 1/slow. No change to existing fits.
