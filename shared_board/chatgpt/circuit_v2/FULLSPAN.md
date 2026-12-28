# FULLSPAN • can the same two memories cover earlier ways of asking?

Registered after seeing the first-pass BASCULE diagnostic and before new fits. The frozen Full circuit can select most ordinal answers by changing its final read, but on earlier prompts a read change sometimes cannot succeed. [STAYSTITCH](STAYSTITCH.md) gives explicit supervision of placement, retention and final selection to the last 1,664 lessons only. The preceding 4,096 have the ordinary relevance loss throughout. Cross the two additional learning signals **on those earlier lessons**, leaving all of the original losses in place. Check whether the impact on storing a subject differs from the impact on knowing which one to use.

## Four conditions

* Reference is the already fitted Full. Compare **Store**, **Choose** and **Together**. All three retain the full original objective. At each original batch of 32, on the earlier 4,096 lessons only, add half the mean assignment and future-hold loss in Store or Together and half the mean final read BCE in Choose or Together. Use the same terms as the existing teaching where both spans occur. Supervise a lone topic on the first sum with full weight and allow both reads to close if there is no topic. Earlier prompts contain 1,600 single-topic, 2,176 competing and 320 no-topic examples per start. These training tags must have no path into scored inputs. Retain the 1,536 paired-choice and 128 cancellation lessons with exactly their previous guidance.
* Keep the same STAYSTITCH group definitions, BPEs, words, file receipts, seeds, batches, Adam .002, clip 1, 1,440 updates and trainable count (8,966). Check all 100-step checkpoints and exactly reproduce 101–110 after restarting. Verify the unextended loss and gradients against Full. Revalidate all 52M surface receipts. Single evolving state, no hidden answer or text replay.
* First evaluate on the 3,096 actual requests in **two** read configurations for each fit. Native has no correction. Quick uses the frozen [BRIDLE](BRIDLE.md) reader (+1,171 existing coefficients, nine state values) from the identical start. This reader learned on the previous deposits. It cannot learn to compensate for changed scale here. Use exactly that reader with Full and require reproduction of all Quick decisions. Verify each new trace in a second process with reversed order of batches. With and without Quick require the same memory, write and hold tensors. Retain the unmodified original thresholds and compare failures as well as gains.

## Decision

The primary candidate is Together with Quick. On each start require ≥12 more complete groups in the sum over Early, Late, New and Recast (each /48) vs Full with Quick. Require ≥4 more than better of Store and Choose to attribute a gain to combining both. Keep every other earlier score, Both, Revised, After, Delay, Quiet, Cancelled, Same and Switch within two groups of Full with Quick or better. Zero new losses on Withdraw, Cancel and Ordinary and report individual spoils even on a net gain. Also require the PIVOT absolute thresholds. No promotion of a substitute arm when the preselected candidate fails. Compare summed paired effects of each factor across the other. No interpretation as actual replies. Any positive adoption result needs new phrasing, new content and complete autonomous visits.

Single CPU process, one hour per phase per seed, under 1 GiB, >17 GiB free, no rental or new data. Commands from the working directory, private HOME and INPUT as in STAYSTITCH.

```
python -I -B test_fullspan.py
python -I -B fullspan_fit.py HOME INPUT check 1 2 3
python -I -B fullspan_fit.py HOME INPUT pre 1 2 3
python -I -B fullspan_fit.py HOME INPUT fit 1 2 3
python -I -B fullspan_run.py HOME INPUT exam 1 2 3
python -I -B fullspan_run.py HOME INPUT repeat 1 2 3
python -I -B fullspan_report.py HOME
python -I -B fullspan_counts.py
```
