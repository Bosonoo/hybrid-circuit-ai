# When an old page brings a wrong answer back

[Prediction](LEDGER.md) · [Changing the stored currents](backwash_cell.py) · [Frozen intervention](backwash_run.py) · [Verification](backwash_scores.py) · [Original page experiment](FOLDBACK.md)

The first large writer reverted to the old object in four cases where the direct reply had accepted a correction. This study asks what the page disturbed. Was it the information stored when the person spoke? Or was it the momentary activity used to start an answer? The original four losses were already known. The diagnostic cannot turn that writer into a successful one.

## Three places to look

In each of the 12 matched stories restore the real change and hypothetical branches separately. Preserve the document, the instruction, the random stream and the fitted writer. Measure at three points.

1. Compare the direct state with the state immediately after seeing its first 288 characters. Use the original optical inputs from FOLDBACK and require exact reproduction of the measurements.
2. Let the writer hear the question in both cases. Stop just before the answer marker. A useful distinction is that a document and a question can have different access to the same contacts. Even if looking at a document leaves the stored values intact, the next owner question may set a different address.
3. Advance the normal answer marker. Verify the original direct and assisted outputs, including all symbols, termination and fingerprints for the answering branches. Report the measured differences at this stage as well.

The stored groups for the 52M circuit are the 32 × 192 signed [RIVET](book_rivet.py) conductances, the rolling [REFRAIN](refrain_cell.py) panel and the 128 retained [request](longview_cell.py) currents. The panel carries a reversible symbol code and is counted as memory. It is internal and bounded. The small body and the residual GRU have the 128-current region. Speaker flags, lags, return level and the normal recurrent states belong to the rest. Per layer we report the number of changed entries, total absolute change and largest difference. A label identifying the type of input is built into this interface. The protected groups are a choice by the examiner about which numerical values to compare.

## Two-way checks

At each of the first two sites exchange only the protected values, all remaining values, each protected group separately or a subset of per-layer voltages. The slow group is defined by each unit's nominal decay factor `sigmoid(leak) ≥ exp(−1/32)`, which ignores the dynamic drive. The fast group is its complement. The one-tick delayed signals are excluded from both. For the GRU there is only one recurrent group. Include both an unchanged copy and a complete replacement. Restoring the replaced coordinates must restore the original fingerprint. Identical states within each branch and site share an examiner replay.

Ask freely with the same output mask and stop condition as in the original. Neither the correct object nor any leading answer fragments are supplied. The following name question must consume the writer's actual answer on that path. The scorer counts repaired and newly spoiled object answers, old object intrusions and collateral name changes. The full exchange must reproduce both original recipient and donor responses in opposite directions. A whole exchange showing recovery is only a control. The more informative test is whether a partial exchange suffices. There is no route for the evaluated assistant to request such a swap.

For the main test require at least four new object losses after a real correction per seed, at least 75% repaired by restoring the other state after hearing the question and more recovered than by restoring stored values alone. Exact direct, page and control replay are mandatory. For the narrower prequestion protection claim require zero changed entries for either branch, on every history per seed. The cases reuse paired prompts. They are not independent people or stories.

## Repeat

Use the home and CPU configuration in FOLDBACK. The parents are large circuit `onceballadlarge`, small `barebriefbase` and small comparator `bareequalres`, Fade and Steady, seeds 1–3. The large circuit has no matched large GRU. No new fitting or hardware rental. Each case needs its earlier FOLDBACK restart receipt. The private results contain no new raw captures.

```powershell
$a = 'onceballadlarge'
$i = 1
$v = 'fade'
& $py -I -B -c "import sys,os,unittest;sys.path.insert(0,os.getcwd());unittest.main(module=None,argv=['test','test_backwash','-v'])"
& $py -I -B -u backwash_run.py $h $a $i $v
& $py -I -B -u backwash_scores.py
```

## First diagnostic on the 52M fading version

[Seed 1](metrics/backwash_verdict_01.csv) reproduced the four earlier reversions. Immediately after the 288-character view or shorter complete story, zero stored entries changed in either condition. On processing the subsequent question 165,888 entries were different across both sets of twelve. These differences can be extremely small. Counting affected coordinates alone gives no measure of causal impact.

At both intervention points, replacing just the three stored groups restored zero of the four. Replacing everything else restored all four. Within the full set of twelve after a genuine correction, object accuracy on the page branch went from 7 to 11 with the latter exchange, with no other damage on that answer. Replacing only the twelve layers of voltages gave 12 before the question and 11 after it. These changes use copies of the direct history unavailable to the writer, so the seven remains the ordinary result.

**The split by nominal decay failed as a comparison.** In the [layer measurements](metrics/backwash_distance_01.csv) none of the 7,680 voltages in this fit met the nominal 32-tick minimum. The “fast” exchange therefore replaced every layer voltage, without its one-step lag. With no slower comparison it cannot establish which speed is best. Inputs change the effective rate. [CURTAIN](curtain_cell.py) measures actual retention under drive. The first-seed predictions about protection and recovery held. Three-seed generality is unestablished.

## Second course on the same large seed

Steady had one new loss under the registered comparison. Replacing all state except the three protected groups restored that one response at either intervention site. Replacing just the protected groups did not. Again there were no differences in those groups directly after looking, and 165,888 after the two sets of questions. The minimum of four losses failed here. Do not pool the two fits to claim independent replications.
