# V2CASTLINK • Can a writer connect a problem to the right person through a tool?

TITLEPAGE's first two trained triples knew all 40 familiar requests were for stories and identified at most eight people each. This is a test of a candidate electrical connection, before committing it to the 52M writer. Use only the actual first messages and the same name and tool supervision of the 1,024 CHAPBOOK practice quartets per seed. No held names for the same setting, no practice on the last two settings, no narration or class choices supplied. Seeds 1/2/3. Every named tool and person occurs elsewhere in practice. Small CPU test, local only, 17 GiB floor, no rental or training on the exam. These twelve-name and twelve-tool predictions are supervised probes, no credit for free speech or desktop operation.

Use four decaying currents per letter as before. Learn a 24 by 24 matrix of connections between two nearby word activities and a 24-current query, with 1–6 word separations inside each sentence. The candidate shares a learned relative weight at a given distance in either direction. Compare a connection to the earlier value only, a pooled sum with identical weights and dimensions in place of the outer product, and a parameter-matched GRU. All observe the same boundaries including sentence breaks. Train with Adam, rate 0.003, clip 1, mean cross entropy for person and for tool, batches of four quartets, eight passes in the same order across conditions. Check after 100 steps, restart from that point and require ten identical losses and parameters. Independent streamed replay, masked-label and causality checks, step versus parallel tolerance 0.001. Report state separately.

Use the two earlier test wordings intact. Include the HEADWORD has frame with new names but old description, an ownership-only reversal using the same incident, an adjective between article and tool, a placement with a five-word separation, and an opening that puts the issue first. Always test all four combinations of ownership and problem. Common, far, reversed roles, added adjective and wider separation are required. Report ten old settings separately from two unseen. Same settings across seeds. All plain and reversed ownership examples can have the same three-word gap in both directions. This makes the gap tests essential.

Count person, device, both and all-four groups correct, including both ways of asking. Require 32/40 both and 6/10 whole groups on each required panel, leads over pooling and GRU of 12/40 each, and at least 8/40 over directed on the reversal, on all seeds. Require at least 3 of 8 both on new settings of common and far. Change only the matrix between opposite owner accounts, then only the query between opposite problems with assignments fixed. Require at least 24/40 answer pairs following the relevant donor in each on common and at least 16 fewer ordinary successes each. Include erasure and sham. As a diagnostic, try a matched tool cue averaged over practice using examiner labels, relying on the recipient matrix for ownership. Also check this when the original tool answer was wrong. It cannot qualify for success. Predict strong role reversal with a matched gap and useful recovery with the examiner's cue, but a miss on novel incidents and on wider spacing. Do not promote on a correct cue alone.

## Reproduction

[Messages](castlink_cases.py) • [Transition](castlink_cell.py) • [Trainer](castlink_run.py) • [Source checks](castlink_scores.py) • [Scoring](castlink_totals.py) • [Public test](test_castlink_public.py)

Use Python 3.11 or later with PyTorch and NumPy, single-thread CPU and the same project dependencies as CHAPBOOK. Set `CIRCUIT_V2_HOME` to a fresh private directory. Use isolated mode without assertions disabled. From this directory in PowerShell run

```powershell
$h = $env:CIRCUIT_V2_HOME
foreach ($i in 1,2,3) {
    foreach ($phase in 'pre','fit','exam','replay') {
        python -I -B castlink_run.py $h $i $phase
        if ($LASTEXITCODE) { throw 'stop at failed phase' }
    }
}
python -I -B castlink_scores.py
python -I -B test_castlink_public.py --public
```

The first invocation of `pre` saves step 100 and continues to 110. Use `fit` to re-enter at step 100 in another process and compare the suffix before learning further. For a partial run pass individual arm names after the phase. The no-data public test checks the generators and counting rules only. With results it decodes the 12 member alphabet `0123456789xy` in the order of `chapbook_cases.py`, person then tool. The minus sign is an unresolved tie within 0.00001. Summaries keep old settings and unfamiliar settings apart. Each exam and replay use the word-by-word transition, with a batched check. Nothing follows a prompt into a different trial. This small study has no personal memory, motor or output language evaluation.

### What receives credit

Four decays update from each lower-case letter. The input adds a visible new-sentence signal at the next word. A shared 48-current layer generates gated key, value and evidence vectors with 24 coordinates each. Hold the previous six keys and values within the sentence. Learn a softmax over six fixed distances, shared in both directions and independent of the actual words. At a word, add the outer product of the current key with the weighted earlier values, and, in the bidirectional case, of the earlier keys with the current value. Add the evidence to a separate sum. At the end project and normalise that sum. Predict the tool from this query and the person from its normalised read through the matrix. A numerical direction and the predicted class are different objects. The name read never receives an index. This is a bounded-length additive study. The accumulation does not have a proved infinite-duration bound.

`past` omits the second product. `pool` adds the same key and value components with a fixed scale instead of multiplying them. The circuit has 9,945 coefficients and 888 state values, plus the letter sensor. The GRU has 10,089 parameters and 21 recurrent values with the same 48-current input projection and letter sensor. Number of coefficients and practice match closely. State size and operations differ. The joint criterion uses both individual predictions at once. Examine a name-only result under the privileged cue separately. Probe targets are explicit actor and tool labels during practice, beyond the words in the story. No supervision or selection by the new settings.

## Seed one • 23 December UTC

The bidirectional and earlier-only readers learnt all 4,096 assignments in the practice list. Pool got 2,049 pairs and GRU 57, the latter a severe underfit. No inference about recurrent families in general follows. The bidirectional reader put 54% of its distance weight on the third word. A natural question is how far it can move away from that interval.

| Condition of the 40 retests | Person | Tool | Both | All four, of ten | Both earlier only | Both pooled | Both GRU | Person with privileged cue |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| New names in practised wording |40|40|40|10|40|20|0|40|
| Common |25|18|16|0|14|5|0|40|
| Opposite grammatical order |20|18|13|0|4|6|0|32|
| One adjective |15|12|7|0|5|1|0|25|
| Longer gap |2|14|2|0|7|1|0|13|
| Problem first |25|18|16|0|14|5|0|40|
| Distant |14|10|8|0|1|4|0|39|

The first comparison changes the wording of ownership, incident and request together after holding names fixed. In the common frame all 22 missed tool choices still supported the right person's name after substituting the practice mean query for the true tool. The two extra words spoil that potential too. On the two new settings the unaided pair totals were 4/8 common and 0/8 distant. In the common frame changing the matrix gave 16/40 donor pairs and left 2 correct for the original. Changing the query gave 16/40 donor pairs and left 6 correct. No pass. A correct tool supplied by the examiner is never a speech result.

## Seed two • uneven fitting

The same anti-shortcut controls revealed a weakness earlier than the test. Training both labels reached 2,264/4,096 for the two-way reader, versus 4,096 earlier only, 2,048 pool and 54 GRU. At three words the first two gave almost the same weight (40.7 and 39.9 percent). That preference alone cannot explain their different scores.

| Forty retests | Person | Tool | Both | Complete groups | Both earlier only | Both pooled | Person with privileged cue |
|---|---:|---:|---:|---:|---:|---:|---:|
| Reserved names alone |15|38|14|0|40|21|15|
| Common |13|12|9|1|16|9|13|
| Opposite grammatical order |9|12|7|1|3|9|10|
| One adjective |13|12|4|0|2|7|7|
| Longer gap |5|18|2|0|6|8|8|
| Problem first |13|12|9|1|16|9|13|
| Distant |8|12|7|0|2|3|16|

No paired GRU hits in these seven sets. Zero common or distant two-way hits on the two additional settings. Swapping ownership and problem currents on common produced 9 and 6 donor pairs and 2 and 4 original pairs. Of 28 missed tools the true-tool cue gave seven correct owners. The seed one rescue did not repeat. Keep the underfit run in every comparison.

## Third seed and decision • no pass

Pairs out of 40 on reserved names, common, reversed, one adjective, wider, problem first and distant were **40 / 14 / 18 / 6 / 5 / 14 / 6**. Earlier-only scored 40 / 15 / 2 / 6 / 8 / 15 / 0. Pool scored 20 / 8 / 9 / 7 / 7 / 8 / 2, GRU 0 then six 1s. Complete groups on the bidirectional reader were 10 / 1 / 1 / 0 / 0 / 1 / 0. Person totals with the privileged query were 40 / 40 / 33 / 15 / 18 / 40 / 39. On the new settings there were 2/8 common and 0/8 distant. On common, ownership and issue exchanges each gave 14 donor hits, leaving 0 and 5 original hits. At three words the reader assigned 52.3% of the distance mass. Practice pairs were 4,096 / 4,096 / 2,048 / 41 of 4,096 in two-way, earlier-only, pooled and GRU order.

Across seeds the third word got the strongest weight every time. Replacing a practice cast with reserved names alone gave **40 / 14 / 40**, versus **40 / 40 / 40** on the earlier-only contact. Rewording ownership, incident and request gave **16 / 9 / 14**. With the true tool supplied 22 / 7 / 26 of those with missed tools still gave the right person, out of 22 / 28 / 26. The small GRU failed the practice test, so this cannot establish a general circuit advantage. No change in a deployed writer is measured here. Last seed after the snapshot 83 score cutoff.
