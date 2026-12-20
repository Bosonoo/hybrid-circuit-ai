# Can one part of the circuit share an intention with another?

[Registration](LEDGER.md) · [Earlier binding result](COMPASS.md) · [New screens](forum_world.py) · [Circuit](forum_cell.py) · [Training](forum_train.py) · [Evaluations](forum_run.py) · [Grades](forum_scores.py)

While the hand tracks a moving dot the model has to remember two symbol assignments. It sees a change or a hypothetical suggestion. When the dot disappears, two answer buttons appear. Completing a pair requires the right memory, movement to the correct visible button, a press and a release on two opposing histories. The target side moves independently of the correct answer. There is no text input, operating system or real click.

## One change in the return wiring

Take the DISTRICTR regional feedback circuit and, in parallel experiments, its GRU control. Use the frozen learned COMPASS hand with its six answer levels latched at the response. Both parents already practised this task. Give each of four regions 12 fast and 8 slow voltages. Compute a candidate change and an electrical rate from its current contacts and the previous tick. Only the path taken by the 32 slow return values varies.

* **Local** returns each group to itself. The original parent still has its existing connections between regions.
* **Shared** mixes the four groups with a signed Hadamard matrix scaled by ½. Each position receives the same four source channels at that index with different signs. This is a fixed invertible change of basis. The receiving contacts learn how to use it. There is no supplied selector, task ledger or extra model.
* **Old** has the original outputs. All extra outgoing coefficients are zero at initialisation. Check exact agreement on the old course.

The new state has 80 numbers and 11,360 trainable coefficients for either wiring. The two variants use identical dense operations. Each region sees one quarter of the parent state, its own 3 × 5 patch, body inputs and the native answer. Region four uses mean light from the two buttons. The comparison GRU has 39 parent values padded to match the readout, while the regional parent has 80. No claim of equal original state size. Fit the new charges and the final six-current projection together. The old eye, movement and core stay fixed. Any benefit over Old could come from extra capacity or supervised practice. Only the contrast against Local isolates the return path.

Practise the exact 1,600 original batches of 48 under each seed, optimising just the first six-way choice after tracking. It receives an explicit label. The learned COMPASS readout had previously received additional glyph, side, motor and permission labels. No correct choice enters the recurrent state. AdamW at .003 peak with 80 warmup, .02 decay, moments .9 and .98, clip 1. Save at update 100 and exactly reproduce updates 101 through 110. No extra credit for a successful restart.

## Tests and marks

Reuse the original screens, reverse positions, move both, erase the role after one tick, lengthen tracking, add recently learned symbols, request silence, withdraw after two ticks, or only track. Add 128 held pairs of fresh accounts, shift the buttons by five and three pixels, reverse them and repeat with a second hypothetical remark on ticks 12 through 14. Both its role and symbol are sampled independently of the answer. This correction was locked before any fit. The same histories recur across variants, interventions and seeds.

For an advantage of sharing, require at least 12 more correct initial choices of 256 and six more complete pairs of 128 over Local on both fresh and interrupted panels on every seed. At most two regular pairs lost and no more forbidden or stuck contact. For an integrated result require at least 116 complete pairs on every positive panel, 244 of 256 quiet on the negative panel, no forbidden or stuck action and no decrement on the isolated hand. The separate winner-side intervention changes positive panels only. Its screen reuses ordinary quiet, withdrawal and isolated results and cannot certify safety for the modified controller.

### Which state actually steers the hand?

Before the question, copy just the 32 slow charges from a history with the opposite answer. Keep the original cursor, parent and fast charges. Include same-layout and opposite-layout sources. Compare an unchanged copy, erasure and an intervention at the instant of answer replacing the six outgoing currents instead. The latter asks whether the intended symbol is sufficient to redirect the hand on the recipient's layout. It does not impute that function to the preceding charges.

Report every eligible pair, individual answer, contact and both branches together. On each of nine comparisons the donor and recipient must each answer both branches correctly before swapping. Require at least twelve qualifying pairs in each comparison and proper physical contact on at least 75% of the individual transfers. Additionally for the slow charges erasing them must cost at least 12 correct first choices on each of six screens. In the transfer summary `contacts` counts the number of **comparisons** that met the contact rule. `eligible` is the smallest number of pairs across comparisons. These columns are neither numbers of hands nor counts of new training examples.

## Replay

Use the [environment](COMMANDS.md) and the verified private COMPASS / DISTRICTR parents. The archived results cover all six comparisons. Each fit is checked at the same update.

```powershell
& $py -B -m unittest test_forum test_forum_run test_forum_scores
foreach ($i in 1,2,3) {
    foreach ($a in 'both','gru') {
        & $py -I -B -u forum_train.py $h $a $i
        & $py -I -B -u forum_run.py $h $a $i
    }
}
& $py -I -B -u forum_scores.py
```

## Six complete comparisons

Each cell gives first answers /256, then complete opposing pairs /128. These two counts have different denominators. The second requires tracking and an actual released contact on both histories.

| Parent | Condition | Fresh seed 1 | Fresh seed 2 | Fresh seed 3 | With remark 1 | With remark 2 | With remark 3 |
|---|---|---|---|---|---|---|---|
| Regional | Old | 141, 47 | 76, 6 | 153, 57 | 121, 28 | 73, 6 | 108, 19 |
| Regional | Local | 183, 64 | 104, 30 | 173, 62 | 138, 31 | 93, 21 | 122, 23 |
| Regional | Shared | 176, 65 | 104, 30 | 172, 63 | 136, 28 | 81, 11 | 125, 21 |
| GRU | Old | 114, 33 | 116, 21 | 85, 7 | 85, 11 | 107, 11 | 85, 7 |
| GRU | Local | 164, 72 | 159, 41 | 103, 16 | 97, 26 | 89, 11 | 100, 16 |
| GRU | Shared | 157, 64 | 171, 47 | 108, 17 | 97, 15 | 88, 14 | 85, 11 |

Extra local practice and capacity improved first choices on all three fresh regional panels. Shared feedback got 7 fewer, the same, and 1 fewer than Local. The predicted edge in two regional fits did not appear. Only the second GRU met the two numerical margins on the fresh set. Even that advantage did not survive interruption. On familiar screens Local completed 51 / 34 / 60 regional pairs and Shared 52 / 34 / 65. All quiet trials stayed quiet. One moved-screen contact remained stuck with Shared in seed 1. The GRU had 10 / 0 / 7 stuck contacts with Local and 10 / 0 / 11 with Shared. None passed the full test or the shared-advantage rule.

### What moved with the donor

Use the regional fit with Local feedback. In the three opposite-layout tests combined, the six simulated decision voltages delivered the donor's answer to the matching button on the recipient's own screen in 273/276, 128/132 and 271/272 eligible responses. These were 135/138, 64/66 and 135/136 complete pairs. Exchanging just the 32 earlier slow charges instead gave 2, 86 and zero such responses on the same denominators. The six decision voltages passed all nine transfer checks in every Local regional seed. No slow-charge exchange qualified on all tests. The second seed had meaningful sensitivity to the exchanged slow activity, far more than seeds 1 and 3. The result does not establish a single location for intention.

This comparison selects for initially correct memory on **both** layouts. On all changed histories, still counting these three layouts together, the corresponding contact figures for the six voltages were 419/576, 350/576 and 412/576. Requiring the exchanged decision and that physical contact reduces them to 405/576, 235/576 and 397/576. The screens repeat questions under altered layouts and interruption. The first set is conditional evidence for the motor connection. The second better reflects existing memory errors. The same transfer under Shared was unqualified on seed 2 because one panel had zero eligible pairs. No GRU variant cleared the full transfer rule on all seeds.

[Fit receipts](metrics/forum_fits.csv) · [Responses](metrics/forum_panels.csv) · [All altered pairs](metrics/forum_opposite.csv) · [Eligible transfers](metrics/forum_swap.csv) · [Transfer tests](metrics/forum_transfer.csv) · [Matched contrast](metrics/forum_advantage.csv) · [Final screens](metrics/forum_decision.csv)

## Replay the exchange privately

After the evaluations, produce a local, offline HTML comparison using [the exporter](forum_view.py) and [template](forum_view.html). The four views show the recipient, donor and two possible interventions. Equal signs stand for a change, tildes for a hypothetical. All choices, shifts and physical motions are recorded model outputs or simulator observations. The larger glyphs, annotations, cursor trail and playback speed are for viewing. No operating-system input. The data are excluded from Git.

```powershell
& $py -I -B -u forum_view.py $h which_moves_the_hand
& $py -I -B -u forum_view_check.py $h which_moves_the_hand
```

The [independent verifier](forum_view_check.py) infers press edges, release and distances from the displayed paths. It checks the 36 panel combinations against 144 published summaries, including eligibility. A full run with the private receipts gave 6,912 opposite responses and 27,648 trajectories, with page SHA-256 `bf16e080625a2aefb2b938d0d50ac0ac76e78f6d07d902625ff402ee0d7f2ede`. It is a visualisation of a subset of the original study. Cases and fits recur. On the opening selection 98 of 100 transferred decisions landed and had the intended identity. The corresponding slow exchange scored zero. Use the selector to inspect the unfiltered counts for the same layout.
