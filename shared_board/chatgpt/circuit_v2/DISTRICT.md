# Can different parts of one circuit learn different jobs?

The [HOLDPAGE study](hold_cell.py) combined previously taught recognition, recall and typing functions in one visual state. A longer delay with no new message did little there because some contacts wait for an explicit event. DISTRICT asks if a single step repeated without that separation can **move and remember at once**. None of the release weights are modified. This is a small architecture study.

## A controlled visual task

Look at the [simulator](district_world.py). During nearly every interval a red target moves. The model should follow it with its green cursor. The blue light at the top presents three little signs in succession. They tell it what A and B stand for and whether a proposed new meaning really applies. Later, the sign asks about A or B. Two buttons light up in random order. The model has to drive to one of them and press once, then release. The buttons turn off after **any** down edge in the response period, including a wrong one. No one moves the cursor to the right place. There is no real desktop or keyboard.

* Siblings have identical starting positions and trajectories. One says equals and the other says suppose using a tilde. The visible meaning should change only after equals. There are no other world differences before the question, except consequences of the agent's actions.
* In 96 of 128 pairs the question refers to the changed role and the choices are the old and the proposed value. In 32 it refers to the untouched role and the choices are the two original values. The latter cases require the earlier mapping. Success on the former alone could come from identifying and accepting or avoiding the last glyph.
* The held triples are withheld by the parity of the sum of their three glyph indices. This reserves combinations, not the individual letters. Ordinary pursuit lasts 19–27 ticks in practice. Each test uses one locked duration, with 53 on the long test and 17 on the isolated chase. The two copies of each isolated chase are identical, so there are 128 distinct chases. There are up to 14 response ticks. Both trials of a pair count towards the visit score.
* The retina takes RGB bytes. The three 3 by 5 sign patches and two button patches have known locations. Two more sets of contacts represent brightness and the two coordinates of a single red or green peak. The colors and fixed geometry are supplied. Colliding cursor and shape occupy separate channels. No hidden geometry, decoded glyph label, conditional flag, or correct decision enters the [model](district_cell.py).
* The trainable projection issues horizontal and vertical displacement and pressure, the only outputs to the simulator. Each axis is capped separately at six pixels and rounded. Down uses 0.65, up uses 0.35. An auxiliary six-way readout is supervised during the requested answer. Its prediction never drives the hand or the environment. The first such prediction is the direct decision measure.

## Five arms

All four RC arms have 80 live voltages and 17,369 trainable coefficients, including all observation and output connections. They keep the same graph throughout training. Every receiver uses 20 sources. The balanced graph takes five from each set of 20. The local graph takes 16 from its own set, three from neighbouring sets on a ring and one opposite. The groups start with nominal leak times of 1, 3, 10 and 34 ticks on both graphs. This is explicit prior structure. Input and output projections are dense in every arm. In particular, it is possible to ignore the internal topology. The whole-network edge proportions are different from those of the sparse part.

| Arm | Source mix | Additional feedback factor |
|---|---|---|
| balanced | 5/5/5/5 | 0 |
| feedback | 5/5/5/5 | 0.85 |
| local | 16/2/1/1 or 16/1/1/2 | 0 |
| both | 16/2/1/1 or 16/1/1/2 | 0.85 |
| gru | Ordinary GRUCell on the same 81 contacts | Built in |

Each step adds the indicated fraction of prior voltage to present sensory drive. Three sets of learned sparse weights produce retention, excitation and outlet currents. Retain a sigmoid fraction of the previous voltage and move the rest to the bounded excitation. Read the gated new voltage to issue actions. All arms have recurrence. RC uses the same dimensions and actual matrix operations in all four cases, including zero feedback. The GRU has 17,419 parameters and 39 hidden values, with different compute. There is no equal-state or equal-time claim against the GRU.

## Measurement

The [trainer](district_run.py) uses the same 48 episodes (24 sibling pairs) per update across arms within a seed. Every action changes the next training observation. The simulator recomputes the aim and pressure targets from where the learner is. The objective is three times the smooth L1 displacement loss (beta 0.22, equal weight to each phase), pressure cross-entropy with 12-fold positive weight, plus 0.65 times the letter loss. The training press target is within 2.5 px. The exam allows four. There are 1,200 joint updates on X, O, H and K, then 400 that introduce T and L, rehearsing six of the old pairs per batch. There is no optimiser reset. The schedule and digest checks are in the [register](LEDGER.md). Stopping and resuming at update 100 must reproduce the next ten updates, including model and scene hashes.

The [evaluator](district_eval.py) scores isolated and joint pursuit within four pixels for at least 90% of ticks after six settling steps. Every complete joint history requires one in-tolerance click and no premature or stuck contact. First failures are numbered 1 premature contact, 2 pursuit, 3 no press, 4 still held, 5 multiple presses and 6 missed target. A zero denotes a passed visit. Separately record the direct decision even if motion fails. The restart check serialises live state in memory immediately before the question. It compares all remaining internal steps, outputs and applied events exactly. A state exchange swaps voltage across the counterfactual pair. It leaves the simulated world and cursor alone.

During the primary exam the first question frame receives one step. The extra-pass intervention takes three internal steps on that same image, including the ordinary GRU update in its comparator. A disconnect test clamps one set to zero or suppresses all between-set currents. The [score reconstruction](district_scores.py) validates recorded proposals against independent scene replay. Device actions stay private. A drop under clamping alone cannot demonstrate specialisation. Use the preregistered contrasts across every seed.

## Replay

On a CPU in the V2 environment. Pick a private output root for `$h`. No course download is needed. The fit command accepts `--stop 100` and later `--resume`. Do not change a study's code during its fit.

```powershell
& $py -B -m unittest test_district
& $py -B district_world.py
foreach ($i in 1,2,3) {
  foreach ($a in 'balanced','feedback','local','both','gru') {
    & $py -I -B -u district_run.py $h $a $i
    foreach ($k in 1200,1600) { & $py -I -B -u district_eval.py $h $a $i $k }
  }
}
& $py -I -B district_scores.py
```

The [tests](test_district.py) include hiding altered ground truth behind the same pixels, topology, held combination checks, response scoring, gradient flow and restart. A successful software test does not qualify a trained policy.

## First comparison

Each [gate](metrics/district_gates.csv) has 128 pairs. The first three columns are before the second course. The last two columns are after it. Each cell follows seed order.

| Circuit | Regular | Long | Alone | Regular later | Isolated later |
|---|---|---|---|---|---|
| Balanced | 0 / 0 / 0 | 0 / 0 / 0 | 128 / 128 / 128 | 0 / 0 / 0 | 128 / 128 / 128 |
| Feedback | 2 / 0 / 0 | 3 / 0 / 0 | 119 / 128 / 122 | 0 / 0 / 0 | 128 / 128 / 123 |
| Regional | 0 / 0 / 0 | 0 / 0 / 0 | 128 / 128 / 128 | 0 / 0 / 0 | 128 / 128 / 128 |
| Regional with feedback | 0 / 5 / 0 | 1 / 4 / 0 | 126 / 126 / 121 | 0 / 0 / 0 | 102 / 128 / 124 |
| GRU | 0 / 0 / 0 | 0 / 0 / 0 | 128 / 128 / 128 | 0 / 0 / 0 | 128 / 128 / 128 |

Every model kept up in every regular-length chase before the new lessons. The first failure on 3,716 of the 3,840 individual attempts was to never press. Only 50 attempts met all behavioural criteria and only seven pairs met both conditions. Those seven are summed over the same cases in multiple models. There was no consistent regional advantage or meaningful gain from extra passes. Some disconnections primarily hurt the hand. No two regions met the opposing specificity requirement. The delayed choice and the physical response remain distinct failures. This is weak evidence about the best way to divide a much larger model.

## The one revision

[DISTRICTR](districtr_run.py) changes exploration during the training response. On half the pairs move to a randomly chosen button, balanced across the two positions, identical within each pair. This choice is independent of the answer. No pressure is supplied. The normal drive loss continues to see both correct and incorrect positions. The guided fraction falls to zero over updates 601–1000, then again over 1401–1520 after a fresh half-guided phase. The last 200 and 80 updates are entirely learner-controlled. This is a development retest on the same exams. The [evaluation](districtr_eval.py) imports the original autonomous rollout. The [measurement reader](districtr_scores.py) checks initial weights, every scene identifier against the first course, actual position exposure, and contact outcomes. Same local commands with `districtr_run.py`, `districtr_eval.py` and `districtr_scores.py`. First run `python -B -m unittest test_district test_districtr`.

## Results of the single exploration revision

Every entry counts both trials correct for a case, out of 128, in seeds 1 / 2 / 3. The isolated chases use two identical copies. The other pairs require the right response to each history. Compare [both courses](metrics/districtr_contrast.csv), [physical gates](metrics/districtr_gates.csv) and the [individual panels](metrics/districtr_panels.csv). All 15 runs and both phases finished.

| Layout | Ordinary | Longer | Hand alone | Ordinary after more practice | Longer after more practice | Hand alone after more practice |
|---|---|---|---|---|---|---|
| Balanced | 0 / 0 / 0 | 0 / 0 / 0 | 128 / 128 / 128 | 0 / 0 / 0 | 0 / 0 / 0 | 127 / 127 / 126 |
| Feedback | 0 / 0 / 0 | 0 / 0 / 0 | 113 / 128 / 127 | 0 / 0 / 0 | 0 / 0 / 0 | 107 / 128 / 126 |
| Local | 0 / 0 / 1 | 0 / 0 / 2 | 128 / 128 / 127 | 0 / 0 / 0 | 0 / 0 / 0 | 128 / 128 / 122 |
| Local and feedback | 0 / 5 / 0 | 0 / 4 / 0 | 124 / 117 / 107 | 0 / 0 / 0 | 0 / 0 / 0 | 111 / 107 / 99 |
| GRU | 2 / 0 / 0 | 1 / 0 / 0 | 70 / 123 / 128 | 6 / 0 / 0 | 8 / 0 / 0 | 70 / 112 / 128 |

More positions reached during practice improved some internal answer scores. In the balanced condition the first ordinary paired recall rose from 12 / 13 / 11 to 33 / 20 / 41. After 1,600 updates, paired recall in the local and feedback configuration was 58 in seed 3, compared with 34 before intervention. No circuit retained a complete ordinary pair after the later practice block. No layout qualifies. The isolated movement scores make it especially important to test the transition into the requested action.
