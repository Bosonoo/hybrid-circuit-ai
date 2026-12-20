# Which words belong together before the circuit writes a memory?

A question like *Did you say I should keep the old ring or change it to a key?* contains quite enough information to damage a careless listener. [QUARTERS](QUARTERS.md) changes the permissions of existing conductances. [TIDEMARK](TIDEMARK.md) tests extra reads. WEFT separately asks whether an additional local competition **before storing anything in a new row** can help. A second factor is whether giving explicit teaching signals at write time matters more than competition.

## Four conditions

Each [language body](spindle_load.py) starts at the checked bare SPINDLE endpoint. Test the three 52M RIVET, three 5M BRIEF and three 5M residual GRU bodies. The two smaller bodies match total size closely. The larger comparison is internal to that circuit. This is the ordinary symbol port. The larger body retains its 6,144 mutable signed values. New learning is confined to 50,889 parameters in the additional current paths. No warm start from other memory studies.

| Variant | Lateral competition before one deposit | Additional labels for meaningful word starts |
|---|---|---|
| single | off | no |
| settle | on | no |
| shown | off | yes |
| paired | on | yes |

All four carry the same extra state, take the same number of operations and see identical message and target sequences. They start from the same initial parameters within seed. Shared calculation of a frozen part during training saves work. At inference a single selected variant acts on its own complete history. The word loss already has information beyond a raw answer, including how its spelling aligns with printed input and the end of a single word. An extra activation target and idle target are present in every variant. None of these are deployment inputs.

## What is engineered

* During an owner message retain a rolling trace of 48 contacts. Each has 64 normalised input currents, 64 normalised output currents, six fixed character-shape contacts and 128 signed values for the current piece. Fixed equipment includes the spelling alphabet, case, whitespace, punctuation, number and letter information, speaker and boundary codes. The first retained piece can start part of an old word if earlier pieces overflow.
* The [new transition](weft_cell.py) considers each possible word start. The value exposed there is a row of at most eleven piece codes plus stop. Longer words cannot be represented intact. Nonletters break a run. The spelling code is reversible. Count its capacity as such. Raw strings and lists of correct words are absent from the tick.
* At a message end, four anonymous rows compete for the visible contacts. The current at a position can depend on neighbouring light on both sides of the word and on the whole trace. Each row also has a shunt for doing nothing. A row’s proposed weight vector is a softmax over viable positions and the shunt. Compute four times. With lateral competition add `1.6 × (own previous weight − all rival weights)` to the original drive at each contact. The one-pass control sets this scale to zero. All four rounds see one fixed input and have no effect on committed conductance until the end.
* Each row then takes `hold × old + sum(weight × pattern)`. Its values remain bounded in magnitude by one. Each row has 12 positions of 128 numbers for 6,144 extra lasting values across the four rows. No field label is built into the wiring. The temporary trace adds 12,576 values. Five read currents include the shunt. The speaker latch and answer-position counter cost two more. Total extra live state is 18,727 numbers.
* For the next reply, mix the rows with the read currents. If the highest non-shunt contact reaches .65, add `48 × mean(mix × alphabet)` to the older logits, using the current answer position. The older circuit continues to work. A strong drive can still change or prematurely end speech. No host picks the intended word. The same spelling and mask govern every reply. The clear intervention zeroes only the added four rows before speaking. The cut intervention disables pre-write feedback with all weights held fixed.

## Teaching and checks

The [course](weft_cases.py) retains all 9,600 labelled QUARTERS histories per seed with 4,800 additional ordinary messages per seed from 24 forms. Each update uses eight factual examples and four ordinary requests. The [data audit](weft_audit.py) checks the actual contact windows. In seed order, all 33,679 / 33,581 / 33,560 extra write marks were representable, and the target spelling could be recovered in principle on all 9,600 training examples in each seed. The longest labelled practice word required five pieces. The audit does not test whether the model learned to select or remember them.

The [objective](weft_train.py) averages one minus the aligned code correlation plus a quarter of the mean squared error over the answer and stop. Add .30 times the factual response activation cost and .40 times the neutral shunt cost. For the additionally taught pair only add .50 times the word supervision cost. This encourages concentration on each demonstrated contact and penalises deposits elsewhere. The labels locate all three initial facts, the changed value on an actual correction, and nothing on discussion, imagined changes, questions or filler. They never prescribe a particular row. A [test](test_weft.py) changes the extra teacher and compares the gradients of the answer-only variants exactly. A GPU read-through, causality, a synthetic numerical restart and comparisons with streaming are separate from scored trials. All fits check an actual ten-update restart at 100. No response words are inputs to the practice transition. The language body's frozen calculation stops at the owner's last contact.

## Exams

Use [the original ledger gates](LEDGER.md), three seeds per decision. [The evaluator](weft_run.py) tests all 192 branches. A pass needs 40 of 48 per branch, 32 of 48 complete sets and ten more complete sets than with the added memory erased. Record immediate and interrupted ROLLCALL replies on original and unfamiliar values, and an empty-state control. Require 20/24 per attribute and timing and at most 1/24 after clearing. Retention on 384 earlier questions, each category, and 24 long-gap answers requires at most two percentage points lost and no increase in unsafe answers. [The grader](weft_scores.py) measures the extra timing and teaching claims independently. The 96 unfinished-story questions are a secondary check. No general conversation or desktop gate follows from a single-word result. Neither location of window controls nor virtual keyboard actuation is tested here.

## Reproduction

Use a private root with the verified SPINDLE, QUARTERS and ROLLCALL materials and the local deterministic GPU environment.

```powershell
& $py -B -m unittest test_weft
& $py -I -B -u weft_cases.py $h
& $py -I -B -u weft_audit.py $h
foreach ($f in 'balladlarge','briefbase','equalres') {
  foreach ($i in 1,2,3) {
    & $py -I -B -u weft_train.py $h $f $i --device cuda
    foreach ($k in 'paired','single','shown','settle') {
      & $py -I -B -u weft_run.py $h $f $i $k --portion main
      & $py -I -B -u weft_run.py $h $f $i $k --portion previous
    }
  }
}
& $py -I -B -u weft_scores.py
```

For a compatibility check without fitting append `--stop 0`. To stop at the first checkpoint append `--stop 100`, then resume with the same arguments, replacing that option by `--resume`. The local pacing and temperature guard stay active. Raw text, weights, sensor traces, numerical checkpoints and optimiser state stay outside Git.

## Following one stored word through a reply

[SWATCH](swatch_run.py) is a diagnostic for the WEFT fits. Its observer has privileged access to the correct occurrence in the earlier turn, after every write and read signal has been computed without it. It measures the weight attributable to one occurrence even if the word happens to be repeated elsewhere. A majority is a conservative way to measure that contribution. A different route through the core, a second occurrence or a weaker signal can give a correct answer too.

For a tested word at contact `k` in message `t`, and anonymous row `j`, its contribution at the end is

```text
original[j] = vote[t,j,k]
left[j]     = original[j] × product(hold[u,j] for u > t)
delivered   = sum(read[j] × left[j])
```

The reader follows real mixtures. A target label cannot select a row. Count the first failure in order.

1. There is no eligible and exactly encodable target in that contact window.
2. No row votes above .50 for the correct occurrence.
3. No majority remains after later turns.
4. The strongest non-idle read misses the .65 threshold or chooses a row without this majority.
5. At most .50 reaches the output after mixing.
6. Otherwise the signal is strong. Compare with the actual freely generated answer on the unchanged held histories. The decoder can still disagree, which is itself a result.

Twelve panels use five binary switches for words, opening, paragraph, edit and question, in that order. A 1 uses the original held choice. Test all practice and all held, each of five singly held and each of five singly returned to practice. All 192 histories in each panel are distinct, but many are branches of the same 48 inputs. The paragraph condition includes length. Held cases with all switches on must exactly equal QUARTERS. Practice choices can make combinations never seen during fitting. The [comparison](swatch_scores.py) reports the fall in strong signals along the two edges for each switch and their mean. Only a lead of 20 signals over the next largest loss on all three larger paired fits counts as one dominant cause. The accelerated diagnostic checks one entire history at both extremes against streaming, numerical tolerance .0005. Also compare the actual final read strength against every saved held reply within .002.

### Diagnostic replay

```powershell
& $py -B -m unittest test_swatch
foreach ($f in 'balladlarge','briefbase','equalres') {
  foreach ($i in 1,2,3) { & $py -I -B -u swatch_run.py $h $f $i }
}
& $py -I -B swatch_scores.py
```

No model weights change here. Use a private root with completed WEFT fits and output histories. Partial comparisons remain empty until the corresponding original outputs are present.

## One revision after the main failure

In the first seed the strongest signal count in the large model with both training labels and competition was 166/192 with practice choices. It was still 166 if only the words changed, 90 with a different opening, 118 with different edit wording and 137 when only the question changed. With all five choices held out it was 35. All 35 were said correctly, with 17 more correct without that much weight on the exact source occurrence. This motivated WEFTR. The hypothesis that the unfamiliar words themselves explained the main drop was wrong in this seed.

[WEFTR](weftr_cases.py) uses a larger variety of phrases when writing the same lessons. The labels are identical in meaning and move with the words. The answer files are byte-identical, including leading spaces and stops. Every neutral message, original fact, foil, asked role, branch order, paragraph, delay and number of teacher marks per turn stays fixed. Use the exact same [numerical operations](weft_train.py), [current equations](weft_cell.py) and starting parameters. The [training driver](weftr_train.py) verifies input and target files, reproduces the restart and writes separate weights. The [runner](weftr_run.py) uses the original evaluation functions. See [checks](test_weftr.py), [packing audit](weftr_audit.py) and [measurement code](weftr_scores.py).

| Input audit | Seed 1 | Seed 2 | Seed 3 |
|---|---:|---:|---:|
| Distinct factual questions | 2,186 | 2,195 | 2,175 |
| Previous input contacts | 881,282 | 882,442 | 881,788 |
| Revised input contacts | 1,052,480 | 1,053,987 | 1,052,784 |
| Longest factual history, contacts | 126 | 126 | 124 |
| Correct spellings available / 9,600 | 9,600 | 9,600 | 9,600 |

Longer phrasing means roughly 19% more input contacts even though update counts and target arrays match. It is a test of this broader course. No clean attribution to the number of distinct wordings alone. Use the same original thresholds plus eight additional complete sets and no loss on interrupted new words within the same variant on every seed for an improvement claim. Keep the original [development exam](quarters_cases.py). Add an [extra held test](weftr_exam.py), 48 more four-way groups with unrelated and hypothetical controls and 120 distinct answer strings. The held values are absent from the supervised WEFT and WEFTR *answer* pools. No blanket claim about the much earlier general language training. Use 40/48 per branch and 32/48 complete as before. The extra test uses live memory for all four variants, without erasure and cut interventions. Compare the same original and revised variants, starting each example cold. This is an offline single-word probe.

```powershell
& $py -B -m unittest test_weft test_swatch test_weftr
& $py -I -B weftr_exam.py
& $py -I -B -u weftr_cases.py $h
& $py -I -B -u weftr_audit.py $h
& $py -I -B -u weftr_train.py $h balladlarge 1 --stop 0
foreach ($f in 'balladlarge','briefbase','equalres') {
  foreach ($i in 1,2,3) {
    & $py -I -B -u weftr_train.py $h $f $i --device cuda
    foreach ($k in 'paired','single','shown','settle') {
      & $py -I -B -u weftr_run.py $h $f $i $k
    }
  }
}
& $py -I -B weftr_scores.py
```

To split the evaluations run with `--portion original`, `--portion revised`, `--portion main` and `--portion previous`. The first two use the extra deck. Use identical saved conditions if resuming, with no training after inspecting a held result. Missing measurements stay unscored.

## Tracing the strong signals

SWATCH finished 432 factor panels. Each uses 192 answers in 48 groups, with repeated cases across conditions. The table gives the two losses in the number of strong signals when a single aspect becomes unfamiliar. The first changes that aspect alone from a familiar background. The second compares the all-held condition with only this aspect switched back. Negative numbers mean it helped. Use [the factor table](metrics/swatch_factors.csv) for all 36 fits. These three large fits use extra supervision and competition.

| Changed aspect | Seed 1 | Seed 2 | Seed 3 |
|---|---:|---:|---:|
| Exact values | 0 and 8 | 5 and −1 | 3 and 6 |
| Introduction | 76 and 65 | 30 and −7 | 93 and 62 |
| Delay and distracting passage | 0 and −1 | 7 and −6 | 4 and 6 |
| Wording of the change | 48 and 37 | 32 and 17 | 47 and 38 |
| Wording of the question | 29 and 2 | 35 and −1 | 61 and 14 |

I was wrong to predict that the new words would dominate. The openings dominated for two seeds, with no decisive leader in seed 2. The two contexts can even give opposite signs. No factor qualified on every seed.

| 52M fit and seed | Lost by end of storage | Lost at retrieval | Strong signal | Errors in strong group | All correct / 192 |
|---|---:|---:|---:|---:|---:|
| Extra labels and competition 1 | 155 | 2 | 35 | 0 | 52 |
| Extra labels and competition 2 | 115 | 28 | 49 | 0 | 54 |
| Extra labels and competition 3 | 159 | 15 | 18 | 0 | 48 |
| Only competition 1 | 111 | 4 | 77 | 0 | 86 |
| Only competition 2 | 68 | 38 | 86 | 0 | 97 |
| Only competition 3 | 82 | 40 | 70 | 0 | 70 |

All 102 strong cases across the first three rows were said correctly. Other routes could give the answer without that current. This signal uses the known correct occurrence strictly in the offline diagnostic. It cannot tell the deployed model whether its answer is right. Accuracy conditional on a strong signal is especially selective here. The two better supported predictions concern the stage of loss and the four-error ceiling only. They do not make the full task a pass.

## Completed WEFT comparison

All 36 fits completed the tests. Entries give correct replies out of 192, complete four-way histories out of 48, then correct earlier SCOPE replies out of 384. Last column gives the seeds that retained the old skills under all the checks, including the earlier answer categories and long-gap questions.

| Model | Lesson | Correct | Complete | Earlier | Retained seeds |
|---|---|---|---|---|---|
| 52M | Single | 56 / 89 / 28 | 0 / 0 / 0 | 205 / 203 / 215 | 1, 3 |
| 52M | Settle | 86 / 97 / 70 | 1 / 5 / 0 | 202 / 206 / 209 | None |
| 52M | Shown | 32 / 48 / 55 | 0 / 0 / 0 | 205 / 202 / 211 | 1, 2 |
| 52M | Paired | 52 / 54 / 48 | 0 / 0 / 0 | 203 / 202 / 214 | 2, 3 |
| BRIEF | Single | 27 / 54 / 61 | 0 / 0 / 0 | 97 / 117 / 78 | 2 |
| BRIEF | Settle | 6 / 84 / 61 | 0 / 1 / 0 | 97 / 111 / 88 | 1 |
| BRIEF | Shown | 0 / 16 / 21 | 0 / 0 / 0 | 97 / 103 / 79 | All |
| BRIEF | Paired | 5 / 14 / 13 | 0 / 0 / 0 | 97 / 97 / 79 | 1, 3 |
| GRU | Single | 0 / 69 / 0 | 0 / 7 / 0 | 72 / 95 / 84 | 1, 3 |
| GRU | Settle | 95 / 54 / 62 | 0 / 1 / 0 | 74 / 95 / 88 | 2, 3 |
| GRU | Shown | 56 / 22 / 41 | 0 / 0 / 0 | 72 / 91 / 84 | All |
| GRU | Paired | 59 / 2 / 62 | 0 / 0 / 0 | 73 / 91 / 84 | All |

None of the 36 [decisions](metrics/weft_decisions.csv) passed. Twenty-three protected the old marks, none finished an eight-answer story sequence. The most striking gain, five complete histories in the second large circuit with competition, did not survive the matched comparison against its own feedback cut. Zero of 18 [timing comparisons](metrics/weft_cycles.csv) and zero of 18 [word demonstrations](metrics/weft_teaching.csv) met their gain lines. The absence of a consistent timing benefit fit my prediction. The expected benefit from the word teacher did not materialise. See [retention](metrics/weft_previous.csv) and [role recall](metrics/weft_recall.csv).

## WEFTR result

All 36 fits and both wording sets finished. Each entry counts all four independent replies from a common saved state, out of 48. The first exam uses the same controlled requests as WEFT. In the final column the words and the wording have changed. Each cell shows seeds one, two and three. The small residual GRU comparison is matched to the small circuit. There is no size-matched GRU for the 52M result.

| Body and treatment | Earlier course, first exam | Revised course, first exam | Revised course, new exam |
|---|---|---|---|
| 52M single | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 1 / 0 |
| 52M settle | 1 / 5 / 0 | 0 / 11 / 0 | 1 / 2 / 1 |
| 52M shown | 0 / 0 / 0 | 1 / 12 / 1 | 1 / 5 / 1 |
| 52M paired | 0 / 0 / 0 | 0 / 7 / 2 | 0 / 3 / 1 |
| Small circuit single | 0 / 0 / 0 | 1 / 0 / 0 | 0 / 0 / 0 |
| Small circuit settle | 0 / 1 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| Small circuit shown | 0 / 0 / 0 | 8 / 1 / 2 | 0 / 0 / 1 |
| Small circuit paired | 0 / 0 / 0 | 16 / 3 / 3 | 0 / 1 / 1 |
| Small GRU single | 0 / 0 / 0 | 0 / 7 / 0 | 0 / 0 / 0 |
| Small GRU settle | 0 / 1 / 0 | 1 / 2 / 0 | 2 / 1 / 0 |
| Small GRU shown | 0 / 0 / 0 | 14 / 17 / 24 | 2 / 3 / 6 |
| Small GRU paired | 0 / 0 / 0 | 18 / 18 / 29 | 3 / 2 / 6 |

See [comparisons](metrics/weftr_contrast.csv), [exam by condition](metrics/weftr_new.csv) and [decisions](metrics/weftr_decisions.csv). The visible gains for the small GRU on the first exam are larger than those for either circuit with these hints. The competitive 52M condition with placement labels fell from 52 to 28 individual answers out of 192 on seed one. The prediction of uniform improvement was wrong. Across bodies there were seven positive results on the narrow comparison of varied wording. Across the 36 fits there were four role-level passes in total on the original recall deck, zero on the fresh recall deck and only one fully correct eight-answer unfinished history. Eleven fits kept old skills and zero met all criteria. The original and fresh columns in the decisions table count zero to three roles per fit. Each role needs 20/24 correct immediately and after the user interruption and at most one on reset. The transfer prediction of a material drop was right. No route qualified. [TAPESTRY](TAPESTRY.md) separately tests whether teaching the entire sequence of changes helps.
