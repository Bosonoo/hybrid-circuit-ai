# When does seeing the original help?

[Registration](LEDGER.md) · [Frozen branches](GIFTBOX.md) · [Value calculation](tollgate.py) · [Evidence](tollgate_scores.py) · [Tests](test_tollgate.py)

A writer chose red or blue. It saved its own word on a simulated page. Someone then proposed changing the case. Sometimes the change occurred. The page stayed the same. One question asked what it chose at the start, another asked what was true now and a third asked where the object would end up. Each had two phrasings. [GIFTBOX](GIFTBOX.md) recorded answers from the identical state with and without the page, including the consequences of misreading and copying it. Those are the only two outcomes a new decision here can select. Each question forks from the same history. No final reply is fed into another fork.

A cheap test of useful initiative is whether a contact can learn from its own successes and mistakes to make better choices on another history. We score decisions retrospectively on recorded answers. There is no new mouse movement, live activation, reward for appearing confident or claim about subjective experience. Earlier results were visible during design.

## What enters the decision

The first two currents came from the earlier question pathway. They measure printed text and permission. The other five measure the maximum probability, lead over second place, stop probability, sum of squared probabilities and entropy of the proposed first piece. No opening colour, switch label, answer or view enters this contact. In training only, the examiner supplies paired correctness. An exact direct answer costs nothing. A correct answer with a view earns 0.9 and an incorrect answer with a view earns −0.1.

For each actor, course and seed, hold out one of the four opening request families and one of the two question forms. Keep every variant of either away from that fit. Fit on 216 free-choice questions, evaluate the 72 at the held intersection, repeat across eight folds. The given-colour test uses the free-choice coefficients unchanged. Both views are simulated. Some colours, words and patterns recur across fits.

Fit an affine contact by least squares on centered and scaled inputs. Use population standard deviation floored at 0.00001, a free intercept, penalty one, a strict positive decision and no tuned threshold. The teaching target is whether the answer improved (1), stayed the same (0) or got worse (−1), minus 0.1. A control permutes these labels within the same practice question. The main comparison includes the two question currents, the five confidence signals, all seven, permuted labels, the original decision, always inspecting and never inspecting. A secondary contact adds ten products of the first two with the last five signals. To test the role of confidence, replace its five signals with the training means, recomputing products. All writer weights and replies are fixed.

## Counting benefits

* An inspection repairs an error only if the original answer was wrong and the page-conditioned reply was right. The opposite is a spoil. The stale test counts even a pre-existing mistaken choice when it gives the original value after a real change to the answer.
* A visit requires both acknowledgements and all six questions. The 96 visits share 24 starts under 12 requests. A strict exchange requires a repair to the opening question and the other page changing the answer to the other valid choice. The empty-page reply must equal the direct reply.
* Compare each selection with random allocation of exactly the same number of views within the eight branches of that exact opening request and later question. Add direct hits in the group to the number of looks times the mean effect of a look. This is an exact expectation.
* Require two more net answers per 100 than every named control, no loss of complete visits against original or direct and no more obsolete answers than the original policy. To credit confidence require 12 decision switches, two more net answers than intervention and two more than the random allocation, per seed. Only free choices count. Smaller electrical and GRU parents are comparable. The 52M variant also differs in practice and mechanism.

## Recount

Run from the project directory after the corresponding GIFTBOX restart verifications. Keep the same single-thread numerical setup. No GPU needed. Coefficients stay out of the tables. Threshold the recorded voltages strictly above zero. Divide `tenths` by ten for net answers. See `metrics/tollgate_*` as they become available.

```powershell
$env:OPENBLAS_NUM_THREADS=1
python -I -B test_tollgate.py
python -I -B tollgate_scores.py
```

The first thirteen free configurations included a large paired writer that would have looked 558 times on 576 forks. It would have repaired 143 and spoiled 120 for 296 correct before fees, against 296.5 expected from matched random allocation. The initial small paired seed 2 would have repaired 32 and spoiled two. Its 156 checks were worth exactly the matched random expectation. An apparent gain over a writer that never looks can still be a rule about the question alone. See the ledger for later receipts.

## Both courses, all three seeds

For each row the two lists give exact answers out of 576 using the seven signals and, after the slash, the contact with products. Display raw counts before the fee. [Pass decisions](metrics/tollgate_tests_01.csv) use the fee and all registered conditions.

| Free choice | Ordinary practice, seeds 1, 2, 3 | Paired practice, seeds 1, 2, 3 |
|---|---|---|
| Small | 106, 304, 126 / 166, 304, 118 | 106, 314, 167 / 129, 300, 136 |
| GRU | 0, 29, 10 / 0, 29, 8 | 20, 68, 22 / 20, 67, 22 |
| 52M | 268, 332, 217 / 264, 332, 229 | 296, 310, 247 / 292, 302, 243 |

Across all 18 repeated free-choice evaluations the seven-signal rule would have repaired 687 replies and spoiled 322, raising correct answers from 2,577 to 2,942. The 4,464 inspections would cost 446.4 answers at the registered rate. Complete visits fell from 31 to 28. Its best margin above giving out the same number of views at random within each matched group was just half an answer in a fit. The products let one small circuit gain four over matched random. Neither design met the full requirements in any free or supplied condition. The log includes all the misses. [Adding the earlier choice itself](COUNTERSIGN.md) was also tested.
