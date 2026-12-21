# Can the end of a story teach the circuit what to save at the beginning?

SCRIPTORIUMR is the one declared change to the [long writing study](SCRIPTORIUM.md). See [the register](LEDGER.md) at 22:16:17 UTC on 21 December for the frozen cases, order and predictions. The code uses the shorter name CREDIT. Results require actual training, free writing, restart and earlier skill checks for the same fit.

## Why this comparison

In [the audit of the training blocks](UNSPOOL.md) just over 95% of long contrast targets could send no gradient back to the first difference in their pair. They still received forward information. Carrying the forward state through a boundary and teaching an old deposit from a much later loss are different operations.

[EXEMPLAR](exemplar_scores.py) also found an issue with the course. The two versions of each passage have an added opening. Among 386 long answers per seed, the person's occupation appeared anywhere **after** that line in 10, 10 and 14. The chosen name and item both recurred past word 900 in 358, 360 and 368. Word counts can miss a job suggested by action. The added job is sampled without checking whether it fits the source text. Keep that limitation and the original scores visible. Changing the course here would also change the control.

## What changes during practice

With contact `x` including its bias, proposal `q`, sigmoid gate `g`, effective rate `r` and hold `h`, the ordinary update is `y = h y_old + r q`. An existing reset clears both terms. For each row keep two training sensitivities, one for each of the linear maps in the deposit. The equivalent sequential form, conditioned on observed contacts, is

```
E_proposal = h E_proposal + r (1 - q²) x
E_rate     = h E_rate     + r (1 - g) (q - y_old) x
```

The implementation uses the exclusive product of later holds to sum these contributions in parallel. It never divides by a product of holds. The local gradient through the current block is unchanged. Multiply the incoming state gradient by the **previous** sensitivities, sum over streams, add to the two corresponding rows and clip the combined gradient. The sensitivities advance from actual earlier updates. Dependencies through other projections, older hidden activity and changes of the parameters themselves are excluded. Only the two deposit maps get this extra gradient.

At 128 rows with two sets of 129 coefficients this adds 33,024 floats per training stream. At 16 streams that is 528,384 floats or 2,113,536 bytes in FP32, excluding intermediates. It adds zero fitted coefficients and zero live inference memory. The deployed reader is the original Writer. The saved practice state includes the sensitivities. The original detached early writer, its rehearsal exposures, streams, order, optimiser, stop, sampler and vocabulary are the controls. The GRU controls the small circuit. The 52M parent has different prior experience and wiring.

## What would count

Use all three seeds. Reuse the four original panels. On the held two-request panel and the separate recombination set require at least 12 of 24 valid late names, a gain of four over the detached control **on each**, no loss of correct name answers and no more than two points lost on earlier tasks including corrections. The new panel has 12 requests, two draws per request, different wording and a cyclic item shift of five. Its baseline is a fresh rollout of the frozen earlier fit. The combined suite digest is `287f5baf42691c1daf68191f4f56f11cc27815aad90d82f420be90365f817405`. It includes shared vocabulary. See the overlap counters in `metrics/exemplar*`.

Keep failed openings and early stops. Report repairs, losses and repeated names. The full continuity screen still needs 16 of 24 and six distinct successful pairs on each panel followed by individual review. Erase, exchanged and sham state tests are interventions. They cannot earn unaided writing credit. These runs generate language directly. A successful run would leave visual rereading and physical typing to test separately.

## Replay

Use the original SCRIPTORIUM data, preflight, verified early fit and its held rollouts. Keep private roots and output directories separate for independent attempts. Repeat the following for the three actors `barebriefbase`, `bareequalres` and `onceballadlarge` and seed numbers 1 through 3. For a given actor keep both fit stages ahead of the additional held panel.

```powershell
python -I -B test_credit.py
python -I -B test_exemplar.py
python -I -B exemplar_scores.py
$a='barebriefbase'
$i=1
python -I -B credit_check.py $h $a $i
python -I -B -u credit_fit.py $h $a $i early pre --attempt 1
python -I -B -u credit_fit.py $h $a $i early fit --attempt 1
foreach ($stage in 'main','restart') {
    python -I -B -u credit_run.py $h $a $i reference $stage --engine graph --attempt 1
}
foreach ($stage in 'main','exchange','restart') {
    python -I -B -u credit_run.py $h $a $i early $stage --engine graph --attempt 1
}
foreach ($stage in 'openings','retention','restart') {
    python -I -B -u credit_play.py $h $a $i early $stage
}
python -I -B credit_scores.py
python -I -B credit_roll_scores.py
python -I -B credit_hold_scores.py
```

The five synthetic checks passed with a maximum absolute difference of 0.000002861023 against full precision differentiation in the multiple-block fixtures. They include a loss arriving after a boundary with no further deposit. The first real-reader fixture shortened a batch before a full-batch shape check and stopped. It now slices after that check. Its temporary nonzero output weights only test gradient flow and are discarded. The practice runs use their original initialisation. The ledger and hashed tables establish which runs happened. A command listed here does not establish its completion.

## Cross-block checks with the seed 1 parents

All three short checks initially had an added gradient norm of zero. The second block was able to send a signal to a previous deposit. The ordinary writer loaded the same state dictionary with strict checking. On a five-piece continuation both the predictions and all resulting states were identical with the training-only derivative code removed. No weights were updated in this fixture. It does not show that an answer improved.

| Starting body | Parameters | Added norm on block two | Initial model digest |
|---|---:|---:|---|
| barebriefbase | 5214208 | 0.04074544832110405 | `48dcff0afe8b7836a337d95badb8d661098c1164329dc8ace7d92c519b84f1e1` |
| bareequalres | 5195776 | 0.0383879654109478 | `b7ff264245aecf264a170169ab8e84fe689b33cd2877da109c5f43a143b7a9fd` |
| onceballadlarge | 52464160 | 0.019189026206731796 | `26f8d1cc64c54e2ae6a44c374714086ee921183f396bfccc60196d0d469b6bad` |

The extra held-prompt configuration has digest `287f5baf42691c1daf68191f4f56f11cc27815aad90d82f420be90365f817405`. Here only the configuration and random streams were checked.
