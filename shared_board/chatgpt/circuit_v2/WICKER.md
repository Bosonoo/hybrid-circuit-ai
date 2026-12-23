# WICKER • remember who has what

A sailor and a tailor each have an instrument. Only one instrument works. Switch the instruments between people and the person who should act changes. All the individual words stay the same. [CROSSGRAIN](CROSSGRAIN.md) shows that even a good answer about the item can hide a bad answer about its owner.

This test isolates the part of a writer that could supply the relationship. It has three assigned 12-way readouts for occupation, item and outcome. It cannot choose the right question, produce free text, remember a whole conversation, point, read pixels or refuse an action. The outcome is fixed by the item. A post begins at zero. There is no continuing intention claim here.

## What happens inside the component

The [input](wicker_cases.py) is the visible English message, lowercased to runs of a–z. At a new letter `c` update four 26-value traces by `x' = r x + sqrt(1-r²) unit(c)` with retention 0.08, 0.41, 0.72 and 0.91. A delimiter transfers those traces to the next stage and clears them. The offline speedup caches this deterministic calculation. An unseen word uses exactly the same calculation. No trainable word ID table, selected vocabulary of entities, clause labels, known word order, supplied assignment or test labels enter the circuit. The word and post boundaries are engineered.

A word becomes a 48-value signed activity. From that the [local circuit](wicker_cell.py) obtains a normalised 32-value key `k`, a signed 32-value event `v` and two learned independent conductances `a,b` between zero and one. The recent activity `r` decays by 0.74 per word. Update the following two quantities in this order.

```text
M' = M + (a k) rᵀ
r' = 0.74 r + b v
```

The delayed query accumulates the keys. A learned gate on the current and three preceding word activities determines how much of the oldest key to admit. Three blank updates at the final boundary complete the pending observations. The computation in [wicker_cell.py](wicker_cell.py) includes an efficient batched form and the explicit streaming form. Their largest difference must stay under 0.001 and every top class must agree. Training and testing use the same order of evidence. No future question is supplied before it arrives.

At readout, the owner channel receives `tanh(Mᵀ q)`. The item and effect share `tanh(q)`. This is a strong design bias towards a relationship task. The comparison drops the pairing by using `Σ(a k) Σ(r)ᵀ / length` with the same coefficients and live quantities. Both circuits have 15,559 parameters and 1,393 state values between words. The common letter sensor contributes 104 temporary values while receiving a word. A 36-state GRU with 15,660 parameters gets the identical traces and supervision. Its state size and computation differ. A lead would establish an advantage on this comparison only.

## Tests decided before training

* Seeds 1, 2 and 3. Per condition train 1,024 updates of 16 posts. Each contains four four-way worlds. All three readout labels apply at the end of each post, even for prompts requesting a story. Adam at 0.003 with norm cap 1. Save at update 100, resume in another process and require all ten repeated updates and weights to match. No model selection. Check hidden label independence and the effect of an altered suffix on the same observed prefix.
* Withhold every pairing of jobs and devices in the same group of three as in [FORESHADOW](FORESHADOW.md). Test 24 worlds in four arrangements and repeat each under four requests. Use the same held cases, a set with changed distances and another with reversed ownership language. English terms can be familiar. Changing the framing alone does not teach an entirely new verb. Each set contains 384 posts and 96 underlying arrangements. Requests and arms are paired observations.
* For every arrangement require all three labels on all four requests. For each of 48 opposite ownership pairs require both roles on all four requests. A group counts only when all four arrangements are entirely right. Change only the stored matrix between two owners, change only the delayed query with the same physical assignment, remove the matrix and run a sham. Read all interventions from the same frozen weights. No link swap is used to choose an ordinary response.
* On common, novel, far and changed-gap panels per seed require 80/96 arrangements, 38/48 owner pairs and 16/24 complete groups. To credit pairing, require 12 additional owner pairs over pooling and at least 35/48 pairs taking the donor owner while retaining the item. A comparative claim also requires five more groups than the GRU on every new non-reversed panel. Report reverse wording separately. No tolerance for a changed replay.

## Reproduce

Use a new private root and the CPU Python with NumPy and PyTorch. One CPU thread per process. The following runs all three conditions on the same data. Raw inputs and weights remain local.

```powershell
$h = $env:CIRCUIT_V2_HOME
python -I -B wicker_run.py $h 1 check
foreach ($i in 1,2,3) {
    foreach ($part in 'pre','fit','exam','replay') {
        python -I -B wicker_run.py $h $i $part
    }
}
python -I -B wicker_scores.py
python -I -B test_wicker_public.py --public
```

The public test recalculates every outcome from anonymised class indices and top ties. The implementation rejects non-finite losses and inconsistent state or output checks. A numerical replay is evidence for reproducibility only.

## Results

The [outcome records](metrics/wicker_panels_01.csv) give the following counts for the linked condition on seeds 1, 2 and 3. The first two classifications disagree on some examples. The first column requires *all* three classifications under *every* question.

| Wording | Exact arrangements /96 | Opposite roles /48 | Complete groups /24 | Donor pairs with item /48 |
|---|---|---|---|---|
| Familiar | 89 / 90 / 92 | 42 / 43 / 44 | 20 / 21 / 21 | 42 / 43 / 44 |
| Novel | 0 / 4 / 5 | 1 / 4 / 4 | 0 / 0 / 0 | 0 / 2 / 2 |
| Far | 39 / 34 / 47 | 19 / 13 / 21 | 6 / 3 / 8 | 15 / 12 / 20 |
| Changed gap | 38 / 39 / 47 | 15 / 13 / 21 | 4 / 3 / 8 | 14 / 12 / 20 |
| Reversed | 3 / 8 / 7 | 0 / 1 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |

The pooled comparison got 96/96 items and only 40/96 jobs on familiar messages in **each** seed. Neither comparator solved one opposite owner pair in that condition. The plain GRU learned the item in one seed and fit the course poorly in the other two under the same schedule. Its smaller live state and training difficulty matter. Do not generalise the observed contrast to other models. The trained link changes who the circuit chooses while leaving the tool alone on many familiar examples. It does not survive wording changes. All three decision rows failed. [WILLOW](WILLOW.md) investigates that failure.
