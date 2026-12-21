# Does the writer bind the case to its destination?

[Registration](LEDGER.md) · [Why this question](CASEMAP.md) · [Stories](trestle_cases.py) · [Electrical trace](trestle_cell.py) · [Lessons](trestle_data.py) · [Training](trestle_fit.py) · [Earlier tasks](trestle_play.py) · [Two questions from one state](trestle_route.py) · [Training receipts](trestle_scores.py) · [Answer receipts](trestle_exam_scores.py) · [Preflight](trestle_edition_scores.py)

A writer can say “blue case” correctly every time without knowing where that case went. [PORTAGE](PORTAGE.md) and [CASEMAP](CASEMAP.md) expose this gap. Here the same writer must answer opposite questions on one story. The destination changes even when the list of place names and the order of their appearance stay fixed.

## What the writer gets

Start at each verified 1,024-update paired PORTAGE checkpoint, using the small circuit, matched small recurrent GRU and larger electrical writer with its own training history. No new text outside the simulated conversations and practice material. Only the questioner can write this additional trace. The speaker marker and reset convention are supplied. The circuit sees neither the task nor the answers at evaluation. The training and examination software knows which colour, destination and referent to ask for. Those labels are used to generate practice examples and score only completed answers.

One short trace and one longer trace each have 128 real values. A speaker current makes 257. Project the normalized token embedding and compute two bounded values and two rates. The rates are logistic functions, zero except on a questioner's lexical contact. At a reset, clear both traces. Else use the following update, with products by coordinate.

```text
short(t) = (1 − rate) × short(t−1) + rate × target
product  = short(t−1) × value
addition = (short(t−1) + value) / 2
long(t)  = (1 − strength) × long(t−1) + strength × chosen
```

The two arms share initial parameters, reading rule, old goal trace and data. The short trace, a projection of the present contact and the longer trace modulate the returning current. Only its final mixing weights start at zero. The question can change these same traces. Both arms retain other multiplications in their gates. This isolates one operation and does not establish a general advantage over addition or over a GRU. Both signals are bounded by one. They can have different variances.

The added 148,096 parameters give 5,247,104 for the small circuit and 5,228,672 for the GRU. The larger writer adds 246,400 for 52,497,056. Train all parameters. The three peak rates are 0.00012, 0.0002 and 0.0015 on the small fits, 0.00005, 0.00015 and 0.0015 on the large fits. See `method`, `WARM` and `arc` for exact scheduling. Save transition, optimization and random states. Confirm the first ten updates after 100 before accepting a run.

## Practice and examination

Use 16 streams of 256 pieces per step, with 8,192 new requests per seed across 1,024 steps. Eight streams remain from the parent. A story is paired with the opposite case question and then with the two routes exchanged. Of the changed rows 6,144 ask directly for a destination. The other 2,048 teach mention, order, current case, location, belief and hypotheticals. Include a 0.20 first-difference contrast against the paired answer. Neither spelling nor a case identity is provided at test. Held colour pairs and place pairs are excluded from the new lessons. Older material and ordinary vocabulary may overlap. This is transfer within a constrained task.

The preflight string replacement changed a suffix in “coloured” in five of 18 examination questions. Corrected before training and retained the original receipts. The six training and contrast streams were unchanged byte for byte. Five course tests and three grading tests passed. All 18 configurations were checked. Parity on small seed 1 was checked with both courses before training. These checks earn no task score.

* A full diagnostic has three colour and destination sets, two accounts, three question forms and two target colours for each of 32 transported histories. The 1,152 replies are repeated questions. Six saved batches of twelve are reloaded in independent replay. The remaining states are rebuilt. Require identical outputs for the full diagnostic. The earlier VIOLIN test separately replays its four designated branches.
* On the original colour pair with original question forms each of the four panels requires both questions right on 24 of 32 transported histories and six of eight complete groups. Each group crosses which case now contains the instrument with which case goes where. On 14 additional panels require six complete groups per panel. A second column reports the stricter two-part screen there too.
* Retain the original VIOLIN, familiar-wording and short old skill checks, with the before and after figures. Require at least six complete location groups on each original panel, the full earlier gates, and no loss over two percentage points. For product credit also require an average gain of two groups per primary panel against addition on each seed. Record all failures. The GRU compares only against the smaller model.
* The original PORTAGE task answers used CPU inference. The new route answers use the same device and numeric engine for prior, product and addition. The older comparisons to CPU carry a backend difference. The graph runner checks one-step agreement over 216 contacts per process. No lookups, handwritten location rule, external memory or human intervention can answer. This test has no desktop actions.

## Reproduce

Use the same private root and verified parents from [PORTAGE](PORTAGE.md). Start in this directory with the project interpreter, deterministic setup and single-thread settings. Prepare data once, verify in a separate invocation. Run for seeds 1, 2, 3 with `barebriefbase`, `bareequalres` and `onceballadlarge`. The following example shows the first small writer. Use a fresh attempt number if resuming a stopped phase, preserving its evidence. Full fits depend on a successful preflight.

```powershell
python -I -B test_trestle.py
python -I -B test_trestle_route.py
python -I -B trestle_data.py $h 1 2 3
python -I -B trestle_data.py $h 1 2 3 --verify
foreach ($course in 'product','addition') {
    foreach ($stage in 'pre','fit') {
        python -I -B -u trestle_fit.py $h barebriefbase 1 $course $stage --attempt 1
    }
}
foreach ($course in 'prior','product','addition') {
    python -I -B -u trestle_route.py $h barebriefbase 1 $course --engine graph --attempt 1
    python -I -B -u trestle_route.py $h barebriefbase 1 $course --engine graph --attempt 1 --replay
    if ($course -eq 'prior') { continue }
    foreach ($panel in 'openings','retention','restart') {
        python -I -B -u trestle_play.py $h barebriefbase 1 $course $panel
    }
}
python -I -B trestle_scores.py
python -I -B trestle_exam_scores.py
```

The optional edition audit uses the earlier unscored local packs. The program reconstructs both versions of the question and data code hashes. Check the ledger and `metrics/trestle_*` for actual runs. The reproduction commands also cover pending studies.
