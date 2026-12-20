# Right answer, wrong window

[Observed failure](QUARTO_DESK.md#second-seed) · [Commands](parlour_cases.py) · [Restoration](parlour_run.py) · [Scoring](parlour_scores.py) · [Register](LEDGER.md)

Two 52M ORCHARD visits in the second seed changed an object in a sailor story. Asked what the current object was, the circuit typed the right answer into the document. It should have replied in the conversation. The same question followed a hypothetical change in the paired history. Could earlier activity be driving the wrong application choice?

First reproduce the direct QUARTODESK response and sampling state at each step. The true answer is checked only after generation. Align the screen, observation and chosen destination with the physical trace where the preceding turns were delivered. A missing or halted prefix stays in the coverage count. Re-read the same owner message from the current screen after keeping the history, restoring an identical copy, exchanging the two histories, erasing the history or leaving out the most recent exchange. Compare the existing alternative readout trained on the current input. Frozen seeds 1–3 for both courses and three bodies, including the small residual GRU. No new training.

Identical pixels isolate carried activity. A changed choice after replacing the past can establish sensitivity to that past. Clearing a history that contains the answer is a diagnostic intervention. It cannot establish a viable solution. No distance travelled, click, typed answer or rescored visit is credited here.

## Questions and safeguards

Twelve new wordings ask for the same fact and independently specify Write, Chat or no action, twice each. Keep the same underlying histories for every directive. Check against both the earlier menu course and its withheld lines. We cannot rule out wider pretraining exposure. Hand supplied components include the three-way menu, fixed labels, render convention, control interval, optical reader and 0.65 confidence rule. All actual words are read from rendered owner lines. A low-confidence abstention does not earn a correct silence decision.

Per seed require all original requests correctly addressed, at least six of eight contexts with all six unfamiliar variants correct on **each** follow-up, no proposed action on silent requests and no coverage loss. Cross histories on the same person and object questions. Test a silent command with both application names in view. The separate input head and erased histories provide controls. Selections are reported before any physical action.

## First result

The motivating fit matched the 19 comparable physical choices. The two misdirected answers remained misdirected after omitting the last exchange, contrary to prediction. The opposite history led to one Chat and one abstention. Empty history and the input control chose Chat twice. This implicates the longer context. On new commands, just 35 of 96 were correct with confidence. In 29 of 32 silent variants it would have acted. Zero full six-command sets passed. The complete gate failed.

```powershell
$h = $env:CIRCUIT_V2_HOME
$py = 'python'
& $py -I -B parlour_cases.py
& $py -B -m unittest test_parlour
foreach ($i in 1..3) {
    foreach ($f in 'balladlarge','briefbase','equalres') {
        foreach ($c in 'spindle','orchard') {
            & $py -I -B -u parlour_run.py $h $f $i $c
        }
    }
}
& $py -I -B parlour_scores.py
```

The private root needs QUARTODESK controls, frozen models, the alphabet and glyph fixtures. Public `metrics/parlour_*` files contain scores, confidence, fingerprints and branch coverage. Choice numbers 0, 1 and 2 mean Write, Chat and leave alone. Instruction −1 is the earlier question. The order of the other six is fixed in the case generator. The first reporting check compared numeric dictionary keys to their string representations on disk. Comparing canonical JSON fingerprints resolves the mismatch without changing any trials.

## All eighteen sets of visits

Every one of the 272 comparable application choices from physical visits was reproduced. The direct speaker reached 340 earlier questions across 72 visits. The full target was 360. The live choice was correct with sufficient confidence on 302/340 and the input control on 257/340. Missing prefixes remain ineligible.

On the unfamiliar directives the evaluation reached 272 contexts. Each appeared six times, producing 544 Write, 544 Chat and 544 quiet requests. The count is balanced by instruction. There are fewer distinct contexts and wordings than trials.

| Retained history | Correct with confidence / 1,632 | Proposed an action on quiet requests / 544 |
| --- | --- | --- |
| Full | 619 | 376 |
| Most recent exchange omitted | 642 | 365 |
| Empty | 644 | 342 |
| Current input control | 696 | 258 |

The input control had zero context-dependent changes on all 952 paired observations, as predicted. It still proposed acting on almost half of the unfamiliar quiet requests. No eligible fit or control completed even one full six-instruction set. The prediction about omitting the latest exchange on the two original mistakes failed. The apparently stronger input control on unfamiliar directives was weaker on the original questions. These were decisions before movement. [Decisions and coverage](metrics/parlour_decisions.csv) · [Actual window and answer](metrics/parlour_direct.csv) · [First paired histories](metrics/parlour_twins_01.csv).
