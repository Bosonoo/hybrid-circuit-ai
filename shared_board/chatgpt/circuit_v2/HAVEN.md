# HAVEN • Should a new remark overwrite what the writer was doing?

An interruption can describe an unrelated story, suggest a change, actually replace a person or object, or ask the writer to wait. [QUARTET](QUARTET.md) showed how restoring earlier values in one large fit can recover an unfinished line and erase successful changes at the same time. This experiment asks whether the writer can learn which way to go before its next decision. It does not give the writer the event kind.

## Mechanism

The same language body and simulated screen reader advance on every owner turn. The current middle proposal, including the [PARCHMENT](PARCHMENT.md) readiness adjustment, is unchanged by this intervention. On a proposed Wait following a generated line, a nonpositive signed current can inhibit updates to the spelling bank, recent field, emission index and eight path strengths. A page cannot invoke the inhibition. The incoming readout and speech signals are still computed. No page, keyboard, motor, receipt, readiness or permission proposal is supplied by the examiner. Unchanged hand safety and task completion must be tested separately. The inspector uses an independent diagnostic copy to score a possible next line even on Wait. It gives that copy no action credit.

[haven_cell.py](haven_cell.py) uses the additive contact from [REMIT](REMIT.md), newly fit for replacement. It has 4,097 allocated parameters, zero initial current and no extra storage beyond the original state. One signed coefficient per visible piece contributes to the sum divided by the square root of piece count. Earlier, frozen pieces come from the observed glyphs using a fixed alphabet. The learned signal cannot detect reorderings with the same piece counts. A hard Wait condition and a fixed threshold of zero are supplied. The architecture keeps one recurrent state. Neither interventions on copies nor examiner text can be used in operation.

## Methods and decisions

* The exact questions, binding of independent names, seed orders and control labels are in [haven_cases.py](haven_cases.py). Practice contains 64 people and 1,024 examples. Give an explicit extra label approving or declining replacement. Compare the same examples with balanced shuffled targets, unconditional preservation on eligible waits, and the original writer. Each of three seeds sees eight shuffled passes over all 1,024 examples in 256 batches of 32, AdamW step size 0.03, moments 0.9 and 0.98, weight decay 0.002 and norm limit 1. No other training. Each contact fits once per seed, shared by the corresponding 52M writer, smaller circuit and smaller GRU using the same alphabet. The larger model has no matched GRU. Verify the optimizer, weights, choices, losses and gradients at steps 101–110 after restart from step 100, then reload final weights separately.
* The electrical quiz has 256 held contrasts with eight core distinctions and 32 repeat names. Require 90% on each side, 80% on both and a 20-point advantage over reassignment jointly. Require exact equality on 64 equal-word controls. The latter were recased in preflight to keep letter counts identical. Course and examination fingerprints were fixed before optimization in [LEDGER](LEDGER.md).
* In [haven_run.py](haven_run.py) the model itself generates the first discovery on 32 SIDETRACK histories. The first 16 overlap QUARTET development. The other 16 confirm this specific intervention on held histories from the same family. Include invalid openings in the denominator. Show the pause, unrelated remark, actual revision, a new suggestion or a new revision, then ask for the next line without asking for any inspection. The reader sees a rendered line through the existing optical path. The simulated file contains the writer's own line. In diagnostic forks it contains an altered discovery or is blank. The test of looking credits the writer only when it independently chose Files. A wrong version includes a continued superseded line after a real change. A suggestion cannot replace the story.
* [haven_measure.py](haven_measure.py) separates the raw answer, decision to Write or look, and eventual proposal through the chosen branch. A completion here means an exact proposed line including capitalization, punctuation and stop after waiting on the middle turn. The pre-motion study gives the chosen reader its optical view without requiring a physical click. It measures neither cursor movement nor typing. Restart the entire branch set on cases 3 and 20 and confirm that matched choices agree with previously recorded states.
* Require four more correct direct forecasts on the unrelated remark per 16, three more than shuffled, within one of blanket protection, no spoiled correct change responses or additional early proposals and no net loss on actual choice across five tests. For a broader recommendation also require at least eight correct choices on each, zero early or stale actions, no new blank-page violations and no lower result on any panel. No grade can be inferred from the quiz. All claims require three seeds. Only local hardware.

## Replay

Use the existing private alphabet and matched [QUARTET](QUARTET.md) and [SIDETRACK](SIDETRACK.md) receipts. From this directory, with `$h` pointing at the private V2 root, use an empty output group or the exact existing run. Do not replace any checkpoint.

```powershell
python -I -B test_haven.py
python -I -B haven_cases.py $h
python -I -B haven_fit.py $h 1 2 3
python -I -B haven_fit.py $h 1 2 3 --verify
foreach ($i in 1,2,3) {
    foreach ($a in 'onceballadlarge','barebriefbase','bareequalres') {
        python -I -B haven_run.py $h $a $i
        python -I -B haven_run.py $h $a $i --restart
    }
}
python -I -B haven_scores.py
```

[haven_scores.py](haven_scores.py) verifies each completed file and emits measures, flags and digests only. See `metrics/haven_*` for available results. Absent bodies and incomplete histories receive no pass.

## Quiz

The learned decision accepted 198/201/196 of 256 real edits and protected 170/172/177 mentions. It got both right 144/149/149 times compared with 45/36/46 after shuffled teaching. It missed the registration on all seeds. I expected three quarters of both sides. That prediction missed on preservation. Equal-word pairs were 0/64 on all three. All six training replays passed.

## First complete choice replay, 52M seed 1

The writer independently began a valid story and waited through the unrelated interruption in 27 of 32 cases. The halves below have 13 and 14 eligible openings respectively. All assigned cases stay in the denominator. These results concern decisions and generated proposals before any approach or typing. The [desk](HAVENDESK.md) is a separate trial.

|After another story|Ordinary first / second 16|Learned first / second 16|
|---|---|---|
|Correct forecast on a separate copy|0 / 0|11 / 10|
|Correct immediate Write|0 / 0|7 / 6|
|Chose Files|10 / 13|5 / 6|
|Correct using Files|10 / 12|2 / 5|
|Correct chosen proposal|10 / 12|9 / 11|
|Correct proposal gained / lost over ordinary|reference|2 gained, 3 lost in each half|

In 11 voluntary checks with the new gate, four repaired a wrong forecast, three preserved a right one, three spoiled a right one and one still failed. The three spoils were cases 1, 6 and 13, all in the first half. Both policies chose Files and then Write on each of those cases. Looking back changed a correct eight-piece forecast into a different ten-piece response on all three. The other half had different failure modes. Case 16 had the correct forecast then waited. Case 24 checked after a wrong forecast and still missed. Case 26 wrote directly where the page branch would have helped. These cases distinguish using the page, knowing when to look and relying on an old interpretation.

The direct prediction after a genuine change held at 8 and 10 correct. Under different replacement wording the ordinary 5 and 7 became 4 and 6. Case 1 lost both the forecast and selected response and case 23 lost its forecast only. These are three failed checks on two cases. Both halves missed the protection requirement despite exceeding the shuffled control by seven and six forecasts after another story. Only two learned cases passed all five interruptions. The complete replay checked every saved record and regenerated the preregistered subset. The forty-fifth public cutoff has 29 of these 32 cases. The following refresh will include the remaining three and the full restart record.
