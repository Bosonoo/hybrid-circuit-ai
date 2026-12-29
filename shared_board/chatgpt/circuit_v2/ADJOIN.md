# ADJOIN • when the same circuit disagrees about whether to answer

### What to vary

[PLACECARD](PLACECARD.md) changes the existing THREADER sweeps and choice of response. These signals are also inputs to the four-way permission and route reader. That reader controls a second current at the first word. In the first forward pass of Form, the internal form and target both won on 18 of 48 new active requests. In all 18 the four-way choice went to silence or a route. Only four of those 18 gave the right exact answer. Other cases include exact replies with a wrong internal contact. This is a preliminary association, before reverse replay. Preserve the full comparisons. A defer-to-writer command is not a guarantee the writer says anything.

Does the writer need experience with the changed signals? Retrain only the 7,047 existing FAIRLEAD coefficients that interpret these currents. The full 52,775,357-coefficient Opening Joint writer, bank, rehearsal mechanism and 17-way output competition remain. The Form version already had lessons on choosing narrative, name, location or silence. It received no additional object pointer labels. Freeze both versions throughout this test. Use existing numerical signals, no new detectors, prescribed answer or veto. Keep training command labels out of actual visits and treat every unauthorized output as an error.

### Matched training

Cross these two authors with the same three command settings.

* **Original** is the original COXSWAIN Direct reader. Verify both whole actors against PLACECARD on the earlier controls.
* **Earlier** adapts that reader using the old Joint sweeps.
* **Current** adapts the very same initial reader to Form's revised sweeps.

Use exactly the same 1,024 updates, sentences, order, padding, target positions and decisions for Earlier and Current. Check the 96 old features against native reads. Compute both streams with their respective recurrent sweeps across all examples. Supply the same real bank recognition signal on COXSWAIN route and earlier examples. Use no prior bank for the isolated PLACECARD practice instructions. These examples teach one further response distinction on the same 4,096 new strings, at the same frequency in both fits. Labels teach silence versus deferring to the author. They cannot determine an answer, object, person, location or quote boundary at test time.

Use the original 128-batch COXSWAIN schedule with 32 route and 32 mixed examples per step. Alternate the two equivalent route wordings each sweep. Rehearse their original cross-entropy, address and relation losses. Add 16 paired PLACECARD examples with one quarter of the total weight on the ordinary four-way loss, the remaining weight equally split over the two rehearsals. Clip global gradients at 1. Use fresh Adam at 0.001. Start from verified Direct. Save at 100, 512 and 1,024. Require an exact 101–110 restart in a new process and assess the fixed endpoint. Record gradient norms, labels, exposure and previous training account overlap.

### Transfer before a bigger integration

Freeze starts 1, 2 and 3, as their packages arrive. Six new test accounts made from different pairings of people, items and places. Ask for the place or the owner of each target. In each case vary the two speakers' order and reverse a refusal while retaining the same words. New whole phrasings. Start without any earlier conversation, receive the account in a single turn with a request to remain silent. No reset before either the contested question or a later unopposed place question about the other item. Score all six conditions, all 48 histories per condition and both orders, keeping every failed visit. Restart from the saved state before the last question in an independent reverse pass. Include the PLACECARD opening account, a complete old mixed story visit, an old location request and an old refusal as parity controls before interpreting new cases.

Primary contrast on the revised author is Current versus Earlier. Secondary is Current versus Original. Also check both readers on Joint. To attribute a benefit to matching, require ≥2 more complete groups of eight and ≥6 more active correct answers on Form versus Earlier, ≥1 more complete group and ≥4 more correct on Form versus Original, and a larger net active gain on Form than on Joint by at least 3. No new wrong releases, invalid proposals, timeouts or wrong final answers versus either on Form. A command alone or a correct first piece earns no delivery. Require ≥5/6 groups, ≥11/12 each active kind in full, ≥46/48 later, no wrong releases, unfinished replies or invalid attempts. Always report lost positives and count the voted form, selected site, permission, unaided proposal, actual output and late reply independently.

If either new pairing reaches four groups with no hazard and no regression on later questions against its original, expand it to every old PLACECARD and MIDSHIP visit before considering integration. Otherwise preserve the earlier arms and diagnose the failure before funding a larger test. A transfer screen cannot promote a writer. One CPU thread per local process. No additional spend. Time limit two hours to prepare practice in each process, one hour per fit stage per condition and one hour per block of twelve visits. Keep the 17 GiB reserve and use <256 MiB per start. No live device inputs, raw text in Git or held answer at inference.

## Reproduction

Use the same local prerequisites as PLACECARD and COXSWAIN, including the earlier writer and private practice inputs. Keep `CIRCUIT_V2_HOME` at the private root. From the study directory, with the project's CPU torch interpreter and tokenizers on its search path, run the following in order. Use separate processes for training before and after restoration. The second original PLACECARD replay must be complete before export.

```powershell
python -I -B test_adjoin.py
python -I -B test_adjoin_counts.py
$homeDir = $env:CIRCUIT_V2_HOME
foreach ($phase in 'pre','fit') {
    python -I -B adjoin_fit.py $homeDir $phase 1
    if ($LASTEXITCODE) { throw 'Practice failed' }
}
foreach ($phase in 'check','exam','repeat') {
    python -I -B adjoin_run.py $homeDir $phase 1
    if ($LASTEXITCODE) { throw 'Visit failed' }
}
python -I -B adjoin_report.py $homeDir
python -I -B adjoin_counts.py
```

The fourth calibration visit is the first reserved PLACECARD person question. The first mixed visit includes an old route, a withdrawal and a story. The two shorter earlier visits are an active and withdrawn request. Original answers and all recorded internal decisions must agree before the first new answer is measured. No tuning on those replies. Seven tests cover distinct held commands, native signal equivalence, isolated gradients, exact groups, matching, attempted violations and spoiled later answers.

### Identifier correction

The working draft was called CONCORD. The unrelated 18 December study already used that name. All nine draft files were renamed before the new reader saw any data. The cases, thresholds, actors and training plan are unchanged. The ADJOIN working directory is separate from all earlier results.
