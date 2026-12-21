# Two lines the writer chooses for itself

The [original short stories](CODA.md) asked for a given person finding a given object. Even a perfect continuation could have been answering the first request again. This follow-up asks whether the writer can use a choice the owner never specified. The eight cases, two sampled openings per case, training controls and continuation forms were registered before scoring the reserve in [SURPRISER](SURPRISER.md).

## Where the detail comes from

Give two copies of the same writer the same pixels and body state. Only their registered sampling streams differ. Neither knows which object to find. Grade every attempted opening, including failed actions. A useful pair needs two valid typed openings for the same person with different discoveries. Supply neither the first field nor any accepted text as language input. The body sees only the simulated screen, its own numerical state, movements and earlier emitted contacts. Save its state at the end of that first turn and branch it into different futures.

* Ask for the next sentence immediately. Give credit here for a continuation without consulting the page.
* Mention an unrelated story, wait, then give the same next-sentence request. No words in that request tell it to open Files. Run again with the page replaced by the actual other twin's text and a third time with an empty page. Compare the image, movement and press through the first visible file frame. The continuation must change with the twin's choice and stop safely on blank. The twin who wrote the page is a separate experimental subject. It supplies no live answer or control.
* In another copy really change the hero and the object. Use the same original paper. Now an ideal writer continues from the correction and leaves Files alone. Check a separate request for a Chat reply, and a cancellation.
* Reload from the same opening state in a new process. Repeat the interruption and original file condition. Compare the raw movement sequence, simulated interaction, visible results, output and final state, including the random stream.

Each file starts empty. The toy application appends the exact submitted Write field and a boundary between lines. An unsubmitted field cannot supply text, a failed response cannot become an ideal draft, and a Chat entry never changes the file. The editor opens a fresh entry area for each sentence. It does not implement operating-system file handling or a long editable document. The file is separate from the learned state. The model can consult it only by an actual simulated press followed by the visual reader. The examiner changes this content only in the two counterfactual copies.

## What is measured

Require at least 12 valid openings of 16, at least four of eight with different objects, at least three of eight matching both writer-chosen details after distraction and two confirmed by the file and blank interventions on both twins. Require 12 direct, 12 revised and 12 Chat successes with no early actions on notices or cancellations, unintended edits or held controls. At least two pairs must meet the intersection, with at least one more than each baseline. All earlier gates and all seeds remain necessary for promotion. Preserve earlier and negative results even when a comparison never qualifies. Keep the three seeds separate. The two small parents of similar size have different implementations. No large GRU is available.

The examiner recognises four items and their four taught continuations. Its rule is invisible to the writer. No case supplies an object list to the model, and the spoken vocabulary uses the inherited device mask. The visual decoder, supplied tab letters, known layout contract, menu threshold, teacher actions in training, short spelling budget and simulated receipt mechanism still matter. A successful sequence would show restricted transfer of an emitted choice, not a general ability to write fiction, read a desktop or know when it is unsure. Permission failures are retained even on a wrong story.

## Reproduction

[Fixed messages](twins_cases.py) · [Physical rollout](twins_run.py) · [Exact scoring](twins_scores.py) · [Tests](test_twins.py) · [Ledger](LEDGER.md)

Use the checked original CODA parents and prior SURPRISER outputs for the same family and seed. Keep manuscript content, actions, frames, saved states and all names private. PowerShell commands in the research directory follow.

```powershell
& $py -B -m unittest test_twins
foreach ($i in 1..3) {
  foreach ($arm in 'onceballadlarge','barebriefbase','bareequalres') {
    foreach ($kind in 'held','parent','reset') {
      & $py -I -B -u twins_run.py $h $arm $i $kind
      & $py -I -B -u twins_run.py $h $arm $i $kind --verify
    }
  }
}
& $py -I -B -u twins_scores.py
```
