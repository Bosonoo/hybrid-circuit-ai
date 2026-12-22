# Learning when to let a new word in

[Registration](LEDGER.md) · [Frozen diagnosis](PARENTHESIS.md) · [Practice](parenthesisr_cases.py) · [Transition](parenthesisr_cell.py) · [Evaluation](parenthesisr_exam.py) · [Training and replay](parenthesisr_run.py) · [Checks](test_parenthesisr.py) · [Results](parenthesisr_scores.py)

The first frozen circuit lost 255/256 direct proposals after one other person. Restoring one spelling row alone recovered 255. So try learning a write permission from the current line and adjacent control voltages. Keep the original charge path, four signed rows, reader, page contact and answer current. Compare frozen, ordinary retraining of the original four gain logits, one shared permission and four learned permissions, plus a cyclic row reassignment of the last fit at examination. Shared and independent variants use the same number of coefficients with the shared one averaging logits. Genuine history sequence in training, with no supplied line relevance or role signal. Supervise from five answer targets and the earlier seating loss only. Three LIVEINKR matched circuits and three GRUs, same streams, Adam at .003 for 600 updates of 32, norm cap one. Keep old voltage dynamics and optics fixed. The optional feedback attenuates the old write. Initialise exactly neutral before training. Use a uniform half-open start during training to permit gradients through overwritten examples. Check actual full spellings and stops in evaluation, and save private weights for a new-process replay.

Repeat the old panels plus 128 paired fresh histories with a clear story suggestion question, familiar decision language and unseen names and interruptions. Pair discussion versus real change. After one and eight mentions of other people, require 112/128 complete five-question pairs at each delay. Require at least 32 more than frozen at eight, and on familiar uninterrupted warm and same panels at most four fewer pairs than frozen. After eight other people, require 224/256 both original and current and 224/256 latest proposed spelling separately after a real further change and after a further mere suggestion. Include a held different-story distraction and an unfamiliar object. On both after eight require 96/128 complete pairs. No more than two looks at an outdated current answer after a genuine change on the primary person set. Report old familiar and reworded questions separately, including erased versus intact, route, unsafe checks, full pairs and false freezes. For adopting row specificity also require at least eight pairs more than each fitted comparison on the primary eight-person panel and eight more than exchanged rows, every seed, with no lost prior limits. Otherwise prefer the simpler successful fit. Predict training will improve the ordinary person interruption while another story will still intrude. Predict no convincing advantage of per-row over shared. This is a spelling component test. Do not combine it arithmetically with a writer or motor score. No more revisions in this study. Local CPU, USD 0.

## What changes on a line

For the original learned write rate g, the new rate is `g × min(1, 2 sigmoid(4d))`. The extra linear drive d reads local surface features plus pre-line and post-line control voltages. It never sees supplied line meaning, relevance, frequency, future query, correct spelling or current row contents. It starts at zero for exact parity. To train, initialise its bias to `−log(3)/4`. Other learned parameters stay fixed. The original, shared and separate gates have 132, 452 and 452 trainable coefficients on the 32-voltage circuit and 100, 388 and 388 on the 24-voltage GRU. Averaging the four new linear drives for the shared arm reduces its effective dimension. Cyclic exchange moves the fitted permissions by one row, keeping the original rates where they were. No further calibration of looking.

Each of the 600 batches contains sixteen pairs. Draw names from the earlier 480 training values. Warm visits start with a blank, owner and actual first three words. The two histories then disagree on whether a suggested name was chosen. Use 0, 1, 2, 3, 1 intervening remarks in a repeating cycle. A quarter of pairs in expectation include a further suggestion or choice at a random place among those remarks. Use the full signed spelling for evaluation. The cheaper correct-name mass projections used in the five-way loss during training cannot affect the controller because its voltage and rate do not depend on those values. Training-only targets and the distinct-source assignment prior are supplied. Check line, word and exposure hashes across fits.

The clear panel adds held names and a story-specific offer question. Earlier ambiguous role terms and rewordings stay visible separately. A complete pair means all five replies on *both* sides, including an on-screen question and deferral. Only a synthetic display is available, with old optics and owner contact pulses. A stale look is an inspection for the current answer when the page disagrees. Even approval of a further change does not edit this original page. The shifted test swaps gains even at the initial deposit. Its losses alone cannot establish specialization.

## Replay

From the V2 directory and the same private data root after a PARENTHESIS replay, use the existing CPU environment and one CPU thread. Example in PowerShell.

```powershell
& $cpuOnly -I -B test_parenthesisr.py
foreach ($i in 1,2,3) {
  foreach ($k in 'rich','grurich') {
    foreach ($phase in 'fit','first','again') {
      & $cpuOnly -I -B -u parenthesisr_run.py $h $i $k $phase
      if ($LASTEXITCODE) { throw 'reader' }
    }
  }
}
```

The second examination reloads stored parameters and reverses enumeration. Comparison includes the complete sorted outcome tables and per-condition output and state digests. The supplemental reporter emits `parenthesisr_*.csv`. `finished_record` marks completion of an evaluation, `replayed` requires a matching second process. `complete` counts individual histories satisfying all five roles. The five case-mask positions from least significant are original, active, proposed, visible and defer. Keep all checkpoints in the private data root.

## Initial seed

On the first circuit the shared and row-specific arms stayed within the uninterrupted tolerance, losing at most three old pairs. The ordinary arm lost up to eleven. After one unfamiliar person complete clear pairs were 1, 50, 89 and 88 for frozen, ordinary, shared and row-specific respectively. After four they were 0, 13, 22 and 9. After eight all four had zero. The row-specific arm still had 255/256 active answers right at eight but had lost all proposals. The shared permission kept 225 active replies and zero proposals. The row-specific arm had a mean gain of .337 on the retrospective proposal row at the eighth interruption. The average does not give the actual cumulative write for a particular history. See [the cumulative check](BREAKOVER.md). The first replay agreed. No adoption. USD 0.

## Six replayed fits

Each cell below is a count out of 128 paired histories on the held clear set, requiring all ten branches right. The slash separates one other person from eight. The fitting seed is independent of the held deck. The histories recur across methods and seeds.

| Reader | Frozen | Rate refit | Shared permission | Four permissions |
| --- | --- | --- | --- | --- |
| Circuit 1 | 1 / 0 | 50 / 0 | 89 / 0 | 88 / 0 |
| Circuit 2 | 0 / 0 | 73 / 0 | 99 / 0 | 66 / 0 |
| Circuit 3 | 0 / 0 | 45 / 0 | 56 / 0 | 52 / 0 |
| GRU 1 | 0 / 0 | 30 / 0 | 75 / 0 | 64 / 0 |
| GRU 2 | 0 / 0 | 61 / 0 | 125 / 121 | 123 / 8 |
| GRU 3 | 0 / 0 | 7 / 0 | 60 / 0 | 63 / 0 |

One other person became more manageable as predicted. All three circuits still lost the complete task after eight. The second GRU is worth keeping. Its shared permission crossed the primary mark at both delays. When the next turn could actually change the name or merely propose a change, the lower of the two original-and-current totals was 86/256, and for the latest suggestion it was 94/256. On at least one of the other two interference types its eight-step total was zero. That exceptional result fails the combined criterion. The expectation of little advantage for separate permissions held. No adoption. These are memory and selection tests with an existing display and supplied contact schedule. Full general language, handwriting and use of a real device remain untested here. All six reversed examination replays matched. Local only.
