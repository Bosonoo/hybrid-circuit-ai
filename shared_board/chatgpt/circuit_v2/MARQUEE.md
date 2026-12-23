# What should I do with the words I see?

Earlier language exams sampled stories for up to 192 pieces and took greedy answers up to 12 pieces for short questions. The author received no explicit task code. The examiner still made a decoding choice that a companion would have to make on its own.

## The bridge

For the first time on this course, use exactly the same intake and greedy output policy for every message in a mixed batch. Give every example 192 steps to emit its own response and stop. The policy must decide whether to keep telling a story, give one word or stay quiet. The writer is [CUEBOOK](CUEBOOK.md) with the learned spelling switch and no later verb revision. This keeps the test independent of the ongoing story results. All weights are frozen.

* [Input and state](marquee_cell.py). A supplied four-row owner window presents only RGB and frame age. A single set of optical contacts encodes its glyphs. The tokenizer and the word-contact paths use only the resulting symbols in the visual arms. There is no lookup on a test row. Clause boundaries, recency, speaker delimiters, fixed character grid and BPE segmentation are supplied. An overlong intake is rejected. All emitted tokens step the writer. There is no language teacher at test time.
* [Simulator and controls](marquee_run.py). Six earlier worlds 0, 6, 7, 10, 14, 17 each have four versions, a story, three short questions and two forms. Add six old tests each for memory, correction, dialogue and silence. Total 216 distinct messages. The same cases recur across fits. Seed 1 and 3 use unfamiliar face 2, seed 2 uses face 5. Change irrelevant pixels, hidden labels and presentation order. Reject stale, cropped, unmarked, missing-row and horizontally shifted views. Recompute proposals, end states and complete responses from the recovered template in a second process.
* Three arms. Use the earlier visual contacts alone, [paired calibration](FOLDOUTR.md) on two aligned renderings of the same random keyboard, and a privileged clean text reference. Geometry, labelled original contact examples and a calibration opportunity are supplied. The added 49,400 bytes are acquired from the views, shared across tasks, saved and restored. All three arms use the same writer in separate comparisons. The calibrated inputs, state and outputs must exactly reproduce the clean-text ones. Correct transmission on its own cannot show comprehension.

This is still a controlled incoming-message and generation test. It resets independent requests, gives an external indication of frame age, and uses a marked surface. It has no screen output, free drawing, mouse trial, system input or Windows claim. No other language network interprets what it sees.

## Frozen outcome rule

Per fit require 216 correctly received messages, no acceptance of malformed or stale frames and no new old-answer failure. All six old silence requests must emit stop only. Require 36 more correct short responses out of 144 than without calibration. For each wording, require at least 65 of 72 short replies with the exact pieces and stop, three of the six groups with all 12 questions right, 20 of 24 structured stories and 12 with all three facts and structure. Report full groups including their four stories too. Score alternative wording and additional text as wrong on exact questions. The story test also measures the stronger action and material checks separately. Keep the decision open until all three seeds for a family. See the [registration](LEDGER.md).

## First checks

All three preflights gave 216 distinct clean and paired requests, with 1,080 invalid or stale presentations withheld per seed. The first small author produced the same outputs for identical clean and visually calibrated codes on a sample of 12. This is an interface result only.

## Reproduce

Use [the earlier parent fits](CUEBOOK.md), the marked display and the private data environment in [the command guide](COMMANDS.md). For each actor and seed use a fresh process per phase. Set `$a` to `barebriefbase`, `bareequalres` or `onceballadlarge` and `$i` to one of 1, 2, 3. The final command checks the tables after they are available.

```powershell
foreach ($phase in "check","exam","replay") {
    & $py -I -B -u marquee_run.py $h $a $i $phase
    if ($LASTEXITCODE) {throw $phase}
}
& $py -I -B marquee_scores.py
& $py -I -B test_marquee_public.py --public
```

## First small circuit

[Read and write](metrics/marquee_panels_01.csv) on the first seed. The matching calibration restored all 216 request encodings. The author then gave the same numerical answers as from clean text. It answered 72/72 common questions and 63/72 changed ones. Without calibration the combined count was 0/144. Only 1 and 4 stories of 24 included structure and all three facts, and none of those passed the additional compatible verb check. The earlier tasks scored 17/24 with one reply during six requests for silence. The failure during silence rules out safe use. This measures the answer inside the writer. Sending a message using only mouse actions is a separate [test](LINOTYPE.md).

## Second small circuit

The calibrated reader again delivered all 216 requests and gave exactly the direct input results. The uncalibrated reader delivered none. The paired author gave 72/72 familiar short answers and 59/72 on changed instructions. Only one story in 24 per wording met the action test. The integrated criterion failed in both cases.

## First 52M circuit

All 216 marked screens again reached the paired reader, with 72/72 and 61/72 correct short answers on familiar and changed words. It retained 16 of 24 earlier answers. Only one story in 24 per wording was compatible under the action check. This is the late reading path, before the additional event currents. No integrated pass.
