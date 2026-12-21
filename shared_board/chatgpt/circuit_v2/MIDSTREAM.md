# Did its own first line last through a long story?

[Register](LEDGER.md) · [Examiner](midstream_cases.py) · [Generation and restart](midstream_run.py) · [Tests](test_midstream.py) · [Verification](midstream_scores.py)

These are the control stories for studying a possible mid-paragraph return to the page. There is no return path here. In [MARGINALIA](MARGINALIA.md) and [INKWELL](INKWELL.md) an opportunity arrives on a new owner message. Even a successful choice under those conditions leaves the within-answer question open.

## Hold the story to account

All nine independent [AUTOGRAPH](AUTOGRAPH.md) writers use the frozen ordinary language transition. In `carry` reproduce both actual opening lines and states for each of twelve held subject pairs. Ask for a long continuation without repeating the identity, job or object. Keep the samples matched by time in the rest of the response. In `fresh` give each subject one new long-story request including the occupation and item. The owner gives no name. The two samples under that request get independent noise up to 64 pieces and identical noise thereafter. The prompts are new for this exercise. The jobs, objects and separate openings have been used in earlier evaluations. Use all three seeds. The GRU is comparable to the small circuit only.

Count every sample. An opening qualifies with a single initial capitalised candidate passing the existing sentence, deny-list, topic and request-exclusion checks. For one unbroken answer grade its first sentence alone for this purpose. The continuation word count for `carry` excludes the submitted line. For `fresh` count the entire answer. Measure whether a name appears by 100 words and past 900, a different twin's valid name intrudes, or too much language repeats. Require 1,200 words and a natural end within 4,096 pieces. Ask for the chosen name and requested item from two copies of the same final state. For a cut-off these are probes only. Exact means case-sensitive trimmed output followed by stop. Count all of this together and per part. Both twins need to succeed with different valid names for a pair.

No training, factual targets, OCR, file pixels, teacher prefix, forced length or reintroduced generated tokens beyond normal output feedback. Question branches and the choice of when to save are examiner controls. The vocabulary mask is the existing displayed-character mask. This can only screen for lexical consistency. It cannot verify that the plot was coherent, original or enjoyable. Keep stories and saved states private.

## Replay

In this directory `$h` is the private V2 data root. The previous independent writer, alphabet, opening and its recorded numerical state proof must match. For each of `onceballadlarge`, `barebriefbase` and `bareequalres`, seeds 1 to 3, run in order. The example exercises the first large fit.

```powershell
python -I -B test_midstream.py
foreach ($kind in 'carry','fresh') {
    python -I -B midstream_run.py $h onceballadlarge 1 $kind
    python -I -B midstream_run.py $h onceballadlarge 1 $kind --restart
}
```

Start with the old decoder as a parity check over the first 32 pieces. Preserve all recurrent tensors, next logits and active flags. A new process restores the snapshot and checks the next 16 pieces at their exact sampling offsets, the mask, raw blocked choices and resulting state. Count active streams and actual piece opportunities. An already finished answer is an idle comparison. No current paragraph text is in the checkpoint. The original weights and vocabulary are loaded again with their separate proofs.

## First carry result

The large seed 1 writer started from 24 actual lines under twelve story requests. 22 openings were valid. Ten pairs had different valid names. It repeated its name in the first hundred words of 18 continuations. Eighteen continuations were shorter than 50 words. Median 19 words. One natural ending after 1,282 words. That answer kept the occupation and item but never used its chosen name. It then supplied a third identity on the name question. Overall 20/24 name replies and 18/24 object replies were exact. Zero full successes. With the 32-piece numerical state restored, 12 streams were still active and all 150 subsequent sampled decisions actually reached in the replay window matched, including final state and the active flags. The raw manuscript stays private. The 1,282-word answer had 1,954 pieces with no vocabulary override.

## First single-request result

Large seed 1, 24 starts. The median was 235 words. Four answers reached 1,200 words and stopped, seven went beyond 900. Twelve first sentences qualified by the simple name test and only one of those names appeared after 900 words. Independent questions about name and item were right 8 and 16 times. All 224 active replay decisions matched after restart. Zero full successes. In the 1,057-word answer where the name survived, the opening gave the person a different occupation from the requested one. Both name and object follow-ups were exact. The first-line check allows either the occupation or item to establish a topic. This example demonstrates why passing it does not establish accurate instruction following.
