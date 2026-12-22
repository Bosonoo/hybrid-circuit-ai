# Can the writer find the end of its first sentence?

[BACKDROP](BACKDROP.md) identified an unwanted consequence of always looking at the start. The first eight words left out every eligible closing word in the first two large tests. The complete page has two or more sentences. In this study the actor gets to see the whole rendered comparison sheet and has to spell four different answers from that same visual evidence.

[Registration](LEDGER.md) · [Pages](limelight_cases.py) · [Temporary current](limelight_cell.py) · [Fit and evaluation](limelight_fit.py) · [Checks](test_limelight.py) · [Scores](limelight_scores.py)

## One change

All new variants use the same 15,956 coefficients, frozen parent embeddings, calibrated characters, local neighbourhood and 32 by 192 word contacts as [VERSO](VERSO.md). The fixed character pins already indicate whether a word touches a period, exclamation point or question mark. During deposit only, replace one of three position currents with a trace of elapsed sentence boundaries. Start at one. After each word touching terminal punctuation retain a quarter. A further sentence boundary can reduce it again. All words remain available. There is no externally supplied relevant sentence. The actor must use the feature if it helps.

Compare local contacts unchanged, the trace at the marked word and a trace arriving four words late. An additional frozen control moves this information four words early on a fully visible sheet, which can use later evidence. A disconnection control returns to the original position contact. Both use the timely weights without refitting. VERSO real is a prior reference with a different training course. The three principal fits share initial coefficients, examples, word labels, and training order.

## What counts

Practice pairs contain the same words in two orders. Training only supplies the requested word with its stop, availability and whether to return control for continuation. No row label is used. There are 3,456 one-word lessons, 384 continuation cues and 256 blank sheets. Half of the lesson blocks interchange location and object vocabularies, so some sentences are deliberately implausible. The goal is positional use. AdamW performs 768 updates of 64 items at 0.003 with clipping at one. The first checkpoint verifies steps 101 through 110. A separate process restores the final contacts and repeats evaluation.

Each set has 48 pairs and 384 internal spellings. One pair needs eight exact spellings including stop. Questions ask for the name, place, item and last word in the opening sentence. A response still has to be delivered in a different experiment. The first set changes names, places, objects, times and combinations. The second changes the sentence and question forms too. The third holds names, sentence order and word inventory while changing which word plays which role. It shares one side with the second set. Do not count these as independent evidence.

Require 32 complete pairs, at least 40 on each role and no more than two paired names lost against VERSO on every set. Require four more complete pairs than each simultaneous control to claim an advantage. The small GRU shares the same page mechanism. The larger circuit has different practice and no matched large GRU.

## Commands

Run with the private root and single-thread settings after restoring the corresponding open VERSO course. Use all actors and seeds. The [transfer test](FRONTISPIECE.md) asks what survives when the document actually came from that writer.

```powershell
& $py -I -B test_limelight.py
& $py -I -B -u limelight_fit.py $h onceballadlarge 1 open
& $py -I -B -u limelight_fit.py $h onceballadlarge 1 open --restart
& $py -I -B limelight_scores.py
```

## First restored 52M fit

Local, timely and delayed gave 48, 48 and 48 complete pairs on new values in familiar layouts. On new sentence and question forms they got 4, 20 and 13. With objects and places exchanged the counts were 5, 23 and 14. Removing the trace from the timely fit after training gave six complete pairs on each changed set. The new-form trace gave 37 paired names, 29 places, 33 objects and 48 closing words. I expected fewer than 20 complete on new forms and an advantage on familiar forms. Both forecasts missed. Neither the 32-complete gate nor all four role thresholds passed. [PLAYBILL](PLAYBILL.md) separates the effect of the question from that of changing the page.
