# Can the reader help the hand continue a story?

[Register](LEDGER.md) · [Predecessor](JOINLINER.md) · [Language comparison](STORYGLASS.md) · [Questions and scores](deskglass_cases.py) · [Actor](deskglass_cell.py) · [Private replay](deskglass_run.py) · [Tests](test_deskglass.py) · [Tables](deskglass_scores.py)

One history starts with a request to invent a name and write about a job and an object. The model wrote through the marked keyboard, then dealt with an interruption. Restore the earlier GLANCEBACK state, manuscript and actual cursor after that aside. Each branch presents only a raster request, with the same jitter and layout among its controls. A reported yes requires its own press and release, visible key echoes and submission. The first field is occupied. Each tap appends to the previous contents and the examiner replays the entire action tape from the start. The hand's pointer cannot be moved onto the right control by the examiner.

## One change, split into two contacts

Reuse the full JOINLINER policy. It learned whether to type a space at an occupied boundary. In a separate STORYGLASS test, a writer could sometimes improve a sentence by inspecting the opening. Here both capabilities are in the editor. There is one writer, one transient spelling contribution and one editor state. It receives neither the file nor the competing name as input.

On the actor's own predicted writing route with an existing receipt, cross the earlier forecast and earlier page reading with the new STORYGLASS forecast and NEARLINE local projection. This involves separate practice and reusing frozen contacts. No end-to-end integration training or name selection at test. The earlier controller chooses among Write, Chat, idle and checking Files. A private greedy preview runs up to twelve pieces, using that same writer. The forecast uses seven measurements, agreement of the preview with the early trace of the actor's own echoed words, and interactions. Fit used 192 practice outcomes including changed gains after access. Its 16 coefficients have no view of the file. Keep the existing recent-owner and correction inhibitions, actual hand, two visible page tabs and trained turn preference. If it chooses to look, the hand has to get there.

For a visible writing inspection, apply one stateless local projection (1,936 coefficients) to the 16 leading visible word currents and a 32-coefficient contact trained separately to favour opening names. Mix the attended spelling into the same writer at gain 10, retaining the ordinary prediction after the internal word stop. The underlying spelling alphabet and auxiliary reader are those of this actor. Preserve the earlier request half of its persistent bank and update the page half through the ordinary write. Neither the signal nor the hand is told what an answer means. The vocabulary, sign coding, word boundaries, visible glyph calibration, opening trace, view size, display format and feedback convention remain substantial design assumptions. This is a simulated marked interface.

## What could count

Two requested worlds times two drafts times two starting views times two unprompted-for-name formulations gives sixteen primary opportunities. The primary wordings were held out of forecast fitting. The older formulations were in forecast practice. Reuse of earlier histories and the two views of each file limits independence. The initial assessments and dropped starts are kept. One seed alone cannot qualify. Role, permission and long-plot coherence are still separate tests.

* Main conditions compare the earlier two contacts (`prior`), only the timing change (`timing`), only the new spelling projection (`lens`) and both (`own`). Additional comparisons compel or prevent inspection, permute benefits during practice, blank the visible document or show the paired draft. Even a forced look may choose the wrong view. Changing the displayed evidence leaves the pre-inspection decisions and the actual buffer intact.
* A counted continuation preserves the document, begins at a valid boundary, delivers a fresh sentence by the inherited mechanical novelty test and includes its chosen name. A strict repair needs a legible voluntary inspection, its name alone, no such hit after denial or blanking, and the rival name alone after switching the display. Both histories need valid different names. A response may be perfectly reasonable without naming someone. This test measures name reuse specifically.
* The extra questions cover two older formulations, an explicit request for the name in a new sentence, silence and two facts from the original brief. Correct replies about the job and object require the literal requested word alone after stripping and case folding. Stop, loss of earlier correct answers, proposals, presses, message routing, page turns and delivery are scored separately. Thresholds and predictions are in the ledger. No Windows input, language teacher at execution, external text search or new paid resource.

## Replay

Use the project environment and one thread after completing the matching PAGEFLIPR and open STORYGLASS receipts. Repeat available parents in order, large writer, smaller circuit and small GRU, for each seed. Private weights, files and action tapes remain outside Git.

```powershell
& $py -I -B test_deskglass.py $h onceballadlarge 1
foreach ($stage in 'pilot','all','restart') {
    & $py -I -B -u deskglass_run.py $h onceballadlarge 1 $stage
    if ($LASTEXITCODE) { throw 'deskglass' }
}
& $py -I -B -u deskglass_scores.py
```

Pilot uses the first draft, world and starting view. All branches are independently exposed and replayed in reverse site order in a second process. Only `finished_record` rows summarize a whole test. `replayed` also requires a verified second process. Public evidence contains counts, numerical diagnostics and hashes.

## Snapshot 64 during the first run

Of 210 available records for the first 52M writer there are seven matched own, blocked and forced branches for each primary phrase. On the first phrase it selected Chat on all seven. On the second, it directed the answer to the document on all seven, where it looked voluntarily zero times and delivered zero counted named continuations. Forcing the look gave five counted additions on the same seven histories. Even that control cannot repair the first phrase. Keep all failures. The full eight per wording and replay are still required. See [the one proposed change](DESKGLASSR.md).
