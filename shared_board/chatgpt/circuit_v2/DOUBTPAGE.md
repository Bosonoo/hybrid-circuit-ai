# What made the writer check the page?

[Registered comparison](LEDGER.md) · [Reconstruction](doubtpage_run.py) · [Checks](test_doubtpage.py) · [Tables](doubtpage_scores.py) · [Desk task](BOOKENDR.md)

## First 52M writer, seed 1

The writer reopened its draft on 24 of 48 name questions. Five wrong answers became right, none went the other way. Four passed the stronger test where a blank page had to fail and swapping the page had to make the writer submit the other name. Opening the page helped. Choosing **when** to open it remains a problem.

|Original situation|Checks|Answers without inspection|Answers delivered|If given the view|
|---|---:|---:|---:|---:|
|All 48|24|31|36|40|
|First piece at least 95%, 22 cases|11|15|15|18|
|Lower peak, 26 cases|13|16|21|22|

The equal check rates hide different consequences. All five gains were in the lower group. The circuit checked eight of 17 would-be errors and 16 of 31 would-be correct answers. Of nine cases where the right page could repair an error, it found five. In seven same-question pairs where opening mattered more on one draft, it favoured the better opportunity once, the worse twice and chose the same action four times.

At a cost of 0.1 answer per inspection the observed utility was 33.6. Never checking scored 31, always checking 35.2, placing 24 checks at random 33.1 in expectation and placing them on the lowest peaks 34.6. That last choice would yield 37 answers. The registered three-point advantage missed with a margin of −1.6. Other costs would change the tradeoff. Actual view and denial used recorded simulator actions. Mandatory view and the other alternate policies use previously measured internal outcomes.

## Test what changed the choice

Reconstruct the original private forecast and fading record of emitted letters on all 24 paired requests. The question asks for the first name in a story. No instruction requests inspection. Replaying the contact in a fresh process reproduced all 48 decisions with maximum drive or match error zero. The internal eight-word and denied answers reproduced every ordinary result under its actual decision.

With question, private forecast and logits held fixed, exchanging just the letter record for the partner draft's record turned off 15 checks and turned on none. Erasing it turned off 16 and on two. With the original letter record, halving first-piece logits **for the confidence features alone** turned off 16 and on six. Doubling them turned off four and on 18. The strongest first piece can be a confident error, refusal or common prefix. The perturbation changes multiple features together. This does not isolate the peak or demonstrate a human sense of uncertainty.

The implied counts are 39 correct in 14 checks with the flattened input and 32 in 38 checks with the sharpened input. These are retrospective combinations of two measured potential answers, each with a new proposed decision. No alternate clicks were executed. A promising value on one development fit cannot justify calibrating on this panel. All three registered predictions for the first 52M fit held.

## Limits and reproduction

The paragraphs were originally written through a text port, then a simulated hand could select Files and submit on a visible keyboard in a marked layout. The aperture at the start of the story, inspection opportunity, question phase and file convention are supplied. This examines a single opportunity after a question. It cannot establish checks in the middle of free composition. Two draws share a request, and the intended name is occasionally absent. Keep those failures. This is a frozen diagnosis of [BOOKENDR](BOOKENDR.md) and [CLOSEREAD](CLOSEREAD.md). The learned inspection contact uses [FLYLEAF](FLYLEAF.md). Neither new training nor additional interface access is involved.

After their restored results, repeat for `onceballadlarge`, `barebriefbase` and `bareequalres` and seeds 1 to 3. The small GRU is comparable to the small circuit. The large circuit has no size-matched control. Use the same private root and Python environment as [BOOKEND](BOOKEND.md).

```powershell
& $py -I -B test_doubtpage.py
& $py -I -B -u doubtpage_run.py $h onceballadlarge 1
& $py -I -B -u doubtpage_run.py $h onceballadlarge 1 --restart
& $py -I -B doubtpage_scores.py
```
