# Would the writer return to its opening after a long story?

[Register](LEDGER.md) · [Earlier measurements](ENDPAPER.md) · [Questions and grading](foreleaf_cases.py) · [Execution](foreleaf_run.py) · [Scores](foreleaf_scores.py) · [Checks](test_foreleaf.py)

The [short comparison](FLYLEAF.md) deliberately favoured the first word. A useful writer needs to carry a name through a lot more of its own text. FORELEAF tests the existing choice on the frozen [SCRIPTORIUM](SCRIPTORIUM.md) authors. No extra fitting. No correction appears during this task, so the unmodified opening comparison is transferred.

## What the circuit gets

Start with the entire recurrent state from the original completed CUDA rollout, verified by the ENDPAPER restart. Continue on CPU. Before examining the choice, recreate the 64 signed values and their rate from all the writer's recorded output IDs in order. The first utterance is present for two-request histories. The supplemental trace is reconstructed. The original author did not have this new access decision during drafting. Its rate goes from 1 to a quarter of its preceding value with each completed word. The early trace is effectively fixed after a short prefix. A second recency trace and the other writer's trace are used only by examiner controls.

Each question comes from the same final snapshot. A provisional continuation of up to twelve pieces gives the operating comparison its first word. The old calibrated access weights are taken from the same parent and seed. A positive choice receives the first 288 printable characters at most, including any separate opening line. Fixed newlines become spaces. The [prior display](foldback_run.py) renders a marked surface and the supplied lens transduces the complete viewport. Only 32 words and at most ten spelling pieces per word are represented by the page contact. Usual boundary symbols, grammar, mask, pretraining, fixed crop, glyph calibration, position cues, word release and the previously supervised practice contact remain. The host positions the page for an approved observation in this test. It does not send a letter or choose a word. This is an access study. Physical evidence is separate.

The examiner then tries always seeing the opening, seeing nothing, seeing a blank page, the opposite draw's opening and the end of the same document. Every emitted reply in the original choice has to match one of the two corresponding independent routes exactly. Other access rules are scored by those identical outcomes. Swapping only the 64 stored values between draws is distinct from swapping the page itself. Check CPU replies against the original three GPU questions. Disagreement stays visible.

## What counts

Use two practising layouts and two transfer layouts, twelve prompts and two independent samples per layout, 96 drafts including unsuccessful starts. One shared state can have several very different outcomes. Ask for a name, an object, a job, and a new sentence explicitly led by the chosen name. All are independent branches. Score a complete exact stopped word or a single related stopped sentence. Report the same sentence test excluding a contiguous repeated sequence of words, ignoring case and punctuation. Sentences need at least one of the requested job and item. They need not be good fiction. The ordinary invitation on the short test is a separate measure.

The transfer comparison combines 48 names and 48 sentences per fit. Require at least twelve valid transfer drafts with more than 1,024 story pieces, at least two strict repairs among those, including one new sentence. Strict requires the chosen inspection to be correct, the denied and blank replies wrong and a change to the alternate answer on the other valid, different opening. At least one paired selective repair must also occur. Allow at most one spoiled answer on the 96. Utility counts one per correct reply with a .10 cost per inspection. Require at least two answers over every comparator and at least one correct answer lost on exchanging the trace. A genuine role or object regression is reported even if outside the primary score. Three seeds per condition. The small GRU is the matched scale control. Larger weights differ in both size and practice.

## Reproduce

Following ENDPAPER and FLYLEAF validation, use the private root, one numerical thread and deterministic inference. Repeat across `onceballadlarge`, `barebriefbase`, `bareequalres`, seeds 1–3 and courses `open` and `early`. The second process recalculates all 384 scores and regenerates the two transfer draw-zero sets including all six routes, 576 replies.

```powershell
& $py -I -B test_foreleaf.py
& $py -I -B -u foreleaf_run.py $h onceballadlarge 1 open
& $py -I -B -u foreleaf_run.py $h onceballadlarge 1 open --restart
& $py -I -B foreleaf_scores.py
```

## First 52M open fit

All 288 earlier CPU replies matched the recorded GPU responses exactly. The registered restart matched all 576 repeated deliveries. There were 33 long transfer histories with a valid chosen name. Three strict repairs there, including two sentences absent verbatim under the word test. Two selective repairs across the primary transfer pairs.

Of 96 primary replies the writer got 49 direct, 53 with 37 chosen looks, 45 when required to look, 49 blank, 7 with the other opening and 26 with the final page. Seven repairs, three newly wrong. Supplying only a more recent trace yielded 54 on 33 looks. Rotated 50, probability-only 48, seven inputs 49 and exchanged trace 50. The early weighting lost 1.4 units after costs to the strongest control. I predicted fewer than half the possible gains taken. The model took seven out of ten. The full gate failed.

* Direct name replies 31/48. Chosen 31, with three repairs and three losses on 24 looks. One strict repair on a long draft changed an extra final letter. A blank preserved the error and the twin page produced the other character.
* Continuations 18→22/48 on 13 inspections, four gains and no losses. Only two passed both controls. The object in each of those two sentences differed from the one originally requested. The supplied job alone was enough for the stated measure.
* The requested item fell from 11 to zero of 48. There were 47 looks. A retrospective count found the writer's own chosen name instead on 35 replies including eight of the eleven new errors. The job stayed at zero. Recovering a previously written detail does not identify which detail the question calls for.

The 48 prompts are paired draws on 24 requests. These data cannot establish reliable self-monitoring, memory throughout a story, or competent writing. No hand moved in this experiment.

## Read the full sample locally

[Independent lexical audit and private reading sheet](foreleaf_read.py) verifies the evaluation, all source and response hashes, the 48 transfer cases, and all four questions with their controls. The private copy places strict repairs first. Word counts for individual terms ignore case and strip possessive endings. A response with the right name can still be an inconsistent continuation.

```powershell
& $py -I -B foreleaf_read.py $h onceballadlarge 1 open
& $py -I -B foreleaf_read.py $h onceballadlarge 1 open --verify
```

## First small controls on the open course

After restart, the small circuit gave 10/48 names, one continuation, and no correct job or object replies. It recovered no answer. The small GRU gave two names including one strict repair, no continuation, job or object. The large writer's three strict repairs and both of these controls missed the full gate. Only three small circuit drafts and two small GRU drafts reached the length test. A difference at the end could reflect what happened in producing the story itself.
