# Can the circuit read a name on its own page and leave a later correction alone?

[FOLDBACK](FOLDBACK.md) showed the first large writer its own opening. [CURTAIN](CURTAIN.md) showed that slowing down while taking it in could preserve a correction. Neither had demonstrated transfer from one opening to another on the first writer. Here the writer receives a separate electrical record of the letters that reached the same transition. The display is offered by the examiner. The choice of **when** to open it is a different study, [PARCHMENTDESK](PARCHMENTDESK.md).

[Registration](LEDGER.md) · [Lesson design and hashes](inset_cases.py) · [Fitting](inset_fit.py) · [Transition](inset_body.py) · [Electrical read](inset_cell.py) · [Examination](inset_exam.py) · [Grades](inset_measure.py) · [Recount](inset_scores.py)

## One limited source

* A 288-character view can charge the first 32 alphabetic words. Each entry contains 32 learned bounded local key values and ten 16-current signed codes with an end signal if it fits. The letter codes are reversible within capacity. On top of 6,144 values there are 163 response, release and timing values. This is deliberately structured memory with finite spelling capacity.
* For each word use the first 32 normalised contacts from its first and last piece in the frozen writer's embedding. Add eight fixed signals including position, capitals, length and punctuation. One projection is shared between the displayed page and the question. A key sees up to two neighbours each way. A question uses its first word, the average and the peak. It competes for the rows through squared softplus conductances and a fixed neutral current of 0.25.
* The returned spelling mixes with ordinary output over the device vocabulary. The source gate decides how strongly to use it. The release gate permits control to return to the main writer, as opposed to ending the answer there. The label for using the source, the desired spelling including stop, and whether to keep going are available during training. There is no training label for a word position. There is an explicit input-source boundary. The ordinary writer takes its own answers back in. The comparison holds the old state just for the file or runs at full rate as in FOLDBACK.
* This adds 15,956 coefficients to the frozen update-4,096 [LONGVIEW](LONGVIEW.md) Fade endpoint, giving 52,266,612 on the first large writer. Test the two smaller parents separately. The GRU is close to the small circuit in size only. The controls share the same deliberate boundaries, punctuation, calibrated word-piece port and spelling code. An examiner's paper and a question are supplied, never a correct name, role label, comparison list or external transcript. The model does not type into a window here.

## What was frozen

The [first material hash](metrics/inset_settings_01.csv) includes 4,096 synthetic histories, 384 with a blank display, and the same question on each of two distinct lessons. Sixteen practice forms, eight new forms, four new prompts per request kind and disjoint invented names. The reassigned arm exchanges each pair of practice pages while retaining the target and prompt. Run both arms, seeds 1–3, on each body. Only the new weights change. Compare with the previous no-page and ordinary-page answers.

AdamW uses 0.003, 0.9 and 0.98 for the two moment factors, decay 0.002, gradient norm cap 1. Run twelve complete passes, 768 updates of 64. The spelling term is four times mean signed-code error squared with length normalisation, plus source and release cross entropies. Check gradients, save update 100 and restore to replay 101–110 including optimiser state, losses and chosen rows. Measure exact equality on the example with no paper, before and after each fit. This local parity check covers one question on a repeated batch. It does not replace the full old-skill suite.

## Three scores

1. With **calibrated letters** retain a 64-pair group only when both pages give the full name, first word and correct word-and-release for the next sentence. In addition require the source silent on a blank view and on unrelated or changed requests. The electrode test requires exact pieces through stop, correct release, positive source use and more than half strength through the required pieces, falling below half on the released stop. Require 48 groups, 16 over reassigned and no more than two unwanted uses. The [error table](metrics/inset_failure_01.csv) is a later breakdown. Count spelling first, then release, no use, weak or premature return. Its order is for accounting. It is not a causal decomposition.
2. With **the trained optics** use the same 12 original writer drafts and the exchanged openings. Recheck measured inputs and ordinary state against FOLDBACK. Ask the two paper questions and two owner questions after a real change and after a discussion. The second owner answer consumes the actual first one. The main test holds the old currents during inspection. Across both histories require at least three first-word pairs, two printed-name pairs, two with the correct requested and printed names together, three net own-page name gains over direct, two extra transfers over reassignment and zero newly lost owner answers. Net includes every draft, including ones where the author failed to print the name. Paired name transfers require both names printed correctly in their respective opening views. Fewer than two eligible pairs is insufficient. A pair must work in both directions for both underlying stories.
3. On **the next sentence**, after discussion, ask specifically to start with the character's name. Use 64 freely generated pieces at most. Require a single complete sentence, at least four words, the right start, no counterpart's name and a job, object or occupation cue. Track repeated runs of four words. Three transferred pairs, two net over reassignment, no pairs completed on blank. This scores a modest form requirement. Inspect plot, sense and freshness separately. There is no human quality score.

## Local replay

Use the home and single-thread CPU setup in [FOLDBACK](FOLDBACK.md). Keep the released calibration, parent and local receipts. Run the last command in a new local evaluation copy when building aggregate tables. The complete index is built by the publication commands.

```powershell
$a = 'onceballadlarge'
$i = 1
& $py -B -m unittest -v test_inset test_inset_exam
& $py -I -B -u inset_fit.py $h $a $i
& $py -I -B -u inset_exam.py $h $a $i
& $py -I -B -u inset_scores.py
```

Other body values are `barebriefbase` and `bareequalres`. Use matching seeds 1 through 3. The examination needs `v2foldbackfade` followed by the parent and seed, including its restart. Outputs in the private home use `v2inset` followed by the same parent and seed. Weights, printed text and generated examples stay private.

## First large writer, seed 1

Both [fits](metrics/inset_fits_01.csv) completed replay and [parity](metrics/inset_parity_01.csv). On the [calibrated pairs](metrics/inset_screen_01.csv), the real arm got all 64 opening words, 17 names, 37 word starts with release, 64 blank and 64 unrelated controls. Only **10 of 64** passed everything, against zero reassigned. My forecast of at least 45 for names was too high. Both exact full spellings existed in 40 pairs. The other 23 were all on two prompts. On one, 29 of 32 individual spelling codes were accurate but none had the required strength through the answer. On another, the circuit selected the continuation mode for all 32 individual names. The diagnosis depends on the stated strength test. The writer's final answer must be measured separately.

## First transfer onto the actual simulated display

The [optical questions](metrics/inset_verdict_01.csv) show something different from a universal failure to read. After correction and after discussion the 52M writer got every first word for both versions of all six pairs. Reassigned practice followed none. That beat the prediction of at least two. On the four name-eligible pairs it followed both people in **zero** and therefore missed the main gate. On nine original pages with an unambiguous name it returned four correctly, and four of nine on the other view after discussion. Partial success is compatible with following no complete pair.

Holding the legacy state during inspection left all previously correct owner answers intact. Full ordinary propagation lost four object answers and one requested name on the original view. Both predictions on losses held. The two components deserve separate credit. Insulation is a supplied intervention.

On [the requested next sentence](metrics/inset_continuations_01.csv), after discussion the trained writer began with the intended name in 5/12 on the original, 5/12 on exchange, and 2/12 on blank. Four, two and one respectively also met the short form and topic criteria. The paired control gave zero, zero and one for that combination. **Zero complete transferred pairs** matched my prediction and failed the test. Eight ordinary responses on the original view met the length, sentence and termination checks. The twelve originals together contained 156 words. Only two of the source stories were at least 1,200 words long. This is a forced look at an opening. No long continuation claim.
