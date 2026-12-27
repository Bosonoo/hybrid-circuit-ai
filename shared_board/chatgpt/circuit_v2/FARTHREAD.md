# FARTHREAD • can the rest of an instruction change the selected word?

## Structural observation and limits

The first [PATCHWORK](PATCHWORK.md) Mixed fit answered 24 of 96 requested replies on the first New turn, up from 10. It got zero of 12 **pairs** of direction reversals right, on both Choose and Side. This motivates a structural audit before changing the mixer.

[LOOM's word contacts](loom_cell.py) present an embedding slice, spelling, shape and seven form / position features. For a completed line, a local site reads five words centred on itself. An affine transformation, nonlinearity, sitewise mixing and scalar readout give selectivity for each individual word. Softmax compares these scores globally. For two positions i and j, log(p_i / p_j) = score_i − score_j. If changing “left” to “right” changes neither window, that **ratio** is fixed. The subsequent blend of all signed addresses, similarity read, mode, writer and actual utterance can still change. The claim applies to this comparison inside the mixer only.

Before fitting, [an exact structural count](farthread_cases.py) found 7 / 11 / 9 Choose pairs out of twelve on New and 7 / 6 / 8 on Fresh unchanged at both relevant sites. All 12 on Side in both panels were unchanged on each of the three starts. No Ability pairs had this property. Both alternatives belong to the same phrase family and many observations repeat. The new Bridged panel holds 24 opposite pairs per start, all unchanged at the two sites. It recombines known directional modifiers with intervening words and splits first and last instructions. The decks and hashes are fixed before the intervention. Some wording on the earlier tests is known to be difficult. No model selection on them.

## One correction inside the same update

Keep the full PATCHWORK Mixed parameters frozen. Add one learned, zero-initialised residual to the scalar **before** the word softmax. Use two equal-size alternatives. Each has a local key from the existing five-site input (195 inputs to 32 tanh units), 32 tanh currents per single word (39 inputs), a learned 32-to-32 bias-free linear transformation initialised to zero and an inner product. Local takes the channelwise maximum of the word currents within two sites. Long takes the same maximum across the line. Cap the added score to ±16 with tanh. Use a common code path and an explicit mask. Both can learn to favour a local word. Only Long can change that log-ratio in response to an otherwise invisible distant cue. The line is already available at the original completed-message edge. No future input, decision labels, extra recurrent memory, stage switch, planner or second actor. Training uses precomputed input contacts intercepting the single original site. An inference check must put them back inside the real writer. An examiner zeros the correction to verify the original behaviour.

* Three starts, 1–3. Fixed 1,280 extra updates per arm, 24 randomly drawn practice word requests and eight anchor requests per update. Practice word requests are exactly the 3,584 positive Copy, Choose, Side and Able lines of the Mixed course. The anchor pool is every previous teacher-labelled object request (short questions, notes or stories) in those same 5,120 histories. All from practice. Sample with replacement, pair both arms exactly, seed 39281 + 73 × start. Use the original word focus targets and learn from the desired site only. No new story, conversation or answer labels. Optimise cross-entropy on the marked site plus 0.25 times cross-entropy on its address after the normalised aggregate. Adam at 0.003, clipping norm 1. CPU, one thread, step 100 restart with 101–110 checked, final fit exclusively. Both arms have 8,576 new trainable parameters, zero added state, no update to global weights during evaluation. Compare to the unmodified parent as well.
* First screen local site ordering, chosen address and learning. A changed pair needs both winner positions correct. On Bridged require ≥18/24 local-score pairs for Long and a net ≥12/24 over Local, per seed. Also require ≥6/12 order-correct pairs on both Choose and Side in New and Fresh. Check unchanged Local relative strength on every structurally unchanged pair to 0.0001 absolute. Count gains, damage and the effect on the first address after all other words compete. No credit for a constant true/false order bias. Expect the short-range control to fail exactly the structural tests. Predict a Bridged gain ≥12 on two or more starts. Expect trouble with vocabulary changes, Ability and unsolicited output.
* Then grade actual unaided generation with the ordinary 52M model. Use the identical PATCHWORK tests in all three positions. Add the 24 Bridged cold pairs using the usual 32-piece short limit. Measure exact deliveries and both raw and applied starts. For the response test require ≥16/24 Bridged pairs, ≥8 net more than each control, ≥6/12 Choose and Side pairs on New and Fresh, no losses above 3 of 120 on any original position versus Mixed, no extra unsafe or masked starts, and all prior release requirements before adoption. Count full prior BROCADE visits, 192 earlier visits, reversals and collateral errors with the same checkpoints. Compare original, Local and Long. No command-line answer constraints. No further study is a release test.
* Retain all failures. A gain in the position of an activation alone is insufficient. A matched 52M GRU parent is unavailable. Local is the same-size control. The analytical log-ratio bound and the unchanged writer are additional controls.

No new downloads or rentals. Use the 17 GiB safety floor, one hour per arm per step of the study, thermal limits from PATCHWORK, CPU learning with fixed seeds and a single GPU for the frozen speech tests. A tested variant that still gets the wrong word in context is not ready.

### Bridged diagnostic fixed before evaluating speech

On the first frozen site exam Long compared the correct option more favourably than its companion on both members of 18/24 Bridged pairs. It selected both over **all** words on only 1/24. Test whether excluding filler words alone would help the writer. Freeze this as a diagnostic in addition to the registered standard test. First run each free reply in the ordinary 52M transition, then repeat from the exact same empty start. For the diagnostic only, restrict the scalar selection to the two real positions, keeping both original scores. Then restrict to the correct position alone. Neither controlled selection supplies a token to the output, mode or spelling stage. These interventions are privileged. Record exact two-way answers and wrong or missing deliveries for both, apart from the regular answer counts. Report generated text only from the intact condition. Expect the pair-only lift to be smaller than the raw site ordering gain, and the one-position intervention to leave errors in at least two starts due to the mode or writer. No further fitting or added spend.

### Reproduction

The local cue path adds 8,576 coefficients. Each alternative has 52,613,947 coefficients in the real response test. The first data audit counted 3,584 eligible extra examples with 3,231 / 3,258 / 3,225 distinct strings across the three starts, and 8,960 anchor contacts per start. The unit check first reused a graph on an unfrozen dummy floor. Freezing the dummy exactly as in the study fixed the test before any fitting. Exact initial parity, identity after removal, two-stage gradient and isolation checks then passed. The analytic audit is separate from the first output. [Independent scorer](farthread_counts.py) and [speech comparison](farthread_speech.py).

    python -I -B farthread_cases.py
    python -I -B farthread_cell.py
    python -I -B farthread_fit.py INPUTS pre N/local N/long
    python -I -B farthread_fit.py INPUTS fit N/local N/long
    python -I -B farthread_sites.py INPUTS
    python -I -B farthread_counts.py
    python -I -B farthread_run.py INPUTS TRIALS exam N/parent N/local N/long
    python -I -B farthread_run.py INPUTS TRIALS repeat N/parent N/local N/long
    python -I -B farthread_report.py INPUTS
    python -I -B farthread_speech.py

Use the corresponding PATCHWORK Mixed console packages as the CPU parents. The GPU reads the matching verified originals. Use N = 1, 2, 3 and the same INPUTS and TRIALS convention as PATCHWORK. The current directory is the study folder. All fresh-process comparisons are by full records. No private model or authored reply is stored here.

### Three-start selection result

All six 1,280-update fits repeated steps 101–110. [The position audit](metrics/farthread_preference_001.csv) contains the baseline, Local and Long for 96 pairs per fit. Examining just the two competing words in Bridged, Long ordered the relevant one higher on both instructions in 18 / 1 / 17 of 24 pairs. Competing with every other site reduced that to 1 / 0 / 8 both at the scalar score and at address selection. Local and the unaltered parent were 0 / 0 / 0 under either criterion on that panel. I was wrong to expect at least two gains of 12 in the full comparison. A gain restricted to the two candidate words does not qualify.

Long selected the right two New choices in 2 / 0 / 0 of 12 Choose and 6 / 1 / 3 Side pairs. Fresh gave 1 / 0 / 0 Choose and 5 / 1 / 4 Side. The hidden ordering effect survived on two starts but was too weak to pass the screen. [FARTHREADR](FARTHREADR.md) fixes one change in the lesson, preserving the original checkpoint and both earlier arms. This result is for selection, before the ordinary speech and site-restriction diagnostics.

## Free replies • all starts, 27 December UTC

Nine frozen configurations were checked with two examination processes. These are ordinary short answers in a text experiment, with two explicitly privileged diagnostics. All pairs require the two opposing requests to receive the corresponding two exact answers with a stop.

|Bridged pairs /24|Original|Local|Long|
|---|---|---|---|
|Unassisted|0 / 0 / 1|0 / 1 / 1|1 / 2 / 10|
|Two candidate locations given|0 / 1 / 2|0 / 2 / 3|16 / 2 / 16|
|Only correct location given|21 / 23 / 23|21 / 23 / 23|21 / 23 / 23|

The two-choice diagnostic gave a large lift on starts 1 and 3, smaller than the relative ordering score, as expected. The second start still could not order the options. Providing the true site left errors on all starts. The supplied sites determined which words could be considered in one selection step. The writer still generated every piece. The first line is the only ordinary performance here.

Long went from 6 / 10 / 8 to 16 / 13 / 11 of 60 New pairs on a cold prompt and 7 / 9 / 10 to 18 / 10 / 15 Fresh pairs. New individual corrections and damage were 20−3 / 17−8 / 16−9. Fresh gave 20−7 / 17−9 / 17−8. On New and Fresh the three fits still spoke on 2 / 0 / 2 cold quiet requests each. Familiar paired holder and location scores were still 48 / 48 / 48 of 48. Familiar stories 26 / 28 / 16 compare to 26 / 28 / 19 in the original. Paired facts on unfamiliar values remained 25 / 21 / 37. No fit passed the registration.

[Site intervention](metrics/farthread_support_001.csv) · [Matched cold and later changes](metrics/farthread_changes_001.csv) · [Other tasks](metrics/farthread_summary_001.csv) · [Gates](metrics/farthread_decision_001.csv). See [FARTHREADR](FARTHREADR.md) for the one declared change to practice.
