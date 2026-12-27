# TREADLE • can the same circuit finish an unfamiliar word?

## Registration

[MASQUERADE](MASQUERADE.md) and [DICTION](DICTION.md) revealed right first pieces followed by early stops or changes of contact. Those held words were examined in diagnosis. They stay as development checks. Test transfer independently on new combinations of syllables and assignments, with no spelling rule or choice list in the acting model.

**Circuit.** Keep the released local PATCHWORK Mixed studies intact. Freeze the same three writers with 52,605,371 coefficients. A small, shared, learned correction within the original output relay changes its competition among 17 sources, before the current goes into vocabulary selection. No extra text, network, word counter, teacher, read mask, named-entity extractor or forced continuation. The first choice of a reply must agree exactly with the original competition on the same input. No extra authority to act. At each later step the relay has similarity of the previous piece and the end symbol to the existing five contacts in each of the three lexical sources. Connect successive contacts within a source. Make the effect learned, bounded and able to cancel. Train with the actual ordinary and memory source labels already available in PATCHWORK.

* Echo uses the returned piece and current evidence alone. Carry gives the same 15 inputs a one-step history of the relay's own lexical competition. Compare matched width, all other inputs, clocks, histories and optimiser. Specifically, both see the same current group and adjacent slot information. Echo receives present weights at the trace port, Carry receives the previous corrected weights. Both compute the update and store the same amount. Reset these voltages at an actual reply boundary only. Compare both against the intact parent. No previous correct route fed to the trace. A matched 52M GRU parent is unavailable. This studies the operational bottleneck, with no architecture superiority claim.
* The relay changes are limited to its existing source logits. Record startup equality and gradients through the new contacts, unmodified parent hash, one working step, ten matched updates after restart at 100 and forward/reversed examinations in independent processes. Use final weights only. Inputs are a completed synthetic message, alphabet contacts and the evolving circuit. Clinical or real-user data play no part. No Windows interaction.
* **Lessons.** Use 192 of the 640 PATCHWORK Mixed practice batches by fixed stride. Each contains eight complete lessons. Retain one quarter unchanged and give the rest new artificial person and place words before running the frozen parent. Preserve the item, reading targets, utterance structure, corrections and assignments. Use a separate syllable inventory for the new test, exclude previous held names and places from practice, check all aliases in the original vocabulary and retain initial capitals for people. No alternate term is substituted during a test. Recompute the actual current evidence in one full teacher-forced history, storing compact arrays for use in training only. The frozen parent can be evaluated once per example. Intervening examples and responses influence the parent as in ordinary practice. All stored targets are causal next-piece route labels. Compact windows of up to seven steps include short answers and stretches of the other responses to retain sentence boundaries. Longer prose starts from the pre-existing relay at the preceding step during practice only. At inference update continuously across the whole response. No scores on teacher-forced words count as independent ability.
* **Learning.** 1,024 updates per arm, deterministic CPU, Adam 0.01, global norm limit 1. Use 48 windows per update with replacement, balanced across names, places, current words and other portions of writing. Loss is source cross entropy after the opening decision, with 0.01 times mean square of the correction. Share both the draw sequence and initial parameters. Limit to one GPU for generating frozen training features and the unassisted exams. Local only, no rental. Keep the 17 GiB free floor, 6.5 GiB allocated limit, GPU below 86 C, one hour per process trial. No new data.
* **Test.** Ordinary holder and inferred location from exact common account states on original Familiar, Values, Wording and Updates. Count the first three against 48 paired accounts per start, Updates against 96. Repeat all prior PATCHWORK checks, guard short dialogue, other visits and the story. A fresh test has 24 new quadruples (two people × two destination assignments) per start with 96 accounts and the same held people and sites on both word orders. Both short answers and silence on account and withdrawal are required. Split the new deck into 12 groups with familiar requests and 12 with new requests. Score first piece, premature stop, full replies, successful groups, repair and damage independently. Record how much spelling evidence the memory really supplies.
* **Decision.** A signal for the learned relay requires ≥8 net paired gains of 48 on Values with at most two losses per seed, zero loss of Familiar facts, ≥12 net gains on the 96 new paired facts on each start, ≥6/12 complete new groups in the familiar-request half, and no increase in raw or delivered prohibited answers or masked tokens on those tests. Require ≥6 more successful new paired facts to prefer Carry to Echo at all three starts. For adoption retain all PATCHWORK release conditions plus no loss over two of 48 Familiar stories, three of 120 on any earlier short panel, no new illegal or unwanted output across the ordinary tests and the original retention gates. Expect a drop in premature endings on all three starts. I predict Echo will fix some errors, Carry will be more reliable within words, and the full visit requirements will fail under new wording.

## Engineering before fitting

The [actual correction](treadle_cell.py) adds **580** coefficients and 15 bounded values within a response. A common 19 by 24 projection with tanh and four outputs at each contact contributes to the present and adjacent lexical site, the end competition and ordinary emission. The joint logits change by at most 24 in either direction. All corrections are suppressed at the actual response marker, where there is no previous spelling. This arrangement gives a structural bias toward a contiguous spelling. There is no instruction to select the next contact, rule for how long to speak, forced symbol or supplied vocabulary shortlist. The learnt competition still controls starting, ending, ordinary writing and which word is in play. At 52,605,951 coefficients these checks do not change the model scale.

[Practice construction](treadle_cases.py) used 1,480 possible invented aliases. The new development set uses 96 other words from a 1,229-word pool, shared across the three starts and distinct from the original name and site pools. The held words have 2–4 pieces. People start with capitals and destinations are lower case, an important cue. Account facts are visible, with no alternate truth outside the original state. The groups and names are development material. The earlier Values test is a separate, already inspected one.

|Start|Pieces across 192 batches|Longest history|One / two / three / four piece factual answers|
|---|---:|---:|---|
|1|214754|239|86 / 351 / 678 / 805|
|2|214897|235|104 / 347 / 662 / 807|
|3|213667|241|101 / 348 / 653 / 818|

The held receipt is `be3aa959c12c672109d7911865c71f2ee29a0251d49755bbf56a9b845eebb29f`. See [lesson receipts](treadle_cache.py). Single-batch CPU smoke passed before collecting the official practice arrays. A separate initial check exercised exact source and vocabulary equality, gradients to the two projections, reset independence and sensitivity to exchanged trace values. These checks are not trained results. Windows begin on the source labels in [the frozen rehearsal](treadle_fit.py), never on an examiner choice during use.

## Reproduction

Use the earlier exact PATCHWORK Mixed inputs and the private local roots. Set CIRCUIT_V2_HOME as for PATCHWORK. Keep one BLAS thread and `CUBLAS_WORKSPACE_CONFIG=:4096:8`. Python isolated mode, CPU PyTorch plus the same local tokenizer for practice and independent processes for CUDA evaluation. The first CPU invocation here lacked that tokenizer on its import path and exited before any update. Exposing the installed tokenizer to that process solved the import. No new installation.

    python -I -B treadle_cases.py INPUTS
    python -I -B treadle_cell.py
    python -I -B treadle_cache.py INPUTS TRIALS N
    python -I -B treadle_fit.py INPUTS pre N
    python -I -B treadle_fit.py INPUTS fit N
    python -I -B treadle_run.py INPUTS TRIALS exam N/parent N/echo N/carry
    python -I -B treadle_run.py INPUTS TRIALS repeat N/parent N/echo N/carry
    python -I -B treadle_report.py INPUTS
    python -I -B treadle_counts.py

N runs from 1 to 3. The cached rehearsal values contain derivatives of public and synthetic training material and remain private. [Closed-loop emitting](treadle_say.py) carries the previous activity only across live pieces of the same response. Both arms have the same first decision on a given prefix. There is no interruption mid-piece in this test. The original opinion about a reply can still be wrong.

### Fit status

All six CPU fits completed 1,024 adjustments and reproduced updates 101 through 110 from the saved checkpoint. The GPU generated 8,964 / 8,978 / 8,932 teaching windows. The four strata are 922/964/936 person, 998/956/984 place, 1,075 each current-word and 5,969/5,983/5,937 other. These are teaching counts. End-to-end performance requires the separate unassisted exams.

### Start 1 • first independent evaluation

[Actual paired answers](metrics/treadle_transfer_001.csv) with untouched, Echo and Carry give 3 / 64 / 71 complete new pairs out of 96 and 0 / 12 / 17 complete groups out of 24. The number of first pieces correct was exactly 168/192 in each. Premature stops after a correct prefix fell from 127 to 29 and 25. This is a spelling improvement. The earlier Values cases went from 25 to 44 and 48 pairs of 48. Familiar pairs were 48 / 47 / 48. Values stories rose from 7 to 15 and 17, but no writer solved the changed goal.

[Restarts and prior tasks](metrics/treadle_decision_001.csv) put this in context. A raw symbol proposal outside the vocabulary mask occurred in Wording in both revised fits. A previous reasoning subset was 14 successful visits before the original PATCHWORK course and remains zero. The full decision failed. See [BUTTONHOLE](BUTTONHOLE.md) for first failures. No preference between variants until all three starts.

### Start 2 • repeat of the unassisted evaluation

Untouched / Echo / Carry complete new pairs 5 / 83 / 84 of 96, four-way groups 0 / 16 / 17 of 24. No pair was lost on this deck. Earlier Values 21 / 44 / 43, Familiar 48 / 48 / 48, Wording 2 / 2 / 2 of 48. Updates 36 / 65 / 71 of 96. Earlier Values stories 10 / 14 / 14. No change on the Goal stories at 3 / 3 / 3. An extra blocked proposal in Echo among new replies, and an earlier masked symbol in Wording for all three. There was little separation on new paired responses between the learned arms. The off-task and earlier checks remain necessary.

### Start 3 and comparison

New pairs 4 / 56 / 65 of 96, four-way groups 0 / 9 / 14 of 24. Values 37 / 48 / 48, Familiar 48 / 48 / 48, Wording 12 / 14 / 8 of 48, Updates 33 / 48 / 50 of 96. Values stories 19 / 28 / 28 but zero on Goal. No new restricted proposals in start 3. Carry preserved the opening and learnt to finish a word it previously cut short, including a complete name and destination for 65 of 96. It also lost Wording facts.

Across starts, 3 / 5 / 4 became 71 / 84 / 65. Carry lost none of the few previously correct new pairs. Its advantage over Echo on the same new cases was 7 / 1 / 9. Same number of weights. Five of six trained combinations met the narrow improvement rule. **Zero of nine candidates**. Earlier gate failures stand. The 15 values appear useful sometimes and do not justify changing the fact that all three earlier-language checks failed. Recompute all 864 comparisons via treadle_counts.py.
