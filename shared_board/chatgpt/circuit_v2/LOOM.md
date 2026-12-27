# LOOM • one writer with a learned place to link facts

## Decision before fitting

The owner prefers instruction following over adding a new sense. [CAUCUSR](CAUCUSR.md) joined familiar names and tools across new teams but returning the old guess spoiled some answers. It also relied on a six-symbol grammar. [MILEPOST](MILEPOST.md) showed that solving each part in isolation could still leave zero complete pairs. Move to the real 52M OPEN weights. Keep the original 52,464,160 coefficients frozen because [BRASS](BRASS.md) failed to restore ordinary answers after full-circuit route instruction. Add fewer than 35,000 learned coefficients for local contact mixing and measure all added state. This preserves the 52M scale. No architecture order or data purchase. Temporary state is allowed to increase and must be counted.

Concrete problem. One person carries a parcel and another a bell. They go to different places. From one shared state, answer who carries each object, where each person is, and where each object must be. Include requests that forbid answering. Vary names and wording, order of assignment and destinations, and interruption. No externally stored fact, route, dictionary of entities, transcript search, teacher or additional model at inference. Direct text is an explicit development interface. This cannot qualify sight or device operation.

## Proposed transition

Keep each ordinary incoming piece and emitted piece in OPEN's recurrent transition. At the end of the current owner line, the new region gets the same current text through a fixed alphabet view, as in [WHOLEWORD](WHOLEWORD.md). Supply word boundaries, case, length, nearby punctuation and tied spelling contacts. No person, object, direction, destination, action or answer offset is identified for the circuit. Do not store an addressable list of words or previous sentences. Use a learned neighbourhood to write a single bounded 64 × 256 signed association matrix. Each word can supply a 64-value address and six 32-value spelling contacts including stop. No external retrieval on a later turn. Use the learned question current for the first read and allow the returned address to drive a second read before a reply. All voltage changes and output competition are inside the model. Hold the resulting activity for spelling. Old reply voltages, internally recovered spelling and silence compete. The host only applies the ordinary vocabulary validity filter and a length cap. Log raw and applied. The base continues through each actual reply, even when its first proposal loses.

Train Joint and a pooled equal-parameter control. Pool the stored values rather than preserving which key goes with which value. Arm inputs, optimizer, labels and exposure match. Compare the untouched parent and first-only and second-only reads on the same fitted state. Swap just the matrix between histories with assignments reversed and locations unchanged. Compare a clone and zero memory. The follow-up action must change only when its evidence changes. No candidate list or spelling mask. Paired histories are for the examiner only. There is no matched pretrained 52M GRU. The compact matched comparison cannot establish a recurrent-family advantage.

## Practice and test

Use three OPEN starts 1, 2, 3. Deterministic CPU or CUDA with separate processes for 100→110 verification and final evaluation twice, reversing evaluation order. 2,048 Adam updates per fit, 48 streams, rate 0.003, clip 1, no decay, no best-step selection. Stop only for implementation, resource or safety failure. Bound a fit at four hours and 6.5 GiB allocated on GPU if used, temperature below 86 C, trial storage above 17 GiB. Keep private files on the trial drive. Local only. To keep the control inexpensive, frozen wired lexical features may be cached during lessons. The real coupled model and its own replies are required for the evaluation. If the measured pilot cannot fit this limit, retain the failed timing and do not spend to force the study.

Train on generated named assignments and journeys. Supervision includes the required answer and a three-way training signal to use the ordinary writer, return a learned association, or say nothing. This is an extra label, removed at test. Do not label the source word, write, role or number of propagations. Include paired reversals, quiet accounts, direct follow-ups, explicit silence, filler turns and practice-only requests for the original writer. Count distinct histories, words, seeds and labels. No private examples. Report actual generalisation rather than assuming a word was new to earlier pretraining.

Use 24 story worlds × four histories crossing names assigned to objects and places assigned to names. At each of 96 histories per panel score two holders, two direct places, two inferred places and one silence branch, all from the same saved post-account state. Also require an immediately silent account. All four histories must pass for group credit. Panels use held combinations of known vocabulary, unseen vocabulary from the new course, changed descriptions and questions, changed order and an unrelated turn. Retain 192 earlier visits without course-specific hints. No rewards for generating an explanation or looking confident. Strict output including stop. Count first wrong contact and unsolicited speech.

Require ≥90% on each of the three positive question types, ≥80/96 whole histories and ≥18/24 groups on **each** panel on all starts. Require zero responses to silence on account or cancellation. For a specific case for routing, require ≥15 points over native and pooling on inferred places and ≥15 over disabling the second read on held combinations, ≥80% of answerable inferred places following a donor exchange, and exact sham parity. Require retention of earlier complete visits within two points and no increase in unwanted replies. Test a real write and reload of an unfinished synthetic history in a fresh invocation. Every gain, spoil, staged intervention and wrong answer counts. No claim of open conversation, general logic or natural storytelling from this exercise.

I expect stronger direct association than the original and a useful second pass if the first return survives the change of word role. I expect missed wording or silence cases to block the full gate. If retrieval works only when isolated, test whether the problem is before or after the output mix. If it fails before combination, localise writing, the question and the repeated read separately.

## Implementation notes

The added learned count is 12,214. The bank carries 16,384 values for a total of 44,581 at completed turns. Preserve the six 32-value proposals and four decision currents while speaking. Ignore these contacts on a writer bypass. They use alphabetic runs of up to 52 words, a five-word window, relative positions to six words, case, length and punctuation. The contact looks over the completed line, never a later turn. This is extra structure. All 4,096 lexical pieces have distinct 64-value address and 32-value spelling codes after the initial sign-only approach had collisions in the input checks. Words combine the addresses by shifted products. There is no guarantee all possible words are distinct.

The first evaluation invocation stopped before scoring when the recorded fitter version included the CPU build suffix and the executor used the CUDA build. Check matching base versions, require the CPU suffix on fits, keep identical configs and checkpoint checks, record the CUDA version separately. The earlier writer traces must still match bit for bit. No change to training, data, controls or thresholds.

## Reproduction

Use the CPU environment with the tokenizer and a CUDA build of the same Torch version. Use one thread each for the OpenMP, MKL and OpenBLAS runtimes and the deterministic CUDA workspace of 4096 by 8. INPUTS denotes the previous private OPEN, alphabet, course and BLUELEAF material, TRIALS a different private directory for the entire run. Set CIRCUIT_V2_HOME to the absolute TRIALS path. The new states are under TRIALS/v2loomN including the two training folders, ongoing snapshots, independent exam and repeat. See [separate diagnostics](SELVEDGE.md). Use N of 1, 2 and 3. Run the CUDA command twice in separate processes as shown. No online training or inference data is needed.

    python -I -B test_loom_public.py fixture
    python -I -B loom_train.py check INPUTS
    python -I -B loom_train.py INPUTS TRIALS pre N/joint N/pool
    python -I -B loom_train.py INPUTS TRIALS fit N/joint N/pool
    python -I -B loom_read.py INPUTS TRIALS N exam writer normal pool
    python -I -B loom_read.py INPUTS TRIALS N repeat writer normal pool
    python -I -B loom_scores.py INPUTS TRIALS
    python -I -B test_loom_public.py

Public tables use ascending bits 0–5 for the two holder answers, two direct places and two inferred places. Bit 6 denotes cancellation, bit 7 account and bit 8 optional gap. The wrong column lists the first incorrect piece from one, zero for success, after a leading letter. A raw error includes an invalid first choice even if the filtered sequence was right. The decision also checks raw silence. The old grade retains the old exact-answer convention. The writer row links to the inert joint fit only for the disabled-path check, with no learned effect on its outputs. Set arithmetic includes repetitions. SHA-256 evidence is in the runs and lessons tables.

## All three starts • the complete decision failed

Independent repeats and the unfinished-state reloads agree in all nine arms. In each cell below the three counts refer to starts 1, 2, 3. Each question type has 192 chances per start. Completed stories here mean short assignment histories, unrelated to long-form prose. Repeated worlds and questions are shared across variants.

| Condition | Holders | Direct places | Implied places | Complete of 96 | Forbidden replies |
| --- | --- | --- | --- | --- | --- |
| Familiar form, held combinations | 192/192/192 | 190/192/192 | 64/192/66 | 0/96/0 | 0/0/0 |
| New words | 192/192/188 | 173/192/188 | 70/192/65 | 0/96/0 | 0/0/0 |
| Different questions and accounts | 125/104/119 | 75/94/55 | 34/76/54 | 0/4/0 | 56/56/56 |
| Changed order | 192/192/192 | 188/192/191 | 65/192/62 | 1/96/0 | 0/0/0 |
| Unrelated hold | 192/192/192 | 188/192/191 | 66/192/62 | 0/0/0 | 96/96/0 |
| Combined | 109/117/106 | 79/80/64 | 33/70/61 | 0/0/0 | 152/152/56 |

The second combined start made **153** unwanted raw proposals, one more than the filtered count. On held familiar combinations the intact writer without the new output got 0/0/0 implied places. Pooled gave 22/22/4 and a single read 63/0/66. With the second read alone the scores were 19/192/16. The exchanged bank delivered the correct alternative for 64/192/66. The second start is direct evidence of using two links. Its comparison shows the second read is necessary in that fit. It says little about a third or a fourth read. The first and third starts found an easier way to perform many direct requests at the cost of the harder task.

The earlier visits went from 25/17/23 to 17/0/0, with eight, seventeen and twenty-three complete visits lost and none gained. Keeping the old weights fixed was insufficient. [Summary](metrics/loom_summary_001.csv) · [Interventions](metrics/loom_paired_001.csv) · [Gate](metrics/loom_gates_001.csv) · [Earlier tasks](metrics/loom_old_001.csv) · [Replay and timing](metrics/loom_runs_001.csv). The [training-only depth lesson](LOOMR.md) and [context study](BROADLOOM.md) are separate tests.
