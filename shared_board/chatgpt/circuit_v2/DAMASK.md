# DAMASK

## Can the mixing floor keep a fact through its own use and still accept a real correction?

The first COMMONROOM start kept track of the holder and where that person went, then lost most of those same associations before a story. SHUTTLE reproduces this in the local memory with a fixed address. Interruption damage and inability to bind a new description can coexist. A reader that simply stops writing after the first turn could appear excellent on the first problem and never adapt. This study isolates changing the memory and using it in a subsequent reply. It preserves the 52,464,160-coefficient OPEN base and the 12,490 learned coefficients of the prior-state BROADLOOM mixer. No audio. No new device access.

## One change and its control

Use three matched starting fits, 1, 2 and 3, in all arms. Freeze the prior baseline. Resume from its exact weights in two fresh 1,024-update lessons of identical length. The first carries on with additive writes. In the other, each word can remove its previous prediction in proportion to how much it is writing. K is a matrix of the current words' unit addresses, P the learned non-null pair weights, V the values, r the row sums of P and M the prior 64 × 256 internal matrix.

    Mnext = clip(M + transpose(K) @ (P @ V - d * r * (K @ M)), -1, 1)

Use d = 0 for Add and d = 1 for Residual. Both compute the same terms. No ideal pair, tag or hard update switch is provided to either. A nonzero multiple of K @ M cannot in general erase only one association when keys overlap. Multiple writes use the same pre-line state. Clipping may destroy evidence. Check the additive path against the saved parent. Compare the effect of the course with the effect of the rule separately.

## Practice and timing

Use the existing word contacts, five-word local windows, up-to-six-word separation, 52-word maximum, 4,096 symbol alphabet, two reads and output competition. Each update uses four groups of eight versions. Cross who carries what and where they went independently of whether a proposed change was real. Two groups have a destination change and two a transfer of the item. Supervise opening silence, question responses, cancellation, change versus discussion through its subsequent consequences, an unaffected item and the ordinary writing route. Read acknowledgements from the entire question and learn through both prior questions. Routes, and one versus two reads on factual turns, are training labels. No target address, update mask, text prefix from a correct answer or later facts enter inference. Score the actual freely generated outputs, reset only between independent histories. Training can factor out the immutable writer because in these fits only a completed owner turn affects the new matrix. Older behaviour remains sensitive to the new output.

Start from the prior BROADLOOM fit with fresh Adam at 0.0015, single CPU thread, clip at 1. Average route cross-entropy across turns, depth BCE across factual replies and spelling cross-entropy across active pieces including stop. Sum the three. Freeze at step 1,024 without checkpoint selection. At 100 save the whole optimiser, weights and random state, restart in a fresh process, verify ten updates exactly. Run complete tests twice with reversed batch order on the laptop GPU. Require input and numerical fingerprints, stored evidence and restore at the interruption. Keep both failures and successes. No cloud cost. Per stage use the existing four-hour bound, 6.5 GiB GPU and <86 C, greater than 17 GiB free on the trial volume. Start with one local job at a time. No further revision in this study.

## Examination and decision

Two 96-visit panels per start. Clear uses familiar language and new assignments, Novel changes sentence forms, value vocabulary and ordering. Keep each group of eight intact and prohibit reuse of the initial practice scene. Each has an instruction to read in silence, holder and location questions, an amendment or hypothetical requiring no reply, a repeat holder and location, and the untouched object's location. End with a cancellation. Grade opposite amendments together, distinguishing history-level integrity from one correct guess. Include two words that differ as little as possible between real and imagined changes. Report separately which proposal came first, what was sent and where the first error occurred.

Retest BROADLOOM's 96 prior serial visits, 192 old visits and COMMONROOM's 48 including the story. Keep the 48 difficult writing prompts regardless of the result. A ground-truth address probe on the same original and current matrices is an examiner diagnostic only. Report both the holder and destination available, the actual factual answers, silence and any complete stories. The previous COMMONROOM fixtures are now development cases. Neither their addresses nor their texts enter training. Use only the new panels for the update claim. Families and splits are frozen in the cases file before fitting.

Per start and per new panel require at least 80/96 complete visits and 8/12 complete groups, 40/48 correct pairs on both held and changed locations together, no unsolicited speech before or after filtering and at least 86/96 untouched destinations. Also require at least 40/48 retained story pairs under supplied address, no net lost old visits against the prior mixer or the original OPEN baseline, at least prior serial completion with no extra raw speech, and no loss in COMMONROOM factual accuracy above two cases. For a residual-rule advantage require at least five more complete Novel visits than Add on every start, with the other gates met. This is a retention and instruction test only. No inference about general storytelling or desktop readiness follows. A parameter-matched pre-trained GRU is unavailable.

I predict that practice through both questions will bring back at least ten latent story pairs on the first start. I expect the residual rule to aid real changes, with more failures on novel hypothetical language than on familiar examples. I do not expect all gate criteria to hold. If Add ties or wins, prefer the simpler update. The distinctive test of a usable correction is that the answer changes when the owner decides and stays put after a suggestion alone.

## Reproduction

Use the same single-thread private INPUTS and TRIALS as BROADLOOM. Numerical practice was frozen with the deck hashes below. N denotes start 1, 2 or 3. The complete examination also verifies its prior BROADLOOM and COMMONROOM parents. Run check and practice with the original CPU and tokenizer environment. A fresh interpreter runs each stage. Exam and repeat use the same CUDA timing interface. A per-turn cap cannot supply English, a stop, a selection or a command.

    python -I -B test_damask_public.py fixture
    python -I -B damask_fit.py INPUTS TRIALS check 1 2 3
    python -I -B damask_fit.py INPUTS TRIALS pre N/add N/residual
    python -I -B damask_fit.py INPUTS TRIALS fit N/add N/residual
    python -I -B damask_run.py INPUTS TRIALS exam N/original N/add N/residual
    python -I -B damask_run.py INPUTS TRIALS repeat N/original N/add N/residual
    python -I -B damask_scores.py INPUTS TRIALS
    python -I -B test_damask_public.py

Use the local trial directory v2damaskN with independent original, add and residual subfolders. No weights or raw histories belong in Git. The eight-turn exams are pinned before any model output.

| Start | Combined SHA-256 of the two examiner panels |
| --- | --- |
| 1 | 84469a9e1182cc3e599bd7dcde785ff15ccd53690c8300ffad50dae511c402aa |
| 2 | 643014b0045999d34c72f937238204555949da8bb2a797621cf47811a8716146 |
| 3 | c80502653333b2f118a13956c44f6b2459bdd7cc2426eebac2ee223749b11622 |

Each update has 32 eight-turn characters-in-places histories and an ordinary response branch just before cancellation. There are 160 factual answers with one depth label per answer and 288 route targets per update. Position of an utterance is not an input. Practice messages come from a controlled grammar. A role reversal holds the requested item fixed. A real change and a hypothetical have exactly the same question and target word in the message about a possible change. Only the surrounding evidence for whether it happens differs. Novel cases begin with movement. The new order and wording vary together there, so a miss cannot identify which factor caused it.

## First start, held development results

The actual 52M replies were identical in a fresh process with the batch order reversed for every condition. The earlier mixer completed 9/96 clear visits. Continuing practice brought Add to 85/96 and Residual to 96/96. All three finished **zero of 96 novel visits**. There is no new candidate to promote. The words above were the tests fixed in advance. Both teacher conditions and prior scores are retained.

| Start 1 | Clear groups of 12 | Clear place pairs of 48 | Novel pairs | Kept other place, novel of 96 | Unwanted replies clear / novel | Old visits of 192 |
| --- | --- | --- | --- | --- | --- | --- |
| Prior | 0 | 2 | 0 | 19 | 40 / 110 | 20 |
| Add | 9 | 44 | 3 | 18 | 0 / 0 | 11 |
| Residual | 12 | 48 | 5 | 21 | 0 / 0 | 5 |

The underlying OPEN baseline completed 25 earlier visits. The main novel miss occurred **before any correction**. In Add the first error was the initial holder in 88 of 96 cases. In Residual it was 84 of 96, including 40 silent responses. The latent story-address probe improved from 13 to 48 for both, exceeding the prediction of ten more. The 144 factual turns on the story visits were all correct under both new fits versus 143 before. Still zero consistent stories. Novel feedback, spelling, ordinary writing and cancelled questions count separately. [First errors](metrics/damask_stages_001.csv) · [Visits](metrics/damask_summary_001.csv) · [Retention](metrics/damask_retention_001.csv).
