# RETIME • Does withholding the late spelling signal help?

## Frozen before selective replay

This is a new, retrospective offline policy comparison on archived synthetic [PILOTHOUSE](PILOTHOUSE.md) outputs. No new model calls. The first [RETIME](RETIME.md) recount exposed false reads and missing replies, including the numerical first qualities of some failures. This plan was fixed after that observation. It cannot provide independent confirmation. No tuning on an unpublished holdout, scale decision or safety qualification.

**Question.** Given the exact same pre-message state, does a selective decision to withhold the late route signal trade fewer unwanted answers for lost valid ones? The [current command](fairlead_cell.py) has already read the line and its familiarity. This is a test of late use only. It does not remove earlier influence, advance time, redirect the address, suppress deposits, force silence, compare different gate training or change RIVET.

### Evidence

* Use starts 1 and 2, all 24 mixed histories and all 24 earlier histories per start. Verify the public line, game and earlier review digests, regenerated task and request hashes and original direction/reverse synthetic proofs. Use only existing Quiet and Joint in the same sealed checkpoint. A same-input match requires identical prompt, complete numerical pre-message state and common command, site, depth, quality, internal spelling and post-contact bank. Differences between states are not an invitation to copy a continuation from the wrong one.
* The preliminary alignment found both branches at every immediate post-opening request. Two further questions after an earlier direct story on start 1 had different pre-message states between arms. Never substitute one for the other. Check every opening too. Starting from numerical origin, walk the common opening and fork its final state at the archived branch points. Apply the same rule on every owner message, including opening, follow-up and quiet duties. If only one arm has the reached state, use that arm's pre-output control quantities, then require the requested arm at that exact state. A missing intervention is unsupported. Count unsupported histories and never give them success credit. Retain wrong, empty, disallowed, partial and divergent cases. Neither the future owner line nor its answer can enter the choice.
* Keep unmodified Quiet and Joint as baselines. Quiet retains the old language writer plus the prior quiet correction. Joint additionally interpolates retrieved spelling contacts and a pulse into that writer. Rejecting a route can send a quiet pulse in Joint. Actual words always come from the existing unforced rollout for the selected arm. No word, answer list, task label, correctness signal, supplied address or model output text enters any decision. Do not suppress an unwanted word in postprocessing.

### Decisions and tests

Only positive route proposals are eligible to lose the late signal, meaning the route won and its actual selected depth was above zero. Otherwise keep Joint, including its rejection mechanism. Compare keeping all, withholding all eligible signals and the following pre-output selections.

1. Primary rule **first95** uses Joint when the first quality exceeds log(19). This corresponds to 0.95 under a sigmoid, an uncalibrated numerical test. Compare **command95** using the largest four-way command probability at least 0.95 instead, and a sham that computes both tests but always uses Joint. The original studies already reported a high-confidence cut at 0.95 on a different influence measure.
2. Show both families at 50, 75, 90, 95 and 99 percent, irrespective of which appears best. No threshold is selected from outcomes. For a coverage control on the main **immediate** mixed requests only (the four allowed questions, withdrawal and missing subject on every history), compare first95 to keeping the same number of eligible unique inputs with highest command confidence and a deterministic shuffle of the same size. Rank unique inputs by the hash of the numerical state and request for ties or shuffle. These last controls share coverage using the test-set inputs, so they are examiner comparisons. They do not represent autonomous control in a continuous history.
3. Count exact allowed answers with end and no disallowed attempt, wrong emitted answers, abstentions, repairs and losses relative to Joint. Report first raw and delivered words on missing and withdrawn requests, new and removed quiet violations, unanswered valid requests, both orders of opposing first and last questions, all four, complete mixed histories and groups. Preserve earlier direct stories, withdrawals and later answers separately and jointly. Use the original game and earlier masked review records for the selected story branch. Include openings, valid stops, invalid proposals and unsupported continuations. Compare both baseline reconstructions to the recorded totals. Recompute walking branches in reverse order from a fresh process. No model or new training cost is assigned to a policy replay.
4. A useful screening result requires fewer unwanted replies to missing subjects on **each** start with zero new violations, no lost exact positive answer, no lost complete mixed or earlier history, and no unsupported branch. A lost positive costs even when another is gained. A confidence or coverage control tying the primary leaves selectivity unestablished. Any live recommendation still needs independent cases, earlier task checks, three starts and real online replay. The prior safety failures remain in force.

The implementation uses one local low-priority CPU thread. Keep process memory under 100 MiB, analyses under five minutes per pass and new aggregate output below 256 KiB. No checkpoint load, Torch, new data, live desktop, private text publication or network call.

## Selective replay results

**The late rule withheld seven spurious positive lookups, but only two unwanted replies disappeared.** Every one of the seven produced a different response when the late route signal was withheld. Five still produced words through the ordinary writer. Four further unwanted answers on start 2 already had an explicit quiet decision and no positive lookup, so the rule did not touch them. No valid exact answer was gained. The requirement to reduce unwanted replies on both starts failed.

| Start and rule | Exact / 96 | Wrong reply | No reply | Spoke on missing / 24 | Quiet on withdrawal / 24 | All four right / 24 | Complete mixed / 24 | Complete earlier / 24 | Unsupported later turns |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 Joint | 34 | 41 | 21 | 1 | 24 | 6 | 4 | 3 | 0 |
| 1 first95 | 34 | 41 | 21 | 1 | 24 | 6 | 4 | 3 | 0 |
| 1 command95 | 32 | 38 | 26 | 1 | 24 | 6 | 4 | 3 | 2 |
| 2 Joint | 34 | 60 | 2 | 10 | 24 | 2 | 0 | 1 | 0 |
| 2 first95 | 34 | 60 | 2 | 8 | 24 | 2 | 0 | 1 | 0 |
| 2 command95 | 29 | 61 | 6 | 10 | 24 | 1 | 0 | 1 | 0 |

No complete four-history mixed group passed under Joint or first95. On both starts first95 preserved every formerly correct allowed reply, avoided new quiet violations and found a supported continuation at every turn. Start 1 withheld the late read only on record 19. Start 2 withheld it on records 0, 1, 18, 20, 21 and 22. Only records 0 and 1 of start 2 became quiet. The five other changes exchanged one wrong reply for another. **The gate did not improve comprehension on these data.** The first quality was informative about a missing item. Changing the late contribution was often inadequate to induce silence.

Command95 lost 2 and 5 exact answers with no new exact successes. On start 1, two follow-up states reached by this rule lacked the requested branch. They have no completion credit. Their unobserved replies are unknown. The [complete sweep](metrics/retime_gate_summary_001.csv) preserves every threshold, withholding all positive signals, Quiet, sham and both starts. The per-start screen is a conjunction across the two starts for any conclusion.

In the [coverage check](metrics/retime_gate_controls_001.csv), first95 retained 96 of 97 and 96 of 102 eligible inputs. Keeping the same number with highest command confidence preserved 34 exact replies on each start and removed neither unwanted answer. A deterministic shuffle preserved 34 and 33 with no reduction in unwanted answers. These are repeated known records and a single shuffle. The stronger controls, previously viewed outcomes and lack of a third integrated checkpoint preclude promotion.

### Reproduction

Use the anonymous [pre-output first qualities and command confidence](metrics/retime_gate_inputs_001.csv) together with the original PILOTHOUSE records. Each row retains the full six numerical quality scores so their digest can be checked against both source arms. Cases with different follow-up states share these control values only after checking them. The next-state edges stay separate. The table contains no prompt text, target answer or learned coefficients.

    python -I -B retime_gate.py
    python -I -B retime_gate.py --reverse

For original proof verification append `--home HOME` and optionally `--write` to regenerate missing RETIME Gate tables. The plan above was fixed before scoring as LF SHA-256 `ffa4288e97b91d133b662a81eba87ebf700e5405f09f2a148c825fef42a9cd94`. The original two fresh-process traversals reproduced the same evidence digest, `121885d9d8a05bb0441fd1e88c292a4d1577244837189c257e511d16ba583091`, in 5.2 and 2.4 seconds, using about 49 MiB peak. The script checks threshold boundaries, rejection of unsupported states, baseline totals, sham parity and table content. These are analysis timings, with no new inference runs or changes to any checkpoint.
