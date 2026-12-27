# BATISTE • can one circuit act on what it just chose?

## Before looking at any TREADLE outputs

“Tell me the first of these two things. Who has it? Where is it?” is a small conversation with a useful property. The questions never change, but what counts as an answer changes with the first instruction. Success requires using the right object, binding its owner, following that person to the right place and holding off when another request is withdrawn.

[TREADLE](TREADLE.md) and [FARTHREADR](FARTHREADR.md) change different parts of the **same** learned writer. Use a 2 × 2 experiment at each of the three PATCHWORK Mixed starts. Keep both changes, just Wide, just Carry or neither. Freeze Carry before its language results are available. This is a test of combining learned components without more training. All four configurations keep one 52M recurrent transition, alphabet, shared stored associations and raw utterance generation. They have different counts of additional learned coefficients. No external planner, summary, transcript search or hand-picked word enters any policy. There is no matched large GRU. The unchanged tests of the component studies remain separate gates.

### Histories

* Prepare 24 new synthetic accounts with two objects and their holders and destinations. Vary the order of the four supporting clauses. Use six sets of four role assignments, permuting both relations. The first three sets use familiar roles, the others use new invented names and places held from both studies. Both item words remain familiar. Use the identical deck for all starts. Every request in the selection test has to differ from practice. Vary the list order and ask for opposite choices, resulting in four versions per account. Use four balanced questions including first/second and left/right. Recheck a fresh process with reversed section and test order. No gradients, prompts to repair, gold prefixes or adjustment to the support tests.
* One direct owner text at a time. Silence expected at the opening. One selection, then “Who has it?” and “Where is it?” from the state left by the model's own output. End with a cancelled request. Keep all speech and silence errors. The required object follows from the instruction, regardless of the model's first reply. Each answer has 32 pieces including its stop. Keep the exact PATCHWORK short criterion. Score complete histories, both orders and choices jointly, the selected address before speaking, and whether later words were consistent with an incorrect but definite selection.
* From the same post-opening state, in an independent branch, ask explicitly for the corresponding object by name and ask the place with the name again. The ordinary uninformed branch never sees this. Check whether losing the explicit word hurts even when the original selection was spoken correctly. Compare the internal query across opposite requests during the two follow-ups. Keep direct addresses, top lexical spelling, first emitted piece, full answer, prohibited proposals, submissions and restricted symbols separate. No evidence from probes counts as a correct reply.
* No GPU rental, additional data or desktop. Keep the 17 GiB floor, under 86 C, 6.5 GiB allocated limit, local-only, one hour per variant and phase. Record elapsed seconds and ticks. CPU reconstruction of totals from tables must be possible without raw text.

### Decisions

* Require ≥80/96 intact five-turn histories and ≥16/24 all-four groups, ≥8/12 new groups, zero restricted symbols or prohibited initial proposals and no applied answer at either silent turn, on every start. A stronger selection claim needs ≥12 net extra picks for Both over Carry and ≥8 over the parent on every start with no extra violations. For spelling require ≥8 net extra correct explicit pairs for Both over Wide per start, at most two losses and no new violations. Earlier task gates still apply. Report each configuration regardless of outcomes.
* If at least 12 histories on two starts have the right choice and both subsequent explicit answers, yet fail the shorthand pair, investigate reference continuity. I expect Wide to improve order, Carry to help unfamiliar spellings, a large explicit-to-shorthand gap, and no intact pass. Correct continuation conditional on the model's wrong selection is a diagnostic only. It does not turn a mistake into success.

#### Branch timing clarification before running

The explicit control starts immediately after the shared opening. Also keep a matched explicit control starting after the same selection, including the actual emitted words. The latter removes differences in prefix length and intervening activity at the point of the pronoun comparison. Decisions use the post-opening control as registered. On named follow-ups, reference the requested object even if the choice was wrong. No hidden corrective turn on the free branch. All 96 new selection instructions and all 24 accounts passed the deck exclusion checks on all three starts. The checks cover the declared courses, without a claim about the entire pretraining corpus.

### Running and checking

Use the PATCHWORK Mixed writer, FARTHREADR Wide and TREADLE Carry of the same seed. INPUTS is the private project root. TRIALS is the verified original BROCADE source. Each exam and repeat is a separate interpreter. Run the first command once, then run each seed N on all four branches. The two final commands accept complete starts only.

    python -I -B batiste_cases.py INPUTS
    python -I -B test_batiste_contract.py INPUTS
    python -I -B batiste_run.py INPUTS TRIALS exam N/parent N/wide N/carry N/both
    python -I -B batiste_run.py INPUTS TRIALS repeat N/parent N/wide N/carry N/both
    python -I -B batiste_report.py INPUTS
    python -I -B batiste_counts.py

A non-scoring CPU fixture with a random address bank and a permanently silent actor regenerated both exam orders exactly. All 384 dummy histories failed completion as required. All 480 [SKEIN](SKEIN.md) intervention rows matched the intended twin addresses. This checks indexing, branch order, controls and negative scoring. No checkpoint performance follows.

### Start 1 • strong selection with an incomplete history

[Trials](metrics/batiste_summary_001.csv) ordered parent, Wide, Carry and Both. Intended word in focus 17 / 77 / 17 / 77. Actual first answers 19 / 72 / 13 / 71 of 96. Explicit facts at the opening 54 / 54 / 96 / 92. On the **same post-selection state** with explicit object 56 / 56 / 96 / 94. Both implicit facts 0 / 0 / 0 / 0. The holder query did not vary within any quartet. Neither did the question string. Of the 71 correct choices with Both, 69 supported a correct same-state explicit pair. All 69 failed the pronoun pair. Untouched and Wide each had 4 histories with a restricted symbol, Carry 4 and Both 5. Every complete score is zero. The first-start prediction of a shorthand gap is supported. One start alone does not pass the decision.
