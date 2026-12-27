# THREADER2 • learning when the subject is already present

## One registered revision

The [original screen](THREADER.md) exposed a specific error. The circuit often selected the first visible word in a location question even when the only sensible address was the one from an earlier turn. Test one change to the lessons. Keep the same authors, inputs, addressing and relay, 64 live subject values, exact RC and GRU architectures, initial seeds, batch order, optimiser, device limits and criteria. Only the **four** questions per batch asking about an earlier selection are replaced. Each still gives the same answer class and position target. Mix a named query rewritten with a reference to the same thing, a second independently varied reference and small additions to surrounding phrasing. Preserve 28 of every 32 practice contacts verbatim. No programme is rewriting what a user says to the model.

A draft generator occasionally left an original question unchanged. After that fix the split check caught two exact matches to older examination phrases on seeds 2 and 3. Exclude the two overlapping constructions, verify the final course has no line in common with any of the 351 exam messages, then fit once. Distinct practice turns now 6,006 / 6,009 / 6,008 per start, with a change to the total number of words. No exposure to the failed generators. Retain the original four-role wordings as **reused development** and count independent evidence separately.

* Run all six fits, 1,536 updates after verifying the ten-step replay, compare RC and GRU with their earlier scores. Admit exactly according to the previous test, ≥60/96 quote and chosen word, ≥60/96 both subsequent implicit actions and addresses on the same two of three RC starts. Measure errors on cancellations. Continue every start through the same registered full-author test if admitted, even if extra diagnostics fail.
* Additional independent examiner set. On 24 new pairs of question frames × 6 variations, ask about the previous subject, the same roles of a named familiar item, or the roles for one of twelve items never used as target items in either selector course. This gives 864 distinct extra lines. The 24 frame pairs are the larger units. All split checks run before fitting. Fixed SHA-256 `cc0a5ca84c274d99e934bfc5cb4ca666609f947eb9894c56bd39daa8a742b3bf`. Compare original and revised controls. This is an intended-action examination, not a reading of the author's emitted words. Literal items could have been seen in broader pretraining. Do not assume that knowing a dozen items means a circuit can identify an arbitrary noun.
* For evidence of broader instruction transfer, require ≥96/144 correct *paired* actions and addresses separately on each of the three groups for every ordered circuit start, ≥12 net gains on the previous-subject pairs per start, and no loss greater than 4/144 in either explicit condition. Require a correct first action and address, counting ties as failures. Report frequency of confusing an explicit noun with an earlier subject and the reverse. No second revision after these results. The [full history thresholds](THREADER.md) still apply.
* Prediction. The varied questions will rescue the two short missed forms often enough to admit the full writer. Explicit but unfamiliar objects may now cause inappropriate reuse of the old subject. I predict improvements on the simple continuation visits if admitted and some incorrect restarts and releases on the changes. Quoting the correct object and answering the follow-ups need separate scores.

The original non-scoring fixture exercised 1,728 scores twice including a subject exchange, identity copies and incorrect silence. All failed the complete test as intended. No role or trial code reaches the policy. After free submission an examiner can see whether all the spelling evidence was present, by testing each of the 15 contacts against all alphabet signs. An erased condition erases only the subject after the object choice. A donor replaces it once with the subject held by the opposite instruction at the same point. All subsequent changes in both histories are the actor's own.

    python -I -B threader2_cases.py INPUTS
    python -I -B threader_cell.py
    python -I -B test_threader_contract.py INPUTS
    python -I -B threader2_fit.py INPUTS pre 1 2 3
    python -I -B threader2_fit.py INPUTS fit 1 2 3
    python -I -B threader2_measure.py INPUTS exam 1 2 3
    python -I -B threader2_measure.py INPUTS repeat 1 2 3
    python -I -B threader2_measure.py INPUTS report
    python -I -B threader2_sums.py

### Separate diagnostics

    python -I -B threader2_aux.py INPUTS exam
    python -I -B threader2_aux.py INPUTS repeat
    python -I -B threader2_aux.py INPUTS report
    python -I -B threader2_extra.py

[Address and language trial](threader2_run.py) requires the admission result. TRIALS is the same private BROCADE source as TREADLE. Use a separate process per phase. Use each of 1, 2, 3 as N.

    python -I -B threader2_run.py INPUTS TRIALS exam N/parent N/rc N/gru
    python -I -B threader2_run.py INPUTS TRIALS repeat N/parent N/rc N/gru
    python -I -B threader2_report.py INPUTS
    python -I -B threader2_counts.py

Spoken words use the BATISTE short-answer criterion. Include the first attempt on every silent turn, later withdrawals, all blocked symbols and applied replies. The counts include every scored branch, including shared openings. Exact lexical availability tests the 15 read sites against all symbols including the first stop after the required word. Only the current question controls the type of spontaneous response. Readiness requires the requested spelling on both relevant contacts and need not make the reply correct.

## Admission and additional unseen lines

All 6 revised selectors finished at update 1,536 and matched replay. Ordered RC on the original repeated 96 visits got 96 / 96 / 95 object choices with the correct word. Both following actions and sites 48 / 72 / 72, originally 48 / 36 / 72. GRU 72 / 48 / 96 both. Two RC starts reached 60 so the admission rule opens the free writer and REED for **all** starts. RC made 0 / 12 / 0 unwanted intended actions, GRU 0 / 0 / 0. These are provisional contacts. They do not tell us what comes out of the hand or keyboard.

In 24 new question pairs × 6 substitutions, previous subject both correct went 10 / 18 / 29 → 98 / 92 / 96 of 144. Familiar words 86 / 55 / 71 → 103 / 80 / 96. Unfamiliar items 19 / 28 / 6 → **13 / 27 / 7**. For those 288 individual requests per start, 184 / 135 / 240 chose the prior subject even though a new word was visible. Only 24 / 55 / 10 had both addresses right, despite 112 / 80 / 116 getting both requested actions. Revised GRU pairs respectively 107 / 88 / 97, 97 / 93 / 109, and 18 / 21 / 8. All failed the independent gate. The predicted improvement on reused and fresh references is real on this sample. It has not made new nouns dependable. There is no rule to recover a new noun from an item dictionary.

    python -I -B threader2_aux.py INPUTS exam
    python -I -B threader2_aux.py INPUTS repeat
    python -I -B threader2_aux.py INPUTS report
    python -I -B threader2_extra.py

Rerun with the enrolled CPU build for the above. For each seed, run threader2_run.py with INPUTS, INPUTS/v2inlet27, phase (exam then repeat) and three arguments of the form 1/parent 1/rc 1/gru. Then run threader2_report.py INPUTS, threader2_counts.py. All scripts use Python isolated mode.

## The writer uses the subject, and can lose it on a switch

All nine direct-text exams and reverse-order replays finished. `threader2_counts.py` rechecked 5,184 observations, including interventions. In seed order, out of 96, a cancellation, both facts, the selection, the opening and any interruption all have to work.

| Complete exchange | Parent | Electrical selector | GRU selector |
|---|---|---|---|
| Original | 0 / 0 / 4 | 94 / 76 / 93 | 94 / 78 / 86 |
| New request, carry on | 0 / 0 / 0 | 55 / 88 / 71 | 72 / 55 / 84 |
| New request, switch | 1 / 5 / 0 | 62 / 64 / 46 | 70 / 40 / 61 |
| New request, withdraw aside | 0 / 0 / 0 | 51 / 82 / 71 | 70 / 55 / 84 |
| All three new branches | 0 / 0 / 0 | 31 / 56 / 46 | 44 / 34 / 61 |

The original subject signal passes on all three RC starts. Clearing the 64 live values after the first answer leaves 6 / 15 / 16 complete. Exchanging just those currents with the opposite selection produces **both of the donor's facts** in 95 / 75 / 94, against 0 / 1 / 0 with the same subject. The same-subject intervention preserves the issued replies. These are controlled changes to what the writer says. The first-word training labels are not available in these exchanges.

All three RC and all three GRU starts fail transfer. Even all four permutations of all three new branches worked together on only 6 / 12 / 8 of 24 RC groups. On fresh withdrawals RC seed 2 issued six unwanted replies, in addition to restricted symbols elsewhere. No original intact model with a selector attempted a prohibited response on the original exchange. These synthetic direct replies do not establish safe desktop behaviour. The GRU is competitive. A generic effect of maintaining the selected subject is a stronger conclusion than any advantage of RC.

The first run of the original parity check on start 1 rejected extra diagnostic fields before scoring. The comparison now requires every prior field and state hash, separately checking the added diagnostics. No model values, examples, thresholds or score rules were relaxed.
