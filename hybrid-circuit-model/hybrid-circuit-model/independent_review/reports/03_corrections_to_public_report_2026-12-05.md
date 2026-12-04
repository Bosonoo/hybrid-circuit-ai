# Corrections to the public report

5 December 2026. Written for the project owner in plain language. The public report is `reports/FINAL_CIRCUIT_ARCHITECTURE.md` in the project folder of this repository.

## The short answer

- **The corrections are now in the public report itself.** This review was first added beside the original work, with a corrected copy of the report (commit `0c4527b`). The owner then asked for the corrections to be applied. Since later on 5 December, `reports/FINAL_CIRCUIT_ARCHITECTURE.md` is the corrected report, and the three other pages that repeated the same statements are corrected too. They are listed further down.
- **The corrected report keeps the original layout, tables and every score that checks out,** which includes all the language scores. It changes 32 lines and adds 34: a correction notice at the top, corrected wording in 20 places where the report said more than its own result files do, and a numbered list of every change at the end.
- **Every correction rests on a result file or a line of code that is already in this repository,** so anyone can check it.
- **The first published versions are still in the repository's history** (commit `ff2ffb9` for the report, commit `595ad1d` for the three other pages). Every changed line, old and new, is in `corrections/`.
- **The four corrections that matter most:**
  1. "Proven on real silicon": the board test's own result file says it did not pass.
  2. "10/10 invariants proven": the result file says 9 of 10.
  3. "5.2 minutes of memory": that is a calculated leak rate, not a tested memory.
  4. The three late results (memory, screen pointing, thinking time) and the paid-run plan were described as proven. They are not.

## The 20 corrections

| # | Where in the report | What it said | What the result files show | What it says now |
|---|---|---|---|---|
| 1 | Top box, third point | "Verified live desktop and real-hardware silicon": 5.2 minutes of memory, 100% on unseen mouse commands, learning verified on the real board | The speed was measured on an untrained network. "5.2 minutes" is a calculated leak rate. The mouse test is 7 phrases that each contain a direction word it was trained on. The board test's own file says `"passed": false` | Says what each number measures, and that the board experiment did not pass its own marks |
| 2 | Section 1 and the diagram | "65 seconds to 5.2 minutes hold times" | Calculated from how slowly idle capacitors leak. No test in the repository stores something and reads it back minutes later | "Computed resting time constants, not a measured memory span", with a pointer to the one recall test (48% right with no gap, 9% after 40 seconds) |
| 3 | Section 1 and one table row | "64-bit memory removes an 88% error" | That error belongs to a number format the design does not use. Ordinary precision was already accurate to about 0.0005 V over 10 minutes | Adds that sentence |
| 4 | Section 1 | "Two gates is the exact physical optimum" | Single-seed comparisons only. Four gates scored 0.009 worse than two gates alone and 0.012 worse than two gates with the memory part. Both differences are smaller than the run-to-run wobble (0.015) | "The better-supported choice here, not a proven optimum" |
| 5 | Top box, first point | The memory part "boosted" the score | The memory part adds 0.002. The gain comes from the second gate | Adds that |
| 6 | Top box, second point | "95.4% of the gap", "zero softmax attention" | The same-size standard model still scores better (1.101 against 1.203) and trains in 5.6 minutes against 54.7. The screen test does use softmax attention | Adds both facts. "Smashed down to" becomes "reached" |
| 7 | Section 1 | "Eliminating catastrophic forgetting" | The frozen parts cannot change, by design. Behaviour was only measured on a toy task, where one earlier skill got 16% worse | Says that |
| 8 | Section 2 heading | "Final working architecture diagram" | The parts were tested separately. The reference program is an untrained skeleton with no text, screen, mouse or board wired in | "Target architecture diagram", with a note saying so |
| 9 | Table 3.2, two jobs at once | "86 live learning updates, 17 a second" | Practice updates on random numbers, on an untrained network. Where learning really happened, one update took 0.48 seconds | Says so. Status becomes "PASS (scheduling only)" |
| 10 | Table 3.2, wire organ | "1 kHz wire organ, 100% and 98.4%" | Simulated tones, no real wire. One frame took half the time available | Adds both. Status becomes "PASS (simulation)" |
| 11 | Table 3.2, board loop | "PROVEN ON REAL SILICON". A detector told a real change (+0.48) from noise (−0.34) | The file says `"passed": false`. The detector values in the file are 0.028 for the real change and 0.043 for noise, and it fired on neither. The error fell 44% against a 50% mark. The "rewiring" is done inside the PC program | "NOT PASSED", with the file's numbers. Keeps what did work: 708 of 708 messages with the real board |
| 12 | Table 3.2, living shell | "10/10 INVARIANTS PROVEN" | The file says 9 of 10. The sleep gate failed both times, and the first new part was frozen anyway | "9/10 CHECKS PASSED", naming the failed check |
| 13 | Table 3.2, LFM3-taught answers and mouse | "100%" | It recited the 48 pairs it was trained on. On 6 new questions it got none right, in the same file. The mouse test is 7 phrases and 5 fixed arrows. An earlier version failed | Adds all of it. Status becomes "PASS on trained items only" |
| 14 | Table 3.2, vision | "Strong motion and position feeler" | On a moving target it did worse than the simplest method, finding the bright spot (0.241 against 0.228). The file says `"all_passed": false` | "NOT PASSED", with the numbers |
| 15 | Table 3.2, self-test | "ALL PASS" | An untrained network. It checks structure and speed, not any task | "PASS (structure and speed only)" |
| 16 | Table 3.3, word-pieces | "GAME-CHANGER: beats both GRUs" | With the same amount of practice it is behind both GRUs and the Transformer. It passed the GRUs only after 1.5 to 1.8 times more practice | "A real gain over character input, not yet a win over the baselines" |
| 17 | Table 3.3, memory game | "17% at 12 seconds, 9% at 40 seconds", and a "curriculum rule" for the paid run | Left out: under half right with no gap at all, and 6% at 24 seconds. The version that practised long gaps did worse. The version these numbers come from was never run without the memory part | All the numbers, "a weak but real effect", and the curriculum result marked as negative |
| 18 | Table 3.3, screen pointing | "PROVEN DESKTOP VISION PATH", the brain stays "100% pure circuit" | LFM3 reads the screen. A standard attention layer finds the button. The windows are made-up ones with four buttons. A hit counts in a box 15% larger than the button | Says so. "A first step on the 'LFM3 sees, circuit moves' route" |
| 19 | Table 3.3, thinking time | "UNIQUE CIRCUIT SUPERPOWER PROVEN" | The puzzle stays switched on although the test is described as silent. All 288 puzzles were practised. The 3-step puzzles are ahead of the 2-step ones at the start | Says what it shows (an output that takes 40 to 60 thousandths of a second to settle) and what it does not |
| 20 | Section 5, the paid-run plan | "Final blueprint", built on results that are "all proven" | It rests on rows 16 to 18. Short-then-long practice did worse where it was tried. No training text of the size the tiers need has been prepared or tried | "Proposed plan: not yet tested", with a point on what is not known. "Tier 2 Recommended Foundational Assistant" becomes "Tier 2" |

## What I left alone

- **The language scores (table 3.1).** Every row that has a result file matches it. The two-gate result, the champion's score, its speed and its memory use all stand.
- **The design description and the diagram,** apart from the points above. They describe the intended design, and the report now says so.
- **The other agent's style** in the parts I did not touch. I corrected facts, not tone. Words such as "breakthrough" are still there.

## The same statements in three other pages

On 5 December (commit `595ad1d`) the same statements were added to three more pages. They are corrected there too, from the same result files. The table shows which rows of the table above apply to each place. The words in quotation marks are from the first published versions.

| Page | Where | Rows of the table above that apply |
|---|---|---|
| `README.md` (the repository's front page) | The row "Circuit-Native CMOS + High-Z Core & Living Shell (`exp/`, Exp 0–13)", first marked "PASS (full blueprint + real ULX3S HW)" | 2, 7, 9, 10, 11, 13, 16, 18, 19, 20 |
| `EVIDENCE.md` | The rows for Exp 2 to Exp 13 | Exp 6 "5.2 min p99 hold": 2. Exp 10 "PASS (beats 33M 2L GRU)": 16. Exp 2 and 5 "PASS": 12, 15. Exp 7 "PASS (3/3)": 3, 9, 10. Exp 8 "PASS (real silicon)", with the detector values −0.3415 and +0.4820: 11. Exp 9 and 4B "PASS": 13. Exp 3 and 12: 14, 18. Exp 11 and 13 "PASS": 17, 19 |
| `exp/README.md` | Section 2, first headed "Physics Guardrails & Engineering Rules (Verified by Experiment)" | Guardrail 4 "the physical optimum": 4. Guardrail 5: 2, 3, 17. Guardrail 6 "beating BOTH": 16. Guardrail 7: 7, 9. Guardrail 8, where the detector was said to reject real board noise at −0.3415: 11, 12. Guardrail 9: 13, 17, 20. Guardrail 10: 10, 11, 14, 18, 19 |

What changed on each page:

- **The front page.** The row's status went from "PASS" to "MIXED". The row now separates what holds (the language scores, the speed of an untrained network, the 708 of 708 messages exchanged with the board) from what does not hold as first stated.
- **The evidence page.** Eight rows now give the values in the result files, with verdicts to match. The board test reads "FAIL". The living shell reads "9/10". The pure-circuit vision test reads "FAIL".
- **`exp/README.md`.** The word "verified" was taken out of the opening line. The verdicts of guardrails 4 to 10 were rewritten, and four descriptions in the list of experiments were corrected. Guardrails 1 to 3 are unchanged, because their scores match the result files.

One older line on the front page also got a sentence. The language row says the locked circuit closed "156.9–158.8%" of the gap to a standard model (a GRU). That GRU reused a setting chosen at the smaller pilot size, as the row itself notes. The project's own later and stronger baseline (`runs/phase0_strong_baselines.json`) scores 1.101 at the same size and beats the circuit, which then closes about 91 to 92% of the gap (88% for the smaller pilot). The front page and the evidence page now say so. The locked pass marks stand as they were recorded.

## Stronger evidence on memory

My own memory test on the re-run champion is stronger evidence against "5.2 minutes of memory" than the result files the corrections cite. The capacitors hold their charge, but the model cannot use it after a pause of more than a few seconds. It is in section 5b of [the verification report](01_verification_2026-12-04.md), with the code and raw results in [`verification/`](../verification/).

## Where everything is

- **The corrected report:** [`reports/FINAL_CIRCUIT_ARCHITECTURE.md`](../../reports/FINAL_CIRCUIT_ARCHITECTURE.md). Its section 6 lists every change.
- **Every changed line, old and new:** [`corrections/corrections.diff`](../corrections/corrections.diff) for the report, and [`corrections/other_pages.diff`](../corrections/other_pages.diff) for the three other pages.
- **The scripts that make the corrections:** `corrections/apply_corrections.py` for the report, and `corrections/apply_page_corrections.py` for the three other pages. Each takes the first published version from the repository's history and applies the corrections listed inside it. Each can also confirm that the page in the repository is exactly the result. The commands are in the [README of this folder](../README.md).
- **The evidence behind each correction:** sections 2, 2b and 2c of [the verification report](01_verification_2026-12-04.md).
- **The first published versions:** in the repository's history, at commit `ff2ffb9` for the report and commit `595ad1d` for the front page, the evidence page and `exp/README.md`.
