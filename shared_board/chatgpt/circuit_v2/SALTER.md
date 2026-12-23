# Is the earlier association still available after a question?

The timing change meant for WICKERR raises novel instructions but drops the far score to six of 96 in the first two seeds. Half of the far scenes contain “is no good” or “is ready”, both practised. Is a later question confusing the status? Does the location of the language change matter? Use only frozen coefficients from the original and varied courses, comparing links, the modified timing window and matched GRUs on seeds 1, 2, 3. Include the two pooled variants. There are no new fits or rentals. All three seeds are required. Keep 17 GiB free.

Recover all 24 worlds × 4 assignments × 4 requests in each original panel first. Check the earlier prediction and fingerprint for every full question. Repeat from the exact same statements while holding just before the question. The story, job, item and signal questions all have the same correct triplet, so no future answer needs to enter the earlier state. Compare taking only the delayed inquiry at that point with taking only the link matrix and with the full pre-question state. Separate the two far status descriptions and the two original ownership forms in a matched factorial. No artificial handoff to the deployed model. Use full accuracy, negative changes and wrong roles, and both ownership assignments. These are repeated diagnostics on known cases.

The primary diagnostic is the varied window on the far panel. Separate the two sets of 48 worlds by wording. Identify question interference only for a gain of 12/96 complete worlds on each seed using the earlier state, with at least twice as many repaired as newly wrong and three or fewer lost on familiar. Prefer an earlier inquiry over earlier links only for a ten-world advantage per seed. Also cross which of the opening, possession sentence, status and request are from far or familiar language using 16 combinations, varying one factor across eight matched contexts. Classify a factor as primary for a net loss exceeding 20% of 768 in every seed and at least 10 percentage points higher than any other factor. Do not promote a model from a diagnostic. Predict that the far status clause is the greatest problem and that ending before the request helps less than ten. Disclose the incorrect prediction if the question instead dominates. Compare true reversal and negation exploration separately and keep the WICKERR failure regardless.

## Reproduction

After completing WICKERR, run the [examiner](salter_run.py) with the private archive, seed and phase in separate processes. For example `python -I -B salter_run.py $env:CIRCUIT_V2_HOME 1 exam` then repeat with `replay`. Use all three seeds. Run `python -I -B salter_scores.py` for the numerical record and `python -I -B test_salter_public.py --public` for the independent recount. The [summary](salter_totals.py) reads 12 hexadecimal digits after the m in each hit code. Four arrangements each have job, item, signal in that order. Each digit gives the four correct-request flags using weights 1, 2, 4 and 8. Full before-and-after output fingerprints are verified against WICKERR. Factorial masks weight opening, possession, status and request by 1, 2, 4 and 8. A set bit means the far version. The part column is the parity of the world index, or -1 for both. In the ordinary far panel this separates the two wordings but also different sets of worlds. Only the factorial compares changes within the exact same world.

The reference before the question, the boundary between the report and question, the truth and the hidden swaps are laboratory information. The model cannot consult any of them for the unassisted answer. This is a test of a component with three extra practice labels, not a writer or operating-system demonstration.

## Three-seed result

All 30 frozen fits were verified. In the primary varied window comparison the reader's state after the full request fails badly on the far set. Ending the input before the question repaired **64 / 45 / 38** of 96 cases without spoiling a single far case. That is substantially larger than my prediction. The earlier state also met the familiar regression limit. Each unit needs the entire triplet on four requests. Seeds 1, 2, 3 are listed in order.

| Read | Far | Familiar | Novel |
|---|---|---|---|
| Ordinary | 6 / 6 / 11 | 87 / 92 / 88 | 67 / 51 / 64 |
| Before the question | 70 / 51 / 49 | 90 / 89 / 90 | 78 / 78 / 86 |
| Earlier inquiry only | 66 / 45 / 48 | | |
| Earlier matrix only | 7 / 6 / 12 | | |

Restoring only the inquiry recovered 60 / 40 / 37 cases and spoiled 0 / 1 / 0 on far. That clearly beat restoring only the matrix in each seed. The shorter reader with no timing window gained only 6 / −2 / 3 from stopping early on the varied course. Its pooled counterpart gained 9 / 6 / 8. The window's own pooled comparator gained 12 / 16 / 12 and the matched GRU stayed at zero. The result identifies a disturbance in one particular way of reading. It cannot rank the general reasoning abilities of the architectures.

Both the status clause and the later question matter. In the 16 matched combinations, the question cost 389 more missed cases in 768 contrasts for seed 1, against a runner-up loss of 179. In seeds 2 and 3 the status wording led with 335 and 320 against 179 and 172. My prediction of a single dominant status effect failed. Even before seeing a question, the two original halves of far yielded 36 / 37 / 46 and 34 / 14 / 3 correct of 48 each. Those halves also differ by world. See the [decisions](metrics/salter_decision_01.csv) and [panels](metrics/salter_panels_01.csv).

[CAESURA](CAESURA.md) tests a generic punctuation cue. No examiner intervention is available there. All the words must still be read. This test deliberately gives four wording routes to the same internal target, so even a perfect early reader would still need to learn when a new question actually changes the target.
