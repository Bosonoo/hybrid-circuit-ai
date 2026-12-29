# PITLIGHT • decide whether to answer before deciding how

### Motivation

In the first [SIDEWING](SIDEWING.md) recount a learned address reader attempted to follow a path on 29 of 144 requests for quiet. On 26 of those the signal for silence already beat the signal for ordinary prose. Removing both path options by hand would have left 29/72 complete groups unchanged. Real questions still need those paths.

The command contacts produce three scores before one of them branches. Write them as A (answer as author), Q (quiet) and R (use a relation). Ordinary log odds of any reply versus waiting are

    log(exp(A) + exp(R)) − Q = (A + R)/2 − Q + log(2) + log cosh((R − A)/2).

A strong preference for one method of answering can increase the **total** signal for answering even at a fixed average. This is an identity for the actual logits. It is not evidence that the method caused a wrong decision. Test removing just that last term and learning again. Let U = (A + R)/2 − Q + log(2) and H = R − A. Give the writer the same probabilities over methods conditional on answering, with a separate probability for whether to answer at all. Implement this by adding log cosh(H/2) to Q before the existing softmax. The total permitted probability is then sigmoid(U). The original three-class distribution is recovered when A = R. The split of R, the four-way winner, the memory reader, loss on the address and input streams remain unchanged. A constant change to Q alone is a relevant control for a bias toward withholding responses.

### Frozen comparison first

No fitting until the original [DUOLOGUE](DUOLOGUE.md) Equal training proof is available. Start with its exact saved reader and observe it on the same CHORUS screens. Compare unchanged, separated as above, and a **constant** addition to Q equal to the mean log cosh term over the two rehearsal and one competing command stream, using only the first full set of four 128-update passes in training order, with the final reader frozen. Use no held outcomes or labels to set it. Also preserve the original reference for MiddleCov. Count changed decisions, wrong releases, lost starts and complete groups. Check the more restrictive calculation never converts an original wait into an answer on identical input. Do not credit this check with better understanding merely for becoming quiet.

### Matched learning

Reuse ordinary Equal. Fit **Split** with the separated score above, **Practice** with the original score plus an extra 0.25 weight on binary permission cross-entropy for each of the 96 training messages per update, and **Together** with both changes. A route or author target means permitted, the original wait target alone means quiet. There is no extra target or permission bit on the input. Keep Equal's original margin consistency loss. Keep the learning scale and average of the three courses, so the added loss is 0.25 times the mean over the three streams. No hidden gate, threshold search or new parameter. Preserve all 7,047 learned parameters, initialisation, order, companion, materials and 4,096 updates in DUOLOGUE. Check activation and gradient parity with the reference when the interventions are off, nonzero gradients on both factors, and a restart at 100 with exact 101–110. Compare permitted versus withheld before and after the split as well as route and author outcomes.

* Use the untouched held observations saved independently in both earlier evaluations. Compare all four fitted conditions plus the two frozen interventions. Test the actual 4 and 6 link queries, including the other member of each pair and the later question. Require exact reference **outputs** on replay using the stored inputs. Always count wrong intentions before interpreting a response. Test both confirmation decks and broader views independently with the same success definitions as CHORUS. No access to the stored test signals from fitting. Use independent processes and reverse order for the repeat. Retain the private input records locally.
* Primary is Split versus ordinary Equal. Require at least 25% fewer quiet errors on each of the two confirmation panels with ≥4 errors removed per panel, ≥8 extra complete groups on the first and ≥4 on the second, no net loss on new commands, at most two complete earlier groups lost, no new mixed unsafe decisions and ≥95% correct go choices for both punctuation conditions on both decks. Require at least four more complete groups on each than **both** unfitted modifications to attribute a gain to learning. Compare Practice versus ordinary, Together versus Practice, and Together versus Split separately with the same transfer and safety gates. No post hoc change in which arm is primary. Report improvements and regressions even if the total worsens.
* Keep all DUOLOGUE absolute requirements including zero prohibited proposals, old stories and actual address questions. No promotion from these observations. Require three starts, continuous language history and a separate word production and simulated input test before adopting a change. No activation.
* Local CPU, no new rental, online material or personal data. One thread per process. Allow one hour per teaching condition and per examination direction, ≥17 GiB local free and ≤512 MiB new files per start. Start 1 first, 2 and 3 as the same preceding proof becomes available.

### Execution

Run in the same environment as [DUOLOGUE](DUOLOGUE.md) after its Equal training and the two CHORUS examination receipts. Save calibration, Frozen and Again before Pre. The two route examinations additionally need the original DUOLOGUE path replays. The report requires the earlier public counts too.

    python -I -B test_pitlight.py
    python -I -B pitlight_fit.py HOME INLET calibrate 1
    python -I -B pitlight_confirm.py HOME INLET frozen 1
    python -I -B pitlight_confirm.py HOME INLET again 1
    python -I -B pitlight_fit.py HOME INLET pre 1
    python -I -B pitlight_fit.py HOME INLET fit 1
    python -I -B pitlight_confirm.py HOME INLET confirm 1
    python -I -B pitlight_confirm.py HOME INLET reverse 1
    python -I -B pitlight_run.py HOME INLET exam 1
    python -I -B pitlight_run.py HOME INLET repeat 1
    python -I -B pitlight_report.py HOME
    python -I -B pitlight_counts.py
