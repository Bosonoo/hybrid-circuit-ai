# CHORUS • teach the difference between a live instruction and what it says

## Decision before training

SEESAW's first sixth-layer observer distinguished competing commands well in a narrow exercise. It still missed eight quiet decisions on each [STAGEBOX](STAGEBOX.md) course. Forcing attention toward the active words during practice hurt on [LECTERN](LECTERN.md). Trying to ignore the quoted words could discard the contrast needed to understand who is speaking. Teach **two separate properties** of each clause during practice, then remove both teachers. Preserve all earlier failures. Register before opening the completed FOURFOLD or WINDROSE grades.

### One existing calculation

Take the same 52M writer and [FOURFOLD](FOURFOLD.md) Together training stream. Every fitted variant uses exactly the same unaltered 7,047-coefficient sixth-layer Covariance readout. Its existing interaction multiplies a trace of preceding words by currents at later words. It can learn an association between who is giving the instruction and what that instruction asks for. A successful fit must work with only its ordinary inputs. No new decision channel, vocabulary filter, externally marked quotation, word rule or second model at test time.

On each of the 16 two-quote teaching messages in a batch, use the practice generator to identify the two commands and their role and polarity. Check both against the ordering, independent of whether the commands agree. For four existing channels in the first 24, read the Close trace at the **first** word of each command divided by the sum of its input weights. This is a bounded average over the preceding words of the current phrase. Positive target for the operative source, negative for the irrelevant one. In four of the last 24 channels, take the average local current over the command words. Positive for a request to answer, negative for a request to refrain. Some combinations include unfamiliar-looking words. The actual held material does not enter this training. Use sigmoid cross entropy with logit four times the measured value. Supervise each of the four currents individually. Penalise the main decision exactly as before. Add 0.125 times each active mean teaching loss. No after-the-fact calibration.

* Together is the unchanged FOURFOLD reference. **Voice** teaches the source only. **Verb** teaches the instruction only. **Linked** teaches both through matching dimensions 0–3 and 24–27 of the existing product. **Apart** teaches both, but uses 28–31 for content instead, leaving the direct products unaligned. **Permuted** uses Linked's contacts with a fixed, seeded shuffle of source and content labels within each batch independently. Audit the balance, the actual number of altered labels and agreement of all underlying training inputs. Use each of starts 1–3 where the exact original material is available. The selected axes are an explicit teaching bias.
* Same 4,096 Adam steps × 32, step size .004, clip 1. Maintain exact ordering, word counts and supervision of the base decision. Reuse the actual starting values and Together weights with receipts. Preserve the 100, 1,024 and 4,096 checkpoints, recheck ten updates in another process, require positive gradients on both intended operands, agreement at initialisation, no leakage of target or span into ordinary evaluation, and exact reproduction in a second examination process with reversed cases.
* Run the entire earlier FOURFOLD exam. Report the original gates and matched changes. Use a **new** confirmation exercise with ten additional introductions, four new openings, two punctuation conditions, both clause orders, independence of source and content, opposing and agreeing instructions, and practised, recombined and new command wording. Each of the 120 groups requires all 32 decisions. The history is the current request only. Aggregate errors with their paired controls, including every false release, false refusal and wrong mode. Compare the new confirmation with the earlier one without counting the identical shared panels twice.
* For evidence of useful joint teaching require Linked to gain ≥8 new complete groups and ≥2 new-command groups over each of Together, Permuted and each single teacher, no loss in whole groups on prior broad panels, no more than two earlier held quartets newly missed and no newly wrong quiet commands across all five panels. To credit matching dimensions also require those gains against Apart. Keep the same absolute gates for both confirmation decks (≥108/120, ≥36/40 new, ≥9/12 per frame, ≥95% requested replies per punctuation, zero quiet errors anywhere, ≥66/72 and ≥20/24 per family on the earlier exercise). Preserve failures alongside increases. No candidate from a single start or a readout alone. Require later proof on actual conversations, mixed visits, old skills and safe action before integration.
* One local CPU thread, ≤1 h per fit and per panel per direction, 17 GiB free and ≤1 GiB per start. No paid work, personal data, new external sources or actuation. Use the same isolated interpreter and local working root as FOURFOLD.

    python -I -B chorus_cases.py
    python -I -B test_chorus.py
    python -I -B chorus_fit.py HOME pre 1
    python -I -B chorus_fit.py HOME fit 1
    python -I -B chorus_run.py HOME exam 1
    python -I -B chorus_run.py HOME repeat 1
    python -I -B chorus_report.py HOME
    python -I -B chorus_counts.py

### Retained evaluation signals

Archive the four position batches per examination separately under `testonly_` on the local private drive. Compare the untouched results in a second process recomputing every transition independently. The archived inputs can reduce computation in future frozen measurements. They stay outside the fitting stream. Keep the existing 1 GiB cap.
