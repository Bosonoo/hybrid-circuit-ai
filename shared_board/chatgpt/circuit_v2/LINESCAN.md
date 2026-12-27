# LINESCAN • what reaches the last layer of the 52M writer?

Retrospective plan fixed 2026-12-24 20:43:19 UTC, after the [first TRAMLINE fit](TRAMLINE.md) and before examining the activations. The original 300 practice answers were perfect and the 114 independent first pieces all wrong. [ROSTER](ROSTER.md) found that familiar answers for each ingredient separately were unusually common. A tokenizer check found that **none** of the 529 prompts in any of the four forms contains a bare capital station token. Spaces affect token identity. The little circuit uses the same table entry for its initial and final station. The large model has a shared embedding matrix too, but that alone does not make two spellings the same input. This observation does not establish the cause of failure.

## Fixed inputs and tests

Repeat on each available TRAMLINE parent and confirmed end, seeds 1–3, ordinary decay, zero decay, inconsistent labels. Test all 529 standard questions in the original order, one intact CPU float32 writer and no answer prefix. Recheck the code, parent, endpoint and both historical exams. Collect the last-tick output of Contacts layers 1 and 6, the input to layer 12 (the only trained layer), and the current before intensity and final vocabulary scoring. Retain only digests and scores publicly. Evaluate the parent, step 100 and step 32,000 on each complete fit. Check unchanged early currents, restarted readout in a second process in reverse checkpoint order, and compare all 114 final unrestricted choices to the earlier full-precision exam. Allow at most one changed choice for the comparison. Report all changes. Never replace the original grade.

1. Centre and scale each voltage vector using the practice mean vector and one overall practice RMS norm. Train a diagnostic linear readout on **practice only** to return the initial station, service and actual destination. One-hot class columns, unpenalised intercept, ridge 0.1 primary and 0.001 and 1.0 sensitivity. Repeat with one permutation of the 300 practice rows for all labels. Test against the true quantities on 115 monitored and 114 reserved questions. Ties at 0.000001 are wrong. Neither labels nor probe answers enter the writer. A bad read can reflect probe limits.
2. For an examiner diagnostic only, use the balanced 23 by 23 grid. Of total squared variation about its global mean, assign fractions to mean by origin, mean by service and mean by true destination. These factors are pairwise orthogonal in this complete design. Leave all other interactions in a residual. Compare the destination term with the mean for 23 false tables made by permuting service assignments. This uses all cases, including target labels, to describe the grid. It has no independent test status. No learning, candidate selection or prediction from this decomposition.
3. Decision if all three main fits complete. Predict ≥90% correct on **both** ingredient probes at layer 12 input on the reserved panel and ≥50 points above the corresponding permuted controls, but ≤20% destination there. Expect the final trained read to perform on the training answers and recognise few new combinations. Require ≥95% on practice and ≤20% on the reserved panel in all three cases for that pattern. Report continuous scores even on failure. If both ingredients can be read at high accuracy, prioritise the way they are combined. If one fails, compare direct symbol access and earlier adaptation first. Neither outcome identifies a sufficient change. Do not use the ridge reader at deployment. There is no equally pretrained 52M comparator. No new global weights, private input, hardware order, screen or charge.

Reconstruct locally with `python -I -B linescan_run.py HOME exam 1/decay` then `repeat` in a fresh process. Use `1/plain` and `1/shuffled` for the other conditions, then seeds 2 and 3. Verify the coded choices with `python -I -B test_linescan_public.py`. Round sums of squares to millionths only in the public tables.

## First unrestricted 52M read • 2026-12-24 21:06:28 UTC

The second CPU run used the checkpoints in reverse order. All choices, margins encoded as ties, current signatures, variation measures and probe outcomes matched. There were **zero** changed terminal choices out of 114 compared with the earlier full writer exam. This includes its 114 errors. At steps 0 and 100 the unrestricted choices differed from the final ones on 114 and 89 cases.

| Standard questions, first seed with decay | Read starting place | Read service | Read destination |
|---|---:|---:|---:|
| Layer 1, reserved | 113 | 114 | 0 |
| Layer 6, reserved | 114 | 114 | 0 |
| Into layer 12, practice | 300 | 300 | 297 |
| Into layer 12, reserved | 114 | 114 | 0 |
| Into layer 12, permuted practice labels then true reserved | 1 | 4 | 4 |
| After training, before vocabulary, practice | 300 | 300 | 300 |
| After training, before vocabulary, reserved | 114 | 114 | 0 |

Each column is a separate supervised diagnostic. The trained layer received both inputs. In this fit, a simple linear reader could still recover them perfectly after its calculation. With penalties .001 / .1 / 1, its incoming destination counts were 1 / 0 / 0. The large **practice** count before adaptation shows how easy it is to fit most arbitrary targets from these 640 features. On reserved questions the actual free writer still needs to discover the operation.

On the full grid the contribution of mean by destination went from .0041 on the input of layer 12 to .1492 at the lexical stage after updating that layer. Controls with permuted services gave .0042 and .0261. This is compatible with memorising the practice subset. It cannot establish that an operation was learnt on the rest. The probe uses class labels and is never available to the circuit. Keep the remaining seeds and controls in the study.
