# HEADWORD

Separate knowing how to respond from knowing the answer

The first trained plain writer picked the correct broad request type on all 40 common stories via its supervised probe. The person, instrument and setting were correct only 7, 19 and 23 times. CHAPBOOK changed several things together between practice and test. Fork the input to each frozen writer, with no generated answer. Does an isolated change break the internal prediction, or was it already poor on its own lessons?

Use all three trained versions and the untouched parent, seeds 1, 2, 3. Use the first assigned practice quartet per familiar setting in the original “has” frame with the problem last. Replay its incoming language exactly through the reply boundary. Cross four interventions. Replace the two people with the reserved pair, change both assignment verbs to “carries”, change the words of the problem to the common test form, or change the story request to the common test form. Preserve the real solver, item and setting as appropriate. Test all 16 combinations × 10 settings × four assignments. Verify full substitution equals the held common prompt and zero substitution matches the fit archive. Include opposite swaps, hidden labels, integrity of activations through the final contact and an independent process replay. No optimisation, script-generated answer, additional network or opportunity to promote a writer. These are privileged internal predictions. The untouched parent's readout is initially random. USD 0, local only.

Keep the original first-seed observation separate from the confirmation. Call an isolated loss substantial at a drop of 8/40 in every seed, on both the otherwise familiar and the otherwise changed side for that writer. Also report all 320 paired interventions per factor with repairs and spoils, the change in probability and how often the winner moved in the right direction in both opposing histories. Count name and tool, joint, setting and request separately. Require 32/40 correct people and instruments and both assignments right in ≥14/20 opposing pairs to claim the corresponding practice read is strong. Predict weak inferred ownership even under exact practice. Predict the new problem wording will hurt the instrument more than the new request wording. Use this to decide whether wording alone can explain the failure. The test is downstream of full story generation results on the same deck and cannot provide a fresh writing claim.

## Recreate

Use the matching CHAPBOOK local signed writer, signed practice course and completed DUSTJACKET grade for each seed. Use the CPU environment described in TITLEPAGE. In this directory, set `CIRCUIT_V2_HOME` to the private experiment root, then for each `i` in 1, 2 and 3 and each `a` in plain, focus, contrast and original, run

```
python -I -B headword_run.py $h $i $a exam
python -I -B headword_run.py $h $i $a replay
```

`headword_scores.py` exports the signed, replayed measurements through the usual private supplement. `python -I -B test_headword_public.py --public` reconstructs the label grid, checks the complete runs against the parent manifests and recomputes the results from released head scores. The no-data fixture makes each changed problem lead to an incorrect device.

Bits 1, 2, 4 and 8 change the names, ownership verb, problem and request respectively. For a common setting and condition, cases 0/1 and 2/3 have opposite people and cases 0/3 and 2/1 have opposite tools. A preference means the correct logit exceeds its opposing assignment by over 0.0001 in *both* directions. The full head winner can be a third alternative. A group requires all four people and tools correct. `net` is lost minus gained exact hits. `mean_shift` measures probability after minus before, left at zero for joint where no joint distribution is measured. `problem_lead` is the difference in net losses on the device head across 320 paired changes. Positive favours the prediction. Scene and intent do not change within a quartet. The numeric label is never fed back. The random head is a pipeline control only.
