# REMNANTR • a frozen writer with a longer rolling record

[The position audit](REMNANT.md) found no direct original worker or tool contacts by the time the writer had finished reading the long-story request. These 72 cases and the first Whole writer have already been examined. This is a new intervention, not a blind final test. All original BRIAR and SCENECHECK gates stay intact.

## Locked intervention

Use the exact BRIAR **Whole** endpoints at update 1,024 of seeds 1–3. Keep the unmodified weights, live numerical transition, 4,096 output logits, legal mask, requests, 2,048-piece maximum, fixed draws, earlier exams and ban on supplied answers. Evaluate the original versus expanded record. No new training, second network, transcript or new retrieval rule in the primary condition. Every row is written inside the transition. These are separate copies for measurement.

* **Base**. Recheck the exact original BRIAR answers and repeat receipts. 52,464,160 weights and 28,197 live numbers.
* **Covered**. Increase rolling depth from 32 to 128 rows. At the read hide every contact older than the most recent 32. Use the original arithmetic layout. Match every actual chosen and blocked piece including stops with the base, every earlier answer and the original route choices. This tests the 46,629-value layout alone. A mismatch invalidates the technical check. A larger bank increases state and computational work even with zero added parameters.
* **Long**. Open the earlier 96 positions using the original learned reading rule. RIVET and the request decay stay unchanged. Record all actual branch outcomes unaided. Preserve the vocabulary, preceding speaker and stoppage convention.
* **Shift**. Same as Long, except displace the spelling values among the older accessible contacts by half a turn (floor of count/2). Leave their key, delay and eligibility and each of the newest 32 unchanged. Do not move an empty row into a live one, move the recent contacts or affect future storage directly. A deterministic negative control over the same count and set of spelling values. Changing the outputs could alter later state indirectly.

For both larger reads the keys and strengths still compete with each other through the same network. In a single-tick call there may be 129 positions including the current input, of which at most 128 can be live. Every condition uses the original observable requests, with separate continuous histories for write and cancellation. No hints for selecting relevant memories. No output constraints beyond those already used for the original exam. The 128 slots can help or hurt both the initial answer and the later decisions.

## Scores

Run CAMPFIRE and BRIAR New with Alone as a separate writing check. Twelve opposite pairs per panel. Keep the original task-specific answer normalisation, actor, object, verb, effect order, story, earlier-visit and unsolicited-response definitions. Measure both repairs and spoils, repeated decisions, wrong actor, late self-chosen name, silence, raw blocked choices and full interactions. Include all 96 old cases, 192 earlier visits and 114 independent route prompts. Keep the old and ordinary probes on the same parameters. Verify final parameter and program digests, the multi-step replay and reverse visitation order in a new process. No GRU with comparable pretraining exists.

An access effect requires at least **6 additional tool answers of 24** over both Base and Shift on New, with no loss versus Base on CAMPFIRE, in every seed. This alone cannot promote a writer. A writing improvement requires **at least three more formed, grounded stories** per 24 than both Base and Shift on New, no loss versus Base on CAMPFIRE, two more complete combined visits on New, at most three lost earlier complete visits, at most two percentage points lost on each old 24-case check, and no extra unwanted replies on any paired panel. Require all three seeds, report each. Count the original BRIAR gates separately. A failed access comparison does not imply that no longer storage could ever work. A reader trained with fewer contributors might need to learn how to retrieve selectively.

I expect a few more correct words or more words copied from the setup. I doubt the strict access or writing gains. I expect some older answers to deteriorate. This measures an intervention on one trained memory, not a comparison with larger training. Keep one hour per local exam per fit, 17 GiB free on the trial volume, original thermal limit and 6.5 GiB of active GPU allocations. Pilot on seed 1. Unrun fits and technical failures stay visible. No new paid jobs.

## Running the comparison

Use the BRIAR environment and material-free reading test first. Set CIRCUIT_V2_HOME to the study volume for all local runs. After full BRIAR checks for a seed, run both following evaluation commands in separate processes. Then substitute seeds 2 and 3.

```
python -I -B test_remnantr.py
python -I -B remnantr_read.py INPUTS TRIALS exam 1/whole
python -I -B remnantr_read.py INPUTS TRIALS repeat 1/whole
python -I -B remnantr_scores.py INPUTS TRIALS
python -I -B test_remnantr_public.py
```

A local I/O alternative is `python -I -B study_buffer.py INPUTS TRIALS remnantr 1/whole` for both processes. The buffer is immutable, verified against the training receipt and fully checked again on loading each fresh writer. No live state passes between processes.

On a 52,464,160-parameter untrained local control with deliberately nonzero coupling, the 32-contact trajectory was identical after expanding and masking, including reset and role changes. The open and displaced reads produced different logits after the older contacts came into play. All live counts from 0 through 128 passed the displacement test. These are implementation checks only.
