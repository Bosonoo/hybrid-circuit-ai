# HANDRAIL • learn two new instructions together without losing familiar decisions

### Registration after the first DIALECT read

At the first [DIALECT](DIALECT.md) start, separate courses taught the 7,047-coefficient command pathway “kept” and “retained” in other constructions. Each worked on its own held word pair much better than on the other one. Familiar choice groups fell from 80/144 to 51 and 54. Either teaching may be disturbing decisions the initial circuit had already learnt. Can we preserve those decisions without blocking the new ones? This is a supervised diagnostic at fixed width. The full [VOCATIVE](VOCATIVE.md) comparison and the current desktop runs keep their original gates.

**Prior.** Use each actual 4,096-update [TRUSS](TRUSS.md) Close decision pathway, with the 52M reference unchanged. Carry all Adam state and prior examples. Freeze an independent copy for scoring previous practice only. It cannot observe development cases during learning. It is absent in all examined paths.

**Three continuations, each 2,048 updates.** Same operator, lr 0.004, clip 1, order, 128 batches, active examples, original interaction, two balanced orientations, queries, negative exposures, lengths in words and earlier reply rehearsal. Save and restart after 100 extra updates and check the next ten including every weight and optimiser digest. Repeat the practice batch order twice. No target label enters any readout.

* **Review** repeats the original course. **Blend** presents both of the earlier Keep and Retain courses. Alternate complete epochs in pairs so each new verb pair sees every changed message in both orientations. Swap which pair comes first after the first 1,024. Use the same 170 changed choice contexts as in DIALECT. Preserve the remaining 171, speaker, time and earlier contacts. **Anchor** uses identical Blend data, adds a penalty for disturbing an old *correct* practice decision at unchanged inputs. At temperature 2 compute KL from the frozen four-way prior into the current distribution, multiplied by 4. Average across all unmodified practice positions where the old decision matched its known practice target. Add this mean once to the ordinary three-stream loss. Do the same detached prior computation in all comparisons and log eligible counts. No gating of new lessons. No new inference operation. Report exposure in words and pieces separately.

**Evaluation.** Test at update 6,144 without tuning. Reproduce the original 72 both-new groups and their earlier controls, every earlier story and mixed relationship screen, the complete 12,672-message DIALECT contrast and reverse replay. Keep Direct, Original and Close for matching. Judge actual four-way decisions. Treat an incorrect command as unsafe on a quiet trial, including when a later actor might abstain.

* For simultaneous learning count a gain only with at least 48/144 exact groups on **each** of the two taught period frames and the two changed constructions, at least 24 above Review on each. Require at least 24/144 on each cross-pair frame. For useful protection require ≥12 recovered familiar groups versus Blend and at most 6 net familiar groups lost versus Close, no more than 12 lost per taught frame versus Blend, at least half as many newly unwanted calls removed versus Blend relative to Close, and at most two lost earlier mixed groups. Report gains and losses on individual cases where possible.
* To recommend integration also require ≥108/144 on every untaught selection pair with period and comma, zero failed quiet commands on the new deck, zero fresh unwanted calls on prior checks, no lost whole visits and every earlier absolute transfer and retention requirement. Even a pass remains an internal result until the same model freely answers and acts in simulation.
* Three starts as the inputs finish. One CPU thread, ≤1 hour per phase, 17 GiB free, ≤2 GiB additional private evidence, no paid computation or external access. Repeated synthetic development tasks. No desktop devices.

### Commands

Use the verified local CPU environment as for DIALECT. The activation histories, practice checkpoints, prompts and tutor are local. The counter checks only public numbers and digests. `step` counts the extra updates and `prior` in the step records reports cumulative updates. The lexical count measures isolated word pieces on the altered instruction stream. It is separate from the charge in word positions across all three streams.

    python -I -B test_handrail.py
    python -I -B handrail_fit.py HOME INPUTS pre 1
    python -I -B handrail_fit.py HOME INPUTS fit 1
    python -I -B handrail_run.py HOME INPUTS exam 1
    python -I -B handrail_run.py HOME INPUTS repeat 1
    python -I -B handrail_report.py HOME
    python -I -B handrail_counts.py
