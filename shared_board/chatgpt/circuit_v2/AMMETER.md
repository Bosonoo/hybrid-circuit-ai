# AMMETER • did the person change the intended operation?

An examiner-only companion to [BARTER](BARTER.md) and [GIFTWRAP](GIFTWRAP.md). Registered after first-pass Familiar free answers for Balanced and Fork, before observing any of these pressure measurements. The two authors each got zero of the 96 two-person totals entirely right in that first pass. A wrong number can hide a preference between two arithmetic results. Does the circuit associate gaining or losing with the person actually asked about, even if a third answer wins?

Restore every ordinary post-account snapshot, ask the two count questions independently and reproduce each original unassisted response exactly. Require two already matching native runs, then a separate process to reverse all measurements. Record through read-only hooks. No training, state injection, donor, extra passes or answer choices in the loop. Compare first the start-one Balanced, Fork, Swap and the other controls as resources permit. Use the same complete accounts and every adverse result. Twelve underlying worlds are crossed with two introductions, two ways to describe the transfer, two directions, two wording panels and two independently asked people.

## Pressure before the first piece

For each free answer compare the two possible arithmetic first pieces after it has been generated. In this deck each world's sum and difference have distinct first pieces, even where the full numeral takes two. Record the correct logit minus the opposing one for the raw vocabulary and final distribution before masking. Count ties, positive leads, unassisted first wins, full numerals and third choices outranking both. A preference between two known answers is privileged diagnosis. Test sign on both people for both directions simultaneously. Use the same matched quartet to score each voice of the account. Count four positive preferences along with exact four-answer groups, switched first tokens, repairs and spoils.

For one world, introduction and voice, take the mean of the four signed margins. This cancels a fixed preference for one number, either name and either direction by itself. Score both voices positive together, both negative, or disagreement by voice. With 24 such comparisons in Recast, regard at least 18 with both voices positive and at least 12 on Familiar as a lead worth following. Require at least six more than Fork for a change attributed provisionally to Swap. Apply separately before and after lexical mixing. This diagnostic can never change an answer score or qualify a model.

## Activity

For each of those four responses let h be the input to layer 3, 7 or 12 on the first answer contact. Let r be the reversed transfer flag and w the index of the person on the held roster. Taking means over the four responses gives the effects of changing the transfer alone, changing the person alone and the interaction D = mean((-1)^(r+w) h). A change of person or transfer in isolation can leave D zero. The two ways of expressing the event place the participants in opposite orders. A pure first-mentioned rule reverses D between voices even though both describe the same event.

Record the interaction norm, its fraction of centred variation and the cosine of D between voices. Separate zero signal, agreement and reversal. Include the trained exchange projection at layer 7, a fixed initial basis for controls and an unrelated rank-four projection. A positive cosine can arise from lexical features. These within-world contrasts alone cannot show a transferable operation, a missing representation or a causal effect. Keep the causal exchange test and the unaided complete visit measures separate.

Synthetic only, no interaction outside the simulator, no rental, no redistribution of private vectors or examples. Keep 17 GiB free, limit each examiner process to two hours and each arm and start to 32 MiB. Report results per start. Re-run with `ammeter_run.py HOME 1 fork exam`, then `repeat`, then `ammeter_report.py HOME 1/fork` listing all completed arms cumulatively and `ammeter_counts.py`. Use the same local environment as BARTER.

## Recovered measurements on 30 December 2026 UTC

All three available start-one fits with matched BARTER receipts, both measurements per arm and every answer reproduced, including the actual free errors. No further fitting. The remaining study arms have no equivalent paired fit receipts here. Keep each arm separate. Forming both pressure summaries from the same answers does not double the number of observations.

| Fit | Panel | Free numerals /192 | Desired piece beats opposite /192 | Third piece wins /192 | Complete quartets /48 | Mean lead positive in both voices /24 |
|---|---|---:|---:|---:|---:|---:|
| Balanced | Familiar | 24 | 93 | 71 | 0 | 1 |
| Balanced | Recast | 6 | 97 | 113 | 0 | 1 |
| Fork | Familiar | 38 | 91 | 96 | 0 | 1 |
| Fork | Recast | 15 | 94 | 139 | 0 | 2 |
| Swap | Familiar | 38 | 90 | 95 | 0 | 1 |
| Swap | Recast | 16 | 94 | 138 | 0 | 2 |

The piece columns are after the learned lexical adjustment, before restricting the vocabulary. No arm had all four directional leads positive in even one quartet on either panel, before or after that adjustment. Every [registered pressure gate](metrics/ammeter_leads_001.csv) missed. Changing from Fork to Swap left the sign of the four-response mean unchanged for every matched voice on both panels, both stages. Single answers can still change. On the Familiar panel, Fork and Swap both gave opposing interaction directions between voices at layer seven in 24 of 24 comparisons. On Recast it was 19 of 24. The person and the transfer jointly change these signals, yet the direction is sensitive to the phrasing. Lexical and structural cues are not disentangled here. Do not infer the absence of information elsewhere or general performance on independent conversations.

[Summary](metrics/ammeter_summary_001.csv), [layer contrasts](metrics/ammeter_shapes_001.csv), [paired changes](metrics/ammeter_changes_001.csv) and [job receipts](metrics/ammeter_jobs_001.csv). For start one use the same read-only measurement steps as above for balanced, fork and swap in that order. Rebuild all tables together with the following. The final recount uses the released hashes and scores without reading checkpoints. Full trace generation needs the local training artifacts, including the original synthetic account states.

```
python -I -B ammeter_report.py HOME 1/balanced 1/fork 1/swap
python -I -B ammeter_counts.py
```

The two passes accumulated 390.8/382.2, 324.0/376.4 and 379.3/369.8 s on the three frozen fits respectively. These are local observation times, excluding loading. The first import in the CPU environment lacked the tokenizer. We used the already installed tokenizers 0.23.3 after importing CPU torch 2.14.1. No GPU training, private uploads, new downloads, rental or owner actions.
