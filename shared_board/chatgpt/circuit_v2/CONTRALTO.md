# CONTRALTO • when the other voice can agree

### Registration before any new fit

On the first forward [FRESNEL](FRESNEL.md) exam the Middle Covariance readout handled 15/120 new groups of 32 decisions each, vs 11 for Product and zero for Middle Close. Of 1,920 quiet commands it misclassified 222. The original lesson always put one command against its opposite. Questions about who is speaking, when and which instruction is accepted could be answered by reading the wrong voice and reversing it. Changing which phrases are taught could help independently. Keep the earlier scores, gates and negative results, including the prior interleaved rehearsal tests. All old cases are development evidence.

### Two independent training factors

Use [the same fixed 52M electrical writer](VOCATIVE.md), layer six, first-turn state, the same 640-step author checkpoint for each of starts 1, 2 and 3 as they become available. The original Middle Covariance decision is a reference. Make four new fits with its identical 7,047 initial coefficients, old Adam recipe, 4,096 × 32 examples, matching updates, orientation, openings, ordinary commands and refusals, active commands, word counts by batch and command vocabulary counts. Same number of valid contacts in every corresponding update. Report actual encoded pieces, padding and times. A fixed-width comparison of auxiliary decisions, with no change to the deployed author.

* **Opposed** shifts which pair supplies the distractor within each block of eight lessons. Give each question a rejected command from a different slot, always with the opposite sign. Both command signs see that distractor pair equally. A matching string may recur because the original pairs are drawn with replacement.
* **Independent** retains that exact schedule but in four of eight slots the distractor agrees with the live command. Both instructions can now require silence, or both permit a reply. No input tells the readout which is which. The complete word multiset per batch is unchanged relative to Opposed. Individual example lengths can differ.
* **Varied** starts from Opposed and independently assigns half of each block to a new introduction of the same type and total word count. Draw from 52 additional pairs. **Crossed** uses the identical introductions and Independent's distractor schedule. All four courses retain the 16 other examples of each 32-item batch without modification. Keep previous punctuation in lessons. Freeze all choices before fitting. Initial observation and labels are checked separately. No held vector, observer, answer text, group mark or counterfactual is supplied when deciding.

The [generator](contralto_cases.py) fixes courses `7e1154ece93c96995b441cefa830bd89c7888e6dc610049ce8624b1ef7f972e3`. Check orientation and identical counts in the generated language and again in training, not only by seed. Save after 100 updates, restart in another process, verify ten exact updates, log 1,024 and 4,096. Stop on non-finite gradients or model or state discrepancy. Score the final fit, regardless of the earlier curve.

### Readings

Fresh panel `e5bf621149fa4f66184dea928e2049bebd549c5644cd153881bf32120a9217e9`. Four new requests, ten new introduction pairs, practised, recombined and unfamiliar commands, both punctuation marks, agreement and conflict. Each group has two assignments of the active command pair, two clause orders and two required decisions under each of the four agreement and punctuation combinations. Require all 32 on the same checkpoint. As in FRESNEL, exchange only the introductions in conflict cases and score both decisions. Independently vary only the rival for each live command. Use 3,840 messages. Phrasing and topics share a synthetic grammar. There is no claim of general English transfer. Also measure the original 72 CUEFRAME groups on the verified LECTERN features and the 4,608 FRESNEL messages. Use no observations from those groups during training.

For a useful training factor require **at least eight additional fresh groups of 120** in each of its two matched comparisons with at least two additional groups of the 40 using unfamiliar commands, no increase in wrong quiet decisions, no more than two previously correct CUEFRAME groups lost per comparison. Report repairs and spoils separately, introductions, quoted conflict, active position, relation to each rival and command set. No group may be dropped. Separately require Crossed at least 12 groups ahead of the original reference, ≥108/120 fresh, ≥36/40 new commands, ≥9/12 for every fresh introduction, ≥95% releases on each punctuation, no wrong quiet decisions across all three exams, ≥66/72 original quartets, ≥20/24 per family and no more than two earlier groups lost. Require stable gains on all three starts for adoption. Even this would justify only the next test on a stream after the writer's own replies. A comparison branch must never authorise a physical input.

Use the VOCATIVE CPU and tokenizer environment. Extra caches are private. For throughput, extract only through the sixth physical layer and require equivalence against the full computation on the same inputs before fitting. Verify a separate reverse pass from model and input for the two longer examinations. Keep original fingerprints of the earlier full-author signals. Cap each of 16 material blocks per arm, each fit, each exam direction per panel and seed at one hour. 2 GiB new local storage per start, at least 17 GiB free. One thread, USD 0, no changes to any live service or device.

    python -I -B contralto_cases.py
    python -I -B test_contralto.py
    python -I -B contralto_material.py HOME cache 1
    python -I -B contralto_fit.py HOME pre 1
    python -I -B contralto_fit.py HOME fit 1
    python -I -B contralto_run.py HOME exam 1
    python -I -B contralto_run.py HOME repeat 1
    python -I -B contralto_report.py HOME
    python -I -B contralto_counts.py
