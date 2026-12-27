# TOPSAIL • which words should decide whether to speak?

## Decision before fitting

On replayed WORDBRIDGE histories [CORKBOARD](CORKBOARD.md) changed one part of the owner's question at a time. Replacing the lead lost 38 / 63 / 31 whole groups. Restoring just the lead rescued a net 9 / 14 / 8, with most of the other errors still present. For the two **known** destinations alone, changing just the lead cost 2 / 7 / −1. The direction to repeat a word even when there is no known path, the subject and the decision to say nothing can part company. The WATCHWORD examinations are still running at registration. Initial, unconfirmed starts have poor results on withdrawals despite very low practice error.

### One change to the mixing floor

* Keep the same 52M writer, LOOM word view, QUILT clock, old lexical competition, path response and previous subject. Begin at all three QUILT electric and GRU starts, including failures. On each owner message use the existing left and right word sweeps. A local contact contains the recurrent state from both directions at that word. No label, suffix detector or punctuation split decides what to do. Let each of the eight possible operations send a weighted mean of its local evidence to the decision **before** the spelling, addressing and path checks are applied. An additional zero output projection gives exactly the previous decisions at initialisation.
* **Shared** sees eight learned distributions over the words and uses their mean as one set of positions for all operations. **Separate** keeps the distributions distinct for each operation. They see identical messages and updates, with identical parameters, activation dimensions and computation of both candidate returns. The previous address decision still has its own reader. The new currents are consumed within this turn. Keep no extra persistent state. Both contenders learn the original attention, stopping and task components too. Compare with the unchanged parent. In a diagnostic on Separate, exchange the new reading rule for Shared on the same weights. A difference under this intervention is evidence that the model actually uses the additional selectivity. It is not a score obtained in ordinary use.
* Give both the same wider vocabulary of possible owner instructions, including clauses before and after the task, unfamiliar names in a repeated word exercise, ordinary refusals and positive and withdrawn requests that contain exactly the same words in a different order. Mix 64 original QUILT lessons, 80 earlier WATCHWORD additions and 64 new requests per batch, 256 batches shuffled four times. Keep the movement of the hands, prose and earlier weights outside the changing set. Adam .0015, clipping 1, 1,024 updates, same cost for task, address and evidence, no fit to any exam or prior assistant ratings. No inference supervision. Preserve a full 100 → 110 reload, frozen parent parity, fresh reversed replay and checks on earlier skills. Use one local CPU thread, <3,600 seconds per fit or exam, ≥17 GiB free, $0 paid, no real device. Stop on loss of numerical parity or a resource breach.
* Use the existing 360 groups in QUILT, the 96 paired WORDBRIDGE groups with recombined or new wording, and 48 complete opposed pairs on WATCHWORD. Add a fresh test with 48 new worlds, two possible subjects in each, and a second request that reverses the first. In the new test put the target and intended operation in separate phrases. Contrast a familiar operation under different introductions with a different operation under the same words of introduction. Include an actual withdrawal and the corresponding non-withdrawal. Require both wordings of both operations, the permission contrast and the right facts for both subjects. A full group also requires quiet receipt of the account and unchanged memory on withdrawal. Freeze all wording by digest before any updates. Disclose overlap with earlier practice separately. The old tasks are development sets.
* Primary change for Separate versus Shared is ≥6 extra full new groups, with at least 24/48 for Separate, no more unwanted responses on the new exam or WATCHWORD, and ≤8 losses in **total** earlier QUILT groups. Require it on all three electrical starts. For adoption also require the previous QUILT gate, ≥36/48 WATCHWORD pairs, ≥72/96 new-wording WORDBRIDGE groups, no unwanted replies on any cancellation and no state changes on withdrawals. Keep all opening errors, wrong and missed operations, failures on absent information and newly spoiled groups. Report matched GRU comparisons separately.
* An internal score is not a spoken result. Test the prespecified Separate authors in the existing REED simulator and longer conversation only if at least two electrical starts meet the original QUILT admission minima, and **each** has ≤24 earlier withdrawal replies of 480, ≥48 plain WATCHWORD successes of 96 and ≥12 new groups. No rescue by substituting Shared. Earlier acceptance gates still stand. Do not promote an unsafe author. Use three starts even if one is weak.
* I expect the additional paired language practice to improve both arms. I expect Separate to find more old commands embedded in a new question. I am less confident it will resolve a refusal expressed using the same words as permission. A tie favours the simpler shared reading rule and neither result measures unrestricted conversation.

## Outcome • all three starts and both readers

All twelve 1,024-step fits verified, including 100→110 restart and two complete test orders. Separate did **not** qualify for the simulator or the longer conversations. My prediction that it would find more requests was partly right about individual choices but wrong about complete sets. Each of 48 groups requires seven decisions for each of two subjects. A failure anywhere costs the whole group.

| Counts | Electrical 1 / 2 / 3 | GRU 1 / 2 / 3 |
|---|---|---|
| Groups before new practice | 1 / 0 / 0 | 1 / 2 / 0 |
| Shared | 6 / 6 / 6 | 4 / 10 / 9 |
| Separate | 6 / 5 / 5 | 3 / 13 / 9 |
| Separate single requests, of 480 | 298 / 321 / 299 | 290 / 343 / 359 |
| Wrongly active on 192 withdrawals | 16 / 39 / 14 | 44 / 26 / 7 |
| Wrongly active on 480 earlier withdrawals | 0 / 49 / 54 | 16 / 62 / 26 |
| Earlier QUILT groups, of 360 | 197 / 185 / 232 | 196 / 183 / 209 |
| Previous WATCHWORD pairs, of 48 | 16 / 9 / 16 | 9 / 14 / 18 |
| New WORDBRIDGE wording, of 96 | 33 / 9 / 30 | 24 / 16 / 15 |

[Decision](metrics/topsail_decision_001.csv) · [individual commands](metrics/topsail_summary_001.csv) · [earlier checks](metrics/topsail_retention_001.csv) · [changes](metrics/topsail_contrast_001.csv). Returning Separate to the mean on the same weights produced 4 / 2 / 2 electrical groups. This intervention alone would have overstated the case. The equally trained Shared comparison matched or beat Separate.

### Further breakdown after the result

On the first four questions of each account, before contradictory clauses, the electrical Separate fits selected the right target in **564 of 576** holder questions and **566 of 576** place questions. Their correct decisions were **536 vs 292**. On 150 place questions they chose to give the person instead. “Where are they keeping it now?” succeeded 84/96 times. “What's the name of its current location?” succeeded 18/96 times, with 56 person decisions. The preceding topic lines, words and worlds can differ between these groups. There are only six formulations repeated over two subjects, eight accounts and three runs. No causal claim about the word “name” alone. [Per-wording counts](metrics/topsail_roles_001.csv). The independent [STANDDOWN](STANDDOWN.md) course tests a later change of mind.

    python -I -B test_topsail.py
    python -I -B topsail_cases.py
    python -I -B topsail_fit.py INPUTS check 1 2 3
    python -I -B topsail_fit.py INPUTS pre 1 2 3
    python -I -B topsail_fit.py INPUTS fit 1 2 3
    python -I -B topsail_measure.py INPUTS exam 1 2 3
    python -I -B topsail_measure.py INPUTS repeat 1 2 3
    python -I -B topsail_measure.py INPUTS grade 1 2 3
    python -I -B topsail_counts.py
    python -I -B topsail_breaks.py write
    python -I -B topsail_breaks.py

Use the same CPU and vocabulary environment as the QUILT starts with all math libraries at one thread. All language and keyboard claims require a separate live test. These trials end at the internal answer.
