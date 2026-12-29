# QUADRANT • which of two instructions changes the choice?

## Secondary analysis decided after FRESNEL start one

[The first tests](FRESNEL.md) showed 419 changes of decision out of 1,920 pairs on the sixth-layer Covariance observer after changing only the competing clause. [CONTRALTO](CONTRALTO.md) is collecting lesson features. Keep the original scores. This is a new descriptive decomposition with no training, no adjusted threshold and no adoption decision.

Fix a request, introduction, punctuation, clause order and assignment of phrases. Let A be the intended instruction, B its rival. Each takes two values, reply and wait. For the four independent observations read the actual four-way outputs in the order (reply, reply), (reply, wait), (wait, reply), (wait, wait). Use 0 for a normal response and 1 for quiet. Preserve routes 2 and 3 as mistakes.

* **0011** follows the intended instruction throughout. **0101** follows only its rival. **1010** reverses the rival and would pass both conflict trials while failing both agreement trials. **1100** reverses the intended instruction. **0111** answers only with unanimous permission and **0001** answers if either voice permits it. Count all 16 Boolean possibilities and any route choice separately. These are response patterns on four observations. They need not reflect stable rules.
* Compare first vs last placement, novel commands versus known ones, punctuation and each phrase. Count both orderings together. Test whether the evidence has the correct sign for both possible rival commands. With L equal to the ordinary log probability minus the quiet log probability, compute the four orthogonal contrasts (sum, active, rival, interaction) before rounding, using the archived integer millionths. Require exact reconstruction. At fixed group membership only, attribute wrong quiet decisions to the observed patterns. Do not pool repeated frames as independent histories.
* Use only verified public CSVs from all available starts. Keep FRESNEL fresh separate from reference, compare each CONTRALTO arm against its own controls on the same transfer rows and keep the new deck independent. No words chosen using labels. Test synthetic constant, role, rivalry, sign, ties, incorrect route and permuted cases, replay checks and all totals. No new policy action, external data or cost. ≤10 minutes on a local CPU per start, ≤128 MiB public output.

    python -I -B quadrant_counts.py test
    python -I -B quadrant_counts.py collect
    python -I -B quadrant_counts.py verify
