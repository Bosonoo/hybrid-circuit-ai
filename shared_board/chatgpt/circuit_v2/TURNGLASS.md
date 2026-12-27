# TURNGLASS • what the repeated colour actually follows

The same two people appear with two different colours. Who owns which colour changes. So does which fact appears first. From the same state ask about each person by name. That gives eight free answers. A genuinely consistent reader must use the right colour in all eight. The test only knows the two colours when marking the answers. It cannot prompt the writer to pick from them.

## What stood out

In the end-of-instruction writer, 306 of 384 same-state question pairs produced the same known colour twice. **184 of those 306 belonged to groups where the very same word won eight times out of eight**. The answer survived both swaps. Across seven of the 24 base sets it even survived different question styles and an intervening turn, 32 replies per set. Strictly choosing the last reported colour accounts for just two complete groups. The prediction in [the registration](LEDGER.md) held. A partial tendency in mixed groups is still possible.

The same high collision rate can hide other patterns. Before colour practice, OPEN 2 produced 350 collisions. Only four groups always returned one fixed word. In 74 groups the writer followed one person's colour even when the question asked about the other person. With ordinary CALICO practice, that dropped to ten groups and the fixed-word count rose to 46. All three plain fits produced more fixed-word groups than their own parents. None produced a single group with all eight replies correct. Knowing two colour words and answering one question are weak tests of assigning those words to the right people.

|52M writer|Same twice /384|Both right /384|One fixed colour /96|Speaker or friend every time /96|First or last every time /96|Mixed valid /96|Any missing /96|
|---|---:|---:|---:|---:|---:|---:|---:|
|End of instruction, 1|306|6|46|5|2|20|23|
|OPEN 1|291|22|23|23|0|30|20|
|Plain 1|307|27|31|11|1|41|12|
|OPEN 2|350|0|4|74|0|2|16|
|Plain 2|338|21|46|10|1|35|4|
|OPEN 3|350|10|14|29|2|41|10|
|Plain 3|362|12|47|6|5|36|2|

The 96 groups cross 24 base sets with two phrasings and two delays. They are repeated observations. Here all eight right and all eight reversed each account for zero groups. Any reply outside the pair, including a failure to finish, makes the group incomplete. These are strict classifications of **outputs**. The word that wins may depend on a particular pair of names and colours, on the underlying representation or on answer preferences. This analysis cannot isolate a neural mechanism or measure available memory capacity.

## A second accounting

Write the response as +1 for colour A, −1 for B or zero for missing. Let H be +1 if the speaker owns A, O be +1 if the speaker's fact is first and Q be +1 if asked about the speaker, all −1 otherwise. Evaluate the eight orthogonal signs 1, H, O, HO, Q, HQ, OQ, HOQ on every group. For example, HO gives the first colour and HQ the actual answer. A perfect rule has sum +8 on HQ, its reversal −8. The squared sums across the eight columns add up to eight times the number of valid replies. Retain the signed sums too, since squaring loses direction. Sums in the table use H for speaker and O for order.

On the 306-collision writer, the constant term explains 3,557 of 5,368 squared units (66.3%). Restricting to all 73 entirely valid groups gives 3,276/4,672 (70.1%). The correct-person interaction accounts for 89/5,368 (1.7%) and 44/4,672 (0.94%). These are descriptive shares of signed **outputs**, not parts of electrical energy or probabilities of correct answers. The correct-person signed total over all groups was −3, close to cancellation.

[Summary](metrics/turnglass_summary_001.csv) · [contrasts](metrics/turnglass_energy_001.csv) · [source](turnglass.py) · [independent checks](test_turnglass.py)

The coded original [SWATCHBOOK](SWATCHBOOK.md), [CALICO](CALICO.md), [REDRESS](REDRESS.md) and any completed [CALICOR](CALICOR.md) runs are replayed from public results. The same parent under several labels contributes one reference only. The program asserts identical individual replies for reused sources and checks each pair count against its original examiner. `answers` hashes the signed arrays, including zeros. Rebuild after a new source report.

    python -I -B turnglass.py write
    python -I -B test_turnglass.py

No training, private model, rental or new permissions. The test exhausts all 6,561 possible ternary answer patterns, checks recovery of each one by the inverse transform and validates seven independent rules on the actual deck using order read from the rendered sentences. It cannot independently check whether the original model saw that text correctly.
