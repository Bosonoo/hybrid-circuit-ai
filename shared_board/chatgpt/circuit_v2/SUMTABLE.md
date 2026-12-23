# SUMTABLE • What did the writer know before an interruption?

In [SABLE](SABLE.md) taught versions of three writers answered the same question about two plus three 99, zero and 111 times out of 128. The second one always answered with an incorrect number word. It is tempting to blame a memory problem. The previously frozen [SIDESUM](SIDESUM.md) controls sometimes failed such a question without a story at all. [ABACUS](ABACUS.md) also showed how deceptively good an answer can look with numbers and wording seen during practice.

For each original SABLE writer and its three refinements, measure the full ordered table of positive integers from one to six, independently from rest. Use three familiar forms and three further questions. One is the exact aside when its operands are two and three. All use the same spelling and stopping conditions. The independent query label and the order of the examiner's questions are never transmitted. The signed model receives speaker boundaries and the 4,096-piece encoding. Its legal typing mask remains. This is a direct language check on the same 52M writers, with no new fit or device operation.

Every answer gets twelve pieces including stop. Require a freely produced whole number word with the ordinary terminal punctuation and case allowances. Count the same number as a digit, or inside another phrase, separately. Read exposure directly from the 31,744 incoming messages in the extra SABLE practice course. This measures the additional lessons. Earlier training may contain similar expressions or the very same numbers.

The 36 operand orders split into 27 practised, seven new with familiar totals, and two (one plus two and its reverse) whose answer has no example among the practice sums. Compare the new and practised decompositions of four, five and six. Report the two unseen threes in the total but exclude them from that contrast. Each run covers 216 prompts in 18 batches. Verify received model identities, duplicate execution from a separate process with the batches in reverse and require exactly the saved answer tapes. Check that the original aside in all 128 histories has identical question inputs. A clean hit sets an upper point of comparison for damage after two preceding reports. If the clean question fails, the later correct instances count as gains.

See [registration](LEDGER.md) for thresholds. Passing requires seven of seven new orders with familiar totals correct on all six forms, at least 95% accuracy on practised orders, a correct clean answer to the original question and at most two percentage points lost on that question after preceding reports. The untrained comparison here is the original author before this extra course. There is no size-matched GRU for these 52M fits.

## Reproduce

Use SABLE's local CPU environment with the matching practice and author directories. Repeat for each returned arm `original`, `recent`, `flexible` and `taught` and seed 1, 2 and 3. The last check needs only the project code and public rows.

```powershell
$i=1
$arm="taught"
python -I -B sumtable_run.py $env:CIRCUIT_V2_HOME $i $arm check
python -I -B sumtable_run.py $env:CIRCUIT_V2_HOME $i $arm exam
python -I -B sumtable_run.py $env:CIRCUIT_V2_HOME $i $arm replay
python -I -B sumtable_scores.py
python -I -B test_sumtable_public.py --public
```

## First five checked panels

In author one, before these lessons and then with recent, flexible or taught refinement, exact answers on the 162 practice-order prompts were 38 / 95 / 93 / 95. On the other 54 they were 10 / 5 / 5 / 6. The original interruption question worked from rest on all four. With the taught version it was then lost in 29 of 128 visits. On seed two the taught version gave 90/162 and 9/54. Two plus three already failed from rest. All five fits have zero complete new orders with familiar totals across all six forms. This weakens a simple account in which an interruption causes all the arithmetic errors. Further fits are pending.

## Nine available comparisons

On seed two, original, recent, flexible and taught got 21 / 93 / 91 / 90 out of 162 inside and 5 / 10 / 9 / 9 of 54 outside. Recent and flexible each got one new order with a familiar answer right on all six questions. None got the original aside right from rest or after either report. The third taught author had 89/162 and 8/54, yet its original interruption example went from wrong at rest to right in 111/128 histories. The earlier spoken context can help a frequent reply even with poor transfer to a new way of making the same number. Three comparisons remain.

## All twelve replays • 23 December UTC

| Seed | Writer | Seen /162 | Held /54 | Six forms /7 | Familiar /30 | Other way /42 | 2+3 alone | After reports /128 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
|1|original|38|10|0|9|10|1|4|
|1|recent|95|5|0|26|5|1|98|
|1|flexible|93|5|0|26|5|1|98|
|1|taught|95|6|0|26|6|1|99|
|2|original|21|5|0|2|5|0|0|
|2|recent|93|10|1|22|10|0|0|
|2|flexible|91|9|1|22|9|0|0|
|2|taught|90|9|0|22|9|0|0|
|3|original|17|3|0|0|3|0|0|
|3|recent|91|8|0|17|8|0|112|
|3|flexible|90|9|0|17|9|0|105|
|3|taught|89|8|0|18|8|0|111|

Seen and held refer to the order of operands in these extra lessons. Six forms counts held orders with a familiar sum answered correctly in every wording. The two adjacent columns restrict attention to totals of four, five and six, comparing rehearsed orders against unseen ones. They have different numbers of trials. The last two columns concern a single repeated question in different preceding histories.

No fit passed. On taught seed one, familiar orders making four, five or six received 26/30 correct replies. With different operands or order for those same totals it answered 6/42 correctly. On the second seed the original aside already failed without an interruption and was never recovered in any of the four conditions. On the third, all three refinements gained on the repeated “two plus three” after two reports, with 112, 105 and 111 correct replies on 128 visits. None of those three answered even one held order correctly on all six wordings. Saying one familiar total after an interruption is a poor test of general addition.
