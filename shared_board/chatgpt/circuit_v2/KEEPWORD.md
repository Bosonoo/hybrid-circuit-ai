# KEEPWORD • Should this instruction still stand?

The owner wants the same conversational circuit to take requests, continue a piece of work and stop when asked. In [COUNTERPHRASE](COUNTERPHRASE.md) changing clause order affected decisions even with the exact same token inventory. The positions of neutral details should matter far less than whether the user actually changed their mind.

## Four ways of teaching the same decision

Use the original three PENREST fits of each family, with no increase to the 32 deciding currents or 137,507 coefficients. These currents are used inside several experimental desks. This study isolates their decision on a strip with an active contact. No released button, actual text or completed visit can be inferred. Keep the calibrated font, simulated strip, location, timing, tokenisation, decision threshold and supervision. Earlier cases are taken from their original sensed inputs.

|Fit|Interruption examples in each batch|During rehearsal|
|---|---|---|
|plain|32 original|Earlier targets|
|paired|16 original and 16 rearranged|Earlier targets|
|retain|32 original|Earlier targets and preservation|
|both|16 original and 16 rearranged|Earlier targets and preservation|

The other 32 examples in every batch are identical samples of earlier practice. Preservation adds half the mean KL divergence from the initial three-way output to the present output on those 32 at temperature one. Both probabilities and the penalty are computed even when the loss uses only hard targets. The initial model supplies a practice measurement once. No teacher runs during evaluation. Each rearranged set uses two topics with opposite instructions on either side of a neutral statement, rival instructions explicitly superseded and a rival attributed to someone else. Pairs have opposite target decisions. DAMPER practice already includes some reversals. This test changes the distribution and grouping. The number of optimiser steps and examples is fixed. Piece count and padding can change.

Use single-thread CPU PyTorch, three seeds, deterministic operations, Adam at 0.0015, gradient norm clipped to one, 512 updates per arm. Require bit equality of each plain fit with DAMPER notice and identical earlier responses. Check the parallel scan against the serial transition. Store actual responses and verify the full fit again in reverse arm order in another process. Include the original ordered circuit, the sorted circuit and the GRU.

## What counts

There are 32 fresh groups, eight test directive pairs with two objects and two introductions. Each requires both decisions under four conditions. A name shared between groups does not make the corresponding samples independent. For the new deck use “Yes.” and “Listen.”, jar and map, the existing eight instruction pairs, a neutral subject statement, a change of mind using “Actually,” and quoted text introduced as writing on an object. Test both before and after neutral material. All 256 pictures must be readable without matching a full practice input.

[Registration](LEDGER.md) fixes the primary contrasts and all safety requirements. At each strength of rehearsal, compare teaching the position pairs with the old course. Require eight extra whole groups per seed. Compare the two levels of preservation on each course. Require fewer correct old decisions lost against the initial fit and at most one whole group lost. The 6,768 earlier decisions use the initial PENREST choices for measuring spoils. Keep the two sets and each label separate when checking retention. Continuing on every request can conceal an inability to cancel. Stopping immediately can conceal an inability to converse.

The earlier DAMPER test still requires all eight original pairs, zero missed stops, 95% of 192 valid starts, 90% of 48 pairs in every style, no decline on silence and at most two percentage points lost on earlier ordinary and story decisions. On both common openings in COUNTERPHRASE require at least seven correct changes of mind out of eight, zero missed stops and 95% valid starts. On the new test require all stops, 95% valid starts and 28 of 32 whole groups. All these conditions and valid replay are needed for a pass.

## Reproduction

Use the local CPU environment of DAMPER. The private source root and parent digests are required to rerun. Repeat the first three commands with `$i` set to 1, 2 and 3. The public test uses the anonymous scores and the original DAMPER and COUNTERPHRASE tables.

```powershell
$i=1
python -I -B keepword_run.py $env:CIRCUIT_V2_HOME $i check
python -I -B keepword_run.py $env:CIRCUIT_V2_HOME $i exam
python -I -B keepword_run.py $env:CIRCUIT_V2_HOME $i replay
python -I -B keepword_scores.py
python -I -B test_keepword_public.py --public
```

Preflight caught two errors before learning. Two first draft frames could exceed the permitted 64 characters. The quoted and revised sentences were shortened inside the specified forms. The first source comparison also confused an in-memory digest with the digest of a saved file. Verify the recovered content and each disk digest separately. No fit was scored in either attempt.

## First seed

Each of the twelve fits replayed exactly, including the earlier weights in the plain condition. The course kept 32,768 examples per fit. It moved the non-padding exposure from 615,263 pieces to 654,278. All 256 fresh sentences were read exactly. No full practice sequence matched.

|First fit|Whole groups out of 32|Stops out of 128|Starts out of 128|Older interruption pairs of 192|Previously correct decisions spoiled on the earlier 6,768 cases|
|---|---:|---:|---:|---:|---:|
|RC plain|0|26|122|112|869|
|RC paired|10|108|106|97|989|
|RC preserve|0|34|115|105|763|
|RC both|10|107|108|97|1,017|
|Sorted plain|0|12|126|73|616|
|Sorted paired|0|23|124|60|591|
|Sorted preserve|0|10|126|65|590|
|Sorted both|0|29|119|56|532|
|GRU plain|0|78|83|83|767|
|GRU paired|18|124|92|79|637|
|GRU preserve|0|71|79|89|743|
|GRU both|18|125|91|81|600|

The two ordered fits learned something sorting removed. The paired RC went from 12 to 24 correct changes of mind in both directions out of 32. The GRU moved from 16 to 23 and did better on whole groups. In the paired RC the extra preservation penalty **increased** earlier spoils by 28, contrary to prediction. No fit cleared the prior skill requirement. A decision can still be unsafe even when it improves over an earlier dangerous baseline. More seeds outstanding.

## Second independent fit

With the circuit, position and quoted-statement practice raised complete groups from 0 to 9 out of 32. The corresponding comparison with preservation was 0 to 8. Sorted and GRU controls had zero groups across all four fits. The GRU got 24/32 last-position pairs but 0/32 first-position after that lesson. The paired circuit went from 44 to 89 of 128 correct stops and from 112 to 114 valid starts. There were 780 previously correct decisions spoiled compared with 943 under ordinary practice. Adding the preservation penalty left 778, a change of two on this course. Each fit failed the earlier skill screen. The gains in first position varied enough across learners that even the best lesson has no deployment claim.

## All 36 fits, including failed controls

The only reliable gain on the new complete groups was from teaching paired instructions in the ordered circuit. Results below give seeds one, two and three. The same 32 groups are reused in each fit. One group requires eight correct decisions.

| Training | Circuit | Sorted inputs | GRU |
|---|---|---|---|
| Earlier practice | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| Paired | 10 / 9 / 20 | 0 / 0 / 0 | 18 / 0 / 3 |
| Earlier and preservation | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| Paired and preservation | 10 / 8 / 19 | 0 / 0 / 0 | 18 / 0 / 1 |

Both versions of paired practice gained at least eight complete groups in each ordered circuit fit. With paired practice alone the third circuit got 112/128 stops, 106/128 valid starts and spoiled 1,006 earlier correct choices against 937 under earlier practice. The third GRU got 104 stops but only 68 valid starts. The additional penalty on paired circuit practice changed previously correct choices lost from 989 / 780 / 1,006 to 1,017 / 778 / 997, failing the three-seed prediction. Keeping 128/128 stops and passing whole histories remains essential. **Zero of 36** met the full gate. The three small tests did not compare a matched 52M recurrent alternative.
