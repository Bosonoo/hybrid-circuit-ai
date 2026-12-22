# Is the page still deciding when a sentence ends?

[Registration](LEDGER.md) · [Competing currents](wordend_cell.py) · [Frozen replay](wordend_run.py) · [Scoring](wordend_scores.py) · [Arithmetic checks](test_wordend.py)

[The handback test](BYHEART.md) improved the first 52M writer. Two other large fits kept producing just a name when asked for a continuation. Several different causes can give the same visible result. The writer may already have planned to stop. It may have reached an unfamiliar spelling due to a different sequence of pieces. The page may still win against an ordinary continuation even when told to let go.

## Find where the next piece changes

Regenerate the two openings and intervening messages for the same MARGINALIA reader. Match the private opening, states, signals, visible letter codes and source digests. Without the access decision, offer the actual printed text on every trial. Repeat with the original and revised release currents. The initial proposal comes from the full body. Capture its pre-mix prediction on each subsequent step **after feeding back only pieces the circuit itself chose**. A stored reply is used after selection to verify each piece. The reader never sees the stored answer, a forced prefix, a name label, an event ID or a target length. There is one spelling opportunity, at the beginning, with at most ten steps. Omit a later stop from the stop analysis and report the number measured.

Let p be the writer's probabilities before adding the page and q the page's probabilities. Both use the full 4,096 pieces. Write s for stop and r for a competing printable piece. With the actual gate g, surviving strength h and release logit b, the mixture is

```text
w = g h (1 − q[s] sigmoid(b))
P = (1 − w) p + w q
```

The implementation uses log probabilities. Verify the same logits in float32. Separately reconstruct the mixture in float64 with a 0.000002 probability tolerance, recording near ties and changes due to rounding. Use the inherited printable mask only after mixing. Filtering out unsupported symbols earlier would change the effective relative strengths. Masked raw proposals are counted too.

If the page prefers stop and the writer wants more, define

```text
d = p[r] − p[s]
f = q[s] − q[r]
boundary = maximum of d / (d + f) over all allowed rivals with d > 0
```

The combined result prefers stop above this boundary. The maximum can be set by a rival that was initially in second place. Record −1 if the directional comparison does not apply. A unit check verifies a case where the ordinary favourite is the wrong rival to use.

## What a single change would tell us

At the same prefix calculate the next choice with the entire page contribution removed. Separately remove only its contribution to the stop and leave all other scores unchanged. The second calculation ranks unnormalised masses. Both describe one choice, without a subsequent rollout. They cannot establish that the sentence would finish, be meaningful, preserve old skills or refer to the correct character. Check the loss of correct one-word endings as well as recovery opportunities.

All 336 repeated questions per writer are used, for two versions of the release. Each version has the same 48 starts. The 47 primary losses with only a name are selected from previous results. The prediction concerns the 22 from large seeds two and three. Requiring exact piece sequences excludes changed tokenisations of the same name. A successful release in this diagnostic still needs a new test of the writer's own choice on new tasks.

## Local commands

First complete MARGINALIA and MARGINALIAR, including restart. Repeat for all three seeds for each writer. A second process recomputes every measured choice and probability. The public tables contain counts, comparisons, probabilities and hashes. Generated language, vocabulary indices and model tensors stay private.

```powershell
& $py -I -B test_wordend.py
& $py -I -B -u wordend_run.py $h onceballadlarge 1
& $py -I -B -u wordend_run.py $h onceballadlarge 1 --restart
& $py -I -B wordend_scores.py
```

## Why the first recording stopped

The current mixing weight must be the one the circuit actually used. An initial consistency check calculated the page stop in double precision and compared the implied weight directly with the running one. That failed before saving any scored answers. On the failing example, q[stop] was 0.8172848675 in double precision and 0.8172876835 in the model. The weight computed from the model's own probability was exactly 0.1826955229. The double estimate was about 0.0000028162 away, beyond the declared tolerance.

The stopped measurement source is preserved in `d9fedcc49f275ddbfa8887a7293b2a20d734c67a`. See the [dated record](LEDGER.md) for the settings fingerprint. The repaired examiner requires bitwise agreement for both the native weight and reconstructed logits, retaining the original double-precision choice test and tolerance conditional on this actual weight. The double gate gap is an additional measured quantity. New records use `v2wordendnative`. No change to the models or decision thresholds.

## First three complete repeats

[Paired records](metrics/wordend_panels_01.csv) include seed one for each family. All 9,840 internal measurements reproduced. The 52M body wanted another piece in **every one** of the 25 cases where looking at the page had shortened a previously good continuation to its name. The page outweighed it on the actual prefix every time. The stronger release repaired 21 of these, leaving four with the same mechanism. On the small circuit all three original losses were also held over threshold after the release change. The GRU had no such original loss. Suppressing the page's stop component alone would have permitted a further piece in all the residual cases.

In the other direction, on 90, 64 and 44 successful short answers respectively, the body also chose to stop. Suppressing the page stop alone would have disturbed 14 of those large-writer answers on the original path and zero on its stronger release path. It disturbed none on either of the other models. Changing which piece wins at a single step is a diagnostic. [TURNPAGE](TURNPAGE.md) tests a complete response. The registered residual-loss prediction still needs the remaining large writers.
