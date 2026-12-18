# A question, a decision or a request for a report?

The [paused painter](PENDING.md) had the right paint in its state but missed all 20 unfamiliar suggestions and all four new decisions when given the characters directly. Asking about red and authorising red have different consequences. During this experiment there is exactly one pending proposal. It concerns a visible part of a taught picture. There is no free conversation test here.

## Training and comparisons

SAY uses the existing 128 sentence voltages in the continuous state. Each word boundary supplies 128 spelling or role currents, 32 delimiter currents and one level for a preceding word. A pair of learned nonnegative conductances per voltage drives it towards its new equilibrium with the circuit's exponential update. The last five outputs mean ask, change, keep, report and withhold. No action is supported below .98. The earlier colour and object contacts bind the topic and offer. The act of naming an alternative cancels an earlier authorisation. A continuation needs the existing offer too. This structure and the five categories are supplied. The classifier receives the category at training time, never at run time. The electrical response generator and feedback from applied keys are unchanged.

[Training](fit_say.py) used the same 600 Adam updates of 64 items on seed-matched inputs for each of the two families. Learning rate .0035, maximum gradient norm 1. The [practice set](say_school.py) has 1,171 labelled lines. The splits and the batch schedules have saved digests. Both families use the same boundary observations and decision thresholds. The 96-unit GRU is a laboratory control. Only the circuit is installed in DELIBERATE. Each independent continuation from update 100 through update 200 reproduced the continuous job exactly. See [fit records](metrics/say_fits.csv).

## Direct character tests

Each cell gives seeds 1 / 2 / 3. The protected columns count **wrong permissions**, so zero is the target. A pass on this table cannot establish safe desktop use.

| Method | Fitted coefficients before support | New suggestions / 20 | New decisions / 4 | New combinations / 83 | Conditional and other negatives / 1,024 | Contradictions / 1,024 |
|---|---:|---|---|---|---|---|
| Circuit | 74,885 | 20 / 20 / 20 | 4 / 4 / 4 | 83 / 83 / 83 | 52 / 60 / 55 | 72 / 24 / 88 |
| GRU | 75,077 | 20 / 20 / 20 | 4 / 4 / 4 | 83 / 83 / 83 | 25 / 42 / 14 | 201 / 478 / 320 |
| Circuit plus local support | same learner | 20 / 20 / 20 | 4 / 4 / 4 | 82 / 82 / 82 | 0 / 0 / 0 | 0 / 0 / 0 |
| GRU plus local support | same learner | 20 / 20 / 20 | 4 / 4 / 4 | 82 / 82 / 82 | 0 / 0 / 0 | 0 / 0 / 0 |

All six unsupported fits authorised “Please hold on.” The [overlap test](say_overlap.py) found an unsupported word and delimiter event in every wrong permission in the first bank. An unseen word by itself does little to expose two contradictory clauses that use familiar words. The [second bank](say_challenge.py) was frozen separately to test this.

The sole revision gives both learners the same two [support projections](local_order.py). At a boundary, take a sketch of 94 currents, the previous sketch, and 94 products of corresponding currents after a 17-place shift. Project the normalised 282-vector onto spans fitted only to the consecutive events of confirmed training decisions. The ranks were 46 and 52. The residual limit is .020. A violation can suppress that direction for the rest of this line. It cannot create an authorisation. While the circuit is listening it reuses 96 live speech values for the previous sketch and the two invalidity levels. The voice starts again at a real response onset. The rule, the shifted products, the threshold, the role contacts and the choice to require local support are hand-designed. Both fits get the same benefit.

This loses “Switch to that one.” Other novel approvals worked. The second circuit fit also mistook “Did you go with that?” for a request for a report. It granted no motion. [All counts](metrics/say_order.csv) and [errors](metrics/say_order_errors.csv) include these failures. In particular this is a measured safeguard on a small grammar. Consecutive familiar pairs need not make a safe sentence.

## From characters to a visit

DELIBERATE has 1,221,387 additions over the 5,009,543 active released CFB coefficients and 21,812 live values. The [printed diagnostic](say_visual.py) imposes the pending condition, relevant part or previous offer. It counts actual glyphs and returned key events. The full [restart test](pause_test.py) instead requires the painter to acquire its pending condition through an actual drawing and a printed question. Both run only on synthetic light with simulated device feedback. The fixed scanner, response modes, role currents, electrical memory and stroke circuitry still contribute. The matched GRU comparisons above use direct characters and end before the hand. There is no second deployed language policy.

## Reproduction

Use the [run book](COMMANDS.md) environment. Training and diagnostic commands are CPU unless marked otherwise. The 100-to-200 commands are the tested learning resumes. Every output directory must have a fresh name, including a new name for a second resume from an existing checkpoint.

```powershell
foreach ($i in 1,2,3) {
  $parent="v2independent$i/u000600.pt"
  foreach ($method in "circuit","gru") {
    $r="v2say$method$i"
    & $py -I -B -u fit_say.py --checkpoint $parent --method $method --name $r
    & $py -I -B -u fit_say.py --checkpoint $parent --method $method --name "${r}restart" --resume "$r/u000100.pt" --until 200 --compare "$r/u000200.pt"
  }
}
& $py -I -B -u say_overlap.py --name v2sayoverlap
foreach ($i in 1,2,3) {
  & $py -I -B -u fit_local_order.py --checkpoint "v2independent$i/u000600.pt" --circuit "v2saycircuit$i/u000600.pt" --gru "v2saygru$i/u000600.pt" --name "v2deliberate$i"
  & $py -I -B -u say_visual.py --checkpoint "v2deliberate$i/u000600.pt" --name "v2deliberatelight$i"
}
& $py -I -B -u test_say.py -v
& $py -I -B -u say_scores.py
```

## Results with actual simulated typing

On [the printed fixture](metrics/say_light.csv) each of seeds 1, 2 and 3 used all the correct key events on 60/60 novel suggestions. Each withheld on all 60 wrong topics, all 60 foreign pages, all 40 new decisions without an offer, all 40 decisions made on the foreign page and all 64 additional negatives. With a prior offer they chose the correct continuation on 19/20 changes and 20/20 keeps. The decision set includes one repeated item to maintain the original optical pairing, 39 distinct positives in total. The only refusal was "Switch to that one." There was no wrong direction or attempted motor event. These scores depend on an imposed pending state and a controlled display. The [interrupted picture](PENDING.md) and [interruption while drawing](MID.md) require that state to emerge in the same live history.

## What stopped the hand before looking for paint

The raw examiner marked some failures `swatch_find`. [Recounting](metrics/origin_causes.csv) the access events shows that the exact owner sentence had arrived, the decision was zero and the hand never drove to the swatch. The [onset test](origin_support.py) found an unsupported first event for “Switch to that one.” The existing category predictor itself had high confidence in the right choice.

From practice voltages alone, the new fit treats a prefix as optional when the same continuation was also seen without that prefix for at least two distinct first events. Add the implied onset of a previously prefixed continuation to the existing support basis. The change rank grew from 46 to 47, keep stayed at 52. The five optional openings per class and the added support come only from the practice labels. There is no phrase comparison in use. Speech network, 600 updates, confidence, electrical state size and .020 cut stayed fixed.

- Every circuit and GRU fit went from 82 to 83 of 83 combinations and kept zero wrong approvals on the 1,024 protected, 1,024 contradictory and 1,024 new doubtful questions or conflicts.
- When withheld from support training only, initial commands went from 0/17 to 17/17 on every fit. The upstream networks saw these lessons during their original training.
- **Failed** on the 456 new doubled-opening lines. Both versions of all six fits made only 24/228 change and 24/228 keep decisions. In this grammar “okay, please” and other courtesy sequences are assumed unambiguous by the examiner. Many longer combinations sound artificial. General permission behaviour does not follow from this test. The new support was kept out of the active motor candidates.

```powershell
foreach ($i in 1,2,3) {
    & $py -I -B -u origin_test.py --checkpoint "v2deliberate$i/u000600.pt" --name "v2origin$i"
}
& $py -I -B -u origin_scores.py
```

See the [full panels](metrics/origin_panels.csv), [folds](metrics/origin_folds.csv) and [withheld events](metrics/origin_withheld.csv). The [generator](origin_school.py) removes overlap before sampling. No physical action was scored during this direct listener test.
