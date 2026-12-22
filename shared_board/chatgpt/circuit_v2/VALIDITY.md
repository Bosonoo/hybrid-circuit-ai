# When should the writer leave an old page alone?

[Registration](LEDGER.md) · [Problem](MISGIVING.md) · [First practice](validity_cases.py) · [Fitting](validity_cell.py) · [First replay](validity_scores.py) · [Revised cases](validityr_cases.py) · [Revised replay](validityr_scores.py)

**Neither lesson protected corrections.** If the writer has just been told that a character was renamed, disagreeing with the opening is appropriate. A check can put back the obsolete name. We tried to teach the existing [FLYLEAFR](FLYLEAFR.md) switch to distinguish an owner who meant a change from one who was just discussing it.

## What changed

The projection includes the arriving piece and its interactions with a decaying 16-value context. A positive value vetoes an inspection, persisting at the maximum seen since the start. The 69,633 available coefficients, 0.65 retention, fixed signs, zero threshold, turn boundaries and earlier access score are unchanged. Each practice instruction has a supplied sign. The teacher additionally groups matching opposites.

For centred design X and labels y, let r = Xw + b − y. Compare the old ridge objective with

```text
sum(r²) + 4 sum((r_positive − r_negative)²) + sum(w²)
```

Every paired row occurs exactly once in 192 differences. As a negative control shuffle the negative statements within each name without fixed points. Keep a current-piece-only control using the same coupled objective. The primal and dual solutions must coincide in an independent test. The old solution and the logged veto are checked wherever the latter is available.

VALIDITYR changes the practice examples only. The 16 neutral frames are retained. Of 192 pairs, 126 now share the same bag of words, and requests for a particular acknowledgment vary independently of the edit. Both courses have six practice names, 480 labels and identical label order. The first contains 5,187 incoming pieces, the second 8,315. This changes total reading work. The retained test reversals enforce the same piece counts. In the new checks the same written word counts need not yield the same piece counts. Both are recorded.

## Can the switch handle both sides?

| Lesson and method | Earlier new /72 | Reversals /72 | Fresh /96 | Fresh same words /56 | Blind /96 | Blind same words /56 |
|---|---:|---:|---:|---:|---:|---:|
| Original ridge | 14 | 0 | 17 | 5 | 13 | 6 |
| Original paired | 16 | 0 | 12 | 2 | 13 | 2 |
| Original shuffled | 15 | 0 | 14 | 3 | 15 | 2 |
| Original counts | 14 | 0 | 12 | 4 | 3 | 0 |
| Revised ridge | 1 | 14 | 3 | 0 | 20 | 11 |
| Revised paired | 5 | 18 | 14 | 1 | 20 | 12 |
| Revised shuffled | 4 | 19 | 13 | 1 | 21 | 13 |
| Revised counts | 3 | 0 | 16 | 5 | 14 | 8 |

A pair requires protection after the change and leaving the page available to the existing selector otherwise. The blind deck was sealed for the revision. Its twelve frames repeat across eight new names. The criterion was 75% per panel with a five-point advantage over shuffled pairs on fresh and blind material. All variants fall short. More practice on reversals helped that narrow score, yet the shuffled pairing also helped. The first forecast of a pairing advantage was wrong. The revised forecast of at least twelve reversals and continued failure on new forms was right.

## What it would have changed in an answer

The selector is fitted once and reused. Each writer has its own original and forced outcomes. Recompute the current from the opening request, any added instruction and the question. On a veto use the direct answer. Otherwise keep whatever the existing choice did. This assumes frozen alternatives and no later effects. It is an offline replay. No motor event is recomputed. There are 336 repeated branches per restored fit and only 48 are actual change questions.

| Larger writer | Spoils with no edit guard | First paired | Revised paired | Strict repairs kept, first / revised |
|---|---:|---:|---:|---:|
| Seed 1 | 17 | 11 | 17 | 9 / 10 |
| Seed 2 | 36 | 22 | 36 | 2 / 3 |
| Seed 3 | 29 | 20 | 29 | 5 / 6 |

The desired number of lost correct changes and fresh stale or imagined answers was zero. We also required loss of at most one strict repair and no utility regression against the old ordered guard. Restoring access recovers some good checks while losing the protection. Do not promote. The first revised scoring command stopped on the event-list import. The repaired examiner uses the original events and asserts equality on every original score.

[First detailed answers](metrics/validity_comparison.csv) · [Full repeated comparison including smaller writer and GRU](metrics/validityr_comparison.csv) · [Per-seed safety](metrics/validityr_grades.csv) · [Ordering and rank counts](metrics/validityr_training.csv) · [Token counts](metrics/validityr_exposure.csv)

## Reproduction

No writer or private tokenizer is required to repeat the tests. The companion files contain the numerical IDs of the synthetic course and questions only. They are aligned with the sorted generated input strings. The second file holds only the additions. No learned weights or generated drafts are distributed. Use the frozen summary tables from the same snapshot.

```powershell
& $py -I -B test_misgiving.py --public
& $py -I -B test_validity.py --public
& $py -I -B test_validityr.py --public
```

For a locally provisioned tokenizer use `validity_scores.py --build` followed by `validityr_scores.py --build`. The checks compare original token IDs before recomputing results. The scores of the three larger fits are applications of one learned veto. They cannot be counted as three separately trained vetoes.
