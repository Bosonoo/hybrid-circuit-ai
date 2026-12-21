# A test of the inputs shared by the page reader

[Plan](LEDGER.md) · [Question and page checks](pinmap_cases.py) · [Word contacts](pinmap_change.py) · [Fit](pinmap_run.py) · [Measures](pinmap_measure.py) · [Public scorer](pinmap_scores.py)

On the first [INSETR](INSETR.md) calibration test the reader trained with the small recurrent comparator's contacts looked stronger at distinguishing sources. Only the simulated light calibration and isolated electrical reading region run for this comparison. There is no recurrent parent step. Each parent donates its already trained word representation. The first 32 coordinates of the normalized embedding of each of the first and last pieces of a word enter the reader. The same eight shape flags and the same signed contact spelling supply the remaining inputs. A selection of coordinates could be favourable even if the language architecture had no special advantage.

## Change one connection at a time

| Mapping | Source |
|---|---|
| Native | The INSETR Mixed model, unchanged |
| Turn | The same 32 values cycled by eleven places |
| Span | One midpoint coordinate from each of 32 equal intervals of the original full width |
| Reassign | Permute non-reserved vocabulary rows of the original slice |
| Common | A fixed table of 32 positive or negative signs per piece with the same generator seed across parents and training seeds |

Turn contains the same information as Native. It changes alignment with the starting weights. As a separate implementation check, move the original learned input matrix columns in the same way and require parity of decisions. Keep differences in absolute first-position mixture below 0.0001. This check is separate from training another reader. Reassign preserves the marginal table distribution, not the frequency of exposure to each vector. Common replaces this input path only. There are 4,096 by 32 fixed values with eight reserved rows zero. None carries spelling labels and all readers retain the original independent value contacts.

## Design

The word-contact interventions are frozen. All four new readers start from the same weights and see the exact same ordered Mixed practice as the native test, with spelling, release and right-to-use targets. The identical [trainer](inset_fit.py) does 768 updates of 64 examples, including a restart from 100 with an exact replay of the subsequent ten updates. Compare the two small parents and one larger parent in seeds 1 to 3. No large matched GRU. Numerical inputs only. Use checkpoints from `v2insetr` and [LONGVIEW](LONGVIEW.md) at the same seed. The same underlying token alphabet and output mask must validate with each parent. The earlier reassigned-page reference uses changed practice pairings. It is a different intervention from permuting input word vectors.

Repeat the held set of INSETR and add 64 new pairs. Each member gets the name, opening word, start of a continuation, ordinary and blank checks. A group must handle both members. The separate four-way wording comparison requires following a printed name and avoiding its use for the owner's intention on both sides for every wording. Count 512 owner trials. Flag at least eight complete groups changed or at least 64 additional or fewer mistakes on the new wording comparison for a sensitivity finding. Require consistent direction on three seeds for a directional claim. A better Span needs at least eight more complete and eight more all-wording pairs on both tests on every seed with at most two additional mistaken uses. Basic competence requires 48 of each kind on the new test and no more than two mistaken uses. Alternative random choices or favourable initialisations cannot be selected for that decision. No OS, generated stories or dialogue under test.

## Local commands

```powershell
& $py -B -I pinmap_cases.py
& $py -B -I test_pinmap.py
$a = 'onceballadlarge'
$i = 1
& $py -B -I -u pinmap_run.py $h $a $i
& $py -B -I -u pinmap_run.py $h $a $i --verify
& $py -B -I pinmap_scores.py
```

Repeat at all seeds on the two smaller bodies `barebriefbase` and `bareequalres`. The second process restores and verifies held measurements. Keep `v2pinmap` plus the body and seed outside the checkout. The [scorer](pinmap_scores.py) requires common contact digests, complete training traces, output fingerprints and score records to agree across all available parents for a given seed.

## First larger writer, one seed

The native, turned, spread, reassigned and common codes yielded 5, 4, 4, 5 and 3 complete new pairs of 64 with 238, 240, 239, 128 and 104 incorrect uses respectively. All five failed every all-wording crossing on that panel. On the prior panel the turned code improved 5 to 14, a contrast that reversed on the new panel. The predicted orientation effect has not appeared in this body's new cases. This run and the inverse check were replayed.
