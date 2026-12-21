# Could the separate answers tell us where the violin went?

[Registered check](LEDGER.md) · [Earlier test](MAPFOLD.md) · [Recount](casemap.py) · [Checks](test_casemap.py) · [Results](metrics/casemap_panels.csv) · [Four-way groups](metrics/casemap_quartets.csv)

One violin goes in a red case and then a blue one or the other way around. In half the histories it leaves the case before the trip and stays at the studio. The other half test the result of the trip. If the violin is in the blue case, and the red case goes to the bakery, it ends up at the hall. Switch either fact alone and the answer changes. Switch both and the original answer should come back.

Each question runs on its own copy of the same post-story state. The examiner checks the prefix fingerprint, the exact answer after the usual normalization, and whether the model stopped. Only the examiner joins a case answer to a red-route answer. It uses the known two-destination rule. The writer never sees either provisional answer or this rule. Giving a model an extra correct fact at test would be privileged. Those controls get no credit.

Each run has two tellings by two wordings, 32 transported histories and eight groups per panel. These are repeated worlds. `direct` counts correct final answers. `joined` counts correct results of applying the rule to both model answers. `accurate` requires both components right. Their difference counts two wrongs that cancel. `last` and `reverse` use the last case and opposite first case instead. `either` allows the examiner to pick whichever of the two question wordings succeeds for each component. Count it once per telling. `sham` substitutes the answer from the other mapping. `all_` requires all four paired histories to pass the named test. The bakery, hall and order counts were added after inspection to test a possible shortcut. Order here refers to the two reported case trips only.

## Findings across all 18 trained endpoints

The original location answers never solved a complete group. Even giving a perfect way to combine the model's own answers was often insufficient. The table counts complete groups out of 96 per row, keeping the same wording. The last column permits choosing between wordings and is out of 48. Supplying the route checks only the reported container. Supplying the container checks only the reported red route.

| Family and practice | Accurate components | Route supplied | Container supplied | Either wording |
|---|---:|---:|---:|---:|
| Small ordinary | 0 | 0 | 32 | 4 |
| Small paired | 0 | 0 | 27 | 0 |
| GRU ordinary | 0 | 0 | 2 | 0 |
| GRU paired | 0 | 0 | 0 | 0 |
| Large ordinary | 6 | 72 | 11 | 24 |
| Large paired | 9 | 68 | 11 | 12 |

The large paired fits had 6, 3 and 0 accurate groups out of 32 each. My prediction of at least one per seed failed. The small circuit struggles most to name the container. The large one can often name it but fails to match the route. On plain telling and question, large paired seed 3 got 32/32 cases and answered bakery on 32/32 red routes. On the extra telling and plain question, paired seed 1 gave the last of the two trip destinations 32/32 times. It was right half the time. These patterns are compatible with shortcuts. They do not identify an internal algorithm. The red-route swap even completes eight groups across the large paired runs. An apparently coherent location can come from wrong components. In 384 answers under those runs, the examiner's join recovers 88 correct outcomes and loses 105.

Use `python -I -B test_casemap.py` and `python -I -B casemap.py`. To rebuild after refreshing the source tables run `python -I -B casemap.py --build` first. The script uses the public answer hashes, no tensors, model calls or private strings. Incomplete runs remain marked. Frozen rows are separate from the trained counts above.
