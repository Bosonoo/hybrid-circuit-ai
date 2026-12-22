# What held back the long stories?

[Original tests](SCRIPTORIUM.md) · [Registered analysis](LEDGER.md) · [Source](proseline_scores.py) · [Fixture](test_proseline.py)

**The larger circuit can write at length and still mishandle basic details.** Repetition of the character's name was the leading reason a finished long draft missed the wording check. Even a perfect answerer reading the completed pages would still leave a second gap. Most of the pages lacked at least one of the required details in the right place.

## What the measurements cover

For each restored writer and course we check all 24 rows per ordinary panel against the panel totals and both pair scores. Each held set has 12 requests for a continuation and 12 for a single story, each sampled twice. Treat repeated questions and the two samples as related. A visit here means a generated text trial. No desktop events, pictures or human ratings contribute. A short draft and a long draft without a natural stop both fail. The table counts the three 52M fits on the early course, separately out of 48 held starts.

|Requirement or diagnostic|Seed 1|Seed 2|Seed 3|
|---|---:|---:|---:|
|At least 1,200 words with a stop|30|23|22|
|Also meets all six prose rules|4|3|4|
|Misses those rules solely through excessive use of the name|16|15|9|
|All content checks even granting perfect spoken answers|1|0|0|
|Job occurs at least once including opening, any length|36|36|31|
|Job occurs and is answered correctly|0|0|0|

For each long, stopped draft missing the wording check, divide one unit of error equally among all failed terms. In order, these cover a valid initial choice, its use in the first hundred words, its later use, variety, its frequency at most one in twenty words and avoiding the other sample's name. Name frequency took 16.5 of 26, 15 of 20 and 10.5 of 18 units. Missing the late name was next at 4.5, 4⅓ and 4.5. Frequency cleared the registered diagnostic threshold on each fit. Reducing repetition could also lose a name or disrupt a line. This accounting cannot tell whether intervening will help.

The first two open 52M writers had 25 and 17 long stopped drafts with 8 and 0 passing the prose check. Overuse alone cost 10 and 11. Neither writer qualified even assuming perfect replies. On the smaller early circuits the corresponding long, stopped totals were 4, 7 and 7 with only one share-only failure each. The small GRU controls were 14, 3 and 4 with zero share-only failures. These controls differ from the 52M model in scale and history.

## Reproduce with the published tables

From this directory run `python -I -B test_proseline.py` and `python -I -B proseline_scores.py`. The latter reconstructs every derived row and checks equality. No checkpoints or private drafts are needed. Use `metrics/proseline_totals_*.csv` for marginal and joint counts, `proseline_patterns_*.csv` for combinations that fail, and `proseline_costs_*.csv` for the divided errors in sixtieths. The original SCRIPTORIUM program verifies its private samples against their stored digests. Each lexical match can still describe the wrong person. A passed wording check cannot certify a coherent story.
