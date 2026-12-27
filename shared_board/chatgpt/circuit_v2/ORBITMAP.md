# ORBITMAP • same distance around an undisclosed ring

[Preregistration](LEDGER.md) at 21.09.55 UTC on 26 December. [Local analysis and portable replay](orbitmap.py). A representation check, without fitting a decoder or altering the model. The transport graph contains 23 stations and the 23 services each apply a consistent offset. Both the station names and the service letters have been permuted. The teacher supplied only examples, with no true distances. The examiner recovers and verifies that hidden order against every generated journey.

**Question.** If B is two positions from K, and F is also two positions from E, does the network represent those two pairs with similar angles? It need not put nearby stops close together. A winding of several revolutions or multiple harmonics can meet this test. Equal distance needs to predict similarity. An arbitrary non-linear representation need not have this property.

* OPEN, Anchor and Combined start and finish the [matched course](WAYFARER.md) with tied token embeddings. OPEN here is the pretrained endpoint before the course, labelled baseline in the public rows. There are 4,096 pieces × 640 coordinates. The output rows are the one-letter answers and also appear as inputs in other contexts. The input rows here are the space-prefixed station names in questions. Services are lower-case and use their final piece. All 23 final pieces need to be different to score services. Some services have an additional piece, so that group measures only partial input.
* In each role, centre across the 23 symbols then normalise each row. Compute the cosines of the 253 distinct unordered pairs, without diagonal entries. Group by the 11 shortest nonzero distances. Each class contains 23 pairs. Divide the sum of squares between distance classes by the total sum of squares around the overall mean. Compare to 999 deterministic reorderings using seed 9539194. All models use the same shuffled orders. Record the number meeting or exceeding the true fraction. The pairs share symbols, and the permutations are controls for **this geometry**. No independent-case significance assumption. These comparisons cannot isolate an internal dynamics mechanism.
* Registered output gate per Combined start of at least 0.40, gain of at least 0.25 on OPEN and strictly above the 99th percentile of the shuffles. The wording-variety advantage would also require a gain of at least 0.15 on Anchor on every start. Earlier language rehearsal, prompts and the old story checks stay unchanged. Read the [decision table](metrics/orbitmap_decision_001.csv) and [means by separation](metrics/orbitmap_geometry_001.csv) alongside behaviour.

The CPU readout validates the entire parent and the complete digest and matched receipts of both fitted endpoints, the model's actual parameter order, the shared embeddings against the loaded original, both independent exam proofs and the public writer fingerprints. Only anonymous cosines and counts leave this check. DUPLICATE is an already verified second copy of each signed return. No network or additional model is needed by the public last command.

```
python -I -B orbitmap.py check
python -I -B orbitmap.py INPUTS TRIALS DUPLICATE 1 2 3
python -I -B orbitmap.py test
```

## First two starts

|Output geometry, explained fraction|OPEN|Anchor|Combined|Combined shuffle 99th percentile|Shuffles at least as high /999|
|---|---:|---:|---:|---:|---:|
|1|0.0238|0.2273|0.3762|0.0965|0|
|2|0.0425|0.1121|0.0734|0.0958|60|

My prediction of strong shared output geometry failed. The first Combined is close to the absolute line, but falls short, and its gain on Anchor is 0.1488. The second has far less regularity by this score. Both answer all 114 unfamiliar trips with a direct question. Input geometry scores 0.0470 and 0.0630. Service scores 0.1075 and 0.0919. This limits a simple explanation in terms of the output rows. Other places in the circuit or another geometry could represent the same rule. The experiments did not interrupt the calculation or estimate what actually caused its delayed improvement.

## Third start and conclusion

The output score went 0.0305 → 0.1326 / 0.1117 for OPEN → Anchor / Combined. Three shuffled orders reached Combined's 0.1117. Its 99th percentile was 0.0990. Its input and service scores were 0.0244 and 0.0345. The nine writers and 6,831 pair measurements were checked by the public replay. Neither criterion passed on any complete three-seed comparison. Every Combined endpoint solved all 114 original queries. A strong shared pattern visible in these particular token angles is unnecessary for that success. No conclusion about other recurrent activity follows.
