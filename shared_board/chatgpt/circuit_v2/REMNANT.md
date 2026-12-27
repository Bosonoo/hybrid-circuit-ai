# REMNANT • do the original contacts survive the request to write?

The short answer is no for one direct route. This is an audit of a 52,464,160-weight OPEN writer's wiring and the existing synthetic questions. The circuit has other routes through which information could be retained. Losing a letter contact is insufficient to show that a fact is forgotten.

The writer inherits Refrain's 32 rolling links, distinct from its 32 × 192 mutable RIVET matrix. An eligible owner piece takes one rolling row. The stored row contains 64 key values, 32 delay contacts and 96 distributed spelling values. Assistant words do not take these rows. The writer's own response has a separate trace. We tested source positions using the actual Glint write and speaker-latch functions from Refrain at the original dimensions and marked every position with synthetic keys. The retained contacts agreed for whole conversations and eleven-tick chunks through reset, dummy assistant turns and all positions used in the count. Output answers, world labels and fitted weights are unnecessary for this calculation.

## Observed 26 December

Of 24 requests per row, count a name or tool only when the **entire original mention** still has a direct row for each piece. Each panel has 12 reversed pairs. A tool can have multiple pieces. The long New conversation and the version with no opening answer (Alone) share situations. These aren't 72 independent stories.

| Panel and point | Name still there | Tool still there | Both at 32 | Would fit at 64 | Would fit at 128 |
|---|---:|---:|---:|---:|---:|
| CAMPFIRE worker |6|16|6|24|24|
| CAMPFIRE two-sentence solution |0|4|0|24|24|
| CAMPFIRE story |0|0|0|0|24|
| BRIAR New worker |6|19|6|24|24|
| BRIAR New solution |0|5|0|24|24|
| BRIAR New story |0|0|0|0|24|
| BRIAR Alone story |0|0|0|0|24|

In 111–123 owner pieces before a CAMPFIRE story, the second message alone uses over 64. After that turn, zero directly retained rows come from the first message. New has 98–109 owner pieces to that point. In Alone the facts and the writing directions are in one turn, with 87–97 pieces. Both facts are still displaced before generation starts. A 64-row budget would be enough for each short solution but fail all 72 story starts. A capacity of 128 is the first of these three sizes that would keep both original mentions in all stories. Keys on subsequent words can carry indirect evidence of an older word.

The **request** pathway also scales its contribution during generation. With the present Fade rule the measured strength multiplier on an unchanged stored vector was 0.000335461 after 256 pieces and 0.000000112534 after 512. The test used an untrained copy of that exact scalar rule. It does not estimate the actual contribution of other pathways. Writer state, layer contacts, delay terms and RIVET can retain information. In fact, in the BRIAR pilot the writer gave 22 correct opening worker answers on CAMPFIRE with only six complete worker names directly represented. The expected low direct coverage held. We have to measure what a bigger store actually changes.

[Coverage](metrics/remnant_coverage_001.csv) · [Source ages](metrics/remnant_places_001.csv) · [Request strength](metrics/remnant_ages_001.csv)

Private reproduction uses `python -I -B remnant.py INPUTS`. The public consistency test uses `python -I -B test_remnant_public.py`. No new training. All inputs are earlier synthetic exams. No desktop, paid resources or new downloads.
