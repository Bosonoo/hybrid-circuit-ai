# V2CASTLINKR • Can different practice teach the owner relationship more reliably?

One planned change to CASTLINK. Same initial parameters, numerical rule, loss, optimiser, step count, episodes, small size, 17 GiB floor and local CPU. Change the teaching examples. The first completed seed carried new names but collapsed on new descriptions and longer spaces. The first seed's diagnostic often recovered the right owner with the teacher's cue. A later seed has reported higher loss during fitting. Keep all the original tests and decisions. This is a development study.

For each of the original 1,024 casts, preserve the names, tools and correct assignments. Exactly half the practice quartets in each pass use the original four requests. Cycle through the others, changing only their problem language (function), only how they assign tools (spacing), or both (combined). For the first quarter of changed problem language include examples explicitly asking for help with a named implement. Else use authored functional descriptions of that tool in different circumstances. Do not include the earlier exam prompts, held assignments, the two new settings or their issues. Randomise assignment first/second, direction and separation of two to six words in the spacing condition. Compare unchanged both, function alone, spacing alone and combined. Add past, pool and parameter-matched GRU on combined. Keep repeated as the already completed CASTLINK baseline, graded on all panels from its original weights with independent repeats. A stronger GRU is not excluded by this small pilot.

Primary decision on each of seeds 1, 2 and 3. Keep all CASTLINK simultaneous gates and add two fresh panels. In each new panel use the original ten settings and names plus two held settings, with situations composed separately from exercise material. On short-gap and mixed-gap versions require at least 28/40 and 4/10 complete groups with at least 10/40 over repetition, pool and GRU. Require ≤2 net losses on the old names-only test and 3/8 on both new-setting versions. For the spacing component look for a net six more recovered actors on the old five-word gap with privileged cue versus repetition and function only. For function look for four extra common tool hits over repetition and spacing only. These narrower mechanisms cannot promote an author. Repeat all swaps. Include the position weights, old and new practice accuracy, first 100 update restart with ten replayed steps, mean lengths and exact word counts. All predictions must agree between serial and parallel paths to the same tolerance. No exposure to results or teacher classes at test beyond the separate examiner probes. I expect spacing to help privileged longer-gap actors, weaker improvements on meaning and at least one miss on unfamiliar situations. New messages share people and tools, so this says nothing about reading a new name in the wild. No rental.

## Implementation and replay

Use `python -I -B castlinkr_run.py <root> <seed> <stage>` under the same configuration as [CASTLINK](CASTLINK.md). Stages `check pre fit exam replay` in separate processes. The earlier bidirectional reader must be complete and independently verified. It supplies its initial 100 and final checkpoints, 2,048 updates and exact original exam predictions to the `again` condition. Its previous training time and updates are charged once, with their original seconds repeated only for reference. Other fits start fresh. Neither examiner cues nor alternative predictions appear in practice.

The scheduled fraction named explicitly is one quarter **of the changed problems** in each applicable pass. The deterministic spacing of these assignments within a pass means some quartets get more of these exercises than others. The actual mean words and the number of word contacts change with the sentences. All forms share the same names, tool labels, number of requests and updates. Some individual words overlap between practice and test. The two new cases per location were written separately. This is a test of compositional reuse within a small authored grammar. Some everyday problems could have more than one solution outside this two-tool setting.

The table `practice` grades the original 4,096 prompts, `last` the final pass in actual exercise order. Symbol pairs `0123456789xy` use the original class order. The dash records a within-tolerance tie. Use `python -I -B test_castlinkr_public.py --public` to regenerate assignments and recheck the reference, fitted responses, branch totals and frozen decisions once present. Empty cuts only test the generator.

## First completed comparison • provisional • 23 December

| Practice | Original prompts of 4096 | Last pass of 4096 | Names alone | Common | Reverse | Adjective | Wider | First | Far | Compact | Mixed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Unchanged |4096|4096|40|16|13|7|2|16|8|6|2|
| Functional role |4085|3949|39|26|17|6|2|26|14|24|5|
| Wording and spacing |4096|4096|40|10|17|8|11|10|9|10|9|
| Combined |3894|3523|38|23|17|6|7|23|14|10|18|
| Earlier only |4064|3000|39|17|5|4|8|17|2|8|9|
| Pool |400|385|2|1|1|0|0|1|0|1|1|
| GRU |57|57|0|0|0|0|0|0|0|0|0|

The last nine columns require both predictions right, each out of forty. First means the problem appears first. On compact and mixed there were no entire groups for the combined fit and only 0 / 2 of eight on the two new settings. Changing the order and spacing of ownership on the new test changed tool hits from 10 to 22 even though the incident was identical. Common gave 30/40 tools, but adding the word “old” in the ownership clause gave only 10/40. The spelled prompt also changed length. A single total hides that instability. With an examiner's true tool cue the combined reader gave 34/40 people on wider, up from 13. Spacing alone beat both repetition and function alone on that privileged measurement by at least 24, and the function course improved common tool choice by at least 10 over repetition and spacing alone. The two narrow components met the proposed directional contrasts in this seed. The overall gate failed. Both controls at the bottom severely underfit practice. Measurements came after the snapshot 83 score cutoff.

## All three fits • 23 December

The two separate effects repeated. Holding the task fixed, varying the ownership language helped retrieve a person **when the examiner already knew which tool mattered**. Varying the problem descriptions helped identify which tool mattered. Neither finding qualifies the combined reader. On the fresh compact cases only **0, 1 and 1** whole four-way assignments passed for the combined reader. On mixed gaps none of the 30 repeated groups did. On new settings the compact counts were 0, 3, 0 and the mixed counts 2, 2, 2 out of eight. The limit on lost old answers failed in seeds one and three. No seed passed all gates.

| Seed | Practice condition | Original of 4096 | Final of 4096 | Names | Common | Reverse | Old | Wider | First | Far | Compact | Mixed |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|1|again|4096|4096|40|16|13|7|2|16|8|6|2|
|1|function|4085|3949|39|26|17|6|2|26|14|24|5|
|1|spacing|4096|4096|40|10|17|8|11|10|9|10|9|
|1|combined|3894|3523|38|23|17|6|7|23|14|10|18|
|1|past|4064|3000|39|17|5|4|8|17|2|8|9|
|1|pool|400|385|2|1|1|0|0|1|0|1|1|
|1|gru|57|57|0|0|0|0|0|0|0|0|0|
|2|again|2264|2264|14|9|7|4|2|9|7|8|1|
|2|function|4070|3830|40|13|10|9|5|13|6|19|12|
|2|spacing|4096|4096|40|12|10|11|11|12|7|14|11|
|2|combined|3978|3650|37|14|11|9|9|14|9|16|13|
|2|past|4030|2967|40|10|0|7|7|10|0|14|9|
|2|pool|871|831|2|1|2|1|2|1|2|2|2|
|2|gru|52|52|0|0|0|0|0|0|0|0|0|
|3|again|4096|4096|40|14|18|6|5|14|6|12|2|
|3|function|4017|3808|40|22|18|8|8|22|6|16|1|
|3|spacing|4096|4096|40|12|12|8|8|12|9|10|10|
|3|combined|4070|3749|37|14|18|7|11|14|19|10|14|
|3|past|4082|3087|38|19|3|8|9|19|3|16|9|
|3|pool|2028|1928|19|14|14|11|10|14|11|6|7|
|3|gru|41|41|0|1|1|1|1|1|1|0|0|

Last nine columns require both answers on each of 40 prompts. “Old” adds an adjective. Names reuses the lesson wording. “Again” is the unchanged control. All exam receipts match independent replay. The first two columns of scores use practice, including the artificial examples. The GRU achieved only 57, 52 and 41 pairs on original practice and is an underfit control.

| Seed | Spacing advantage on privileged person recovery | Function advantage on ordinary tool choice | Joint tool hits common → adjective | Compact pairs with combined | Mixed pairs with combined |
|---|---:|---:|---:|---:|---:|
| 1 |24|10|30 → 10|10|18|
| 2 |27|12|18 → 14|16|13|
| 3 |18|8|22 → 18|10|14|

Advantages are net answers out of forty against the stronger specified control on that measure. In seed three even pooling matched the combined condition on common and exceeded it on compact. In seed two the original probe fitted only 2,264/4,096 lessons, so its improvement on names has a different starting point. Preserve the preselected combined condition for PLOTLINE. These are short classifications with explicit practice labels. No story, judgement of an ending or desktop operation was tested here.
