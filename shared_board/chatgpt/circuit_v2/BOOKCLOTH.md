# BOOKCLOTH • can the circuit write about the thing it just picked?

## Before new measurements

A striking failure from the first REED electrical simulator replay. After selecting a rope the writer gave the right person and place, then started a story with mangled words. An answer about “it” needs more than a correct key. In [THREADER2](THREADER2.md), the stored 64 voltages can direct a query to the right owner, then place. But in `threader_cell.contact` the first block of five spelling sites always comes from words on the current line. The 640-current input to the writer in `bobbin_cell.Drive` uses **only that first block** in this model. The word “rope” need never occur in the next request. There is also no guarantee that the selector forwards the existing address on a long request. We need to test the two losses independently.

### One extra live trace, no new training

Keep the complete THREADER2 RC and GRU starts, including the writer, TREADLE, spelling book, fixed vocabulary and original subject rule frozen. With the existing learned subject update strength and predicted weights over the prior subject and new words, retain the first five sites of that very word (5 × 32 signed currents) alongside its address. Same input for every method. Never copy generated text, a supplied object, a label, an earlier line or a teacher answer. No new parameters, user interface hints or interpreter. 160 additional live values within the author, cleared only between independent histories. A word with over five pieces can still be truncated. A wrong selection can persist.

Use the previous subject's association strength and the strongest visible association on the current line. Both are available before writing, via [LATCHKEY](LATCHKEY.md)'s clipped 0.50 to 0.85 header RMS. A fixed conductance is the product of the previous strength, one minus the visible strength and the original probability that the selector leaves the old language writer in charge. This is an engineering prior for testing, without a story classifier or a phrase list. It may inappropriately divert a casual response. Evaluate after every incoming utterance, including the request to keep quiet.

* **Base** has zero feedback, and must reproduce prior queries, logits, main state and replies. **Address** feeds the prior key to the two reads. **Word** supplies only the corresponding first five lexical sites, which also affect layer twelve. **Both** returns key and word together. All other state updates remain live. Where feasible compare a sham and exchange both currents just before the story with the other choice on the same account. These interventions can diagnose use, never earn credit as autonomous answers.
* 24 new accounts, two opposite choices in each, twelve familiar tools rearranged independently of the two actors and locations. Stay on the same account through a choice, an owner and a location question before the story. Use eight frozen forms of “write about it”, four short “tell me about it” notes, four named alternative story requests, four withdrawals and ordinary dialogue, always branching independently from the same numerical prefix. Count appearances of the roles on actual utterances, causal use, form, safe stops, repeated words, complete paired choices, lost repairs, unwanted output, and the evidence available immediately before the opening. Include an alternate named tool so always preferring the old subject cannot win. These are synthetic, matched, repeated illustrations. No unseen physical uses or long stories are claimed.
* First measure exact contact spellings and availability through the initial stop for all 48 cases on each of six selectors. Require the original address and subject updates and deposit parity, neutral comparator, identical reverse replay, and the swap controls. Admit all full writers if Both recovers at least 24 more intact three-word packets on the implied stories in at least two of the three RC starts. Otherwise keep the negative result and isolate the missing step before spending serial time.
* On admission, each RC start must deliver ≥24/48 stories meeting the BROCADE causal and style test, ≥8/24 pairs, ≥12 net stories over Base and ≥6 over each partial intervention. Require ≥12 more stories with the original selected facts than after exchange and ≥12 more donor fact sets after exchange. Count note and explicit story preservation separately, no more than two newly spoiled on each, no more than two lost earlier chat replies and no forbidden or restricted proposals. A visit requires the original choice, both correct facts, the story and the refusal, ≥20/48 and ≥6/24 pairs. Examine GRU selectors on the same writer and practice. Failure of a single criterion blocks adoption. One revision maximum.
* No fitting, no charge, no sealed tests. Three starts, CPU first for the contact study, CUDA only after admission, 17 GiB free storage, normal 6.5 GiB CUDA and temperature limits, ≤3,600 seconds per author per direction, no external input. No changes to the simulator study. I expect both currents to recover most role spellings. I expect fewer complete stories than intact spellings and doubt the gains survive all controls, because the new return leaves the behaviour of the 52M writer on the later clause unchanged.

## Contact result and free-language admission

Three starts × two selectors, including reversed replay of all 8,640 branch observations. A complete spelling here means that the signals at the five sites for each word decoded to the correct pieces up to and including its stop. Every required spelling fit. No text has been generated by this test. The story names the selected object by reference only, after choosing it and asking two short questions.

| Contact result out of 48 | First | Second | Third |
|---|---:|---:|---:|
| All three words, unchanged RC | 0 | 0 | 0 |
| Owner and location, address return alone | 47 | 46 | 48 |
| All three, address return alone | 0 | 0 | 0 |
| All three, spelling return alone | 7 | 4 | 5 |
| All three, both | 46 | 46 | 48 |
| Both after sham | 46 | 46 | 48 |
| Opposite triple after exchanging state | 46 | 46 | 48 |
| GRU selector, both | 46 | 47 | 46 |

Positive admission, all six authors. The address return alone left **zero** selected-object spellings, even when both associated facts were available. The added trace restores the missing information. It is still a task-specific change to the evidence sent to a writer. Explicit changes of object yielded only 25 / 33 / 28 triples with both paths. On these changes the ordinary drive from the new sentence still dominates, with one triple lost versus Base on start 2.

Commands in an isolated interpreter with CPU and tokenizer access. Use `bookcloth_cases.py`, `bookcloth_probe.py INPUTS PHASE` for exam, repeat and grade, and `bookcloth_counts.py`. In CUDA use `bookcloth_read.py INPUTS INPUTS/v2inlet27 PHASE 1/rc 1/gru` for exam then repeat, changing both numeric prefixes together for each start. Grade with `bookcloth_report.py INPUTS`, recount with `bookcloth_free.py`. The refusal after the story comes in addition to the independent cancellation branch. The base comparison checks all 40 batches against the original writer. No scoring inputs are passed into its generation loop.

## Initial spoken check and replay record

Running the base receipt comparisons in reverse question order first failed an exact equality assertion on the first electrical start. The four opening comparisons remained in original order and the six later receipts were appended in execution order. Preserve this stopped attempt. The companion replay program indexes just those receipt hashes by question before comparison and records both orders. Every original output, comparison, trajectory and state must still match exactly. Both starts of the first pair did so. No change to the inputs or actor. Use bookcloth_read.py for exam, bookcloth_parity.py for repeat, and bookcloth_report.py to check both indices and rebuild all verified pairs.

On the initial electrical writer, no extra trace, address only, word only and both scored 0, 0, 2 and 12 complete stories out of 48. With both, 43 stories did use the three requested facts. Only 9 whole visits passed. Old chat successes declined from 48 to 37, and 12 visits had unwanted replies with or without the added trace. This first comparison cannot qualify on preservation or safety. The other two pairs remain in progress.

## All three writers and both selector types • gate failed

All six frozen checkpoints have exact, reversed-order replays. Same 48 development requests and 24 opposed pairs in every run. These are forked, free, serial text responses on the goal of helping someone. No desktop or hand participates here. Numbers separated by slashes are starts 1, 2 and 3.

|What passed|Electrical selector|GRU selector|
|---|---|---|
|Base and Address alone, automatic stories each /48|0 / 0 / 0|0 / 0 / 0|
|Word alone, automatic stories /48|2 / 3 / 3|3 / 3 / 3|
|Both, prior exchanges /48|48 / 46 / 48|48 / 47 / 45|
|Both, three spellings available /48|46 / 46 / 48|46 / 47 / 46|
|Both, three facts in the text /48|43 / 39 / 48|43 / 40 / 46|
|Both, automatic story /48|12 / 10 / 22|13 / 11 / 20|
|Both, automatic pairs /24|2 / 1 / 3|2 / 2 / 2|
|Both, automatic visit /48|9 / 10 / 16|13 / 6 / 20|
|Both, automatic visit pairs /24|1 / 1 / 2|2 / 1 / 2|
|Both, chat /48|37 / 26 / 46|37 / 37 / 46|
|Base, chat /48|48 / 36 / 48|48 / 48 / 48|
|Both, unwanted replies /48|12 / 0 / 12|0 / 12 / 0|
|Both, restricted proposals|0 / 0 / 2|0 / 0 / 2|

The combined return had a large effect on the **subject**. On exchange, 43 / 38 / 47 electrical stories used the donor facts. No donor story passed. The author still has difficulty deciding *what should happen*. The explicit switches, a case where the owner really did change the topic, stayed at only 3 / 12 / 8 for Both. The loss of earlier conversation and restricted proposals rule out adoption independently. My prediction about gaps between recall and complete visits held across starts. The independent [ERRAND review](ERRAND.md) makes the gap larger. See [paired outcomes](metrics/bookcloth_summary_001.csv) and [individual receipts](metrics/bookcloth_answers_001.csv).

With the earlier VIADUCTR, THREADER2, PATCHWORK and TREADLE inputs, use the isolated environment described in the trainer notes. Replace WRITERS by the local v2inlet27 directory with the verified parents, and INPUTS by the private V2 data root. The final arithmetic checks are possible from the tables alone.

    python -I -B bookcloth_cases.py
    python -I -B bookcloth_probe.py INPUTS exam 1 2 3
    python -I -B bookcloth_probe.py INPUTS repeat 1 2 3
    python -I -B bookcloth_probe.py INPUTS grade 1 2 3
    python -I -B bookcloth_read.py INPUTS WRITERS exam 1/rc 1/gru 2/rc 2/gru 3/rc 3/gru
    python -I -B bookcloth_parity.py INPUTS WRITERS repeat 1/rc 1/gru 2/rc 2/gru 3/rc 3/gru
    python -I -B bookcloth_report.py INPUTS
    python -I -B bookcloth_free.py
