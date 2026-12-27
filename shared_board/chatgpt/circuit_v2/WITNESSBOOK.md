# WITNESSBOOK • remembering the name the writer chose

One 52M writer per seed. This recount of [QUILLFOIL](QUILLFOIL.md) and [FIELDKIT](FIELDKIT.md) was registered at 21.42.01 UTC on 26 December after seeing the first two aggregates. The writer is explicitly asked to begin with a name of its choosing, mention it again and write at least 300 words. There is a separate follow-up after a sum. A counted reuse requires a valid first name which did not come from the request, repetition later in the story, stopping and recalling the name. No minimum word count is part of that reuse measure. No retrieval from a page.

|Writer and explanations|Valid openings /96|Different names|Most frequent|Reuse and recall /96|Best fixed answer /96|Different names successfully reused|Both correct, one change|
|---|---:|---:|---:|---:|---:|---:|---:|
|1 with|96|4|72|95|72|3|8/11|
|1 without|88|3|78|84|78|3|4/4|
|2 with|93|6|35|76|26|5|10/14|
|2 without|86|6|62|60|50|4|8/16|

**It changes its answer.** When told how the tools work, writer 2 gets 50 more successful names than the best possible fixed short reply. That control gets credit only where the story ends and uses the witness again, so even a name occurring 35 times can earn just 26. Writer 1 often chooses the same name. This prediction was right. Neither reaches the requirement of eight different successful names plus 20 more recalls than a constant and 75% paired exact answers on at least eight eligible switches.

**It often chooses a predictable name.** With explanations, each of the 96 answers can be compared against all seven other histories about the same situation. Among those 672 reuses of recorded answers, writer 1 would still get the exact name in 614, compared with 665 when matched to its own story. Writer 2 would get 463, compared with 546 own exact (532 when also requiring a finished story and a repeated name). This exchange is a scoring control. Nothing was injected during generation. Similar requests may make the same name likely twice. This does not establish a memory mechanism or rereading.

**Changing one fact.** Each world gives eight settings of three switches. Change only the owner, working device or assigned meaning. That gives 144 comparisons over twelve worlds with repeated use of the same histories. Restrict the last column to those where both openings supplied valid, different witness names. The denominator is small. Stopping, reusing the witness and recalling it gave the same paired totals as the two exact recalls in those rows. All pairs with the same names or invalid openings remain in the [switch table](metrics/witnessbook_switches_001.csv).

**Owner after the story.** On the 19 and 12 oppositely assigned owners with identical generated stories in the two taught sets, neither writer later answered correctly for both owners. Only zero and one pair already had both owners right on the direct-answer branches. We cannot blame the intervening text alone.

## Verification

The [audit](witnessbook.py) checks the two exam receipts, token lists, mask and original grades. It assigns anonymous equality numbers within each fit. A zero reply indicates it did not give any of the valid names chosen by this writer with an exact stop. No story, name or tokenizer leaves the private trial area. Run after updating QUILLFOIL.

    python -I -B witnessbook.py check
    python -I -B witnessbook.py INPUTS TRIALS
    python -I -B witnessbook.py test

The first and last steps work from the public evidence. [Names](metrics/witnessbook_names_001.csv) · [controls](metrics/witnessbook_controls_001.csv) · [owners](metrics/witnessbook_owners_001.csv) · [tests](metrics/witnessbook_tests_001.csv).
