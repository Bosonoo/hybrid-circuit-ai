# CHAPBOOK • Does the language of a request change which story gets written?

MARBLING's three plain writers produced 137/144 familiar story structures. In the same outputs 2,482/3,007 sentences matched practice. An evacuation displaced a boat dispute, a climb and a library. The forecasting projection failed. TWOENDSR improved relational reading on familiar verbs, with no unknown-verb transfer. Test the story writer on a genuinely competing pair of plots and the same set of people. Keep the same 52M OPEN parents, seeds 1, 2 and 3, the same MARBLING 96 slow plus 32 immediate response currents, self-writing trace and 5,071,147 fitted coefficients. One policy, no script in generation, teacher, supplied answer, choice list, copying or forced length. This tests direct language. No desktop credit or comparison to a matched 52M GRU.

Compare the untouched parent and three trainings from it on identical words. All get mean per-response-stream next-piece loss and the same 0.35 auxiliary supervision for request kind, hero, device and setting where specified. At training time construct four owner requests from a single imagined situation. Swap the two people's tools and independently change what has gone wrong. The different problems require different tools. Reverse ownership with the same problem to change the solver, or change both to keep the solver and change the action. Require equal written prefixes before each of those two contrasts in every training quartet. Use the first differing piece in each paired response. This may be within a word. Plain assigns no additional loss. Focus assigns an extra 0.25 times ordinary cross entropy at those decisions. Contrast instead adds 0.25 times softplus(2 + alternative logit − true logit), averaged over the same positions. Compute all losses in all arms. These are training-only interventions, with no direct answer projection, competing branch or additional cue during generation. Earlier prediction targets are removed. Compare the same 1,024 steps, eight streams, 768 slots, optimiser, clock, teacher path, LR ramp and clip as MARBLING. Require zero-influence initial parity, causal update, exact restart of ten updates from step 64, independent forward replays and local verification after return. Save practice and scoring code before the first fit. Inspect practice only for implementation faults. Never revise thresholds after unmasking.

Four story streams per update with an incidental choice absent from the request, an aside, recall of the person and a small keepsake from what was written, and a correction. Remaining streams cover diverse short original stories or other conversation, direct requests, correction, waiting and ordinary replies. Use authored synthetic language only. Reserve all held requests and both names together in each setting. In each setting all four versions share names and topic and differ in the two decisions. Ten settings practised with other names and two entirely new settings, fixed order. Evaluate all four versions on two unseen owner wordings per setting with the same random draws across all treatments and variants. Each wording has 40 new binding cases and 8 new-setting cases. The accounts repeat across seeds. Keep the same six open story requests and six non-story prompts as MARBLING as an explicit retest, including all silence. Score 24 of each of the four old skills. No repeated requests until a better story appears. Use temperature 0.8 on drafts up to 768 pieces and the six open stories up to 2,048. Greedy for other replies, including up to 12 pieces on each of four subsequent questions, following the actual generated story in continuous state. No page supplied. Request, tokens and user/assistant markers are all the inputs.

For each studied setting identify the first of the known names and first of the twelve devices in the free draft, plus an occurrence of the indicated effect after the appropriate device using the fixed stem list. Require an actual stop, 100 words, five sentences, no repeated 20-word passage and no more than half of sentences exact practice matches after folding known names. Require the first name and device both right and the indicated effect, plus the same chosen detail in the first and last portions. Score the person and object replies against this story, with an independent interruption and real name correction. Report every component including raw structure, exact overlap, effect, identity, choice, own-detail recovery and changed reply. A keyword pass alone is insufficient for literary conclusions.

In every seed on each wording require at least 24/40 right person and device together, 16/40 with effect, 12/40 satisfying the writing checks together and eight complete histories after all four subsequent replies. Require four of ten settings to get the person and tool right under all four interventions and 4/8 on the new settings. At least 20/24 in each older test with no more than one net loss. For a contrast-specific result require at least six extra right assignments, four extra successes with consequences and two extra whole histories over both fitted controls on each wording per seed. Report gains and regressions even on failure. Predict more diverse stories than the flood course, improvement in choosing a device with contrast, and too much copying or drift for any fit to clear all gates. An unearned ending or a forgotten premise still counts against quality in a separate masked read.

Use the verified public and synthetic weights-only inputs and numerical synthetic lessons solely. No external owner material. Local verification, timing and independent process checks before any rental. One worker at a time. New incremental cap USD 10, no more than USD 80 cumulative including protected costs, within the USD 200 project limit and preserving USD 40 reserve. At most four orders, live billing, active-contract and rate checks, returned data bounded, full margin of at least 25 percent and independent 9,000-second maximum. Release on failure or verified recovery. No size increase.

Lock the automatic rubric more precisely before fitting. Count all 12 distinct first-name forms and the exact 12 whole-word tool forms. The first named hero and first device both have to be right. For the callback require exactly one listed kind of keepsake in the entire story and its occurrence in both the first 35% and last 35% of the words. This rewards a choice, not its literary use. Earlier predicates on punctuation, faulty symbols and actual stopping apply. The old four-condition requests are the ones from SEAFOLD. With different people, devices or edited words after a fork, the next observed input is still the model's actual last action.

The scene premises cover a puppet theatre, a snowy station, a well, a glasshouse, a campsite, a boat, a parade, a toy stall, a farm and a museum. Reserve a library and a workshop from the lesson worlds. There will be no flooding village in the new writing practice. The old four non-story test categories, the independent six general requests and the separate open writing requests must remain in the score. Register the human-readable content of the frozen exercises in source, and validate that the free reply and logit loss use the ordinary 4,096-piece alphabet.

[Writing baseline](MARBLING.md) · [Masked reading](LAMPLIGHT.md) · [Direction](TWOENDSR.md) · [Model provenance](SEAFOLD.md) · [Costs](COSTS.md)

## Reproducing this comparison

Keep local paths out of the research directory. Supply the private experiment root as `$h`, set `CIRCUIT_V2_HOME` to its resolved value and use the same 4,096-piece alphabet and the [verified seed-specific OPEN exports](SEAFOLD.md). Run once into empty output folders. Start the original control with no fitted changes. No live device or provider call is part of these scripts.

```powershell
foreach ($i in 1,2,3) { python -I -B chapbook_data.py $h $i }
python -I -B chapbook_checks.py $h
$parent = Join-Path $h v2seafoldcourse1
$course = Join-Path $h v2chapbook1
foreach ($arm in 'plain','focus','contrast') {
    python -I -B chapbook_train.py $parent $course cpu $arm pre sample
    python -I -B chapbook_train.py $parent $course cpu $arm fit sample
}
python -I -B chapbook_read.py $parent $course cpu original probe
python -I -B chapbook_pack.py $h 1 2 3
```

The separate CPU sample uses two stories from each of three real batches. Every arm matched the original before training, restarted from update one and repeated updates two and three identically. Text loss measured at update three was 3.76078 / 3.76139 / 3.76147 for plain / focus / contrast. This tiny check cannot show a quality gain. The time-parallel versus serial activity comparison peaked at 1.50e-7 or less. Changing later input and activity left earlier outputs identical. Rolling questions do not forcibly reset the state. Each training-only course archive was regenerated independently and compared byte for byte. The 14,213,120-byte supplement for each fitted seed contains only the three model and training scripts, synthetic numeric practice material, query IDs, random draws and metadata.

On a compatible CUDA Linux machine use a fresh disposable directory with the allowlisted parent and matching course as prepared above. Use Python in isolated mode. In each seed run `python -I -B chapbook_read.py . . cuda original exam` then `python -I -B chapbook_read.py . . cuda original replay`. For each of `plain`, `focus` and `contrast` run the following with that arm supplied as the first shell argument. These commands grant no rental or upload permission.

```sh
python -I -B chapbook_train.py . . cuda "$1" pre course
python -I -B chapbook_train.py . . cuda "$1" fit course
python -I -B chapbook_read.py . . cuda "$1" exam
python -I -B chapbook_read.py . . cuda "$1" replay
```

The fit phase loads the private step-64 state and requires updates 65 through 74 to replay exactly. The exam and reverse replay use separate processes. The original, ordinary, focus and contrast runs use identical random draws. Read only bounded numeric results through `chapbook_wire.py` and `chapbook_receive.py`. On return `python -I -B chapbook_initial.py $h $i $k` checks the local receipt sequence number `$k` for that seed and reconstructs the exact model. Local check cases use the first twelve retained answers. No generated passage, ordering key, identifier or checkpoint belongs in the public tables.

The local reader and causality tests preceded the three-step rehearsal. [The loss](chapbook_train.py) uses eight matched decision labels per full update. For every one of the 4,096 main stories in each seed the opposing drafts have identical response pieces up to the position being tested. Across the three lessons 24,576 such positions were checked. The 28,453-value live state passed a separate 32-step reader probe. The longest examples used 391 / 393 / 402 positions. In the training-language check the scripted examples all failed the writing rule even though the story generator put the names and events in the expected places. See [the teaching check](chapbook_teacher.py). For compression before a transfer, use the same [bounded lossless path](marbling_light.py) as MARBLING.

Run `python -I -B test_chapbook_public.py --public` against the published numbers. If tables are absent the script says so. The [masked reading](DUSTJACKET.md) tests a different question. The complete story must make sense to the reader. A stem and a punctuation mark cannot establish that.

## Local preflight • 23 December UTC

All three seed-one initialisations matched, the 5,071,147 fitted coefficients took gradients, and each local rehearsal recovered updates two and three exactly in a second process. Update times at two streams were 14.765 / 14.809 / 13.194 seconds median for plain, focus and contrast. The initial text loss was 4.37257 each and the three-step endpoints 4.17223 / 4.17600 / 4.17609 on different practice batches. These early losses establish training and restart only. Six checks per method found the batched and serial behaviour consistent to less than 0.00001. All 8,192 teaching positions per seed passed inspection. The three regenerated 13,957,120-byte numerical archives compressed and expanded without a single differing byte. Transmission sizes are 1,413,853 / 1,413,956 / 1,417,577 bytes for the appendices only. The verified parent weights do not include any local visit or optimiser state.

The MARBLING baseline at eight streams on an RTX 4090 took a median of 0.09070 seconds per update across the nine run medians. Its longest full contract, including transfers, fitting, evaluation and recovery, lasted 2,217.762 seconds. At 25% more time this would be 2,772.203 seconds, well inside the independent cutoff. This is a planning estimate from a similar task, not a matched hardware benchmark. Each proposed order must fit inside USD 2.50 including margin for the full window. At 18:24:14 UTC all 44 earlier project workers were confirmed removed, USD 29.637 posted and USD 40.02989 protected. No model or raw responses enter the publication.

## First fit • 23 December UTC

For the first independent starting point the new course created longer stories. It did little for cause and effect. Of 40 assignments with familiar settings, ordinary training made **40** long enough, stopped and punctuated. It got **seven** opening people and devices right at the same time. Only **one** had the expected effect word after this, a permissive test. It got none of the four-variant groups right. All six open requests were scored regardless of silence. [Masked reading](DUSTJACKET.md) found no improvement.

| Wording and training | Right person | Right device | Both | Both and later effect | Story structure | Sentences matching this course | Keepsake twice in position |
|---|---:|---:|---:|---:|---:|---:|---:|
| Familiar, original | 16 | 13 | 3 | 0 | 0 | 0/134 | 0 |
| Familiar, plain | 18 | 16 | 7 | 1 | 40 | 290/606 | 1 |
| Familiar, focus | 21 | 20 | 10 | 1 | 36 | 158/584 | 1 |
| Familiar, contrast | 16 | 18 | 8 | 1 | 33 | 193/596 | 1 |
| Reworded, original | 14 | 6 | 2 | 0 | 0 | 0/65 | 0 |
| Reworded, plain | 17 | 6 | 0 | 0 | 33 | 216/516 | 0 |
| Reworded, focus | 19 | 10 | 5 | 2 | 31 | 128/546 | 1 |
| Reworded, contrast | 17 | 5 | 1 | 0 | 26 | 143/478 | 1 |

On the eight assignments outside the ten settings the person and device together scored 2 / 0 / 4 / 2 with familiar wording and 2 / 1 / 3 / 0 reworded, original through contrast. No strict written success or full history in any of the 384 outputs. Older recall, update, talk and stopping out of 24 were 23 / 21 / 0 / 0 originally, 24 / 18 / 5 / 24 plain, 24 / 22 / 3 / 24 focus and 24 / 17 / 2 / 24 contrast. This first test favours focus over contrast on matched choices. None is a deployable writer. Median step times in seconds were 0.11493, 0.11489 and 0.11570. Each recovered version reproduced 12 of 12 sampled retained replies locally.

## Seed two • 23 December UTC

The second seed matched all 12 old replies per version in the independent restore. On the ten common settings and their four assignments, person and tool together were right 5, 5, 7 and 2 times of 40. The four rows always include the original parent.

| Wording, version | Person | Device | Both | Effect | Structure | Practice lines | Callback |
|---|---:|---:|---:|---:|---:|---:|---:|
| Familiar, original |11|11|5|0|0|0/48|0|
| Familiar, plain |20|9|5|2|33|255/554|3|
| Familiar, focus |21|15|7|1|33|150/565|2|
| Familiar, contrast |11|15|2|0|36|231/660|0|
| Reworded, original |3|4|0|0|0|0/45|0|
| Reworded, plain |15|7|3|1|29|199/476|2|
| Reworded, focus |15|10|3|0|26|99/447|3|
| Reworded, contrast |10|5|2|0|23|102/417|2|

New settings, 8 trials each, both right 1 / 0 / 3 / 0 on familiar wording and 0 / 0 / 0 / 1 on distant wording. Zero written successes and zero entire interactions over 384. On 24 old examples per skill the scores for recall, update, talk, stop were 19/19/2/0, 23/22/5/24, 23/22/5/22 and 21/22/5/24. Median time per fit step was 0.09869, 0.09965 and 0.09975 seconds in training order. The manuscript tests had already been graded before this count. A gain in passing structure again did not provide the requested event.

## Seed three and decision • 23 December UTC

All four parents or trained copies reproduced 12/12 retained replies locally. Again the following rows use 40 requests apiece.

| Wording, version | Person | Device | Both | Effect | Structure | Practice lines | Callback |
|---|---:|---:|---:|---:|---:|---:|---:|
| Familiar, original |5|7|1|0|0|0/54|0|
| Familiar, plain |17|16|7|1|35|279/558|3|
| Familiar, focus |18|14|9|0|36|129/606|1|
| Familiar, contrast |15|14|7|0|35|181/580|1|
| Reworded, original |8|2|1|0|0|0/44|0|
| Reworded, plain |16|9|2|1|30|219/496|0|
| Reworded, focus |21|16|11|0|35|101/559|0|
| Reworded, contrast |19|6|4|1|31|123/529|1|

On new settings both were right 1 / 0 / 2 / 1 of 8 familiar and 1 / 1 / 0 / 1 reworded. The older recall, update, talk, stop totals were 22/21/2/0, 24/24/4/24, 24/23/4/24 and 24/24/4/24 out of 24 per skill. Median step times 0.09846, 0.09876 and 0.09940 seconds. Across three seeds, four versions and 96 repeated requests each, no strict story or complete visit in 1,152 attempts. The [separate masked reading](DUSTJACKET.md) also found no case for promotion.

On the familiar settings, the focus course improved simultaneous person and device mentions from 3 to 10, 5 to 7 and 1 to 9 of 40. It did not carry that through to an effect in most trials, and the contrast course did not reliably beat focus. Keep the parent. These are short, synthetic, text-only tests. A template-shaped reply or the appearance of two requested terms can still give the wrong account of the event.
