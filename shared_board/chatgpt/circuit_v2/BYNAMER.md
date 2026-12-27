# BYNAMER • let a strong memory bring the right subject back into focus

## Registration before looking at these reads

[BYNAME](BYNAME.md) could follow unfamiliar labels at a supplied address. It frequently chose the wrong address unaided. On “Where is it?” even a correct place came without the object in all 144 ordinary trials. The spelling read was then looking for an object among the words “where is it”. A gallery of missing words is a poor way of answering a follow-up. Can the **same** mixing operation compare the current candidate with earlier evidence before reading out a reply?

### One change

Use the frozen [PLAYHOUSE](PLAYHOUSE.md) Linked writer and the three **protected** BYNAME calibrations. No optimisation. Keep the 64 by 256 association bank, earlier subject (64 address plus 160 spelling), and previously learned decision to update it. No selector labels, string rules, question numbers, extra prompts or retrieved text. No new persistent variables. No separate controller.

At each message compare the previous subject and all valid word addresses in the current message. Normalise the address for comparing angles, preserve the actual amplitude for testing evidence. Strength is the RMS voltage of the address portion of the first memory read, using the same clipped linear gain from .50 to .85 as WORDSPOT. Weigh each location by the softmax of **12** times address agreement with the original query plus **16** times memory strength. Use the weighted address and spelling together, mixed with the original in proportion to the largest strength. Normalise the returned direction after summing. Also let the weighted candidate update the **existing** subject under its original learned write level. Do not alter any write to the main bank, permission computation, number of reads or stopping threshold.

Compare **old**, **read** with unchanged subject, **both** with read and subject, **flat** with equal support at every valid site, and **moved** with the true strength rotated one place inside the valid candidates. Include the earlier BYNAME timing comparisons with every choice, all via the same implementation. Use the phase where each link must be supported to decide the depth. Require parity with the original protected BYNAME during Old. Flat and Moved are controls for the added competition and the placement of evidence. Keep the three starts separate. Repeat in reverse order. Unit check zero evidence, no subject, padding, address swap and clipping. No condition supplies a hand-picked answer or the correct depth. The four-read settling mechanism retains the prior assumption of an object, holder and endpoint at the end of the chain.

### Gates

Use the same development histories as BYNAME for diagnosis. Add a separate **fresh** version of all five panels with 12 different accounts per panel, held pairs of unused labels, reversed lesson order and changed positions. Preserve every failed BYNAME result. No fit on these panels. Require no repeated opening or label with the previous test, and pin all prompts before scoring. Keep ordinary, meaning, changed wording, extra distance and unknown each at 12 groups of four histories per start. Also check for false activation of the known triples and recent subject when nothing in the new question was defined. Here a correct internal spelling means exact pieces in the proper order including stop. Listening, silence and real wording require the separate author test.

On both sets report all-nine success, individual components and compare changes, including the extra cost relative to a single read. Require the prior thresholds for a general gain (32 of 48 on Meaning, 6 of 12 groups, 20 Wording and 16 Distance, ≤2 Ordinary losses versus original, ≥12 more than base read, ≥8 more than displaced timing). Additionally require ≥36 Ordinary, ≥8 more strict Meaning than Old on average across starts and more than Moved on every start, no more than two extra false triples at unknown holder queries compared with Old. For a diagnostic author replay on the preselected Both arm on all starts require on **each** set and start ≥12 Meaning, ≥24 Ordinary, ≥8 more Meaning than base read and no additional false known triples on more than 2 unknown holder trials. No extrapolation to unrestricted conversation.

I predict that returning the prior subject alongside available words will repair Ordinary and benefit the weaker second start on Meaning. Expect less on changed definitions where the bank already fails at the supplied address. If the old subject overrides switches, test competition among new evidence separately. The spellings alone never justify authorisation to act.

Local CPU, one hour per phase per seed and under 1 GiB additional files with 17 GiB free. No rentals, uploads or desktop use. Any admitted generation uses the existing author limits with a separate prompt and safety registration before examining outputs.

## Replayed result • promoted too many old subjects

All three frozen parents and both exams agreed with their independent runs in reverse order. Old matched the original BYNAME contacts and full hashes. On each line the required score is nine spellings, including stop, across three questions. Each of 12 assignment groups is probed four ways. The second set uses the 72 unseen labels selected in [the generator](bynamer_cases.py) by spelling length alone.

|Of 48|Earlier assignments, starts 1 / 2 / 3|Fresh assignments, starts 1 / 2 / 3|
|---|---|---|
|Meaning with Old|31 / 10 / 42|39 / 23 / 32|
|Read only|35 / 29 / 44|42 / 47 / 36|
|Both|**44 / 41 / 45**|**48 / 48 / 44**|
|Flat competition|38 / 33 / 44|42 / 46 / 36|
|Displaced strength|0 / 1 / 0|0 / 0 / 0|
|Both, Ordinary|46 / 45 / 46|48 / 48 / 48|
|Both, new wording|25 / 14 / 10|32 / 22 / 12|
|Both, one additional link|47 / 37 / 46|44 / 43 / 43|
|Both, wrong familiar triple at unknown holder|6 / 6 / 4|1 / 4 / 0|

Both had 9/8/10 and 12/12/9 complete groups, of 12. The weaker second start improved most on the earlier set. The hypothesis that changing the competition alone could preserve other behaviour failed. Only 1/6 start and deck combinations satisfied all the local requirements for a benefit and only 2/6 admitted the author. Every Old control had zero familiar triples at an unknown holder. After the decision, the old subject won the new competition in 20 of 21 false triples (16 of 16 and 4 of 5). This is an association to test. It does not by itself establish a cause. No author, no real device and no claim of spontaneous recall.

The timers measure a 48-history batch in a loaded single-thread CPU process, using the earlier ordinary contact and then the revised calculation including the four reads. Median contact in Both across these runs ranged from 30 to 43.5 ms versus 18.5 to 28.6 ms. They are not the latency of a single companion. See [all timing](metrics/bynamer_timing_001.csv), [results](metrics/bynamer_decision_001.csv) and [paired changes](metrics/bynamer_change_001.csv). Additional compute charge $0.

With the private study root run `python -I -B test_bynamer.py` then `python -I -B bynamer_run.py ROOT exam 1 2 3`, repeating with `repeat` and `grade`. The public verification `python -I -B bynamer_counts.py` needs no model. The packed scores record item, person, place, opposite and either known triple in bits zero to four. The prior subject uses index zero.
