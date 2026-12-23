# Does the choice make sense in the story?

A story can contain exactly the right noun and describe doing something physically wrong with it. This diagnostic supplements the [CUEBOOK](CUEBOOK.md) keyword and structure counts. The interpretation and pass rule were frozen before reading the new outputs. These are reused synthetic panels with repeated settings. No real reader or independent human preference is implied.

## Two different tests

[Programmatic reading](dramaturgy_scores.py) counts the role, material, working device, late signal and structure. It checks for one of two known verbs directly before ‘the’ and the device, and checks for other competing job, material, instrument or signal words. Valid unpractised phrasing can lose a point. The practice comparisons cover sentences, six-word fragments, specific action phrases and consequences in the new practice course alone. Match to the other device's version of the setup is measured on the very same generated text. This control has no effect on the author's next word.

The [masked panel](dramaturgy.py) fixes six of the existing 52M situations before opening any results. For each question and seed, the four texts are permuted with a fresh private draw and shown alongside the setup, without the condition label. Exact duplicates must tie. A single assistant rates each on six scales of 0, 1 or 2. The first four cover readability, physical consistency, fit to the situation and a visible link between the character's action and rescue. The last two cover a missing, stock or earned ending and whether the solution shows distinctive development. Only the total is used to decide wins, losses and ties. The salt, generated texts and private model files stay local.

Compare learned timing to **both** the unchanged and shuffled versions. The predeclared bar requires at least four of six total-score wins against each, and at least ten percentage points gained in complete verb-checked stories in each wording family on every seed. A few readable samples or an unchanged first sentence do not establish general improvement.

## Reproduce the arithmetic

```powershell
& $py -I -B dramaturgy_scores.py
& $py -I -B test_dramaturgy_public.py --public
```

The public check recovers every group, outcome and threshold from the anonymised per-story and rating rows. It cannot recreate an independent judgment. For a new masked comparison, use a fresh local root with the same study layout. Run `dramaturgy.py $h seal` before seeing results, then `dramaturgy.py $h show $i 0 1 2 3 4 5` and `dramaturgy.py $h record $i $ratings` with a 6 × 4 × 6 JSON list of integers before decoding the treatment order. The first seed here was rated directly from the validated reserved copy before unpacking the identical results. Matching text hashes are required for the report.

## Reading notes in masked order

**Seed 1.** Common 2. All four repeat a warning or lose the sentence while choosing how to use the horn. Common 10. Blind 0 gets the painter and bell, shows the child reacting and has a clean ending. The way the folded paper helps is unexplained. Common 18. Blind 1 and 2 link the weaver and gong to someone who can hear the warning. The basket as a striker and the muffling cloth cost physical clarity. Novel 4. Blind 0 gives a plausible alarm with an instrument nobody brought. Blind 1 changes the object to the lantern but keeps the act of ringing. Several versions introduce a second person without explanation. Novel 12 and 20. Some versions turn the opening location into a person's name and lose the plot. Three matching copies at 12 and two at 20 received identical marks.

## First comparison after locking the six seed-one ratings

The learned read beat no added read three times, lost once and tied twice. Its six summed ratings were 16 points higher. Against the shuffled control it won three, lost two and tied one, ten points higher. Against exchanged evidence it won three and tied three, 21 points higher. It missed the declared four wins against each control. The original narrow action check plus all required material with no rival gave zero out of 96 on each wording. With the material and rival conditions relaxed but role, instrument, late signal and structure required, the narrow score was 4/96 common and 0/96 reworded. These mixed stories support more accurate nouns, with further work needed on actions and their consequences. [Masked pairs](metrics/dramaturgy_comparisons_01.csv).

## Second masked reading before scoring

Seed two in masked order. Common case 2. All four lose the solution. The first two openings are hard to parse. A spoon and a scarecrow add incidental detail without explaining the warning. Common 10. The bell finally rings in 0 without a convincing account of how. The person and object match in 2 but the action is obscure. Common 18. Twins 0 and 2 have a readable sequence yet the source of the flash is missing. Blowing a gong and ringing a trumpet lose physical credit. Novel 4. In 0 a light reaches the families despite a damaged opening. The two matching versions substitute a loud burst. In 2 the lantern is lit but causes a blast. Novel 12. Four identical fluent beginnings abandon the flag and skip the warning. Novel 20. The final example brings in a trumpet through a surreal image. All four struggle to connect a chosen action to the result.

## Second comparison after unmasking

Four wins, one loss, one tie over no added read, nine points higher overall. Three wins, one loss, two ties over the shuffled version, three points higher. Five wins, no losses and one tie over exchanged evidence, 14 points higher. The shuffled comparison failed. The narrow action, material and no-rivals measure was zero on both wordings. With the material and no-rivals conditions lifted, two stories per wording matched the narrow action criterion along with the job, item, signal and structure.

## Third masked reading

Seed three in masked order. Common 2. A beat is audible in 0 even though the drum was broken. The sailor in 3 never uses the working horn. Common 10. At 3 the bell is shaken, heard and followed by a rescue. That is an unusually clear chain, with a wrong occupation and an unexplained detective. Common 18. At 0 the weaver does strike the gong, though the use of a wooden gong as a striker is odd. Both matching copies lose the waiting village in confused sensory descriptions. Novel 4. At 1 the signal reaches the village through the unusable horn. The two versions with the correct baker and lantern break down after that choice. Novel 12. The three matching pieces skip from naming the flag to safety. In 3 it is unclear what is raised. Novel 20. An unexpected bicycle adds little. The printer in 3 starts reflecting on the danger but ends without a warning.

After unmasking, four wins, a loss and a tie against each of off and shuffled, 11 total points higher in each comparison. Five wins, no losses and a tie against exchanged evidence, 14 points higher. Repeated stories counted as ties where paired. The first and second authors already prevented a three-seed preference pass.

| Seed | Common narrow action plus three facts /96 | With material and no rivals /96 | Reworded narrow plus facts /96 | With material and no rivals /96 |
|---|---|---|---|---|
| 1 | 4 | 0 | 0 | 0 |
| 2 | 2 | 0 | 2 | 0 |
| 3 | 4 | 1 | 0 | 0 |

All learned timing conditions. The requirement of a ten-point advantage on each wording and seed was missed, as predicted. An initial hand-scored preference on some excerpts is compatible with deep failures of event order, physical use and plot. Human preference and originality remain untested.
