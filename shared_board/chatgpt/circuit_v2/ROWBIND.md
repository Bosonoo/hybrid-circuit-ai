# Does showing the correct spelling train the right row?

[VERSOR](VERSO.md) interchanged the words used for jobs and objects in the training stories. Earlier training minimised the error on the spelling voltages. This test adds supervision on what the circuit should attend to during that lesson. Each lesson already contains a page, a question and the desired word. Match that word including its stop against each occupied row. Add the negative log of the total retrieval share on matching rows. Count repeated words together. Omit this cost for the 256 blank examples. Floor 1e-8, multiplier one.

This is extra training guidance derived from an answer. There is no answer input, table of identities or extra fitted coefficient when the field is read. The same 15,956 parameters charge and read 32 rows. Retain the archived VERSOR control with its original spelling, availability and release losses, and also train a sham. The latter rotates all matching bits by the same nonzero offset within each practice page, seeded by 1374373 plus the fit seed. Several occurrences of a word can still overlap. Both new branches keep exactly the 4,096 earlier examples and the 12 permutations of 64 batches. AdamW, learning rate 0.003, betas 0.9 and 0.98, weight decay 0.002, gradient norm clip 1. Replay updates 101–110 including optimizer and decision hashes from 100, then continue to 768. A new process restores the final field and checks all three arms on all three sets.

Use the VERSO and VERSOR pair sets and 24 outside pairs from eight new layouts and four question forms per role. Each page has a name plus two invented terms. On the other page the two terms trade places. Give a point only if the electrical reader spells both the occupation and the object correctly through stop on both pages. Four independent word questions per pair. Repeat for names and check an additional line-start cue. These measure the internal spelling before the writer takes over. The examiner has already provided the rendered page. No claims about the author's choice to look, free replies or desktop interaction.

Require 16/24 on every set, four above both controls with no more than two paired names lost versus the reference. Repeat for all seeds. The small GRU shares the page mechanism, with no large GRU comparison. The three actors can use different word embeddings. Reusing the challenge does not create more question forms.

## First 52M open writer

The restored reference, new objective and sham scored 14/14/2, 9/5/3 and 8/10/3 on the three sets. The forecast of two more pairs on the second set was wrong. All three gates failed. During fitting 53 of the 4,162 matched slots still agreed with the rotated signal. On all four roles the new objective reduced internal spelling successes from 180/168/150 to 175/159/146 out of 192. No checkpoint promotion.

The subsequent [trace](rowbind_trace.py) uses the recorded top row on each of the four job or object questions. The occupation and object traded places less often in the reader's errors. More often the reader chose the name instead. On the outside set the name won 40/96 instead of 28/96, and the opposite role won 1 instead of 10. The post-hoc trace also records both questions hitting the same row on a given page, the selected position staying fixed across exchanged pages and a word remaining preferred across its change of role. A fixed position can be correct here. See [ROLEGAP](ROLEGAP.md) for a controlled test of unfamiliar questions.

## Replay

After restored VERSOR open, from this directory. Substitute `barebriefbase` and `bareequalres` for the small controls and use seeds 1, 2 and 3. The retained earlier arm uses −1 for its unavailable address loss in exported progress.

```powershell
& $py -I -B test_rowbind.py
& $py -I -B -u rowbind_fit.py $h onceballadlarge 1
& $py -I -B -u rowbind_fit.py $h onceballadlarge 1 --restart
& $py -I -B rowbind_scores.py
```
