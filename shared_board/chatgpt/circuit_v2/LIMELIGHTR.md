# Reading a familiar role in a different sentence

[PLAYBILL](PLAYBILL.md) changed the question and the page separately. The first large writer lost more complete sets when changing the page. Here the reader still has the [on-time sentence trace](LIMELIGHT.md). Change only how words and order are paired in its practice lessons.

[Protocol](LEDGER.md) · [Practice pairs and held panels](limelightr_cases.py) · [Training and restart](limelightr_fit.py) · [Predictions and role scores](limelightr_scores.py) · [Preflight](test_limelightr.py)

## Why two new lessons?

There are 12 arrangements of a character, an object, a place and a time. Each has an action, a preposition, a determiner and a time modifier. In the coupled course those four words are fixed for each arrangement. In the varied course each takes three possible values. Nine combinations occur in each order, with all nine possible pairs for each two cues. This design breaks the pairing of cue and order at fixed cost. It does not cover every four-way combination.

Within each question type and each direction of the item and place swap, count the occurrence of every word including capitals. These inventories must agree exactly between courses. Check the same name, object, place, time, prompt, output spelling, stop, number of word contacts and same schedule on corresponding trials. Sentence order changes across lesson pairs. Some reversed examples deliberately put a non-place in the place role. The two courses share the same 384 continuation and 256 empty examples. The comparison with the old timely course has a different sentence inventory.

The controlled change is in practice. Both new contacts have 15,956 trainable parameters. Each learns for 768 AdamW updates of 64, learning rate .003 and norm clip 1. Keep the frozen writer and the unmodified 32 word contacts, using the first terminal mark to lower the current for the next sentence. Repeat ten updates from 100, then restore and score in a separate process. The small GRU and small circuit use the same visual mechanism. There is no matched 52M GRU.

## What would earn credit

Repeat the three old panels, verifying the original timely and prior outputs exactly. Add 48 longer pairs in other sentence forms with new words and four family variants of the question. The visible pages mix two opposing accounts. Use each one in both orders. The target outside the actor is the requested spelling and stop. Require all four answers on both sides. For the varied fit also remove timing, then separately ask one name question in place of all four questions. The first control removes the new timing signal and reinstates the original positional feature. Neither alters deployed weights.

Require 32 complete pairs and 40 per question, preserving names within two of the prior reader, on each panel. Require at least four additional complete pairs over both the original and coupled comparisons on each changed original test. Keep at least 46 when the original familiar result is 48. The additional longer set has its own gate. Report internal spelling separately from actual replies, clicking, and writing. A fit is provisional until its restart and the independent seeds.

```powershell
& $py -I -B test_limelightr.py
& $py -I -B -u limelightr_fit.py $h onceballadlarge 1 open
& $py -I -B -u limelightr_fit.py $h onceballadlarge 1 open --restart
& $py -I -B limelightr_scores.py
```

## First 52M writer

A change in the teaching material alone failed to solve the question. The original timely reader completed 48, 20, 23 and 2 pairs on familiar pages, new wordings, swapped roles and the longer set. Holding the practice size and word inventory constant, training with cues coupled to order yielded 33, 12, 12 and 4. Varying cues within each order gave 24, 16, 18 and 1. Each denominator is 48. The varied practice gained four and six over the coupled version on the middle sets, but lost nine familiar pairs and three long pairs. It fell short of the original on all four. The result is replayed. Other fits are pending.
