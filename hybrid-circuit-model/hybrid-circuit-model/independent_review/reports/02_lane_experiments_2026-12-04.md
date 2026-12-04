# Circuit AI: quick tests of the lane ideas

4 December 2026, updated 5 December. Written for the project owner ("you" below). These are the small, quick experiments you asked for this evening: lanes in and out, a general lane, typing through a function, a pointer driven from pixels, "in and out of the oven", building on a trained model, and your prune test. Plain language first; file names are at the end.

**Update, 5 December.** The unsteady training reported below was a fault in my test bench, not in the circuit and not in the champion's recipe. I found the cause and fixed it. The details are in section 6. Every toy-circuit score in sections 1 and 2 was measured before the fix, so read those scores as lower limits. Of the three tests I ran again, two rose a lot (copy-typing and one lane per symbol) and the pointer did not change.

## The short answer

1. **None of your ideas is unworkable.** A standard network of the same size learned these tasks from the same signals, nearly all of them to 100%. (It missed one mark: the named target, 79% against 85%.) So the signals as you described them carry enough to learn from: labelled lanes, shared lanes, one squeezed lane, typing through a function, a general lane, a pointer steered from raw pixels.
2. **The toy circuit learned the same things, but slowly, and much of that was my bench's fault.** In the practice I allowed (1,500 updates, about ten minutes) it reached none of the eleven pass marks in the first set. Its nearest miss was 84% against a 90% mark. With four times the practice it got to 89% on copy-typing, then its training collapsed and it finished at 78%. On 5 December I found the cause. My bench worked out the circuit's starting pattern again every 10 updates, and that pattern sometimes flipped. With one fixed start the collapses stopped, and copy-typing passed its 90% mark on all three seeds (95.3%, 94.5% and 93.0%; the last two were seeds I had held back). Section 6 has the details. Apart from copy-typing, one lane per symbol and the pointer, the tests have not been run again with the fix.
3. **More lanes beat fewer.** For the circuit, one lane per symbol was learned fastest, four shared on/off lanes next, and a single squeezed lane hardly at all. The standard network needed two to three times longer for the single lane too. A single universal lane is the hard way. Lanes are cheap, so be generous with them.
4. **A general lane does not learn its job just by receiving a copy.** With the labelled lanes always on, both networks ignored the copy completely: 0% once the labelled lanes were switched off. It learns only if the labelled lanes are switched off part of the time in training.
5. **In and out of the oven: yes, exactly.** Stop, save, close the program, load, carry on gives the same circuit, to the last digit, as training in one sitting. The one condition: the trainer's own notes are saved with it.
6. **Building on a trained circuit: yes, with one rule.** I added a picture port, new inner points and pointer outputs to a trained typing circuit. With the old part frozen, typing stayed exactly as it was. With typing practised alongside, typing kept improving. With neither, typing was wiped out within 200 updates.
7. **Your prune test: it failed your marks, came closest in the text version, and the reason is useful.** After the dedicated lanes were cut, the circuit kept 61 to 76% of its score in the text version (three seeds) and 42% in the picture version. Your mark was 80%. The control, trained without any switching-off, fell to 0% in the text version every time, as you predicted. A short top-up did not close the gap. What survives a cut is whatever the general lanes had already learned to do by themselves. So the real work is getting the general lanes learned first, and the dedicated lanes can get in the way of that.

## How the tests work

- **Toy size.** A circuit with 256 inner points and about 300,000 links, built from the project's own circuit code: the same equations and the same training recipe as the champion, which is about 100 times bigger. Each test trains a fresh circuit for 1,500 updates.
- **A ceiling and a floor.** The ceiling is a standard network of the same size (the kind the project's reports call a GRU), given exactly the same signals. If it learns a task, the task can be learned from those signals. The floor is guessing, or a pointer that does not move.
- **Symbols stand in for letters.** A "word" is a run of 1 to 6 symbols from a set of 8 or 16. Every score is on words, or pointer positions, that never appeared in training.
- **Pass marks first.** I wrote down the pass marks and my own predictions before writing the tests (9:37 pm and 9:55 pm). Where I was wrong, it says so in section 4.
- **Seeds.** Everything ran once (seed 1). Four comparisons were repeated on seeds 2 and 3 with nothing changed in between: copy-typing, the pointer, the four ways a symbol can arrive, and the four-lane version of your prune test. Everything else is one seed. Checks I added after seeing results are marked "added afterwards" and should count for less.

## 1. Lanes in, lanes out

| Test | What it had to do | Pass mark | Toy circuit | Standard network |
|---|---|---|---|---|
| **Copy-typing** | Read a word on labelled lanes, wait for a "your turn" cue, type it back, one output per key (16 keys) | 90% of unseen 4-symbol words with no mistake | 27%, 35% and 39% on three seeds. **Fail** | 100% on all three |
| **Typing through two dials** | The same, but the answer is two output voltages, read by a fixed typing function outside the circuit (4 levels each, 16 keys) | 95% of symbols | 72%. **Fail.** With one output per key instead: 94% | 100% |
| **Two dials, 64 keys** | 8 levels on each dial, words of 1 or 2 | 90% of symbols | 81%. **Fail.** With one output per key: 100% | 100% |
| **Typing at its own pace** | It gets more time than it needs and a "no press" output, and chooses when to press | 90% of unseen 4-symbol words | 66%. **Fail** | 100% |
| **Pointer from raw pixels** | It sees the target and its own pointer as two 8 by 8 pictures and steers with two dials | On target 90% of the time, at positions never practised | 76%, 65% and 74% on three seeds. **Fail.** At practised positions: 99.7% or better | 94 to 95% |
| **Go to the named one** | Two targets; two text lanes say which, for the first moment only | 85% on the named one | 52%. **Fail.** At practised positions: 91% | 79%. **Fail** |

What the rows show:
- **Copy-typing.** The circuit gets short words right (100% of one-symbol words, 97 to 100% of two-symbol words) and falls away as words get longer. It was still improving when the practice ran out. With four times the practice (added afterwards, seed 1) it reached 89% on 4-symbol words at 3,800 updates, collapsed to 2%, recovered, and finished at 78%. The collapses were caused by the bench (section 6). Run again with the fixed start, the circuit passed this mark on three seeds (93 to 95%, in 4,000 updates). Neither network can type words longer than it practised on (8 or 10 symbols: 0 to 3% of words).
- **Dials.** The typing function works as a mechanism: the circuit only sets voltages, and a fixed function outside turns them into key presses. But holding a voltage at one of several exact levels is harder for the circuit than making one output the highest. One output per key is the easier output for typing. Dials suit the pointer, where the thing being controlled really is a smooth quantity.
- **Own pace.** The circuit did learn when to press. It pressed 1.0, 1.9, 2.8 and 3.4 times for words of 1, 2, 3 and 4 symbols, starting on the first beat. Choosing its own timing cost it nothing: at a fixed pace on the same word lengths it scored 60%.
- **Pointer.** Where it had practised, the circuit steers onto the target almost every time, from raw pixels, with nothing borrowed from LFM3. At positions it never practised, the misses I looked at ended about one cell away, on or near a neighbouring spot it had practised. The standard network carries over to new positions better. Two changes I tried afterwards made no difference (a gentler learning rate: 72%; softer input gates on the pixel lanes: 71%). Twice the practice lifted it to 80 to 85%, with or without the fixed start (section 6). That is still below the mark.
- **Named target.** The instruction is only on the lanes for the first two beats of twelve, and the circuit went to the wrong target only 4.5% of the time, so it did hold on to the instruction. Its misses were on the small target, which it often failed to reach (27% when told "small", 75% when told "big").

### How the symbol arrives (8 symbols; mark: 90% of unseen 3-symbol words)

| How each symbol is put on the lanes | Toy circuit, three seeds | Standard network (seed 1) | Updates the standard network needed |
|---|---|---|---|
| One lane per symbol (8 lanes) | 83%, 84%, 67% | 100% | 400 |
| Four shared on/off lanes (each symbol is a pattern across them) | 31%, 33%, 34% | 100% | 300 |
| One lane, the symbol is a voltage level | 0%, 0%, 2% | 100% | 800 |
| One lane, the symbol is the length of a pulse | 3%, 4%, 2% | 99% | 1,100 |

- All four **fail** the mark for the circuit. One lane per symbol comes closest, and the order is the same on every seed. Run again with the fixed start and twice the practice, one lane per symbol passed on all three seeds (100%, 100% and 99.6%; section 6). The other three rows have not been run again.
- The single lane is not unreadable. On one-symbol words the circuit mostly read it correctly (88% by level on every seed; 100%, 100% and 62% by pulse length). What it had not learned in the time was to hold a run of them in order.
- **A small fixed decoder at the entrance helps a single lane** (added afterwards, seed 1). I fed the one level lane to eight input points whose gates open at eight stepped levels, so the level arrives as "how many gates are open". Words right went from 0% to 13%, and symbols right from 26% to 58%. That is still far behind one lane per symbol. In effect the decoder turns one lane back into several, which is the same lesson again.

### The general lane (8 symbols; the general lane carries a squeezed copy of the same symbol, as a pulse length)

Scores are unseen 3-symbol words typed right, toy circuit / standard network.

| How it was trained | Tested with the labelled lanes switched off | Tested with everything on | Tested with the general lane switched off |
|---|---|---|---|
| a. Labelled lanes and general lane both always on | **0% / 0%** | 81% / 100% | 44% / 80% |
| b. Labelled lanes switched off on half the practice | 5% / **100%** | 21% / 100% | 18% / **0%** |
| c. General lane only, labelled lanes never on | 0% / 97% | | |

- **Row a is the answer to "what if the general lane simply takes a copy of everything?"** Nothing forces the network to read the copy, so it does not. Both networks fall to 0% when the labelled lanes go quiet.
- **Row b shows what does teach it.** With the labelled lanes off for half the practice, the standard network learned to work from the general lane alone (100%; my mark was 90%). The circuit reached 5% (**fail**), held back by how hard a single squeezed lane is for it to read.
- **A side effect worth knowing.** After row b the standard network had stopped using the labelled lanes at all: with the general lane switched off it scored 0%. The general lane was always there, so it became the only thing the network relied on. If you want both to work, each has to be switched off some of the time.
- **Does having the labelled lanes around help the general lane to learn?** In this test, yes. With them present for half the practice (row b), the standard network had the general lane working after 800 updates. With the general lane alone (row c) it took 1,300. The circuit got 51% of the symbols right in row b and 25% in row c. I had predicted no help (section 4). The picture test in section 2 pulled the other way, so treat this as open.

## 2. Building on a model you already have

### In and out of the oven

| Check | Pass mark | Result |
|---|---|---|
| Save a trained circuit, close the program, load it in a new one | Exactly the same answers | **Pass.** 4,096 typed symbols compared, all the same; output voltages identical |
| One sitting of 1,500 updates, against two sittings of 750 with a save, a closed program and a load in between | Within 3 points | **Pass.** Identical at every check and at the end (37.5% both) |
| The same, but the trainer's notes thrown away at the break | No mark | Ended at 30% against 37.5% |

- The "trainer's notes" are the running averages the training method keeps for every link. Saved together with the circuit, the file was 5 MB for this size. For the champion's size that would be about 1 GB.
- So a model on this design is not a baked lump. You can stop, save, and carry on next week, on this PC or a rented one, and lose nothing.

### Adding a new port, new inner points and new outputs to a trained circuit

Start: the typing circuit from the oven test (37% on unseen 4-symbol words). Surgery: add a 128-lane picture port, 128 new inner points and two pointer dials. The circuit grows from 298,626 links to 853,022. Then the pointer skill is taught for 1,000 updates, three ways.

| How the new skill was taught | Typing afterwards (was 37%) | Pointer at practised positions | Pointer at new positions |
|---|---|---|---|
| New skill only, everything free to change | **1%** (wiped out within 200 updates) | 99.5% | 49% |
| New skill, with typing practised alongside in every update | **74%** (kept, and still improving) | 99.7% | 55% |
| Old part frozen, only the new parts learn | **37%, exactly unchanged** | 99.5% | 51% |

- **Straight after the surgery, before any retraining:** with the new links fully closed, typing was exactly unchanged (**pass**). With the new links "nearly closed but free to learn", 1.1% of the typed symbols changed and the 4-symbol score moved from 37.1% to 40.6%. That is outside the 2-point mark I had set, so by the letter it fails, although the move was upward.
- **Old skill:** my mark for "practised alongside" was typing within 5 points of where it started. It did not fall, it rose by 37 points, because it was still practising. Freezing kept it exactly the same, as it must.
- **New skill:** my mark was 80% at new positions. None of the three reached it (49 to 55%), so by the letter both marked versions **fail**. In fairness the mark could not be reached at this size: a fresh circuit with twice the inner points reached only 73% in the same 1,000 updates. At practised positions all three learned the pointer to 99.5% or better.
- So "can I build on a model I have paid for, grow it and add to it?" Yes on this design, as long as the old skill is either frozen or practised alongside. Training only the new thing overwrites the old.

### Your prune test

Your marks: after cutting the dedicated lanes with no retraining, the circuit keeps at least 80% of its score; after a short top-up it is back within a few points; and a control trained without any switching-off should collapse when cut.

**Picture version** (the pointer skill; the dedicated port is the 128 pixel lanes; the general lanes carry a lower-detail copy of the same two pictures). Scores are the share of tries that end on target at new positions.

| Trained how | General copy | Before the cut | Dedicated lanes switched off | Dedicated lanes cut out | Share of score kept | After a 150-update top-up |
|---|---|---|---|---|---|---|
| Lanes switched off on half the practice | Half detail (32 lanes) | 77% | 35% | 33% | **42%** | 36% |
| Control, lanes always on | Half detail | 87% | 36% | 27% | 31% | 35% |
| Lanes switched off on half the practice | Quarter detail (8 lanes) | 68% | 33% | 30% | **45%** | 32% |
| Control, lanes always on | Quarter detail | 81% | 4% | 5% | 6% | 24% |
| *General copy alone, dedicated lanes never used (added afterwards)* | Half detail | | 74% | 64% | | 73% |

- **Your first mark (keeps 80%): fail.** The circuit kept 42 to 45% of its score.
- **Your second mark (top-up brings it back): fail.** The top-up added about 3 points. In it, fewer than 1 in 100 of the surviving links changed by any real amount.
- **Your third mark (the control collapses):** it did with the quarter-detail copy (6%). With the half-detail copy it did not (31%), because that circuit had started using the general lanes anyway, without being made to.
- **Which links survive:** the cut deletes 132,096 links, the 31% that listened to the pixel lanes. The other 297,232 are untouched and stay almost exactly as they were through the top-up.
- **The last row changes how to read this.** A circuit that only ever had the half-detail copy landed on target 74% of the time, the same as a circuit with the full pixels (76%). So the general copy holds everything the task needs. The circuits that had both learned the general copy only half as well. My reading is that the dedicated lanes were there to lean on. That is one seed, so treat it as a lead and not a finding.
- **Cutting is not the same as switching off.** In this kind of circuit a quiet wire still conducts, through the gates that open when a voltage is low. Deleting its links removes that pull and shifts the rest of the circuit a little. That is why "cut out" is a few points worse than "switched off", even in the last row where the cut lanes had never carried anything (74% to 64%). There the short top-up repaired it (back to 73%). A top-up can settle the circuit after a cut. It cannot teach, in 150 updates, something the general lanes never learned.

**Text version** (copy-typing; the dedicated port is one lane per symbol).

Scores are unseen 3-symbol words typed right.

| Trained how | General copy | Before the cut | Labelled lanes switched off | Labelled lanes cut out | Share of score kept | After a 150-update top-up |
|---|---|---|---|---|---|---|
| Lanes switched off on half the practice (three seeds) | Four shared on/off lanes | 43%, 46%, 47% | 30%, 36%, 27% | 29%, 35%, 29% | **67%, 76%, 61%** | 34%, 36%, 32% |
| Control, lanes always on (three seeds) | Four shared on/off lanes | 84%, 86%, 86% | 0% | 0% | 0% | 0% |
| *General copy alone (added afterwards, seed 1)* | Four shared on/off lanes | | 32% | 33% | | 28% |
| Lanes switched off on half the practice (seed 1) | One squeezed lane (pulse length) | 21% | 5% | 1% | 5% | 12% |
| Control, lanes always on (seed 1) | One squeezed lane | 81% | 0% | 0% | 0% | 0% |

- **Which rows to judge.** My plan was the one squeezed lane. I had also fixed a rule beforehand: if the first set showed the circuit cannot read that lane in the time, the general copy becomes four on/off lanes. It could not, so the four-lane rows are the ones to judge, and those are the ones I repeated on three seeds. The squeezed-lane rows are there for completeness.
- **Your first mark (keeps 80%): fail on all three seeds, but the nearest of all.** The circuit kept 61 to 76% of its score.
- **Your second mark (top-up brings it back): fail.** After the top-up it was still 9 to 15 points below where it stood before the cut.
- **Your third mark (the control collapses): yes, completely, on all three seeds.** The circuit trained with its labelled lanes always on scored 0% once they were cut, and a top-up did not help. So this test does tell the two apart, which is what you wanted it to show.
- **The cut circuit is as good as the general lanes allow.** A circuit that only ever had the four general lanes reached 32%. The cut circuits are at 29 to 35%. Nothing was lost in the cut that the general lanes could have held.
- **The price of the switching-off.** Before the cut, the circuit scored 43 to 47% with everything on, against 84 to 86% for the control. Splitting its practice between two ways of receiving the same thing halved how far it got in the time.
- **Which links survive:** only 8,448 links are deleted here, 3% of the circuit, because the labelled port is just 8 lanes.

**Putting the two versions together.** What survives a cut is whatever the general lanes had already learned to do by themselves. The cut itself costs a few points, and a top-up repairs that. So the real work is getting the general lanes learned before the cut. In the text version they got as far as they would have alone. In the picture version they got less than half as far.

## 3. What I would take from this for the design

1. **Ports with plenty of labelled lanes.** One lane per character for text, pixel lanes for pictures, one lane per pitch band for sound, a few for the pointer. Spreading a signal over many lanes is what made it easy to learn, in both kinds of network. Nothing inside the circuit decides which lane a signal goes down. The wrapper outside does, by what it wires to what.
2. **A general port, not a single general lane, and train it by switching things off.** Give it several lanes in a spread-out form that is easy to read. During training, switch the labelled lanes off some of the time and the general lanes off some of the time, so that neither becomes a crutch. A copy alone teaches nothing.
3. **Typing: one output per key, plus a "no press" output.** The typing function sits outside and stays fixed, as you described. It lets the circuit type at its own pace, which cost it nothing compared with a fixed pace. Keep dials for the pointer.
4. **Always save the trainer's notes with the circuit.** Then training can stop and start anywhere with nothing lost.
5. **Grow by adding, and protect the old.** New lanes, new inner points, new outputs. Freeze the old part, or practise the old skills alongside the new one. Never train only the new skill with everything free to change.
6. **Prune only what the general lanes have already taken over,** and follow every cut with a short top-up, because even a quiet lane was pulling on the circuit.
7. **Give the circuit one fixed starting pattern, saved with the model.** The collapses in my first tests came from working the start out again during training (section 6). The simplest fixed start, every point at the middle voltage, was enough in my test. In hardware this is a reset line. More generally, fix things at toy size before any big run. A paid run on an unsteady recipe is money spent finding that out again.

Next checks worth running on the same bench, each about ten minutes:
- Done on 5 December: a steady recipe, with the copy-typing mark as the test (section 6). The next check is the first set of tests again with the fixed start, to see which of the eleven marks pass now.
- The fair version of your prune test: a general port of several easy-to-read lanes, and both sides switched off in turn.
- A task with a pause in it: read something, wait in silence, then use it. That is the thing the champion failed in the first report, and nothing in the project trains for it yet.
- The same tests at two and four times the size, to see whether the gap to the standard network narrows as the circuit grows.

## 4. Where my own predictions were wrong

I wrote these down before the tests ran. Right ones are listed too, so you can see the whole record.

- **The practice budget.** I set the marks expecting the toy circuit to pass several of them in 1,500 updates. It passed none of the learning marks. I misjudged how slowly the toy circuit would learn on this bench. Much of that slowness turned out to be the bench's start (section 6).
- **Lanes in.** I predicted that one lane per symbol and the four shared lanes would both pass, and that the single lanes would be slower. *Half right.* The single lanes were slowest. But the four shared lanes did far worse than one lane per symbol in the circuit, which I did not expect.
- **Dials.** I predicted the 16-key dials would pass and the 64-key dials were doubtful. *Wrong on the first.* Both failed, and the 16-key version missed its mark by more.
- **General lane with everything always on.** I predicted under 20% once the labelled lanes were switched off. *Right:* 0%.
- **Do the labelled lanes help the general lane to learn?** Earlier in our conversation I told you the clean port "acts as the teacher". I then wrote down that I expected that remark not to hold up. *It held up in the text test,* in both networks, so my written prediction was the mistake. The picture test went the other way.
- **Oven without the trainer's notes.** I predicted a dip straight after the break and the same place by the end. *Not quite.* There was no visible dip, and it ended 7.5 points behind, on a score that moves about that much between checks anyway.
- **New skill only.** I predicted the pointer would be learned and typing would fall by more than 20 points. *Right:* typing fell from 37% to 1%.
- **Prune, picture version.** I predicted the half-detail copy would pass your first two marks. *Wrong:* it failed both. I predicted the quarter-detail copy would fail on exact hits but still end less than half as far from the target as a pointer that never moves. *Right:* about 1 cell away, against about 3.6.
- **Prune, the control.** Your message and I both expected the control to collapse. It did in every version but one. With the half-detail picture copy it kept 31%, because that circuit had started using the general lanes without being made to.

## 5. Limits

- **Toy size, made-up signals.** Symbols are not real text, and an 8 by 8 picture is not a screen. These tests show what can be learned from which kind of signal and how the options rank. They do not show what a large circuit would do.
- **The scores in sections 1 and 2 were measured with a faulty start.** Scores jumped up and down between checks, and the one long run collapsed twice and recovered. I first put that down to the champion's recipe not suiting a circuit this small. That was wrong. The cause was in my bench (section 6), and the champion's own training script does not have it. Only copy-typing, one lane per symbol and the pointer have been run again with the fix. The one thing I tried before finding the cause, the learning rate at 30%, was slower and not better (copy-typing 1% against 27%; one lane per symbol 41% against 83%).
- **Few seeds.** One to three per result. Where there are three, all three are shown. Two repeats I had planned were dropped to save time: the general-lane test on seeds 2 and 3 (so its table is one seed), and the one-squeezed-lane prune test on seeds 2 and 3, which I stopped part-way (it was at the floor on seed 1).
- **The standard network is a ceiling, not a rival.** It answers "can this be learned from these signals?". It does not have the properties you want the circuit for.
- **Step size.** Two of the typing results fell when the same trained circuit was simulated in finer time steps (by 14 and 16 points on words). Those two circuits had partly learned the simulation's step size. The other results did not change.

## 6. The unsteady training: the cause and the fix (added 5 December)

**The short version**

- **The collapses came from my test bench.** They did not come from the circuit, and they did not come from the champion's training recipe.
- **The cause:** the bench worked out the circuit's starting pattern again every 10 updates. This kind of circuit can rest in more than one pattern, and now and then the start flipped to a different one. The circuit had learned to work from the old pattern, so the score fell to zero.
- **The fix:** one fixed starting pattern. With it, copy-typing passed both of my marks on the two seeds I had held back: 94.5% and 93.0%, with a largest fall of 2 points on each. The bench as it was failed both marks on all three seeds.
- **It carries to the lane test and makes no difference to the pointer.** One lane per symbol ended at 100%, 100% and 99.6% of never-practised words. The pointer stayed at 80 to 85% at new positions with either start, below its 90% mark.
- **Which pattern is fixed does not seem to matter.** The simplest one, every point at the middle voltage, did equally well.
- **Eight ordinary changes to the recipe did not help:** slower learning rates, bigger batches, a capped step size and the like.

### How the test was set up

- **The pass marks were written before any run,** in `pass_marks_recipe.txt`.
- **The task** is copy-typing as in section 1, with 4,000 updates of practice for every recipe.
- **Mark 1:** at least 90% of never-practised 4-symbol words typed with no mistake, on a final test of 512 words.
- **Mark 2 (steady):** a "largest fall" of at most 15 points. The score is checked every 100 updates. The largest fall is the biggest drop, at any check, below the best check so far. In the long run of section 1 it was 87 points.
- **Seed 1 was for choosing.** The rule for choosing was fixed beforehand: the highest final score among the recipes that pass mark 2, and a tie within 3 points goes to the recipe with the fewest changes. The chosen recipe then ran unchanged on seeds 2 and 3, and those are the results that count.

### Round 1: eight ordinary changes (seed 1)

| Recipe | Final score | Largest fall |
|---|---|---|
| The bench as it was: the champion's recipe, unchanged | 89.7% | 60 |
| Learning rate wound down from the first update | 67.2% | 75 |
| Wound down from 30% of the run | 30.9% | 51 |
| Wound down from 50% of the run | 87.3% | 50 |
| A shorter memory in the training method (0.95 in place of 0.999) | 0.2% | 75 |
| No step larger than 1.5 times the recent typical step | 86.3% | 59 |
| Twice as many words per update | 66.2% | 79 |
| Always 4 time steps per beat (the champion's recipe mixes 2 and 4) | 88.7% | 53 |
| Half the learning rate on everything but the link weights | 87.9% | 62 |

- **None passed either mark.** Every one of them collapsed at least once.
- **Averaging the weights did not prevent a collapse.** I kept a running average of each circuit's weights and tested that too. Its checks were smoother. One averaged circuit, the "always 4 steps" one, passed mark 2 with a largest fall of 12, but it ended at 88.7%, below mark 1.

### The cause

- **The collapses line up with one thing the bench does.** Every word starts from the circuit's "resting state", and the bench worked that state out again every 10 updates. Of the 16 collapse starts I could find by eye, 15 fell on one of those updates. In the four runs I checked, the ten biggest jumps in the training loss were all on one of those updates or the update right after.
- **I replayed one collapse update by update.** The replay reproduced the stored loss of every update of the original run, so it is the same run. Around update 1,833 the starting pattern that the current weights would give changed almost completely within three updates. 218 of the circuit's 289 points moved by more than 0.05 V, and 158 of them by more than 0.2 V. Some points went from nearly empty to nearly full (0.05 V to 0.89 V) and others the opposite way.
- **The circuit still worked from the old start.** On the same practice words its loss was 0.30 from the old start and 1.79 from the new one. A few updates later, at update 1,841, the bench adopted the new start as it did every 10 updates. The score went from 51% at update 1,800 to 0% at update 1,900.
- **Why the start can flip.** The bench's "resting state" was where the circuit gets to 0.3 seconds after every point starts at the middle voltage. That is not a true rest: left to settle 100 times longer, 50 to 219 of the points ended more than 0.05 V away from it. The middle voltage is a balance point. A circuit of this kind can fall from it into more than one pattern, a little like a row of switches, and a very small change in the weights can decide which way it falls.
- **This is a property of the design, not a defect.** A circuit that can rest in more than one pattern is a circuit that can hold something. But it means "the resting state" is not one thing, so a model built this way needs a defined start.
- **It was my shortcut.** The champion's own training script takes the resting state once at the start of each pass through the text and then carries the state along. The other agent's later experiments start from a flat middle voltage. Neither does what my bench did.

### Round 2: the start (seed 1)

| Recipe | Final score | Largest fall |
|---|---|---|
| Start worked out again before every update | 95.1% | 27 |
| **One fixed start** (worked out once before the first update, never again) | **95.3%** | **4** |
| Before every update, and always 4 time steps | 92.0% | 7 |
| Fixed start, and always 4 time steps | 96.3% | 3 |
| Before every update, and doubled learning rates | 96.1% | 70 |
| Fixed start, and doubled learning rates | 96.9% | 6 |

- **Working the start out more often does not help.** The flip still happens, and the bench only adopts it sooner.
- **Every recipe with a fixed start was steady and passed both marks.** They finish within 2 points of each other, so by the rule the choice is the one with the fewest changes: the champion's recipe with a fixed start and nothing else altered.
- **Doubled learning rates stayed steady with the fixed start** and reached 80% sooner (update 1,100 against 1,500). I have not followed that up.
- **The step size did not matter.** Each of these scores was within 1.5 points of itself when the same circuit was run at 8 time steps per beat.

### The confirmation on seeds 2 and 3

The chosen recipe ran unchanged on two seeds I had not used for choosing, with the bench as it was beside it. The pass mark, written beforehand, was both marks on both seeds.

| Seed | Start | Final score | Largest fall | Mark 1 (90%) | Mark 2 (steady) |
|---|---|---|---|---|---|
| 2 | Bench as it was | 82.4% | 62 | fail | fail |
| 2 | **One fixed start** | **94.5%** | **2** | **pass** | **pass** |
| 3 | Bench as it was | 88.5% | 66 | fail | fail |
| 3 | **One fixed start** | **93.0%** | **2** | **pass** | **pass** |
| 1 (the choosing seed) | Bench as it was | 89.7% | 60 | fail | fail |
| 1 (the choosing seed) | One fixed start | 95.3% | 4 | pass | pass |

- **Pass.** The fixed start passed both marks on both held-out seeds. I had given that a 40% chance.
- **The bench as it was failed both marks on all three seeds.** On seed 2 it never reached 90% at any check.
- **The step size did not matter here either.** At 8 time steps per beat the same two circuits scored 94.7% and 93.2%.
- **Averaging the weights adds nothing once the start is fixed.** The averaged circuits ended at 94.5% and 92.6%.
- **How long it took.** The checks first reached 90% at update 1,900 on seeds 1 and 2 and at update 2,500 on seed 3.

### Does it carry to the other tests?

Two other tests from section 1, with the same two starts and nothing tuned. Each had 3,000 updates, twice its practice in section 1, on three seeds. The mark for each, written beforehand, was 90%.

| Test | Start | Final score, seeds 1 / 2 / 3 | Largest fall | First check at 90% or more |
|---|---|---|---|---|
| One lane per symbol (unseen 3-symbol words) | Bench as it was | 95.9% / 96.5% / 95.5% | 44 / 39 / 51 | update 2,100 / 2,300 / 1,700 |
| One lane per symbol | **One fixed start** | **100% / 100% / 99.6%** | 16 / 12 / 20 | update 800 / 800 / 800 |
| Pointer at new positions | Bench as it was | 84.4% / 80.9% / 82.8% | 4 / 9 / 6 | never |
| Pointer at new positions | One fixed start | 84.9% / 80.0% / 80.0% | 4 / 20 / 9 | never |

- **One lane per symbol passes its 90% mark on all three seeds, with either start.** Twice the practice was enough for the old start to get there too, so the mark alone does not tell the two apart. What the fixed start changed is how it got there. It reached 90% at update 800 on every seed, where the old start needed 1,700 to 2,300. It ended at 99.6 to 100%, where the old start ended at 95.5 to 96.5%.
- **By my steadiness measure as written, two of the three fixed-start runs are over the limit** (falls of 16 and 20 points against a limit of 15). Those falls came in the first 500 updates, before the circuit had learned the task, while the score was moving between 9% and 51%. After first reaching 90%, the largest fall was 6, 7 and 6 points, and no check was below 89%. With the old start, one seed fell from 91% to 40% after it had reached the mark. So it is steady once it has learned, but it does not pass the measure as I wrote it.
- **The pointer fails its 90% mark on all three seeds, with either start.** The fixed start made no real difference (plus 0.5, minus 0.9 and minus 2.8 points). The pointer was not collapsing in the first place. One fixed-start run had a single dip of 20 points at one check and was back at the next.
- **The pointer's trouble is new positions.** At positions it had practised, all six circuits landed on target 99.9% or 100% of the time. Twice the practice lifted the score at new positions from 65 to 76% (section 1) to 80 to 85%. The standard network reached 94 to 95% in section 1.

### Added afterwards: the simplest fixed start

This was not a candidate and had no part in the choice. I added it after the choice was made, with its own predictions written first, to ask one question: does it matter which pattern is fixed, or only that it is fixed?

- **The chosen recipe** starts every word from the resting pattern of the untrained circuit.
- **The flat start** puts every inner and output point at the middle voltage, 0.5 V. The input wires stay at their own resting level. In hardware that is a single reset line.

| Seed | The chosen start: final score, largest fall | The flat start: final score, largest fall |
|---|---|---|
| 1 | 95.3%, 4 | 95.5%, 5 |
| 2 | 94.5%, 2 | 94.9%, 2 |
| 3 | 93.0%, 2 | 92.6%, 3 |

- **The flat start does just as well.** It passed both marks on all three seeds and ended within half a point of the chosen start on each.
- **So what matters is that the start is fixed, not which pattern it is.** That is for copy-typing at toy size. I have not tried it on the other tests.

### What this changes

- **I withdraw "the champion's recipe does not suit a circuit this small".** The recipe is fine at this size once the start is fixed.
- **The toy circuit is not as slow as sections 1 and 2 make it look.** A run in section 1 lasted 1,500 updates. At update 1,500 of these longer runs the fixed-start circuits stood at 81%, 86% and 77% on copy-typing. With the old start they stood at 25%, 29% and 26%, and section 1 reported 27%, 35% and 39%. On one lane per symbol they stood at 98%, 98% and 93%, where section 1 reported 83%, 84% and 67%. Each of these is one check of 256 words part-way through a longer run, so it is a pointer and not a replacement for running section 1 again.
- **It is still slower than the standard network, by two to four times.** To first reach 90% on copy-typing the circuit needed 1,900 to 2,500 updates and the standard network 600. On one lane per symbol it was 800 against 400.
- **For the design:** one fixed starting pattern, applied at the start of every word or episode. The flat one is enough at this size. In hardware that is a reset line.
- **For the champion:** its script takes the resting state once per pass, so it is exposed to this far less. It would still be worth checking its training log for a jump in the loss at the start of each pass.
- **Not done:** apart from copy-typing, one lane per symbol and the pointer, the tests of sections 1 and 2 have not been run again with the fixed start. Until they are, read their circuit scores as lower limits.

### Where my predictions for this study were wrong

I wrote them down before each round.

- **Round 1.** I predicted that winding the learning rate down earlier would remove the collapses, and that the 30% version would be the best of the three. *Wrong:* all three collapsed, and the 30% version ended lowest. I gave an even chance that a shorter memory or a capped step would remove the collapses. *Neither did.* I predicted the averaged weights would end a few points better. *They did not.* I predicted the unchanged recipe would collapse at least once and end between 70 and 90%. *Right:* 89.7%.
- **Round 2.** I gave the fixed start a 70% chance of removing the collapses. *It did.* I gave "work it out before every update" 40%. *It did not.* I predicted the steady recipes would end at 87 to 91%. *Wrong:* they ended at 92 to 97%. I predicted the replay would show a few points moving a lot. *Wrong in the detail:* more than half of all points flipped.
- **Confirmation and carry-over.** I gave the chosen recipe a 40% chance of passing both marks on both held-out seeds. *It passed.* I predicted one lane per symbol would pass 90% on at least two of the three seeds. *Right, on all three,* though with twice the practice the old start passed that mark too. I predicted the pointer would stay at 65 to 76%, because its trouble was new positions and not unsteady training. *Wrong on the number, right on the reason:* twice the practice lifted it to 80 to 85% with either start, and the fixed start changed nothing.
- **The flat start.** I gave it a 75% chance of being as steady as the chosen start, and a 60% chance of ending within 3 points of it on every seed. *Both held.*

## 7. Where everything is

- **Folder:** `<review>/lane_bench/`
- **Pass marks, written first:** `pass_marks.txt` (first set), `pass_marks_series_B.txt` (oven, grow, prune) and `pass_marks_recipe.txt` (the recipe study of section 6, with each round's list added before that round ran).
- **Code:** `lane_bench.py` (first set), `build_on.py` (oven, grow, prune), `extras.py` (checks added afterwards), `digest.py` (prints every result in one go). For section 6: `recipe.py` (the recipe study; with its default options it trains exactly as `lane_bench.py` does, and `recipe.py selftest` proves it), `collapse_autopsy.py` (replays a collapse update by update), `pool.py` (runs a list of jobs), `recipe_digest.py` (one line per run) and `confirm_digest.py` (the confirmation tables, seed by seed).
- **Results:** `results\*.json`, with the full training logs in `results\logs\`. A printout of every result in one file: `results\digest_all_results.txt`. The two saved toy circuits from the oven test (`results\b1_straight_s1.pt` and `results\b1_half_s1.pt`) are not in this repository, which excludes model files. The recipe study is in `results\recipe\`, with the list of its runs in `jobs.txt`.
- **Nothing was written into the project folder during this work.** This review folder was added to the repository afterwards. The bench imports the project's circuit code read-only. The seven locked files are untouched.
- **The first report** (the check of the other agent's report, the champion re-run and its memory tests): `<review>/reports/01_verification_2026-12-04.md`.
