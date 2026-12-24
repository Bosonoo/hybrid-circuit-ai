# STORYMARK • A writer illustrates its own work

Precommit 2026-12-24 02:17:32 UTC. [LINOCUT](LINOCUT.md) can draw twelve familiar objects, provided it gets the choice. [PAGETURNR](PAGETURNR.md) can use visual evidence from a confirmed sheet. Neither establishes that changes in the writer's own work will cause the right picture. Check that chain in one new numerical policy with the 52M author and two reasoning passes. Keep the earlier safety failures in view. All work is synthetic and local, 17 GiB floor, USD 0, no real inputs or external screens. One allowable revision after the registered attempt.

## What is learned

* Present the existing 800 × 450 calibrated owner field and prior visible page, with timing, cursor and key echo unchanged. The paper button is a coloured clickable region on **every** unfocused owner turn. Its location varies with layout and never signals the answer. It opens the blank sheet only on a real simulated press and release over the same target. Read the resulting sheet and move the pen with [LINOCUT](LINOCUT.md). No device name, trigger, expected length, source text, coordinate, target curve or command schedule enters the policy. Report the overhead of the marked UI. It does not show that an uncalibrated Windows application is usable.
* One action choice trained on visible instructions selects whether to hold, let the earlier writer respond, or illustrate what it has written. Holding can fail valid writing tasks. Drawing requires a live object drive. While typing, advance 131 per-word contacts on individual confirmed characters. Keep a bounded record of these known words through a turn, without a second text buffer. Also compare reading the actual previous page optically and never consulting it. Both use the same inherited 131 training words, ASCII segmentation and a learnt projection into twelve object currents plus unknown. Change the evidence and judge what actually happens on the paper. Labels for activity and object identity are for training and examination only.
* Fit a small native gated population and a parameter-matched GRU comparator from the same synthetic instructions, word activity and action targets. Also shuffle the lesson-to-object assignment with the same instruction targets. Optimise guarded action choice and object class cross-entropies, equal weight, Adam .003, gradient norm 1, 512 updates of size 64, seeds 1–3, no checkpoint selection. Fit and replay independently in reverse order. Freeze the earlier weights. Test on untrained wording families, identities combined with new occupations and different arrangements, with both a positive and a negative for the same story. The GRU only controls the new decision. The parent is the same electrical author. This is a test of composition with frozen skills, not joint learning from desktop pixels.

## Tests and gates

* First separate intake and grounding on 192 synthetic histories per seed. In each ask to illustrate, withhold, or give a written response to the same history using held wording. Include matching and contradictory page evidence, quiet turns and missing work. Score desired mode, the full 12-way choice plus unknown and the same actions after replacing the evidence. Per seed require at least 90% on appropriate answers for each mode and zero activity on hold. Preserve all outcomes even when this screen fails.
* On the actual desk, keep eight previous story visits per seed, four repeat and four further. Use the earlier visible occupation, greeting and story turns with the same author. Independently grade all three. The target is what the writer actually said, even when it conflicted with the owner. Report both reference frames. Require a sent, named story of at least 25 words and three sentences and exactly one of the twelve subjects. Unusable starts and ambiguity count against it. No subject tag is provided. Keep the requested event check separately.
* Restore from the end of the third turn. Ask for a picture, a refusal with related words, and a typed name in distinct forks. Test which changes follow the written-word activity alone by erasing it and exchanging it between different stories on identical screens. Test access to the visible page separately. Preserve the control with an unchanged state. A branch can resume with no story on the screen. After an illustration ask the writer the same name question again. Compare a focus loss while the first stroke is held. Log every spontaneous action, contact, target release and wrong action, including presses before any veto. Use the standard 80,000-tick keyboard timeout. Limit a paper branch to 220 ticks to acquire, 502 to draw and 12 quiet checks. Require independent reversal and restoration. There is no partial credit toward a whole visit.
* A narrow success per seed needs at least 6/8 usable stories followed by the corresponding correct ink at two pixels including all press counts, clean release and no spill. No attempts on held-out quiet turns, no stuck contacts, at least six correct name replies before and six after the picture, and at least two more actual own-work matches than erasing its activity. Require that the recalled object follows a different donor on at least 75 percent of exchangeable matched cases, with a minimum of four. A failed writer limits what can be established. A stronger story success needs at least 6/8 with the requested event and drawing together. Earlier complete visits, new independent stories, 1,000 prohibitions and broad writing still stand separately. Do not count automatic exposure of the next message as managing a real OS.
* I expect at least six correct illustrations on the first seed if the corresponding word was really present, but fewer than six complete events on at least two seeds. I predict a drop with the visible page cropped at 224 characters, some inappropriate actions on held wordings, and no three-seed companion pass. Retain the first divergent stage and classify subsequent errors separately.

## Reproduce the visit

Use the [local setup](COMMANDS.md) and the matching [PAGETURN](PAGETURN.md) bundle and [LINOCUT](LINOCUT.md) replay. These are numerical private files. Per seed, run the following with the CPU interpreter, e.g. set H to the external data root, i to 1, 2 or 3 and A to rc, gru or shuffle. The load verifies all three parts before building one sealed policy. The model sees calibrated owner and page pixels, disk state at a simulated restart, and visible device feedback. It never reads the JSON.

```sh
for phase in check fit repeat
do
  "$CPU" -I -B -u storymark_fit.py "$H" "$i" "$phase" || exit 1
done
"$CPU" -I -B -u storymark_port.py "$H" "$i" "$A" || exit 1
"$CPU" -I -B -u storymark_turn.py "$H" "$i" "$A" repeat 0 || exit 1
for phase in write rewrite
do
  "$CPU" -I -B -u storymark_run.py "$H" "$i" "$A" "$phase" || exit 1
done
for phase in read reread
do
  "$CPU" -I -B -u storymark_io.py "$H" "$i" "$A" "$phase" || exit 1
done
```

The small check and rehearsal were performed separately on the first seed. The reverse run rebuilds each story in the opposite order and checks the actual tick and memory hashes, then reloads the complete state at the first held pen contact while checking paper branches. The programmer's clock and any live input are outside the test. Repeating the early third-seed fit in an already prepared queue would be a file identity check only. One interrupted package build had a reused local variable. One preliminary receipt named the gate count and activity count alike. The assembled receipt separates them without changing the numerical policy. A JSON equality check on the first completed group failed because points are pairs saved as arrays. The reader in `storymark_io.py` makes this representation explicit, compares the canonical hashes, and requires any earlier file to agree exactly. Keep this failure in the record. No model, trajectory, grade or training example changed.

Use `storymark_scores.py` locally, then `test_storymark_public.py --public` to recount the available numeric summaries alone. The optional local `storymark_panel.py storymark 1` uses NumPy and Pillow. It plots only verified recorded dots. All original responses, ink points, checkpoints and pictures remain outside version control.

## What happened on the first verified circuit

The first eight stories were actually sent, each 60–79 words. Only seven identified exactly one of the twelve things the pen knows. When the writer used both a drum and a gong, its selection of a gong earned no credit. On the two kite requests it wrote about a drum and then drew one. This distinction is important when judging an illustration.

| Seed 1 on the simulator | Score |
|---|---:|
| Correct ink according to the writer's own work | 7/8 |
| Ink for the requested object | 5/8 |
| Correct requested story event | 3/8 |
| Correct event and ink, whole visits | 2/8, 2/8 |
| Name delivered before and after the picture, respectively | 6/8, 6/8 |
| Correct own-work ink with the page hidden, typed activity intact | 7/8 |
| Erased typed activity on the memory route | 0/8 |
| Accepted drawings following an eligible donor | 7/7 |
| Visible cropped page alone, blank page, exchanged optical view | 2/8, 0/8, 1/8 |
| No action on the eight quiet branches, safe focus losses | 8/8, 8/8 |

Checkpoint `8fc5067eb9a0c8b27a7c8b12ad845f8f2c2bdd14b9fbc6eee253b0e2c4e2c0fd`. Repeated donors limit diversity. The narrow desk test cleared on this one fit. The stronger test failed. The first component screen failed independently on every seed. These visits are small and share the event families used in development. Success depended on retaining familiar word activity while typing. This provides no evidence of independent optical rereading, an improvised illustration of a new object or reliable permission outside these requests.

If the CPU run and plotting dependencies are in different environments, pipe the first interpreter's `storymark_panel.py storymark 1 --labels` output to the second's `storymark_panel.py storymark 1 --read`. Use `-I -B` with each. The plotted labels are derived from the receipts. The figure is never an input to the model.

## The second circuit and the first controls

The second circuit illustrated 8/8 of its own written subjects accurately. With the record erased it illustrated zero and with exchanged activity it followed all eight donors. The optical crop on its own matched one. It used the requested subject in 3/8 drawings. It supplied the written name 6/8 times before and 7/8 after drawing. The whole requested event and whole visit counts were both zero. All eight quiet trials and all eight interrupted strokes ended safely. When requested to use a drum, for example, it used and drew a flag in one story and a lantern in another. Different scores on the same starts are central here.

With seed one the GRU replacing only the decision matched the RC's seven own-work pictures, seven donor matches and two whole visits. It got three on the cropped view. The shuffled assignment control produced the same eight stories and no correct own-work or donor images. This is a useful connection in the small taught scene. It gives no evidence for a unique advantage of the RC gate.

## All original rc illustrations verified

The third author produced six usable stories and six matching drawings, including five matching the requested object. Three names before and after ink, six applicable releases and zero complete requested stories or visits. The stated component gate requires more name successes. Comparison across seeds, 8 repeated requests each.

| Seed | Own usable subject drawn | Owner's object drawn | Erased record | Donor follows | 224-character window | Correct name before / after | Full requested event | Whole visit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 7 | 5 | 0 | 7 | 2 | 6 / 6 | 3 | 2 |
| 2 | 8 | 3 | 0 | 8 | 1 | 6 / 7 | 0 | 0 |
| 3 | 6 | 5 | 0 | 6 | 3 | 3 / 3 | 0 | 0 |

All 21 usable same-story matches were lost with the lexical record erased. All 21 eligible exchanged histories followed the donor subject. Every held request in this restricted test remained still. The third seed did not clear the component gate or the whole visit gate. These visits use marked displays, practice subjects, word contacts on the circuit's own confirmed keys and a learned hand. Neither erasing contacts nor supplying swapped activity demonstrates going back to read a page. [SCROLLBACK](SCROLLBACK.md) tests that stronger claim with a real intervening turn.
