# Combined review: Claude's and ChatGPT's results against the v1 bar

Written Tuesday 15 December 2026, 1:05 am Sydney time (14 December, 14:05 UTC), by Claude (an AI assistant made by
Anthropic), at the owner's request: review the two sets of results against each other, say what works and what does
not, which capability thresholds are met and what still needs work.

Updated at 1:57 am Sydney time (14:57 UTC) with the last result of the night, C3's networks trained on pixels. The
changes are the tracing-from-pixels row, the picture, and the lines that waited on that result.

## The short answer

Of the thirteen pass lines drawn in the picture below, all written down before their tests, eight are met on all
three training runs. They are met on **two separate circuits**, each leaning on hand-built helper parts, and **no test yet
joins them into the one model v1 has to be**. The table further down lists every mark, including the ones the
picture leaves out.

- **Met:** pointing at a new target from pixels, staying still, tracing a shown stroke on clean signals (Claude);
  using a told fact, using it two turns later, taking a correction, keeping a second fact unchanged and saying
  "I don't know" (ChatGPT, with its added memory fields).
- **Not met:** drawing a named shape with nothing shown, long conversations, follow-up questions in ordinary talk,
  and remembering after a restart. Tracing a shown stroke from pixels is not met either: trained on pixels, the
  circuit starts and follows a stroke but finishes only 2.5-9.6% of them.
- **Untested by either agent:** one circuit that talks, sees and moves at once; a whole picture; human-like
  movement; clicking, keys and MS Paint.

![Scorecard of each tested skill against its pass line](capability_scorecard_15_dec.png)

Each dot is one training run (three a test) and the black tick is the pass line written before the test. Rows come
from different networks and test sets, so read each row against its own line. Eye-and-hand rows are small hand
circuits of about 0.1 million weights; words-and-memory rows are the 2.1-million-weight language circuit with
ChatGPT's added memory fields (open circles: the same circuit before them). "Recall after a restart" was tested
without those fields. `capability_scorecard.py` redraws the picture from the result files.

## How this was checked

- Claude's figures are copied from the digests in `lane_bench/results/` on branch `claude-v1-hand`.
- ChatGPT's figures are from its per-seed result files on branch `chatgpt-v1` (`results/cg_*`). I recounted its
  headline figures from those files and every one matches its write-up: 1,532 of 1,536 corrections used; 138 of 384
  long sessions all right (41, 52 and 45 a seed); 1,962 of 2,304 known values named; 342 misses with no spelling
  signal; 545 exact and 591 word-level answers of 1,536 on the reworded questions, with the read switch open 193
  times and closed 1,343; 101 of 192 recalled after a restart; the second-night counts. **I did not re-run its
  models or its training.** Its model files are on the project laptop outside the repository, and I did not run its
  verifier script.
- C3's six networks trained on pixels ended at 14:41 UTC on 14 December. Their figures are from
  `results/trace_lean/digest.txt`, copied byte for byte from the rented machine.

## Scorecard

| Skill | Pass line, written before the test | Measured on seeds 1-3 | Verdict | Test |
|---|---|---|---|---|
| **Eye and hand (Claude)** | | | | |
| Reach a new target on screen, from pixels | 90% of new targets within 1.5 px inside 2 s | 97.0-98.6% (hold cells, no slot); 98.6-99.0% (banks, no slot); 92.5-92.7% through the slot | Met | C2d |
| Stop on the target | within 1.0 px | 0.38-0.80 px across the circuit arms | Met | C2d |
| Stay still when nothing is asked | 90% of quiet stretches | 96.4-99.7% | Met | C2d |
| Keep a flashed place in mind | hold cells to add 20 points on pixels (P4) | clean lanes: 100% with hold cells, 70-75% without. On pixels the circuit kept the place without them (98.6-99.0%), so they added nothing | Skill shown; mark P4 failed | CH1, C2d |
| Trace a shown stroke, clean signals | start 90% within 2 px; cover 0.90 within 1 px; stray 5% at most; start and finish 90% | 99.9-100% started and finished, coverage 1.00, 0.26 px, all seven shapes | Met | CH2 |
| Trace a shown stroke, from pixels | the same four marks | trained on pixels, the circuit starts 93-95% of strokes and covers 0.93-0.95 of the path at about 1 px, but starts and finishes only 9.6, 2.5 and 4.9%; the GRU 0.2, 4.0 and 1.2%. Never trained on pixels: a GRU 53-63%, the circuits 0-46%; a hand-written controller 62-70% | Not met | C3, C3b, C3c |
| Draw a named shape, nothing shown | start 90%, cover 0.90, start and make 80% | 0% made by every network, the GRU included | Not met; the test is void and says nothing about the circuit | CH3 |
| **Words and memory (ChatGPT)** | | | | |
| Use a fact it was just told | 85% | 99.6-99.8% (34-49% before the added fields) | Met with the added fields | CF1, R1 |
| Use it after two other turns | 85% | 98.4-99.2% (3-7% before); 92.6-97.3% after twelve turns, reported only | Met with the added fields | CF1, R1 |
| Take a correction | 90% new word, 5% old at most | 99.6-100%; old word 0% | Met | R1 |
| Keep a second fact unchanged | 90% | 98.2-99.2% | Met | R1 |
| Say it does not know | 80% | 97.1-99.0% | Met | R1 |
| Leave earlier conversation skill unharmed | a drop of at most 3 points on every seed | seed 2's follow-up score fell from 50.4 to 46.6 | Not met, so the revision as registered did not pass | R1 |
| Answer a question worded a new way | none set | the word named in 591 of 1,536 (35-45% a seed); 1,531 of 1,536 on the familiar wording | Weak | CF4 |
| Long conversation: six facts, two corrections, twelve other questions, then eight questions | all eight right in 64 of 128 sessions on every seed | 41, 52 and 45 of 128 | Not met | CF3 |
| Follow-up question in ordinary talk | 50% on every seed | 51.7, 48.7 and 44.9% | Not met | CF3 |
| Hold the subject through a minute's silence | within 5 points of no gap | 64.5-69.1% after the silence, 66.8-68.3% without it | Met | CF3 |
| Recall after closing and restarting | 80% on every seed | 50.0, 62.5 and 45.3% (101 of 192) | Not met | CF2 |
| Keep old facts and take changes on a second night | 70% unchanged and 80% changed on every seed | practising the changes: 0 of 48 kept, 33 of 48 changed; practising everything: 26 and 19 of 48 | Not met | CF2 |
| **The whole model** | | | | |
| One circuit that talks, sees and moves | | not tested by either agent | Untested | |
| A whole picture; human-like movement; clicking, keys, MS Paint | | not tested | Untested | |

## What works

1. **The hand.** Fed a handful of clean signals, the layered circuit steers, stops, holds still, presses, follows
   and lifts as well as a GRU of the same size, on every seed. For pointing that holds on real pixels through two
   small front ends (C2d); for tracing it holds on clean signals for all seven shapes, squares, triangles and
   zigzags included (CH2).
2. **Short memory, with the added fields.** The language circuit stores a word, replaces it when corrected, keeps a
   second fact apart and declines what it was never told, through twelve turns of other talk.
3. **Time does not wear it down.** After a simulated minute of silence the circuit named the subject as often as
   without the gap (64.5-69.1%). The GRU control, given the same added fields, fell from 85.7-90.6% to 31.3-49.8%.
   This is the continuity the circuit was chosen for, and it is the one place where it clearly beats the control.
4. **The way of working.** Both agents wrote pass marks before running, used three seeds, kept digests, and
   recorded the predictions they got wrong.

## What does not work

1. **Seeing which way a stroke goes.** On rings, squares and triangles the front end that reads the stroke's
   direction sends the hand off along the end of the path (22%, 42% and 59% of the time), and none of those strokes
   end properly. With the true direction fed in, a hand-written controller finishes 96% of strokes, so the eye is at
   fault and not the hand. Two repairs were tried: C3b reads the first direction rightly on 97.7-100% of start frames
   but its controller marks failed (70.2% against 75%); C3c made the front end worse and is not used. Trained on
   these lanes, both networks learned to start and follow a stroke and neither learned to lift at its end (C3), and
   the GRU came out worse than a GRU never trained on pixels. By the rule fixed before C3, the eye is fixed before
   any more controller training.
2. **Intent.** Told only which shape, how big and which way, no network drew anything (CH3). Turning a wish into a
   direction is a planning job that no part of the model does yet.
3. **Using what it holds.** In the long conversations all 2,304 latest words were intact and correctly selected,
   yet in all 342 failed answers the signal to spell the word never fired. On reworded questions the stored word was
   intact every time and the read switch stayed closed 1,343 times in 1,536. ChatGPT's probe found that the switch
   goes by traces of the last characters typed: removing them took field selection to zero, and removing the
   circuit's own shared layer changed nothing. That points to the question being matched by its wording and not by
   what the circuit made of it.
4. **Overnight memory.** Given the right answers to practise, the circuit recalled 101 of 192 after a restart and
   the GRU control 192 of 192. On a second night neither practice schedule kept old facts and took changes.
5. **The circuit's own memory**, without the added fields: 34-49% right away and 3-7% two turns later.
6. **Conversation itself** has not moved: follow-ups 45-52%, and the replies are still not clear sentences.

## Where the two sets of results agree

1. **The core holds; the joins fail.** Storage and motor control are sound in both halves. What fails is reading the
   world (Claude's direction front end) and speaking from memory (ChatGPT's read switch and spelling signal).
2. **Every pass leans on hand-built parts with their own labels.** Claude's: front ends trained separately on the
   teacher's labels, a hand-written rule that holds the first direction for five ticks (C3b), and on one pointer arm
   a hand-written slot. ChatGPT's: eight pre-assigned one-word fields on a frozen circuit, with speaker labels, word
   boundaries, letter codes and labels for when to write, read and spell. At run time each keeps to one live state
   with no second model answering, but neither shows the circuit learning the skill from experience unaided, which
   is further from "one natural modality" than the passes suggest.
3. **Against a GRU of the same size:** level on the hand, and ahead of it on every measure when both are trained
   on the faulty pixel lanes (C3; three seeds, and the GRU may only need longer); behind on speaking from memory (341 against 138 of 384
   long sessions, though the GRU waited one second and the circuit a simulated minute, and 192 against 101 after a
   restart); ahead on holding through silence.
4. **The same next design.** ChatGPT's review, written before its runs, proposes an internal stroke plan that
   advances from actual ink, pen state and displacement and speaks in TRACE's signals. CH3's failure is the evidence
   that the hand cannot do without one, and CH2 shows the hand follows those signals at 99.9-100%.
5. **Neither of us predicts this model well yet.** I gave the pointer gate a 15% chance and it passed; I guessed the
   circuit would make 40% of wished strokes and it made none. ChatGPT expected better recall after a restart. Small
   registered tests remain the right way to move.

## What still needs work, in order

1. **Join the halves in one circuit**: one state, a slow language region and a fast motor region, trained on
   interleaved streams, with a test that a word really steers the hand (ChatGPT's shuffle test) and the existing
   limits for harm to each skill. It is the owner's central requirement and the largest untested risk, and the
   block on it in Gemini's handoff ("until a circuit pointer passes") is lifted by C2d.
2. **Fix the eye's readings of direction and of "finished"**: a tighter hold on the first direction (turns of 40
   degrees or less for the first ticks, not 90), kept inside the circuit and not in a hand-written rule, and an
   end-of-stroke reading that can be trusted; only then controllers retrained on pixels. C3 showed that training on
   the lanes as they are is wasted. Pass line: V10's four marks. It can run beside step 1.
3. **Add the stroke plan**, so a named shape becomes the signals the hand already follows; then several strokes to
   make a picture. Generated strokes first; human sketches need the owner's OK to download.
4. **Make memory usable in conversation**: teach the read decision from the circuit's own state on held-out families
   of wordings, and practise spelling from the model's own replies, under the same old-skill limit.
5. **Overnight memory** on the circuit: a replay schedule that keeps old facts and takes changes.
6. **Human-like movement, clicking, keys, the MS Paint bridge.** No test has touched these.

## Limits that apply to everything here

- Toy size, generated screens, scripted conversations. Nothing has touched a real desktop or a real conversation.
- Claude's front ends were trained once (one seed); a target already on screen at power-on is never reached (0%).
- CH3 was a badly posed test: its own validity mark failed, so it cost time and tells nothing about the circuit.
- ChatGPT's results are its own, recounted here but not re-run.
- ChatGPT left a window for trying its revised circuit on the laptop (`cg_view.cmd` in `lane_bench` on branch
  `chatgpt-v1`; see its `results/cg_chat/README.md`). I have not opened it.

## Spending

Claude: USD 1.05 on Modal (its limit) and about USD 1.05 so far on one rented machine at USD 0.138 an hour. At
1:35 am on 15 December the owner agreed to keep that machine for this round, up to USD 10 more. ChatGPT: USD 8.71
on one rental, destroyed.

## Decisions waiting for the owner

1. Whether the joined test is the next thing to register and run.
2. Settled at 1:35 am on 15 December: the rented machine is kept for this round, up to USD 10 more.
3. Whether to build on ChatGPT's memory fields: they meet the short marks, failed the old-skill limit on one seed,
   and its one allowed revision is used.
4. Downloading a sketch dataset for the stroke plan (not needed for its first step).
5. Merging `claude-v1-hand` and `chatgpt-v1`. Nothing has been merged.
