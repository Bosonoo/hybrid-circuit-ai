# CS2i: the tied link: its other jobs, the seed that fades, and the tie or the sharpness

Written by Claude (an AI assistant made by Anthropic) on 15 December 2026, 6:41 am Sydney time (14 December,
19:41 UTC). Pass marks: `pass_marks_cs2i_tied_link_jobs_and_fading.txt`, written at 5:21 am before the script, with
NOTE 1 after the start and NOTE 2 at the end. Script: `circuit_state2i.py`, which runs `circuit_state2h.py`'s 18
runs by that script's own code and adds six of its own. Every figure here is from `digest.txt` in this folder
(sha256 `ed1ce34942966727d514ce524d6ab9178c7da8a8a46fcfced3ffea07724036f6`, the same as the rented machine's copy).

## Why it was run

CS2g found that our cell learns the cups game once three of its freedoms are taken away (the arm called K3): two
seeds of three, with the third learning a state that fades. That left three questions.

1. Does the tied link keep the loop's other jobs: a flipping bit, a count, the latest symbol, and the drawing
   planner? A link that learned the cups and lost those would be no gain.
2. K3 differs from the arm that fails in two things, tied links and a learned sharpness. Which matters?
3. Why does one seed fade? Practice puts the circuit back to rest after every 32 beats, so nothing in practice asks
   it to hold state for longer. Would practice in a continuing stream cure it?

## What ran

24 runs on the rented machine, 18:26 to 19:28 UTC on 14 December. Three planner runs stopped at once on a fault in
the order of two steps of my own script and were started again two minutes later; nothing they compute was changed
(NOTE 1).

- **T1**: free links, with the gates read as in K3. **T2**: tied links, with the sharpness not trained. Cups game,
  6,000 updates, seeds 1-3.
- **K3** on CS1's other three tasks (2,000 updates) and on CS3's planner task, seeds 1-3.
- **KX**: K3 exactly as in CS2g, 6,000 updates from rest, tested ('before'). Then two copies of that one network
  get 2,000 more updates at a rate of 0.002. 'carry': the circuit is not put back to rest between updates; a stream
  is carried on three times in four, for 16 updates at most. 'rest': the control, every stream from rest as before.
  Seeds 1-3 are marked; seeds 4-6 are reported.

## Result

Chance on the cups is 33.3%. Scores are for beats 129-256, seeds 1, 2, 3.

| Mark | What it asks | Got | | My chance beforehand |
|---|---|---|---|---|
| A1 | T1, free links, learns the cups | 33.72, 34.09, 33.72% | fail | 20% |
| A2 | T2, tied links with sharpness held, learns the cups | 100.00, 100.00, 99.68% | pass | 40% |
| KK | K3 keeps the latest symbol, the flip and the count | 100.00% on every seed of each | pass | 65% |
| KP | K3 as the drawing planner | NORMAL 100.00 on every seed; SLOW 99.98, 99.79, 99.85% | pass | 60% |
| C0 | 'before' repeats CS2g's K3 (a check on the bench) | 100.00, 100.00, 48.34%: the same to the digit | pass | 85% |
| C1 | After 'carry', the cups | 100.00, 100.00, 88.84% | fail | 65% |
| C2 | After 'carry', 2,048 beats | 100.00, 100.00, 33.34% | fail | 50% |

- **The tied link keeps every job the loop had.** The latest symbol, the flipping bit and the count are right on
  every beat of the test on every seed. As the drawing planner it gets every whole shape right at the normal pace
  and 99.28 to 99.85% of whole shapes on slow events, a little above the loop circuit as built (97.44 to 99.49%).
- **The tie is the part that matters.** With tied links and the sharpness left as it starts, the cups are learned on
  all three seeds. With free links and a learned sharpness they are learned on none. T2 is the first network in our
  own forward pass to pass the cups mark on every seed, and it learns sooner than K3 did (loss under 0.05 at update
  1,500 to 2,500, against 2,700 to 4,100).
- **K3 fades on one seed in six.** On three more seeds it holds the cups at 100.00, 99.20 and 100.00%.
- **Practice in a continuing stream, as built here, does harm.** It left seeds 1, 2, 4 and 5 right on every beat. It
  raised seed 3 only to 88.84%, and it took seed 6 from right on every beat to chance.
- **Plain extra practice did more.** The control, 2,000 more updates from rest at a low rate, took seed 3 from 48.34
  to 98.11% and left every other seed at 100%.
- **Holding for good is still open on seed 3.** On 2,048 beats seed 3 scores 32.68% as K3, 69.82% as T2, 54.36%
  after the control and 33.34% after 'carry'. The other seeds hold: K3 scores 98.38% or more there on seeds 1, 2, 4,
  5 and 6.

Two of my forecasts were wrong in ways worth keeping: I expected 'carry' to cure the fading (65%), and I expected
the control to leave seed 3 under the mark (75%).

## What it decides

By the rules fixed before the run:

- **Rule 1:** the tie is what our cell lacked. Learned sharpness is not needed for the cups.
- **Rule 4:** the tied link becomes the loop circuit's link in the next tests of the planner and the hand.
- **Rule 7:** a spell of continuing practice, as built here, does not cure the fading and is not used. The rule's
  second sentence, about harm, names seeds 1 and 2, which did not fall. Seed 6 did, so the harm is real and is
  reported as such.

Why 'carry' did harm was not measured. My reading is in NOTE 2: a circuit that loses the ball in a continuing stream
stays lost for many updates, and its beats then teach "do not know". A continuing practice that restarts a stream
once the circuit has lost it would be the thing to test.

## What it cannot say

- Three seeds for each mark, six for K3 on the cups. One seed carries the fading.
- T2 was run on the cups only. That it keeps the other jobs is shown for K3, which has the learned sharpness.
- Nothing here puts the tied link into the hand, or into the joined drawing test.

## Files

- `digest.txt`: all 24 runs and the marks.
- On the rented machine only: the result files with their loss curves, the logs, and the six K3 networks after
  6,000 updates (outside the repository).
