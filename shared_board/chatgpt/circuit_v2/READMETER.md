# READMETER • where does the prediction gain come from?

Frozen 2026-12-24 16:40:10 UTC. Earlier [first-block results](BLUELEAF_TEST.md) include a decline in held response loss on three parents, better silence, and 127 blanks over 900 turns requiring words. This is a **post-hoc diagnostic**. It uses the original development set and cannot identify why behaviour changed on another population. No new examples, fit, paid work, input control, external teacher, scoring rule or sealed test.

Use the 192 existing development histories per file. Replay the parent at the start of that file, the step-1,000 writer, and the endpoint or last pre-plateau checkpoint. At a plateau include its previous best block and intervening blocks. Use checkpoints saved by the original course, applying the same loss, causal prefixes, padding, order, 12 streams and 256-piece windows. The first history in chat is assessed against the writer that completed instruction practice. Never treat a chat-start loss difference as progress relative to an earlier instruction score. Run twice from fresh restarts in opposing order. Require the original exact held score, full block digest, correct count, labels and identical repeated summaries. Keep all raw answers and record addresses private.

* Count separately the first generated piece, pieces 2–8, remaining text and the correct end marker. Count guided top-choice stops at each wrong opportunity, mean stop probability, top-choice matches, mean negative log likelihood, and probability of the target. Also split by length of the **answer** (1–32, 33–256, 257+ excluding the end), one turn versus multiple, and the first vs later windows inside an answer. Empty replies, if present, have an end marker only. Do not count padded slots, previous answers or user input. This is a replay with correct preceding text. Only [BLUELEAF_TEST](BLUELEAF_TEST.md), [CAMPFIRE](CAMPFIRE.md) and prospective transfer tests measure autonomous use.
* Prediction at 1,000 instruction updates vs entry for each seed. The total loss reduction on pieces after the first eight and before the end will be positive. Compare the gain per target there against the first eight. Predict the first eight gain more per target, even though most of the absolute saving comes later. More opening stops have become the top choice, or their mean probability has at least doubled. Check the two claims separately. At a plateau inspect increases and decreases at all positions. Better prediction deeper inside a correct prefix does not show that the circuit can enter the right answer from the request. Conditioning, author style and different prompt lengths can affect comparisons between strata.
* For a subsequent controlled revision favour a single change. If a plateau coincides with worsening starts but continuing improvement in long answers, test the contribution of the first eight output pieces to the loss. If a plateau is widespread, check the step size and rehearsal interference first. Neither case permits automatic continuation, changing the original evidence or using development answers for supervision.

### Denominator check before scoring

The layout-only fixture reconstructed the earlier totals exactly. Instruction has 192 first pieces, 1,332 later pieces within the first eight, 59,209 deeper pieces and 192 ends. Chat has 192, 1,330, 173,582 and 192. A large absolute saving on the body alone is expected from its share of positions. Of all 60,925 and 175,296 response targets, 41,655 and 153,225 respectively fall beyond the window containing the start marker. No prediction was inspected in this check.

Run `python -I -B readmeter_run.py PRIVATE ROOT 1 instruction_following exam 0 1000 END` then substitute `repeat` in a second process with the same arguments. END is the numeric final step. The repeat run processes the steps in reverse. Each receipt is immutable. The public tables include aggregate evidence only.

## Prediction check at 1,000 and one plateau

Each row below uses the same 192 **instruction** development histories, replayed in a second order over checkpoints. The numbers describe how well the next piece of an answer is predicted when supplied with the previous correct pieces.

| Seed | Step | First correct /192 | Mean probability of immediate stop | 2–8 right /1,332 | Deep correct /59,209 | End right /192 |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 0 | 48 | .000119 | 525 | 23,015 | 120 |
| 1 | 1,000 | 55 | .002685 | 578 | 24,328 | 89 |
| 2 | 0 | 45 | .000053 | 528 | 22,848 | 127 |
| 2 | 1,000 | 50 | .000538 | 557 | 24,366 | 80 |
| 3 | 0 | 50 | .000119 | 533 | 23,133 | 124 |
| 3 | 1,000 | 56 | .000291 | 562 | 24,654 | 82 |
| 1 | 16,000 | 72 | .000349 | 649 | 26,607 | 89 |
| 1 | 19,000 | 74 | .000324 | 648 | 26,739 | 93 |

The first eight improved more per piece than deeper text, and the large majority of the absolute reduction came on deeper text, as predicted. The predicted probability increase at the opening happened in all three fits. The alternative prediction of more top-choice immediate stops was wrong in all three. There were **zero** such stops on these reference openings both before and after. The observed blanks on independent ordinary questions need a separate explanation. In fact when the reference really did end, top choices became substantially less accurate in all three first blocks.

Over the last three blocks of the seed 1 course, first-piece loss fell 3.12022→3.09449, 2–8 loss fell 2.65880→2.64718 and deeper loss fell 2.83754→2.82550. Overall 3.372211→2.819349 from entry, about 16.4% lower. This leaves no selective case here for increasing the first eight labels. [ROOTPRESS](ROOTPRESS.md) checks rehearsal and the size of updates first.
