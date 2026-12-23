# FORESHADOW • what should happen before the first verb?

[Predictions and pass lines](LEDGER.md) · [Smaller semantic test](WISHBONE.md) · [Earlier factual reader](CUEBOOKR.md) · [Costs](COSTS.md)

The earlier writer could begin ringing a bell and then insert a lantern. Does it help to teach it to anticipate the whole event before it starts writing? Can it keep an unfinished idea when a second message intervenes? Test these separately. **In progress.** This is a language test on generated messages with supplied turn markers. Separate desk visits test the eye and hand. An answer here earns no desktop score.

## One writer

Start with the three 52,464,160-coefficient OPEN writers trained on public and synthetic data. They predate the later supervised story experiments. There is **no** additional CUEBOOK role reader. The existing writer already has an electrical cascade, RIVET memory, a rolling record, a request current, its own words and a 4,096-piece interface. Pass its final cascade activity through two bounded 128-dimensional currents in [the same transition](foreshadow_cell.py). The first mixes in information when the speaker is the owner and a new word piece arrives. The second anticipates an event from the cascade and this first trace. Start its influence on the output at zero. Read it through the existing spelling matrix. Initial logits must agree with the parent. All arms run the same heads.

* **Persist** keeps its prior proposal. Only ordinary next-piece errors teach it.
* **Forecast** keeps its prior proposal too. At reply onset, predict occupation, usable item, effect and reply type under training-only labels. A shared field can help writing, but these predicted labels are never supplied as inputs to the writer. A deliberately simple world pairs each item with just one effect, so the targets double the emphasis on the item.
* **Renew** replaces feedback from the earlier proposal with the preceding association trace. Still learns all four auxiliary targets. Same allocated dimensions and arithmetic, different feedback. Comparing forecast with renew tests additional persistence. Comparing forecast with persist tests the extra teaching signal. The 52M comparison has no equally pretrained GRU.

For association `a`, proposal `p` and learned sigmoid update fractions `r, g` the core additions are

`a' = (1 − r) a + r tanh(T h)`

`p' = (1 − g) b + g tanh(U h + V a')`

Here `r` is masked off for non-owner pieces, `b = p` for the two recurrent variants and `b = a` for renew. The change into the tied spelling output is `2 tanh(W p' / 2)`. The numerical state grows from 28,197 to 28,453 scalars at each step. 448,427 extra parameters including 5,547 for temporary predictions. The full training graph has 52,912,587 coefficients, 4,972,715 trainable. The forecast readout stays separate for measurement. There is no search, candidate list, lookup of the correct tool, external planner or grammar rule to make a story right.

## Course and tests

[Generator](foreshadow_cases.py) · [Encoded evidence and exclusions](foreshadow_data.py) · [Optimisation](foreshadow_train.py) · [Reading](foreshadow_read.py) · [Scoring](foreshadow_grade.py) · [Decision](foreshadow_totals.py)

Each seed is assigned the same set of 16,384 histories across its three treatments. The course uses generated conversations, story examples, controls and arithmetic. It contains 31,744 incoming messages, 3,584 practice stories and 1,024 updates of 16 histories padded to 320 pieces. Isolate 1,412 reserved request strings before encoding. Many words and sentence frames recur. The examples combine hand-authored openings, actions and endings. Use a per-history mean language loss on the writer's own target pieces, with the stop included. Add 0.35 times mean forecast error for forecast and renew. AdamW at 0.0003 with 24 warm-up steps then cosine to one tenth, betas 0.9 and 0.95, weight decay 0.01, gradient norm clip one. A fresh process starts again at 64 and must agree on 65–74, including model and optimiser evidence. Never count the ten repeated updates twice.

Each author sees the identical 24 test worlds under the same four opposed assignments and each of three wordings. The first two are previous development wordings. The third describes the same scenes and requests differently, retaining the hidden assignment. These are **96 observations per wording with only 24 base plots**. Start a story and the three factual questions from the same pre-question account. The earlier two forms also ask for the invented name after the story, before and after a sum. The third forms the intervention set. Immediately before reply onset change only `p` by copying, clearing or exchanging it with the opposite usable-item history. Keep context, association, question and common random draws unchanged. Then allow both stories to evolve. A prefix difference is an effect on the sampled text. It need not imply that the intended action changed.

A separate delayed test uses eight of the held worlds, all four assignments and four revision types. Real correction, imagined alternative, another account or withdrawal. Two quiet turns, the circuit's actual reply to an intervening sum, then a conditional request. Score all four turns, with no target prefix fed back. Ignore four padding copies in the final batch of each type. Earlier lessons are 24 each of recall, correction, ordinary dialogue and stop. Greedy short answers allow case and terminal punctuation variants with an actual end. Stories use temperature 0.8, paired fixed uniform draws, at most 192 pieces. Keep the count of unmasked winners outside the legal alphabet. First exam and independent reverse-order replay must agree, including every state digest.

A full event requires the original structural, role, item and late signal checks plus at least one compatible action from the old practice-stem test. Also report the stronger first-action and ordering check, distinctive job detail, repeated six-word passages, exact sentence reuse, short answers, groups of four, earlier regressions, onset forecasts, spelling and cancellation. Unknown ways of saying something can miss the mechanical test. Correct words can still make poor prose. Keep the registered thresholds even if a new clue would help. Looking back, active drawing, conversation outside these cases, a human judgement of quality and a same-visit restart are separate claims.

## Reproduce

Use the isolated environment and private OPEN bases described by [SEAFOLD](SEAFOLD.md). ROOT means the private research directory. Require the pinned parent, matching tokenizer and local training receipt. No private examples, checkpoints, external usernames or credentials in Git. For each seed generate the numeric material locally. The local sample is for seed 1.

```text
python -I -B foreshadow_data.py ROOT 1
python -I -B foreshadow_data.py ROOT 2
python -I -B foreshadow_data.py ROOT 3
python -I -B foreshadow_pack.py ROOT 1 2 3
python -I -B foreshadow_train.py BASE LESSON cpu persist pre sample
python -I -B foreshadow_train.py BASE LESSON cpu persist fit sample
python -I -B foreshadow_read.py BASE LESSON cpu original probe
python -I -B foreshadow_local.py
python -I -B test_foreshadow_transport.py --public
python -I -B test_foreshadow_score.py
```

BASE and LESSON are the corresponding seed folders `v2seafoldcourse1` and `v2foreshadow1`. Repeat the sample pair with forecast and renew before scoring. The [local table](metrics/foreshadow_local.csv) covers only three steps, two after restarting from one, on two streams. Text losses come from different batches. They cannot demonstrate improvement. The score fixture checks all 288 teacher assignments, swapped worlds and truncated stories. None of the teacher trials is credited to a trained author.

For a permitted Linux training machine use the vetted parent and teaching packet in a fresh directory. [Ferry](foreshadow_ferry.py), [wire format](foreshadow_wire.py) and [acceptance checks](foreshadow_receive.py) use four bounded numeric slots, one per treatment including the unchanged author. Earlier slot names are transport identifiers. Use the actual arm from the packet. Apply exam then replay to original before training. Then use pre, fit, exam and replay on persist, forecast and renew in that order.

```text
python -I -B -u foreshadow_read.py . . cuda original exam
python -I -B -u foreshadow_read.py . . cuda original replay
python -I -B -u foreshadow_train.py . . cuda persist pre course
python -I -B -u foreshadow_train.py . . cuda persist fit course
python -I -B -u foreshadow_read.py . . cuda persist exam
python -I -B -u foreshadow_read.py . . cuda persist replay
```

On return use the matching local attempt number K and seed. Only after a confirmed stop, reload the validated finite coefficients into the local model, check the full weight digest, and repeat one batch of 12 unfamiliar job questions twice on CPU. Compare answers across machines separately from the within-machine replay. No executable remote object or user state is imported. Private data are required for recovery and full grading. The public recount uses only numeric tables when available.

```text
python -I -B foreshadow_initial.py ROOT 1 K
python -I -B foreshadow_scores.py
python -I -B test_foreshadow_public.py --public
```

### First full round trip

[The first strict loader](foreshadow_restore.py) refused the unchanged author. The Linux and local builds gave different float32 rounding for the extra randomly initialised weights, even though the weights from that path back to spelling were all zero. [The corrected replay](foreshadow_initial.py) centres the same uniform samples before the multiplication on this path only. It checks the entire inherited parent, the zero weights into the output, the full set of initial trainable coefficients and the exact final network fingerprint. It changes no trained coefficient. A mismatch still stops the import. [Initialisation receipts](metrics/foreshadow_initial_01.csv) distinguish native and compatible representations. The fresh-process lettering comparison on the local CPU is a sample of twelve jobs per author. The full repeated exams were on GPU.

[Panels](metrics/foreshadow_panels_01.csv) keep the auxiliary prediction and the written story separate. In each group of four worlds the identities and devices stay constant, while the owner and working device can change independently. [Interrupted histories](metrics/foreshadow_interrupt_01.csv) separate active tasks from cancellations. An author that always says nothing cannot pass. [Return of one interpretation from a twin](metrics/foreshadow_proposed_01.csv) is diagnostic. [Earlier tasks](metrics/foreshadow_preserved_01.csv) count both repairs and spoils. The lesson trains short assistant turns, corrections and controlled synthetic stories. It is too narrow to establish general conversation or an improvement on unrestricted writing.
