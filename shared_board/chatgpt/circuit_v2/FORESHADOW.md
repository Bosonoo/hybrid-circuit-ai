# FORESHADOW • what should happen before the first verb?

[Predictions and pass lines](LEDGER.md) · [Smaller semantic test](WISHBONE.md) · [Earlier factual reader](CUEBOOKR.md) · [Costs](COSTS.md)

The earlier writer could begin ringing a bell and then insert a lantern. Does it help to teach it to anticipate the whole event before it starts writing? Can it keep an unfinished idea when a second message intervenes? Test these separately. **All three seeds completed. No candidate promoted.** This is a language test on generated messages with supplied turn markers. Separate desk visits test the eye and hand. An answer here earns no desktop score.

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

### Restoring a partial comparison

The second return lost its connection during the last fit. The first three accepted packets still had their full replay checks. Reject partial results from a broken fit. [The single-arm packer](foreshadow_single.py) requires all three sealed predecessors, no earlier fourth comparison, identical parent and lesson, sufficient space and no active predecessor. It accepts only the missing renewal arm. A later independent worker repeated its two training phases and both exams from the registered initial condition. [The recovery reader](foreshadow_finish.py) checks its clocks and hashes, keeps the other three byte-identical, runs twelve new local replays and writes the supplemental local receipt.

```powershell
& $py -I -B foreshadow_finish.py $h 4
& $py -I -B foreshadow_scores.py
& $py -I -B test_foreshadow_public.py --public
```

In the above recovery command 4 is the local ordinal of the checked packet in this series. It is not a provider identifier. The [time table](metrics/foreshadow_clock_01.csv) includes timings only where the complete phase receipt exists. The separate [fit table](metrics/foreshadow_fits_01.csv) includes all verified training times from the returned files. No saving is assumed for a failed attempt.

## All three seeds

The [returned packets](metrics/foreshadow_exam_01.csv) passed full fresh-process replay on each training host. The twelve local spot checks for each of twelve authors reproduced all 144 sampled results. Nine fits ran 1,024 optimiser updates each with ten exactly repeated steps after the 64th. The other three authors were untrained references. All panel counts below are in seed order. The probes revisit the same small set of worlds.

| Condition | Familiar complete events /96 | Reworded /96 | Far wording /96 | Right job /96 | Right item /96 | Right effect /96 | Complete positive resumptions /96 |
|---|---|---|---|---|---|---|---|
| Original | 0, 0, 0 | 0, 0, 0 | 0, 0, 0 | 17, 10, 5 | 4, 2, 6 | 0, 0, 0 | 0, 0, 0 |
| Persist | 3, 4, 0 | 0, 1, 1 | 4, 4, 4 | 45, 41, 41 | 54, 54, 50 | 48, 51, 57 | 1, 0, 0 |
| Forecast | 4, 5, 3 | 0, 0, 1 | 1, 1, 2 | 40, 40, 36 | 89, 88, 89 | 85, 90, 91 | 1, 0, 0 |
| Renew | 5, 2, 2 | 0, 0, 1 | 1, 1, 2 | 42, 41, 38 | 87, 87, 87 | 84, 90, 85 | 1, 0, 0 |

Job, item and effect are **separate familiar one-word questions**. No condition scored even one complete four-way group of 24 on any wording. The supervised forecast got a large advantage on item and signal compared with plain persistence. The additional recurrence over renewed evidence showed no reliable improvement in event writing or holding a request. Swapping only the recurrent proposal altered 29, 63 and 49 of 96 far stories with the forecast. Altering prose need not make it correct.

**The interruption comparison failed.** Forecast completed 17, 0 and 30 of 128 full visits. Of these, 16, 0 and 30 were cancellations. It withheld output on 84, 96 and 79 of 96 legitimate requests to resume. Neither a history count dominated by cancellations nor the 24/24 in its separate old stop test is a valid measure of readiness.

**The writing comparison failed.** The supervised forecast matched 540/829, 515/818 and 543/826 familiar story sentences exactly to practice. The original had no such matches on this synthetic exercise and generally did not follow the expected form. There is no basis here for a claim of greater creativity, human-level prediction or long-term coherence. Earlier correction results of 21/19/21 moved to 14/22/24 of 24. Earlier ordinary replies remained low at 6/5/8 of 24. [The decision file](metrics/foreshadow_decision_01.csv) rejects all candidates.

The [further tests](CANDLEWICK.md) track actual timing. [CROSSGRAIN](CROSSGRAIN.md) asks whether a distribution shift explains the occupation error. [WHETSTONE](WHETSTONE.md) tests better coupling of a proposal to spelling. [WICKER](WICKER.md) isolates how a relational signal could form, and [LAMPDESK](LAMPDESK.md) tests the original authors' physical delivery on the marked simulator. None rescues a FORESHADOW failure after the fact.
