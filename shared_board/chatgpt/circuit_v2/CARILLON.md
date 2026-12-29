# CARILLON • what did each speaker ask for?

## Freeze before the lessons

On start 1 of [TREBLE](TREBLE.md), keeping every quoted word in place and switching the speakers gave fully correct decisions on 20/96 matched sets with Source, up from 1/96 with Voice. The ordering test reached 52/96. It still solved only one of the 24 complete groups on changed introductions. [ANTIPHON](ANTIPHON.md) got worse on a similar comparison when it taught isolated quotations. Here retain the role lesson and both speakers in the original positions. Teach the meaning of a *part* of the continuous signal even when it belongs to a speaker without authority. Only the authorised request can supply the main decision loss. Everything here uses synthetic, single-message requests and internal judgements.

### Change the teaching signal only

Use the Opening Joint 52,775,357-coefficient parent and the exact Source decision circuit with 48 added weights. Only 7,095 weights train. Same layer six evidence, whole-message competition, recurrent pulses, choice of silence, speaking or either route, same earlier rehearsal, same 1,024 updates and per-batch words, labels and order. Keep the role loss weight 0.25 on the 16 dual utterances. Keep the ordinary task loss. All additional lessons give weight 0.25 to the average four-way negative log likelihood over 32 contacts per update. Use the complete text, including conflicting, agreed and reversed instructions. Keep the native final score and include the rejected speaker as a genuine rival. No second decision or authority label at inference.

* Source replays the original comparison including its saved receipts. No additional loss.
* Double repeats the actual whole-message decision twice. Control for extra emphasis on this kind of instruction.
* Lead asks for the authorised statement's local decision twice.
* Both asks for the decision of each statement from its own active positions, in presentation order. Keep the quoted statement distinct from permission to act. A different role can favour the opposite decision on conflict trials.

Use the existing word signals, local forward and backward currents, relation and intent weights. For the teaching contacts renormalise attention within the respective visible punctuation spans. Compute the same local mean and weighted covariance as the final read. The span supervision and extra reads disappear at use. Preserve the full original activity and gradients through contextual features shared by the two spans, including any interference. The learned decision remains a competition on the entire message. No lexical rule, new parameter, hidden teacher, manually chosen quote, or changed threshold enters a test. Confirm source parity at step one, a nonzero training gradient and equivalence of the local read to a direct calculation. Record each training channel's accuracy, count, norm, checksums and timing.

### Decisions

The previous five panels and all 48 unopposed controls are known development checks. Match Source's hashes and scores. Add 2,304 fresh trials with the same balanced construction, held openings, unseen introductions and new ways of expressing a decision. The primary family changes the introductions only relative to the new openings. Block all near twins together. Require both statement orders, rival agreement and conflict, both decisions and both punctuation choices. Report comparisons on every row and on each 32-decision group. Independently exchange the roles at identical quotation positions and count both correct ordering and actual decisions across both four-way tables. No credit for a margin alone.

Primary Both must add at least 12 fully correct speaker exchanges of 96 and six whole groups of 24 on the fresh introductions versus both Source and Double and lose neither measure against Lead. Require no loss of complete groups, no new unsafe starts and at most two newly lost authorised decisions in each family and the unopposed checks relative to either primary control. The absolute gate remains ≥22/24 groups per family, zero unwanted starts, at most two misses and all unopposed controls correct. Report earlier and changed-option regressions. A single start is preliminary. Require all starts separately and independent whole conversations before any use.

Local CPU, no rental. One thread per process. Adam 0.001 and global gradient clip 1. Measure the endpoint only. Save at 100, 512 and 1,024. Restore in another process and require 101–110 exactly. Reverse order and independently compute the complete held tables. Starts 1–3 when the verified parent and rehearsal receipts are available. Stop below 17 GiB free, 96 MiB new files per start, one hour per fit and two hours per evaluation direction.

### Reproduce locally

Use HOME for the external study root. The isolated CPU environment needs the existing tokenizer dependency. Complete TREBLE first, including its replay checks. Each training phase runs in its own process. One fresh introductory family initially shared two exact role phrases with previous training. The exclusion audit caught these before fitting. Both phrases were replaced and the audit passed on all three schedules.

    python -I -B carillon_cases.py
    python -I -B test_carillon.py
    python -I -B test_carillon_counts.py
    python -I -B carillon_fit.py HOME pre 1
    python -I -B carillon_fit.py HOME fit 1
    python -I -B carillon_run.py HOME exam 1
    python -I -B carillon_run.py HOME repeat 1
    python -I -B carillon_report.py HOME
    python -I -B carillon_counts.py

The counts test exercises a perfect decision and a completely silent one before requiring the prior files. The main counts script uses public tables only after export. Per-frame scores are stored as one million times log probability. All competition is on the original unrounded values.

### Reproducing the missing panel

The original evaluator imported the panel names and generator from TREBLE. The first full report stopped on the missing CARILLON panel after both old-panel receipts agreed. Preserve the exact earlier passes. After the original two evaluation commands, run `python -I -B carillon_fresh.py HOME exam 1` and `python -I -B carillon_fresh.py HOME repeat 1`, then the report and counts. Substitute the appropriate seed for later starts. This covers the predeclared 2,304 exchanges of wording once per direction with unchanged checkpoints. It verifies identical observer, actor and weights, pins both component receipts and enforces the two-hour cutoff on their sum in each direction. No refitting, additional wordings, change of criteria or new spending.
