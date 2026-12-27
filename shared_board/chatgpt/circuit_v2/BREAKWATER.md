# BREAKWATER • can late generalisation be stabilised?

Pre-registered on 26 December, after seeing the original [CROSSTOWN](CROSSTOWN.md) curves. This is a separate training-duration and stability study. Preserve the old frozen scores including the failed average. In [SIGNALBOX](SIGNALBOX.md), even correct unseen answers disappeared several times. In the last 16,000 updates on the first two Open fits, groups of 25 updates with perfect practice had median peak unclipped gradients about 0.00048 and 0.00058. When practice fell below 297 they were 22.6 and 18.5. Those are simultaneous changes, possibly in response to an earlier problem. A hard limit might prevent recovery too.

## Preregistered comparison

Use the three original OPEN parents, 52,464,160 parameters all trainable, 28,197 mutable values, no added head, no added state, no direct route or event labels at inference. Original prompts, directed practice pairs, 600 piece targets including the stop per full batch, original fixed validation and reserved split, earlier skills and old language tests. Only the 300 practice pairs can affect a weight. Vary two choices together at matched exposure.

|Arm|Gradient cap|Learning rate|
|---|---|---|
|even|1 throughout|0.0003 throughout|
|settle|1 throughout|cool after 32,000|
|tight|1 through 8,000 then 0.001|0.0003 throughout|
|joint|1 through 8,000 then 0.001|cool after 32,000|

All arms run 48,000 updates. Cool by a half cosine ending at 1% of the original rate. Retain AdamW beta 0.9 and 0.999, epsilon 1e−8 and weight decay 2 on every group. Keep the original gradient cap implementation and when needed rescale its result by the ratio of new to original clip coefficients before the Adam moment update. Log the **unclipped** norm and the actual step size. No moment reset or annealing guided by validation. Check identical initialisation, masks, losses and outputs. Verify the first 8,000 updates on paired curves and the 32,000 checkpoints within each cap pair. Record any cross-device differences from the earlier Open 32,000 receipt separately. A mismatch within the new pairs precludes attributing downstream differences to the factor alone.

Keep the locked GROVER measure, monitor every 25. Need three readings ≥297/300, the first nine with mastery and ≤30% on unseen development, then a delay of at least 500 updates before three consecutive readings with ≥297/300 and ≥104/115. Require the final three also high plus ≥103/114 on the independent split for every seed. Report if the last 41 readings are all high too. Diagnose stop production and three alternative questions on the final weights only. To prefer an intervention over its matched alternative require at least two converted failures, no reversal, and no regression larger than two independent raw answers on any seed. A high single reading is insufficient. Earlier results motivated these choices, so none of this turns a known study split into a new blind task.

Run the same fixed [CAMPFIRE](CAMPFIRE.md) 24+24 and old exams as CROSSTOWN on each final weight file. For a useful writing gain keep the earlier threshold of three additional stories with both structure and cause and two additional whole visits per seed. Preserve each old panel within two points, earlier ordinary visits within three of 192 and no extra unwanted responses on either test. Record even completely silent or incoherent output. No matched 52M pretrained GRU exists. The exact exposure control is the full 52M writer with neither intervention. Retain the earlier shuffled, no-decay, miniature GRU, and initial-weight comparisons separately. A rule-learning effect does not by itself establish better storytelling.

## Cost, risks and predictions

A disposable diagnostic. No fresh sources, new access, sensitive data or personal examples. Use only the approved SEAFOLD weight-only copy and previous public or synthetic lessons. No physical actions. Inspect each pilot and immutable restart at 100 with 10 matched updates, temperatures below 86 C, 6.5 GiB allocated limit and original storage floor. One rental maximum under the existing checks and independent cutoff. Budget ≤USD 3 per order including setup, disk and both directions with ≥25% allowance, ≤USD 120 cumulative through this investigation including holds, ≤USD 200 project. Use the existing 32,000 comparisons first. Keep incomplete runs and failed checks.

I predict more settled endpoints with cooling and fewer large practice drops with the tighter gradient cap. I am less confident that limiting gradients improves independent answers. I expect one or more delayed passes among twelve attempts but no three-seed integration success. Isolated fact lookup, language retention and writing need separate scores.

## Reproduction

Use the existing INPUTS (original verified courses) and private TRIALS volumes from CROSSTOWN. Set CIRCUIT_V2_HOME to TRIALS, CUBLAS_WORKSPACE_CONFIG to :4096:8 and CPU thread counts to one. From this directory the following are the local equivalents for the first Joint fit. Substitute even, settle or tight and 2 or 3. The final read and its replay run in separate fresh processes.

```
python -I -B test_breakwater.py
python -I -B breakwater_run.py INPUTS TRIALS 1 joint pilot
python -I -B breakwater_fit.py INPUTS TRIALS 1 joint pre
python -I -B breakwater_fit.py INPUTS TRIALS 1 joint fit
python -I -B breakwater_worker.py INPUTS TRIALS 1 joint
python -I -B breakwater_read.py INPUTS TRIALS exam 1/joint
python -I -B breakwater_read.py INPUTS TRIALS repeat 1/joint
python -I -B breakwater_scores.py INPUTS
python -I -B test_breakwater_public.py
```

The fit command resumes from the most recent matching receipt. Use the earlier [CROSSTOWN](CROSSTOWN.md) worker preparation with breakwater_pack instead of crosstown_pack. Verification before transfer and after return is mandatory for those commands. The supplemental compressed-data-free USTAR course is 51,200 bytes, SHA-256 e36b5048d09b98acf6a1ee7cdea1e1a7de185aa3fc976b4c7649c33a892b31db. It includes only the numerical train/development inputs and eight inspected scripts. The rest is from the original input archive and certified weights-only export. No retained optimizer on worker removal. The optional local `study_buffer.py INPUTS TRIALS breakwater 1/joint` shares a single checked file read between the two private examination processes. The public checker reads numeric scores and hashes only.

Preflight. All 192,000 schedule entries, early and post-boundary AdamW mock updates, receipt rejection and low gradient cap were checked on CPU. Worst observed discrepancy from independent direct clipping was 1.46e−11. Three reference receipts regrade to 25, 17 and 23 complete visits / 192 and zero formed grounded events / 24. This is preflight only.

## First seed, 26 December

All 52,464,160 coefficients were eligible. The entire prefix of the training record, optimiser and parameter hashes agree through 8,000 across the two gradient limits and through 32,000 within each pair of schedules. All four ended with 300/300 practice exact. The repeat exam used a new process with reversed order. [Course](metrics/breakwater_course_001.csv) · [timing](metrics/breakwater_fits_001.csv) · [changes](metrics/breakwater_change_001.csv) · [wordings](metrics/breakwater_wording_001.csv) · [same final writer](metrics/breakwater_writers_001.csv).

|Condition|First sustained high|Best → last monitor /115|Unseen pair /114|Three other forms /114|All old visits /192|Unwanted /84|Stories with requested event and form /24|
|---|---:|---:|---:|---:|---:|---:|---:|
|Original OPEN|–|–|–|–|25|84|0|
|Even|28,725|109 → 2|2|4, 4, 3|0|24|0|
|Settle|28,725|112 → 107|111|70, 1, 30|0|72|0|
|Tight|14,425|115 → 115|114|0, 0, 0|0|84|0|
|Joint|14,425|115 → 115|114|0, 0, 0|12|0|0|

The three other forms ask where to go, put the service before the departure point, or replace the original preposition and ask explicitly for a stop. Different inputs differ in several ways. Settle's first pieces were correct in 77, 2 and 30, with 70, 1 and 30 also ending correctly. It produced at least 300 words in 20/24 stories but only four ended. None passed the form check. Joint was silent for all 384 ordinary turns. None of these four surpassed the integrated baseline. All 84 baseline silences were already violated on this seed.

My prediction of fewer practice drops with a tighter limit failed here. Even, Settle, Tight and Joint had 41, 31, 48 and 41 subthreshold practice readings respectively. The tighter gradient limit was associated with earlier transfer on this one seed. It also failed entirely on the other phrasings. In the normal-limit pair the final learning-rate schedule made a large difference. Both copies first reached a high score late, then diverged after the cooling schedule began. This result is evidence that continued training after a late improvement can destroy the ability while preserving the entire practice score. More seeds are required for any method decision.

## Final paired result • 27 December UTC

All twelve fits finished. Each had 48,000 updates, all 52,464,160 coefficients available for learning, 28,197 mutable values and a 100-update checkpoint with ten repeated updates. This is a text problem with 300 fixed practice pairs. The same 114 withheld pairs recur across conditions, phrasings and starts. No operating system or motor controls were involved. No subsequent writer used these final weights as a replacement for its parent.

[The matched-prefix test](test_breakwater_match.py) compared every published observation, including the two hashes of top choices, through 8,000 across all four and through 32,000 within each clipping condition. The training series, model and optimiser evidence in [the saved records](metrics/breakwater_backups_001.csv) agree at both boundaries on each start. Temperature maxima in fits were 53–63 C, peak allocated 2,952,834,048 bytes. Fit seconds ranged from 1,246 to 1,271 rounded. See [costs](COSTS.md) for actual billed work. Exams ran locally with two matching, reverse-order processes. To stage a verified private copy for a slow volume use [temporary_writer.py](temporary_writer.py) and [study_twin.py](study_twin.py) with the original volumes. The public test only needs the checked-in tables.

    python -I -B test_breakwater_match.py

### What the writer learned

Entries in each cell are starts 1 / 2 / 3. High means three consecutive monitor readings meeting the predeclared practice and transfer limits. The delayed score additionally requires early failure and a high finish on both held checks.

|48k schedule|First high at update|Last practice /300|Last monitor /115|Unseen /114|Delayed passes|Practice dips|
|---|---|---|---|---|---:|---|
|Even|28725 / 30650 / 17350|300 / 300 / 293|2 / 106 / 61|2 / 98 / 58|0/3|41 / 36 / 49|
|Settle|28725 / 30650 / 17350|300 / 300 / 300|107 / 110 / 115|111 / 111 / 110|3/3|31 / 34 / 42|
|Tight|14425 / 15850 / 14325|300 / 300 / 300|115 / 113 / 113|114 / 112 / 114|3/3|48 / 39 / 48|
|Joint|14425 / 15850 / 14325|300 / 300 / 300|115 / 115 / 115|114 / 114 / 113|3/3|41 / 30 / 44|

Cooling alone rescued all three endings. So did tighter clipping alone. Adding either to the other converted zero failures. Both single changes meet the rule for preference over Even on the original task. The combination earns no separate decision. Cooling began after the first high in all cases, so it cannot explain why transfer started. Tight clipping preceded the earlier high on all three starts. My prediction about reliably reducing practice dips was wrong. Tight had more dips on starts 1 and 2. Only start 2 Tight missed the extra final 41-reading stability test among the nine passes.

### How specific that learning was

All three alternative forms use the same problem and answer. Each cell gives complete replies out of 114 unless marked. Old visits here are short two-turn interactions. Story scores require both the requested structure and event.

|Arm|Where|Service first|Stop wording|Old visits /192|Unwanted /84|Complete stories /24|
|---|---|---|---|---|---|---|
|Parent|—|—|—|25 / 17 / 23|84 / 84 / 84|0 / 0 / 0|
|Even|4 / 4 / 31|4 / 1 / 3|3 / 16 / 18|0 / 0 / 0|24 / 82 / 47|0 / 0 / 0|
|Settle|70 / 0 / 6|1 / 0 / 0|30 / 1 / 1|0 / 0 / 10|72 / 61 / 4|0 / 0 / 0|
|Tight|0 / 38 / 63|0 / 0 / 0|0 / 5 / 56|0 / 0 / 12|84 / 16 / 0|0 / 0 / 0|
|Joint|0 / 0 / 3|0 / 0 / 0|0 / 0 / 4|12 / 0 / 12|0 / 84 / 0|0 / 0 / 0|

All twelve ended with zero retained correction and remembering successes on the two earlier 24-case panels. No writer met the integrated test. Start 3 Settle reached at least 300 words on 24/24 yet ended zero of them. A model that stops talking can score perfectly on restraint. The old two-turn and positive scores expose that problem.

**Decision.** The late improvement is reproducible in the full circuit on a narrow, regularly expressed rule. It does not give us a general writer. Keep the schedule experiment for controlled reasoning studies. Keep the pre-specialisation conversational starting point for the companion. Any trial of replay with varied language should separately test access through new wording and preservation of answers the parent got right.

[Transfer](metrics/breakwater_change_001.csv) · [All forms](metrics/breakwater_wording_001.csv) · [Interference and writing](metrics/breakwater_writers_001.csv) · [Individual stories](metrics/breakwater_items_001.csv).
