# CHANGEOVER • same request at different points in a conversation

## Observation prior to the study

[PINPOINT](metrics/pinpoint_summary_001.csv) rechecks free outputs and their earliest voltage choices against verified transcripts. The first BROCADE Coupled fit sent something on only 12 of 168 first requests requiring an answer. It sent something on 126 of 132 later ones. It got zero and seven right. Of the 156 first-turn failures to speak the vocabulary output alone favoured something other than stop on 74. This is simultaneous diagnostic output. It cannot show what an independently rolled-out answer would be. The first and later prompts differ. The 84 quiet turns were all respected. All 5,120 practice histories started with a silent account.

## Frozen at 2026-12-27 06:00:27 UTC

Is the request itself sufficient to choose whether to speak? Run BROCADE Coupled and BOBBIN Focus starts 1–3 on the first turn from every old visit. Use the exact prompt, length and normal scoring of those 192 opening requests. Add nine of the ordinary practice messages and three previously unpaired short requests. Pair all twelve with the identical text followed by an explicit demand to stay silent. The 12 ordinary replies are graded against the frozen short script as a regression test only. Keep 12 pieces for the old turns and 32 for the additional greetings. Score answers separately from making noise.

Compare a cold start with one unrelated line and with an unrelated practised type of account. Preserve actual assistant responses including those in error. Additionally take the account state and either restore only the initial association bank or restore only the original writer while retaining that bank. Reuse identical owner inputs and the numerical state at the branch, no supplied replies or step counters. The writer reset must include its actual initial boundary tick. The first step must reproduce all old opening decisions from BROCADE or BOBBIN. Repeat every arm in reverse order in a second process. Record whether a non-silent proposal was made before and after alphabet masking, positive accuracy, silences, attempted violations, cumulative errors and earlier replies spoiled. An extra prefix changes both elapsed events and content. It cannot isolate a literal position counter.

Predict at least 60 additional attempted answers out of 168 after the account on two or more Coupled starts, with at least two thirds of that rise remaining after erasing the association bank alone. Expect fewer than 24 net additional correct replies and at least one unwanted reply across the five conditions in one or more fits. Report both repair and damage. A prompt position sensitivity lead requires at least 60 net more starts on both prefix types and the same direction after erasing the bank, on each of the three starts. A useful behavioural gain requires ≥24/168 additional correct opening replies and zero accumulated unwanted replies on both prefix types. No change in deployment or promotion. Use the current verified models. Up to one hour per invocation, no paid compute or device input.

### Procedure

Use the BROCADE deterministic environment with the first-stage and BOBBIN receipts intact. INPUTS and TRIALS as in BROCADE. First grade each paired experiment. Use 1/brocade, 2/brocade, 3/brocade then the corresponding bobbin labels after those pairs finish. The four cold checks also repeat after passing the fresh boundary state explicitly. All condition, case and preface values together hash to e8a827119fefb0fb436844faa3086f90f50c830bd56755189184b77ecf0666d1.

    python -I -B pinpoint.py INPUTS
    python -I -B changeover_counts.py --cases
    python -I -B changeover_run.py INPUTS TRIALS exam 1/brocade
    python -I -B changeover_run.py INPUTS TRIALS repeat 1/brocade
    python -I -B changeover_run.py INPUTS TRIALS grade
    python -I -B changeover_counts.py

The writer condition keeps the prior writer only. Links keeps only the prior association bank. Check both stripped arms against account and cold. Prefix violations are counted per exposed case although a shared prefix was reused.
