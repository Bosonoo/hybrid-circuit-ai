# ECHOQUILL • does hearing its own noun guide the next event?

## Frozen comparison before running any interventions

On the first KEYSTONE fit an earlier sentence announcing a tool raised the number of reviewed solutions from 7 to 15 of 48. This could be a practice effect without the noun influencing the next sentence. The first tape check also found that an isolated word such as camera uses a different segmentation from one read with a space. Replacing one object with the other in the same original account would keep piece count in very few cases. Compare runs of exactly the same duration up to the first new decision.

### Cases and limits

Use each of the three fixed 52M KEYSTONE Before and After writers on the same 48 paired requests, with all four previous messages, independently reproduced. No fitting. Keep unguided scores unchanged. Match one occurrence of the exact phrase “had the X.” containing the canonical isolated spelling of a tool, ending at a piece boundary. It may be a *wrong* tool. Use the first such occurrence only. Require a donor from the same start, arm and batch of 12, a different freely announced item with the same piece count. Choose the nearest subsequent eligible response cycling through the batch. These are matched interventions, not a random sample of all stories. Record exclusions and denominator out of 48. No target label decides which tool to exchange. First start available for designing the question. Repeated cases and phrases across starts. Device outputs disabled. Single local GPU, under 6.5 GiB allocation, 17 GiB storage margin and one hour per arm and direction with ordinary thermal cutoffs. No private text exported.

* Replay each unchanged opening and autonomous story exactly. On the intervention branch use the identical state before the noun. Keep the outward prefix up to and including the full stop of the announcement identical to the recorded original. The writer receives no added question. It may propose a different piece inside that prefix. Count those divergences and prohibited proposals. After that full stop the writer is free until its own stop or the original 128-piece limit.
* Sham uses the original noun and current from a clone. Body changes just the isolated pieces sent into the writer's next recurrent steps. Last changes those sent to the lexical return as its most recent piece. Echo changes both. Continuous changes only the 640-value item current supplied to the last layer beginning at the first announced item piece. Combined changes both feedback paths and this current. Use the actual donor writer drive. The donor entered the same writer with another history, so this current need not represent a correct answer. Never move a donor's live state, memory, character contacts, name or location. No trial supplies a desired action, problem or expected continuation. Other trials in a batch with no intervention keep their free paths.
* Reverse branch and batch order in a fresh process. Require bit identity of evidence, words, counts and state. Assert pre-intervention equality and sham parity at the original free output and subsequent electrical state, per batch. Recheck unchanged state fingerprints and weights. Record all six branches even on exclusions. Count changes of the continuation, stops, first changed decision, the original and donor problems, exact matching action, effect, and ordered triple. Include novel and incomplete continuations in denominators. These are narrow matches to practice, not a human story-quality score.

### Test of the mechanism

Primary on Before, keep eligible announcements by sentence two. Require at least 16 eligible on each start to interpret. Count the number that acquire a donor practice problem as the first **subsequent** matching problem, minus those that lose one. Require net ≥4 of all 48 per start with Echo versus Sham. Keep both losses of the old problem and changes to unrelated problems. For stronger evidence require ≥2 net gains of the ordered donor problem, matching action and effect per start. Compare the same thresholds on Continuous. This distinguishes two possible sources of the difference. After is a timing control with a problem often already expressed. Also report any repairs to an originally incorrect choice and spoils of a correct one, without crediting an intervention as an autonomous answer.

I expect the prior writer layer can carry some information from the generated noun, but the continuing object drive might be the stronger source. No announcement, missing donor or a selective effect on existing practice alone cannot establish deliberate rereading. No visible page or functional ability to return to the document is tested here.

## All six frozen courses • one part of the effect survived

The original free stories and sham continuations reproduced, including state, in the reverse replay. Each Before start had 48 requests. Of these, 23, 33 and 39 met the early donor condition. The following are **net changes** to the subsequent practice problem matching the donor's announced item, with exclusions unchanged. A substitution can remove the right original answer.

|Intervention|Start 1|Start 2|Start 3|
|---|---:|---:|---:|
|Last|0|0|0|
|Body|6|5|9|
|Echo|6|5|9|
|Continuous|11|18|17|
|Combined|19|25|37|

Echo changed 19, 23 and 31 eligible continuations, passing the first criterion. Continuous had a larger net effect each time. Every route gave **zero net additional ordered problem, action and consequence chains**. With Echo one, two and zero previously wrong requested problems were repaired, but 12, 7 and 15 correct ones were spoiled. The feedback of a previously spoken noun can alter upcoming language in this matched setting. The results leave spontaneous inspection of an earlier page and successful event planning open. The After courses are retained in [all contrasts](metrics/echoquill_contrast_001.csv). See [decisions](metrics/echoquill_decision_001.csv).

Rebuild with the verified 52M input folder, `python -I -B echoquill_run.py ROOT INPUT exam 1/after 1/before` and the same with repeat. Use starts 2 and 3 similarly. Run `python -I -B echoquill_report.py ROOT` and verify using `python -I -B echoquill_counts.py`. Local, $0.
