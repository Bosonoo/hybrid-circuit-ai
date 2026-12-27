# MEETPOINTR • carry a reply through a real change of mind

Registered 2026-12-24 21:28:28 UTC. [ANCHORLINER](ANCHORLINER.md) showed a very large gain for practising the consequences of a question, with a cost in uninterrupted travel. The first two [MEETPOINT](MEETPOINT.md) electrical runs learned to answer the first question in 1,840/1,840 on Feedback but only held the meeting place correctly on 678 and 380 at destination. The first two Lag electrical runs held 1,678 and 1,669, with only 151 and 165 of 460 complete sets. The first GRU favoured Feedback. Use both alternatives, three seeds and both learners. Exclude the weak memory-blind Present in this follow-up. Original results and gates stand. This is one teaching revision, not a second attempt at ANCHORLINER.

## Keep exactly the same messages

Repeat all 512 updates on the identical one-message and zero-message practice histories, same starts, optimiser, batches, teacher travel, same total loss weight for question answering, frozen traveller and ten-update restart check. After each message ask for the current meeting site once immediately and once at the end. No changes on message-free practice. Question losses averaged. The extra answer uses the same label as the last. Use all three teaching conditions, at the same width and exposure.

* **Side** asks the intermediate question on a branch. The trip resumes from just before asking.
* **Cut** continues in the state that produced the answer. Stop the gradient there, including the old travel state. The early question has its own gradient and the same weights still train after the cut.
* **Through** continues with the post-reply state and lets gradients through. Identical forward computation to Cut before fitting. No added weights or new information at test. The carrier for the most recent destination is supplied across all questions. Returning a station takes a single read, without a language sequence.

Original timetable with interventions, plus a new 460 × 4 timetable using random seed 9572063. Same two-message timing to avoid confounding message transfer with duration. Require disjoint control sequences. Run the identical continuous transition in every evaluation. Repeat both exams in reverse carrier order from an independent process. Score immediately after each message, at the end, jointly and by type of change. Separate consideration from a confirmed change. Retain the original old panels, ordinary journeys, erasure, sham and exchange of the 32 meeting voltages alone. Preserve every incorrect response in coded form.

## Decisions

Use all the [original requirements](MEETPOINT.md) including the 90% recall thresholds, 75% route, 70% complete history, 60% all four, old one-leg ≤2 points lost, 80% donor, 20-point erasure effect, on both timetables per seed and Hard / Soft. For each learner, gate design and carrier, assess Through versus Side, Cut versus Side, Through versus Cut separately. A teaching advantage requires the candidate above all thresholds, ≥10 points mean gain on complete histories on the new timetable, no loss >2 points per seed there or on old complete histories or ordinary meeting recall. Report all results if the study stops before all 36 fits. No pooling learners.

Prediction. Carrying the question should help Feedback survive later travel. I expect Through to beat Side on the electrical Feedback learner. I am uncertain whether the later training error needs to reach the early exchange. A method that learns to hold everything will mishandle actual changes. The GRU and one-step Lag trace are important independent controls. No inference to a trained writer or the desktop.

Local CPU only, one thread per fit, unchanged storage floor and no new rentals. Run `python -I -B meetpointr_run.py HOME fit 1/rc/feedback_through`, then replace `fit` with `exam` and `repeat` independently. Repeat with `side` and `cut`, `lag`, `gru` and seeds 2 and 3. Regrade archived records with `python -I -B test_meetpointr_public.py`.

## All fits verified • 26 December 2026

All 36 fits, both timetables, hard and soft carriers, both exam orders and ten-step restart checks verified. The small Feedback circuit trained through the reply reached every original threshold on all three seeds. On the fresh hard timetable, complete histories of 1,840 rose from 581/1,804/1,604 when the trip continued without that exchange to 1,710/1,819/1,611 when trained through it. The 20.9-point mean gain came almost entirely from the first seed. Carrying the state but cutting the derivative got 1,518/1,771/1,528. Through beat Cut by 5.9 points, below the 10-point comparison gate. The GRU also passed as a traveller with Feedback, 1,823/1,779/1,813. The prediction about Feedback against Side held. The derivative alone has not earned the same claim. Lag deteriorated. This is a supplied destination carrier and a single station reply.

Columns give independent fits 1 / 2 / 3 in that order. History counts require all checks for that history. A quartet passes only if all four related histories pass. See [checks](metrics/meetpointr_checks_001.csv) for the separate early, late, ordinary, old skill and state replacement tests and [paired comparisons](metrics/meetpointr_decisions_001.csv) for the locked thresholds.

|Model|Variant|Earlier hard / 1840|New hard / 1840|New soft / 1840|New hard quartets / 460|New hard ordinary / 460|
|---|---|---|---|---|---|---|
|rc|feedback side|658 / 1799 / 1582|581 / 1804 / 1604|580 / 1802 / 1588|4 / 424 / 367|460 / 460 / 460|
|rc|feedback cut|1498 / 1774 / 1501|1518 / 1771 / 1528|1513 / 1769 / 1497|249 / 400 / 312|323 / 460 / 460|
|rc|feedback through|1711 / 1814 / 1590|1710 / 1819 / 1611|1701 / 1819 / 1586|412 / 439 / 382|460 / 460 / 458|
|rc|lag side|1385 / 1588 / 1327|1375 / 1612 / 1326|1374 / 1612 / 1279|136 / 232 / 165|252 / 258 / 219|
|rc|lag cut|1023 / 1180 / 663|1030 / 1164 / 733|1020 / 1164 / 708|35 / 45 / 13|85 / 82 / 39|
|rc|lag through|859 / 1063 / 687|799 / 1005 / 726|796 / 1005 / 700|15 / 27 / 17|62 / 54 / 46|
|gru|feedback side|1757 / 1776 / 1802|1766 / 1754 / 1813|1759 / 1746 / 1813|407 / 425 / 446|460 / 460 / 460|
|gru|feedback cut|1763 / 1734 / 1634|1759 / 1710 / 1624|1757 / 1704 / 1623|392 / 379 / 271|460 / 460 / 460|
|gru|feedback through|1829 / 1811 / 1811|1823 / 1779 / 1813|1819 / 1772 / 1809|453 / 438 / 439|460 / 460 / 460|
|gru|lag side|804 / 915 / 659|821 / 897 / 707|818 / 896 / 708|2 / 6 / 6|30 / 32 / 29|
|gru|lag cut|194 / 339 / 236|199 / 280 / 237|197 / 280 / 237|0 / 0 / 0|23 / 15 / 24|
|gru|lag through|160 / 207 / 176|153 / 213 / 161|149 / 212 / 161|0 / 0 / 0|18 / 23 / 31|

Exchange of only the meeting voltages gave 1,835 / 1,819 / 1,835 donor answers. Erasure left 72 / 64 / 57 on the new hard Feedback Through tracks. On soft, Through gained 1,136 over Side and 327 over Cut of 5,520 total. The GRU gained only 82 over Side for either carrier and already did well in Side. It also passed the absolute requirements. These totals are repeated paired histories, not 5,520 different itineraries. The change that trains through an intermediate exchange is worth trying in long writing, with an independent test there.

For split volumes run `python -I -B study_volumes.py INPUTS OUTPUTS meetpointr fit 1/rc/feedback_through` and the two exam phases in separate processes. Use `report.DATA=study_volumes.split(inputs,outputs)` in the scorer before `meetpointr_scores.emit()`. All earlier timetables remain intact. Both the first completion and the interrupted partial work are retained.
