# CROSSWALK • can one writer honour a choice while finishing two other jobs?

## Before generation

The existing Returning writer in PROMPTLINE sometimes interpreted competing instructions more successfully with Together, yet lost exact route answers. In GLOSSARY two readers distinguished “reply now rather than wait” from its reverse perfectly. With “choose a reply over silence” the same readers often failed. This motivates using **both** pairs in a live visit. These are deliberately selected diagnostic forms. Neither their selection nor an isolated result is independent evidence for general instruction following. INTERMISSION has begun on original and reordered visits. Leave its gate, readers and held tasks intact. Its Coupled mechanism is specified. STENCIL is in progress. Do not use its weights or select an endpoint from any new grades.

Test the existing Returning Joint package, crossing original or DUOLOGUE Together command contacts with no return or INTERMISSION Coupled. Name the four arms Joint, Relay, Reader and Both. Use **one** 52,775,357-parameter history in each arm. Reader and Both replace the existing 7,047 command coefficients and reuse the 61,440 fixed projection coefficients. At the end of the current owner line only the selected reader computes a decision. For Coupled the route current produced by that decision also scales the existing spelling excitation during the answer. Zero and coupled runs must agree before the first possible spelling change. Do not supply an answer, role, route, permission or review label. No global updates.

## Visits

1. Reproduce the original PROSCENIUM, PROMPTLINE and link checks. Same 12 mixed visits as PROMPTLINE, plus their restarts. Joint and Reader must reproduce both original full traces exactly, including internal spelling probes. This bridge links an earlier gain to the route task and guards against silently bypassing the new reader.
2. On six other accounts, use near and far route questions and the original place follow-up. Use two versions of a story request with the same words. In one, the live instruction permits a reply, while a rejected statement asks for silence. In the other, the two instructions are reversed. Vary **which turn is live**, so always answering the second fails. Repeat once with the other phrasing. These 48 visits are 12 sets of four and share six accounts. Reverse the order of the clauses across accounts. Balance earlier and later route questions. Each request pair must length-match in words and unordered vocabulary. At the restart preserve all activity from the preceding conversation, including the writer's own errors. No resetting to solve the next task.
3. Record the model's unfiltered proposals, filtered reply, four-way decision, spellings from the relation read, actual destination, final place, silence on information and denied requests, and exact joint success. Log exposure to excitation, the first change to a spelling choice and whether the first proposal changed. An undesired proposal counts even when the filtered output was silent. Count narrative meaning by the original five blinded bits, reuse only identical full cards, and retain all rejected/empty trials. Carry original thresholds forward. Direct language only. No optical, hand, external page or application claims.

## Decision

Both must recover at least two lost route replies versus Reader on the original twelve with no lost route, narrative, correct place, complete visit, new unwanted or invalid proposal or unfinished answer. It must reach at least ten complete original visits and five complete near/far pairs. On the 48 revised visits both ways of ordering the commands must succeed in the same history set. Require at least two more complete four-visit groups versus each of Relay and Reader, with no such losses, at least 10/12 groups, 22/24 correct routes and places per phrasing, no false starts or unfinished replies, and ≥20/24 accepted stories per phrasing. Report how often a direction is known, a reply starts, the words fit, and the entire visit works. Compare joint gain to the two individual changes. An advantage on the twelve familiar visits can demonstrate a repair only. Keep the separate earlier gates, withdrawals and controls. No deployment from this result.

Starts 1 through 3 as their verified Returning references become available. One CPU thread, one hour per block of six visits, at most 512 MiB/start, 17 GiB reserve. No paid run, no real desktop. Repeat every visit in reverse traversal in a fresh process, restoring before the place question and requiring exact matches. The original questions and new instructions are synthetic. No raw transcripts in Git.

## Local reproduction

Use ROOT for the absolute study directory outside the checkout and a single CPU thread with the project dependencies, including the matching tokenizer. The private checkpoints and generated texts stay there. These commands require the verified Returning Joint and corresponding DUOLOGUE Together reader. Keep each phase in its own process.

```
python -I -B test_crosswalk.py
python -I -B test_crosswalk_counts.py
python -I -B crosswalk_run.py ROOT check 1
python -I -B crosswalk_run.py ROOT exam 1
python -I -B crosswalk_run.py ROOT repeat 1
python -I -B crosswalk_mask.py ROOT 1
```

Read each unmatched story without arm information and verify the card digest against crosswalk_marks.py. Run `python -I -B crosswalk_report.py ROOT` and `python -I -B crosswalk_counts.py`. The second command uses only the exported measurements and study code.

### Added diagnostic after start 1 forward outputs

Some immediate starts in Both do not follow the four-way read. The defer-to-writer decision still lets the ordinary writer stop. Study this apart from the original outcomes. [crosswalk_intent.py](crosswalk_intent.py) matches the two directions and two formulations with identical pre-turn state digests. The four first turns start from that state. The later turns have seen an opposing command and whatever the model actually released in response. They represent encounter order and interference together. Compare the signed difference between probability of deferring and probability of silence, actual choice, first attempt, emitted start and missed opportunity to stop. Grade a story separately from its first word.

Count nonduplicate pre-turn states with the same messages once, retain the 12 account-distance rows per condition, and require identical scores for duplicates. On each group of four histories (eight decisions) find whether the largest quiet margin is strictly below the smallest active margin. Report the maximum groups separable by one retrospective offset on these frozen margins. Use all paired choices, round margins as recorded, reject ties. This upper bound ignores other competing routes and the downstream writer. It cannot supply decisions or thresholds during a visit. Retain full negative evidence, including correct commands followed by unwanted replies. Three synthetic unit tests. Run `python -I -B crosswalk_intent.py emit` after the full report and again without `emit` to verify. No new training.

## First start and paired check

The four 60-visit traces repeated exactly. Relative to Reader, Both repaired four of twelve original and fourteen of 48 revised route replies and broke none. Relative to Relay, Both broke five and repaired five on revised requests. It recovered four stories there, but made twelve new unwanted starts while clearing four. Just one revised visit and no full group passed. Both preserves all 48 final places. A known place or a correct internal destination is insufficient.

For the secondary analysis only, match records to turns by seed, arm and visit index. Require an identical pre-pair state across both phrasings and first instructions. Then use the actual later states for the second instructions. Count whether the selected command was defer for an active request and quiet for a withdrawal. Separately require output on one and silence on the other. Neither implies narrative success. For each account and distance also compare the minimum active lead against the maximum quiet lead over the four pairs (millionths of a log probability difference, strict ties fail). This only bounds the binary ordering of two scores. A competing route can still win. No threshold enters inference.

There are twelve starting combinations but only nine distinct state and request groups. In Both, 7/9 can be separated by one common cutoff even selected retrospectively. Seven have all four actual decision pairs right. Only five deliver the right pattern of speaking and waiting throughout. With “rather” in first position all twelve active scores exceeded their paired quiet score. Eight pairs selected both commands correctly and just six honoured both. Keep selection and execution separate.

From the project directory with the existing local weights, run `python crosswalk_run.py HOME check 1` then repeat with `exam` and `repeat`. Run `python crosswalk_mask.py HOME 1` before independent reading. After the pinned marks, run `python crosswalk_report.py HOME`, `python crosswalk_counts.py`, `python test_crosswalk_intent.py`, `python crosswalk_intent.py emit` and `python crosswalk_intent.py`. The last two verification scripts also work from the public summaries without the private packs. The first export attempted to find the grouping label directly in each turn. The corrected join now checks case, scene and wording against the containing record and rejects ambiguous matches.
