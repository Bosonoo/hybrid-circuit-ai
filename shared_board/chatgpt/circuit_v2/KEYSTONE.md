# KEYSTONE • can the writer use a detail it has just written?

## Decision before training

The first masked QUARRY review exposed an awkward split. The layer-12 writer gave the right three words 40 times, yet only eight of 48 stories actually helped. The early return got seven and damaged chat. The 528-situation alternatives got zero at the same training budget. One common mistake was giving a visitor in a wet coat a written note on a blanket, then saying they were warm. It was easy to keep the word for the object and still choose the wrong interaction.

Try an ordinary narrative move. State who has the object, then introduce a need. The writer may use its own recent output to choose a more relevant problem. If it hears itself say who has a drum, is it more likely to introduce dancers who need a beat? This can also fail by repeating facts, stopping early or losing the action while spelling the name. It does not demonstrate reading from a page. The writer receives electrical feedback from its own language output as usual.

## The single change and its control

Train matched 52M electrical writers locally. **Before** practises a short sentence naming the person and tool between the opening and the problem. **After** puts the very same sentence just after the problem and before the action. No added input, command tag, action-specific words in the extra sentence, examiner instruction, template fill, search over completions or plan from the host during inference. Free generation from the first piece. No new parameters. Initial checkpoint, all 36 prior situations, order, questions, answers outside the permutation, optimizer, masks, positions of rehearsal, random streams and model architecture stay fixed. Use layer 12 and the original BOBBIN inlet, the same inherited 52M weights as QUARRY and the existing BOOKCLOTH Both state on evaluation. These mixed variants still use structured word contacts and a practised spelling mechanism. Compare the earlier plain QUARRY layer-12 condition descriptively. It has shorter different training answers so only the two new fits have equal exposure.

* Starts 1, 2 and 3. Same 640 updates, eight histories per update, 640 pairs of stories, whole loss through request and answer. Freeze materials and verify count and identity per pair before fitting. Preserve complete private checkpoints at 100 and 640 with the same ten-update restart comparison. Same parents, settings, latency, memory, disk, temperature and deterministic parity checks as QUARRY, at most 3,600 s per pass per arm. No rent, input device or paid service.
* Keep the 48 opposed development histories and common prefix as in BOOKCLOTH, including regular and explicit switches, notes, prior and later answers, withdrawals, old chat, and the independent 48 requests with a new purpose. A 128-piece reply must end itself. Measure the newly introduced problem before looking at the action. Track the requested versus rival tool's first mention and whether the problem is an exact practice match for the right tool, another tool, or neither. A role sentence alone earns no success. Score before and after the usual vocabulary mask. Retain the automatic BROCADE scores and separately audit the 48 free implied requests with the same five ERRAND decisions, masked to arm and aggregate score. Preserve false positives, false negatives, repeated situations, matched repairs and spoils, and pairs. A benefit to the practice order does not by itself prove that a particular word caused the gain.
* Require at least four more reviewed solutions, at least two more opposite pairs and **no new unwanted attempts** compared with After for **each** start before crediting the placement. Keep the same whole-writer gate as QUARRY. At least 24/48 reviewed successes, 8/24 pairs, 20 complete and six complete pairs, no more than two new losses in each of chat, explicit requests and notes, no inappropriate speech or blocked symbols. An exact repeated lesson is evidence of choosing a suitable response, not evidence of creative novelty. An exogenous new request, action and effect on the reserved purposes remain independent transfer requirements.
* I expect the extra sentence to bring more tools into the first two sentences. I predict Before will improve choice of practised problems and reviewed outcomes over After. I do not expect either version to solve unseen purposes in general. If Before is promising, a separate fixed-state intervention can exchange an emitted tool while leaving the original memory intact. Keep interventions out of the main scores. Failure to generate the sentence or to use it is a result.

## Locked before the first update

The extra sentence is simply the name, “had the”, the tool and a full stop. It is part of the desired prose during training only. Count it separately from an actual use. Matched practice checked that the sequence of requests, turns, contacts and hidden assignment changes agree for every training pair. Every corresponding history has the same multiset of input symbols and of joint next-symbol, source and turn supervision. The new targets change their order. Each variant gives every original incident in training, across the same histories, without truncating any answer. The two variants use the same amount of padding step by step. The largest practice answer was 100/98/97 pieces, within the 128-piece free ceiling.

| Start | Real pieces | Supervised answers | Role pieces | Padded clock ticks | Pairs per incident |
|---|---|---|---|---|---|
| 1 | 664,544 | 174,311 | 45,237 | 1,066,496 | 11–27 |
| 2 | 666,075 | 174,078 | 44,824 | 1,062,656 | 7–24 |
| 3 | 665,209 | 173,953 | 45,056 | 1,068,800 | 8–27 |

All three existing private parents and selector weights verified. Inputs affected later scores in the CPU gradient test without affecting earlier logits. The count script had a stray line from the previous study and failed static compilation before fitting. Removed and rechecked. The overlap test detected the right and wrong tools, reversed actions, and the location of the extra sentence.

    python -I -B keystone_cases.py INPUTS
    python -I -B test_keystone.py INPUTS 1 2 3
    python -I -B test_keystone_mask.py INPUTS
    python -I -B keystone_train.py INPUTS INPUTS/v2inlet27 check 1
    python -I -B keystone_train.py INPUTS INPUTS/v2inlet27 pre 1/after 1/before
    python -I -B keystone_train.py INPUTS INPUTS/v2inlet27 fit 1/after 1/before
    python -I -B keystone_report.py INPUTS
    python -I -B keystone_read.py INPUTS INPUTS/v2inlet27 exam 1/after 1/before
    python -I -B keystone_read.py INPUTS INPUTS/v2inlet27 repeat 1/after 1/before
    python -I -B keystone_report.py INPUTS
    python -I -B keystone_counts.py
    python -I -B keystone_mask.py INPUTS 1 1 96 compact

Repeat each run for 2 and 3 separately. The mask joins identical outputs within the same prompt and expected facts while hiding arm, numerical results and order. Use keystone_marks.py for the five predeclared decisions before matching scores with keystone_audit.py INPUTS. The primary early mention is any literal mention in the first two sentences. Compare to the exact practiced sentence and the position of the first intact practice problem. Neither substitution nor forced phrasing in a scored story is allowed.

## First start • the introduction changed which problems were attempted

Both 640-update fits and both free runs replayed. Tool mention in the first two sentences rose from 16 to 45 of 48 when the extra sentence came first. Sentences matching an exact practice problem from a different tool fell from 14 to 5. The automatic story score went from 15 to 20. On the masked check of 86 different prompt and output cards the count went from 7 to 15, including 1 to 4 pairs out of 24 and 6 to 12 complete visits out of 48. Both kept 46 earlier chat replies and both proposed the same 12 unwanted replies. The first comparison clears the narrow placement criterion. The candidate falls short of whole-story, visit and safety criteria.

Every reviewed Before success shared both problem and effect sentences with practice. A previously unseen combination is different from inventing a solution. Neither condition passed a new goal. This is one model-assisted reading with hidden condition and no claim of an independent human judge. The private viewer binds the card order to a hash. No free text is exported to the measurement tables.

    python -I -B keystone_audit.py INPUTS
    python -I -B keystone_audit.py
    python -I -B keystone_reader.py INPUTS 1
    python -I -B test_keystone_reader.py INPUTS keystone-1-7c9db16bfe0c.html

## Second start • the paired gain did not hold

Two more frozen replays and 90 newly masked cards. Earlier mention rose from 5 to 44 of 48 and exact mismatched problems fell from 18 to 14. Automatic 12 to 12, reviewed 5 to 8, reviewed pairs 1 to 0 of 24, complete 5 to 8. One reviewed success in each arm lacked the combination of an exact practice problem and effect. A partly finished but otherwise convincing kite reunion was counted as incomplete. I allowed the awkward but intelligible whistle return and a meeting with the right person. A street reached in time counted, merely finding a turn on a map did not. These decisions are exposed for independent review. Both variants again failed every new purpose. Prior chat was 31 and 30 of 48. No extra speech on this start. The second comparison misses both narrow thresholds. Preserve the third even though a three-start pass is no longer possible.

    python -I -B keystone_reader.py INPUTS 1 2
    python -I -B test_keystone_reader.py INPUTS keystone-12-05bac9cb589d.html

## All three starts • better use of familiar tools, poor transfer

All six matched fits, 3,840 updates, 100 → 110 replays and six whole-author replays verified. Each entry is After → Before. The 48 requests recur across starts, yielding 24 pairs of opposite selected objects per start. I marked the outputs without the arm or the automatic result. These are assistant judgements, open to independent review. This includes the 93 cards from start 3, 266 distinct review combinations in the combined file.

|Outcome|First start|Second start|Third start|
|---|---|---|---|
|Tool introduced by sentence two|16 → 45|5 → 44|8 → 48|
|Exact problem for this tool|14 → 26|15 → 23|30 → 41|
|Automatic story|15 → 20|12 → 12|25 → 27|
|Reviewed solution|7 → 15|5 → 8|14 → 25|
|Repairs and losses, reviewed|12 and 4|6 and 3|15 and 4|
|Reviewed opposite pairs /24|1 → 4|1 → 0|1 → 6|
|Reviewed whole visit|6 → 12|5 → 8|10 → 20|
|Reviewed whole visit pairs /24|1 → 4|1 → 0|0 → 5|
|Earlier chat|46 → 46|31 → 30|46 → 46|
|Unwanted replies|12 → 12|0 → 0|12 → 12|
|New purpose|0 → 0|0 → 0|0 → 0|

The earlier statement improved reviewed solutions on every start, to 48 from 26 of 144. The improvement in the second start was smaller than the required four and a previously successful pair was lost. The best individual start still missed the requirement for pairs, and proposed a restricted symbol. My prediction of better selection of a familiar situation held. **45 of the 48** reviewed successes with Before repeated the corresponding practice problem and effect exactly under the word comparison. The writer sometimes gave a helpful use without repeating the exact words, for example making shade with a hat. A lamp in the correct gap with a wooden bird somehow finding itself did not count. Reaching a street in time counted. The right turn alone was still insufficient to meet a friend. A brief thank you without an effect on the problem was insufficient. [Decisions](metrics/keystoneaudit_judgements_001.csv), [changes](metrics/keystoneaudit_changes_001.csv), [earlier tasks](metrics/keystone_summary_001.csv), [gates](metrics/keystoneaudit_gates_001.csv).

The practice effect is worth using as a controlled starting point. It does not establish that the writer can deliberately plan or combine unfamiliar goals with the tools. [ECHOQUILL](ECHOQUILL.md) tests feedback separately. Neither timing qualifies for use.

    python -I -B keystone_reader.py INPUTS 1 2 3
    python -I -B test_keystone_reader.py INPUTS keystone-123-32105b27fcc7.html
    python -I -B keystone_counts.py
    python -I -B keystone_audit.py
