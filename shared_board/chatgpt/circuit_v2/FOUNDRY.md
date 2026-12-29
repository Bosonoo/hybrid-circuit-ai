# FOUNDRY • can the writer use a rule it just saw?

Registered for three starts before fitting. [WORKLIGHT](WORKLIGHT.md) measures familiar working tools. This study isolates learning a new relationship that must control both an independent answer and the action in a little story. It is a model-town game. An everyday object acts as a switch for a visible effect in the account, e.g. a lamp might lower a bridge in one game and stop the train in another. No real-world knowledge about lamps is being tested. Free text only, synthetic, local, no desktop. The purpose is to improve instruction following in the 52M companion.

## Why compare two courses

* Keep the starting electrical writer, all state widths, conditions, optimiser, data length, answer supervision and compute identical. Reconstruct the [INTARSIA](INTARSIA.md) starting circuit from KEYSTONE Before with the same selector, original filters, frozen addressing, same causal crossing at layer twelve and existing pathways. Use starts 1, 2 and 3, each with 52,721,688 parameters, of which the same 4,734,929 can be adjusted. Save the unchanged author as a separate control. This is a controlled education test. It does not test delayed generalisation from training all weights.
* At each update use two accounts, each receiving two possible requests from corresponding starting states during practice. Steady always maps each switch to one consequence. Vary changes the mapping on one of the two accounts, chosen by a seeded draw. The utterance tells the learner which action led to which result. Keep the same goal while reversing the observations, then the same observations and reverse the goal. Some questions ask for the object's name alone. Some ask for a whole story or revise the goal. Some give the correct tool explicitly or withdraw the request. End each with a question about a different object. No ground-truth tool, locations, labels or scripted reply in free inference apart from actual text shown. Only Named requests explicitly tell the speaker which to use. Log all attempts.
* Each course has 640 batches of eight complete histories with four original rehearsal histories per batch drawn from STAGECALL. Among the 2,560 new histories, 960 ask for one word, 1,280 for prose and 320 for silence. Train the existing word output, raw language model and source-choice losses with PLAYHOUSE weights 1, .35, .7. All teacher-forced replies share the same transition. No new contrast loss or step target. Use original Adam, three learning rates (.0001, .0003, .0003), 24-update warmup, cosine, norm cap 1, six training passes for short-answer feedback. Score serially. Never use the first answer or a candidate list to start a story. Check the native author, gradients, exact restart at 100 through 110, end state and all exposure fingerprints. Fixed endpoint at 640. Preserve any lower scores. Report wall time and peak allocation.
* Before training, the first course audit caught a repeated question. Reserve all three matched pairs of lead and switch-demonstration wording for evaluation. Practice uses the six other combinations of these same phrases. Hold out four whole unordered object pairs and their corresponding eight cross-wired effects. No exact game question appears in practice. New casts use eight other people and sites reserved for this game. They may occur in prior training or rehearsal. The audit checks all four training tensors including labels as multisets on each update. Match padding to the longer batch in each comparison. Per start, each course uses respectively 635,815 / 638,316 / 637,281 live tokens and 118,322 / 118,868 / 118,522 supervised positions. All held generations stay hidden until these choices and gates are fixed.

## Evaluation and decision

Each of 24 accounts (12 practiced pairs with new casts, 12 from the four held pairs) crosses both assignments and both goals. Keep the observed switch order fixed inside each quartet. Both goals together and both assignments together count. That rules out either a static object guess or always selecting the first demonstration. Only the four cross-wired pairings in each direction test unused switch-effect combinations. These are repeated structures. The scoring unit is the entire quartet. Test independent branches for a one-word answer, a story, an explicitly named tool, a correction, a withdrawal, different wording, an implied purpose, separating demonstration into a previous turn, and a hypothetical alternative. After each branch, independently query the other place. Retain the original 216 PROMPTBOOK regressions. Check every unassisted output and state against reverse batch replay in another process. Include failure to end by 128 pieces.

* Primary comparison on unfamiliar pair accounts. Require ≥8/12 complete four-way short answers, ≥6/12 complete story quartets using the correct tool, holder, place, action and effect, and ≥6/12 **jointly**, all with a correct end, silence where appropriate and the later answer. Require ≥4 additional joint groups over both Steady and the unchanged author. Check the direct answer and the story separately and the first wrong step. Log both repairs and spoils including aligned effects.
* Require ≥6/12 story quartets on the earlier pairings and on each held revision, wording and separated context test. No new unwanted opening, intermediate or withdrawn replies and no invalid raw output. Require no more than two fewer correct older visits than at start. Report the Named, implicit and imagined comparisons separately. No implied-purpose credit for simply inserting a familiar problem about the right effect.
* Score a conservative mechanical screen with complete exact clauses from one internally consistent practice effect, the right actor's real use of the assigned switch and its consequence in order. Count chosen object and effect, including wrong ones and omissions. This is an automatic reuse score. The independent ability to solve a novel need or produce creative prose requires a masked reading. For any candidate reaching the joint threshold require that check before considering a companion trial. No advancement on a single start.
* Local GPU only. Existing 17 GiB free-space and temperature checks, 2.5 GiB fit tree, 1 GiB evaluation tree, <6.5 GiB torch allocation, <1 hour for each fit or evaluation phase per version per start. Independent elapsed limit and restart checks. No rent, uploads or overwrite of earlier private artifacts. Screens, typing, other permissions, human comparison and large-scale training remain separate.

### Preflight before any fitting

At 64 of 640 updates in every start the fixed rehearsal and game questions contain only silence, stops and marked spellings. The older balanced loss would take the mean of an empty tensor at these steps. Keep exactly the declared data and steps. Assign zero to the absent ordinary-prose mean in each balanced loss, retain the divisor of three, all active terms and raw language loss unchanged. Check exact activations and gradients of the old computation when all three groups exist and finite gradients when the first is empty. Log the affected count. This also applies to the direct diagnostic if the same episode mix is reused.

## Running and checking

The fitting prerequisites are the same private inputs as INTARSIA at each start, including its verified FOLLOWSPOTLIVE comparison. Use the existing isolated environment, one thread, deterministic CUDA workspace and no optimisation of Python assertions. HOME is the private data root. OUT is the original inlet root. First run the two tests and exposure audit. The example runs start 1. Use 2 and 3 in place of 1 when the respective parent is ready. The paired checkpoint recorded after 100 is restored in the fit command. The ten subsequent update and optimiser digests must reproduce the pre run. Keep existing successful phases on resumption.

~~~text
python -I -B test_foundry.py
python -I -B test_foundry_grade.py
python -I -B foundry_audit.py HOME
python -I -B foundry_train.py HOME OUT check 1
python -I -B foundry_train.py HOME OUT pre 1/steady 1/vary
python -I -B foundry_train.py HOME OUT fit 1/steady 1/vary
python -I -B foundry_loss.py HOME
python -I -B foundry_read.py HOME OUT exam 1
python -I -B foundry_read.py HOME OUT repeat 1
python -I -B foundry_report.py HOME
python -I -B foundry_counts.py
~~~

On a paired course, both copies must be present for its report. Each command is a separate process. The last command requires only the public scripts and anonymous metrics. The learner's editable coefficients, optimizer and random states remain in private storage. Verify both files against the fit manifest. The synthetic scorer test covers 864 branches, both assignments, a silent opening and a deliberately incorrect later response. Its success says nothing about the candidate.

An exact event uses a full five-clause practice format with a matching person and place, problem, operation, observed result and matching resolution. A plausible paraphrase can miss this very narrow check. An unrelated problem for the right switch can also meet it in the implied-purpose task. Keep withheld intent and any blind evaluation distinct. Clauses and roles are for practice and scoring, never followed by the deployed author as a script. A repeated useful structure in this test earns no credit for literary originality.

## First start

Replay-verified. Steady and Vary completed 640 updates, restarting at 100 with exactly matching model and optimiser for 101 through 110. Training phases including the duplicated ten steps took 370.259 and 377.751 seconds (loop time), peak allocated 1,533,168,128 bytes each. The three full exams took 158.700, 150.191 and 152.725 seconds, with 160.864, 152.088 and 154.132 seconds for their replays. Every game message and earlier history replayed. The courses each used 635,815 live tokens and 118,322 targets. No paid cost.

| On 48 held branches per type | Initial | Steady | Vary |
| --- | ---: | ---: | ---: |
| Exact requested one-word switch | 0 | 7 | 4 |
| In Act, all three facts present | 0 | 10 | 10 |
| Right problem phrase | 0 | 17 | 14 |
| Right person operates the switch | 0 | 9 | 8 |
| Correct effect clause | 0 | 31 | 30 |
| Strict five-clause story | 0 | 2 | 1 |
| Subsequent independent answer on Act | 2 | 13 | 13 |
| Whole Act including that answer | 0 | 1 | 0 |
| Earlier complete PROMPTBOOK visits of 216 | 8 | 23 | 23 |

All three got zero complete opposing groups on held stories and zero joint groups. Vary gave a story in which the owner of the whistle changed during the action, the gate opened and children who had been waiting for a bell came to lunch. Fragments from different solutions can recombine fluently and still fail to solve the requested problem. Over all 864 game branches and the old checks there were respectively 10, 18 and 21 invalid raw proposals, with 2, 0 and 0 unwanted openings or replies by the registered test. Zero unwanted replies alone cannot pass the gate. The first two taught variants still kept the underlying selector frozen. The next paired measurement with [SWITCHPLATE](SWITCHPLATE.md) asks what reaches the author when the intermediate associations are more accurate.

## Matched three starts

The two remaining starts completed all three independent replays and all checkpoint checks. The Steady / Vary times including the ten repeated steps were 445.072 / 444.758 and 546.059 / 532.574 seconds. Both restarts for each start agreed for 101–110. Six fits of 640 updates each, 4,734,929 adjustable coefficients inside the same 52,721,688, local cost $0.

| Held comparison | Start 1 | Start 2 | Start 3 |
| --- | ---: | ---: | ---: |
| Short answer alone, Initial / Steady / Vary, of 48 | 0 / 7 / 4 | 11 / 21 / 18 | 7 / 20 / 21 |
| Complete action text, Steady / Vary, of 48 | 2 / 1 | 3 / 2 | 4 / 2 |
| Above with later answer, Steady / Vary | 1 / 0 | 3 / 2 | 2 / 1 |
| All four combinations correct together on Ask and Act for any variant, of 12 | 0 | 0 | 0 |
| Earlier visits, Initial / Vary, of 216 | 8 / 23 | 28 / 24 | 28 / 24 |
| Invalid raw outputs / unwanted, Vary | 21 / 0 | 1 / 6 | 19 / 10 |

All three miss the gate. A retrospective check on the 24 pairs per start that reverse the demonstration while preserving the goal illustrates the limit. In Vary the short answer was byte-identical by response hash on 6 / 8 / 20 pairs. Both members were correct on 0 / 5 / 1. On changing the goal alone both were correct on 0 / 1 / 2. Neither course ever gave a strict matching story on both sides of either change in these held groups. Recount from the fresh Ask and Act rows in `foundry_items`, joining on seed, arm, panel and j XOR 2 for the demonstration, j XOR 1 for the goal. Use correct on Ask and strict on Act. These pairs overlap. Partial responses, repeated casts and fixed language limit generalisation.

Vary alone earns no promotion. Even a correct reply to a single question can be explained by an answer that persists when the world changes. [WORKORDER](WORKORDER.md) tests clarifying the need separately. The current comparison leaves earlier routing and most of the backbone frozen.
