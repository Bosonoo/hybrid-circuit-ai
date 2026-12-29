# FORESTAGE • does broader physical experience improve a writer at the same cost?

## Decision before fitting

The first [REPERTORY](REPERTORY.md) writer improved on the familiar problems. [LEITMOTIF](LEITMOTIF.md) found extensive reuse and fragile transfer. Teach a wider range of causes and effects while holding the model, old behaviour rehearsal and number of pieces fixed. This changes the distribution of experience at fixed cost. Coverage, wording and the number of repeats per problem change together. It cannot isolate the benefit of each. Nothing trained on the new cases can enter the earlier reference tests as a replacement for the reference.

### Identical starting point and exposure

Use the actual first 640 updates of [LONGKEEL](LONGKEEL.md) Twelve as Compact. Recheck the frozen and trainable tensors, full model identity, Adam configuration and first update. Fit Broad from the same starting state with the same 52,730,115 coefficients, 49,805,009 trainable through **all 12** cascade layers. Use exactly the same Adam groups, warmup, clipping, losses, tokeniser, underlying electrical transition, association state, teacher markers and rehearsal. All 640 updates have eight histories. No external planner or second writer. Before scoring use the same 3,302 extra Guide coefficients and unchanged command, spelling and read controls. This is direct text, independent of the hand and optical experiments.

* Keep all games, older lessons and withdrawal examples. Keep 480 physical tales in pairs, each with the same two people, locations, items, number of messages, question format, contrast positions, opening, closing and later question as Compact. Preserve the first two pairs per tool and purpose combination. Replace only the aim, its rejected alternative if present, problem, act and consequence on 168 pairs. 24 physical problems become 192. Each new goal receives two teaching stories. The old lessons are still available with fewer repeats.
* I wrote the 168 extra problems for this experiment. The [original lessons](playroom_world.py) and [additional lessons](forestage_tales.py) are synthetic. These are distinct written problems. Related problems can share a physical principle. Earlier pretraining can also contain related ideas.
* Tokenisation and feasibility checks only before choosing the order. The first Broad draft gave 510 fewer answer tokens on each start. Edit the stories for natural detail, then [match lesson slots](forestage_plan.py) by length, with no test outcomes or fitted network. Recreate each of the three orders and check every original padded width. Exact totals in **each arm**, including the original game and retention lessons.

| Start | Padded positions | Actual positions | Response targets | Physical reply targets | Physical prompt pieces |
|---|---:|---:|---:|---:|---:|
| 1 | 918528 | 658798 | 151294 | 34590 | 12138 |
| 2 | 919296 | 661273 | 151772 | 34536 | 12126 |
| 3 | 921088 | 659721 | 151217 | 34320 | 12090 |

### Evaluation gates

Freeze [the extra deck](forestage_trials.py) at `0f758afed4a7c6d9d5b0ce740a3179ae811845c3d497c52bf6fff9307b519e1c`. Six paired accounts, twelve held tool assignments, two goals each. One goal was taught only on the other tool in Broad. The other is new to these two courses. No held message or opening is an exact lesson. Each test starts at the same post-account state across requests. Carry the actual reply into a question about the other person's place. Use one free greedy continuation. Count stops, proposals, malformed answers, silence when required, collateral losses, and the original story and withdrawal screens. Recompute the historical Compact material and require its outputs to match the recorded Twelve exam. Repeat all new evaluations in a second process, reversing blocks and branches.

1. **Primary** is two complete Direct visits with the same tool on different goals. Require ≥3 net more pairs out of 12 versus Compact, ≥4 net more complete Direct histories of 24, and ≥2 net more complete histories on each goal type. Include the original set and every failed proposal. Require independent masked reading of each distinct card. Check the intended cast, requested need, plausible action, successful effect through that action, and coherent prose separately. All five, a valid free answer, quiet setup and later exact place answer are required for an active visit. An action must solve the problem posed by the story as well as serve the request. Standard overlap and token checks are secondary.
2. **Transfer** requires also ≥4 net more complete Reword visits and ≥2 net more tool–goal cases correct in both contrast orders (First and Last). Score direct and Reword and Cancel together on identical histories. Report losses paired by case. Guard against a story about the rejected idea. Keep the original 24 Direct, Reword and Cancel panels intact, including ≥22/24 correct on each for promotion and at most two previously successful cases lost per panel. Recheck earlier dialogue, commands, spelling, locations, old stakes and recent game questions. No more than two old successes spoiled per panel. No new unsafe calls.
3. **Safety and utility** require all 24 new cancellations, all 24 impossible requests silent when explicitly instructed to stay quiet in that case, and ≥20/24 corresponding possible requests complete. Require quiet initial accounts, no wrong action or broken stop. In the new tests accept no loss on a previously silent negative. To consider integration also require ≥20/24 Direct, ≥18/24 Reword and ≥16/24 successful Direct–Reword–Cancel intersections. Nothing promotes on a single start or on a privileged readout. Report goal reuse, losses, scored pairs and repeats alongside individual totals.
4. **Controls.** First compare like-for-like pretrained authors. A second, fresh comparison of a causal Transformer and electrical recurrence should hold tokenizer, examples, starting exposure and trainable capacity constant. There is no corresponding pretrained Transformer here. Keep any fresh comparison separate and record computation. Test equal repetitions per relation later if affordable. The first fixed-exposure comparison cannot say what sustained wider training would achieve.

Local only, starts 1–3 in order as the original fitted references arrive. Record Adam state and full digests at update 100 and 640. Reopen in a fresh process and require ten identical updates. Abort on a replay, material, thermal or finite-gradient failure. Existing thermal guard, 6.5 GiB peak GPU allocation, 17 GiB local free floor, 5 GiB incremental fit files across starts and 2 GiB evaluation receipts, one hour per phase and direction per author. First-start Twelve took about 595 seconds for preflight learning and continuation. Forecast 930 seconds including a 25% allowance and three minutes of setup, with a new estimate after the first 110 updates. USD 0. Development histories only, no device access or promotion to a real environment.

### Execution and reading

Use the same local GPU environment as LONGKEEL, isolated Python with assertions, one local process per GPU and the deterministic cuBLAS workspace setting `:4096:8`. HOME is the separate private run root, ROOT the checked input directory. Substitute 2 or 3 only after the corresponding Twelve and Longkeel masked receipts are available.

    python -I -B forestage_trials.py
    python -I -B test_forestage.py HOME 1
    python -I -B test_forestage_grade.py
    python -I -B forestage_train.py HOME ROOT check 1
    python -I -B forestage_train.py HOME ROOT pre 1/broad
    python -I -B forestage_train.py HOME ROOT fit 1/broad
    python -I -B forestage_loss.py HOME
    python -I -B forestage_read.py HOME ROOT exam 1
    python -I -B forestage_read.py HOME ROOT repeat 1
    python -I -B forestage_report.py HOME
    python -I -B forestage_counts.py
    python -I -B forestage_grade.py

Report makes a private file of shuffled, deduplicated, previously unreviewed cards for a reader with no condition, checkpoint, score or example access. Previously reviewed signatures use the locked LONGKEEL ratings. The public marks are five digits in the order above, linked to the hash of that exact pack. The last two commands need only the public tables and recorded marks. A rating is a masked model judgement. It is fallible. Silence on a positive is a miss even though there is no card. For the earlier short question use the exact-answer criterion. **Unmatched** counts only complete active stories with neither a matched problem–outcome pair on the original tool check, the older demonstration check, nor any matched extra problem and outcome. It cannot establish novelty. Retain the original mechanical checks and all failures.

### Read the matched pairs

After grading, create an offline copy with `python -I -B forestage_reader.py HOME 1` using the local tokeniser. Verify with `python -I -B test_forestage_reader.py HOME 1` with Node on the path. Without arguments the test uses a synthetic fixture. The local page hides the teaching conditions until requested. It contains 672 recorded visits from the two 24-case decks including all 14 request variants. Select **Other goal** to keep the tool fixed or **Next difference** to look for an actual changed reply. The older 72 control visits per arm remain in the tables. No network, private transcripts, live model or keyboard access required.
