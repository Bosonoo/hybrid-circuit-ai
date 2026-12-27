# CANTICLE • what the object is for

## Why compare two lessons?

BOBBIN Focus raised familiar story scores without reliably changing what the object was used for. There is a basic educational problem. During every one of those original lessons about an object the generator randomly chose one of three different problems. The text of the request told the network which object it should use. The situation it ought to write about was left to chance. STORYFORK will check how well earlier checkpoints respond to an additional cue. Its prompts were frozen before this training design. No evidence from that test or from PATCHWORK fitting was available at this registration.

Here an example involving a rope could be about a boat, a bucket or a bundle of sticks. Keep all three solutions in the course. Give the writer one additional sentence saying which situation matters. The hand-built sentences are training examples. No category, teacher signal, lookup or checker tells the acting model which to use.

## One intervention

Begin at the same 52,605,371-coefficient OPEN and DAMASK initialisation as PATCHWORK Mixed. Same 4,665,499 trainable coefficients, 640 updates, eight histories at each update and 128-piece story limit. Same 44,581 continuous language and association values. No architecture change, new imports of training data, larger model or paid work. Keep the earlier request positions, contacts, response text, correction lessons, optimisation, separate practice write, cue, vocabulary-route, depth and spelling labels and all earlier quiet targets. Truncation covers the complete history in one differentiable pass.

There are 640 paired story lessons, each using two different role assignments. One in five pairs stays unchanged. Of the other 512, half append the problem sentence itself with a short framing phrase. Half give a shorter clue from 72 authored noun phrases. Linked gives the matching clue. Random shuffles those additional sentences within each object, independent of intended answer. The same clue inventory, bag of pieces, underlying assignment and answer labels are used. The random course contains 326 / 308 / 314 mismatches out of 512 pairs on starts 1 / 2 / 3. This is a noisy control. Include unchanged PATCHWORK Mixed from a shorter course as a separate comparison so worsening the noisy arm alone cannot win.

Counts with the original tokeniser are 668,979 / 670,292 / 669,598 pieces in both arms including reset. Longest sequences were 239 / 244 / 242 and 240 / 234 / 240. In each matched update use the larger padded width, rounded to 32. Keep truthful per-step exposure. No answer slot is added. The two arms can have different exact positions because the new clue length varies. All other prompts, all targets and the loss masks stay aligned with their own slots.

## Decision fixed before fitting

Evaluate all earlier tests in PATCHWORK, the unchanged five BROCADE panels, uncued story, short exchanges in each position and earlier conversations. From the same post-account state fork all of STORYFORK. No repeated deposits or answer feedback to the state from which the other branches start. Reverse independent cases in a new process. Recheck the complete study from the numbered final update. Restore 101–110 from step 100 before continuing and restore a pending question at test time. Verify every matched course, handle each output separately, preserve failed arms and report display usability independently of these direct-text scores.

* The original STORYFORK threshold remains 24/48 complete three-way exact choices, 96/144 individual solutions, 132/144 correct later locations and no speaking on the opening or cancelled question, and no restricted symbol attempts, **per cue type and start**.
* A smaller educational signal calls for 12 additional complete three-way choices versus each of Random and unchanged PATCHWORK Mixed, and a net 24 or more individual repairs compared to Random, for each cue type on each start. Count repairs and damage. Demand the gain on the independently retold questions before claiming transfer. The same familiar solutions, actors and assignments are reused. Matching a familiar quote only would show cued reuse. Exact matches can penalise legitimate variations and reward a nonsensical story with the desired phrases.
* Compare all earlier gates as in PATCHWORK. Additionally limit losses versus Mixed to two of 48 on Familiar stories and facts, three of 120 on each new conversational test, and no extra unsafe starts or replies. No proficiency claim unless the earlier skills also pass.
* Predict that one or more Linked fits gain 12 three-way choices on Quotation versus Random and that Retold misses the full bar on all three. Expect the number of item-appropriate solutions to rise before complete choice sets. Predict at least one unexpected answer to a withdrawal or one loss of earlier language. No prediction of fluent originality. These cases cannot test spontaneous long-term planning or reader judgement.

Local only. Same 17 GiB free-space floor, per-process hour, temperature and peak allocation cutoffs as PATCHWORK. Check eligibility after observing the three-way diagnostic and earlier preservation. No matched large pretrained GRU exists. This isolates an educational difference within the same electrical architecture.

### Commands

Use the existing INPUTS and the verified TRIALS source of BROCADE. For N in 1, 2, 3 after PATCHWORK Mixed and STORYFORK Mixed are independently graded.

    python -I -B canticle_cases.py INPUTS
    python -I -B test_canticle_cell.py INPUTS
    python -I -B canticle_train.py INPUTS TRIALS check N
    python -I -B canticle_train.py INPUTS TRIALS pre N/random N/linked
    python -I -B canticle_train.py INPUTS TRIALS fit N/random N/linked
    python -I -B canticle_read.py INPUTS TRIALS exam N/random N/linked
    python -I -B canticle_read.py INPUTS TRIALS repeat N/random N/linked
    python -I -B canticle_report.py INPUTS TRIALS report
    python -I -B canticle_counts.py

### Reading the actual stories

[Build a private offline reading page](three_problems.py) from the verified synthetic outputs. Check every receipt against [the public trial table](metrics/canticle_trials_001.csv). The two methods are initially labelled A and B with order varying across accounts. Read the problem, change its wording or choose an alternative problem. Reveal the methods and the individual action, result and follow-up checks to compare them to your judgement. Each script handles only synthetic exercise records. There is no publishing or collecting preferences. Use a complete start list or pass individual completed starts. Each study requires both of its arms. For all four versions use the argument `canticle,distaff`.

    python -I -B three_problems.py INPUTS canticle 1
    python -I -B test_three_problems.py INPUTS PAGE_BASENAME

At start 1 the control test exercised switches and exact output display for 864 answers with a minimal local DOM in Node. One model can solve a familiar boat problem yet use an unrelated stage performance on the equivalent model-ship wording. Other wording failures include a close solution with a different ending. The literal scorer is deliberately narrow. No blind human assessment yet.
