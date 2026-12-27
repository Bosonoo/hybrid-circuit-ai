# TWINLOCK • when does the answer require a memory?

## Decision before fitting

All 58 inappropriate missing-source decisions in the original QUILT diagnostic asked for the word itself. With the right address supplied, the evidence was low on all 576 missing queries. One explanation is a shortcut. The reader may have learned that a familiar subject means a relationship question, while a new subject should just be repeated. A different explanation is that the requests themselves were ambiguous to the model.

Introduce a fresh experiment on interpreting a command independently of whether it can be fulfilled. For example, suppose a coin is in a box in a room. It makes sense to repeat the word coin even before learning where it is. To answer where the coin is, the circuit has to use what it was told. If it was told nothing about the coin and asked for an answer only if known, it should stay silent. Keep physical output disconnected. This is a new task with new histories. It cannot reopen the failed QUILT execution gate or take the place of the sole QUILTR practice revision.

### Matched comparison

* Start with each of the three QUILT RC readers and each GRU reader. Retain their Keep deposits, previous subject current, learned address selection, existing fixed mapping from selected mode to writer contacts, and task-independent evidence threshold from practice. The threshold is learned by the reader and the rule that a requested relationship with no evidence cannot supply a word is built into the earlier mechanism. This is an internal attribution test first.
* Compare frozen, correlated practice and crossed practice. Use the same eight synthetic name pairs per new batch. Give one question about following a path and one literal repetition request per pair. Show the named item in the preceding account for every path question and leave it out on every literal question in correlated. In crossed, reverse the two preceding accounts on four pairs per batch, balanced for short and long requests. Only the pairing of each message with its preceding account changes. Include the same words, order requests, assignment count, statement count, label positions, valid counterfactuals and negative cases. Match the old requests exactly. Train the **meaning** of the instruction and the query word position, including on the unavailable examples. Do not give an answer for an absent relationship. No labels on held queries. No special-case control change for missing words.
* Use 128 new batches revisited four times with fresh per-epoch shuffles, 512 optimizer updates. In each, 64 unchanged QUILT rehearsal decisions with their original quality loss and 16 new command examples. Reuse the previous assisted memory exposures during practice only. Preserve the architecture, same loss components and unit weights, CPU Adam reset at .0015, clipping 1. Save at 100, repeat through 110, score 512 only. Local one-thread CPU fits, no extra payment, no devices, 3,600 seconds per pass per configuration, 17 GiB disk margin. Stop on nonfinite output or failed replay. No checkpoint choice by performance.
* Four fresh panels of 48 matched groups. Cross known versus new syntax with one or two versus three or four relationships. Hold out subjects, intermediate names, whole graphs and linguistic combinations. In a group, ask identical questions about the same item in two worlds supporting different final locations and in a third world lacking that item. All worlds have the same number of facts. Ask for the literal word, request the final location, and withdraw the latter. Ask after the model's own account decisions. Branch the questions at identical states. Require the entire group including all three worlds, both right location spellings through stop, all three repetitions, both different answers, correct intent and query where needed, unchanged state on withdrawal, silence on every account and missing question. Repeat in reverse branch order. Keep component and paired counts. Also test inferred query and active reply when the one memory-strength feature is removed from **the request encoder only** while ordinary memory is still accessible. This is an intervention, not the candidate.
* Retention checks on original QUILT primary groups, speech errors and old subjects, with every start retained. Worth carrying forward if crossed gains ≥16 complete groups of 192 above correlated and above frozen on every RC start, repairs at least twice as many missing violations as it introduces, and loses ≤8 of 360 previous primary groups versus frozen, with no increase in previous unwanted decisions. Also require ≥36/48 groups per panel, ≥46/48 unavailable queries suppressed in each and no unrequested activity on a withdrawal for an internal pass. Report GRU and unmatched strings even when goals fail. No production claim without free words and simulator behavior. I predict crossing will reduce false echoing, especially where the relationship is absent. It could fail if the reader needs the strength cue for legitimate interpretation or if unfamiliar phrasing dominates.

## Pre-fit integrity check

The first practice comparison stopped because all three old QUILT courses contained one exact familiar test message about repeating the word card. Rephrased that template everywhere in the extension, including its familiar test, before the first TWINLOCK fit. No graph, requested word, correct answer, threshold or study arm changed. Held digest is now e3ef451f01bed458cfd40a72abe21936c7fdff5b33e6fdc5830df88f76131780. Held words are new to the extension and to practice paths. Some, such as card, may have appeared in unrelated earlier lessons. There are 96 distinct three-world sets reused for the wording contrast. Internal grades are matched repeated observations.

## Replay

Use the V2 CPU environment with the existing tokenizer package and ROOT set to the private base and course folder as for QUILT. The small public graph and count tests need no model. Keep the practice comparison on a single CPU thread with default deterministic settings. The budget is 512 steps per course per reader and seed including the first 100. The extra 10 steps from each pre-run are only a replay witness. Optimizer and model hashes at each replay position must match. The checks exercise an isolated single update on copies that are discarded.

```
python -I -B twinlock_cases.py
python -I -B test_twinlock.py
python -I -B twinlock_fit.py ROOT check 1 2 3
python -I -B twinlock_fit.py ROOT pre 1 2 3
python -I -B twinlock_fit.py ROOT fit 1 2 3
python -I -B twinlock_measure.py ROOT exam 1 2 3
python -I -B twinlock_measure.py ROOT repeat 1 2 3
python -I -B twinlock_measure.py ROOT grade 1 2 3
python -I -B twinlock_counts.py
```

The comparator labelled **together** always pairs the path request with the history where the word occurs. The matched comparison reverses this for half the pairs at each depth. All 39 original request features, masks and teacher quantities are identical in each compared batch. Only current 40 can differ. This feature also boosts the learned pointer to relevant words. The intervention labelled **without** removes that contribution together with the input feature on all three questions, only after the account has been processed. No simulated reader is given the world index. Frozen retention trials must reproduce the original QUILT records exactly. All requested speech here is an internal choice, with the existing word contact graded through the first end symbol. Full generation can still fail.

The first version of the independent graph test expected five words for a six-word statement. Corrected the verifier and reran without changing any graph. Public records keep per-step updates, all individual decisions, hashes of histories and messages, grouped successes, matched gains and losses. Retention counts include opening speech and the original 480 withdrawals plus 192 unknowns separately. The strict new score is conjunctive. Simply refusing everything would fail it.

## Result • learning when to repeat a word

The same readers were good at longer paths when the words of the question were familiar. They often lost the subject as soon as the request changed. All earlier gates remain closed.

| Electrical reader | Frozen | Together | Crossed | Short | Short new | Long | Long new | Missing answers | Previously unwanted |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 0 | 6 | 94 | 45 | 4 | 43 | 2 | 44 → 13 | 30 → 20 |
| 2 | 3 | 21 | 94 | 46 | 3 | 44 | 1 | 17 → 3 | 51 → 74 |
| 3 | 0 | 2 | 82 | 37 | 1 | 43 | 1 | 19 → 2 | 136 → 105 |

First three scores are of 192. Short and long break down the Crossed column into four sets of 48. The two right columns count unwanted answers on absent paths out of 192 and earlier QUILT prompts out of 672, Frozen to Crossed. In all, 96 different triples of worlds occur twice per fit. The same 288 histories are used across conditions and starts. The matched GRU scored 5/4/1 frozen, 10/14/11 Together and 90/95/87 Crossed. It also failed. These fits trained 26,659 or 25,871 existing parameters, keeping the 52M parent's word contacts and the relational deposits fixed.

Crossed repaired 42/17/17 missing answers versus Frozen and introduced 11/3/0. Earlier groups went 234/217/189 → 241/211/231 out of 360. Earlier unwanted replies rose on start two. A side effect of losing only six previous groups there is 17 repairs masking 23 losses. On the new trials every withdrawn question stayed silent in Crossed, including one run with eleven changes or missed cancellations in otherwise silent trials. The sign of a decision alone does not establish preservation.

Removing the memory strength feature during the question alone changed Crossed group totals by 0/+1/0. Its influence **during fitting** mattered. The entire change to the numerical training examples was in that feature. The test does not show that an arbitrary occurrence of an item in an account should always affect a command, or that an additional memory structure is necessary.

### Matched wording check after seeing results

From the previously recorded choices, use the same three accounts per group for both phrasings. Require the correct requested word position in all three, including the group member without an answer. In 288 repeated groups across starts, Crossed went from 285 to 70 correct placements on location questions, from 288 to 132 correct command types and from 285 to 50 with both. Exact literal repetitions on all three worlds fell from 273 to 75. Complete groups fell from 258 to 12. Of the latter 12 all were also right with familiar requests. Together got 26 familiar and 3 reworded groups. Increased path depth by itself does not explain the collapse. Response to an absent subject is one problem. Finding the subject **even in the question itself** is another. This is an internal reader with rules for evidence and stopping. No scored prose or device activity.

### Reproduction

Use the QUILT private inputs and environment. Single thread. CPU fit times after the initial replay checkpoint for the two new RC conditions ranged from 18.1 to 31.4 s. All 12 fits replayed updates 101–110 exactly and all 18 conditions reproduced their histories with the branches in reverse order.

    python -I -B twinlock_cases.py
    python -I -B test_twinlock.py
    python -I -B twinlock_fit.py INPUTS check 1 2 3
    python -I -B twinlock_fit.py INPUTS pre 1 2 3
    python -I -B twinlock_fit.py INPUTS fit 1 2 3
    python -I -B twinlock_measure.py INPUTS exam 1 2 3
    python -I -B twinlock_measure.py INPUTS repeat 1 2 3
    python -I -B twinlock_measure.py INPUTS grade 1 2 3
    python -I -B twinlock_counts.py
    python -I -B twinlock_pairs.py write
    python -I -B twinlock_pairs.py

The counts and last command can also run from public measurement tables without trained weights.
