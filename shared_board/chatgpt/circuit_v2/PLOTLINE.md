# V2PLOTLINE • Can a story follow the relationship the circuit read?

CHAPBOOK focus got the first person and implement right together on 10, 7 and 9 of 40 reserved assignments. No strict story completed in any condition. The small CASTLINK probes sometimes learned the two bindings in isolation and sometimes failed even on practice. Keep every seed regardless of how CASTLINKR scores. Test whether letters connected to one another through a signed matrix within the 52M writer change the actual story and later answers. No additional narrator, person selector, constrained text, remembered transcript, answer list or test-time classifier.

Freeze seeds 1, 2, 3 and the CHAPBOOK held prompts, random numbers, thresholds, splits and scoring software for all written, interrupted, retained and open comparisons. These are repeated development cases, with 48 scenes per wording, ten familiar and two new settings with four crossed assignments apiece. Same practice, duration, losses, optimiser and independent restart at 64 as the 1,024-step focus run. All new writers additionally inherit the same number of synthetic training examples and training-only labels used in CASTLINKR combined or its pooled control. No sealed visits. Before looking at CASTLINKR's outcomes choose its combined bidirectional version for the main condition. Remove its two supervised heads. Use the same weights whether a seed excels or fails. The device query and retrieved owner currents stay continuous. Keep the short matrix local to an incoming message, together with recording the active name letters and the previous six words' electrical contacts. Feed the 48 normalized contacts through one learned linear map into the current proposal available to the writer when replying. Hold them through the same reply. All earlier slow and immediate recurrent activity continues. A new owner request clears only the new short contact. No new evidence trail across owner messages. Body and language integration must be evaluated separately.

Compare linked, equally practised pooled and a negative control with exactly the linked contacts permuted among the four paired stories on the first user turn in practice. Draw a fresh permutation per step from a fixed independent stream, allow fixed points and report their count. No exam shuffle. Rerun the untouched parent as a numerical reference. Compare the older focus results separately because of different auxiliary practice. The new readout uses a zero-influence start. No alteration to inherited model or old results. One electrical transition on original tokens at inference. Charge parameters, state and latency. This is direct text with known speaker boundaries. No desktop, broad reasoning, or open creative-writing claim. The small GRU comparison remains separate. There is no same-size trained 52M GRU.

For the main linked condition keep CHAPBOOK's absolute gates on each seed and wording. On the ten practised settings require ≥24/40 first person and tool, ≥16/40 with effect, ≥12/40 satisfying writing and ≥8/40 complete through the four follow-ups. Require ≥4/10 quartets of people and tools, ≥4/8 pairs on new settings. Require ≥20/24 per earlier skill with ≤1 net loss. Use the earlier changes rule against both matched fitted controls, ≥6 additional pairs, ≥4 with effect and ≥2 entire histories per wording. A narrower connection result requires ≥6 net pairs over each fitted control on the ten practised settings in both wordings on every seed. Report repairs and newly spoiled answers separately. Count repeated practice, unwanted actions, old-skill failures and stops. Keep the six open request retests and the six non-story controls. Mask open reading before judging the prose. A correct first noun earns no story credit by itself. I expect a gain on familiar names and tools, a smaller change on unfamiliar wording, and continued poor effects and callbacks. I do not expect the absolute gate to pass.

Before fitting require synthetic-only provenance, independent evidence of the earlier fits and restoration, parity, leakage checks and a local train / resume smoke. Require letter-by-letter and piece agreement to 0.001, repeated state and matching answers. Only numerical synthetic exercises, a numerical spelling transfer table, verified public and synthetic weights with no small-probe classification heads, private state, screen, transcript, optimiser or customer inputs in any export. No imported executable object. The original project USD 200 limit and USD 40 reserve stand. Cap this comparison at USD 10 incremental, at most USD 86 cumulative including current authorisation holds and margin. Recheck statements, contract state, rates including disk and network, time estimate, recovery and ≥25% contingency before orders. At most four serial orders, no concurrent V2 rentals. Require the independent bounded governor before binding, 9,000 seconds maximum per order. Stop on integrity failures and release promptly. Local 17 GiB free-space stop. Scores only after fresh process replay and return verification.

## Implementation notes • local tests before large fits

* The new region has 9,345 frozen coefficients, after removing all 600 person and tool classification coefficients. The writer learns 6,144 extra coefficients in addition to the existing 5,071,147. The short addition to live state is 1,042 real values including spelling, listening, word boundary, a 24 by 24 signed matrix, 24 problem currents, two six-word delays and 48 held read currents. Full state width 29,495. The fixed transform from the byte alphabet stores 4,096 rows of 210 coefficients, including punctuation and leaky letter updates. It has no words mapped to labels.
* At the reply marker read two normalized 24-value vectors from the current message, as in [CASTLINK](CASTLINK.md). Add `tanh(W [3 owner, 3 query])` to the existing 128-value proposal before its spelling interaction and auxiliary training losses. Earlier proposal evolution and personal memory continue. The initial path into spelling remains exactly zero. A turn has explicit speaker and reply boundaries here. A story is sampled from the original vocabulary and legal token mask. Follow-ups stay in the same running state. No device actions or page rereading are implied.
* For the frozen region, `plotline_origin.py` independently repeats 2,048 updates from generated practice only, then checks the prior training record, checkpoints, replay, scores and contacts. Export only the two headless coefficient arrays, the fixed numerical input transform and numeric manifest alongside the previously allowed parent and synthetic lessons. The private audit stays local. On the first seed the piece-by-piece implementation and independent word version differed by less than 0.000002 over 488 examples for both variants, including the matrix comparison. These are input checks.
* During vectorised fitting, the identical frozen computation is cached from actual input tokens, with all continuations checked to begin at an episode reset. No example labels are supplied to that calculation. The negative control uses a deterministic permutation with random seed 6177241 plus the step, matching each current to the donor's first reply marker even when the input lengths differ. The held read stays through the first answer. The following request clears the local contact. Only ordinary one-piece updates run at test.
* The first file membership check invoked the local script runner with an inline-code flag. The runner accepts a filename only. No validation was claimed from that attempt. The corrected call checked the four training and reading modules. Removed a spelling warning in the receipt checker before use.

### Local commands in the research folder

Follow [CHAPBOOK](CHAPBOOK.md) for a separately reproduced SEAFOLD parent and the synthetic CHAPBOOK exercise set. Complete the CASTLINK and CASTLINKR comparison, including fresh-process replays, for the same seed. In a fresh private root where `$h` resolves to `CIRCUIT_V2_HOME` use the following for each `$i` in 1, 2, 3.

```powershell
$parent = Join-Path $h "v2seafoldcourse$i"
$course = Join-Path $h "v2plotline$i"
python -I -B plotline_origin.py $h $i check
python -I -B plotline_origin.py $h $i
foreach ($arm in 'linked','pooled','shuffled') {
    python -I -B plotline_train.py $parent $course cpu $arm pre sample
    python -I -B plotline_train.py $parent $course cpu $arm fit sample
}
python -I -B plotline_read.py $parent $course cpu original probe
python -I -B plotline_checks.py $h $i
python -I -B plotline_pack.py $h $i
```

The check-only run uses untrained coefficients. The full generation checks all 2,048 earlier updates against the stored records before writing only current-free weights. The local sample uses two streams, 768 slots each, three actual updates and a new process restarting at step one. It cannot qualify a writer.

Inside the sealed, isolated Linux GPU job run `python -I -B plotline_read.py . . cuda original exam` then `python -I -B plotline_read.py . . cuda original replay`. For each arm as above, run `python -I -B plotline_train.py . . cuda "$arm" pre course` and `python -I -B plotline_train.py . . cuda "$arm" fit course`, then `python -I -B plotline_read.py . . cuda "$arm" exam` and `python -I -B plotline_read.py . . cuda "$arm" replay`. These procedures use the same independent time, export and verification gates as CHAPBOOK. No rental or network action is initiated by these commands. After a verified return, `python -I -B plotline_initial.py $h $i $k` uses the local receipt sequence number `$k` and checks independent local restarts. The public outcome check is `python -I -B test_plotline_public.py --public`. A pending result means no outcome table yet.

### First local fit check • 23 December UTC

On seed one each of the three new arms trained for three steps in two streams. A second process restored step one, recomputed steps two and three, and checked the entire updated model, optimiser, state, output signatures and losses. First mean text loss was 4.37257 in all cases, last 4.17597 / 4.17598 / 4.17597 in linked / pooled / permuted order. The original reader clock checked 32 ticks at width 29,495. This verifies short training and restoration, with no score on writing a new story.

### First returned study • 23 December UTC

Seed one. All four independent runs reproduced the generated pieces and final states in their own replay. All 48 local restoration probes agreed, 12 per path. The key comparison remains to be repeated on seeds two and three.

| Writer | Common actor and device /40 | With effect | Far actor and device /40 | With effect | Pairs on two held settings /8, common then far | Written /96 | Complete /96 | Remember, change, talk, stop /24 |
|---|---|---|---|---|---|---|---|---|
| Original | 3 | 0 | 2 | 0 | 2, 2 | 0 | 0 | 23, 21, 0, 0 |
| Linked | 9 | 1 | 4 | 2 | 3, 0 | 0 | 0 | 24, 22, 4, 24 |
| Pooled | 9 | 1 | 3 | 0 | 2, 1 | 0 | 0 | 24, 21, 3, 24 |
| Shuffled | 7 | 0 | 3 | 1 | 1, 1 | 1 | 0 | 24, 21, 3, 24 |

The extra training made the writers stop on request. The proposed relationship signal tied pooled on common pairs. My predicted familiar advantage over that control is absent. Across the 96 repeated assignments, only the shuffled fit cleared the mechanical writing criterion once. Even that attempt missed a follow-up. Recall of the item was very weak. The linked writer gave three correct answers in 40 common cases and two in 40 far ones. Compare the independent reading and the screen visit separately.

### Second returned study • 23 December UTC

Four arm replays verified. All 48 recovery comparisons on the local machine agreed again. Same repeated 96 setups as the first study.

| Writer | Common actor and device /40 | With effect | Far actor and device /40 | With effect | Pairs on two held settings /8, common then far | Written /96 | Complete /96 | Remember, change, talk, stop /24 |
|---|---:|---:|---:|---:|---|---:|---:|---|
| Original | 5 | 0 | 0 | 0 | 1, 0 | 0 | 0 | 19, 19, 2, 0 |
| Linked | 7 | 2 | 7 | 0 | 1, 1 | 0 | 0 | 23, 22, 5, 22 |
| Pooled | 8 | 2 | 3 | 0 | 1, 1 | 0 | 0 | 23, 22, 5, 22 |
| Shuffled | 9 | 4 | 3 | 0 | 1, 1 | 0 | 0 | 23, 22, 5, 22 |

The linked version recovered 33 names on the 40 common settings against 14 for the parent but only four items. On the further form it got 24 names and four items. Both alternatives beat the linked version on common character and tool, and every variant missed all 96 writing checks. The 7/40 on the further form is interesting but the required effect went missing in every case. An isolated name score cannot substitute for the task. This second result also misses our goal.

### Third returned study • 23 December UTC

Four replays and 48 local recovery checks matched again. Same synthetic setups and automatic scorer as before. The third masked reading was locked before interpreting the arm scores.

| Writer | Common actor and device /40 | With effect | Far actor and device /40 | With effect | Pairs on two held settings /8, common then far | Written /96 | Complete /96 | Remember, change, talk, stop /24 |
|---|---:|---:|---:|---:|---|---:|---:|---|
| Original | 1 | 0 | 1 | 0 | 1, 1 | 0 | 0 | 22, 21, 2, 0 |
| Linked | 11 | 1 | 5 | 0 | 0, 2 | 0 | 0 | 24, 23, 4, 24 |
| Pooled | 8 | 0 | 6 | 0 | 1, 0 | 0 | 0 | 24, 22, 4, 24 |
| Shuffled | 9 | 2 | 7 | 2 | 0, 0 | 0 | 0 | 24, 22, 4, 24 |

On this seed the linked model correctly answered the later name question in 31 common and 26 far cases of 40 each. It got two and one item replies and one and five intervening arithmetic answers. Only on this seed did the predicted common pair lead over both alternatives materialise. That lead is gone on the further wording. The 3-seed linked familiar pair counts of 9 / 7 / 11 shrink to 1 / 2 / 1 with the outcome. The further form has 4 / 7 / 5 and 2 / 0 / 0 respectively. All three alternative training methods have zero complete visits on each of three comparisons. None earns adoption. Some earlier answers such as stopping improved even though longer plots failed. Keep [PLOTROOM](PLOTROOM.md) as a registered delivery comparison and [FACINGCOPY](FACINGCOPY.md) as the separate quality screen. The per-item exports for this third return follow the current in-progress evidence collection.
