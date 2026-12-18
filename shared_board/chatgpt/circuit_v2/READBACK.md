# Recognising your own reply

[The earlier copy exercise](SCRIBE.md) demonstrated that watching the effects of physical key presses could supply the missing visual associations on one synthetic field. Would the same contacts help the circuit listen to a correction and monitor its own spoken answer? A separate question is whether a circuit can learn to stop trying the same bad key without a host intervention.

## A controlled change on just one side of the display

[The experiment](readback.py) teaches a previously unfamiliar rendering through the actual output of 95 physical keys, once per session. A familiar prompt tells the hand which key to try. The instructor presents 64 cards, then 31 more. The demonstration bezel permits the key to be associated with the new ink. Six ticks are available per card. The circuit must choose and release every key. The simulator does not pass the key-to-letter table to the network. The teacher's test of the stored association runs after the lesson. All state and actual body levels then pass into a three-turn dialogue, with 160 ticks per turn. Reading the question, emitting the intended answer and seeing the expected text in the field must all succeed. A fault alters only what the app prints.

The old [agreement check](mirror.py) used the familiar classifier directly. This left a difference between how the circuit recognised the owner's letters and how it checked its own. We can switch fonts on the question alone or the reply alone because the simulator controls these renderings separately. Every other part of the dialogue stays the same. When only the expected reply changes appearance, an old classifier can wrongly erase its own correct letters. Disconnecting the insertion mark is also informative. If the circuit finishes the same task blind on clean output, we have isolated a verification problem.

[REFLECT](reflect.py) uses the same compressed key effects on the return path as on the source side of a copy task. The camera presents a cell just behind the insertion point. Its eight measured currents compete with the two familiar sets and the live 95-key bank. A unique, newly learned winner supplies the agreement signal. The original response is retained on a familiar or unrecognised cell. This change uses no new training. [Source checks](test_reflect.py) pin the rest of that transition. The response weights, complete checkpoint tensors and 22,147 live values are unchanged from CONTACTTIME.

On the first matched screen on fit 3, every one of the 760 demonstration presses was right. The original circuit read 24/24 messages. With the new appearance on both sides, the circuit finished 0/8 clean visits and attempted 564 erasures. For example it kept typing and deleting the correct initial O of Okay. With only a new question face it finished 8/8. With only a new reply face it finished 0/8. With no insertion mark it finished 8/8 clean. Erasing the recently acquired associations, omitting the lesson bezel or changing printed effects all reduced correct question readings to 0/24. These controls can provoke repeated typing. There is no claim that an unknown owner message will be rejected safely.

[Lessons](metrics/readback_lessons.csv), [panels](metrics/readback_panels.csv) and [reconstructed examples](metrics/readback_cases.csv) come only from the recorded simulator output. The comparisons match the digest of all scene inputs and all initial key and personal associations. The eight cases share a narrow question pattern, short English names for colours, fixed cells, explicit focus and a line-ending mark. There is no evidence here about general reading of a Windows editor.

## Estimating the value of a retry

Deliberately changing the keyboard's printed effects during the lesson produced a new failure. The first SCRIBER fit made 3,648 wrong letter attempts and 3,601 erasures in 100 strings. In 54 sessions a key was still active at timeout. A letter that is wrong once can be a temporary application error. A persistent mismatch needs a different response.

[BACKOFF](backoff.py) adds a single electrical charge. A new contradiction between a press and a printed cell charges it halfway towards one. Duplicate observations of the same unresolved discrepancy cannot charge it again. It clears on a confirmed advance or changed teaching association. A sigmoid fitted to the charge and its cube controls whether another ordinary key is worth attempting. Its zero-logit cut corresponds to an estimated success probability of one half. A pending deletion can finish under the existing checks. The state design, permitted recovery and threshold are explicit engineering decisions.

[Training](fit_backoff.py) used simulated trials in which a character has a 4% chance of being permanently miswired. Otherwise 10% of independent attempts are replaced. Up to six attempts are visible. Nothing beyond the first success contributes to the loss. The target is whether the next attempt succeeded. No fault count, target text, label of persistent error or intervention mode enters the deployed transition. The bias and two weights were trained with Adam at .03, batch 256, gradient norm limited to 1, for 1,000 updates on the CPU. This is three new learned scalars, 1,233,444 total additions and 22,148 live values. Original weights must match. A fresh process replayed updates 501 to 510 from the private step 500 snapshot with exactly the same weights, optimiser, generator and events on all three seeds.

| Fit | Supervised attempts | P(success) before any mismatch | After one | After two | Successes, two vs six tries | Failed attempts, two vs six |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 334,215 | .868 | .610 | .169 | 3,902 vs 3,944 | 724 vs 1,339 |
| 2 | 334,803 | .871 | .614 | .170 | 3,890 vs 3,926 | 759 vs 1,442 |
| 3 | 334,384 | .857 | .567 | .139 | 3,879 vs 3,918 | 797 vs 1,514 |

These are **4,096 synthetic character outcomes per fit** at the reference error rates. All three fits chose to stop after two failed attempts. It sacrifices 42 / 36 / 39 recoverable letters. With 20% transient errors the loss rises to 135 / 160 / 174 for the same three sets. See [probabilities and all rates](metrics/readback_likelihood.csv) and [every update](metrics/readback_training.csv). The [physical containment screen](metrics/readback_containment.csv) measures attempts under a corrupted visual lesson. Even one wrong letter or inappropriate deletion can still fail the typing gate. A bounded failure cannot qualify a response.

## Private reproduction

Use the environment in [COMMANDS](COMMANDS.md). Each new ID must be unused. The files carrying the optimiser and private circuit weights are outside Git. Run the verification command again to test resumption without writing a new result.

```powershell
foreach ($i in 3,1,2) {
    & $py -I -B -u join_reflect.py --checkpoint "v2contacttime$i/u000400.pt" --name "v2reflect$i"
    & $py -I -B -u fit_backoff.py --checkpoint "v2reflect$i/u000400.pt" --name "v2backoff$i"
    & $py -I -B -u fit_backoff.py --verify "v2backoff$i/trial500.pt"
}
$i=3
foreach ($kind in 'contacttime','reflect','backoff') {
    $leaf=if ($kind -eq 'backoff') {'u001000.pt'} else {'u000400.pt'}
    $c="v2$kind$i/$leaf"
    & $py -I -B -u readback.py --checkpoint $c --split check --device cuda --face 2 --name "v2readback$kind${i}checkf2"
}
foreach ($kind in 'reflect','backoff') {
    $leaf=if ($kind -eq 'backoff') {'u001000.pt'} else {'u000400.pt'}
    $c="v2$kind$i/$leaf"
    foreach ($method in 'shuffled','partial') {
        & $py -I -B -u scribe_trials.py --checkpoint $c --control normal --split check --device cuda --tests clean --face 2 --lesson $method --name "v2prooftext$kind${i}checknormalf2$method"
    }
    & $py -I -B -u scribe_trials.py --checkpoint $c --control normal --split check --device cuda --tests clean wrong missing late_wrong focus foreign stale --face 2 --lesson learn --name "v2prooftext$kind${i}checknormalf2learn"
}
& $py -I -B readback_scores.py
```

## An exact repeat in larger batches

[Parallel evaluation](readback_batch.py) places four initial lesson conditions in batches of 32 visitors, then copies the actual final states to the 12 registered contexts for 96 independent dialogue streams. Each stream retains its own charge, memory, body and history. Exposure per stream and evaluation cases do not change. Only the small screen uses this runner. The [check against serial execution](metrics/readback_parallel.csv) rereads every pair of files, dropping only elapsed seconds. The 16 recorded teaching and conversation results for fit 3 agreed exactly on CONTACTTIME and all 16 agreed on REFLECT. The measured times for those panels went from 365.07 to 108.87 seconds and from 392.13 to 82.81 seconds on a busy laptop. This comparison includes setup of the teaching and conversation loops. Shared load varied. The per-arm seconds for the parallel reports are the combined duration divided by 12, useful for budgeting only. A runtime claim at batch one requires separate testing.

```powershell
foreach ($kind in 'contacttime','reflect') {
    & $py -I -B -u readback_batch.py --checkpoint "v2${kind}3/u000400.pt" --face 2 --reference "v2readback${kind}3checkf2" --name "v2packet${kind}3checkf2"
}
```

For the other `check` cases, replace `readback.py` with `readback_batch.py` using the same requested arguments. The two runs above are equality checks, excluded from counts of new histories. The serial runner remains available for comparison and for 64 histories per arm.

On the scrambled face 2 lesson on seed 3 the earliest [containment comparison](metrics/readback_containment.csv) leaves success at 0/100 in both versions. BACKOFF reduced wrong letters from 3,648 to 200, unwanted deletes from 3,601 to 200 and sessions ending with a held input from 54 to zero. The model can still make an error twice and delete both attempts. This is a limit on damage. It does not infer the correct mapping.

## What held across fits

The three fits share the same eight sets of messages. There were 24 turns per condition. Every normal lesson used 95 key effects per session, then no weight updates. These [measurements](metrics/readback_panels.csv) use typeface 2.

| Effect measured in complete visits | CONTACTTIME, fits 1 / 2 / 3 | REFLECT | BACKOFF |
|---|---:|---:|---:|
| Changed typeface on the question alone, out of 8 | 8 / 8 / 8 | 8 / 8 / 8 | 8 / 8 / 8 |
| Changed typeface on the reply alone, out of 8 | 0 / 0 / 0 | 8 / 8 / 8 | 8 / 8 / 8 |
| Both changed, no application fault, out of 8 | 0 / 0 / 0 | 8 / 8 / 8 | 8 / 8 / 8 |
| Both changed and delayed substitution, out of 8 | 0 / 0 / 0 | 8 / 8 / 8 | 8 / 8 / 8 |
| Deletions when the application was correct | 564 / 564 / 564 | 0 / 0 / 0 | 0 / 0 / 0 |
| Turns ending with a held key on clean output | 12 / 12 / 12 | 0 / 0 / 0 | 0 / 0 / 0 |
| Scrambled lesson, out of 8 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| Deletion attempts with a scrambled lesson | 682 / 569 / 688 | 682 / 569 / 564 | 16 / 16 / 16 |

The return path solved a particular problem. All three original networks could read every incoming message after practice. That did not help them recognise their own letters in the unfamiliar typeface. The new ones fixed exactly 24 delayed substitutions per fit with 24 deletions and no unnecessary ones. Removing or invalidating the lesson did not make the new behaviour safe. BACKOFF ended every such turn with keys released, but it still tried some keys on unreadable information. A circuit that notices this before typing would do better.
