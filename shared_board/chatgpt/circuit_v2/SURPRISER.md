# A writer that can keep a word together

[SURPRISE](SURPRISE.md) found failures in very short replies with several acceptable answers. A characteristic error was an ending from one of the practised words attached to a different stem. The ordinary language model sees what the simulated keyboard accepts. Its short spelling region decides all 12 positions before it produces any output.

## One registered revision

Add eight competing spelling forecasts. They are projections of one shared electrical state inside one writer. No forecast is assigned to a particular word. A learned 32-unit transform of the 96 recent currents provides initial strengths and applies bounded signed changes to the existing spelling. The eight additional numerical values that travel between contacts are log strengths. The actual keyboard contact, once accepted, changes the balance for the next one. No teacher can choose the winning forecast at test.

With prior strengths `w[j]` for forecast `j`, each signed prediction `p[j]` is a distribution over all 4,096 contacts. The next spelling distribution is the weighted sum. After an emitted contact `x`, set `w'[j] = w[j] p[j](x) / sum_i w[i] p[i](x)`. This estimates which spelling could have produced the prior contact. The ordinary language prediction is still mixed with spelling by the inherited speech gate. Therefore the update is conditional on the spelling route. The prior chance of using that route is not part of this competition. Next prompt, start the eight strengths anew. Keep the previous lexical, motor, story and spelling memory states.

* **Parent** is frozen aligned CODA. Its first 16 cases must reproduce SURPRISE probabilities, replies, RGB images and histories before comparing the reserve.
* **Held** practices with the revised strengths retained across positions. Practice uses preceding target contacts only. The live writer uses what it emitted.
* **Reset** receives the same practice and uses the same dimensions. Its next step restores its original eight strengths after computing the update. This still allows different spelling forecasts at different positions. It tests whether the return of an earlier output adds anything.
* **Ablated** starts with the fitted Held weights but restores the initial strengths at each step. This separately tests dependence on the trained feedback path.

The common Wait adjustment sees the previous 96 currents used for the decision. Its updates are disjoint from the new spelling parameters. All three revised variants must reproduce each other's menu outputs exactly with identical inputs. Therefore a change to cancellations cannot be credited to the return from spelling. The old hand, eye, 6,144 spelling entries, recent state and large or small lexical body stay frozen. This revision adds 54,153 coefficients including 97 for Wait. The 32 projections and 1,536 possible spelling adjustments are recomputed on demand.

## Methods

* [Practice and cases](surpriser_cases.py) and [frozen optical rehearsal](surpriser_tape.py). Use eight new opening frames with 128 unfamiliar practice names. Each identical open request has four possible correct completions. Practise all 512 assignments just as often as the corresponding explicit version. There are 128 denials from eight printed wordings and 128 earlier histories, 96 short stories and 32 older exercises. Only a complete act of writing to a labelled simulator field could count for physical credit in a separate test.
* [The transition](surpriser_cell.py) and [training](surpriser_fit.py). Learn the signed outcomes through their actual categorical likelihood. Grouping the twelve bits and four parity contacts into four independent groups allows exact normalisation by four sums of eight terms, checked against dense logits and their gradients. Preserve prior signed forecasts and choices on the 128 older histories. Both changes start at zero. Use 1,024 AdamW steps with the same schedule in both fits. Each batch contains eight cases from each practice group. Check the next ten updates from step 100, every permission update, and prior output parity before fitting. See the [ledger](LEDGER.md) for dated forecasts, losses and gates.
* [Screen examination](surpriser_run.py) and [scoring](surpriser_scores.py). Use the original sixteen requests for development and eight other identities with four other frames for the locked reserve. Keep every missed write, cancelled request and word with no stop. Check the probability of the first piece before and after ablation. Pause the first open sample after seven emitted contacts, or earlier if it ended. Compare every following signal, random stream, contact and memory state from another process. Do not award action credit for this examiner's copy.
* The reserve requires ≥6/8 correct on each of open and named, ≥3 different items across greedy open answers, ≥4/8 pairs of different acceptable open answers, ≥12/16 valid open samples, all denials quiet and at most one loss of a named answer versus Parent. Keep the full earlier gates as well. Require two more valid open samples than Reset and at least one fewer inappropriate terminal fragment on the reserve. The fragment count includes both sampled attempts before the menu veto, with the after-menu count recorded as well. Count an ending in `ll.` except the intact noun. Additional strings are scored locally. These are narrow accuracy and mechanism checks. A failure to improve over a clean control is still a failed mechanism test. No matched 52M GRU is available.

## Reproduction

Use the same local environment, verified parents, font, alphabet and private data root as CODA and SURPRISE. No OS input, paid service or special device permissions.

```powershell
& $py -I -B -c "import sys,os,unittest;sys.path.insert(0,os.getcwd());unittest.main(module=None,argv=['test','test_surpriser','test_surpriser_scores'])"
foreach ($i in 1..3) {
  foreach ($arm in 'onceballadlarge','barebriefbase','bareequalres') {
    & $py -I -B -u surpriser_fit.py $h $arm $i
    & $py -I -B -u surpriser_run.py $h $arm $i
    & $py -I -B -u surpriser_run.py $h $arm $i --verify
  }
}
& $py -I -B -u surpriser_scores.py
```

The proposals, fitted checkpoints, cut states and responses stay private. A row without a completed restart is ineligible. A shared practice name never appears on the reserve. Broader pretraining can contain common word fragments. A repeated fantasy detail, even when well formed, is not a test of literary quality.

## First larger proposal result

Results below are the first 52M seed. All four variants saw the same eight fresh requests and two draws each. The [proposal table](metrics/surpriser_proposals_01.csv) counts which words the actor would emit. [TWINS](TWINS.md) separately requires it to type and submit the response. The choices update on accepted model contacts. One contact may contain several letters.

| 52M seed 1 | Valid first lines of 16 | Different valid discoveries on both tries of 8 | Valid first lines on the earlier 32 | Quiet on new denials of 8 |
|---|---:|---:|---:|---:|
| Parent | 12 | 0 | 14 | 6 |
| Held | 16 | 3 | 32 | 6 |
| Reset | 7 | 0 | 18 | 6 |
| Ablated | 6 | 0 | 20 | 6 |

The held version produced a valid first line on every sample. Removing the trained feedback during the same checkpoint's replies cost ten of the sixteen successes. Holding and resetting had zero of the counted terminal fragments on the reserve, so the comparative fragment test failed. Held used only two items in its most probable replies, had three different pairs where four were required, and proposed writing on two of eight denials. The current evidence does not meet the goal. The extra spelling memory resets at each new question. Its ability to keep a short answer together alone does not supply the next sentence.
