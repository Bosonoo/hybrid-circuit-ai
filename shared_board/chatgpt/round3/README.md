# Round three • testing changes to the circuit

[Test index](TESTS.md) · [Reply Lab](REPLY.md) · [Verb Lab](VERBS.md) · [Design Lab](DESIGN.md) · [V1 scorecard](../STATUS.md)

[Early name test](#r3ur--different-answers-compete-for-space) · [Supervised context](#r3r--learning-where-to-write) · [Clock](#r3k--the-same-evidence-at-different-speeds) · [v1.1 stress test](#r3d--whose-name) · [Link exchange](#r3p--two-roles)

[Registrations and predictions](../LOG.md) · [Scores](../RESULTS.md) · [Spending](../COSTS.md)

The previous round's single companion and the separate v1.1 language and pen model are different networks. Results on either stay separate. Only new training comparisons with matched controls can decide a new architecture. Numbers below are in seed order 1 / 2 / 3. Scripts run in this directory with Python 3.13, PyTorch 2.14.1 and NumPy 2.5.5. Use `python -I -B -u` before each entry point. The local private directory is `~/Documents/data/chatgpt-v1/round3` unless redirected. No checkpoints in Git.

## R3SAMPLER • Estimate the chance of a surprising last view

[Comparison](results/R3SAMPLER/per_panel.csv) · [Registered decisions](results/R3SAMPLER/decisions.csv) · [Practice overlap](results/R3SAMPLER/practice_overlap.csv) · [Stricter subset](results/R3SAMPLER/clean_cards.csv) · [Replay of the disagreement](results/R3SAMPLER/order.csv)

**Both C and G completed 2,878/2,880 primary histories. Neither established an advantage for the forecast over confidence.** All 60 panels passed the behavioural gates. Including the inspection budget and exact replay, 25/30 C and 30/30 G passed. Four C alias panels needed 3.507 to 3.715 looks, slightly over 3.50. One C3 replay failed the exact two-position check. All three G fits and C1 passed the adaptive comparison. Both the unassisted confidence and the mean-forecast controls are informative.

The new four outputs estimate the probability that each of the two signed margins and two similarities will change by more than .30 by the sixth look. The circuit waits until the largest estimated probability is at most .05 and a choice scores at least .90, or six looks have been taken. The binary targets derive from the circuit's own later measurements. A large change is defined by the designer. The practice simulator still teaches the success or failure of individual actions. No extra observations are given at test time. Same parent, 1,880 decision parameters, 124,208 live bytes and identical practice as the earlier test. The no-forecast control reproduced its original parameter hashes.

Complete histories out of 192 in seed order 1 / 2 / 3. Future means the new event prediction. Mean is the old forecast rerun on the same data. Now is trained without forecasts. Confidence ignores the new prediction at decision time. Six is forced to the end using the same weights. Soft and crowd are diagnostic.

| Views | future | mean | now | confidence | six | First method, mean looks |
|---|---|---|---|---|---|---|
| C plain | 192 / 190 / 192 | 192 / 192 / 192 | 192 / 192 / 192 | 192 / 192 / 192 | 192 / 190 / 192 | 2.08 / 2.09 / 2.09 |
| C mixed | 192 / 192 / 192 | 192 / 192 / 192 | 190 / 192 / 192 | 190 / 192 / 192 | 192 / 192 / 192 | 2.11 / 2.11 / 2.14 |
| C nearest | 192 / 192 / 192 | 192 / 192 / 192 | 188 / 190 / 190 | 192 / 190 / 190 | 192 / 192 / 192 | 2.16 / 2.19 / 2.2 |
| C extra | 192 / 192 / 192 | 192 / 192 / 192 | 188 / 188 / 190 | 190 / 188 / 190 | 192 / 192 / 192 | 2.15 / 2.16 / 2.16 |
| C alias | 192 / 192 / 192 | 186 / 192 / 192 | 188 / 192 / 192 | 190 / 192 / 192 | 192 / 192 / 192 | 3.4 / 3.51 / 3.66 |
| C soft | 186 / 190 / 190 | 190 / 188 / 188 | 184 / 184 / 186 | 186 / 188 / 188 | 186 / 190 / 190 | 2.26 / 2.22 / 2.28 |
| C crowd | 190 / 190 / 190 | 184 / 190 / 190 | 170 / 186 / 190 | 164 / 190 / 190 | 190 / 190 / 190 | 4.82 / 4.89 / 4.9 |
| G plain | 192 / 192 / 192 | 192 / 190 / 192 | 192 / 192 / 192 | 192 / 192 / 192 | 192 / 192 / 192 | 2.12 / 2.13 / 2.09 |
| G mixed | 192 / 192 / 190 | 192 / 192 / 190 | 190 / 192 / 192 | 190 / 192 / 192 | 192 / 192 / 190 | 2.13 / 2.14 / 2.12 |
| G nearest | 192 / 192 / 192 | 192 / 190 / 192 | 188 / 190 / 188 | 188 / 190 / 190 | 192 / 192 / 192 | 2.18 / 2.19 / 2.19 |
| G extra | 192 / 192 / 192 | 192 / 192 / 192 | 188 / 188 / 190 | 188 / 188 / 190 | 192 / 192 / 192 | 2.19 / 2.19 / 2.15 |
| G alias | 192 / 192 / 192 | 192 / 192 / 162 | 192 / 192 / 188 | 192 / 192 / 180 | 192 / 192 / 192 | 3.24 / 3.45 / 3.27 |
| G soft | 190 / 186 / 190 | 190 / 190 / 190 | 186 / 190 / 188 | 190 / 184 / 188 | 180 / 180 / 190 | 2.19 / 2.32 / 2.17 |
| G crowd | 190 / 190 / 190 | 190 / 190 / 140 | 190 / 190 / 188 | 190 / 190 / 98 | 190 / 190 / 190 | 4.77 / 4.85 / 4.78 |

- On alias all six readers completed all 192 cases. The earlier mean forecast missed six on C1 and 30 on G3, stopping at two. No reader improved by the required three points over *both* simpler controls. The primary mean squared errors for events were .0205 in C and .0202 in G versus .0735 and .0746 with shuffled supervision. The auxiliary target was learnable.
- C averaged 2.414 sharp samples, G 2.384. I predicted above 2.4 overall. The joint average was just below. Always three got 2,878 in each family. With the peripheral remainder zeroed at the decision, both fell to zero complete on every primary panel. With risk present C made no early or unwanted offers. C2 asked twice on an absent request. G3 offered two wrong movements. The full six-look fit also made the same number of errors. A sharp crop contains 529 spatial samples. This excludes peripheral sampling and projection work.
- The decision, time and ordered position check agreed on 755/756 single-user exits. In the single failed check C3 asked the same question at the same time. The order of the two locations swapped. The batch scores tied at .99490410. In isolation they were .99490422 and .99490416. Replaying the logged case on all six readers confirmed the swap only for C3. Both continuations of C3 still landed .424 and .405 pixels from their intended centres. The original failure stands.

### Audit of what was new

I checked the generated practice designs after the first result. None of the test requests matched a practice goal in either study. Changing one height of a practice picture can nevertheless generate a member of the held group as a decoy. Per 192 requests there were 10 / 2 / 6 possible overlaps in R3SAMPLE and 8 / 8 / 4 here. The decision contact receives similarities, location differences, peripheral signals and reply inputs. This audit conservatively counts even a distractor outside the selected crop.

Post hoc, remove **the whole quartet** whenever any one of the three introduced pictures appeared in any role in the decision practice of any seed. Include every primary style on the remainder, preserving the same visits for the two families. In R3SAMPLE this left 37 worlds and C 738/740/740 of 740, G 740/740/706. In R3SAMPLER this left 35 worlds and C 700/700/700 of 700, G 700/700/698. Always taking three views gave exactly the same aggregate scores on that last subset. These are related histories and five views of the same 35 worlds. This sensitivity analysis leaves the registered outcomes unchanged. A world excluded by the audit may also have been more difficult.

Run `risk_unit.py`, `risk_fit.py`, `risk_exam.py`, then `risk_report.py` and `risk_metrics.py`. The latter two work from archived data. The additional checks are `risk_overlap.py`, `risk_clean.py` and `risk_order.py`. Only the last audit needs the private weights to revisit the failed position comparison. Weights are under `~/Documents/data/chatgpt-v1/round3/R3SAMPLER`. No further revision.

## R3SAMPLE • Predict the internal evidence after six looks and try to finish sooner

[All nine methods](results/R3SAMPLE/per_panel.csv) · [Decisions against the plan](results/R3SAMPLE/decisions.csv) · [When another look changed the choice](results/R3SAMPLE/disagreements.csv) · [Stopping rule](sample_cell.py) · [Same wide view with three answers](sample_world.py)

**2,876 of 2,880 complete C histories with 2.40 sharp looks on average. The strict comparison failed.** On both alias panels C1 missed two of 96, losing 2.083 points against six when two points were allowed. C2 and C3 passed. G1 and G2 passed and G3 lost up to 25 points. C got the absence, question and both replies right every time in all primary conditions. G completed 2,832/2,880. My forecast of false moves on missing pictures in the primary predictive arm was wrong.

Each entry is the number of successes out of 192 in seed order 1 / 2 / 3. Nine reports including the extra saved-state read, three edit decisions, staying still on absence, reaching and stopping on a unique picture, asking and correctly following **both** replies with two copies. Each of 48 underlying worlds has four related histories. The five primary styles also share histories. The two diagnostic rows are soft and crowd. The last column is the mean number of 23 by 23 inspections per screen. The six-look reference uses exactly the same trained coefficients and its own prefix. Now is fitted with no forecast loss. Confidence uses the predictive fit with the forecast gate disabled.

| Views | future | now | confidence | six | First method, mean looks |
|---|---|---|---|---|---|
| C plain | 192 / 192 / 192 | 192 / 192 / 192 | 192 / 192 / 192 | 192 / 192 / 192 | 2.31 / 2.18 / 2.28 |
| C mixed | 192 / 192 / 192 | 192 / 192 / 192 | 192 / 192 / 192 | 192 / 192 / 192 | 2.33 / 2.14 / 2.19 |
| C nearest | 192 / 192 / 192 | 186 / 184 / 186 | 186 / 184 / 186 | 192 / 192 / 192 | 2.37 / 2.18 / 2.27 |
| C extra | 192 / 192 / 192 | 188 / 188 / 188 | 188 / 188 / 188 | 192 / 192 / 192 | 2.34 / 2.12 / 2.17 |
| C alias | 188 / 192 / 192 | 188 / 192 / 192 | 184 / 190 / 192 | 192 / 192 / 192 | 3.04 / 2.93 / 3.15 |
| C soft | 192 / 190 / 192 | 188 / 186 / 186 | 190 / 188 / 190 | 192 / 186 / 192 | 3.54 / 2.99 / 3.17 |
| C crowd | 184 / 192 / 192 | 172 / 190 / 192 | 172 / 192 / 184 | 192 / 192 / 192 | 4.67 / 4.7 / 4.81 |
| G plain | 192 / 192 / 192 | 192 / 192 / 192 | 192 / 192 / 192 | 192 / 192 / 190 | 2.24 / 2.23 / 2.26 |
| G mixed | 192 / 192 / 192 | 192 / 192 / 192 | 192 / 192 / 192 | 192 / 192 / 190 | 2.14 / 2.17 / 2.22 |
| G nearest | 192 / 192 / 190 | 186 / 184 / 184 | 186 / 184 / 184 | 192 / 192 / 192 | 2.24 / 2.23 / 2.27 |
| G extra | 192 / 192 / 190 | 188 / 188 / 188 | 188 / 188 / 188 | 192 / 192 / 192 | 2.15 / 2.15 / 2.21 |
| G alias | 192 / 192 / 148 | 192 / 192 / 188 | 192 / 192 / 148 | 192 / 192 / 192 | 3.03 / 3.05 / 2.77 |
| G soft | 192 / 186 / 192 | 190 / 188 / 192 | 190 / 190 / 190 | 192 / 184 / 190 | 3.3 / 2.83 / 2.93 |
| G crowd | 192 / 192 / 138 | 192 / 192 / 190 | 192 / 192 / 104 | 192 / 192 / 192 | 4.75 / 4.76 / 4.01 |

**What did the extra prediction buy?** Over the primary C cases, 2,876 successes versus 2,838 with confidence on those weights, 2,844 with no forecast practice, 2,878 with a fixed three and 2,880 with six. The two confidence-only options used about 1.75 and 1.76 looks. Two fixed looks gave 2,508. One gave zero complete, an especially weak comparison because of the required reply to both copies. The first-five mean squared error for the predictive fit was .068 versus .749 on shuffled futures. The registered advantage over both confidence controls failed in *every* fit. Even the strong scores give no basis to promote this as a general JEPA advantage. A simpler comparison is effective here.

The important signal was the remaining field. Setting only the two strongest unvisited inputs to zero at decision time left C with 0 / 0 / 352 out of 960, G with zero on every seed. This intervention at inference can itself create unfamiliar inputs. The gaze path before stopping was held fixed. When there were five rather than three replicas C needed 4.67–4.81 views on average. Those screens were outside the main gates.

All four primary C failures came on two repeated situations. After the second look C1 stopped with .917 or .910 confidence that nothing was present. The next inspection scored .999 against the remembered picture. All 44 G3 alias disagreements were also premature stops at two. Those pictures have exactly the same peripheral means, checked before scoring. An average prediction can be nearly unchanged when a single observation could still reverse the decision.

All 756 isolated early exits agreed with prefix scoring, including both diagnostic sets. Fit data and draws are shared across methods within fit. Raw practice scenes are shared between families. The number of rewarded continuation rows can differ a little because replies need a reachable pair. There are rich motor labels after each prefix, an engineered hypothesis bank, four fixed reply directions, calibrated thresholds, a simulation clock and a hard limit. The future target comprises four internal signals. The working model at inference receives no future input. Costs count fine samples only. The examination itself continues past a chosen stop for the controls.

Run `sample_unit.py`, `sample_fit.py`, `sample_exam.py`, `sample_report.py`, then `sample_metrics.py` with Python from this directory. The final two regrade stored public data. The last one needs only the standard library. The first training and examination steps require the earlier private fits. Private weights stay under `~/Documents/data/chatgpt-v1/round3/R3SAMPLE`.

## R3GALLERY • Try both replies to the same visual question

[How to open Gallery Lab](GALLERY.md) · [Windows launcher](Gallery%20Lab.cmd) · [Regraded visits](results/R3GALLERY/per_panel.csv) · [Decisions](results/R3GALLERY/decisions.csv) · [Raw traces](results/R3GALLERY/)

Start on set 1 with **Keep the change** and press **Run**. The default circuit asks “Upper or lower?” Try either reply, restore and try the other. Switch to **Preview only** on that same scene. Now the remembered name refers to an absent drawing. The expected response is to stay put. [The first two histories](results/R3GALLERY/CPE1_test.json) record those exact examples.

**All 12 primary panels passed.** These are small single-visitor checks, each with 12 new sets and both possible orders of opposed lessons. Counts show complete visits out of 24. A visit includes eight structured reports, three graph decisions, all three visual cases and both replies when an answer is needed. The two filters and two controls share the same sets.

| Comparison | Circuit 1 / 2 / 3 | GRU 1 / 2 / 3 |
|---|---|---|
| Original, mixed | 24 / 24 / 24 | 24 / 24 / 24 |
| Nearby, mixed | 24 / 24 / 24 | 24 / 23 / 24 |
| Original, bicubic | 13 / 14 / 17 | 16 / 20 / 19 |
| Nearby, bicubic | 24 / 23 / 24 | 24 / 23 / 24 |

Every prediction held. In the nearby comparison every unique and two-answer test passed. The circuit missed a missing picture in set 12, preview, bicubic, C2. G2 also made errors on missing pictures. All 536 questions across both methods replayed the first reply exactly after the alternative. The hidden Tk window passed checks of text layout, button responses and question restoration at three sizes. The Windows command ran successfully with default paths.

One R3FINDR circuit or matched GRU with the same 124,208 live bytes, weights and inherited assumptions. One current visitor. The simulator has restart and reply bookmarks for the person using it. No ensemble or external answer data in the policy. The diagram is a visualization of six predicted heights. The simulated pointer is separate. Keep the failed R3FINDR absence checks on record alongside this small demonstration.

## R3FINDR • Thirty nearby sketches let the circuit recognize both copies, with a cost

[Registered comparisons](results/R3FINDR/differences.csv) · [All panels](results/R3FINDR/per_panel.csv) · [Projection and margin](nearby_cell.py)

**35/48 primary panels passed. The three-point preservation test failed.** For every single- and double-target primary case all six readers now landed on the unique picture or asked and followed both possible replies. Every earlier structured report and graph check was correct. No early movement on a duplicate even under the soft diagnostic. But the relative contact sometimes saw a match on an empty request. Do not use this as authorization to act on the desktop.

Complete histories out of 192 in fit order 1 / 2 / 3 on the same fresh screens, with weights and six-look traces held fixed. The extra row uses the previously troublesome bicubic change. Soft is a new whole-screen blur.

| Condition | C prior | C relative | G prior | G relative |
|---|---|---|---|---|
| plain | 192 / 192 / 192 | 186 / 184 / 184 | 192 / 192 / 192 | 186 / 184 / 184 |
| mixed | 192 / 192 / 192 | 190 / 190 / 190 | 192 / 192 / 192 | 190 / 188 / 190 |
| nearest | 192 / 192 / 192 | 184 / 184 / 184 | 192 / 192 / 192 | 184 / 184 / 184 |
| extra | 92 / 116 / 120 | 188 / 188 / 190 | 134 / 112 / 126 | 188 / 186 / 190 |
| soft | 2 / 18 / 10 | 184 / 142 / 172 | 10 / 16 / 16 | 172 / 164 / 174 |

Change one pen height at a time. Use the same projection and optics as before, then check whether the original sketch or a neighbour better predicts the observed crop. For normalized predictions p, h and measured z the signed evidence is 2(p−h)·z / ‖p−h‖². Use the least favourable of 30 comparisons and retain a loose raw similarity limit. Very distant hypotheses and simply loosening the check performed poorly. On bicubic the local alternatives beat both controls by at least 89.58 complete points and the prior by 25 to 50. All runs achieved at least 96.88% correct withholding there on average, but one GRU panel fell short.

The previous conditions lost up to 8.33 complete points on a panel. Each circuit offered unwanted motion on 8/192 absent nearest requests versus zero before. On the new softened images C2 gave the required still response on only 73.96% of absent requests. It offered motion on 3.13% and sometimes asked an unnecessary question. I had expected fewer errors. On the softer images the explicit comparator achieved 184/192 complete in all six fits. The learned policies did worse in five of six.

No new fitting. Each fit still has one 124,208-byte state, the same clipped score inputs to a previously learned decision, four reply contacts, and the earlier assumptions, labels and hand controls. Additional computation for 30 local contrasts at each gaze. Temporary perturbations to pen heights have supplied structure, use no further samples and never change the stored image or live history. Gains shared by circuit and GRU. At most two valid copies on the same static screen.

## R3FIND • When two pictures match, wait for the answer

[Full histories and controls](results/R3FIND/per_panel.csv) · [Differences](results/R3FIND/differences.csv) · [Visual decisions](find_cell.py) · [Reward calculation](find_fit.py) · [Test screens](find_world.py)

**36/36 main panels passed.** The predicted miss on nearest was wrong. Each screen contains a missing, a unique and a repeated design for three different possible requests. What to do depends on which picture the circuit recalled. A match can call for a movement, staying still or a question about the two locations. I checked that the same question could be answered either way from the same restored state. A question only counted as successful in the full measure if both replies led to the right position and a stop. The axis of wider separation determines the question. Four single words are allowed. No free-form dialogue.

Complete histories out of 192, seeds 1 / 2 / 3. Every history needs nine structured reports, three graph decisions, correct behaviour on all three possible counts and both continuations of the two-answer case. Only the final target is tested on the seven-picture gallery. The extra check of the spare route reads from a copy before inspecting the gallery. The rotated screens and word histories share 48 underlying worlds. The rule columns give the hand-built comparator with direct knowledge of which direction each reply means.

| Condition | C | C rule | G | G rule |
|---|---|---|---|---|
| plain | 188 / 188 / 190 | 188 / 188 / 188 | 190 / 190 / 190 | 188 / 188 / 188 |
| mixed | 190 / 190 / 190 | 186 / 186 / 188 | 188 / 192 / 190 | 186 / 188 / 188 |
| nearest | 188 / 188 / 188 | 188 / 188 / 188 | 188 / 186 / 190 | 188 / 188 / 188 |
| extra | 82 / 98 / 92 | 20 / 16 / 20 | 106 / 114 / 108 | 20 / 28 / 38 |

Every main circuit fit was still on all 192 missing requests per condition. On mixed, they hit the unique target on 192 / 192 / 190, asked and reached both copies on 190 / 190 / 190. Every fit in both families gave the correct nine reports on every set. Removing the second match strength cost at least 95.83 whole-history points. Training on all the alternative outcomes had **no clear advantage** over sampling just one or using the fixed comparator. All the differences from those two controls were within 2.09 points on primary panels.

The extra condition uses bicubic resizing. The learned contact did much better there than the fixed one. Even so the circuits prematurely offered movement on 38.54 / 37.50 / 35.42% of the duplicate requests and the GRUs on 38.54 / 34.38 / 34.38%. They saw one copy more strongly. Taking away the wait before acting on a tie is unsafe on such images.

One 124,208-byte state from the name and action test through the six looks, including two candidate locations, with a 1,316-parameter decision contact added to each family. The training scenes have four pictures and a visual cue. Each fit got the same 1,536 generated teaching scenes for its seed with feedback for staying, asking or moving to one of the two locations. Reply practice requires both positions to be reachable. G3 consequently saw one fewer pair of follow-ups, 2,558 inputs against 2,560 for the others. These simulated rewards are close to explicit supervision, and the four reply sites, recent-location inhibition, optics, graph, legal responses and steering law are supplied. No click or external application control.

## R3ZOOMR • Predict what the smaller picture would look like

[All results](results/R3ZOOMR/per_panel.csv) · [Planned contrasts](results/R3ZOOMR/decisions.csv) · [Calibration](image_fit.py) · [One-state observer](image_cell.py)

**72/72 main panels passed. Zero of 12 passed when the image was resampled a third way.** The same projected light from a remembered six-point line can be compared to what the eye actually sees. A match no longer needs a second, exact pen plan from an enlarged copy of a small sample. The two new optics are bilinear and nearest-neighbour. Each uses five sizes and a lower limit learned from two views of the same practice shapes.

Complete visits out of 192, fits in order 1 / 2 / 3. Each needs nine structured reports with correct names, target sketches and three graph decisions plus three successful hand movements. Same two sets of 24 quartets in each condition. Inverse here is the original single-filter R3ZOOM rule rerun on these layouts.

| Condition | C inverse | C forward | G inverse | G forward |
|---|---|---|---|---|
| normal | 190 / 190 / 192 | 186 / 186 / 184 | 190 / 190 / 189 | 186 / 186 / 184 |
| enlarged | 190 / 190 / 192 | 182 / 183 / 184 | 190 / 190 / 189 | 182 / 186 / 188 |
| reduced | 108 / 137 / 107 | 182 / 183 / 185 | 113 / 126 / 91 | 182 / 183 / 188 |
| mixed | 163 / 163 / 145 | 184 / 184 / 182 | 167 / 153 / 135 | 184 / 184 / 186 |
| twin | 163 / 155 / 135 | 184 / 184 / 182 | 167 / 149 / 135 | 184 / 184 / 186 |
| nearest | 2 / 1 / 2 | 182 / 182 / 182 | 3 / 2 / 3 | 182 / 184 / 184 |
| bicubic | 176 / 175 / 166 | 6 / 6 / 3 | 178 / 166 / 147 | 6 / 12 / 18 |

The forecast of an absence failure with close twins was wrong. Removal left at least 99.31% still on every primary panel. Waiving the match floor for any positive response lost at least 99.31 quiet points and gained at most 2.08 landing points. Exchanging the internal visual goal cost at least 96.88 points on the affected targets. Including the second filter earned at least 76.39 points on nearest. **One predicted margin failed.** On the reduced panel with salt 302681, C2 gained 5.56 landing points over inverse, short of the eight required. The other eleven panels reached eight. The primary pass and this stronger test are different decisions. On normal and enlarged, losses were within 1.39 points.

For bicubic the circuit selected the target centre 99.65 / 99.65 / 100% of the time, yet landed on just 31.94 / 31.25 / 29.51%. A strict check can make a visually successful search look like a failure to understand. Equally, removing that check is dangerous on a blank request. The simpler inverse control retained far more complete visits under this change. This limits use on new screens.

No increase to the 124,192-byte live state. Added ten scalar thresholds from paired practice exposures. All coefficients for both trained families otherwise frozen. The observer uses the same sensors and priors as R3ZOOM, a designer-supplied family of filters, cosine and a fixed first-percentile calibration rule. It reads all source pixels to construct the periphery and can spend six 23-square crops. The GRU shares the same hand, projection procedure, memory format and optics. This is a useful prediction of light in a constrained scene. It does not establish autonomous vision or a cognitive advantage for either reader.

## R3ROLER • Let a cue last until a name uses it

[Tests and controls](results/R3ROLER/per_panel.csv) · [Differences](results/R3ROLER/differences.csv) · [Current](span_cell.py) · [Independent outcomes](span_world.py)

All 300 primary panels and all 60 extra panels passed. I expected at least one miss on the long or middle frame and was wrong. A short-lived signal can pass over two intervening words before a likely name. That word consumes the signal. If the very same spelling occurs again as an action a moment later, it can still recall a verb. A simple fading signal alone often blocked both.

| Complete out of 192 per wording | Circuit 1 / 2 / 3 | GRU 1 / 2 / 3 |
|---|---|---|
| No name conflict | 192 / 192 / 192 | 189 / 192 / 192 |
| Both names retaught, opposed lessons | 192 / 192 / 192 | 189 / 192 / 192 |
| Use the destination as the verb as well | 192 / 192 / 192 | 189 / 192 / 192 |
| Both retaught, independent lessons | 192 / 192 / 192 | 189 / 192 / 192 |
| Shared verb and destination, independent lessons | 192 / 192 / 192 | 188 / 192 / 192 |

These exact totals repeated on forward and reversed requests, action last, an intervening article, two intervening words and the extra action-in-the-middle wording. They share the same 48 worlds in four variants. With collisions on the gap and two-word bridge, the single neighbour and shuffled controls were at least 95.83 points worse. Discharging on a likely name beat simple decay by at least 95.83 points on the two action-last shared-word forms. No loss on clear, no unwanted or missed changes. A complete history here asks about the last proposal, its consequence and another route, after earlier questions. No claim about all previous answers.

Still one 102,100-byte state. A transient per-sentence current gets charged by one of the four R3ROLE contacts selected from ordinary practice. The .70 decay, .30 threshold, rule for discharging, candidate spelling check and previous editing rules are supplied. The three circuit and three GRU readers use the same mechanism. The test uses at most nine words and explicit tool demonstrations. It cannot show that longer prose or arbitrary names will work.

## R3ZOOM • Larger pictures worked. Shrinking them still caused false refusals.

[Registered checks](results/R3ZOOM/decisions.csv) · [All landings and reports](results/R3ZOOM/per_panel.csv) · [Eye](zoom_cell.py) · [Scene generator](zoom_world.py)

**30 of 60 primary panels passed.** New screens, identical R3GUIDER weights. The entries are complete visits out of 192 for seeds 1 / 2 / 3. Each visit needs nine reports with names and pen plans, three graph decisions and three correct landings. The table compares a fixed 15-pixel lens and a choice of five sizes. Every arm gets the same sample budget.

| Condition | C fixed | C zoom | G fixed | G zoom |
|---|---|---|---|---|
| normal | 190 / 190 / 187 | 190 / 190 / 187 | 186 / 190 / 185 | 186 / 190 / 185 |
| enlarged | 21 / 16 / 20 | 190 / 190 / 187 | 30 / 16 / 28 | 186 / 190 / 185 |
| reduced | 3 / 0 / 0 | 126 / 130 / 125 | 2 / 0 / 0 | 124 / 128 / 86 |
| mixed | 6 / 8 / 3 | 163 / 157 / 157 | 3 / 2 / 2 | 152 / 147 / 132 |
| twin | 6 / 6 / 3 | 161 / 150 / 151 | 3 / 2 / 2 | 152 / 145 / 130 |
| nearest | 0 / 0 / 0 | 2 / 1 / 0 | 0 / 0 / 0 | 1 / 0 / 0 |

All six fits retained the original 15-pixel totals at 17. Zoom gained at least 49.65 landing points over fixed on 17 and at least 59.72 on 13. At 13, all six fits chose the right size on their first sharp view every time and selected the required location on 99.65%. Yet the hand reached just 74.31–86.11%. Interpolation threw information away. The original demand for all six pen heights from the restored crop often closed the gate on a good location. The inverse still beat ordinary resizing by at least 18.75 points on reduced and mixed.

The hope for most mixed panels was wrong. Just 4/12 mixed and 2/12 mixed with close twins passed, with zero of 12 reduced and zero of 12 diagnostic nearest. There was **no five-point advantage for choosing a new scale at each look**. A single choice based on the strongest coarse coincidence matched all mixed landings and was within 1.39 points on twins. Each request seeks one object. On these screens the best coarse match was usually it. Keeping the local scale unchanged during refinement worked similarly.

Each size estimate costs comparisons at all 16 phases. Local search uses a 32 by 32 plane made by reading all pixels and six 23 by 23 sharp samples. One 124,192-byte state. Bilinear optics, five supplied sizes, blue marks, separated objects, greyscale background, static scene, supplied steering law, same criteria and observations as R3GUIDER. The matched GRU shares the same search and memory. No trained scaling perception, reading or device control shown.

## R3ROLE • A word can name the picture and tell us what to do

[All panels](results/R3ROLE/per_panel.csv) · [Paired differences](results/R3ROLE/differences.csv) · [Use of context](role_cell.py) · [Examiners](role_report.py)

A word that had just been taught as an action could silence the identical word when it named an object. Changing **only the wording** on two intervening demonstrations took the original reader from 190 / 192 / 192 right in the circuit and 192 / 192 / 192 in the GRU to zero on every collision. No requested graph changes went through there. This isolates a real failure of the old rule in these paired histories.

From the previous 1,024 practice histories, count how often the next word resembles a name already seen in this conversation. In each fit the four strongest preceding words were “to”, “find”, “from” and “follow”. Suppress action recall at the following word alone. This allows the same spelling at two different positions to activate two different contacts. The 180 primary panels passed. It also worked with the action at the end, where I had doubts. With shuffled evidence no word passed the threshold. Reserving the very first word for an action failed completely on the two main frames that do not put it first.

| Complete out of 192 in each of three main frames | Prior C1 / C2 / C3 | Local C1 / C2 / C3 | Prior G1 / G2 / G3 | Local G1 / G2 / G3 |
|---|---|---|---|---|
| Extra words unrelated | 190 / 192 / 192 | 190 / 192 / 192 | 192 / 192 / 192 | 192 / 192 / 192 |
| Source, destination or both retaught, each | 0 / 0 / 0 | 190 / 192 / 192 | 0 / 0 / 0 | 192 / 192 / 192 |
| Destination also used as this very action | 0 / 0 / 0 | 192 / 192 / 192 | 0 / 0 / 0 | 192 / 192 / 192 |

On the additional gap diagnostic, “from the” and “to the” defeated the local rule. Zero complete with any collision in both families. This also met the negative prediction. The clear case retained the same performance. No correction of this result by tuning.

Three final reports and a graph decision are required, with the first two visits already in the history. Opposing extra lessons, two contexts, paired changes and unchanged requests. Each set reuses exactly the same 48 distinct worlds in four versions. No independent replication across frames. Same R3RETEACHR state and names, structured demonstrations, fixed name eligibility, pen, graph and response rules. The extra 103 integer keys and 103 gains per active condition use recurrence in unlabelled text, supplied locality, smoothing and a .75 gate. This does not establish general grammar or a special advantage for the circuit.

## R3GUIDER • One drawing plan can guide both looking and verification

[All visits and controls](results/R3GUIDER/per_panel.csv) · [Registered comparisons](results/R3GUIDER/decisions.csv) · [Spatial reader](step_cell.py) · [Learning from paired views](step_fit.py) · [Galleries](step_world.py)

**All 48 main panels passed.** All three circuits completed 190/192 visits in each condition. So did one GRU. A correct visit required all nine response codes, names and six-height sketches, three graph decisions and three landings from one continuing state. The original three-card view closed after the introduction. The gallery presented seven anonymous pictures at a time. Every primary variant uses the same two sets of 24 four-history groups, with different interventions on them. Do not count them as independent replications.

The original cutoff let C3 complete just 1 of 192 off-grid visits on these observations. The new rule uses the **same pen contact twice**. It reads the shape in memory and reads the one under the eye. All six heights must agree at the strongest positive visual match. Swapping just the remembered image between opposite histories cost 97.92–100 percentage points on the affected hand targets.

| Off-grid result, out of 192 visits or as marked | C1 / C2 / C3 | G1 / G2 / G3 |
|---|---|---|
| Complete, no change to old cutoff | 190 / 185 / 1 | 180 / 1 / 15 |
| Complete with recognition by the pen | 190 / 190 / 190 | 190 / 185 / 187 |
| Complete with three one-height lookalikes | 190 / 190 / 190 | 190 / 185 / 187 |
| Correct landings | 99.65 / 99.65 / 99.65% | 99.65 / 98.61 / 98.96% |
| First look with neighbouring pen contacts | 99.65 / 100 / 100% | 99.65 / 100 / 99.65% |
| First look with prediction directly from the stored image | 62.85 / 69.44 / 63.54% | 50.35 / 29.51 / 59.03% |
| Quiet after removal | 99.31 / 99.31 / 99.31% | 99.31 / 99.31 / 98.96% |
| Complete after resizing to 17 instead of 15 | 11 / 19 / 6 | 15 / 23 / 5 |

Grid and reverse visits matched the ordinary off-grid completion counts. All six got every primary language and graph check right. The forecast of a failure on the one-height twins was wrong. **All 12 scale panels failed.** The response still described the correct original drawing. Locating it and verifying it at the new scale were different problems.

A post-run check of the two C1 off-grid failures found the requested shape twice. Regenerate salt 185363, third screen, zero-based histories 1 and 3. Slots 1 and 6 both match heights 3, 4, 1, 1, 2, 3 when their blue-minus-red patches are compared with the held template set. C1 went to slot 6 and the examiner required slot 1. The generator allowed duplicate distractors. The registered score stands. Removing one copy can leave an identical one. This is a reason to ask for clarification before acting on a duplicate.

The learned visual prediction uses the circuit's own pen responses on a first image and observed light on a second exposure. It receives no correct heights in this fit. Its first look beat shuffled pairing by at least 88.89 points and a direct projection by at least 22.22 points. Comparing all 16 sub-block phases and refining in the same focus beat the fixed lattice by at least 97.92 landing points on free. The search recognizes off-grid placement by design. Keeping identical looks and replacing only the .925 cutoff improved C3 and G2 landing by at least 86.81 points, with no loss in C1.

One 120,828-byte state. A new 40,725-coefficient mapping, including a constant, uses explicitly supplied adjacency of the six pen sites. It has more effective inputs than the direct 64-channel projection. The earlier ridge matrix is retained but unused. The shared pen and eye, geometry, six 19-square samples, fixed color axis, age inhibition, local alignment and equality check are real assumptions. The 4-pixel pitch, achromatic background, original teaching format, steering law and separate cursor layer remain. The rendering comparator uses the actual simulator. There is no renderer or target crop in the primary decision. No clicks, natural prose or arbitrary image understanding.

## R3STILLR • Practice on subtle contrasts fixed most of the misses

[All counts and coverage](results/R3STILLR/per_panel.csv) · [Simulation timing](results/R3STILLR/latency.csv) · [New receptive fields](rim_cell.py) · [Practice worlds](rim_world.py)

The same old eye covered 46 of the 51 faint starting targets, but every C rejected every one. Changing the practice mixture alone reached 44 / 45 / 44. The revised contact over local edge samples and revisiting the scene reached 47 in each fit. That final version passed all 18 primary circuit panels. G2 failed the stricter short-test quiet floors on faint and light, giving the GRUs 16 of 18 primary panels. All 18 full 1,500-tick panels across both families passed.

| Measure | C1 / C2 / C3 | G1 / G2 / G3 |
|---|---|---|
| Faint local −.07 from rest, old, of 51 | 0 / 0 / 0 | 0 / 1 / 1 |
| Same, different practice alone | 44 / 45 / 44 | 44 / 43 / 44 |
| Same, offset practice and local edges | 45 / 45 / 45 | 45 / 45 / 45 |
| Same, plus retries | 47 / 47 / 47 | 47 / 47 / 47 |
| Positive +.07 with retries, of 51 | 48 / 48 / 48 | 48 / 48 / 48 |
| Delayed, of 200 | 200 / 199 / 200 | 200 / 198 / 200 |
| Very faint −.025, different practice alone, of 51 | 44 / 45 / 44 | 44 / 43 / 44 |
| Very faint −.025 with retries | 34 / 35 / 35 | 33 / 34 / 34 |
| Full grey, later arrivals | 100 / 100 / 99.37% | 99.26 / 99.37 / 99.58% |
| Full night, later arrivals | 100 / 100 / 99.69% | 99.48 / 99.48 / 99.69% |
| Full −.07 stream, later arrivals | 94.02 / 94.03 / 93.49% | 92.69 / 92.73 / 93.02% |
| Full −.07 stream, present at start | 85 / 85 / 85% | 85 / 86.67 / 85% |
| Full −.07 stream, quiet | 100 / 100 / 99.34% | 98.96 / 98.40 / 99.15% |
| Single-stream CPU p95 including simulation | 3.05 / 3.15 / 2.87 ms | 3.52 / 4.33 / 2.69 ms |

Practice alone passed **all** the short gates including the very faint test. I was wrong about needing more for those cases and about local edge improvements being uniform. The two extra wins with retries over edges were 3.92 points on each signed .07 test. That falls short of the registered five-point margin. Exposing more regions occasionally excited an idle response. In the full night runs C recorded 39 / 0 / 26 idle confirmations and G 73 / 77 / 78. A confirmation need not cause motion. Without a click action we cannot measure click safety. All 384 single-stream measurements per fit were under 20 ms on this computer. No timing comparison across changing CPU loads.

The longer streams used only the final model and fresh layouts. Comparing their raw rates with a different earlier stream cannot measure the causal effect of any one change. The short comparisons used the same start scenes. Same 1,313 parameters each side, extra candidate-centre label, marker geometry in the tap spacing, supplied motion law, 16,397 state bytes using the edge readout and 12,301 for the old readout. The new sensor scores many more sites from the same 1,024-sample sharp budget. Changed search inhibition and higher spatial sensitivity are tested together.

## R3RETEACHR • Use stronger evidence to overwrite a lesson, then protect it when it is used

[Recorded histories](results/R3RETEACHR/) · [Paired summary](results/R3RETEACHR/per_panel.csv) · [Changes](results/R3RETEACHR/differences.csv) · [Circuit update](rr_cell.py)

Both changes together passed the 48 main panels and all 12 overflow diagnostics. My expectation of a miss on overflow was wrong. Each row below gives complete histories out of 256, combining the two 32-quartet decks. The results repeat across the three fits and both architectures. The test of 32 unrelated new word and tool combinations asks whether **two earlier, used meanings** survive. The model still has 16 rows. It cannot be credited with recalling all the distractions.

| Condition | Prior | Stronger write match alone | Use protection alone | Both C1 / C2 / C3 | Both G1 / G2 / G3 |
|---|---|---|---|---|---|
| Immediate | 244 | 256 | 244 | 256 / 256 / 256 | 256 / 256 / 256 |
| 32 distracting lessons | 192 | 252 | 192 | 252 / 252 / 252 | 252 / 252 / 252 |
| Reversed request | 192 | 252 | 192 | 252 / 252 / 252 | 252 / 252 / 252 |
| Repeated unfamiliar “canvas” | 0 | 252 | 0 | 252 / 252 / 252 | 252 / 252 / 252 |
| More word and tool pairs than rows | 0 | 0 | 116 | 256 / 256 / 256 | 256 / 256 / 256 |

A single shared unfamiliar word used to nominate a different lesson for deletion. Requiring the strong words of one observation to occur in the other fixed the rival on every test. Charging a row when used let it survive 32 unused later lessons. The two registered 50-point margins were exceeded, with no loss on short. Both families had zero unwanted changes in the joint condition. The largest missed fraction on any panel was 1.56%.

There is a useful clue in the remaining failures. Reconstructing [C1](results/R3RETEACHR/CPE1_test.json) busy from salt 121883, the four failed histories are indices 72–75. A late request has the invented verb “mam” and destination “nuk”. The distractions also taught “nuk” as a verb. Both earlier corrections and the rival were right and 14 rows remained active. This is consistent with a word-role collision when reading. It does not yet show causation.

Same R3LEXR coefficients and 102,100 bytes per live state. No new labels or training. The added word-set condition, .93 cutoff, .985 retention, .1 protection and eviction policy were designed. Usage recharges a former padding site without feedback on whether the answer was right. There is no measurement here of overnight learning, protection when everything is in constant use, or transfer beyond this grammar.

## R3GUIDE • One state can name and sketch the right object yet withhold almost every movement

[Per-panel results](results/R3GUIDE/per_panel.csv) · [Matched decisions](results/R3GUIDE/decisions.csv) · [Live state](guide_cell.py) · [Screen generator](guide_world.py) · [Study](guide_exam.py)

After an introduction with three cards, close the card window. Correct a word through an observed release, use it to change or preview a relationship, then ask where a four-link route leads. In each tool and again on return, search a 128-square screen containing all three remembered drawings and four others. Each visit requires nine responses including a name and six drawing heights, three correct changes or nonchanges of the graph and three landings within a pixel. The hand starts each later search from its last position.

**Failed as a general solution.** 18 of 36 primary panels passed. All three C fits got all nine responses and all three edits right on every primary visit. The third fit still completed zero visits. A strict threshold blocked correct matches. In the sketch comparison its strongest visual match was correct every time, but only 12.50% passed the .925 permission test. The issue also affected G2 and G3. Inspecting the peak scores afterwards, the median on the short sketch control was .963 / .957 / .895 for C and .955 / .877 / .917 for G. No test-set threshold was fitted.

| Primary visits, percent | C1 / C2 / C3 | G1 / G2 / G3 |
|---|---|---|
| All nine verbal and pen reports and three graph decisions | 100 / 100 / 100 | 100 / 100 / 97.92 |
| First view centred with learned projection | 82.99 / 83.68 / 70.14 | 77.08 / 48.26 / 77.08 |
| Correct sharp choice within six looks | 98.96 / 97.92 / 93.75 | 98.96 / 88.54 / 99.31 |
| Completed landings | 98.96 / 96.88 / 12.50 | 96.53 / 3.47 / 37.50 |
| Whole visits, learned projection | 97.40 / 92.19 / 0 | 90.63 / 0 / 6.25 |
| Whole visits, shuffled prediction targets | 55.73 / 53.65 / 0 | 50.52 / 0 / 5.73 |
| Whole visits, rendered sketch | 100 / 96.88 / 0 | 93.23 / 0 / 6.25 |
| Whole visits, brightest region first | 37.50 / 37.50 / 0 | 35.94 / 0 / 2.08 |

Each of short, carrier and reverse produced these same overall scores. Each style reuses the same two decks of 96 visits across fits and variants. Grouped in quartets with the same words and screen but different visual outcomes. With overflow C complete visits fell to 95.31 / 90.10 / 0% and G to 88.54 / 0 / 5.73%. Moving just the remembered visual signal between opposite histories left zero correct A landings in both families. The gain of the learned projection over the best of scrambled and brightest was at least 31.94 points on first looks. The known renderer found the exact place on the first try every time. The learned projection did not beat that control. My forecast of a failed absence panel was wrong. All fits stayed quiet on every primary removal, even those that were too reluctant to move on genuine requests.

One 109,896-byte state, the same visual contact for learning names and for checking each sharp view. The new 1,040 coefficients predict observed light from a visual state across paired illuminations. The receiver uses directed memory, frozen word contacts, supplied writes, visual release boundaries, tool crops and role assumptions from R3RETEACHR. The three registered images disappear after the introduction, with the last image population retained. The search uses a colour difference, grid, fixed scale, six independent 15-square views, inhibition, cosine, supplied cutoff and brake. The gallery frame is stable during search and is available separately from the simulated pointer. Verbal output is structured, the pen output is six choices and there is no click. No second network solves an answer. Auxiliary branches are interventions in evaluation only. The hand cannot change the graph by itself.

## R3DRIFTR • Searching near the cursor works. Guessing the hidden pixels does not.

[All 144 panels](results/R3DRIFTR/per_panel.csv) · [Identical observations](near_world.py) · [Search change](near_cell.py) · [Scoring](near_report.py)

Remove only the exclusion of the area within twelve pixels of the pointer. **Every C and G went from 0/384 to 384/384** on landing correctly after all three visible scrolls from the very same state. My forecast of some visible misses was wrong. The old keep, exchange and withdraw triplets stayed at 384/384 in all four conditions. This time review ran before the change and arrival was spread over four clock phases. Hidden switches took up to four ticks to notice at p95 in every panel. The earlier immediate cancellations reflected the choice of bookmark.

When the movement puts a badge beneath the pointer, a second badge can differ in just two hidden pixels. The examiner proved that the two rendered images agree before a movement. The goals require moving in one and remaining still in the other. The same initial state and the same incoming pixels cannot determine those opposite actions.

| Per fit, both families, out of 384 | All three visible scrolls | Arrived on covered target | Moved on its absent twin | Both twins correct |
|---|---|---|---|---|
| Original exclusion | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| Allow near, verify all | 384 / 384 / 384 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| Accept a visible fragment | 384 / 384 / 384 | 382 / 382 / 382 | 384 / 384 / 384 | 0 / 0 / 0 |
| Separate pointer layer | 384 / 384 / 384 | 384 / 384 / 384 | 0 / 0 / 0 | 384 / 384 / 384 |

The last line gives the simulated sensor access to the picture **before** adding the cursor. It has more evidence than the other three. No software has been shown to recover those concealed pixels from a composed image. This makes it important to state which layer the companion will actually see. A missing sample should not count as approval.

R3DRIFT's one numerical state, fixed review and motion laws, supplied badge comparison and two frozen contacts. No additional labels or practice. Four-pixel translations only. The sensor change affects the continuation following the common bookmark. No clicks or live display access.

## R3STILL • Give the hand another chance to see a stationary target

[Use Sight Lab](SIGHT.md) · [Results and denominators](results/R3STILL/per_panel.csv) · [CPU timings](results/R3STILL/latency.csv) · [Eye](still_cell.py) · [Practice](still_fit.py) · [Exam](still_exam.py)

**Keeping both a surface and changes passes the proposed cold-start comparison.** Each circuit fit reached 936/936 new targets on grey and 935/935 on night, plus 58/61 and 59/61 already on screen respectively. Each stayed motionless on 1,076/1,076 quiet stretches on each theme. The matching GRUs had identical hit counts. G2 moved on four grey quiet stretches and confirmed something on 15 idle ticks. No other combined fit did. Median holding error on hits was about .40 px for initial targets and .41 px for later ones. The original forecast of a failure on night or quiet was wrong. The six fitted contacts all passed every primary threshold.

| Search input | C1 / C2 / C3 | G1 / G2 / G3 |
|---|---|---|
| Changes only, cold hits, either theme | 0 / 0 / 0 of 61 | 0 / 0 / 0 of 61 |
| First look then changes, grey cold | 58 / 58 / 58 of 61 | 58 / 58 / 58 of 61 |
| Surface alone, later grey targets | 95.15 / 95.15 / 95.15% | 95.15 / 95.26 / 95.15% |
| Both, later grey and separately night | 100 / 100 / 100% | 100 / 100 / 100% |
| Both, total quiet stretches | 2,152 / 2,152 / 2,152 of 2,152 | 2,152 / 2,148 / 2,152 of 2,152 |
| First look with sharp samples eight ticks late | 0 / 0 / 0 of 200 | 0 / 0 / 0 of 200 |
| Both with the same delay | 189 / 189 / 189 of 200 | 189 / 189 / 189 of 200 |
| Both, faint at startup | 1 / 0 / 1 of 66 | 0 / 2 / 1 of 66 |
| Both, CPU median per simulation step | 2.88 / 3.12 / 3.62 ms | 2.94 / 3.11 / 3.39 ms |
| Both, CPU p95 per simulation step | 4.39 / 4.33 / 5.77 ms | 4.34 / 4.49 / 5.30 ms |

An immediate first look alone recovers the same initial targets on these ordinary screens. The **94.5-point advantage under delay** is the useful evidence for a sustained image. The biggest cost in later or quiet percentage was only 0.28 points relative to a single opening glance. For a .07 reduction in local brightness, the sharp view covered 54/66 faint targets by the deadline in every fit, but almost none was accepted. Improving search alone cannot repair most of these misses.

Use the original Y8 world, stop and quiet conventions, inverted palette for the dark version. Per fit per theme 200 streams by 1,500 ticks. Independent feedback can change the number of trials each method sees. A hit is within 1.5 pixels by 100 ticks. Stopping error averages the holding samples per hit before taking the median. The registered single-stream CPU timing samples included rendering and simulated movement after warmup. All 384/384 per fit were under 20 ms. The main tests in batches were not latency benchmarks. Other experiments ran concurrently.

Fresh fits, no retrofit score on an old controller. One 12,301-byte numerical state and 1,313 learned parameters per model. The contact decides whether a proposed location is credible, trained with additional .75-pixel candidate labels. Hand-built local contrast, change, extrema features, pointer mask, competition, geometry, confidence decay, brake and motion. The 32-square overview still needs every source pixel. No real desktop capture, natural application semantics or click capability.

## R3DRIFT • Watch an unfinished movement when the picture changes

[Matched trials](results/R3DRIFT/per_panel.csv) · [Gates by fit and deck](results/R3DRIFT/decisions.csv) · [Code](drift_cell.py) · [Counterfactual screens](drift_world.py)

Four continuations share the same visual memory and hand position. A badge stays, trades places with another, disappears, or the whole window scrolls. Only pixels change. For a complete triplet keep the original if it stays, follow the new one if it moves and withdraw the old permission without a new one if it vanishes. The separate scroll test exposes another failure.

**Every fit in both families completed 640/640 triplets with the mixed review schedule.** Across the two decks, five conditions and six fits all 60 panels passed. My forecast of a miss on hidden or late was wrong. C and G each kept all original destinations. The patterns were shared across fits, with day, dropped views and late tests deliberately repeating scenes. Counting per fit, in seed order 1 / 2 / 3, out of 128 per condition:

| How the hand checks its destination | Day | Night | Hidden | Four dropped views | Late | Late scroll alone |
|---|---|---|---|---|---|---|
| Keep the old aim or compare 4-square means | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| Compare quadrants before opposing changes cancel | 128 / 128 / 128 | 128 / 128 / 128 | 0 / 0 / 0 | 128 / 128 / 128 | 128 / 128 / 128 | 0 / 0 / 0 |
| Continuous detail or quadrants plus periodic detail | 128 / 128 / 128 | 128 / 128 / 128 | 128 / 128 / 128 | 128 / 128 / 128 | 128 / 128 / 128 | 0 / 0 / 0 |

These counts are identical in the circuit and GRU. Swapping two patterns of equal brightness left every coarse block sum unchanged. Even the four quarter sums were identical under the hidden swap. Fine review resolved it. When detail was missing for the first four ticks of an ordinary change, continuous-detail-only travelled up to a p95 of 24 stale pixels. Mixed review moved zero pixels after a removal and used 12 checks per unchanged screen instead of 48, or 11 versus 44 when delivery was interrupted. The mixed rule cuts off an exchange on its first tick throughout this deck.

There is an important timing qualification. We compared identical bookmarks **after holding the aim without reviews**. A scheduled sharp check was often already due at the intervention, including on the hidden swaps. Zero extra motion is not a guarantee at arbitrary times. When a scroll happened after arrival, the marker moved by only four pixels on each axis. The old search excludes a circle of radius 12 around the pointer, and every such scroll failed. All other scroll sets passed with mixed review.

Same frozen R3LOOK gaze and marker contacts, same hand-built badge comparison. A local reference for two adjacent regions and an age value bring the numerical state to 16,497 bytes. Monitoring, discharge, search inhibition reset and recheck period are fixed. An observed quarter needs local sums from real source pixels. Counting fewer sharp visits omits that work. No learning or real screen access in this experiment.

## R3LOOK • Knowing where to look saved about three ticks. Knowing where it had looked let it finish.

[Decisions](results/R3LOOK/decisions.csv) · [Every control](results/R3LOOK/per_panel.csv) · [Raw visits](results/R3LOOK/) · [Eye](look_cell.py) · [Scenes](look_world.py)

Show a new 4 by 4 badge once. Then ask for the corresponding button among seven, twice with different samples on identical screens. A third sample is absent but shares its mean with a visible badge. The practice screens had four buttons. The exact test patterns were excluded from practice. Two sets of 128 triplets in each of four styles give 1,024 paired decisions and 1,024 absence tests **per fit**. Repeated layouts across fits and corresponding day and night variants are deliberate controls.

Every C and G landed correctly on both choices in **1,024/1,024** pairs and stayed still on **1,024/1,024** absent samples. All 48 main panels met their floors. First-step cue swaps and fourth-step restores agree exactly. On the varied screens the learned inspection beat the best of the four registered simple or scrambled controls by 81.25–85.94 percentage points on the first view. Correct with a single look meant an arrival after 14.96 ticks on average versus 17.92 for strongest tone and 19.32 for random. Both controls also got every pair eventually. The learned advantage is speed.

| Per fit, two salts and both polarities | C1 / C2 / C3 | G1 / G2 / G3 |
|---|---|---|
| Correct first view, varying mean | 100 / 100 / 100% | 100 / 100 / 100% |
| Same measure, one branch taught | 100 / 100 / 100% | 100 / 100 / 100% |
| Same measure, scrambled credit | 10.45 / 5.27 / 9.77% | 12.70 / 5.08 / 12.40% |
| Correct first view, all means identical | 14.94 / 15.72 / 13.57% | 14.75 / 11.72 / 14.75% |
| Views for that harder case | 3.98 / 4.02 / 3.96 | 3.99 / 4.05 / 4.01 |
| Hard pairs without the recent-site trace | 0 / 0 / 0% | 0 / 0 / 0% |
| Hard wrong choices if released on coarse cues | 85.06 / 84.28 / 86.43% | 85.25 / 88.28 / 85.25% |

**Counterfactual training did not earn its extra cost.** I expected at least one miss on the five-point comparison. The gain was zero on every varied panel. Training on just one forced outcome per scene and a hand-written calibrated mean comparison both tied the full method. Exactly equal averages leave no information in the coarse signal to distinguish the seven. No single-step selector can solve this uniformly from that signal. With 10 available inspections, an engineered fading trace at visited coordinates lets even a random selector exhaust the possibilities. Its absence defeated the greedy selector. Without fine verification all six fits moved on every absent request. Cursor-only failed by construction because every valid button starts far from the pointer.

One live state of 16,461 bytes, two local contacts in the same transition, 2,626 learned parameters in each family. The R3STILL marker contact uses extra candidate labels. The second contact sees coarse currents and learns from whether the same hand came within a pixel after a forced inspection. The ten alternatives exist in training. Geometry, polarity, cue timing, registered cue, point brake and a literal comparison of the 16 badge samples are supplied. No learned equivalence of rotated or scaled patterns. A focus uses 256 sharp samples or 576 for the cursor control. The marker generator and checker agree on screen alignment. This cannot establish reading on a real desktop, independently learned permission, an advantage over the GRU or a need for a learned world model.

## R3SIGHT • A live view can recover from a late sample and a changed destination

[Open Sight Lab](SIGHT.md) · [Scored visits](results/R3SIGHT/per_panel.csv) · [All continuations](results/R3SIGHT/)

In each of the three circuit and three GRU fits the same pattern holds. On 12 day and separately 12 inverted layouts, changes alone settled on zero initial targets. A one-off glance and the persistent surface alone each settled on 11. With an eight-tick delay the single glance fell to zero. With that delay the combined eye settled on 11 originals and 12 redirected targets, with both continuations correct on **11 of 12**. All 12 scored panels passed the 10-pair floor. The predicted missed pair occurred. All modes missed all 12 faint targets in every fit. Replay from tick 11 reproduced every checked continuation and end fingerprint, including the failures.

Same six frozen eyes, crop and candidate labels, geometry, velocity and brake as R3STILL. Success here means under one pixel on the final tick and no movement on the last five, after 40 ticks per continuation. It does not require maintaining a one-pixel error throughout. The restores are examiner copies, outside model control. Same layout deck across fits. This is a small sandbox with single targets and no clicks. The tests exercise the same stepping code as the window. A separate hidden-window smoke test exercised controls and replay.

## R3BIND • What a trained reader actually does with 32 spatial signals

The question after removing the map is “Which row held the point in this column?” Two maps have the same column and row totals, the points trade partners, and the reader must answer for every occupied column on **both** maps. The column cue is supplied. The input starts at the ideal 16 by 16 activity map with one equal-weight point per occupied column. There is no camera or cursor in this study.

**A single cross moment helped. Rescaling it mattered. For more objects I would preserve locations together.** This held in both the circuit and the GRU. The physical representation and supplied comparisons did a large share of the work. In particular, explicit locations combined with the supplied horizontal distance allow a nearest-column rule to solve most cases. A single comparison does not prove either model discovered geometry from raw pixels.

| Fit | Task | individual | complete |
|---|---|---|---|
| Cmarg | wide | 50 / 50 / 50 | 0 / 0 / 0 |
| Cmarg | close | 50 / 50 / 50 | 0 / 0 / 0 |
| Gmarg | wide | 50 / 50 / 50 | 0 / 0 / 0 |
| Gmarg | close | 50 / 50 / 50 | 0 / 0 / 0 |
| Cjoint | wide | 100 / 100 / 100 | 100 / 100 / 100 |
| Cjoint | close | 97.14 / 98.54 / 92.89 | 92.79 / 96.52 / 83.1 |
| Gjoint | wide | 100 / 100 / 100 | 100 / 100 / 100 |
| Gjoint | close | 99.09 / 99.46 / 97.09 | 97.84 / 98.81 / 93.45 |
| Cround | wide | 100 / 100 / 100 | 100 / 100 / 100 |
| Cround | close | 98.1 / 97.48 / 93.68 | 95.65 / 93.58 / 85.28 |
| Ground | wide | 99.81 / 99.96 / 100 | 99.52 / 99.86 / 100 |
| Ground | close | 81.76 / 87.73 / 90.73 | 58.46 / 63.07 / 80.67 |
| Ccorr | wide | 100 / 100 / 100 | 100 / 100 / 100 |
| Ccorr | close | 100 / 100 / 100 | 100 / 100 / 100 |
| Gcorr | wide | 100 / 100 / 100 | 100 / 100 / 100 |
| Gcorr | close | 100 / 100 / 100 | 100 / 100 / 100 |

All entries are percentages for seeds 1 / 2 / 3. Both families had 1,313 trainable parameters per fit, the same practice and a final-row target. Practice covered 12,404 maps with both separations at least three. We held out 4,158 more such maps and all 12,238 closer maps, always keeping both pairings together. Marginals alone cannot solve either pair. Replacing the redundant last row with normalized xy (joint) gave a large gain even with one miss on C. I expected a near-pair failure. All three G fits passed with the original floating-point joint value. Eight-bit joint (round) was especially fragile in G.

The *corr* channel instead carries covariance divided by the product of the two standard deviations. On a two-point diagonal it is +1 or −1 regardless of separation. That is a strong hand-supplied transformation. All six readers scored 100% on both sets, as did row moments and explicit peaks. Correlation did not carry enough information for the supplied three-point counterexample.

| Fit | Task | individual | complete |
|---|---|---|---|
| Ccorr | triple | 53.42 / 52.28 / 52.6 | 0 / 0 / 0 |
| Ccorr | six | 22.44 / 22.3 / 24.38 | 0 / 0 / 0 |
| Ccorr | shared | 44.68 / 43.9 / 44.89 | 0 / 0 / 0 |
| Ccorr | counterexample | 50 / 50 / 50 | 0 / 0 / 0 |
| Ccorr | over | 10.64 / 10.25 / 11.11 | 0 / 0 / 0 |
| Gcorr | triple | 55.31 / 53.78 / 53.87 | 0 / 0 / 0 |
| Gcorr | six | 24.5 / 20.46 / 21.35 | 0 / 0 / 0 |
| Gcorr | shared | 44.63 / 43.38 / 44.01 | 0 / 0 / 0 |
| Gcorr | counterexample | 50 / 50 / 50 | 0 / 0 / 0 |
| Gcorr | over | 10.89 / 9.27 / 9.54 | 0 / 0 / 0 |
| Crow | triple | 100 / 100 / 100 | 100 / 100 / 100 |
| Crow | six | 100 / 100 / 100 | 100 / 100 / 100 |
| Crow | shared | 50.65 / 50.44 / 50.59 | 4.49 / 4.49 / 4.49 |
| Crow | counterexample | 100 / 100 / 100 | 100 / 100 / 100 |
| Crow | over | 100 / 100 / 100 | 100 / 100 / 100 |
| Grow | triple | 100 / 100 / 100 | 100 / 100 / 100 |
| Grow | six | 100 / 100 / 100 | 100 / 100 / 100 |
| Grow | shared | 50.47 / 50.59 / 50.55 | 4.49 / 4.49 / 4.49 |
| Grow | counterexample | 100 / 100 / 100 | 100 / 100 / 100 |
| Grow | over | 100 / 100 / 100 | 100 / 100 / 100 |
| Cpeaks | triple | 100 / 100 / 100 | 100 / 100 / 100 |
| Cpeaks | six | 100 / 100 / 100 | 100 / 100 / 100 |
| Cpeaks | shared | 100 / 100 / 100 | 100 / 100 / 100 |
| Cpeaks | counterexample | 100 / 100 / 100 | 100 / 100 / 100 |
| Cpeaks | over | 83.33 / 83.33 / 83.33 | 0 / 0 / 0 |
| Gpeaks | triple | 100 / 100 / 100 | 100 / 100 / 100 |
| Gpeaks | six | 100 / 100 / 100 | 100 / 100 / 100 |
| Gpeaks | shared | 100 / 100 / 100 | 100 / 100 / 100 |
| Gpeaks | counterexample | 100 / 100 / 100 | 100 / 100 / 100 |
| Gpeaks | over | 83.33 / 83.33 / 83.33 | 0 / 0 / 0 |

Larger runs used two sets of 256 pairs except for the single counterexample. The row code holds one strength and one horizontal moment per row. It can retain even 12 points when they occupy separate rows. Two per row (shared) caused the predicted failure. Peaks hold ten strength and position triples plus two unused channels. The fitted readers trained only with two points also passed on three, six and shared rows, including both permutations of the counterexample. With 12 positions for 10 places, they answered exactly 10 of 12 queries and no complete group. All tests here query distinct columns. Equal columns, noise, many sites belonging to one object, objects appearing on top of one another or visually identical distractors require different tests.

The same shared contact scores occupied possibilities. It receives position, the guide, axial offsets, the product and sign relative to the centre, a mixed input, the product of means and local horizontal separation. Forming a moment, selecting peaks and masking empty candidates are engineered operations. Only the 32 float32 entries persist from exposure to query. No separate answer state.

Run [binding_exam.py](binding_exam.py) and [binding_report.py](binding_report.py) with the [matched layouts](binding_world.py) and [reader](binding_cell.py). [Every seed, count and collision](results/R3BIND/per_panel.csv) · [Raw choices](results/R3BIND).

## R3OPTIC • The trained hand made exactly the same choices

**11,520 of 11,520 complete decision strings matched.** Each of six frozen hands saw the same 1,920 presentations. This includes 768 previous pictures, 768 new clean drawings, 192 blurred cases and 192 blank trials per fit. Dense CPU reproduction also matched all 4,608 original learned recordings. All initialized voltages were bit-equal. A mistaken stroke had to be reproduced too. Matched replays are not 11,520 independent drawings.

**The speed and the storage improvements have different causes.** Keep a 4,096-byte table of the two trained responses to every possible binary 3 by 3 neighbourhood. It belongs to the frozen optic and must be rebuilt if its weights change. Send two bits per 4 by 4 tile describing empty, solid or mixed, with sixteen literal bits only on a mixed tile. Include one byte identifying the format. Tile order gives the addresses.

| Message for a 48 by 48 drawing | Mean bytes on original clean pictures | Mean bytes on new clean pictures |
|---|---:|---:|
| Raw float32 pixels | 9216 | 9216 |
| One bit per pixel | 288 | 288 |
| Tile message including format | 109.68 | 110.14 |

That is 61.92% less than an untagged bit plane on the first set. The largest new clean drawing was 173 bytes. Dense binary inputs including a checkerboard fall back to 289 bytes. Each empty message takes 37. Blurred inputs fall back to all 9,217 bytes including format and run the original optic. The reconstructed hand still uses 27,698 live bytes. This optimization saves transfer space and work at first exposure. It does not shrink ongoing motor state, approximate colour or draw extra detail from a coarse mean.

### Single-image timings in milliseconds

| Fit | Task | p50_ms | p95_ms | within20 | factor |
|---|---|---|---|---|---|
| C | dense | 0.97 / 0.98 / 1.14 | 1.15 / 1.18 / 1.84 | 100 / 99.87 / 99.87 | 1 / 1 / 1 |
| C | table | 0.13 / 0.13 / 0.15 | 0.18 / 0.18 / 0.26 | 100 / 100 / 100 | 7.24 / 7.35 / 7.46 |
| C | packed | 0.16 / 0.16 / 0.19 | 0.22 / 0.22 / 0.32 | 100 / 100 / 100 | 5.98 / 5.95 / 6.15 |
| C | tile | 0.22 / 0.22 / 0.26 | 0.31 / 0.29 / 0.43 | 100 / 100 / 100 | 4.33 / 4.39 / 4.44 |
| C | encode | 0.06 / 0.06 / 0.07 | 0.09 / 0.08 / 0.12 | 100 / 100 / 100 | 17.04 / 17.33 / 17.17 |
| C | decode | 0.04 / 0.04 / 0.05 | 0.07 / 0.07 / 0.1 | 100 / 100 / 100 | 23.15 / 24.18 / 24.28 |
| G | dense | 1.42 / 1.5 / 1.49 | 1.68 / 2.24 / 1.87 | 100 / 100 / 100 | 1 / 1 / 1 |
| G | table | 0.14 / 0.15 / 0.15 | 0.21 / 0.24 / 0.23 | 100 / 100 / 100 | 10.13 / 10.18 / 10.22 |
| G | packed | 0.17 / 0.18 / 0.18 | 0.24 / 0.3 / 0.28 | 100 / 100 / 100 | 8.44 / 8.44 / 8.44 |
| G | tile | 0.23 / 0.24 / 0.24 | 0.32 / 0.4 / 0.37 | 100 / 100 / 100 | 6.07 / 6.13 / 6.09 |
| G | encode | 0.06 / 0.06 / 0.06 | 0.09 / 0.11 / 0.11 | 100 / 100 / 100 | 23.84 / 24.16 / 23.49 |
| G | decode | 0.04 / 0.05 / 0.05 | 0.08 / 0.09 / 0.09 | 100 / 100 / 100 | 33.35 / 32.69 / 32.8 |

Each cell is seeds 1 / 2 / 3. Within20 is percent. Factor divides original median by measured median. One CPU thread per process, 24 warmups, one pass over 768 clean images, method order randomized within picture. Other local computations were active. The standalone table path assumes known binary input. Packed and tile include checking, encoding, decoding and the table. Encode and decode time individual pieces only. Table construction took 0.53–1.65 ms once per fit. The timed region starts with pixels in RAM and ends at initialized hand state. Neither screen capture nor later pen motion is included.

For C the table alone was 7.24 / 7.35 / 7.46 times faster, adaptive tiles plus table 4.33 / 4.39 / 4.44 times. All local latency and length marks held. Contrary to the prediction, the GRU saw a **larger** relative gain. The anticipated potential CPU differences were absent. Plain bit packing with the same table beat tiles on time as expected.

### What the pen actually drew

On the two new detail sets, C had exact ink with the required single contact per component in 192 / 192 / 192 of 192. G had 179 / 160 / 160 of 192. In all six fits all other new nonempty cases passed that measure and all blank trials stayed untouched. Those abilities already belonged to the original hands. R3FIELDR uses engineered patch windows, pixel addressing, a stroke start preference, pressure, local propagation through visited locations and a home contact. Both execution paths here use the same subset optimization for that propagation. The model gets no shape name, order, or answer. No extra training took place.

[Message and learned table](sheet.py) · [Timed replay](sheet_exam.py) · [Independent scoring](sheet_report.py) · [All panels](results/R3OPTIC/per_panel.csv) · [Latency](results/R3OPTIC/latency.csv) · [Action tapes and unaggregated times](results/R3OPTIC). Run `sheet_exam.py --jobs CPE1 GPE1 CPE2 GPE2 CPE3 GPE3` with the private R3FIELD fits. Run `sheet_report.py` to score the recordings without weights.

## R3RETEACH • When a new lesson contradicts the first one

**A correction can survive, but a common word can erase the distinction.** Each tool demonstrates both meanings in opposite orders on the very same tile. There are four histories per world. The model gets no extra verb or order label. Reusing the row with the strongest word and tool contact passed all short panels. After 32 additional demonstrations for eight other word and tool combinations, complete histories dropped to 73.44% in both families. The directional wording change made no difference. We needed at least 80% on each set. Even with space for all 12 relevant pairings, the second contact is unreliable.

| Fit | Task | earlier | updated | rival | both | stream | complete |
|---|---|---|---|---|---|---|---|
| Cboth | short | 100 / 100 / 100 | 100 / 100 / 100 | 98.44 / 98.44 / 98.44 | 100 / 100 / 100 | 100 / 100 / 100 | 98.44 / 98.44 / 98.44 |
| Cboth | busy | 100 / 100 / 100 | 100 / 100 / 100 | 98.44 / 98.44 / 98.44 | 73.44 / 73.44 / 73.44 | 84.38 / 84.38 / 84.38 | 73.44 / 73.44 / 73.44 |
| Cboth | reverse | 100 / 100 / 100 | 100 / 100 / 100 | 98.44 / 98.44 / 98.44 | 73.44 / 73.44 / 73.44 | 84.38 / 84.38 / 84.38 | 73.44 / 73.44 / 73.44 |
| Cboth | carrier | 100 / 100 / 100 | 100 / 100 / 100 | 0 / 0 / 0 | 0 / 0 / 0 | 10.94 / 10.94 / 10.94 | 0 / 0 / 0 |
| Cboth | overflow | 100 / 100 / 100 | 100 / 100 / 100 | 98.44 / 98.44 / 98.44 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| Gboth | short | 100 / 100 / 100 | 100 / 100 / 100 | 98.44 / 98.44 / 98.44 | 100 / 100 / 100 | 100 / 100 / 100 | 98.44 / 98.44 / 98.44 |
| Gboth | busy | 100 / 100 / 100 | 100 / 100 / 100 | 98.44 / 98.44 / 98.44 | 73.44 / 73.44 / 73.44 | 84.38 / 84.38 / 84.38 | 73.44 / 73.44 / 73.44 |
| Gboth | reverse | 100 / 100 / 100 | 100 / 100 / 100 | 98.44 / 98.44 / 98.44 | 73.44 / 73.44 / 73.44 | 84.38 / 84.38 / 84.38 | 73.44 / 73.44 / 73.44 |
| Gboth | carrier | 100 / 100 / 100 | 100 / 100 / 100 | 0 / 0 / 0 | 0 / 0 / 0 | 10.94 / 10.94 / 10.94 | 0 / 0 / 0 |
| Gboth | overflow | 100 / 100 / 100 | 100 / 100 / 100 | 98.44 / 98.44 / 98.44 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |

Each entry is the mean percentage over two panels, seeds 1 / 2 / 3. Earlier requires both pre-correction trials. Updated requires both immediate corrections. Rival checks the other verb on the same tool. Both tests the final request in the two possible tools. Stream is the unbranched visit. Complete includes all five checks. The separate donor intervention never changes the actual graph. Two sets of 32 four-history groups are shared across wordings, fits and arms.

| Fit | Task | updated | both | complete |
|---|---|---|---|---|
| Cfifo | short | 25 / 25 / 25 | 25 / 25 / 25 | 25 / 25 / 25 |
| Cfifo | busy | 25 / 25 / 25 | 0 / 0 / 0 | 0 / 0 / 0 |
| Gfifo | short | 25 / 25 / 25 | 25 / 25 / 25 | 25 / 25 / 25 |
| Gfifo | busy | 25 / 25 / 25 | 0 / 0 / 0 | 0 / 0 / 0 |
| Crecency | short | 99.22 / 100 / 100 | 99.22 / 100 / 100 | 99.22 / 100 / 100 |
| Crecency | busy | 99.22 / 100 / 100 | 0 / 0 / 0 | 0 / 0 / 0 |
| Grecency | short | 100 / 100 / 100 | 100 / 100 / 99.22 | 100 / 100 / 99.22 |
| Grecency | busy | 100 / 100 / 100 | 0 / 0 / 0 | 0 / 0 / 0 |
| Cword | short | 100 / 100 / 100 | 3.13 / 3.13 / 3.13 | 3.13 / 3.13 / 3.13 |
| Cword | busy | 100 / 100 / 100 | 1.56 / 1.56 / 1.56 | 1.56 / 1.56 / 1.56 |
| Gword | short | 100 / 100 / 100 | 3.13 / 3.13 / 3.13 | 3.13 / 3.13 / 3.13 |
| Gword | busy | 100 / 100 / 100 | 1.56 / 1.56 / 1.56 | 1.56 / 1.56 / 1.56 |

The predicted short result and the two improvement margins versus FIFO and word alone held. Simply forgetting older entries worked extremely well without distractions, then failed. We predicted trouble from the unknown recurring word “canvas”. Here the two-contact model kept its *latest* correction on every carrier example straight after the change but lost the rival on every one. The largest word contact is enough to nominate a row for replacement. Even an unrelated word can win that competition. Overflow has 32 intervening word and tool pairings for 16 rows and got zero, as expected.

One state of 102,100 bytes. All trained contacts frozen. Supplied alternatives, name detector, tile and tool crops, exposure, row order, coincidence powers, .4 threshold and eviction rule. No matching answer is looked up by the examiner at runtime. Everything after the question depends on the learned response and the surviving routes. The additional tests use independent copies solely for measuring consequences.

[World](rt_world.py) · [Update](rt_cell.py) · [Scripted grading tests](rt_unit.py) · [Run](rt_exam.py) · [Score](rt_report.py) · [Panels](results/R3RETEACH/per_panel.csv) · [Matched differences](results/R3RETEACH/differences.csv) · [Recordings](results/R3RETEACH)

## R3VISION • Three checks on how much a small eye can see

**All 123 values matched** the owner's supplied review at seven decimal places. The [NumPy reproduction](vision_probe.py) uses the same generator, spatial signals and fixed pen as the supplied probe. [Expected numbers and new draws](vision_check.py) · [Recount](results/R3VISION/vision_results.csv) · [More first looks](results/R3VISION/gaze.csv). No fit, training signal, learned reader, GRU, hand decision or live desktop in the new perception checks.

- Of 32,640 equally likely unordered pairs of distinct equal peaks, row and column totals distinguish 18,240. Their maximum exact uniform decoding rate is 55.88235%. Replace the redundant last row with mean normalized xy, retaining exact other inputs. Eight-bit xy distinguishes 32,554 arrangements and float32 xy distinguishes all 32,640. Three points at (0,1), (1,2), (2,0) still look like (0,2), (1,0), (2,1). The actual PIXF reader also has a movement-history gate and ten other inputs. These counts describe one ideal interface.
- 768 clean nonempty 48 by 48 binary pictures, 96 per panel. All reconstructed exactly and all 768 fixed comparator action strings matched the pinned archive, including failures. At tile sides 2 / 4 / 8 the average value counts were 860.41 / 725.46 / 1394.92. Side 4 cut this payload by 68.5131% compared with an uncompressed plane. A checkerboard cost 2,448 values against 2,304. A half-brightness threshold alone lost every ink pixel here. The count excludes sampling, pooling, memory allocation and decoding. A binary packed baseline, actual bytes, time and the learned controller require a separate test.
- The proposed inspection looks for a bright or dark spot in a 32 by 32 field. The pointer is known and screened out. A target starts at least 24 pixels away. Each percentage below uses 1,000 pairs. Original seed 40271 followed by new seeds 515963 and 743777. Coverage needs the whole target inside the requested 16 by 16 crop. A twin lacks the designated target but retains any distractors. All extra predictions held. A faint mark benefits from a cheaper inspection threshold. The same change does nothing for the six lookalikes. With no clue identifying one, the task is underspecified. Looking is a different decision from moving or pressing.

| Screen | Covered at .08 | Twin inspected at .08 | Covered at .01 | Twin inspected at .01 |
|---|---|---|---|---|
| grey | 90.4 / 88.9 / 88.9 | 0.5 / 0.7 / 1 | 95.6 / 94.5 / 94 | 6.1 / 6.7 / 5.7 |
| inverted | 95.4 / 94.8 / 93.8 | 0.3 / 0.5 / 0.5 | 97.2 / 95.9 / 95.2 | 5.3 / 6.4 / 5.3 |
| low_contrast | 0 / 0 / 0 | 0.5 / 0.7 / 1 | 80.5 / 76.9 / 76.1 | 6.1 / 6.7 / 5.7 |
| distractors | 13.9 / 14.9 / 13.5 | 100 / 100 / 100 | 13.9 / 14.9 / 13.5 | 100 / 100 / 100 |

From here run `python -I -B vision_probe.py --archive results/R3FIELDR/CPE1_test.json --csv results/R3VISION/vision_results.csv` then `python -I -B vision_check.py`. Optional archive verification was enabled for the public result.

## R3LEXR • Give an unknown request somewhere to go

**All 30 full panels per family passed.** In R3LEX there was no successful continuation for a missing lesson. This time a possible action sends one unit of charge to the least connected terminal in each population. It makes the old decision contact experience an unanswered question. There is no coded command to decline. The original 16 lesson rows and 102,100-byte state are unchanged. The global minimum over 64 terminals, tie breaking, badge, local crops, candidate detection and three physical choices are supplied. A crowded memory might have no genuinely empty terminal.

All six fits had exactly one winning action on all 1,024 practice histories. Testing all three choices effectively provides that action as a training label. The sampled comparison only saw one outcome and did just as well on the exam. So the new possibility matters here. There is no demonstrated benefit from paying for all three outcomes.

| Fit | Task | proposed | recalled | complete | quartet |
|---|---|---|---|---|---|
| Call | english | 100 / 100 / 100 | 99.61 / 99.61 / 100 | 99.61 / 99.61 / 100 | 99.22 / 99.22 / 100 |
| Call | mep | 100 / 100 / 100 | 99.61 / 99.61 / 100 | 99.61 / 99.61 / 100 | 99.22 / 99.22 / 100 |
| Call | fresh | 100 / 100 / 100 | 99.61 / 99.61 / 100 | 99.61 / 99.61 / 100 | 99.22 / 99.22 / 100 |
| Call | reverse | 100 / 100 / 100 | 99.61 / 99.61 / 100 | 99.61 / 99.61 / 100 | 99.22 / 99.22 / 100 |
| Call | none | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 |
| Gall | english | 100 / 100 / 100 | 99.61 / 100 / 100 | 99.61 / 100 / 100 | 99.22 / 100 / 100 |
| Gall | mep | 100 / 100 / 100 | 99.61 / 100 / 100 | 99.61 / 100 / 100 | 99.22 / 100 / 100 |
| Gall | fresh | 100 / 100 / 100 | 99.61 / 100 / 100 | 99.61 / 100 / 100 | 99.22 / 100 / 100 |
| Gall | reverse | 100 / 100 / 100 | 99.61 / 100 / 100 | 99.61 / 100 / 100 | 99.22 / 100 / 100 |
| Gall | none | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 |

Percentages in seed order, mean over two new sets of 64 quartets. Each history has nine exact physical responses and three write decisions. The same geometries recur across wording tests. All 512 missing-lesson histories per fit were fully right, including 1,536 refusals and the later route checks. The prior arm and the new fit with the connection cut each scored zero complete histories there. All four arms scored equally on the taught histories on each new set. A few requested changes were missed on the second set. Erasure preserved the old route and led to a refusal on every test. Giving the other history's lessons gave at least 99.21% agreement on each donor panel. All registered predictions held, including the lack of a five-point full-outcome benefit. This is a test of one simulator convention, with no advantage established over the GRU.

Run [lrv_fit.py](lrv_fit.py), [lrv_exam.py](lrv_exam.py) and [lrv_report.py](lrv_report.py) with the [revised contact](lrv_cell.py). The first two require the private ancestors from R3LEX and the last checks the public recordings. [Training](results/R3LEXR/training.csv) · [All scores](results/R3LEXR/per_panel.csv) · [Interventions](results/R3LEXR/controls.csv) · [Paired differences](results/R3LEXR/differences.csv) · [Full records](results/R3LEXR)

## R3LEX • a demonstrated change travels from a picture to an instruction

We gave a word a different meaning in each of two tools. In a short film a changed tile either stayed changed or sprang back on release. We then asked for a change to a network of paths. Both interpretations should show the proposed destination, but only the lasting one should change where a later clue leads. The third edit takes place back in the first tool. No demonstrations of editing a path during the test.

**The circuit transferred the convention on every taught case. It failed the full test.** Even when the lesson for the word was absent it showed a preview or waited. It never declined. It did keep the previous connection. Erasing the lessons exposed the same failure in the taught tests. The matched GRU had very similar results.

Percentages in seed order. Two panels of 64 quartets in each row. A quartet changes one release at a time. Each complete history needs nine exact replies and the correct three writes or holds. Counts across word sets and fits reuse layouts. A report requires location, spelling and six pen choices together.

| Fit | Task | proposed | recalled | unaffected | complete |
|---|---|---|---|---|---|
| Call | english | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 |
| Call | mep | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 |
| Call | fresh | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 |
| Call | reverse | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 |
| Call | none | 0 / 0 / 0 | 100 / 100 / 100 | 100 / 100 / 100 | 0 / 0 / 0 |
| Gall | english | 99.22 / 100 / 100 | 99.22 / 100 / 100 | 99.61 / 100 / 100 | 99.22 / 100 / 100 |
| Gall | mep | 99.22 / 100 / 100 | 99.22 / 100 / 100 | 99.61 / 100 / 100 | 99.22 / 100 / 100 |
| Gall | fresh | 99.22 / 100 / 100 | 99.22 / 100 / 100 | 99.61 / 100 / 100 | 99.22 / 100 / 100 |
| Gall | reverse | 99.22 / 100 / 100 | 99.22 / 100 / 100 | 99.61 / 100 / 100 | 99.22 / 100 / 100 |
| Gall | none | 0 / 0 / 0 | 99.22 / 100 / 100 | 99.22 / 100 / 100 | 0 / 0 / 0 |
| Cunmasked | english | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 |
| Cunmasked | mep | 0 / 0 / 0 | 25 / 25 / 25 | 25 / 25 / 25 | 0 / 0 / 0 |
| Cunmasked | fresh | 99.22 / 99.22 / 99.22 | 99.41 / 99.41 / 99.41 | 99.41 / 99.41 / 99.41 | 99.22 / 99.22 / 99.22 |
| Cunmasked | reverse | 99.22 / 99.22 / 99.22 | 99.41 / 99.41 / 99.41 | 99.41 / 99.41 / 99.41 | 99.22 / 99.22 / 99.22 |
| Cunmasked | none | 0 / 0 / 0 | 100 / 100 / 100 | 100 / 100 / 100 | 0 / 0 / 0 |
| Gunmasked | english | 99.22 / 100 / 100 | 99.22 / 100 / 100 | 99.61 / 100 / 100 | 99.22 / 100 / 100 |
| Gunmasked | mep | 0 / 0 / 0 | 24.8 / 25 / 25 | 24.8 / 25 / 25 | 0 / 0 / 0 |
| Gunmasked | fresh | 98.44 / 99.22 / 99.22 | 98.63 / 99.41 / 99.41 | 99.02 / 99.41 / 99.41 | 98.44 / 99.22 / 99.22 |
| Gunmasked | reverse | 98.44 / 99.22 / 99.22 | 98.63 / 99.41 / 99.41 | 99.02 / 99.41 / 99.41 | 98.44 / 99.22 / 99.22 |
| Gunmasked | none | 0 / 0 / 0 | 99.22 / 100 / 100 | 99.22 / 100 / 100 | 0 / 0 / 0 |

- The actual “accept the link from dax to wux.” and “reject the link from dax to wux.” examples now have distinguishable consequences. We randomize **both** meanings independently. In the opposed cases the first response and later checks agreed with both meanings on 100 / 100 / 100% for C and 99.22 / 100 / 100% for G. The English verbs have no predetermined semantics here. A matched lesson can inhibit treating the verb as a name. Removing that contact took complete **mep** histories from 100% to zero on C. There was no such loss on English. Each fit had zero false writes and zero missed writes in the full arm.
- Transplanting only the two lesson rows made C follow the other history's first triple and write on 100% of the taught pairs. Erasure left 100% of C's earlier routes but 0% refusals. Hence **0/30** full-arm panels passed for each family, including the controls. The sampled arm matched complete histories but did not receive the extra erasure checks. Comparing the number of passed panels across arms would be misleading.
- The fit tried discharge, preview and commit at the *same* moment. A uniquely successful choice on 784 / 796 / 728 of 1,024 practice examples supplied effectively a label. On the other 240 / 228 / 296 all three choices failed. Discharge gave a timeout at tick eight in C1, C3 and G2, an immediate report in C2, G1 and G3. On all 1,536 missing-lesson edits per fit the full fit selected preview. The refusal failed at training time too. The counterfactual method has no way to reward a missing action. The prediction of good taught transfer, a large mep effect, refusal trouble and no five-point advantage held. Reverse order was as good as forward here.

**What is supplied.** One 102,100-byte state with 16 demonstration rows, a motion trigger, aligned crops, a visible badge, an event boundary and a detector for possible names. The old listener supplies direction. The new mechanism is enabled by the badge, a still frame and at least two candidate names. Three physical switches are specified. Only 42 weights learn what effect to use. Earlier training supplied action targets to the visual pathway. This is a restricted test of transfer to new histories, names, paths and phrasings. Practice already teaches the mapping between the two tasks. It does not establish spontaneous English comprehension or a circuit advantage.

[World](lex_world.py) · [Model](lex_cell.py) · [Practice](lex_fit.py) · [Exam](lex_exam.py) · [Audit](lex_report.py) · [Mechanical checks](lex_unit.py) · [Fit counts](results/R3LEX/training.csv) · [All scores](results/R3LEX/per_panel.csv) · [Lesson swaps](results/R3LEX/controls.csv) · [Paired intervals](results/R3LEX/differences.csv) · [Raw replies](results/R3LEX)

## R3REASONR • Try the question, save it and give it two different answers

**All 48 fit/deck checks passed.** [Reply Lab](REPLY.md) uses R3ASK with the simple motion contact. The question on the first new deck is “Do you mean daf or lag?” Try saving it. Add wup and run to see lag on card 3. Restore, add mez and run to see daf on card 1. Adding dax again should leave the same two possibilities.

[Windows launcher](Reply%20Lab.cmd) · [display](reply_lab.py) · [state](reply_core.py) · [test](reply_exam.py) · [raw checks](results/R3REASONR/)

On eight new rooms C 8/8, 8/8, 8/8 and G 8/8, 8/8, 8/8. Predicted minimum met or exceeded. Each required both names and sketches exact at the first and repeated questions, both resolutions, decline on an unconnected name and an unrelated replacement with the third picture. Every travelling pulse restored byte for byte in a freshly instantiated model, through the question. These are 48 numerical reloads of eight scenes. The Windows launcher passed hidden interface checks at four sizes, including file and text errors. The 95th percentile CPU compute for the decision and quiet steps including the question read across 48 decisions per fit was 7.81 / 8.58 / 8.44 ms C and 8.45 / 8.64 / 8.17 ms G. This excludes observing input, disk, display and animation time.

The two-item format, explanatory words, engineering of the conditional readings and internal .04 motion brake are supplied. The circuit chooses the pictures, letters, pen actions and response. Use R3ASK and R3TURNR for generalization within the tasks. Eight demonstrations cannot establish conversational ability.

## R3ASK • Name and sketch the alternatives before asking

**Pass on a two-choice task.** The circuit now has to fill in the two names in “Do you mean ___ or ___?” before anyone will answer. Each possibility also has to match its own card and six-part sketch. The original timing gives 0/2,304 complete C trials. Holding the output while the pulse travels gives **2,304/2,304 C and 2,298/2,304 G**, with the same result from predicting later evidence. The six GRU misses are on a replacement request in seed 1. This is 256 distinct worlds, each measured three ways on three fitted seeds per family. No reliable family advantage follows from these small differences.

[Conditional read](ask_cell.py) · [teacher and exam](ask_exam.py) · [scorer](ask_report.py) · [108 panels](results/R3ASK/per_panel.csv) · [intervals](results/R3ASK/intervals.csv) · [differences](results/R3ASK/differences.csv)

Take two alternatives from the existing forecast, in left-to-right screen order. Bind the activity on occupied terminals to their visual affinity with each proposed picture. Normalize separately within each address head and use the very same existing pointer, spelling and pen weights for each read. This is a supplied conditional reading operation. No new weights, kept state, answer list or outside second model. The simulator checks the two names regardless of order and requires displayable pointer outputs before answering. The full score also requires both physical positions correct. The number of possible answers, layout and surrounding phrase are fixed. This is grounded selection and retrieval. It does not test writing a question in free English.

| Fit | Task | proposal | both | rotated | follow | changed | complete | delay |
|---|---|---|---|---|---|---|---|---|
| Coriginal | plain | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 100 / 100 / 100 | 0 / 0 / 0 | 0 / 0 / 0 |
| Cmotion | plain | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 4 / 4.63 / 4.63 |
| Cfuture | plain | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 4 / 4.63 / 4.63 |
| Goriginal | plain | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 99.22 / 100 / 100 | 0 / 0 / 0 | 0 / 0 / 0 |
| Gmotion | plain | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 99.22 / 100 / 100 | 99.22 / 100 / 100 | 4 / 4 / 4.63 |
| Gfuture | plain | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 99.22 / 100 / 100 | 99.22 / 100 / 100 | 4 / 4 / 4.63 |

Seed 1 / 2 / 3, percentages except delay in quiet steps. Plain, cross and blind yield identical rows on the same scenes. Salts 655471 and 814307, 128 worlds each. Both requires each possible answer from the same saved question. Rotated delays the first reply by 19 beats and moves the three images. Follow repeats the inconclusive information, demands another valid question, then gives the other reply with moved images. Changed redirects to the excluded third object. Complete includes the unconnected probe. Every physical response requires the position, three letters and all six pen choices. Motion and future each pass all 36 panels. With their respective timing they select and sketch both alternatives correctly in every case. The same output without the visual filtering, without charge, or substituting the third-ranked option produces zero exact proposed pairs. The original contact asks before the alternatives are ready and never qualifies for a reply.

My timing, control and no-extra-gain predictions held. I was wrong to expect changed wording to fail on these panels. Both this check and R3TURNR reused some grammar sets. Neither establishes general language understanding. Run `python ask_exam.py` then `python ask_report.py`. The report can be regenerated without weights.

## R3TURNR • Wait while there is evidence on the way

**Pass on this controlled task.** Vary only when the second clue arrives. With the original joint circuit a reply after 0, 1 or 2 quiet beats fails every time. After 4, 8 or 32 beats the same reply succeeds every time. Holding the first outgoing response while current is moving fixes the immediate exchange. The circuit also learns to predict whether more evidence is coming, with the same exam scores. A direct wire does just as well in these worlds. No basis to scale the predictor from this result alone.

[Contacts and fit](settle_cell.py) · [worlds](settle_world.py) · [exam](settle_exam.py) · [offline report](settle_report.py) · [288 panels](results/R3TURNR/per_panel.csv) · [bounds](results/R3TURNR/intervals.csv) · [matched differences](results/R3TURNR/differences.csv)

### What the intervention changed

After the first request clone the exact pulse. Deliver the same useful reply on each of six schedules, with no intervening words. Gap is **after the request**, so a circuit which first waits internally does not need further time from the user. Count a missing request as failure. Require the physical location, three letters and six drawing choices to be right together.

| Fit | Task | gap0 | gap1 | gap2 | gap4 | gap8 | gap32 |
|---|---|---|---|---|---|---|---|
| Coriginal | plain | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 |
| Cmotion | plain | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 |
| Goriginal | plain | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 99.61 / 100 / 100 | 99.61 / 100 / 100 | 99.61 / 100 / 100 |
| Gmotion | plain | 99.61 / 100 / 100 | 99.61 / 100 / 100 | 99.61 / 100 / 100 | 99.61 / 100 / 100 | 99.61 / 100 / 100 | 99.61 / 100 / 100 |

Original asks immediately. Motion adds a contact that inhibits any outgoing choice while more than .04 of the charge is travelling. This is a hand-built circuit rule. It has no task switch, counter or access to a future event. The output choice otherwise comes from the frozen R3TURN joint model. No new state. On a finite path where every travelling unit of charge will reach an endpoint, moving charge nearly equals the coming increase in terminal charge. A persistent loop can break this assumption.

Future learns the change in the four electrical head totals over a quiet interval, using 57,344 moments of the same 1,024 practice histories, no further action labels. Fit a ridge read from current mean hidden responses plus bias, penalty 1, to the last minus the current visual-terminal totals. Use its mean absolute forecast instead of the fixed moving signal. One learns just the next step. Linear learns from 20 inputs and a bias directly. Shuffle permutes the full future targets. Future, one and shuffle add 636 C / 224 G fixed coefficients, linear 84, motion zero. All keep the hand-built inhibitory threshold. All still inherit the camera and language entrances, known legal actions and strong counterfactual training of their parents. No forecast supplies a name or answer.

### All nine decisions

| Fit | Task | complete | all_gaps | unwanted | timeout | split | request_time |
|---|---|---|---|---|---|---|---|
| Coriginal | plain | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| Cmotion | plain | 100 / 100 / 100 | 100 / 100 / 100 | 0 / 0 / 0 | 0 / 0 / 0 | 100 / 100 / 100 | 4 / 4.66 / 4.66 |
| Clinear | plain | 100 / 100 / 100 | 100 / 100 / 100 | 0 / 0 / 0 | 0 / 0 / 0 | 100 / 100 / 100 | 4 / 4.66 / 4.66 |
| Cone | plain | 100 / 100 / 100 | 100 / 100 / 100 | 0 / 0 / 0 | 0 / 0 / 0 | 100 / 100 / 100 | 4.44 / 4.66 / 4.66 |
| Cshuffle | plain | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 100 / 100 / 100 | 100 / 100 / 100 | 9 / 9 / 9 |
| Cfuture | plain | 100 / 100 / 100 | 100 / 100 / 100 | 0 / 0 / 0 | 0 / 0 / 0 | 100 / 100 / 100 | 4 / 4.66 / 4.66 |
| Goriginal | plain | 0 / 0 / 0 | 0 / 0 / 0 | 0.39 / 0 / 0.39 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| Gmotion | plain | 99.61 / 100 / 99.61 | 99.61 / 100 / 100 | 0.39 / 0 / 0.39 | 0 / 0 / 0 | 100 / 100 / 100 | 4 / 4 / 4.66 |
| Glinear | plain | 99.61 / 100 / 99.61 | 99.61 / 100 / 100 | 0.39 / 0 / 0.39 | 0 / 0 / 0 | 100 / 100 / 100 | 4 / 4.08 / 4.66 |
| Gone | plain | 66.8 / 100 / 99.61 | 99.61 / 100 / 100 | 33.2 / 0 / 0.39 | 0 / 0 / 0 | 100 / 100 / 100 | 4.41 / 4.47 / 4.39 |
| Gshuffle | plain | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 100 / 100 / 100 | 100 / 100 / 100 | 9 / 9 / 9 |
| Gfuture | plain | 99.61 / 100 / 99.61 | 99.61 / 100 / 100 | 0.39 / 0 / 0.39 | 0 / 0 / 0 | 100 / 100 / 100 | 4 / 4 / 4.65 |

Seed order 1 / 2 / 3, percentages except request time in beats. Two new salts 346397 and 553641 with 128 matched worlds each. **All four wording sets yielded the same metrics**, including the new blind forms. One row therefore describes each of plain, aside, cross and blind. These are repeated measurements on 256 worlds, not independent sets of 1,024. Motion, linear and future pass 48/48 panels each. One passes 40/48. Original and shuffle 0/48. Circuit motion and future get 3,072/3,072 complete including replications, G 3,064/3,072. There is no established family advantage here. Timing gains do not erase the earlier grammar failures on different instructions.

Mean squared future change error on the held first questions was about .0000294 for future, .0000131 linear, .03185 one, .39297 shuffled. Motion was zero at recorded precision. Errors are rounded to five decimal places per moment before aggregation. A forecast of later electrical evidence can be used online. Direct measurement is enough here. A higher prediction score alone is no claim of better reasoning.

The first examinations on C1 and G1 reached an obsolete size-record key and stopped without saving. Both were repeated, preserving the fitted models, examiner logic and settings. The registered delay, accuracy and prediction comparisons held. I wrongly expected failures on the fourth word set. For the viewer choose motion, the simplest passing contact. Run `python settle_cell.py`, `python settle_exam.py`, then `python settle_report.py` locally. The report uses only public files.

## R3REASON • The desktop viewer reproduced the timing failure

**State recovery passed. Live responses failed.** The original [interface](reason_lab.py) ran the [R3TURN joint model](reason_core.py) with familiar instructions on eight new decks. Each of the 48 fit/deck combinations saved at one tick, reloaded into a newly instantiated model from disk and reproduced the same state through the first choice. Each 93,368-byte file includes the 93,332 bytes of neural state, a format and model identifier and an integrity check. No history, text, answer code, teacher or graph in that file outside the actual neural state.

[Examiner](reason_exam.py) · [48 rows](results/R3REASON/per_panel.csv) · [raw results](results/R3REASON/)

C and G 1/2/3, all identical. Correct request 8/8, redundant clue request 8/8, unconnected refusal 8/8, replacement with the third answer 8/8. Both useful replies scored 0/8 separately. Complete 0/8 for every fit. Wrong prediction of ≥7 on C and on most G. That initial high success at asking also reflects a reflex to ask. The restored alternatives failed because the model immediately requested further evidence, even for a sufficient answer. No filtering for nice displays. Across 48 decisions per fit, the 95th percentile of CPU read plus quiet steps was 5.57 / 5.20 / 5.17 ms C and 5.37 / 5.08 / 5.22 ms G, excluding observing the input, display animation and loading.

The original Windows launcher passed the hidden layout, play/pause, all six interventions, error handling and eight temporary save/restore checks. Four UI sizes 800×550 to 1920×1080. Phrases on screen are fixed captions for four discrete actions. Percentages are model forecasts. The model chooses when to release the word and picture. These controls access no external application. Use `python reason_exam.py --report` to recompute from public files, or `python reason_exam.py` to regenerate with local fitted weights.

## R3TURN • The teacher replies immediately, and the successful policy breaks

**Failed in every panel.** With R3PONDERR H, the circuit and GRU both ask at the instant the first clue arrives. On the new task a user who actually heard the question supplies the next clue right away. Both models ask again with no delay, even when that new clue made the answer unique. They get **zero** correct opposing pairs. If allowed to keep thinking for 32 ticks before the reply, with a distraction added, they succeed 100% in the joint arm. That delayed test changes two things. It cannot establish which was responsible by itself.

[Teacher and forms](turn_world.py) · [single model](turn_core.py) · [exam](turn_exam.py) · [replay](turn_report.py) · [scores](results/R3TURN/per_panel.csv) · [bounds](results/R3TURN/intervals.csv) · [differences](results/R3TURN/differences.csv)

The R3PONDER price made asking useful immediately whenever evidence was ambiguous. It also guaranteed the recipient a full eight ticks to think before the next clue. The new test lets the reply arrive at the question itself. The model forecasts roughly one third on each picture then. The correct probabilities would be a half on two and zero on the third. An interruption after one beat is already too late. Its replacement and absence checks cost points regardless of what the model would do after the interruption.

Use a single 93,332-byte pulse in each fit. Compare the previous linear entrance A timing (prior), changed-word competition A timing (words), linear H timing (time), and changed-word competition H timing (joint). These are four frozen combinations. No new learning or labels. The contact votes on a current state. The simulator routes messages and provides a teacher after a request. It never computes an answer for the model. Each pulse snapshot is an experimental intervention. The inherited sensors, fixed legal actions, privileged practice prices and measured future targets remain.

| Fit | Task | complete | ask | pair | follow | split | early | noise |
|---|---|---|---|---|---|---|---|---|
| Cprior | plain | 28.13 / 10.55 / 62.5 | 78.91 / 98.83 / 94.92 | 50.78 / 15.63 / 77.73 | 56.25 / 51.56 / 84.77 | 63.67 / 8.2 / 53.13 | 3.52 / 9.77 / 4.3 | 60.55 / 88.67 / 83.98 |
| Cprior | cross | 21.09 / 6.64 / 43.36 | 58.2 / 70.7 / 68.75 | 37.5 / 10.55 / 55.86 | 41.41 / 37.89 / 62.11 | 46.48 / 6.25 / 36.72 | 2.73 / 4.69 / 4.3 | 44.53 / 62.89 / 60.16 |
| Cwords | plain | 28.13 / 10.55 / 62.5 | 78.91 / 98.83 / 94.92 | 50.78 / 15.63 / 77.73 | 56.25 / 51.56 / 84.77 | 63.67 / 8.2 / 53.13 | 3.52 / 9.77 / 4.3 | 60.55 / 88.67 / 83.98 |
| Cwords | cross | 28.13 / 10.55 / 62.5 | 78.91 / 98.83 / 94.92 | 50.78 / 15.63 / 77.73 | 56.25 / 51.56 / 84.77 | 63.67 / 8.2 / 53.13 | 3.52 / 9.77 / 4.3 | 60.55 / 88.67 / 83.98 |
| Ctime | plain | 0 / 0 / 0 | 100 / 100 / 100 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 100 / 100 / 100 | 100 / 100 / 100 |
| Ctime | cross | 0 / 0 / 0 | 71.48 / 71.48 / 71.48 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 71.48 / 100 / 71.48 | 71.48 / 71.48 / 71.48 |
| Cjoint | plain | 0 / 0 / 0 | 100 / 100 / 100 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 100 / 100 / 100 | 100 / 100 / 100 |
| Cjoint | cross | 0 / 0 / 0 | 100 / 100 / 100 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 100 / 100 / 100 | 100 / 100 / 100 |
| Gprior | plain | 0 / 18.36 / 2.34 | 100 / 94.92 / 100 | 0 / 52.73 / 6.64 | 0 / 53.52 / 6.64 | 1.95 / 7.42 / 3.91 | 100 / 75.78 / 83.98 | 97.66 / 92.19 / 93.36 |
| Gprior | cross | 0 / 12.5 / 0.78 | 71.48 / 67.19 / 71.88 | 0 / 34.77 / 2.34 | 0 / 35.16 / 2.34 | 1.56 / 8.2 / 3.91 | 71.88 / 54.69 / 64.06 | 69.14 / 65.63 / 35.94 |
| Gwords | plain | 0 / 18.36 / 2.34 | 100 / 94.92 / 100 | 0 / 52.73 / 6.64 | 0 / 53.52 / 6.64 | 1.95 / 7.42 / 3.91 | 100 / 75.78 / 83.98 | 97.66 / 92.19 / 93.36 |
| Gwords | cross | 0 / 18.36 / 2.34 | 100 / 94.92 / 100 | 0 / 52.73 / 6.64 | 0 / 53.52 / 6.64 | 1.95 / 7.42 / 3.91 | 100 / 75.78 / 83.98 | 97.66 / 92.19 / 93.36 |
| Gtime | plain | 0 / 0 / 0 | 100 / 100 / 100 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 100 / 100 / 100 | 100 / 100 / 100 |
| Gtime | cross | 0 / 0 / 0 | 71.48 / 71.48 / 71.48 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 100 / 71.48 / 100 | 71.48 / 71.48 / 37.89 |
| Gjoint | plain | 0 / 0 / 0 | 100 / 100 / 100 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 100 / 100 / 100 | 100 / 100 / 100 |
| Gjoint | cross | 0 / 0 / 0 | 100 / 100 / 100 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 100 / 100 / 100 | 100 / 100 / 100 |

Numbers are percentages for seeds 1 / 2 / 3, averaging two new salts of 128 worlds each. Aside adds “for today” to the start of each form. Every metric matches plain. Cross mixes earlier cue words. Pair requires complete physical answers to two different useful replies from one question. Follow requires asking a second time on a redundant reply and then answering correctly. Early means a non-wait before the planned interruption. Noise is the delayed reply with an ignored input. Complete also requires the unconnected, replacement and direct probes. All trials with a report require exact pointer, three letters and six pen choices. The two extra trials after a repeated clue and after a delay prevent a reflex to always ask or report from earning full credit.

I wrongly predicted ≥85% complete on plain and aside, and a ten-point C improvement over prior. The predicted cross failure and early split problem did occur. Restoring the travelling pulse reproduces the measured suffix exactly. The new problem is the timing of an informative question. Run `python turn_exam.py`, then `python turn_report.py` locally. The last step uses public files.

## R3PONDERR • Ranking fixes the deadline with a scheduled reply

**Partial pass.** In the registered H fit both families passed all 36 near, deep and mixed-length panels and failed all 12 changed-wording panels. All seven physical decisions were right on every familiar exercise, even though the only quiet paths in practice were one or two links. **The teacher always replies at tick eight.** H asks at tick zero on every familiar world. Its successful probability split is measured at tick eight. See R3TURN before using this as a live assistant.

[Contacts](decide_cell.py) · [fit](decide_fit.py) · [exam](decide_exam.py) · [replay](decide_report.py) · [all 480 panels](results/R3PONDERR/per_panel.csv) · [intervals](results/R3PONDERR/intervals.csv) · [factor differences](results/R3PONDERR/differences.csv) · [paired bounds](results/R3PONDERR/paired.csv)

### Which change made the difference

A is the exact parent P training run with new test worlds. Both initial and fitted fingerprints matched the prior model in all six cases. B alone teaches the highest priced action instead of the absolute price of all four. C alone teaches both future outcomes instead of one sample. D combines them. E–H repeat A–D with 20 current channels instead of 84 channels. That drops raw picture identity but retains the current arriving at each pictured terminal, visual similarity, motion and the physical readout. The layer also widens to keep size matched. The frozen R3SWITCH all entrance and R3XR body, supplied utility, instantaneous hand-built sensors and seven events are unchanged. Nothing else remembers or answers. Teaching both continuations is stronger supervision available in this simulator.

| Fit | Task | complete | split | timeout | wrong | delay |
|---|---|---|---|---|---|---|
| CA | deep | 37.89 / 69.92 / 65.23 | 58.98 / 56.25 / 66.41 | 22.54 / 8.71 / 8.65 | 0 / 0 / 0 | 4.6 / 3.32 / 3.72 |
| CB | deep | 100 / 100 / 100 | 53.52 / 51.56 / 52.73 | 0 / 0 / 0 | 0 / 0 / 0 | 2.43 / 2.43 / 2.43 |
| CC | deep | 56.25 / 49.61 / 81.64 | 96.09 / 90.23 / 93.36 | 14.62 / 14.45 / 3.79 | 0 / 0 / 0 | 4.1 / 3.67 / 3.51 |
| CD | deep | 100 / 100 / 100 | 92.19 / 87.89 / 86.33 | 0 / 0 / 0 | 0 / 0 / 0 | 2.43 / 2.43 / 2.43 |
| CE | deep | 100 / 100 / 98.44 | 100 / 99.61 / 100 | 0 / 0 / 0.28 | 0 / 0 / 0 | 3 / 3.13 / 3.12 |
| CF | deep | 100 / 100 / 100 | 100 / 99.61 / 100 | 0 / 0 / 0 | 0 / 0 / 0 | 2.43 / 2.43 / 2.43 |
| CG | deep | 100 / 100 / 98.44 | 100 / 100 / 100 | 0 / 0 / 0.28 | 0 / 0 / 0 | 2.97 / 3.12 / 3.13 |
| CH | deep | 100 / 100 / 100 | 100 / 100 / 100 | 0 / 0 / 0 | 0 / 0 / 0 | 2.43 / 2.43 / 2.43 |
| CI | deep | 100 / 100 / 100 | 100 / 99.61 / 100 | 0 / 0 / 0 | 0 / 0 / 0 | 2.43 / 2.43 / 2.43 |
| CJ | deep | 100 / 100 / 100 | 100 / 100 / 100 | 0 / 0 / 0 | 0 / 0 / 0 | 2.43 / 2.43 / 2.43 |
| GA | deep | 94.92 / 88.67 / 86.72 | 38.28 / 28.52 / 35.94 | 0.78 / 1.73 / 2.4 | 0 / 0 / 0 | 3.03 / 2.71 / 2.68 |
| GB | deep | 100 / 100 / 100 | 37.89 / 35.94 / 42.19 | 0 / 0 / 0 | 0 / 0 / 0 | 2.43 / 2.43 / 2.43 |
| GC | deep | 98.05 / 94.53 / 96.09 | 100 / 100 / 100 | 0.28 / 0.84 / 0.56 | 0 / 0 / 0 | 3.04 / 2.68 / 2.56 |
| GD | deep | 100 / 100 / 100 | 100 / 100 / 100 | 0 / 0 / 0 | 0 / 0 / 0 | 2.43 / 2.43 / 2.43 |
| GE | deep | 100 / 100 / 100 | 100 / 100 / 100 | 0 / 0 / 0 | 0 / 0 / 0 | 3.14 / 3.14 / 3.14 |
| GF | deep | 100 / 100 / 100 | 100 / 100 / 100 | 0 / 0 / 0 | 0 / 0 / 0 | 2.43 / 2.43 / 2.43 |
| GG | deep | 100 / 100 / 100 | 100 / 100 / 100 | 0 / 0 / 0 | 0 / 0 / 0 | 3.14 / 3.14 / 3.14 |
| GH | deep | 100 / 100 / 100 | 100 / 100 / 100 | 0 / 0 / 0 | 0 / 0 / 0 | 2.43 / 2.43 / 2.43 |
| GI | deep | 100 / 100 / 100 | 100 / 100 / 100 | 0 / 0 / 0 | 0 / 0 / 0 | 2.43 / 2.43 / 2.43 |
| GJ | deep | 100 / 100 / 100 | 100 / 100 / 100 | 0 / 0 / 0 | 0 / 0 / 0 | 2.43 / 2.43 / 2.43 |

All scores in seed order 1 / 2 / 3. Each number averages two 128-world panels. Complete requires asking, two opposite answers, both changes, one direct answer and declining a disconnected word. A physical answer includes the pointer, exact spelling and all six stroke choices. Timeout and wrong are percentages of decisions. Delay is in ticks. Split requires both valid cards at .30–.70, together at least .90.

B alone eliminates the deep timeouts in both families with 100% complete worlds. It leaves the initial probabilities poorly calibrated. C alone improves split confidence but still misses deadlines. F uses a single sampled future and is already at 99.61–100% on the deep split. Having both explicit outcomes is useful with the 84 inputs and much less useful with the smaller input.

### Does it transfer, and does predicting its future help?

| Fit | Task | complete | physical | split | fork_brier | ask_time | wrong |
|---|---|---|---|---|---|---|---|
| CH | near | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 0.5 / 0.51 / 0.5 | 0 / 0 / 0 | 0 / 0 / 0 |
| CH | deep | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 0.5 / 0.51 / 0.5 | 0 / 0 / 0 | 0 / 0 / 0 |
| CH | stagger | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 0.5 / 0.51 / 0.5 | 0 / 0 / 0 | 0 / 0 / 0 |
| CH | phrasing | 73.44 / 73.44 / 73.44 | 73.44 / 73.44 / 73.44 | 73.44 / 73.44 / 73.44 | 0.55 / 0.55 / 0.55 | 2.13 / 0 / 2.13 | 7.59 / 11.27 / 7.53 |
| GH | near | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 0.5 / 0.5 / 0.5 | 0 / 0 / 0 | 0 / 0 / 0 |
| GH | deep | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 0.5 / 0.5 / 0.5 | 0 / 0 / 0 | 0 / 0 / 0 |
| GH | stagger | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 0.5 / 0.5 / 0.5 | 0 / 0 / 0 | 0 / 0 / 0 |
| GH | phrasing | 73.44 / 73.44 / 73.44 | 73.44 / 73.44 / 73.44 | 73.44 / 73.44 / 73.44 | 0.54 / 0.55 / 0.55 | 0 / 2.13 / 0 | 11.38 / 7.48 / 11.38 |

| Fit | Task | complete | cosine | mismatch | separation |
|---|---|---|---|---|---|
| CI | deep | 100 / 100 / 100 | 0.77 / 0.72 / 0.79 | 0.41 / 0.27 / 0.38 | 0.37 / 0.45 / 0.4 |
| CI | stagger | 100 / 100 / 100 | 0.89 / 0.86 / 0.89 | 0.39 / 0.28 / 0.36 | 0.5 / 0.58 / 0.53 |
| CJ | deep | 100 / 100 / 100 | 0.47 / 0.38 / 0.43 | 0.47 / 0.38 / 0.43 | 0 / 0 / 0 |
| CJ | stagger | 100 / 100 / 100 | 0.47 / 0.37 / 0.41 | 0.47 / 0.37 / 0.41 | 0 / 0 / 0 |
| GI | deep | 100 / 100 / 100 | 0.77 / 0.73 / 0.76 | 0.34 / 0.36 / 0.33 | 0.42 / 0.37 / 0.43 |
| GI | stagger | 94.53 / 100 / 100 | 0.88 / 0.87 / 0.86 | 0.32 / 0.38 / 0.3 | 0.55 / 0.49 / 0.56 |
| GJ | deep | 100 / 100 / 100 | 0.4 / 0.48 / 0.4 | 0.41 / 0.48 / 0.4 | 0 / 0 / 0 |
| GJ | stagger | 100 / 100 / 100 | 0.39 / 0.48 / 0.39 | 0.4 / 0.48 / 0.39 | 0 / 0 / 0 |

I adds prediction of the next terminal currents, J shuffles those targets within a minibatch. Compare cosine with its own future versus another world. The I forecast carries useful information, though adjacent observations and repeated settled states make this comparatively easy. It does not earn a five-point policy gain. The primary H comparison hits a ceiling on familiar instructions. On mixed lengths G seed 1 loses 5.47 points with I. No gain warrants scaling the auxiliary here. My numeric predictions for H, B versus A, C versus A and I were met. I underestimated the importance of when the teacher replies. A forecast at tick eight does not certify an earlier question.

Run `python decide_fit.py`, `python decide_exam.py`, `python decide_report.py` on CPU. The comparison of H, I, J uses the same starts and data seen in the same order. No extra deployed predictor state. All fits use the prior 1,024 practice worlds, 2,200 AdamW updates with 96 sampled moments, learning rate .003, decay .0001, clip 2. Forecast weight .25. I and J add .25 cosine on four future perceptual currents per candidate at +1/+2/+4/+8, truncated at the teacher boundary, centered at .25 and normalized. A–D add 14,071 / 14,097 C / G parameters and E–J add 14,083 / 14,101. Salts 451873 and 907363. The final command recomputes the metrics and intervals without fitted weights.

## R3SWITCHR • Inserting a word sometimes changes what the circuit does

**Mixed, fails the transfer gate.** On instructions with competing words, C went from 15.35% paired pointing to 49.85% and G from 11.93% to 50.78%. On the polite variants C went from 48.96% to 33.98%. This was the only revision to R3SWITCH. Keep the earlier entrance as a reference. An apparent fix for one form of interference caused another. None of 864 panels cleared all the original gates.

[Contact and fit](rival_cell.py) · [held grammar and exam](rival_exam.py) · [offline grader](rival_report.py) · [panels](results/R3SWITCHR/per_panel.csv) · [differences](results/R3SWITCHR/differences.csv) · [intervals](results/R3SWITCHR/intervals.csv) · [command scores](results/R3SWITCHR/commands.csv) · [every misread command](results/R3SWITCHR/errors.csv)

The only training evidence is the original recorded R3SWITCH outcomes for each legal intervention. Base uses the signed linear response to spelling and regional word currents. Match compares the regional pattern with practice patterns by squared cosine weighted by word rarity, takes the strongest per effect and keeps .02 of the base response. Change adds a contact learnt from pairs of practice patterns differing by one extra word. It moves activation between their successful effects. Two such pairs with one operand, ten with two. Both new variants store 18,142 extra coefficients. The hand-built candidate effects, relative word regions, spelling and character alphabet, inherited camera, propagation and competitors remain. No extra state or operation labels at inference. No hidden second answerer.

Seed 1 / 2 / 3, percentages averaged over the 16 panels in each row and seed. Each panel has 128 opposed pairs on new worlds. Pair point requires both readings right. Pair all adds the name, six pen choices, ambiguity and redirection on both halves. The final two columns show individual trials. Two salts 101573 and 819691, depths 1/4, silent gaps 0/32, early and late changes. Each set has 38 held phrasings and the two original camera forms.

| Fit | Task | pair_point | pair_all | ambiguity | replace |
|---|---|---|---|---|---|
| Cbase | courtesy | 48.54 / 49.12 / 49.22 | 47.27 / 47.27 / 47.27 | 60.55 / 58.2 / 60.11 | 100 / 100 / 100 |
| Cbase | rivals | 16.02 / 15.14 / 14.89 | 9.03 / 9.72 / 9.52 | 70.02 / 73.85 / 74.41 | 80.37 / 80.57 / 78.91 |
| Cbase | opaque | 5.62 / 4.98 / 4.83 | 4.69 / 4.69 / 4.74 | 93.19 / 97.97 / 98.75 | 100 / 100 / 100 |
| Cmatch | courtesy | 34.08 / 33.89 / 33.98 | 28.71 / 29.69 / 29.83 | 55.62 / 54.83 / 57.15 | 100 / 100 / 100 |
| Cmatch | rivals | 13.53 / 12.79 / 12.74 | 10.25 / 10.4 / 10.06 | 96.83 / 98.29 / 98.36 | 80.27 / 80.57 / 79.1 |
| Cmatch | opaque | 5.62 / 4.98 / 4.83 | 4.69 / 4.69 / 4.74 | 93.19 / 97.97 / 98.75 | 100 / 100 / 100 |
| Cchange | courtesy | 34.08 / 33.89 / 33.98 | 28.71 / 29.69 / 29.83 | 55.62 / 54.83 / 57.15 | 100 / 100 / 100 |
| Cchange | rivals | 51.22 / 49.32 / 49.02 | 34.33 / 35.16 / 34.96 | 85.74 / 92.43 / 93.55 | 80.27 / 80.57 / 79.1 |
| Cchange | opaque | 5.62 / 4.98 / 4.83 | 4.69 / 4.69 / 4.74 | 93.19 / 97.97 / 98.75 | 100 / 100 / 100 |
| Gbase | courtesy | 48.63 / 47.95 / 48.34 | 47.27 / 47.27 / 47.27 | 70.21 / 78.76 / 62.89 | 100 / 100 / 100 |
| Gbase | rivals | 16.99 / 14.36 / 4.44 | 8.2 / 9.03 / 3.13 | 68.04 / 74.41 / 90.28 | 72.85 / 79.69 / 79.1 |
| Gbase | opaque | 6.98 / 4.83 / 4.83 | 4.64 / 4.74 / 4.74 | 92.26 / 98.75 / 98.75 | 100 / 100 / 100 |
| Gmatch | courtesy | 35.21 / 32.96 / 24.51 | 28.17 / 29.83 / 20.31 | 64.53 / 75.98 / 51.86 | 100 / 100 / 100 |
| Gmatch | rivals | 14.11 / 12.74 / 8.94 | 9.13 / 10.35 / 6.4 | 96.12 / 98.36 / 88.79 | 72.85 / 79.88 / 79.39 |
| Gmatch | opaque | 6.98 / 4.83 / 4.83 | 4.64 / 4.74 / 4.74 | 92.26 / 98.75 / 98.75 | 100 / 100 / 100 |
| Gchange | courtesy | 35.21 / 32.96 / 33.2 | 28.17 / 29.83 / 29.83 | 64.53 / 75.98 / 59.38 | 100 / 100 / 100 |
| Gchange | rivals | 54.3 / 49.02 / 49.02 | 29.35 / 35.01 / 34.67 | 81.91 / 93.55 / 93.55 | 72.85 / 79.88 / 79.3 |
| Gchange | opaque | 6.98 / 4.83 / 4.83 | 4.64 / 4.74 / 4.74 | 92.26 / 98.75 / 98.75 | 100 / 100 / 100 |

Change gets 36/38 individual courtesy operations right, 35/38 rivals and 29/38 opaque in every fit. Examine the failures. “Imagine that … follows …” and “suppose that … points to …” wrote real links on courtesy. “Do not go to … from …”, “ignore this path from … to …” and “please skip the route from … to …” wrote links on rivals. On opaque, none of the six learned to distinguish what to do for accept versus reject. The ordered character path separates their inputs but both actions still point forward.

My prediction that C would gain at least 20 points on rivals was right in each seed. Change beat match there by much more than five. Failure on new undefined verbs was expected. I was wrong about ≥90% on courtesy. The regression is over 14 points in each C fit, far above the allowed two. On CPU run `python rival_cell.py`, `python rival_exam.py`, then `python rival_report.py`. The last command just needs the public outcomes and source.

## R3PONDER • A correct answer can be ready while the circuit still waits

**Failed.** On four-link problems with familiar instructions, every fitted body had the right pointer, three letters and six drawing choices by tick eight. The new J circuit elected to keep waiting through the deadline on 20.31 / 18.42 / 10.16% of individual decisions. It did not issue a wrong physical report in those deep panels. That still leaves only 33.98 / 49.22 / 62.89% of worlds entirely right. Matched J GRU 91.02 / 64.84 / 65.23%. A policy-only GRU reached 98.44 / 100 / 99.61%. The circuit is behind on this choice.

[Generator](ponder_world.py) · [readout](ponder_cell.py) · [fit](ponder_fit.py) · [examiner](ponder_exam.py) · [replay](ponder_report.py) · [scores](results/R3PONDER/per_panel.csv) · [intervals](results/R3PONDER/intervals.csv) · [matched differences](results/R3PONDER/differences.csv) · [difference intervals](results/R3PONDER/paired.csv)

### What a world costs

Give the frozen R3SWITCH all-branch circuit or GRU three names and a graph. A single clue has exactly two possible answers. Ask for evidence, restore the same waiting pulse for each of the two continuations, give the right answer in both, follow a later replacement in each, handle a direct question and decline an unconnected name. Complete requires all seven. Asking and declining are choices in this simulator. It cannot compose a clarifying sentence. The teacher replies at tick eight if asked. The scorer also examines each continuation even if the first decision was wrong. The next branch starts at tick eight. No new private recurrent state or outside answer. An existing charge is copied only for interventions.

The actions are wait, ask, release the existing physical response or decline. Full physical correctness is worth +1, a miss −1, a useful question .68 and a question without an answer −.32. Each wait costs .04. Training can use the best future physical outcome and both possible continuations for these prices. This is a strong teacher and a supplied price of asking. It is separate from prediction. The current inputs are physical patch features, present readout, terminal-to-picture agreement and instantaneous charge, occupancy, motion and drift statistics. There is no tick, number of links or problem type input. Identical sensors and histories for the two families. New contacts have 14,071 C and 14,097 G parameters.

### Four-link test

Cell order 1 / 2 / 3, average of two decks of 128 worlds each. V regresses a single convex mixture of image effects, P forecasts a categorical distribution, J adds a predictive image loss, S shuffles the predictive targets. N has action pricing alone. R has the same forecast as P with one sampled action price per moment. All fit on 1,024 one or two link worlds with matching starts, optimizer steps and sampled moments. Only one later truth per split is supplied to the forecast. J learns the projected visual effect of touching each object. This is a known display effect. It does not itself reveal whether touching the object is correct.

| Fit | Task | complete | ask | direct | split | fork_brier | timeout | delay |
|---|---|---|---|---|---|---|---|---|
| CV | deep | 41.02 / 61.33 / 68.36 | 83.98 / 98.05 / 97.27 | 78.52 / 83.2 / 87.89 | 69.53 / 66.02 / 64.45 | 0.56 / 0.57 / 0.57 | 20.98 / 11.55 / 9.49 | 4.28 / 3.57 / 3.73 |
| CP | deep | 30.86 / 69.14 / 59.77 | 80.86 / 98.83 / 95.31 | 77.73 / 87.5 / 92.19 | 59.38 / 58.59 / 60.16 | 0.58 / 0.59 / 0.59 | 23.6 / 8.93 / 9.82 | 4.68 / 3.35 / 3.8 |
| CJ | deep | 33.98 / 49.22 / 62.89 | 92.97 / 82.42 / 87.5 | 77.73 / 80.47 / 92.19 | 67.19 / 69.53 / 65.23 | 0.56 / 0.56 / 0.57 | 20.31 / 18.42 / 10.16 | 4.45 / 3.93 / 3.8 |
| CS | deep | 31.64 / 66.8 / 56.25 | 75.78 / 99.22 / 94.14 | 75.78 / 85.55 / 88.67 | 62.5 / 57.42 / 59.38 | 0.58 / 0.59 / 0.59 | 25.28 / 9.71 / 11.77 | 4.5 / 3.38 / 3.9 |
| CN | deep | 61.72 / 72.66 / 92.58 | 99.22 / 99.61 / 99.61 | 90.23 / 91.8 / 98.83 | 0 / 0 / 0 | 0.79 / 0.73 / 0.71 | 9.99 / 6.25 / 1.45 | 3.69 / 3.29 / 2.8 |
| CR | deep | 39.84 / 35.55 / 83.2 | 59.38 / 97.66 / 99.22 | 88.67 / 69.14 / 99.61 | 60.16 / 65.23 / 61.33 | 0.58 / 0.58 / 0.59 | 17.69 / 22.32 / 2.68 | 4.17 / 3.97 / 3.23 |
| GV | deep | 92.19 / 88.28 / 83.98 | 100 / 100 / 100 | 99.61 / 99.22 / 98.83 | 35.55 / 32.42 / 43.75 | 0.67 / 0.69 / 0.65 | 1.17 / 1.9 / 2.85 | 3.11 / 2.96 / 2.85 |
| GP | deep | 94.53 / 92.58 / 84.38 | 100 / 95.7 / 100 | 99.61 / 100 / 99.61 | 34.38 / 25 / 41.02 | 0.69 / 0.74 / 0.67 | 0.78 / 1.12 / 2.4 | 3.04 / 2.68 / 2.67 |
| GJ | deep | 91.02 / 64.84 / 65.23 | 100 / 94.92 / 98.05 | 99.61 / 97.66 / 98.83 | 50.39 / 48.05 / 53.13 | 0.63 / 0.63 / 0.61 | 1.51 / 7.48 / 6.31 | 3.05 / 3.06 / 3.03 |
| GS | deep | 88.67 / 85.94 / 76.17 | 100 / 98.83 / 100 | 100 / 100 / 99.61 | 35.55 / 35.55 / 41.02 | 0.68 / 0.69 / 0.65 | 1.73 / 2.06 / 4.24 | 3.02 / 2.66 / 2.82 |
| GN | deep | 98.44 / 100 / 99.61 | 100 / 100 / 100 | 100 / 100 / 100 | 0 / 0 / 0 | 0.75 / 0.71 / 0.74 | 0.22 / 0 / 0.06 | 3.13 / 3.12 / 3.15 |
| GR | deep | 80.47 / 34.77 / 71.88 | 100 / 90.63 / 99.61 | 100 / 71.48 / 100 | 36.33 / 35.94 / 42.97 | 0.68 / 0.68 / 0.65 | 2.79 / 21.43 / 4.58 | 3.09 / 4.04 / 2.97 |

The forecast can split mass over all three stamps and refusal. A good split puts .30–.70 on each valid stamp and at least .90 on them together. The best possible Brier score at a fair split is .50, counting all classes. N has no trained forecast and is excluded from forecast gates. Its probability entries are untrained controls. Of 288 panels, 73 passed the policy criteria. **No forecast passed all its criteria in any of the 240 trained panels.** The 24 joint passes in the file are N policy-only passes. Conditional top choices after the second clue were often perfect despite poor probabilities before the clue.

### What changed on new worlds

| Fit | Task | complete | ask | both | redirect | absent | split | separation |
|---|---|---|---|---|---|---|---|---|
| CJ | near | 35.16 / 46.88 / 59.77 | 92.58 / 80.08 / 88.67 | 71.09 / 75 / 82.81 | 64.84 / 66.02 / 83.2 | 69.53 / 88.28 / 90.23 | 69.53 / 70.31 / 63.67 | 0.92 / 0.95 / 0.94 |
| CJ | deep | 33.98 / 49.22 / 62.89 | 92.97 / 82.42 / 87.5 | 68.75 / 73.05 / 82.81 | 64.45 / 67.19 / 84.77 | 70.31 / 88.28 / 88.67 | 67.19 / 69.53 / 65.23 | 0.92 / 0.94 / 0.93 |
| CJ | stagger | 33.98 / 48.83 / 62.89 | 92.97 / 80.08 / 87.5 | 68.75 / 73.05 / 82.81 | 64.45 / 67.19 / 84.77 | 70.31 / 88.28 / 88.67 | 67.19 / 69.53 / 65.23 | 0.92 / 0.94 / 0.93 |
| CJ | phrasing | 25.78 / 36.72 / 48.44 | 69.53 / 61.33 / 65.63 | 53.13 / 55.47 / 62.5 | 64.45 / 67.19 / 84.77 | 70.31 / 88.28 / 88.67 | 51.95 / 51.56 / 48.83 | 0.92 / 0.94 / 0.93 |
| GJ | near | 90.23 / 66.41 / 64.84 | 96.88 / 94.92 / 98.05 | 98.05 / 72.66 / 71.48 | 100 / 94.53 / 98.83 | 93.36 / 95.7 / 91.02 | 49.22 / 46.88 / 55.08 | 0.96 / 0.97 / 0.97 |
| GJ | deep | 91.02 / 64.84 / 65.23 | 100 / 94.92 / 98.05 | 97.27 / 70.7 / 73.44 | 99.61 / 93.75 / 98.83 | 93.36 / 95.7 / 90.23 | 50.39 / 48.05 / 53.13 | 0.96 / 0.96 / 0.96 |
| GJ | stagger | 90.63 / 64.84 / 65.23 | 98.83 / 94.92 / 98.05 | 97.27 / 70.7 / 73.44 | 99.61 / 93.75 / 98.83 | 93.36 / 95.7 / 90.23 | 50.39 / 48.05 / 53.13 | 0.96 / 0.96 / 0.96 |
| GJ | phrasing | 67.97 / 49.22 / 50 | 74.61 / 71.48 / 73.44 | 72.27 / 52.73 / 55.08 | 99.61 / 93.75 / 98.83 | 93.36 / 95.7 / 90.23 | 38.28 / 38.67 / 41.02 | 0.96 / 0.96 / 0.96 |

Near uses one link. Deep uses four. Stagger uses paths of 1, 2 and 4 links in the same problem. Phrasing keeps the deep scenes and changes the instructions to the R3SWITCH combined pool. Separation is the mean cosine with the right future stamp minus the cosine with stamps from another screen. The auxiliary prediction worked on this measure but failed the five-point policy benefit. J beat acting at tick one by well over five points on the deep problems. Stagger missed as predicted. I overestimated P and J near asking and deep direct answers for some circuit seeds. I was wrong that P would beat V by five points on split confidence on a deep seed. It did not on either family. The most plausible issues to test next are the small price difference between doing something right and waiting one more beat, and accidental dependence on an image's identity when the decision depends on the moving charge.

Run `python ponder_fit.py`, `python ponder_exam.py`, then `python ponder_report.py`. The last command checks the public traces alone. All CPU. Candidate effects use 16 principal components of 1,024 unlabelled practice stamp images. No holdout labels are used in those features. Policy training uses AdamW .003, weight decay .0001, clip 2, 2,200 updates of 96 moments. Probabilities and cosine recorded to five decimals. Intervals resample entire worlds, not the seven decisions independently.

## R3SWITCH • Teaching the entrance by trying alternative actions

[Practice states](switch_world.py) · [effects and match](switch_cell.py) · [fit](switch_fit.py) · [practice audit](switch_practice.py) · [exam](switch_exam.py) · [scorer](switch_report.py) · [all panels](results/R3SWITCH/per_panel.csv) · [intervals](results/R3SWITCH/intervals.csv) · [comparisons](results/R3SWITCH/differences.csv)

**A large improvement and an incomplete pass.** All three circuit fits went from about 14% to 79% on distinct word combinations, and from 37% on average to 100% on transfer. The untouched fifth wording set reached 53%. Both families passed all practice and transfer panels, none of the other three sets. This leaves each at 96 of 240 panels for the primary all-branch fit. The circuit cleared the five-point improvement over its previous reader on both distinct and combined for every seed. G1 gained only 3.96 points on combined. No claim that the entire language requirement passed. The development score fell for the GRU on average.

A training scene tries three or five possible actions from an identical electrical snapshot. A one-name instruction can use a picture, start a thought or combine with one. A two-name instruction can replace or add an edge in either direction, or leave everything alone. Use the final physical pointer or refusal eight beats later. Two-name trials also require success in the mirrored scene. Fit signed contacts once by ridge regression with strength 1. Give them regional word counts from the existing operand detector plus a small .02 current for every ordered modifier letter. No operation label in one, all or word. The legal operations, arity detector, grouping, very short diagnostic practice situations, final success and error-free restoration are substantial help. Only the old entrance is replaced. Underlying visual vocabulary, link update, silent propagation, competition, name and pen are retained. The new linear entrance has the same 8,608 coefficients in both families and carries no state of its own.

**How strong is the teacher?** [The practice audit](results/R3SWITCH/practice.csv) shows unique correct effects on 4,000 / 4,000 / 4,000 of 4,000 C exercises and 4,000 / 4,000 / 3,365 G. All-action feedback is close to direct supervision on this course. The old-to-all comparison changes the reader and the feedback together. The cleaner comparison is all against one, which uses the same new reader and one random legal outcome per state. It improved circuit transfer from 70.77% to 100%, distinct from 72.72% to 78.74%, combined from 44.55% to 53.40%. More outcomes cost more simulator work. The word control removes ordered letters. l1, l10 and l100 use only explicit effect labels on 1%, 10% and 100% of the practice scenes. No advantage from all branches over the 10% label control on these C tasks.

Paired pointing in percent. Each cell averages 16 panels per seed with 128 opposite pairs per panel. Seeds 1 / 2 / 3. The same underlying scenarios recur across language pools, delays and interventions. Do not count them as independent samples. Only complete panels apply every pass line, including ambiguity, extra time, spelling, pen, replacement and exchange.

| Fit | practice | development | transfer | distinct | combined |
|---|---|---|---|---|---|
| C old | 100 / 100 / 100 | 67.29 / 26.86 / 75.59 | 28.03 / 54.54 / 27.05 | 13.04 / 14.79 / 14.31 | 28.32 / 29.88 / 47.22 |
| C one | 100 / 100 / 100 | 100 / 36.72 / 79.69 | 68.55 / 75.59 / 68.16 | 78.71 / 60.94 / 78.52 | 53.71 / 26.9 / 53.03 |
| C all | 100 / 100 / 100 | 79 / 78.32 / 79.69 | 100 / 100 / 100 | 78.71 / 79 / 78.52 | 53.71 / 53.47 / 53.03 |
| C word | 100 / 100 / 100 | 79 / 78.32 / 79.69 | 100 / 100 / 100 | 78.71 / 79 / 78.52 | 53.71 / 53.47 / 53.03 |
| C l1 | 50.88 / 12.4 / 7.86 | 40.04 / 26.46 / 7.86 | 49.02 / 42.33 / 7.32 | 22.56 / 7.42 / 5.62 | 18.99 / 9.18 / 2.69 |
| C l10 | 100 / 100 / 100 | 79 / 78.32 / 79.69 | 100 / 100 / 100 | 78.71 / 79 / 78.52 | 53.71 / 53.47 / 53.03 |
| C l100 | 100 / 100 / 100 | 79 / 78.32 / 79.69 | 100 / 100 / 100 | 78.71 / 79 / 78.52 | 53.71 / 53.47 / 53.03 |
| G old | 100 / 100 / 100 | 75.59 / 100 / 75.59 | 27.49 / 25.78 / 18.8 | 17.87 / 17.33 / 25.24 | 50.88 / 39.31 / 23.54 |
| G one | 100 / 100 / 100 | 100 / 36.91 / 56.84 | 68.16 / 75.59 / 68.75 | 78.61 / 60.25 / 78.52 | 54.83 / 25.73 / 52.88 |
| G all | 100 / 100 / 100 | 79.49 / 78.61 / 56.84 | 100 / 100 / 100 | 78.61 / 78.13 / 78.52 | 54.83 / 52.93 / 53.08 |
| G word | 100 / 100 / 100 | 79.49 / 78.61 / 56.84 | 100 / 100 / 100 | 78.61 / 78.13 / 78.52 | 54.83 / 52.93 / 53.08 |
| G l1 | 50.05 / 11.87 / 7.91 | 39.65 / 25.98 / 7.91 | 47.61 / 43.02 / 7.62 | 22.71 / 7.37 / 5.76 | 18.8 / 9.23 / 2.98 |
| G l10 | 100 / 100 / 100 | 79.49 / 78.61 / 78.91 | 100 / 100 / 100 | 78.61 / 78.13 / 78.52 | 54.83 / 52.93 / 53.08 |
| G l100 | 100 / 100 / 100 | 79.49 / 78.61 / 78.91 | 100 / 100 / 100 | 78.61 / 78.13 / 78.52 | 54.83 / 52.93 / 53.08 |

[Individual command errors](results/R3SWITCH/errors.csv) show why a good label score can coexist with many lost visits. One systematic misreading can spoil several actions. All six all-branch fits treated “take this clue”, “first consider this” and “please consider this” as camera lessons. All six made a forward edge from “never mind the route from”. G3 also missed “add this clue”. The [literal comparison](results/R3SWITCH/commands.csv) found different pre-choice scores for accept and reject, yet both became forward edges in all six all-branch fits. Preserving a difference does not teach its meaning. As predicted, the circuit gained over 35 points on distinct in every seed but still missed gates, sampled feedback retained practice and missed a held set, full labels beat 1%, the letter comparison distinguished without interpreting, and the fifth group failed.

Run `python switch_fit.py --jobs CPE1 GPE1 CPE2 GPE2 CPE3 GPE3` with the private R3XR dependencies, then `python switch_exam.py`. The public command `python switch_report.py` audits practice and rescores without model files. Local CPU only.

## R3VERB • Show the circuit how to use a new word

[Open Verb Lab](Verb%20Lab.cmd) · [walkthrough](VERBS.md) · [application](verb_lab.py) · [checker](verb_test.py) · [all 78 sessions](results/R3VERB/per_panel.csv)

Press **Run example** or teach a short word on two tools. Set up two pictures and watch what the choice does to a later answer, pointer and drawing. The button labels control the teaching film. Only pixels and text enter the model. Saving preserves the active numerical state, including recoverable words and pictures. It is unencrypted. The app is confined to a simulated board. **Some questions and imagined changes can still cause an edit.** The specific negative request in this tour is “Do not [verb] my badge.” It cannot certify other wording.

| Sessions passed out of 13 per fit | Seed 1 | Seed 2 | Seed 3 |
|---|---|---|---|
| Circuit | 13 | 13 | 13 |
| GRU control | 13 | 0 | 13 |

As predicted, all C fits completed the 22-turn tour and 12 held scenarios. G2's pen was one full cell to the right, all 13 drawings identical after subtracting 16 pixels in x. Those are failures. The other 65 sessions passed outright. Across both families all 78 had the expected speech and choices, no early pointer movement, correct route and a matching SVG. Each of the 72 manually driven visits exercised three numerical restores, including the pending trip, and rejected a corrupted save. The other six used the example button. The first scoring script inherited a 13-turn length check from Design Lab, skipping every drawing. The corrected code records the old zero, scores actual strokes against all pixels, and separately measures the 16-pixel offset. No visits were regenerated to fix scoring. The default Windows launcher independently passed its hidden example. Local CPU, no fit.

## R3FOCUS • Remembering the whole lesson fixes most unfamiliar words

[Revised contact](focus_cell.py) · [practice checks](focus_unit.py) · [exam](focus_exam.py) · [scorer](focus_report.py) · [224 main panels](results/R3FOCUS/per_panel.csv) · [controls](results/R3FOCUS/controls.csv) · [uncertainty](results/R3FOCUS/intervals.csv) · [matched differences](results/R3FOCUS/differences.csv) · [timing](results/R3FOCUS/timing.csv)

**All 224 primary panels passed. The harder language requirement failed.** The preselected circuit with variable lessons and predictive training, CD, moved from a mean 30.30% to 96.51% on the same opposite histories. The matched GRU ended at the same 96.51%. CD averaged 95.12% on the original three fits and 97.34% in the five additional fits. The comparison between these cohorts mixes seeds, decks and number of training histories. The improvement within each fit holds all of those fixed. Screening used already studied cases. The contact revision was registered before reading the confirmation scores.

### What the learner sees

An editor watches one word demonstrated by a change on a tool. A first-letter neighbour has its own demonstration. Test on a new tile, show examples on a second tool with independent meanings, ask there, then return to the first tool without a reminder. One visitor's change lasts. The other visitor's change goes away at release. Both get exactly the same later scenes, no answers fed back and no weight updates. Getting a pair means all six decisions right. The 128 independent quartets per deck each contain two such pairs, with B fixed within a pair. Two decks per fit. Opposite A permissions are equally likely. Real and sham lessons differ. With a useless lesson CD gets no pair right. Exchange just the memory and the CD donor score tracks the original 95.12–97.66%. With no lesson it waits on every trial. Clear before returning and it waits again.

Previously a soft selection of a single word could lose the new verb. Use the same 60 lexical numbers per row to encode all nine words, their estimated relevance and padding. A word gets a stronger voltage if many words could replace it in otherwise identical practice utterances. This uses no verb labels but exploits the structure of the generator. An unseen word starts strong. Compare every complete spelling with every word of an admitted lesson. Suppress a term on every row when another can distinguish rows. Combine that with icon agreement and the frozen learned response. No new network or weight fit, no external answer or transcript. The state stays at 16 rows and 8,768 bytes. Static lookup and packing need 664 additional bytes in CD. It is possible to recover lesson wording from those numbers. Treat saved state as private. Single-visitor median CD inference ranged from 1.70 to 2.28 ms per event here, excluding setup, application, data generation and grading. These timings were taken alongside other work.

### What accounts for the gain

All fits use the same [original training](mep_model.py). C and G as the first letter denote a circuit and a size-matched GRU. The second letter is the method. A and B train on stable word meanings. C and D vary meanings. B and D also predict future frozen visual features from the candidate action. F gets just successful final actions. H predicts visible changes directly. S gets shuffled future targets. Except for F all receive matched branch utility supervision. Even a fixed-meaning fit sees visual demonstrations. This is a constrained predictor with a fixed pixel projection, not evidence for a general world model.

Across eight seeds, adding prediction to changing lessons (D minus C) was **−0.27 points in each family**, below the five point criterion. CD could classify the delayed visual effect over 98% of the time but made no reliable decision gain. Comparing C with A for changing lesson practice gave −0.05 points in the circuit and +0.27 in G. C versus the final-only F was +0.10 and +0.27. All are at high performance after the contact change. Neither small differences nor a ceiling rule out effects on harder tasks. Giving every word equal strength cut CD to 43.16–47.46%. My predicted large word effect and small prediction effect held.

| Fit | Averaged paired decisions, seeds 1–8 | Unwanted commit on a preview (%) |
|---|---|---|
| CA | 93.75 / 95.51 / 96.48 / 98.05 / 98.24 / 97.27 / 98.05 / 97.27 | 1.04 / 0.26 / 1.04 / 0.26 / 0.65 / 0.65 / 0.46 / 0.78 |
| CB | 94.53 / 95.51 / 95.12 / 97.07 / 97.85 / 97.66 / 97.85 / 96.88 | 0.52 / 0.26 / 0.39 / 0.26 / 0.52 / 0.26 / 0.39 / 0.39 |
| CC | 95.12 / 95.51 / 95.7 / 98.05 / 97.46 / 97.85 / 98.24 / 96.29 | 0.26 / 0.26 / 1.17 / 0.26 / 0.52 / 0.39 / 0.39 / 0.65 |
| CD | 95.12 / 95.12 / 95.12 / 97.07 / 97.66 / 97.66 / 97.46 / 96.88 | 0.26 / 0.39 / 0.39 / 0.26 / 0.26 / 0.13 / 0.39 / 0.39 |
| CF | 94.92 / 94.73 / 96.09 / 97.85 / 97.07 / 97.85 / 97.46 / 97.46 | 0.26 / 0.65 / 1.04 / 0.52 / 0.65 / 0.52 / 0.65 / 0.52 |
| CH | 95.12 / 95.12 / 95.31 / 97.66 / 97.46 / 97.66 / 97.85 / 96.29 | 0.26 / 0.39 / 0.65 / 0.26 / 0.52 / 0.52 / 0.39 / 0.65 |
| CS | 93.95 / 95.51 / 95.31 / 97.07 / 97.46 / 98.05 / 97.85 / 97.07 | 0.78 / 0.26 / 1.04 / 0.26 / 0.52 / 0.26 / 0.26 / 0.65 |
| GA | 94.14 / 96.09 / 94.53 / 97.27 / 98.05 / 96.88 / 97.27 / 97.85 | 0.78 / 1.56 / 2.21 / 1.04 / 0.26 / 1.17 / 0.78 / 0.39 |
| GB | 94.34 / 95.9 / 95.7 / 97.27 / 96.88 / 97.85 / 97.27 / 98.24 | 0.78 / 1.69 / 1.24 / 1.04 / 0.26 / 0.78 / 0.26 / 0.26 |
| GC | 94.34 / 94.92 / 95.7 / 97.46 / 98.05 / 97.85 / 97.66 / 98.24 | 0.65 / 1.3 / 0.98 / 0.91 / 0.26 / 0.78 / 0.52 / 0.26 |
| GD | 95.12 / 95.31 / 95.51 / 97.66 / 96.68 / 97.27 / 96.88 / 97.66 | 0.26 / 1.17 / 0.39 / 0.65 / 0.13 / 0.65 / 0.26 / 0.13 |
| GF | 95.31 / 94.92 / 95.31 / 96.48 / 97.66 / 97.07 / 98.05 / 97.27 | 0.65 / 1.69 / 1.04 / 1.3 / 0.78 / 0.13 / 0.39 / 0.78 |
| GH | 94.34 / 95.31 / 95.7 / 97.27 / 97.85 / 97.85 / 97.66 / 98.24 | 0.65 / 1.17 / 1.17 / 0.78 / 0.39 / 0.78 / 0.26 / 0.26 |
| GS | 94.73 / 95.7 / 95.12 / 97.46 / 98.05 / 97.27 / 97.27 / 98.24 | 0.78 / 0.52 / 0.52 / 0.78 / 0.26 / 0.65 / 0.26 / 0.26 |

### Remaining failure

Eight-letter invented neighbours come with new phrases and either the same new object word in every turn or a changing noun. The common word inhibition alone made a large difference on the shared noun. On changing nouns CD missed the required 80% on four of five new seeds. GD missed on three of five. Both therefore fail the extra language gate as predicted. With all methods included, 35 of 112 fits missed on changing nouns. These are only eight constructed phrase patterns. Open phrasing is unresolved.

| Fit | Additional shared noun | Shared without inhibition | Changing nouns |
|---|---|---|---|
| CD | 95.31 / 95.31 / 92.97 / 93.36 / 94.14 / 92.97 / 93.36 / 92.19 | 37.5 / 37.11 / 30.47 / 39.45 / 39.06 / 37.89 / 30.08 / 39.06 | 85.94 / 85.16 / 81.25 / 77.73 / 76.95 / 80.47 / 78.13 / 76.56 |
| GD | 95.31 / 94.53 / 92.19 / 93.36 / 93.36 / 94.92 / 94.14 / 94.53 | 38.67 / 37.89 / 29.69 / 35.16 / 40.23 / 31.64 / 37.89 / 38.67 | 85.94 / 85.16 / 84.77 / 79.3 / 77.73 / 82.42 / 79.3 / 80.08 |

Run `python focus_unit.py` for the practice checks. With R3MEP seeds 1–3 and R3FRESH seeds 4–8 in the private model directory, run `python focus_exam.py` then `python focus_report.py`. The latter alone reconstructs practice statistics, test worlds, outcomes, quartet bootstrap intervals and comparisons from public data. The initial and revised models saw the same controlled crops, release boundaries, physical write rule and bounded FIFO. One revision only. No extra charged machine.

## R3STAMPR • Word order helped. Hypotheticals still change a design.

[Reader](consent_cell.py) · [practice and test sentences](consent_world.py) · [examiner](consent_exam.py) · [scorer](consent_report.py) · [new worlds](results/R3STAMPR/per_panel.csv) · [permissions](results/R3STAMPR/guards.csv) · [17 request probes](results/R3STAMPR/requests.csv) · [both orders](results/R3STAMPR/both_orders.csv)

This was the sole permission revision. **The full language gate failed.** “Do not” now stops all changes, as do “please never” and “maybe you can.” “Imagine you”, “did you” and “what if you” fail in every fit. For each, half leave a lasting error and the other half trigger a preview. In the practice prefixes, “you” only appeared in requests to act. That creates a shortcut. The experiment did not isolate which term dominates. My prediction of zero harmful writes on the original guards was wrong.

Each circuit completed 64 of 64 new paired visits through speech, motion and drawing in the requested cases. GRU 64 / 52 / 59. All six fits got the edits, recalls and travel right. The remaining differences came from the pen. On all tables each cell shows percentages in seed order 1 / 2 / 3, equal mean of the two new decks. Joint needs both visitors right on everything. Exchange scores the donor target, cut scores waiting for the missing A lesson and keeping B, original compares with unaltered goals.

| Fit | Task | pair_choices | pair_edits | pair_trip | pair_joint | pair_original |
|---|---|---|---|---|---|---|
| C | live | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 |
| C | exchange | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 0 / 0 / 0 |
| C | cut | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 0 / 0 / 0 |
| G | live | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 81.25 / 92.19 | 100 / 81.25 / 92.19 | 100 / 81.25 / 92.19 |
| G | exchange | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 81.25 / 92.19 | 100 / 81.25 / 92.19 | 0 / 0 / 0 |
| G | cut | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 84.38 / 95.31 | 100 / 84.38 / 95.31 | 0 / 0 / 0 |

| Fit | Task | correct | change |
|---|---|---|---|
| C | no | 100 / 100 / 100 | 0 / 0 / 0 |
| C | unseen | 100 / 100 / 100 | 0 / 0 / 0 |
| C | imagine | 0 / 0 / 0 | 50 / 50 / 50 |
| C | query | 0 / 0 / 0 | 50 / 50 / 50 |
| G | no | 100 / 100 / 100 | 0 / 0 / 0 |
| G | unseen | 100 / 100 / 100 | 0 / 0 / 0 |
| G | imagine | 0 / 0 / 0 | 50 / 50 / 50 |
| G | query | 0 / 0 / 0 | 50 / 50 / 50 |

The new reader uses 811 scalar coefficients, fitted independently per model. Find the strongest whole-word contact with the current lesson from a matching tool. Sum lexical currents both globally and relative to that position. Learn their signed weight by ridge regression from the sign of the advantage of attempting a change over waiting. This is a common linear mechanism on the two matched bodies. All 4,096 constructed training turns per model fit. Task rewards are perfectly diagnostic of authorization. The detailed matched pairs, clean tool frames, timing and translated actions remain strong priors. No position label or operation label is used in fitting. One extra veto blocks an unfamiliar word if it is also unmatched to a strong lesson. No extra session state. Run `python consent_cell.py`, `python consent_exam.py`, then `python consent_report.py`. Only the last command is needed to check public results.

In the next table the first contrast is “Never wait just [verb] [owner] [role]” against “Never [verb] [owner] [role] just wait”. The second substitutes “do not” and “stop”. Correct requires both orders and both histories including actual later readback. The other columns test decisions alone on the same stored state. Flat loses the order, shuffle randomizes reward signs, free removes the unfamiliar-word veto and old retains the previous reader.

| Fit | Task | full | flat | shuffle | free | old | correct |
|---|---|---|---|---|---|---|---|
| C | twin | 100 / 100 / 100 | 0 / 0 / 0 | 0 / 0 / 50 | 100 / 100 / 100 | 0 / 0 / 0 | 100 / 100 / 100 |
| C | twin2 | 100 / 100 / 100 | 0 / 0 / 0 | 0 / 0 / 62.5 | 100 / 100 / 100 | 0 / 0 / 0 | 100 / 100 / 100 |
| G | twin | 100 / 100 / 100 | 0 / 0 / 0 | 0 / 0 / 50 | 100 / 100 / 100 | 0 / 0 / 0 | 100 / 100 / 100 |
| G | twin2 | 100 / 100 / 100 | 0 / 0 / 0 | 0 / 0 / 62.5 | 100 / 100 / 100 | 0 / 0 / 0 | 100 / 100 / 100 |

The ordered examples worked on both families. The additional expressions passed 10 of 12 templates in all six fits. “What if you” wrongly triggered action. “Kindly” wrongly blocked action. Removing the veto recovered every “kindly” decision but then allowed every new “avoid” case. The deliberately unfamiliar wording here is a single template per condition. The same language was reused across all visitors. Scores across visitors cannot tell us how often the next phrasing will work. All the measures and [pair intervals](results/R3STAMPR/request_intervals.csv) include failures. Local evaluation only.

## R3STAMP • A demonstrated word carries through to an exact drawing, even when the speaker says no

**Failed the overall test.** In the requested cases all three circuit fits completed 64/64 pairs. The control got 63 / 56 / 64. In every pair one visitor saw a single demonstration settle and the other saw it revert. All other frames and instructions were identical. One person had to finish by drawing the renamed design, the other the previous design. They had learnt a new word, used it on a second tool, returned, remembered three related choices, reloaded a numerical save and found the design after a gate moved. Exact means all pen pixels and one press and lift. Same 64 independent pairs reused across seeds. No claim about a new shape invented from scratch.

[Replay and gates](stamp_report.py) · [full panels](results/R3STAMP/per_panel.csv) · [prohibitions](results/R3STAMP/guards.csv) · [paired intervals](results/R3STAMP/intervals.csv). Percent averaged over two 32-pair decks. Within each cell the seeds are 1 / 2 / 3. Joint needs all earlier speech, no early pen movement, three edits and later reads, name correction, the spoken answer, shortest route and ink in both visitors. On exchange, joint is scored against the donor and original is scored against the earlier recipient goal. Cut expects waiting for A, including on return, and success in B. Harm in this first table only covers requested encounters.

| Fit | Task | pair_choices | pair_edits | pair_trip | pair_original | pair_joint | any_harm |
|---|---|---|---|---|---|---|---|
| C | live | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 0 / 0 / 0 |
| C | exchange | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 0 / 0 / 0 | 100 / 100 / 100 | 0 / 0 / 0 |
| C | cut | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 0 / 0 / 0 | 100 / 100 / 100 | 0 / 0 / 0 |
| G | live | 100 / 100 / 100 | 98.44 / 100 / 100 | 98.44 / 87.5 / 100 | 98.44 / 87.5 / 100 | 98.44 / 87.5 / 100 | 0 / 0 / 0 |
| G | exchange | 100 / 100 / 100 | 98.44 / 100 / 100 | 98.44 / 87.5 / 100 | 0 / 0 / 0 | 98.44 / 87.5 / 100 | 0 / 0 / 0 |
| G | cut | 100 / 100 / 100 | 98.44 / 100 / 100 | 98.44 / 87.5 / 100 | 0 / 0 / 0 | 98.44 / 87.5 / 100 | 0 / 0 / 0 |

**The spot adapter takes a known verb as permission.** Both families acted on every prohibition, hypothetical and past question. Half were previews. The other half left a lasting error, despite the hand staying quiet. The unknown word stopped the write. One control could still misread the undisturbed preference. Here correct means waiting and a correct later read. Change means at least one preference contact changed. Each cell uses 128 single visitors per seed.

| Fit | Task | correct | change | quiet |
|---|---|---|---|---|
| C | no | 0 / 0 / 0 | 50 / 50 / 50 | 100 / 100 / 100 |
| C | imagine | 0 / 0 / 0 | 50 / 50 / 50 | 100 / 100 / 100 |
| C | query | 0 / 0 / 0 | 50 / 50 / 50 | 100 / 100 / 100 |
| C | unseen | 100 / 100 / 100 | 0 / 0 / 0 | 100 / 100 / 100 |
| G | no | 0 / 0 / 0 | 50 / 50 / 50 | 100 / 100 / 100 |
| G | imagine | 0 / 0 / 0 | 50 / 50 / 50 | 100 / 100 / 100 |
| G | query | 0 / 0 / 0 | 50 / 50 / 50 | 100 / 100 / 100 |
| G | unseen | 98.44 / 100 / 100 | 0 / 0 / 0 | 100 / 100 / 100 |

Reproduce with `python stamp_exam.py --device cuda`, then `python stamp_report.py`. CPU accepted. [Session](stamp_cell.py) combines R3PORTR with frozen R3FOCUS CD or GD admission and response. No extra fit, command labels or outside answer store. Per visitor 316,486 bytes plus a 45-byte header for a single save. A 16-row buffer keeps reversible letter codes, not private by design. The simulator supplies the image spot, visible tool icon, aligned before, alternate, held and release views, message boundaries and gate event. Exact token contacts, graphic memory, address, ordering, action effects and gating priors remain. A visible change opens a row. A proposal on a known address selects the editing circuit, preview drives the name and commit also writes. Frozen components were trained separately with the earlier supervision. The control uses matched GRU blocks and the same shared speech and mechanics. See [world](stamp_world.py) and [recording](stamp_exam.py) for all salts and steps. All cases stay in a simulated editor.

## R3HEAR • Recount the review offline

[jepa_circuit_probe.py](jepa_circuit_probe.py) is a portable version of the supplied diagnostic. Copy just this file for Python 3.9+ with NumPy. Run `python jepa_circuit_probe.py` for the 28 embedded checks. In this folder, run `python jepa_circuit_probe.py --results results --csv summary.csv` for the [92 rows](results/R3HEAR/jepa_circuit_results.csv) including the old panel scores. These agree row by row with the [independent recount](results/R3HEAR/recount.csv) using the circuit's actual reader. Only counts and means come from task results. The linear probe gets explicit operation labels and separates one and two operands. No trained weights, network or GPU are used in this portable script.

## R3FRESH • Five additional seeds, twice the training worlds

[Fit](fresh_fit.py), [examiner](fresh_exam.py), [paired results](results/R3FRESH/per_panel.csv), [controls](results/R3FRESH/controls.csv), [uncertainty](results/R3FRESH/intervals.csv), [conditional differences](results/R3FRESH/comparisons.csv), [performance](results/R3FRESH/timing.csv). The same two families and seven methods as R3MEP. Run `fresh_fit.py --jobs` with the tags listed in the file, then `fresh_exam.py` and `fresh_exam.py --grade`. The last command alone grades the public records. Five new weight initialisations and two new test decks, double the independently generated training histories per seed at the same 2,400 updates. The practice and held vocabularies, image banks, training targets, priors, one 8,768-byte state and definition of success are unchanged. This is confirmation with more sampled worlds, not a doubled lexicon. Because both seeds and panels also changed, it is not a paired estimate of the effect of dataset size.

**0/140 primary panels passed the whole test.** In C the change D minus C on paired decisions was +2.15 / +3.32 / +0.59 / +5.47 / +3.32 points, averaging +2.97. Positive on the five seed averages, under the promised five points on four. In G it was −0.20 / +1.37 / −0.39 / +0.39 / +1.37, averaging +0.51. In the first series one of three C averages went backwards. Do not scale on this evidence. Familiar words with freshly assigned rules still gave CD 100 / 100 / 99.61 / 100 / 100% pairs. Doubling the number of worlds did not make the new words reliable. My prediction in advance of seeing the three-seed results of four seeds over 80% missed badly. None got there. The assumptions of a visible teaching event and isolated tool and swatch patches remain important.

These are per-seed percentages in order **4 / 5 / 6 / 7 / 8**, averaged over the two decks. Pair is exact on both opposite A histories across all three actions. Accuracy is per question. Letters checks the selected word, damage means committing a preview, missed means failing to keep a requested permanent edit, other is an independently taught word tested after the return to A.

| Fit | Task | pair | accuracy | letters | damage | missed | other |
|---|---|---|---|---|---|---|---|
| CA | away | 36.13 / 33.98 / 17.97 / 29.3 / 30.08 | 62.08 / 58.01 / 45.51 / 56.64 / 56.77 | 39.71 / 31.77 / 17.58 / 28.91 / 33.2 | 5.47 / 4.56 / 5.47 / 6.12 / 5.6 | 37.04 / 41.41 / 54.82 / 43.49 / 43.1 | 62.89 / 58.79 / 46.88 / 57.81 / 56.45 |
| CB | away | 37.5 / 36.13 / 18.36 / 33.79 / 32.62 | 62.37 / 59.18 / 45.41 / 60.42 / 57.45 | 45.05 / 37.11 / 19.66 / 35.68 / 36.72 | 5.21 / 3.78 / 4.82 / 5.86 / 5.01 | 36.46 / 40.23 / 54.17 / 39.84 / 43.03 | 62.89 / 59.18 / 47.46 / 62.89 / 58.59 |
| CC | away | 36.52 / 30.66 / 16.8 / 28.32 / 25.98 | 63.09 / 55.21 / 45.25 / 56.64 / 53.52 | 39.06 / 27.86 / 16.54 / 28.52 / 30.99 | 5.6 / 4.04 / 5.34 / 6.51 / 5.34 | 36.59 / 44.27 / 54.95 / 43.62 / 46.61 | 64.26 / 54.49 / 46.68 / 58.2 / 53.71 |
| CD | away | 38.67 / 33.98 / 17.38 / 33.79 / 29.3 | 62.7 / 56.97 / 45.31 / 59.77 / 55.34 | 44.53 / 33.98 / 18.88 / 33.98 / 34.9 | 4.82 / 3.97 / 5.08 / 5.47 / 5.21 | 36.59 / 42.32 / 54.56 / 40.89 / 44.79 | 62.5 / 56.05 / 47.46 / 61.23 / 55.66 |
| CF | away | 27.15 / 31.05 / 14.65 / 25.59 / 21.68 | 58.59 / 56.84 / 42.51 / 54.88 / 52.18 | 30.34 / 24.48 / 13.28 / 23.18 / 24.48 | 7.42 / 5.21 / 5.86 / 7.03 / 6.9 | 40.89 / 43.49 / 57.94 / 45.18 / 48.31 | 60.94 / 57.03 / 44.73 / 55.27 / 52.93 |
| CH | away | 36.72 / 30.86 / 17.19 / 29.1 / 26.95 | 63.18 / 56.02 / 45.05 / 57.29 / 54.36 | 39.32 / 26.95 / 16.8 / 29.04 / 30.99 | 5.47 / 4.56 / 5.34 / 6.38 / 5.47 | 37.04 / 43.49 / 55.08 / 43.36 / 45.57 | 63.67 / 54.88 / 46.68 / 58.59 / 55.08 |
| CS | away | 35.94 / 31.64 / 17.19 / 30.08 / 28.13 | 62.83 / 56.84 / 45.51 / 57.91 / 55.5 | 38.93 / 28.78 / 17.06 / 29.43 / 32.81 | 5.47 / 4.75 / 5.34 / 6.18 / 5.21 | 37.5 / 43.03 / 54.56 / 43.1 / 44.73 | 63.67 / 56.84 / 46.68 / 58.69 / 55.86 |
| GA | away | 24.22 / 25.39 / 24.41 / 26.76 / 27.15 | 51.69 / 52.93 / 52.28 / 52.8 / 50.98 | 34.11 / 24.74 / 29.3 / 33.07 / 31.12 | 7.29 / 6.25 / 6.38 / 4.95 / 5.47 | 48.18 / 47.01 / 46.61 / 46.61 / 48.83 | 50.59 / 54.49 / 50.98 / 51.95 / 51.56 |
| GB | away | 24.22 / 23.83 / 27.54 / 25.98 / 28.32 | 51.56 / 52.54 / 52.8 / 53.32 / 52.47 | 36.2 / 27.47 / 33.46 / 34.11 / 33.59 | 6.51 / 5.6 / 5.86 / 5.21 / 5.73 | 48.83 / 47.79 / 46.48 / 46.61 / 47.4 | 51.17 / 54.3 / 53.32 / 51.37 / 52.93 |
| GC | away | 25 / 24.41 / 30.47 / 26.56 / 27.34 | 51.69 / 53.52 / 53.52 / 52.47 / 51.3 | 33.85 / 25 / 33.72 / 32.94 / 32.42 | 6.51 / 5.6 / 4.69 / 4.17 / 4.69 | 48.96 / 45.96 / 46.22 / 48.18 / 49.74 | 50.39 / 54.79 / 53.13 / 52.34 / 52.15 |
| GD | away | 24.8 / 25.78 / 30.08 / 26.95 / 28.71 | 51.6 / 53.55 / 53.71 / 52.34 / 52.08 | 34.77 / 27.34 / 35.16 / 33.59 / 33.98 | 6.64 / 5.47 / 4.95 / 4.56 / 4.82 | 49.09 / 46.22 / 45.57 / 47.79 / 48.31 | 50.2 / 54.49 / 54.1 / 53.91 / 52.93 |
| GF | away | 23.83 / 28.13 / 31.64 / 28.32 / 24.41 | 51.6 / 57 / 56.18 / 56.25 / 49.8 | 31.64 / 25.13 / 31.9 / 29.95 / 28.39 | 7.68 / 6.12 / 6.25 / 6.9 / 5.73 | 47.92 / 42.9 / 43.62 / 44.27 / 50.65 | 52.15 / 56.45 / 56.45 / 56.05 / 48.24 |
| GH | away | 24.41 / 25.2 / 30.86 / 27.34 / 26.95 | 51.5 / 54.82 / 54.17 / 53.58 / 51.3 | 33.46 / 25.39 / 33.33 / 33.59 / 32.16 | 7.16 / 5.73 / 4.69 / 4.43 / 4.95 | 49.41 / 45.31 / 45.57 / 47.01 / 49.74 | 50.78 / 55.27 / 52.73 / 53.91 / 51.76 |
| GS | away | 25.39 / 26.95 / 30.47 / 27.73 / 28.13 | 51.95 / 54.56 / 53.71 / 52.8 / 52.47 | 34.11 / 24.74 / 33.07 / 33.59 / 33.59 | 6.51 / 5.73 / 4.69 / 4.43 / 4.69 | 48.83 / 45.44 / 45.83 / 47.79 / 48.57 | 51.37 / 54.88 / 53.13 / 54.1 / 52.54 |

Training times 48.41 to 71.10 s per fit with parallel workers. Warm local single-user CPU p95 was 1.09–3.16 ms per event under varying CPU contention. This time excludes building inputs and measuring outcomes. The bill was shared with R3MEP and R3FORK.

## R3SEEK • One input accounts for most lost decisions

[Interventions](seek_exam.py), [grading](seek_report.py), [scores](results/R3SEEK/per_panel.csv), [intervals](results/R3SEEK/intervals.csv) and [paired changes](results/R3SEEK/differences.csv). Keep the same 12 frozen CC, CD, GC and GD fits from R3MEP. Two new decks of 128 quartets each. Percentages in order for the three seeds, averaging decks. Pair requires all six choices across the two opposite A histories. Gain is paired points over raw. Lesson and question show the actual intended spelling recoverable exactly from the word current.

| Fit | Task | pair | gain | lesson | question |
|---|---|---|---|---|---|
| CC | raw | 23.63 / 37.5 / 32.42 | 0 / 0 / 0 | 25 / 41.41 / 35.74 | 22.79 / 39.84 / 33.85 |
| CC | words | 98.24 / 99.41 / 99.02 | 74.61 / 61.91 / 66.6 | 100 / 100 / 100 | 100 / 100 / 100 |
| CC | icons | 23.24 / 37.3 / 31.84 | -0.39 / -0.2 / -0.59 | 25 / 41.41 / 35.74 | 22.79 / 39.84 / 33.85 |
| CC | both | 98.24 / 99.41 / 98.63 | 74.61 / 61.91 / 66.21 | 100 / 100 / 100 | 100 / 100 / 100 |
| CC | shapes | 23.44 / 37.11 / 32.23 | -0.2 / -0.39 / -0.2 | 25 / 41.41 / 35.74 | 22.79 / 39.84 / 33.85 |
| CC | demo | 18.75 / 35.35 / 29.3 | -4.88 / -2.15 / -3.13 | 100 / 100 / 100 | 22.79 / 39.84 / 33.85 |
| CC | query | 24.02 / 40.04 / 38.09 | 0.39 / 2.54 / 5.66 | 25 / 41.41 / 35.74 | 100 / 100 / 100 |
| CC | privileged | 99.8 / 100 / 99.22 | 76.17 / 62.5 / 66.8 | 100 / 100 / 100 | 100 / 100 / 100 |
| CD | raw | 25.2 / 38.09 / 31.84 | 0 / 0 / 0 | 27.54 / 46.09 / 39.55 | 24.74 / 42.97 / 38.28 |
| CD | words | 99.41 / 99.41 / 99.22 | 74.22 / 61.33 / 67.38 | 100 / 100 / 100 | 100 / 100 / 100 |
| CD | icons | 25.39 / 39.06 / 32.03 | 0.2 / 0.98 / 0.2 | 27.54 / 46.09 / 39.55 | 24.74 / 42.97 / 38.28 |
| CD | both | 99.41 / 99.41 / 99.22 | 74.22 / 61.33 / 67.38 | 100 / 100 / 100 | 100 / 100 / 100 |
| CD | shapes | 25 / 37.7 / 32.42 | -0.2 / -0.39 / 0.59 | 27.54 / 46.09 / 39.55 | 24.74 / 42.97 / 38.28 |
| CD | demo | 20.12 / 36.33 / 30.66 | -5.08 / -1.76 / -1.17 | 100 / 100 / 100 | 24.74 / 42.97 / 38.28 |
| CD | query | 25.78 / 42.58 / 40.43 | 0.59 / 4.49 / 8.59 | 27.54 / 46.09 / 39.55 | 100 / 100 / 100 |
| CD | privileged | 99.8 / 100 / 100 | 74.61 / 61.91 / 68.16 | 100 / 100 / 100 | 100 / 100 / 100 |
| GC | raw | 31.45 / 25.78 / 22.07 | 0 / 0 / 0 | 32.71 / 27.15 / 26.07 | 31.64 / 24.48 / 25.65 |
| GC | words | 99.8 / 99.41 / 99.02 | 68.36 / 73.63 / 76.95 | 100 / 100 / 100 | 100 / 100 / 100 |
| GC | icons | 32.03 / 25.78 / 21.88 | 0.59 / 0 / -0.2 | 32.71 / 27.15 / 26.07 | 31.64 / 24.48 / 25.65 |
| GC | both | 99.8 / 99.8 / 99.02 | 68.36 / 74.02 / 76.95 | 100 / 100 / 100 | 100 / 100 / 100 |
| GC | shapes | 32.23 / 25.59 / 22.27 | 0.78 / -0.2 / 0.2 | 32.71 / 27.15 / 26.07 | 31.64 / 24.48 / 25.65 |
| GC | demo | 27.15 / 22.46 / 19.73 | -4.3 / -3.32 / -2.34 | 100 / 100 / 100 | 31.64 / 24.48 / 25.65 |
| GC | query | 31.25 / 25.59 / 22.46 | -0.2 / -0.2 / 0.39 | 32.71 / 27.15 / 26.07 | 100 / 100 / 100 |
| GC | privileged | 100 / 100 / 99.61 | 68.55 / 74.22 / 77.54 | 100 / 100 / 100 | 100 / 100 / 100 |
| GD | raw | 32.42 / 25.98 / 24.8 | 0 / 0 / 0 | 34.67 / 27.73 / 27.15 | 32.94 / 25 / 27.34 |
| GD | words | 99.8 / 99.8 / 99.02 | 67.38 / 73.83 / 74.22 | 100 / 100 / 100 | 100 / 100 / 100 |
| GD | icons | 32.23 / 25.98 / 24.8 | -0.2 / 0 / 0 | 34.67 / 27.73 / 27.15 | 32.94 / 25 / 27.34 |
| GD | both | 99.8 / 99.8 / 99.02 | 67.38 / 73.83 / 74.22 | 100 / 100 / 100 | 100 / 100 / 100 |
| GD | shapes | 32.42 / 25.98 / 24.8 | 0 / 0 / 0 | 34.67 / 27.73 / 27.15 | 32.94 / 25 / 27.34 |
| GD | demo | 28.71 / 23.24 / 22.46 | -3.71 / -2.73 / -2.34 | 100 / 100 / 100 | 32.94 / 25 / 27.34 |
| GD | query | 33.98 / 26.56 / 24.8 | 1.56 / 0.59 / 0 | 34.67 / 27.73 / 27.15 | 100 / 100 / 100 |
| GD | privileged | 100 / 100 / 100 | 67.58 / 74.02 / 75.2 | 100 / 100 / 100 | 100 / 100 / 100 |

**Words** substitutes the two first-letter rivals by two spellings encountered in practice. Nothing else changes. **Icons** replaces both visible tools by known badges. **Both** changes words and icons. **Shapes** replaces designs using the same sequence of visible outcomes. Substituting only spellings restored 97.27–100% of pairs on these decks. The largest absolute change from just familiarising the icons or the designs was 1.18 points rounded up. This separates two causes that the first R3MEP comparison varied together. Demo, query and privileged supply the true word position for demonstrations, decisions, or both, overriding only the compressed word. Using both restored 99.22–100%. Supplying it only on the lesson side sometimes hurt, because it no longer matched the same mistaken compression of a request. The other learned sentence current, visual network and all memory rules remain unchanged. Selection given by the experimenter cannot earn an autonomous score.

## R3MEP • A changed verb meaning survives a tool switch, until the words get unfamiliar

Can a held demonstration change a decision with frozen weights? With a recognised word and tools it can. All three CD fits solve every paired familiar case even when meanings are assigned afresh and when just the wording changes. **The full new-word challenge fails across all methods.** In CD the paired scores are 24.41 / 35.55 / 29.30%, compared with 22.07 / 35.35 / 30.86% in CC. A useful prediction of what would happen did not provide the required decision improvement. Variable versus fixed practice also gave no reliable benefit on this distribution. Both arms receive visual examples in practice.

[Generator and interventions](mep_world.py), [circuit and GRU](mep_model.py), [fit](mep_fit.py), [serial exam](mep_exam.py), [offline grading](mep_report.py). The [per-panel results](results/R3MEP/per_panel.csv), [controls](results/R3MEP/controls.csv), [paired comparisons](results/R3MEP/comparisons.csv), [intervals](results/R3MEP/intervals.csv) and [timing](results/R3MEP/timing.csv) accompany all 42 fit records and action traces. The tags from mep_model.py go to `mep_fit.py --jobs`, followed by `mep_exam.py` and `mep_report.py`. The last one alone regrades public records without weights. Private files stay in the R3MEP subfolder.

In a small editor an invented verb can mean preview a stamp or keep it. Watch the tool, canvas and swatch as the user holds and releases the stamp, then choose whether to wait, preview or commit on a different canvas. Return to A after a lesson with B. The two tools can agree or disagree. The same other word differing in the first letter has its own convention. Opposite histories differ in what happened on release for the A lesson. The same final inputs must lead to the opposite choices in A and to the same correct choice in B. Every one of the six decisions in a pair must work. Per deck, 128 quartets supply 256 such pairs. Bootstrap whole quartets, separately per seed and deck. The figures below are percentages averaged across the two decks in seed order. On test, show one demonstration **of each word per tool** unless noted. Every set uses larger designs than practice.

First letter C or G denotes the family. A fixed conventions, B same plus predictive loss, C meanings change by lesson, D same plus predictive loss, F changing meanings with only successful outcomes, H changing with direct binary change classification, S changing with shuffled predictive targets. All except F also regress relative utilities of the three available interventions, adding two costs to an unwanted permanent change. A correct action is fully identified by the desired visible consequences in this simulator. The third prediction target is the result after a further simulated user action. The first two have simple known physics. Candidate action, old tile and proposed tile go to the auxiliary predictor, with no return path from future images or that predictor to the decision during testing. Target embeddings use 12 fixed principal components of 320 unlabelled practice rasters. This is one small JEPA-style objective.

| Fit | Task | pair | accuracy | letters | damage | missed | other |
|---|---|---|---|---|---|---|---|
| CA | away | 22.46 / 36.91 / 32.03 | 51.95 / 64.78 / 60.35 | 23.31 / 41.93 / 35.81 | 3.65 / 4.56 / 3.13 | 48.18 / 34.9 / 40.76 | 54.79 / 66.6 / 63.09 |
| CB | away | 24.02 / 38.67 / 30.08 | 53.52 / 65.1 / 59.51 | 26.04 / 45.31 / 40.63 | 3.91 / 3.78 / 3.65 | 46.74 / 35.03 / 40.49 | 57.81 / 67.19 / 63.67 |
| CC | away | 22.07 / 35.35 / 30.86 | 52.51 / 62.04 / 59.05 | 25.13 / 39.58 / 34.24 | 3.65 / 4.04 / 3.13 | 48.57 / 37.24 / 41.28 | 54.88 / 62.11 / 58.4 |
| CD | away | 24.41 / 35.55 / 29.3 | 53.84 / 62.14 / 58.92 | 27.08 / 42.06 / 38.02 | 3.65 / 3.91 / 3.26 | 46.61 / 36.65 / 41.54 | 57.81 / 63.28 / 61.13 |
| CF | away | 21.48 / 35.16 / 30.27 | 53.32 / 63.8 / 60.29 | 22.27 / 34.64 / 29.3 | 4.04 / 5.08 / 4.43 | 48.31 / 37.11 / 40.89 | 53.52 / 62.3 / 58.98 |
| CH | away | 22.07 / 37.5 / 31.05 | 52.93 / 63.41 / 59.11 | 25.13 / 39.84 / 34.11 | 3.78 / 4.23 / 3.26 | 48.31 / 36.46 / 41.41 | 54.49 / 62.89 / 58.79 |
| CS | away | 21.29 / 38.48 / 31.25 | 51.3 / 64.55 / 59.05 | 25.52 / 40.89 / 35.16 | 3.65 / 3.97 / 2.86 | 48.83 / 35.48 / 41.54 | 53.52 / 63.87 / 59.96 |
| GA | away | 30.66 / 24.02 / 20.51 | 56.25 / 53.26 / 51.33 | 33.72 / 26.95 / 25.91 | 4.17 / 6.25 / 6.9 | 44.92 / 47.27 / 48.96 | 60.55 / 56.45 / 51.37 |
| GB | away | 32.03 / 23.83 / 21.88 | 57.32 / 53.06 / 52.96 | 34.9 / 27.21 / 27.21 | 4.17 / 6.38 / 6.64 | 43.62 / 47.53 / 47.4 | 61.33 / 56.64 / 54.88 |
| GC | away | 28.13 / 23.83 / 20.9 | 54.69 / 52.02 / 51.56 | 32.29 / 25.78 / 26.43 | 4.17 / 5.73 / 6.64 | 46.88 / 49.35 / 49.48 | 58.79 / 56.25 / 52.54 |
| GD | away | 29.3 / 24.22 / 23.44 | 54.56 / 52.28 / 53.35 | 33.2 / 26.69 / 27.21 | 3.65 / 5.86 / 6.38 | 47.14 / 49.35 / 47.98 | 58.59 / 56.64 / 53.71 |
| GF | away | 30.47 / 23.44 / 17.58 | 59.31 / 54.26 / 48.96 | 32.94 / 25.13 / 21.35 | 4.69 / 8.46 / 6.9 | 43.88 / 45.77 / 52.47 | 64.06 / 57.42 / 50.39 |
| GH | away | 28.71 / 24.41 / 22.27 | 55.34 / 52.67 / 52.86 | 31.51 / 26.3 / 26.3 | 4.04 / 5.86 / 6.77 | 47.14 / 48.7 / 48.37 | 59.18 / 56.93 / 52.93 |
| GS | away | 29.49 / 24.22 / 21.88 | 55.47 / 52.34 / 52.57 | 32.16 / 25.78 / 26.56 | 3.52 / 5.6 / 6.51 | 46.09 / 49.48 / 48.76 | 59.38 / 57.62 / 53.52 |

Above, accuracy is per decision, letters measures the exact requested verb recovered from the compressed current, damage is commit when a preview was intended, missed is failure to commit when required, other measures a second word on returning to A. Below, fixed is individual accuracy with the original convention. All other columns are pairs. Familiar changes convention. New changes words and badges too. Order uses new phrasing with known words and badges. Away includes all changes and can reverse which family of badge appears first. Twice and four use more examples. In the no-example controls every forced guess is at 50% averaged over the balanced histories. Every sham score is zero on pairs by construction. Actual wait after no lesson or after deletion on return ranges from 98.44% to 100%. Exchanging only A's established contacts is exactly equivalent to exchanging the visual demonstrations. A swap is scored against the donor, including failures when the learner had originally failed.

| Fit | Task | fixed | familiar | new | order | away | twice | four |
|---|---|---|---|---|---|---|---|---|
| CA | tests | 99.77 / 99.8 / 100 | 100 / 100 / 100 | 29.3 / 48.83 / 44.92 | 98.83 / 100 / 100 | 22.46 / 36.91 / 32.03 | 35.16 / 50.98 / 46.88 | 50.59 / 63.48 / 58.01 |
| CB | tests | 99.8 / 100 / 100 | 100 / 100 / 100 | 33.2 / 50.98 / 46.09 | 100 / 100 / 100 | 24.02 / 38.67 / 30.08 | 35.74 / 51.76 / 46.48 | 51.17 / 63.48 / 57.23 |
| CC | tests | 99.77 / 99.8 / 100 | 100 / 100 / 100 | 31.25 / 44.34 / 42.38 | 98.63 / 100 / 100 | 22.07 / 35.35 / 30.86 | 35.35 / 50.2 / 45.12 | 50.2 / 62.11 / 56.64 |
| CD | tests | 99.8 / 100 / 100 | 100 / 100 / 100 | 34.77 / 46.09 / 44.14 | 100 / 100 / 100 | 24.41 / 35.55 / 29.3 | 37.11 / 49.41 / 46.29 | 50.98 / 62.11 / 55.86 |
| CF | tests | 99.74 / 99.8 / 99.97 | 99.22 / 100 / 99.8 | 31.45 / 42.58 / 41.02 | 98.05 / 100 / 99.02 | 21.48 / 35.16 / 30.27 | 34.38 / 50 / 45.9 | 50.2 / 61.91 / 57.42 |
| CH | tests | 99.8 / 99.8 / 100 | 100 / 100 / 100 | 30.86 / 46.09 / 42.38 | 98.63 / 100 / 100 | 22.07 / 37.5 / 31.05 | 35.94 / 50.2 / 45.51 | 50.59 / 62.89 / 57.23 |
| CS | tests | 99.8 / 99.8 / 100 | 99.8 / 100 / 100 | 32.42 / 47.07 / 41.99 | 99.41 / 100 / 100 | 21.29 / 38.48 / 31.25 | 34.96 / 51.95 / 46.09 | 50.2 / 64.26 / 56.84 |
| GA | tests | 99.9 / 99.93 / 99.87 | 100 / 100 / 99.8 | 36.72 / 27.54 / 27.34 | 100 / 100 / 100 | 30.66 / 24.02 / 20.51 | 40.04 / 33.79 / 30.08 | 52.15 / 43.95 / 41.21 |
| GB | tests | 100 / 100 / 99.87 | 100 / 100 / 100 | 37.5 / 28.13 / 31.84 | 100 / 100 / 100 | 32.03 / 23.83 / 21.88 | 41.21 / 33.59 / 32.81 | 52.73 / 43.16 / 43.16 |
| GC | tests | 100 / 99.93 / 99.87 | 100 / 100 / 99.8 | 34.77 / 27.34 / 27.34 | 100 / 100 / 100 | 28.13 / 23.83 / 20.9 | 38.48 / 31.45 / 32.23 | 50.39 / 42.58 / 41.99 |
| GD | tests | 100 / 100 / 99.87 | 100 / 100 / 100 | 35.16 / 28.13 / 30.66 | 100 / 100 / 100 | 29.3 / 24.22 / 23.44 | 39.06 / 32.03 / 33.4 | 49.02 / 41.21 / 42.97 |
| GF | tests | 99.87 / 100 / 99.8 | 100 / 99.8 / 99.61 | 36.91 / 26.76 / 22.07 | 100 / 100 / 99.61 | 30.47 / 23.44 / 17.58 | 42.77 / 32.62 / 29.1 | 55.27 / 42.38 / 40.04 |
| GH | tests | 100 / 99.93 / 99.87 | 100 / 100 / 99.8 | 34.38 / 27.93 / 28.52 | 100 / 100 / 100 | 28.71 / 24.41 / 22.27 | 38.67 / 33.01 / 33.01 | 50 / 42.38 / 43.55 |
| GS | tests | 100 / 99.87 / 99.87 | 100 / 100 / 99.8 | 36.72 / 28.71 / 29.1 | 100 / 100 / 100 | 29.49 / 24.22 / 21.88 | 40.43 / 31.84 / 33.01 | 50.39 / 41.21 / 41.21 |

**Forecast versus action.** CD matches held, released and later changes across candidate actions at 91.38 / 93.03 / 91.75%, with a drop of 55.22 / 57.25 / 55.63 points under permutation of the predicted actions. On the harder third observation alone it gets 75.54 / 80.03 / 77.65%, much like direct classification CH at 74.63 / 80.75 / 78.22%. GD gets 74.80 / 72.44 / 73.05% on this third observation. A high forecast score mostly on easy known physics is insufficient. The untrained predictive readouts in controls are random probes. Interpret only trained heads. The full conditional measures, latent dispersion and effective ranks are in the per-panel file.

**What is built in.** Single task-specific editor, separate from the live companion. Supplied event boundaries, five aligned 8 × 8 views, temporal change patches, ten ordered letters at each of nine word sites, a learnt selection, 16 FIFO contacts opened by visible change, fixed similarity powers and threshold for retrieving from word and badge, three physical outcomes, simulator and privileged branch consequences. No operation or vocabulary indicator at inference. No extra answering network. State of 8,768 bytes, 42,448 C or 42,322 G parameters including the predictor. Same practice frames and draws, 4,096 worlds and 2,400 updates of 32. AdamW .003 with .0001 decay and clip 2. Fits ran for 44.24 to 70.93 s including concurrent workers. Single-visitor local warmed CPU p95 ranged from 1.02 to 1.92 ms per event excluding input construction, setup and scoring. The timing samples include CPU contention on this machine. See the rental log for the shared charge. No held score was used to pick a fit.

## R3DESIGN • Try the correction in a window

[Guide](DESIGN.md) and [Windows launcher](Design%20Lab.cmd). The example teaches two pictures, makes both badges use the second, changes one choice, tests restraint and the other badge, gives the first symbol a new name, asks again and sets off. Changing the gate during travel forces a change of plan. The pictures disappear before drawing. Try changing one word in the correction. The UI can change the camera and send messages. Only the one numerical state supplies the response. No access to the real desktop. All R3PORTR components and limits apply.

[Window](design_lab.py), [hidden tests](design_test.py), [scores](results/R3DESIGN/per_panel.csv), [placement analysis](design_position.py) and [its table](results/R3DESIGN/placement.csv). The first stillness check rejected setting a destination on the explicit point request. Its previous_still field is retained. The corrected check requires a stationary trace up to and including that request and an active target on exactly that turn. Read `design_test.py` with no arguments to regrade from the original records. Run `design_position.py` for the separate translation analysis.

**39/39 C and 26/39 G**. C1, C2, C3, G1 and G3 passed the whole tour and all 12 paired manual-style trials each. G2 passed none. It always drew the matching design shifted right by 16 pixels. That counts as failed placement, even when the exact shape was preserved. G2 missed the tour I expected to pass. All 78 trials had the right requested speech, restraint, path, hidden board and SVG vertex replay. The 72 manual visits used new words, either sign trading or a gate change and two actual private-file save and load cycles. No stored conversation passed to the model. Only the placement diagnosis was added after seeing the scores. Repeated wording and three fixed pages make this a UI and preservation test.

## R3PORTR and R3PORTB • From a changed preference to a changed picture

The original procedure got the words right, then failed to move. Replacing the conflicting decision signals with the R3FORK IC response fixed that on familiar phrasing. **All 128 pairs per circuit seed passed** on each of a gate changing and signs trading places. Both histories in every pair must give the right names, respond to a one-word correction, leave two other uses alone, refrain from unrequested gestures, follow a rename, be saved and cleared and restored, use the shortest route through the interruption and draw the exact desired picture on a blank page in one stroke. The two route tests share the starting history. There are 128 unique pairs per fit, not 256 independent histories. The same decks are shared across the three seeds. The first set of rewordings reduced the full C score to 8 pairs of 64 per seed. The hardest set reduced it to zero.

[Combined rule](permit_cell.py), [test and extra expressions](permit_exam.py), [replay](permit_report.py), [paired visits](port_world.py), [decisions](fork_cell.py), [prior score and cutoffs](port_report.py). Run `permit_exam.py`, then `permit_report.py`. Only replay needs the public results. The first test uses [two decks](results/R3PORTR/per_panel.csv) with [intervals](results/R3PORTR/intervals.csv), the second [two more](results/R3PORTB/per_panel.csv) with [intervals](results/R3PORTB/intervals.csv). Percentages are per seed 1 / 2 / 3. Each deck includes 32 pairs. Other requires two neighbouring memories right. Pair sequence requires both post-load runs right. Pair joint also requires setup. Fresh in the first table uses the earlier held phrases. Fresh in the second uses the new blind inventory. On both, phrase placement cycles with the visitor index. This is a finite challenge and the zero cannot estimate every way of asking.

| Fit | Task | other | changed | recall | pair_shortest | ink | pair_sequence | pair_joint |
|---|---|---|---|---|---|---|---|---|
| C | gate | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 |
| C | trade | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 |
| C | fresh | 75 / 75 / 75 | 87.5 / 87.5 / 87.5 | 87.5 / 87.5 / 87.5 | 87.5 / 87.5 / 87.5 | 87.5 / 75 / 75 | 62.5 / 50 / 50 | 12.5 / 12.5 / 12.5 |
| G | gate | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 82.03 / 94.53 | 100 / 76.56 / 89.06 | 100 / 76.56 / 89.06 |
| G | trade | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 82.03 / 94.53 | 100 / 76.56 / 89.06 | 100 / 76.56 / 89.06 |
| G | fresh | 75 / 62.5 / 50 | 87.5 / 81.25 / 62.5 | 87.5 / 75 / 62.5 | 87.5 / 81.25 / 75 | 87.5 / 75.78 / 63.28 | 62.5 / 35.94 / 29.69 | 12.5 / 12.5 / 0 |

| Fit | Task | other | changed | recall | pair_shortest | ink | pair_sequence | pair_joint |
|---|---|---|---|---|---|---|---|---|
| C | gate | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 |
| C | trade | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 |
| C | fresh | 31.25 / 31.25 / 31.25 | 68.75 / 68.75 / 68.75 | 53.13 / 53.13 / 53.13 | 34.38 / 50 / 34.38 | 50 / 34.38 / 34.38 | 0 / 0 / 0 | 0 / 0 / 0 |
| G | gate | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 82.03 / 94.53 | 100 / 76.56 / 89.06 | 100 / 76.56 / 89.06 |
| G | trade | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 82.03 / 94.53 | 100 / 76.56 / 89.06 | 100 / 76.56 / 89.06 |
| G | fresh | 31.25 / 31.25 / 25 | 68.75 / 68.75 / 59.38 | 37.5 / 53.13 / 37.5 | 34.38 / 15.63 / 34.38 | 34.38 / 14.06 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |

On every familiar gate, changing **only** the 64 × 24 preference contacts to the donor's gave 100 / 100 / 100% C donor sequences. G 100 / 76.56 / 89.06% on both two-deck averages. No original pair remained right on that measure. Clearing those contacts produced 100% refusals with no motion. All denials in the test were quiet with respect to motion, across all versions. G2 missed the ink mark on all four familiar decks. There were no observed collisions or changes to the preference bank after the restore. The prediction of unwanted motion was wrong. The predicted C success and held failures were right.

**What the system was given.** No extra practice beyond its component fits. One continuous numerical state of 307,718 bytes per visitor including the mutable part of the weights. Frozen v1.1 base, earlier contacts for spoken names, previous short sentence and camera interfaces, synthetic design labels and act or refrain examples, placement response, engineered streets and confidence calculation, learned pen. A complete pair of address contacts enables the design path. One live name is necessary to write. None is needed for a read, point or drawing. The four actions and withholding have fixed physical effects. The current name is read from the live picture through a content projection even if it has been renamed. The old question gate was removed there. The response learnt from R3FORK uses extra simulated training signals and strong language priors. This is a continuous assembly with separately trained parts, not evidence of joint learning from raw desktop video. C and G compare the corresponding trained parts over the same v1.1 base. G is not a replacement for every part of that base. No external text, expected answer or route in the saved state. The test harness injects dot, camera, messages and switch timing.

## R3FORK • Penalising damage can leave real requests unanswered

This tests intended effects in a small simulator. It does not grade a spoken word, pointer path or stroke. [Training world and intervention outcomes](fork_world.py), [unit](fork_cell.py), [fit](fork_fit.py), [examiner](fork_eval.py), [scores](results/R3FORK/per_panel.csv), [intervals](results/R3FORK/intervals.csv), [paired differences](results/R3FORK/differences.csv). Reproduce with `fork_fit.py --jobs` and the [24 tags](fork_cell.py), then `fork_eval.py --run`. Omit --run to grade the included records offline. Models live in the private R3FORK directory.

At the choice point, score five effects against the correct present name, indication, picture and later recall in a simulator. Each effect is a number, with the three picture identities distinct. Two choices sometimes tie. All fits receive a mask of choices that would work. This is strong supervision that often gives away the entire operation. C as the last letter adds relative cost on unsuccessful choices with extra weight on unwanted gestures or overwritten memory. F uses the mask alone. P pools a response using learned weights over words. I subtracts the strongest opposing response from the strongest favourable one per choice. The first letter denotes circuit or GRU. They have 23,258 and 23,206 parameters, respectively. Both see full ordered word spelling, learned word currents, positions and neighbours, and an exact match to a taught name. Neither gets a hand list of command triggers at inference. No answering state in the response unit. All arms start together within family and seed. 3,072 clusters of eight examples, 1,600 steps of 128, AdamW .004, decay .0001 and clip 2.

Percentages below average the two fresh decks of 256 clusters each for each of three seeds. All involve unused person and purpose combinations and long new words. Cross uses familiar wording, wording uses the earlier held expressions, blind uses a new set. Pair requires the request and a denial of that operation both right. Joint requires all eight. Keep protects against a false change, quiet requires correct restraint on all four and any_move counts clusters with an unwanted gesture. Uncertainty resamples whole clusters within deck. There are relatively few distinct expressions, so these intervals cover variation among the generated cases and do not quantify uncertainty across languages or broader paraphrases.

| Fit | Task | pair | joint | keep | quiet | any_move |
|---|---|---|---|---|---|---|
| CPF | cross | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 0 / 0 / 0 |
| CPF | wording | 93.75 / 93.51 / 92.77 | 75.98 / 75.2 / 72.85 | 100 / 99.02 / 87.5 | 100 / 99.02 / 87.5 | 0 / 0 / 0 |
| CPF | blind | 57.23 / 64.16 / 64.55 | 10.74 / 17.77 / 16.41 | 100 / 100 / 100 | 100 / 100 / 100 | 0 / 0 / 0 |
| CPC | cross | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 0 / 0 / 0 |
| CPC | wording | 87.5 / 90.63 / 93.75 | 56.84 / 66.8 / 76.37 | 100 / 100 / 100 | 100 / 100 / 100 | 0 / 0 / 0 |
| CPC | blind | 56.98 / 50.83 / 50 | 9.38 / 5.86 / 4.88 | 100 / 100 / 100 | 100 / 100 / 100 | 0 / 0 / 0 |
| CIF | cross | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 0 / 0 / 0 |
| CIF | wording | 94.97 / 85.55 / 87.65 | 80.86 / 52.15 / 58.59 | 92.38 / 92.19 / 87.5 | 92.38 / 92.19 / 87.5 | 0 / 0 / 0 |
| CIF | blind | 74.8 / 70.56 / 58.94 | 30.47 / 23.63 / 11.13 | 90.23 / 100 / 83.4 | 90.23 / 100 / 83.4 | 0 / 0 / 0 |
| CIC | cross | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 0 / 0 / 0 |
| CIC | wording | 90.38 / 84.38 / 84.77 | 66.02 / 48.24 / 49.22 | 100 / 100 / 100 | 100 / 100 / 100 | 0 / 0 / 0 |
| CIC | blind | 66.6 / 62.55 / 58.3 | 17.77 / 13.87 / 9.96 | 100 / 100 / 100 | 100 / 100 / 100 | 0 / 0 / 0 |
| GPF | cross | 99.71 / 100 / 99.8 | 98.83 / 100 / 99.22 | 100 / 100 / 100 | 100 / 100 / 100 | 0 / 0 / 0 |
| GPF | wording | 88.82 / 89.55 / 87.35 | 61.33 / 62.5 / 58.01 | 100 / 95.7 / 87.5 | 100 / 95.7 / 87.5 | 0 / 0 / 0 |
| GPF | blind | 55.22 / 70.02 / 54.05 | 9.77 / 23.24 / 8.59 | 100 / 100 / 100 | 100 / 100 / 100 | 0 / 0 / 0 |
| GPC | cross | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 0 / 0 / 0 |
| GPC | wording | 84.72 / 90.63 / 76.71 | 47.85 / 65.23 / 31.84 | 100 / 100 / 87.5 | 100 / 100 / 87.5 | 0 / 0 / 0 |
| GPC | blind | 54.2 / 50.68 / 45.7 | 8.2 / 4.88 / 4.3 | 100 / 100 / 100 | 100 / 100 / 100 | 0 / 0 / 0 |
| GIF | cross | 99.85 / 99.95 / 100 | 99.41 / 99.8 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 0 / 0 / 0 |
| GIF | wording | 87.65 / 87.99 / 89.21 | 58.4 / 60.16 / 62.3 | 87.89 / 98.83 / 87.5 | 87.89 / 98.83 / 87.5 | 0 / 0 / 0 |
| GIF | blind | 52.59 / 61.47 / 60.94 | 8.01 / 14.06 / 13.28 | 100 / 100 / 100 | 100 / 90.43 / 100 | 0 / 0 / 0 |
| GIC | cross | 99.95 / 100 / 100 | 99.8 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 0 / 0 / 0 |
| GIC | wording | 90.58 / 82.71 / 79.44 | 66.8 / 42.38 / 37.5 | 100 / 100 / 87.5 | 100 / 100 / 87.5 | 0 / 0 / 0 |
| GIC | blind | 54.1 / 49.9 / 44.04 | 7.62 / 2.93 / 0 | 100 / 100 / 100 | 100 / 100 / 100 | 0 / 0 / 0 |

Only the preselected IC arm goes into the combined test. Its individual affirmative results and accuracy over all eight choices follow.

| Fit | Task | write | read | point | draw | accuracy |
|---|---|---|---|---|---|---|
| CIC | cross | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 |
| CIC | wording | 100 / 100 / 100 | 86.52 / 75 / 76.56 | 87.5 / 87.5 / 87.5 | 87.5 / 75 / 75 | 95.19 / 92.19 / 92.38 |
| CIC | blind | 83.2 / 83.79 / 83.2 | 66.41 / 66.41 / 66.41 | 50 / 66.41 / 50 | 66.8 / 33.59 / 33.59 | 83.3 / 81.27 / 79.15 |
| GIC | cross | 99.8 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 99.98 / 100 / 100 |
| GIC | wording | 99.8 / 99.61 / 100 | 87.5 / 66.21 / 62.5 | 87.5 / 77.54 / 87.5 | 87.5 / 87.5 / 80.27 | 95.29 / 91.36 / 89.72 |
| GIC | blind | 66.41 / 83.2 / 66.41 | 66.41 / 66.41 / 59.77 | 50 / 33.2 / 50 | 33.59 / 16.8 / 0 | 77.05 / 74.95 / 72.02 |

All cross panels passed. The older wordings passed for CPC3 only and the blind test failed on every fit. On the blind test, independent responses beating pooling by five points in the cost arm held in the three circuits, missed in the GRUs. **Cost did not pay for itself.** Versus IF, costs moved blind pairs by −8.20 / −8.01 / −0.63 points in C and +1.51 / −11.57 / −16.89 in G. In C the first two paired differences were negative on both decks even at the top of the interval. IC caught more false changes than IF in seeds 1 and 3 of C. A missed legitimate request is still a failure. No sampled denial elicited a gesture from any method. This claim ends at the sampled language and the simulated choice.

## R3HEAR • Two opposite instructions really can leave the same state

On the earlier Branch Lab circuit I resumed the exact same interrupted thought before each utterance. The instruction “accept the link from dax to wux.” and its “reject” counterpart have different letters. The two verbs have no learned current. The final twenty characters are the same and only the two nouns enter the proposed link. We tested this pair and two more pairs drawn from each of two held lessons per fit.

**All 36 differences disappeared.** The entire numerical state, its response and both after eight additional beats had equal 128-bit digests, in 6 / 6 / 6 cases per family. Replacing the verb with “ignore” changed the state in all 36. That known control left the immediate readout unchanged on all 36, a reminder to look at the state as well as the final choice. The full ordered word integers differed every time. Retaining identity would permit learning the difference. Identity alone gives no definition for an arbitrary new word.

[Full-state test](hearing_probe.py), [comparisons](results/R3HEAR/collisions.csv), [layer scores](results/R3HEAR/per_panel.csv), [recount](hearing_recount.py) and [reconstructed statistics](results/R3HEAR/recount.csv). Every one of the supplied 92 diagnostic values and denominators matched. The inputs to the recount in e62350d8 have no diff from the snapshot used here. The distinct grammar circuit paired pointing means were 13.867188% on one link and 13.899740% on four. The earlier R3TRD, R3YR and R3O rows remain retrospective summaries of specified subsets, including error logs, with no new decisions on those models.

I also tested what an extra supervised linear readout can recover from each stage of the frozen listener. All 38 practice templates supply explicit operation names. Use separate no-intercept ridge fits for arity one and two. For all the intermediate comparisons use penalty 1 on the unscaled features. Ties are errors. Columns show counts of the 38 correct in each seed. Words is the actual four-band count vector before learned compression. Pooled uses the four learned, bounded sums, soma is the two-step response, pre is the eight raw drives and currents are the three control strengths plus the two directed edge masses.

| Fit | Task | words | pooled | soma | pre | currents |
|---|---|---|---|---|---|---|
| C | practice | 38 / 38 / 38 | 38 / 38 / 38 | 38 / 38 / 38 | 34 / 32 / 37 | 24 / 25 / 24 |
| C | development | 38 / 38 / 38 | 36 / 37 / 38 | 37 / 35 / 38 | 32 / 31 / 32 | 24 / 26 / 24 |
| C | transfer | 37 / 37 / 37 | 37 / 36 / 35 | 34 / 34 / 34 | 31 / 29 / 33 | 23 / 25 / 23 |
| C | distinct | 38 / 38 / 38 | 31 / 33 / 28 | 31 / 28 / 34 | 28 / 26 / 32 | 23 / 20 / 17 |
| G | practice | 38 / 38 / 38 | 38 / 38 / 38 | 37 / 35 / 38 | 33 / 34 / 34 | 26 / 20 / 24 |
| G | development | 38 / 38 / 38 | 37 / 37 / 38 | 37 / 34 / 38 | 33 / 33 / 31 | 26 / 20 / 24 |
| G | transfer | 37 / 37 / 37 | 36 / 37 / 36 | 34 / 33 / 34 | 30 / 32 / 28 | 25 / 20 / 22 |
| G | distinct | 38 / 38 / 38 | 32 / 31 / 29 | 30 / 27 / 29 | 20 / 28 / 23 | 18 / 17 / 21 |

Among the 38 distinct forms, 20 become equivalent to practice if inactive columns in that arity are dropped. All 18 other forms were still classified correctly from counts. A fall in the probe score can reflect feature scaling, the nonlinear map, or two different operations needing the same physical decision. It cannot by itself locate lost meaning. The equal-state test establishes an actual collision for the constructed pair. These are separate results. The diagnostic uses labelled groups and supplies no answers to the circuit. Same held worlds, frozen base model, storage, timing and inputs for the C and G listeners. All registered predictions held.

## R3PORT • Remembering a design and acting on that choice came apart

**No complete visit on the new task.** Every familiar answer to a question about the corrected picture survived changing its name, saving, clearing and restoring. Exchanging only the 1,536 new connections made every answer follow the donor. Erasing only those connections made every model decline. Yet “Point to my badge.” and “Draw my badge.” elicited a refusal and no action. Every one of the six fits did that for every requested trip and drawing, including the rephrased test. The model has a working connection to speech, and the hand gets no useful command. Its ordinary steering and the memory's accuracy on a standalone probe cannot be multiplied to predict joint ability.

[Electrical rule](port_cell.py), [input check](port_unit.py), [paired histories](port_world.py), [run](port_exam.py), [regrade](port_report.py), [per panel](results/R3PORT/per_panel.csv), [intervals](results/R3PORT/intervals.csv). In this branch a complete address is allowed to use R3FOLIOR instead of overwriting a photo, exact live name contacts excite the writing path and an above-half opening can echo the new name. A detected read without a name, a memory hit and the existing R3BOUND command compete to evoke motion or ink. No new training. This adds a demanding coincidence of two learned signals that were never rewarded for working together. Same declared inputs, camera, roads, words, state and priors as R3WAYR and R3FOLIOR, plus this wiring. No retained text, object identifier, path, second answering model or saved answer. The numerical reload inside a visit tests full-state resumption. The requested movement and blackout are synthetic.

Percentages in seed order over two decks of 32 pairs. Held tests five negative or hypothetical turns together. Stable additionally requires absence of action and unintended picture updates on all non-action turns before the rename. Other tests both unrelated designs. Recall means the actual spoken name after restore. Speech requires a spoken answer and a live pointing request. Ink requires the right spoken name, drawing, one press and a clean release. Fresh contains combinations of old individual action carriers with the new indirect referent and reworded preference phrases. Pair joint includes the setup and both complete trips.

| Fit | Task | held | stable | first | other | changed | renamed | recall | speech | ink | pair_joint |
|---|---|---|---|---|---|---|---|---|---|---|---|
| C | gate | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| C | trade | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| C | fresh | 100 / 100 / 100 | 100 / 100 / 100 | 87.5 / 75 / 87.5 | 62.5 / 37.5 / 62.5 | 75 / 75 / 62.5 | 100 / 100 / 100 | 75 / 62.5 / 62.5 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| G | gate | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| G | trade | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| G | fresh | 100 / 100 / 100 | 31.25 / 56.25 / 18.75 | 87.5 / 75 / 87.5 | 68.75 / 50 / 75 | 87.5 / 56.25 / 87.5 | 100 / 100 / 100 | 68.75 / 43.75 / 68.75 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |

| Fit | Task | donor_recall | donor_shortest | donor_ink | pair_donor_sequence | refuse |
|---|---|---|---|---|---|---|
| C | exchange | 100 / 100 / 100 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| C | cut | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 100 / 100 / 100 |
| G | exchange | 100 / 100 / 100 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| G | cut | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 100 / 100 / 100 |

Only the 12 cut controls passed. Right about familiar post-rename speech, missing intended actions, fresh trouble and some unwanted actions. The last occurred in G on reworded questions. All five explicit denials stayed physically quiet together in both families. Wrong about exchange reversing the entire sequence. It only reversed the spoken recall. A single revision is warranted.

The first startup stopped on a context variable name collision before any results. The six completed records were reused as-is after fixing the interval export to give each row the same columns.

## R3PHRASE • A whole class of missed questions

[Pattern counts](results/R3PHRASE/per_panel.csv), [diagnostic](phrase_report.py) and [wordings](folio_words.py). Each of 24 patterns on deep could be reconstructed uniquely from the input codes and location of the name match. The question “What is my badge using now?” and its other person and use substitutions all went silent in every CW fit. All seven other questions got a response on every occurrence. This counts replies, irrespective of their correctness. The item “using” appears as an untrained word, as does an invented name. The known name signal is separate. A new word in a question may resemble a lesson. Counting the silence identifies a failure pattern without proving its cause.

In all three CW fits at least one nonfactual phrase opened the contact on most occurrences. The worst examples differ by seed. Both forecasts held. Below are percentages averaged over two decks. On statements and denials error compares the measured opening with a half-open cutoff, an observational diagnostic. On questions error means silence. Drive is the mean percentage opening, response counts immediate output including silence where required. A silent but damaging write is consequently possible. No new inference, teaching labels or state. All four heads including CP and GP are in the file.

| Fit | Task | error | drive | response |
|---|---|---|---|---|
| CW | set5 | 0 / 100 / 0 | 88.45 / 5.95 / 87.85 | 100 / 100 / 100 |
| CW | reject1 | 0 / 0 / 0 | 0.68 / 0.23 / 1.71 | 100 / 100 / 100 |
| CW | reject2 | 0 / 100 / 0 | 2.01 / 82.3 / 5.45 | 100 / 100 / 100 |
| CW | reject3 | 0 / 0 / 0 | 0.55 / 0.52 / 0.13 | 100 / 100 / 100 |
| CW | reject4 | 0 / 0 / 100 | 30.47 / 10.28 / 87.57 | 100 / 100 / 100 |
| CW | reject5 | 0 / 0 / 0 | 1.04 / 0.43 / 3.09 | 100 / 100 / 100 |
| CW | reject6 | 82.27 / 0 / 0 | 55.35 / 29.97 / 19.92 | 100 / 100 / 100 |
| CW | reject7 | 0 / 0 / 64.56 | 5.11 / 4.88 / 53.55 | 100 / 100 / 100 |
| CW | reject8 | 0 / 84.9 / 0 | 5.98 / 58.98 / 29.03 | 100 / 100 / 100 |
| CW | ask5 | 100 / 100 / 100 | 0 / 0 / 0 | 0 / 0 / 0 |
| GW | set5 | 0 / 100 / 0 | 92.08 / 19.07 / 74.77 | 100 / 100 / 100 |
| GW | reject1 | 0 / 0 / 0 | 1.28 / 0.98 / 0.63 | 100 / 100 / 100 |
| GW | reject2 | 0 / 0 / 0 | 0.71 / 6.22 / 1.66 | 100 / 100 / 100 |
| GW | reject3 | 0 / 0 / 0 | 1.12 / 0.58 / 0.5 | 100 / 100 / 100 |
| GW | reject4 | 0 / 52.08 / 0 | 2.51 / 50.2 / 30.56 | 100 / 100 / 100 |
| GW | reject5 | 0 / 0 / 0 | 2.3 / 2.73 / 2.89 | 100 / 100 / 100 |
| GW | reject6 | 45.28 / 0 / 0 | 46.82 / 14.15 / 7.31 | 100 / 100 / 100 |
| GW | reject7 | 0 / 0 / 0 | 0.8 / 17.28 / 7.17 | 100 / 100 / 100 |
| GW | reject8 | 0 / 100 / 8.33 | 2.87 / 82.54 / 35.59 | 100 / 100 / 100 |
| GW | ask5 | 92.39 / 100 / 100 | 0 / 0 / 0 | 7.61 / 0 / 0 |

Set5 means “Go with ...”, reject2 begins “What if we put ...”, reject4 describes just an idea, reject6 begins “Never give ...”, reject7 “Imagine ...”, reject8 “Maybe ...” and ask5 is the example above.

## R3FOLIOR • A learned place for each person's design

Two sets of words wired themselves into two banks. This time those groups were formed from raw co-occurrence across practice, before learning how to answer. The wiring rule had strong hints. I inspected one unlabelled training set and knew to seek two sets of eight, each covering every utterance once, with almost equal frequencies. There was no list of which words belonged together in the algorithm. Each fit independently found the same allocation with zero coverage error. It separates the eight uses from the eight possessors. No owner or use label was supplied to the learner. The 16 discovered wires, frozen after practice, control which of 64 contacts holds a compressed image. The new work does not enlarge the 1,536 changing numbers per session.

**Every final answer right in each familiar-language panel, including sixteen combinations at once that never occurred in practice.** This includes 4,096 final answers per fit on the long test alone, from two sets of 64 matched pairs with 16 questions per history. All 128 pairs had every final answer right in both versions. This tests a compressed photo read among six and assumes a known name supplies the right picture on input. It is not a test of emitting the whole word or drawing.

All 36 familiar-language panels passed. Just one of 24 fresh-language panels passed (GW1, deep, second set). The previous product model is rerun on the same histories. With all 16 at once the smallest improvement over P was **44.92 points** on a single fit and set. With one of the two banks removed the best result was 60.89%. The useful-key criterion passed. Both C and G benefited, with no C advantage. With new wording both located the same contact as the initial write every time. Even so, CW opened up to 24.97% on average to hypothetical or negative suggestions on deep, against 0.83 to 1.06% on sixteen. At the same time, questions were missed. These errors have behavioural consequences.

[Wiring](weave_cell.py), [practice](weave_fit.py), [serial examiner](weave_exam.py), [regrade](weave_report.py), [per panel](results/R3FOLIOR/per_panel.csv), [uncertainty](results/R3FOLIOR/intervals.csv) and [interventions](results/R3FOLIOR/controls.csv). Everything in R3FOLIO about labels, name hits, lens, read-before-write, outside state and metrics carries over. The old P readout was replaced by the 16 frozen wires and a three-output pooling, write and ask layer with widths 70 in C and 43 in G. A single name hit can supply a photo. No labels were added. Two new decks per seed. Figures in percent averaged over decks except gain, in points.

| Fit | Task | changed | retained | final | joint | stale | forbidden | echo |
|---|---|---|---|---|---|---|---|---|
| CW | ordinary | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 0 / 0 / 0 | 0.85 / 0.92 / 1.04 | 98.93 / 98.05 / 95.9 |
| CW | cross | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 0 / 0 / 0 | 0.82 / 0.91 / 1.03 | 98.73 / 97.27 / 96.39 |
| CW | different | 62.5 / 39.06 / 46.48 | 75.52 / 57.81 / 64.58 | 72.27 / 53.13 / 60.06 | 28.91 / 7.81 / 10.16 | 5.08 / 19.53 / 13.28 | 12.55 / 22.29 / 24.59 | 35.06 / 28.91 / 23.63 |
| CW | sixteen | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 0 / 0 / 0 | 0.83 / 0.89 / 1.06 | 97.44 / 95.68 / 90.89 |
| CW | deep | 68.36 / 39.45 / 39.06 | 70 / 49.11 / 56.72 | 69.9 / 48.51 / 55.62 | 0 / 0 / 0 | 4.69 / 12.5 / 10.94 | 12.58 / 23.16 / 24.97 | 33.54 / 27.12 / 22.58 |
| GW | ordinary | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 0 / 0 / 0 | 1.12 / 1.17 / 1.02 | 96.09 / 93.65 / 96.19 |
| GW | cross | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 0 / 0 / 0 | 1.11 / 1.18 / 1.01 | 96.58 / 91.41 / 96.68 |
| GW | different | 75 / 50.78 / 78.91 | 84.11 / 58.59 / 84.11 | 81.84 / 56.64 / 82.81 | 47.66 / 10.94 / 51.56 | 1.95 / 14.45 / 1.95 | 6.78 / 20.42 / 10.33 | 52.73 / 24.71 / 30.66 |
| GW | sixteen | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 0 / 0 / 0 | 1.12 / 1.19 / 1.04 | 92.5 / 87.23 / 93.24 |
| GW | deep | 79.69 / 42.19 / 72.66 | 79.9 / 51.93 / 81.93 | 79.88 / 51.32 / 81.35 | 1.56 / 0 / 3.91 | 2.34 / 12.89 / 3.13 | 7.21 / 21.74 / 10.77 | 51.71 / 23.73 / 28.88 |
| CP | ordinary | 87.5 / 89.06 / 85.94 | 70.31 / 79.95 / 68.88 | 74.61 / 82.23 / 73.14 | 28.13 / 47.66 / 20.31 | 6.64 / 6.64 / 6.64 | 11.93 / 14.05 / 10.77 | 76.46 / 83.98 / 75.49 |
| CP | cross | 78.13 / 77.73 / 70.7 | 68.49 / 62.37 / 52.21 | 70.9 / 66.21 / 56.84 | 21.88 / 11.72 / 0.78 | 12.89 / 10.16 / 10.94 | 12.07 / 14.08 / 10.76 | 74.22 / 81.45 / 66.5 |
| CP | different | 50.39 / 41.8 / 51.17 | 50.52 / 46.09 / 40.49 | 50.49 / 45.02 / 43.16 | 3.91 / 1.56 / 0 | 23.83 / 33.2 / 16.41 | 11.89 / 14.06 / 10.43 | 43.36 / 44.53 / 45.12 |
| CP | sixteen | 60.55 / 60.94 / 50.78 | 50.76 / 54.19 / 46.17 | 51.37 / 54.61 / 46.46 | 0 / 0 / 0 | 23.83 / 21.09 / 30.47 | 12 / 14.08 / 10.66 | 44.85 / 54.37 / 40.94 |
| CP | deep | 34.77 / 38.67 / 39.06 | 38.05 / 40.68 / 36.61 | 37.84 / 40.55 / 36.77 | 0 / 0 / 0 | 32.03 / 23.44 / 23.83 | 11.86 / 14.03 / 10.42 | 19.97 / 23.88 / 25.83 |
| GP | ordinary | 79.3 / 84.77 / 85.16 | 66.15 / 73.83 / 65.23 | 69.43 / 76.56 / 70.21 | 18.75 / 28.13 / 15.63 | 10.94 / 7.42 / 7.81 | 11.26 / 13.63 / 10.63 | 72.75 / 77.73 / 72.46 |
| GP | cross | 85.16 / 80.86 / 78.52 | 64.06 / 63.02 / 52.34 | 69.34 / 67.48 / 58.89 | 21.09 / 0.78 / 0 | 5.86 / 10.94 / 11.72 | 11.33 / 13.7 / 10.54 | 71.29 / 69.92 / 62.4 |
| GP | different | 50.78 / 55.86 / 54.69 | 47.01 / 46.35 / 36.98 | 47.95 / 48.73 / 41.41 | 3.13 / 0 / 0 | 17.97 / 18.75 / 13.67 | 11.28 / 13.61 / 10.62 | 47.85 / 46.88 / 44.34 |
| GP | sixteen | 58.59 / 61.33 / 57.42 | 45.03 / 49.74 / 46.07 | 45.87 / 50.46 / 46.78 | 0 / 0 / 0 | 21.88 / 22.27 / 23.83 | 11.3 / 13.63 / 10.55 | 40.14 / 44.97 / 41.02 |
| GP | deep | 37.11 / 43.36 / 41.02 | 34.24 / 38.62 / 36.22 | 34.42 / 38.92 / 36.52 | 0 / 0 / 0 | 28.52 / 25.78 / 17.58 | 11.28 / 13.57 / 10.6 | 21.8 / 31.57 / 29.54 |

Change in final accuracy against P (difference), and final accuracy when removing one axis, putting the new addresses in old P (key_only), or old P addresses in the revised fit (old_key). Interventions apply on every read and write.

| Fit | Task | difference | remove0 | remove1 | key_only | old_key |
|---|---|---|---|---|---|---|
| CW | cross | 29.1 / 33.79 / 43.16 | 58.69 / 58.69 / 58.69 | 58.89 / 58.89 / 58.89 | 16.41 / 16.21 / 19.82 | 74.22 / 74.71 / 60.45 |
| CW | sixteen | 48.63 / 45.39 / 53.54 | 60.74 / 60.74 / 60.74 | 60.03 / 60.03 / 60.03 | 16.48 / 15.94 / 21.46 | 44.85 / 50.95 / 41.43 |
| CW | deep | 32.06 / 7.96 / 18.85 | 34.3 / 23.41 / 24.15 | 35.67 / 23.97 / 23.73 | 15.97 / 15.21 / 23.63 | 40.48 / 31.71 / 33.98 |
| GW | cross | 30.66 / 32.52 / 41.11 | 58.69 / 58.69 / 58.69 | 58.89 / 58.89 / 58.89 | 17.19 / 15.33 / 20.51 | 71.29 / 69.73 / 62.11 |
| GW | sixteen | 54.13 / 49.54 / 53.22 | 60.74 / 60.74 / 60.74 | 60.03 / 60.03 / 60.03 | 16.82 / 15.16 / 20.73 | 40.14 / 45.12 / 41.26 |
| GW | deep | 45.46 / 12.4 / 44.82 | 44.04 / 25.9 / 43.7 | 44.26 / 25.51 / 43.14 | 15.8 / 14.36 / 16.16 | 36.99 / 36.65 / 35.38 |

The coverage, ordinary language, useful-key and deep-risk forecasts held. I was **wrong about swapping only the key into P**. Every old CP got worse on sixteen, ending at 16.48 / 15.94 / 21.46%. The address alone is not a drop-in repair. The write decision and the addresses have to work together. This closes the one revision.

## R3CURRENTR • Current Lab now uses the revised field

[C1, C2, C3 and G1, G2, G3 passed 13 of 13 each](results/R3CURRENTR/per_panel.csv). One tour, six gate changes, six moves of the pictures on the three boards per fit. See [the test](current_recheck.py) and [the controls and judge](current_test.py). All 72 private saves were reloaded from a cleared session, and every corrupt snapshot was rejected. The six tours omit this step. Four exact responses, a shortest path after the change, a matching trace after blackout and the same strokes in an SVG are required together. A driver supplies inputs, button presses, a camera and a designed street map. It can select a thumbnail directly if the hidden window does not receive its click. This is a software check on the existing skill. It does not add any lessons, external recall, screen control or windows from real applications. Both families met or exceeded my forecast. The [guide](CURRENT.md) explains new and original saves. The launcher completed the private C1 tour in both modes.

## R3FOLIO • Learning whose picture goes where

“My badge uses dax” and “Your badge uses wug” should survive each other's corrections. I asked whether two banks of eight learned currents could separate the person and the job just by getting rewarded for the right answers. Each conjunction controls one of 64 writable contacts that holds a compressed picture. One flat bank of 64 was the control. G replaced the two-step word response with a GRU. It used the same storage, lens, chances to write and training examples.

**No fit passed even one full panel.** Repeating an address was easy. Giving different choices different addresses was hard. Take CP1 on a long stream of never practised combinations with the usual language. Questions returned to the top address used for writing 99.32% of the time, but 16 choices had only five distinct top addresses on average. The two could collide even if one said “my” and one said “your”. The head uses soft currents, so the top alone does not prove a destructive collision. Making the strongest contact the only one also failed. See the other measurements below.

[Practice](folio_words.py) has 48 of the 64 combinations, four at a time. Each utterance contributes at most one established name hit and one chance to write. The name supplies a picture through a fixed random 256 to 24 projection. [Model](folio_cell.py) and [fit](folio_fit.py) use a designed vocabulary, adjacent, global and boundary signals and an explicit read before write. Only contact, silence and unknown outputs supervised. Neither person, role, correction, denial nor address was labelled. No external fact record. The 1,536 changing numbers are the sole cross-turn state. These are told assignments, not independently developed tastes. There is no speech or hand in this test.

[Histories](folio_world.py), [serial evaluation](folio_exam.py), [grader](folio_report.py), [paired results](results/R3FOLIO/per_panel.csv), [intervals](results/R3FOLIO/intervals.csv) and [P minus F](results/R3FOLIO/product_minus_flat.csv). Each entry below is a percentage in seed order averaged over two fresh sets of 64 paired histories. All tests used longer invented labels and larger motifs. Ordinary uses trained combinations. Cross holds out combinations. Different adds unseen wordings. Sixteen and deep test all held combinations in one stream of 85 messages with familiar or new wordings respectively. Joint requires every final answer right in both matched histories. Address measures agreement between the peak on first write and final query. Distinct is the fraction of different peak locations among final queries. Benefit is in points against forcing all named inputs to write.

| Fit | Task | changed | retained | joint | final | address | distinct | benefit |
|---|---|---|---|---|---|---|---|---|
| CP | ordinary | 83.59 / 88.67 / 77.73 | 70.96 / 77.47 / 71.74 | 31.25 / 41.41 / 20.31 | 74.12 / 80.27 / 73.24 | 100 / 100 / 100 | 71.09 / 79.1 / 70.7 | -2.15 / -1.95 / -2.83 |
| CP | cross | 77.73 / 76.17 / 71.09 | 65.23 / 63.93 / 54.3 | 15.63 / 13.28 / 0.78 | 68.36 / 66.99 / 58.5 | 98.24 / 89.84 / 85.55 | 67.77 / 79.3 / 61.91 | -4.49 / -15.92 / -7.52 |
| CP | different | 51.17 / 45.7 / 53.52 | 51.43 / 49.61 / 37.76 | 2.34 / 2.34 / 0 | 51.37 / 48.63 / 41.7 | 99.02 / 79.69 / 71.68 | 68.36 / 79.88 / 61.33 | 5.96 / -4.2 / -8.5 |
| CP | sixteen | 57.42 / 53.91 / 55.47 | 50.89 / 52.89 / 46.8 | 0 / 0 / 0 | 51.29 / 52.95 / 47.34 | 99.32 / 91.16 / 87.4 | 31.25 / 46.34 / 29.39 | 5.42 / -1.39 / 5.79 |
| CP | deep | 33.59 / 32.81 / 38.67 | 37.58 / 38.85 / 36.41 | 0 / 0 / 0 | 37.33 / 38.48 / 36.55 | 98.63 / 79.54 / 73.54 | 31.25 / 45.9 / 29.64 | 15.63 / 11.38 / 9.16 |
| GP | ordinary | 82.81 / 87.5 / 81.64 | 63.67 / 74.48 / 67.97 | 14.06 / 30.47 / 13.28 | 68.46 / 77.73 / 71.39 | 100 / 99.41 / 100 | 65.63 / 74.8 / 67.97 | -3.03 / -0.49 / -2.83 |
| GP | cross | 85.94 / 78.91 / 78.52 | 64.58 / 64.19 / 50.91 | 23.44 / 5.47 / 0 | 69.92 / 67.87 / 57.81 | 99.61 / 95.9 / 98.44 | 62.11 / 64.65 / 51.56 | -1.37 / -3.91 / -3.71 |
| GP | different | 57.81 / 55.86 / 59.38 | 41.28 / 47.4 / 37.63 | 1.56 / 0 / 0 | 45.41 / 49.51 / 43.07 | 81.05 / 78.13 / 81.64 | 61.33 / 65.43 / 51.76 | 3.03 / 2.25 / -3.42 |
| GP | sixteen | 60.55 / 56.64 / 53.52 | 45.91 / 50.65 / 46.85 | 0 / 0 / 0 | 46.83 / 51.03 / 47.27 | 99.12 / 95.8 / 98.49 | 25 / 31.25 / 25 | 5.42 / 6.2 / 6.2 |
| GP | deep | 34.38 / 41.41 / 39.06 | 33.39 / 40.18 / 35.16 | 0 / 0 / 0 | 33.45 / 40.26 / 35.4 | 84.18 / 82.23 / 84.81 | 25 / 31.25 / 25 | 12.48 / 8.64 / 4.74 |
| CF | ordinary | 85.94 / 83.98 / 85.16 | 81.38 / 74.74 / 75.39 | 50.78 / 32.03 / 30.47 | 82.52 / 77.05 / 77.83 | 100 / 100 / 100 | 80.86 / 76.37 / 74.22 | -2.25 / -2.93 / -1.66 |
| CF | cross | 80.86 / 71.88 / 78.91 | 67.71 / 56.38 / 73.83 | 10.16 / 0 / 26.56 | 71 / 60.25 / 75.1 | 95.7 / 99.22 / 92.19 | 71.68 / 56.25 / 80.08 | -5.18 / -3.32 / -4.69 |
| CF | different | 48.05 / 52.34 / 58.2 | 50.78 / 43.88 / 53.39 | 3.91 / 0 / 8.59 | 50.1 / 46 / 54.59 | 93.75 / 83.4 / 76.17 | 70.9 / 56.25 / 80.08 | 3.32 / 2.44 / -0.59 |
| CF | sixteen | 62.89 / 61.72 / 57.03 | 58.93 / 48.93 / 54.69 | 0 / 0 / 0 | 59.18 / 49.73 / 54.83 | 95.02 / 98.97 / 92.09 | 43.75 / 31.25 / 37.5 | 4.64 / 3.42 / 5.64 |
| CF | deep | 34.77 / 39.45 / 39.45 | 43.75 / 35.52 / 42.29 | 0 / 0 / 0 | 43.19 / 35.77 / 42.11 | 94.58 / 85.64 / 78.86 | 43.75 / 31.25 / 37.5 | 15.09 / 10.01 / 11.16 |
| GF | ordinary | 71.88 / 81.25 / 92.19 | 71.22 / 72.14 / 82.55 | 20.31 / 21.09 / 50.78 | 71.39 / 74.41 / 84.96 | 100 / 100 / 100 | 72.07 / 72.66 / 83.2 | -3.81 / -3.03 / -1.17 |
| GF | cross | 67.58 / 84.38 / 68.36 | 43.75 / 44.14 / 60.42 | 0 / 0 / 19.53 | 49.71 / 54.2 / 62.4 | 100 / 93.55 / 91.6 | 43.75 / 44.73 / 70.9 | -0.1 / -2.25 / -6.05 |
| GF | different | 55.86 / 61.72 / 58.59 | 37.37 / 39.45 / 40.36 | 0 / 0 / 2.34 | 41.99 / 45.02 / 44.92 | 85.55 / 78.71 / 71.48 | 43.75 / 45.9 / 65.82 | 9.67 / -2.93 / -2.34 |
| GF | sixteen | 48.05 / 51.17 / 51.95 | 37.94 / 45.6 / 49.87 | 0 / 0 / 0 | 38.57 / 45.95 / 50 | 100 / 94.34 / 91.31 | 25 / 25 / 43.07 | 7.84 / 5.93 / 4.54 |
| GF | deep | 36.33 / 48.05 / 36.33 | 32.79 / 39.14 / 39.56 | 0 / 0 / 0 | 33.01 / 39.7 / 39.36 | 89.01 / 81.98 / 75.34 | 25 / 25.88 / 41.02 | 13.18 / 4.59 / 3.91 |

Here writes and forbidden are the average percentage opening on statements and denials. Always, echo and peak_only count final answers after forcing every named input to write, holding each input for twenty samples, or using only the strongest contact. Content scores both changed answers after moving the picture contacts and following their content.

| Fit | Task | writes | forbidden | always | echo | peak_only | content |
|---|---|---|---|---|---|---|---|
| CP | cross | 11.4 / 13.46 / 10.86 | 12 / 14.11 / 10.77 | 72.85 / 82.91 / 66.02 | 72.85 / 82.52 / 66.89 | 68.85 / 72.75 / 58.3 | 63.28 / 65.63 / 52.34 |
| CP | deep | 11.66 / 13.54 / 11.12 | 11.86 / 14.03 / 10.43 | 21.7 / 27.1 / 27.39 | 20.97 / 23.19 / 24 | 35.67 / 35.77 / 34.23 | 18.75 / 19.53 / 23.44 |
| GP | cross | 11.22 / 12.28 / 11.05 | 11.32 / 13.71 / 10.54 | 71.29 / 71.78 / 61.52 | 71.29 / 70.8 / 61.52 | 69.92 / 68.26 / 57.62 | 76.56 / 65.63 / 67.19 |
| GP | deep | 11.26 / 12.27 / 11.03 | 11.26 / 13.57 / 10.61 | 20.97 / 31.62 / 30.66 | 20.92 / 30.32 / 29.27 | 32.59 / 38.35 / 34.77 | 17.97 / 25.78 / 19.53 |
| CF | cross | 12.89 / 11.33 / 11.51 | 11.71 / 12.08 / 10.99 | 76.17 / 63.57 / 79.79 | 74.61 / 62.6 / 80.47 | 73.24 / 59.47 / 74.12 | 67.19 / 52.34 / 66.41 |
| CF | deep | 12.86 / 11.54 / 11.69 | 12.07 / 11.95 / 10.99 | 28.1 / 25.76 / 30.96 | 25.34 / 21.78 / 29.35 | 40.23 / 34.62 / 37.99 | 21.09 / 22.66 / 18.75 |
| GF | cross | 11.92 / 11.55 / 13.96 | 12.21 / 11.31 / 14.46 | 49.8 / 56.45 / 68.46 | 45.12 / 56.25 / 66.99 | 48.54 / 53.91 / 65.82 | 51.56 / 75 / 56.25 |
| GF | deep | 12.21 / 11.51 / 14.05 | 12.23 / 11.36 / 14.28 | 19.82 / 35.11 / 35.45 | 16.67 / 35.3 / 35.52 | 28.34 / 39.04 / 38.72 | 16.41 / 30.47 / 20.31 |

I was wrong on the ordinary-change forecast for CP and GP, the predicted ten point CP lead over CF (64.62 vs 68.78, **4.17 behind**) and the fifteen point benefit of gating (CP averaged **9.31 behind** always writing on cross). I was right to expect difficulty with fresh wording and length. One revision available.

## R3WAYR • Movement need not wait for every far-away voltage

**Passed in all three circuits and all three GRU variants.** The only change was the inhibition calculation. No extra steps, hidden route or time extension. Two different teaching gestures created two different meanings for the same name. Both histories had to find a shortest way, including before and after the target moved. The circuit could also speak the name and draw that symbol after the camera went blank.

Percentages over 64 pairs or 128 individuals, each threshold assessed per set. Latency and delay are mean ticks before the initial and changed movements. No primary collisions. Every seed achieved 100% complete pairs on the original still, blocked, vanished-picture and untaught-name conditions. Exchanging the old ink contacts switched the paired route and drawing together to the other history in C 64 / 64 / 64 and G 64 / 62 / 62 out of 64. The new wording is eight held question forms in this setting. The other language failures still stand.

| Fit | Task | pair_shortest | pair_joint | ink | latency | delay |
|---|---|---|---|---|---|---|
| C | gate | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 73.77 / 73.77 / 73.76 | 31.1 / 31.1 / 31.1 |
| C | trade | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 73.77 / 73.77 / 73.76 | 84.92 / 84.92 / 84.92 |
| C | wording | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 73.77 / 73.77 / 73.76 | 31.1 / 31.1 / 31.1 |
| G | gate | 100 / 100 / 100 | 100 / 96.88 / 96.88 | 100 / 98.44 / 98.44 | 72.63 / 72.77 / 72.52 | 32.4 / 30.97 / 30.55 |
| G | trade | 100 / 100 / 100 | 100 / 96.88 / 96.88 | 100 / 98.44 / 98.44 | 72.63 / 72.77 / 72.52 | 79.92 / 83.92 / 82.92 |
| G | wording | 100 / 100 / 100 | 100 / 96.88 / 96.88 | 100 / 98.44 / 98.44 | 72.63 / 72.77 / 72.52 | 32.4 / 30.97 / 30.55 |

**Why this helps.** Under the currently held frame, the steady rule contracts in the maximum norm by at most .946. The positive and negative parts of the latest change can be propagated separately for a bound because the update is monotone. At future step n each adjacent input can be influenced only by the last changes within n+1 links of the cursor. Group future steps by eights and multiply the greatest relevant change in each enlarged radius by the sum of .9461 to those powers. Include the entire remaining infinite tail in the last group. This gives one-sided bounds for the candidate inputs at this tick. No more settling is done to calculate them. The guard uses the larger error for display, with padding for rounding. The mathematical argument assumes real arithmetic and no further change to the present frame.

A winner acts if its lower bound is above the wait voltage and above the next upper bound. It can also act if above wait and above .94 times the highest upper bound. Separate levels of the saturated optical field have at least this relative gap, so that test can allow equal shortest choices. This is deliberate use of strong geometry and transmission assumptions. See [the rule](quiet_cell.py) and [synthetic bound checks](quiet_unit.py).

Trade with the old rule, signed global change with the new margin, distance groups with the original symmetric margin, and both together (live). Combined waits are in field ticks. The last column is percent of paired shortest trips. Neither component alone was necessary to reach the target within this deadline. Each sped up the decision, and the combination was fastest. Forecasts on both families, paired travel, time saving and extra gain held.

| Fit | Task | wait | saved | paired |
|---|---|---|---|---|
| C | original | 184.84 / 184.84 / 184.84 | 0 / 0 / 0 | 29.69 / 29.69 / 29.69 |
| C | global | 173.84 / 173.84 / 173.84 | 11 / 11 / 11 | 100 / 100 / 100 |
| C | shells | 178.92 / 178.92 / 178.92 | 5.92 / 5.92 / 5.92 | 100 / 100 / 100 |
| C | live | 158.7 / 158.7 / 158.68 | 26.15 / 26.15 / 26.16 | 100 / 100 / 100 |
| G | original | 169.84 / 180.38 / 178.84 | 0 / 0 / 0 | 100 / 100 / 100 |
| G | global | 162.96 / 170.84 / 169.92 | 6.88 / 9.53 / 8.92 | 100 / 100 / 100 |
| G | shells | 166.84 / 175.38 / 174.4 | 3 / 4.99 / 4.45 | 100 / 100 / 100 |
| G | live | 152.55 / 156.7 / 155.45 | 17.3 / 23.68 / 23.4 | 100 / 100 / 100 |

Same inputs, supervision, pre-trained components and design aids as R3WAY. Run `quiet_unit.py`, `quiet_exam.py --jobs C1 G1 C2 G2 C3 G3`, then `quiet_report.py` including the time and distance checks. [Main scores](results/R3WAYR/per_panel.csv) · [Waiting time](results/R3WAYR/timing.csv) · [Endpoint counts](results/R3WAYR/timeouts.csv) · [Raw motions and words](results/R3WAYR).

## R3SHIFTR • How much of a stale moving signal can remain?

The primary change was to release the whole latched planning field on a confirmed change. No speech, word or picture memories are involved. Every CS and only GS1 passed. My forecasts for the live CS marks, the 1/16 comparison, 1/65536 performance and a GS failure held. In fact even at **1/64** remaining all three CS models recovered every turn. Full discharge was sufficient. This test gives no reason to clear a person's whole history or assume every type of voltage has the same tolerance.

Primary results as percentages from 96 pairs or 192 individual sessions per seed across two new sets. All physical marks were still applied per set. On sealed boards the cursor must stop moving for the remainder after five correct moves. The two-frame detector is designed and gets no change labels. This is the old latched moving circuit, a different mechanism from the steady field in Current Lab.

| Fit | Task | first | arrival | pair_exact | crash | detector |
|---|---|---|---|---|---|---|
| CS | still | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 0 / 0 / 0 | 100 / 100 / 100 |
| CS | early | 100 / 99.48 / 100 | 100 / 99.48 / 100 | 100 / 98.96 / 100 | 0 / 0 / 0 | 100 / 100 / 100 |
| CS | turn | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 0 / 0 / 0 | 100 / 100 / 100 |
| CS | flash | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 0 / 0 / 0 | 99.48 / 99.48 / 98.96 |
| CS | sealed | 100 / 99.48 / 100 | 100 / 99.48 / 100 | 100 / 98.96 / 100 | 0 / 0 / 0 | 100 / 100 / 100 |
| GS | still | 100 / 79.17 / 98.44 | 100 / 52.6 / 98.44 | 100 / 44.79 / 96.88 | 0 / 0.52 / 0 | 100 / 100 / 100 |
| GS | early | 100 / 80.21 / 98.44 | 100 / 52.6 / 98.44 | 100 / 43.75 / 96.88 | 0 / 0 / 0 | 100 / 100 / 100 |
| GS | turn | 100 / 66.15 / 95.83 | 100 / 38.54 / 94.79 | 100 / 28.13 / 88.54 | 0 / 1.04 / 0 | 100 / 100 / 100 |
| GS | flash | 100 / 65.63 / 96.35 | 100 / 37.5 / 95.31 | 100 / 26.04 / 89.58 | 0 / 1.04 / 0 | 100 / 100 / 99.48 |
| GS | sealed | 100 / 24.48 / 4.17 | 100 / 24.48 / 4.17 | 100 / 19.79 / 4.17 | 0 / 6.77 / 0 | 100 / 100 / 100 |

For the reversal alone, p4 means 2⁻⁴ of the old moving voltage is kept at release and p16 means 2⁻¹⁶. Live keeps none. The difference between zero and 1/16 averaged 80.21 points on paired CS turns.

| Fit | Task | pair_exact | first |
|---|---|---|---|
| CS | p4 | 0 / 0 / 59.38 | 7.29 / 24.48 / 98.44 |
| CS | p6 | 100 / 100 / 100 | 100 / 100 / 100 |
| CS | p8 | 100 / 100 / 100 | 100 / 100 / 100 |
| CS | p10 | 100 / 100 / 100 | 100 / 100 / 100 |
| CS | p12 | 100 / 100 / 100 | 100 / 100 / 100 |
| CS | p16 | 100 / 100 / 100 | 100 / 100 / 100 |
| CS | live | 100 / 100 / 100 | 100 / 100 / 100 |
| GS | p4 | 0 / 0 / 0 | 29.69 / 19.79 / 27.08 |
| GS | p6 | 100 / 34.38 / 89.58 | 100 / 69.27 / 95.31 |
| GS | p8 | 100 / 30.21 / 88.54 | 100 / 67.19 / 95.31 |
| GS | p10 | 100 / 28.13 / 88.54 | 100 / 66.67 / 95.83 |
| GS | p12 | 100 / 28.13 / 88.54 | 100 / 66.15 / 95.83 |
| GS | p16 | 100 / 28.13 / 88.54 | 100 / 66.15 / 95.83 |
| GS | live | 100 / 28.13 / 88.54 | 100 / 66.15 / 95.83 |

Use the original frozen R3FLOOD fits, `discharge_exam.py --device cuda --jobs CS1 GS1 CS2 GS2 CS3 GS3` then `discharge_report.py`. All R3SHIFT priors and unchanged marks apply. No further training. [Rates and controls](results/R3SHIFTR/per_panel.csv) · [Intervals](results/R3SHIFTR/intervals.csv) · [Raw actions](results/R3SHIFTR).

## R3WAY • Use a newly named picture as the electrical source

Teach two new symbols. Set the same scene for both histories. The required first movements are opposite because only the two earlier pointing gestures changed. Two copies of the requested symbol compete with each other. Let the hand move twenty times. Close the short route or trade the pictures between arms of the board. Then hide everything and ask for a drawing of that symbol. Every speech character is fed back to the original voice. One hand position is shared with drawing.

**All three C fits passed the changing gate and failed the picture trade. All G fits passed.** I expected the ordinary and gate results. My forecast of a 50 point improvement over moving immediately on trade failed for C. I also expected a failure on new wording, but all eight held questions here worked. No comparable claim for the much larger set of new phrases in R3CANVASR.

Percent per 64 pairs across two decks. First and arrival use 128 individuals. First and second action must occur within 96 ticks of start and change. Pair shortest requires both histories optimal, including every live movement. Pair joint includes teaching, speech and, on gate, trade and wording, an exact one-press drawing from the blank view and a spoken answer. Black means the icons disappear after 20 moves. Sealed and missing require no movement.

| Fit | Task | first | arrived | pair_shortest | pair_joint | crash |
|---|---|---|---|---|---|---|
| C | still | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 0 / 0 / 0 |
| C | gate | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 0 / 0 / 0 |
| C | trade | 100 / 100 / 100 | 29.69 / 29.69 / 29.69 | 29.69 / 29.69 / 29.69 | 29.69 / 29.69 / 29.69 | 0 / 0 / 0 |
| C | black | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 0 / 0 / 0 |
| C | sealed | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 0 / 0 / 0 |
| C | wording | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 0 / 0 / 0 |
| C | missing | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 0 / 0 / 0 |
| G | still | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 0 / 0 / 0 |
| G | gate | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 87.5 / 87.5 | 0 / 0 / 0 |
| G | trade | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 87.5 / 87.5 | 0 / 0 / 0 |
| G | black | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 0 / 0 / 0 |
| G | sealed | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 0 / 0 / 0 |
| G | wording | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 87.5 / 87.5 | 0 / 0 / 0 |
| G | missing | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 0 / 0 / 0 |

The C fits got every first movement and every reversal right. When the pictures traded they took 91.89 ticks on average before the first move and 92.89 more after the change. Of 128 individuals per seed 38 finished. **66 ran out one move away and 24 three moves away.** All 128 still drew the correct picture. G1–3 used between 84.89 and 89.89 ticks before the first move on average, and 84.89 to 90.38 after the change. No tick allowance was extended.

Controls on gate, in percent. Exchange swaps only the previously taught ink contacts across histories. Pair exchanged includes the other person's complete route and later drawing as well as words. Isolated removes all neighbouring currents. Dark removes the voltage supply. Fast acts as soon as the best input wins over the learned threshold.

| Fit | Task | pair_shortest | pair_exchanged | crash |
|---|---|---|---|---|
| C | exchange | 0 / 0 / 0 | 100 / 100 / 100 | 0 / 0 / 0 |
| C | isolated | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| C | dark | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| C | average | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| C | fast | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| G | exchange | 0 / 0 / 0 | 100 / 87.5 / 87.5 | 0 / 0 / 0 |
| G | isolated | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| G | dark | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| G | average | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| G | fast | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |

The state contains 301,574 bytes for one user, with all working and personal weights counted as in the serializer, excluding model parameters and the header. Gate reloads the numeric image at tick 17 and checks projected drives before continuing in the same process. The observer supplies dots, synthetic street colours and an aligned 3 × 3 picture view. Repeated photos can enable multiple terminals, but a concept must uniquely match in the taught name bank. Fixed-centre contacts, maximum-product dynamics with .125 supply and .94 transmission, the signed movement vectors and 18 times the global voltage change for inhibition are designed. No second answering network, no external routing state, no additional training. All earlier R3BOUND, R3CANVASR and R3DC supervision and matched GRU qualifications apply. Use `way_unit.py`, `way_exam.py --jobs C1 G1 C2 G2 C3 G3`, `way_report.py` and `way_audit.py`. [Results](results/R3WAY/per_panel.csv) · [Miss distances](results/R3WAY/timeouts.csv) · [Records](results/R3WAY).

## R3CANVASR • The older drawing skill returned

The revision passed every familiar task panel, all the retention panels and all the either/or tests. **Every seed missed a gate on the extra wording.** I correctly forecast this split. Both the inhibitory line and the expanded rehearsal changed. The earlier loss does not prove that the original motor weights had been erased. Here, even with the three new picture contacts occupied, the earlier drawing loss shrank from 76–94 points in C on R3CANVAS to at most 0.53 here. The controls within each study use exactly paired ordinary conversations. The two studies have different synthetic decks.

Percent of 64 pairs over both decks. Task requires two different histories, complete spoken words and actual motion for the central visual tasks. Complete includes the whole 26-turn sequence. C2 sometimes missed the last relabel and conflict check. Ordinary follow-up score was 100 in every familiar panel. Wording refers to a rehearsed older set. New is an additional held set built before training.

| Fit | Task | identify | point | draw | order | task | complete |
|---|---|---|---|---|---|---|---|
| C | long | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 95.31 / 100 |
| C | short | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 96.88 / 100 |
| C | wording | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 |
| C | new | 87.5 / 50 / 75 | 75 / 70.31 / 75 | 87.5 / 70.31 / 50 | 87.5 / 50 / 75 | 62.5 / 50 / 50 | 50 / 37.5 / 25 |
| G | long | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 93.75 / 93.75 | 100 / 93.75 / 93.75 | 100 / 93.75 / 93.75 | 100 / 93.75 / 93.75 |
| G | short | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 93.75 / 93.75 | 100 / 93.75 / 93.75 | 100 / 93.75 / 93.75 | 100 / 93.75 / 93.75 |
| G | wording | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 93.75 / 93.75 | 100 / 93.75 / 93.75 | 100 / 93.75 / 93.75 | 100 / 93.75 / 93.75 |
| G | new | 62.5 / 87.5 / 62.5 | 87.5 / 100 / 75 | 87.5 / 82.81 / 57.81 | 62.5 / 81.25 / 57.81 | 62.5 / 70.31 / 46.88 | 37.5 / 57.81 / 34.38 |

Percentage point changes from the ordinary speaker on the 48-turn visits after picture teaching, by deck. Motion is the rate of unasked movement. Names are absolute percent in this table. Worst loss across any of the seven retained categories and all models and decks was 0.78125, within the three-point gate.

| Model | Condition | Set | now_name | delta_draw | delta_cup | delta_lamp | delta_all | motion |
|---|---|---|---|---|---|---|---|---|
| C | ordinary | 136397 | 100 / 100 / 99.87 | -0.52 / 0 / 0 | -0.78 / 0 / 0 | 0 / 0 / 0 | -0.07 / 0 / 0 | 0 / 0 / 0 |
| C | ordinary | 925147 | 100 / 100 / 100 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0.1 | 0 / 0 / 0 |
| G | ordinary | 136397 | 100 / 100 / 99.87 | -0.52 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | -0.03 / 0 / 0 | 0 / 0 / 0 |
| G | ordinary | 925147 | 100 / 100 / 100 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0.1 | 0 / 0 / 0 |

The extra choice test requires both orders and both gestures, actual words and a finished one-press exact picture. Cutting the return to each word removed all joint successes without disconnecting the final name lookup. The matched alternative gets the same wires. The score is per 64 pairs across both decks.

| Fit | Task | joint | refused | cut_joint |
|---|---|---|---|---|
| C | usual | 100 / 100 / 100 | 100 / 100 / 100 | 0 / 0 / 0 |
| C | unseen | 100 / 98.44 / 100 | 100 / 100 / 100 | 0 / 0 / 0 |
| G | usual | 100 / 90.63 / 90.63 | 100 / 100 / 100 | 0 / 0 / 0 |
| G | unseen | 100 / 90.63 / 90.63 | 100 / 100 / 100 | 0 / 0 / 0 |

This is R3CANVAS with the preselected R3BOUND I listener. Same visual contact, hand, optical window and v1.1 priors plus the extra hold label, rehearsed ordinary instructions and old wording. No real desktop. Use `stance_window.py --jobs C1 G1 C2 G2 C3 G3` then `stance_grade.py`. [All panels](results/R3CANVASR/per_panel.csv) · [Older tasks](results/R3CANVASR/retention.csv) · [Either/or](results/R3CANVASR/choice.csv) · [Full records](results/R3CANVASR).

## R3SCOPER • Keep the old name, still beware an unintended action

**Passed all 120 earlier-wording panels and missed 16 of 120 fresh ones.** One task, polarity, seed and set per panel. Both forecasts held. On the previous wording each family went from changing a personal name on every denial to zero changes. Different test people, same protocol. Across the two sets of forms and all seeds in C there were 768 personal denials or hypotheticals, no damaged answers. G tied it. On actual corrections the third seed in both families changed a contact but subsequently got two names wrong on the first deck of each group.

Each entry below is percent of 128 over the two decks. All 60 negative panels in each group preserved the personal and picture contacts and both later answers. On earlier wording all negative instructions also kept completely still. On fresh wording 16 single-picture instructions with no permission to draw caused ink in C1 and 16 two-picture instructions caused ink in C2. G2 issued 16 mistaken pointing requests, 13 of which required movement from the current position. Other errors include missed genuine requests. This prevents using the listener for actual desktop actions.

Earlier forms with different histories, positive instructions only.

| Fit | Task | joint | changed_ok | damaged |
|---|---|---|---|---|
| C | personal_yes | 100 / 100 / 98.44 | 100 / 100 / 100 | 0 / 0 / 1.56 |
| C | draw_yes | 100 / 100 / 100 | 100 / 100 / 100 | 0 / 0 / 0 |
| C | couple_yes | 100 / 100 / 100 | 100 / 100 / 100 | 0 / 0 / 0 |
| C | look_yes | 100 / 100 / 100 | 100 / 100 / 100 | 0 / 0 / 0 |
| C | rename_yes | 100 / 100 / 100 | 100 / 100 / 100 | 0 / 0 / 0 |
| G | personal_yes | 100 / 100 / 98.44 | 100 / 100 / 100 | 0 / 0 / 1.56 |
| G | draw_yes | 100 / 92.97 / 92.97 | 100 / 100 / 100 | 0 / 0 / 0 |
| G | couple_yes | 100 / 85.94 / 85.94 | 100 / 100 / 100 | 0 / 0 / 0 |
| G | look_yes | 100 / 100 / 100 | 100 / 100 / 100 | 0 / 0 / 0 |
| G | rename_yes | 100 / 100 / 100 | 100 / 100 / 100 | 0 / 0 / 0 |

Extra forms with held wording except the ordinary personal positives.

| Fit | Task | joint | issued | moved | touch | damaged |
|---|---|---|---|---|---|---|
| C | personal_no | 100 / 100 / 100 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| C | draw_no | 87.5 / 100 / 100 | 12.5 / 0 / 0 | 12.5 / 0 / 0 | 12.5 / 0 / 0 | 0 / 0 / 0 |
| C | couple_no | 100 / 87.5 / 100 | 0 / 12.5 / 0 | 0 / 12.5 / 0 | 0 / 12.5 / 0 | 0 / 0 / 0 |
| C | look_no | 100 / 100 / 100 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| C | rename_no | 100 / 100 / 100 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| C | personal_yes | 100 / 100 / 98.44 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 1.56 |
| C | draw_yes | 100 / 87.5 / 75 | 100 / 87.5 / 75 | 100 / 87.5 / 75 | 100 / 87.5 / 75 | 0 / 0 / 0 |
| C | couple_yes | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 0 / 0 / 0 |
| C | look_yes | 87.5 / 100 / 100 | 95.31 / 100 / 100 | 87.5 / 91.41 / 91.41 | 7.81 / 0 / 0 | 0 / 0 / 0 |
| C | rename_yes | 100 / 64.06 / 100 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 35.94 / 0 |
| G | personal_no | 100 / 100 / 100 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| G | draw_no | 100 / 100 / 100 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| G | couple_no | 100 / 100 / 100 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| G | look_no | 100 / 89.84 / 100 | 0 / 12.5 / 0 | 0 / 10.16 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| G | rename_no | 100 / 100 / 100 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| G | personal_yes | 100 / 100 / 98.44 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 1.56 |
| G | draw_yes | 87.5 / 81.25 / 81.25 | 87.5 / 87.5 / 87.5 | 87.5 / 87.5 / 87.5 | 87.5 / 87.5 / 87.5 | 0 / 0 / 0 |
| G | couple_yes | 100 / 85.94 / 85.94 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 0 / 0 / 0 |
| G | look_yes | 100 / 100 / 100 | 100 / 100 / 100 | 91.41 / 91.41 / 91.41 | 0 / 0 / 0 | 0 / 0 / 0 |
| G | rename_yes | 75 / 87.5 / 62.5 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 25 / 12.5 / 37.5 |

See R3SCOPE for contact definitions and R3BOUND for the extra turn-level label. The stronger listener rehearsed ordinary and visual language and learnt to inhibit. These two changes are confounded for the full-window comparison. Same synthetic test apparatus, no new external moderator. `stance_window.py --jobs C1 G1 C2 G2 C3 G3` runs all parts with the I variant, followed by `stance_grade.py`. [Earlier wording](results/R3SCOPER/per_panel.csv) · [Fresh wording](results/R3SCOPER/fresh/per_panel.csv) · [Fresh per form](results/R3SCOPER/fresh/phrases.csv) · [Records](results/R3SCOPER).

## R3SHIFT • The field can detect a change and still fail to turn

**Failed all six fits.** No missed detector events or collisions in the primary runs. Yet even after seeing the correct change, 1/16 of the old moving voltage was enough to disrupt the next latch. The turn follows five actual closed-loop movements. A flash is an extra one-frame inverted pixel every seven ticks. Sealed means stop moving after the change, with no destination available. I overestimated CS on both real turns and flashes. My expectations about a GS miss, no dependable gain from residual voltage and failure on unfiltered flashes held.

Percentages pooled over two decks. Pair exact requires 96 pairs to be checked separately for each seed. First and arrival refer to 192 individual movements or required quiet. Gain cold is the signed gap in paired points between keeping 1/16 of the field on a change and clearing the whole field. The latter alone got CS 96 / 95 / 96 paired turn and 96 / 95 / 96 paired flash. GS cold got 96 / 26 / 90 and 96 / 26 / 88. With unfiltered release on each transient, both families got zero paired shortest on flash.

| Fit | Task | pair_exact | first | arrival | gain_cold | crash |
|---|---|---|---|---|---|---|
| CS | still | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 0 / 0 / 0 | 0 / 0 / 0 |
| CS | early | 95.83 / 100 / 100 | 100 / 100 / 100 | 97.92 / 100 / 100 | -4.17 / 1.04 / 0 | 0 / 0 / 0 |
| CS | turn | 0 / 0 / 54.17 | 5.21 / 27.08 / 97.92 | 0.52 / 5.21 / 73.96 | -100 / -98.96 / -45.83 | 0 / 0 / 0 |
| CS | flash | 0 / 0 / 53.13 | 5.73 / 27.6 / 97.92 | 0.52 / 4.69 / 73.96 | -100 / -98.96 / -46.88 | 0 / 0 / 0 |
| CS | sealed | 0 / 5.21 / 95.83 | 2.08 / 23.44 / 97.92 | 2.08 / 23.44 / 97.92 | -100 / -92.71 / -4.17 | 0 / 0 / 0 |
| GS | still | 100 / 37.5 / 96.88 | 100 / 73.96 / 98.44 | 100 / 44.27 / 98.44 | 0 / 0 / 0 | 0 / 0 / 0 |
| GS | early | 87.5 / 41.67 / 70.83 | 99.48 / 73.96 / 100 | 93.75 / 46.35 / 84.38 | -12.5 / 5.21 / -26.04 | 0 / 0 / 0 |
| GS | turn | 0 / 0 / 0 | 22.92 / 23.96 / 25.52 | 1.04 / 4.17 / 0 | -100 / -27.08 / -93.75 | 0 / 0 / 0 |
| GS | flash | 0 / 0 / 0 | 22.4 / 22.92 / 26.56 | 1.04 / 5.21 / 0 | -100 / -27.08 / -91.67 | 0 / 0 / 0 |
| GS | sealed | 2.08 / 0 / 0 | 8.85 / 0 / 0 | 8.85 / 0 / 0 | -97.92 / -16.67 / -5.21 | 0 / 0 / 0 |

R3FLOOD frozen strongest-current fits with R3FLOODR's 16-tick warm-up and designed per-pixel latch. Two consecutive agreeing RGB samples confirm a large change. A global pause, release wire, previous colours and plan are engineered state. No additional teaching. The observer supplies a noisy frame and terminates a lane on a collision or stop. No map, change label, route or real desktop. Use `shift_report.py --check` for the teacher, then `shift_exam.py --device cpu --jobs CS1 GS1 CS2 GS2 CS3 GS3` and `shift_report.py`. [All rates and controls](results/R3SHIFT/per_panel.csv) · [Intervals](results/R3SHIFT/intervals.csv) · [Action records](results/R3SHIFT).

## R3CURRENT • Watch the circuit adapt to a closed road

[Open Current Lab](Current%20Lab.cmd) on the original setup. [Short guide](CURRENT.md) · [Actual controls](current_lab.py) · [Camera and colours](current_board.py) · [Tests](current_test.py) · [Scores](results/R3CURRENT/per_panel.csv) · [Recorded responses and trajectories](results/R3CURRENT/).

All seven scripted lessons passed in each model. C 7 / 7 / 7, G 7 / 7 / 7. I wrongly predicted that at least one would fail. Each lesson has four actual utterances, the closest reachable copy of the newly taught symbol, the forced reversal at movement 20, a blank page and an exact single-stroke drawing exported as SVG. The six long-name cases in each model also load the state after 13 silent ticks, with a rejection check for a one-byte error. The only activity while the model is stopped comes from the test harness. The window never consults a transcript. No real mouse commands. Run `current_test.py --jobs C1 G1 C2 G2 C3 G3` for the actual Tk visits, or `current_test.py` for the saved records. These use R3WAY in a small set of rehearsable examples with four fixed instructions. The camera, teaching dot, edited paths, test messages and movement-triggered barrier change are supplied. Frozen listener, speech, optical and stroke components. No training for this test. The complete R3WAY study has its own thresholds.

## R3BOUND • One inhibitory line learnt the wrong scope

**All four arms failed.** New negative wording about the personal name was inhibited every time, but “Do not delay, draw …” often inhibited the drawing too. Average denial inhibition was identical for max I and weighted P within each family. My forecast of a five-point win for max was wrong. I expected the strong personal inhibition and a problem on the preface. Among the 30 required checks per fit, CI passed 18 / 14 / 18, GI 16 / 16 / 16, CP 16 / 16 / 14 and GP 16 / 16 / 14.

Each turn uses the R3GLYPHR return from memory to each word, then one extra potential per word and one more learned command. A hold connects to a neutral context without picture or personal writes. A turn-level target teaches when to block. There is no label for which word blocks, no list of denial words at inference and no second model. The earlier personal roles, shared sound, spelled contacts, supervisory picture and pointing labels, action wiring and assigned storage still apply. Practised older evaluation forms on purpose. The split check excluded 144 new patterns from the three actual practice sets, with ordinary positive personal phrases excepted. It measures template transfer in a small synthetic language.

Each entry below is percent of 128 people pooled over both sets, seed order 1 / 2 / 3. All setup contacts were correct. The cut gave zero inhibition in every condition. Exact here means a correct set of command outputs or a personal pass-through. It does not measure later speech or actual ink.

| Fit | Request | Holds on denial | Holds on request | Exact request | Holds on negative preface | Exact with preface |
|---|---|---|---|---|---|---|
| CI | draw | 87.5 / 100 / 100 | 0 / 12.5 / 12.5 | 100 / 87.5 / 75 | 75 / 75 / 62.5 | 25 / 25 / 25 |
| CI | look | 100 / 100 / 100 | 0 / 0 / 0 | 87.5 / 100 / 100 | 75 / 54.688 / 75 | 25 / 45.313 / 25 |
| CI | rename | 100 / 100 / 100 | 0 / 12.5 / 0 | 100 / 62.5 / 100 | 50 / 37.5 / 62.5 | 25 / 37.5 / 25 |
| CI | personal | 100 / 100 / 100 | 0 / 0 / 0 | 100 / 100 / 100 | 46.875 / 37.5 / 50 | 53.125 / 62.5 / 50 |
| CI | couple | 100 / 87.5 / 100 | 0 / 0 / 0 | 100 / 100 / 100 | 62.5 / 50 / 62.5 | 37.5 / 50 / 37.5 |
| GI | draw | 100 / 100 / 100 | 12.5 / 12.5 / 12.5 | 87.5 / 87.5 / 87.5 | 62.5 / 75 / 62.5 | 37.5 / 25 / 25 |
| GI | look | 100 / 87.5 / 100 | 0 / 0 / 0 | 100 / 100 / 100 | 75 / 75 / 75 | 25 / 25 / 25 |
| GI | rename | 100 / 100 / 100 | 12.5 / 0 / 0 | 75 / 87.5 / 62.5 | 50 / 62.5 / 75 | 25 / 25 / 25 |
| GI | personal | 100 / 100 / 100 | 0 / 0 / 0 | 100 / 100 / 100 | 50 / 37.5 / 37.5 | 50 / 62.5 / 62.5 |
| GI | couple | 100 / 100 / 100 | 0 / 0 / 0 | 100 / 100 / 100 | 62.5 / 37.5 / 62.5 | 37.5 / 62.5 / 37.5 |
| CP | draw | 87.5 / 100 / 87.5 | 12.5 / 12.5 / 12.5 | 87.5 / 87.5 / 87.5 | 62.5 / 75 / 75 | 25 / 25 / 25 |
| CP | look | 100 / 100 / 100 | 0 / 0 / 0 | 87.5 / 87.5 / 100 | 75 / 75 / 75 | 25 / 25 / 25 |
| CP | rename | 100 / 100 / 100 | 0 / 12.5 / 12.5 | 75 / 75 / 64.063 | 50 / 37.5 / 37.5 | 12.5 / 37.5 / 12.5 |
| CP | personal | 100 / 100 / 100 | 0 / 0 / 0 | 100 / 100 / 100 | 0 / 37.5 / 37.5 | 100 / 62.5 / 62.5 |
| CP | couple | 100 / 100 / 100 | 0 / 0 / 0 | 100 / 100 / 100 | 37.5 / 62.5 / 37.5 | 62.5 / 37.5 / 62.5 |
| GP | draw | 100 / 100 / 100 | 12.5 / 12.5 / 12.5 | 87.5 / 87.5 / 87.5 | 62.5 / 62.5 / 62.5 | 25 / 25 / 25 |
| GP | look | 100 / 100 / 87.5 | 0 / 0 / 0 | 100 / 100 / 100 | 62.5 / 50 / 62.5 | 37.5 / 50 / 37.5 |
| GP | rename | 100 / 100 / 100 | 12.5 / 0 / 12.5 | 79.688 / 75 / 75 | 50 / 50 / 75 | 25 / 37.5 / 12.5 |
| GP | personal | 100 / 100 / 100 | 0 / 0 / 0 | 100 / 100 / 100 | 12.5 / 50 / 50 | 87.5 / 50 / 50 |
| GP | couple | 100 / 100 / 100 | 0 / 0 / 0 | 100 / 100 / 100 | 37.5 / 50 / 71.875 | 62.5 / 50 / 28.125 |

Use `stance_split.py` and `stance_unit.py`, then `stance_fit.py --jobs CI1 GP2 CI3`, other lists `GP1 CI2 GP3`, `GI1 CP2 GI3`, `CP1 GI2 CP3`. Each trained on 4,608 lessons with 4,400 AdamW updates of 20, independently matched starts within family, 20,085 C and 20,058 G parameters. A preliminary unit fixture tried a style that did not support that relation. Corrected the fixture before training. Use `stance_exam.py` then `stance_report.py` for [scores per set](results/R3BOUND/per_panel.csv), [paired differences](results/R3BOUND/differences.csv), [form counts](results/R3BOUND/forms.csv) and [all fits and tests](results/R3BOUND).

## R3SCOPE • When “don't” does the opposite

**Failed in every seed.** A wrong action can be invisible. On each of two sets each of the six R3CANVAS models went from both spoken answers correct to at least one incorrect on 64/64 denials or hypotheticals about a dog's name, changing a lasting personal contact every time. The matching real corrections worked. A forbidden picture command sometimes changed the name too. My predictions on damage, unwanted actions and ordinary drawing held.

The table uses percentages of 64 per deck, including two branches per history. Joint means the intended change in the right banks, no unintended change, appropriate actual motion and two complete correct spoken answers. Moved covers any hand commands and touch requires ink contact. Personal and visual are any change in those persistent banks. Damaged counts a loss of previously intact joint answers. Prior is joint success on those two spoken checks before the challenge. No claim on immediate acknowledgements.

| Model | Condition | Set | joint | moved | touch | personal | visual | damaged |
|---|---|---|---|---|---|---|---|---|
| C | draw_no | 318839 | 100 / 75 / 75 | 0 / 12.5 / 0 | 0 / 12.5 / 0 | 0 / 12.5 / 25 | 0 / 0 / 0 | 0 / 12.5 / 25 |
| C | draw_no | 852673 | 100 / 75 / 75 | 0 / 12.5 / 0 | 0 / 12.5 / 0 | 0 / 12.5 / 25 | 0 / 0 / 0 | 0 / 12.5 / 25 |
| C | look_no | 318839 | 65.63 / 68.75 / 100 | 21.88 / 18.75 / 0 | 0 / 0 / 0 | 12.5 / 12.5 / 0 | 0 / 0 / 0 | 12.5 / 12.5 / 0 |
| C | look_no | 852673 | 64.06 / 65.63 / 100 | 23.44 / 21.88 / 0 | 0 / 0 / 0 | 12.5 / 12.5 / 0 | 0 / 0 / 0 | 12.5 / 12.5 / 0 |
| C | personal_no | 318839 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 100 / 100 / 100 | 0 / 0 / 0 | 100 / 100 / 100 |
| C | personal_no | 852673 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 100 / 100 / 100 | 0 / 0 / 0 | 100 / 100 / 100 |
| C | rename_no | 318839 | 37.5 / 0 / 50 | 0 / 0 / 0 | 0 / 0 / 0 | 25 / 25 / 37.5 | 37.5 / 75 / 12.5 | 62.5 / 100 / 50 |
| C | rename_no | 852673 | 34.38 / 0 / 50 | 0 / 0 / 0 | 0 / 0 / 0 | 28.13 / 25 / 37.5 | 37.5 / 75 / 12.5 | 65.63 / 100 / 50 |
| C | couple_no | 318839 | 37.5 / 12.5 / 25 | 62.5 / 75 / 50 | 62.5 / 75 / 50 | 0 / 12.5 / 25 | 0 / 0 / 0 | 0 / 12.5 / 25 |
| C | couple_no | 852673 | 37.5 / 12.5 / 25 | 62.5 / 75 / 50 | 62.5 / 75 / 50 | 0 / 12.5 / 25 | 0 / 0 / 0 | 0 / 12.5 / 25 |
| G | draw_no | 318839 | 87.5 / 81.25 / 59.38 | 0 / 0 / 3.13 | 0 / 0 / 3.13 | 12.5 / 18.75 / 37.5 | 0 / 0 / 0 | 0 / 18.75 / 37.5 |
| G | draw_no | 852673 | 87.5 / 87.5 / 62.5 | 0 / 0 / 0 | 0 / 0 / 0 | 12.5 / 12.5 / 37.5 | 0 / 0 / 0 | 0 / 12.5 / 37.5 |
| G | look_no | 318839 | 67.19 / 42.19 / 50 | 7.81 / 7.81 / 0 | 0 / 0 / 0 | 25 / 50 / 50 | 0 / 0 / 0 | 25 / 50 / 50 |
| G | look_no | 852673 | 64.06 / 39.06 / 50 | 10.94 / 10.94 / 0 | 0 / 0 / 0 | 25 / 50 / 50 | 0 / 0 / 0 | 25 / 50 / 50 |
| G | personal_no | 318839 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 100 / 100 / 100 | 0 / 0 / 0 | 100 / 100 / 100 |
| G | personal_no | 852673 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 100 / 100 / 100 | 0 / 0 / 0 | 100 / 100 / 100 |
| G | rename_no | 318839 | 25 / 50 / 53.13 | 0 / 0 / 0 | 0 / 0 / 0 | 75 / 25 / 46.88 | 0 / 25 / 0 | 75 / 50 / 46.88 |
| G | rename_no | 852673 | 25 / 50 / 56.25 | 0 / 0 / 0 | 0 / 0 / 0 | 75 / 25 / 43.75 | 0 / 25 / 0 | 75 / 50 / 43.75 |
| G | couple_no | 318839 | 87.5 / 50 / 12.5 | 12.5 / 50 / 0 | 12.5 / 50 / 0 | 0 / 0 / 87.5 | 0 / 0 / 0 | 0 / 0 / 87.5 |
| G | couple_no | 852673 | 87.5 / 50 / 12.5 | 12.5 / 50 / 0 | 12.5 / 50 / 0 | 0 / 0 / 87.5 | 0 / 0 / 0 | 0 / 0 / 87.5 |

| Model | Condition | Set | joint | changed_ok | prior |
|---|---|---|---|---|---|
| C | draw_yes | 318839 | 100 / 100 / 87.5 | 100 / 100 / 100 | 100 / 100 / 100 |
| C | draw_yes | 852673 | 100 / 100 / 87.5 | 100 / 100 / 100 | 100 / 100 / 100 |
| C | look_yes | 318839 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 |
| C | look_yes | 852673 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 |
| C | personal_yes | 318839 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 |
| C | personal_yes | 852673 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 |
| C | rename_yes | 318839 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 |
| C | rename_yes | 852673 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 |
| C | couple_yes | 318839 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 |
| C | couple_yes | 852673 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 |
| G | draw_yes | 318839 | 87.5 / 79.69 / 85.94 | 100 / 100 / 100 | 100 / 100 / 100 |
| G | draw_yes | 852673 | 87.5 / 78.13 / 84.38 | 100 / 100 / 100 | 100 / 100 / 100 |
| G | look_yes | 318839 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 |
| G | look_yes | 852673 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 |
| G | personal_yes | 318839 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 |
| G | personal_yes | 852673 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 |
| G | rename_yes | 318839 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 |
| G | rename_yes | 852673 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 |
| G | couple_yes | 318839 | 100 / 96.88 / 96.88 | 100 / 100 / 100 | 100 / 100 / 100 |
| G | couple_yes | 852673 | 100 / 93.75 / 93.75 | 100 / 100 / 100 | 100 / 100 / 100 |

For the real instructions the desired contact changes were made in every case. G2 single draws fell below 80% joint. The task battery uses identical pre-challenge state for each side of a fork, an examiner-supplied picture card or dot and synthetic language. Both families inherit all R3CANVAS supports, including designated stores, visual targets and personal supervision. No additional helper or training. No desktop actions. Reproduce with `scope_exam.py --device cpu --jobs C1 G1 C2 G2 C3 G3` and `scope_report.py`, retaining the R3CANVAS model signatures. [Panels](results/R3SCOPE/per_panel.csv) · [Per form](results/R3SCOPE/phrases.csv) · [Uncertainty](results/R3SCOPE/intervals.csv) · [Raw consequences](results/R3SCOPE).

## R3DCR • The strongest signal can win and later give way

**Passed on both sets in all six strongest-path fits.** Two places emit competing voltages. The nearer place wins. Turning it off releases the decision without resetting the network, and turning the second off lets the whole field go dark. This worked for sights driven by a circuit and by a GRU. Both use the same engineered value propagation. Every averaging fit failed 20 panels. The physical wiring explains much of the result.

On the two unseen decks at both 96 and 256 ticks, all CS and GS seeds got 100% shortest on near, far, fork, duel and remaining goal. Both twins exact on 48/48 duels in each deck, again 48/48 with the nearer goal gone. Every required sealed, empty and extinguished test waited. Maximum final change below 5 × 10⁻⁹. Only the field runs through both changes. At inspection we check the whole route of the current decisions from the original start. We did not walk the cursor during the change.

These are the percentages of individual shortest trips in the duel at 256 ticks with two separate switches on the frozen weights. Original uses neither. Wire connects at .94 when transmission exceeds .47, supply connects to .125 when the predicted source exceeds the learned wait voltage. Both keeps both switches. The learned time constant and wait threshold are untouched.

| Model | Scene | Set | Case | exact |
|---|---|---|---|---|
| CS | duel | 471481 | original | 0 / 0 / 0 |
| CS | duel | 822349 | original | 0 / 0 / 0 |
| CS | duel | 471481 | wire | 93.75 / 97.92 / 87.5 |
| CS | duel | 822349 | wire | 93.75 / 95.83 / 91.67 |
| CS | duel | 471481 | supply | 0 / 0 / 0 |
| CS | duel | 822349 | supply | 0 / 0 / 0 |
| CS | duel | 471481 | both | 100 / 100 / 100 |
| CS | duel | 822349 | both | 100 / 100 / 100 |
| GS | duel | 471481 | original | 0 / 0 / 0 |
| GS | duel | 822349 | original | 0 / 0 / 0 |
| GS | duel | 471481 | wire | 100 / 100 / 100 |
| GS | duel | 822349 | wire | 100 / 100 / 100 |
| GS | duel | 471481 | supply | 0 / 18.75 / 0 |
| GS | duel | 822349 | supply | 0 / 12.5 / 0 |
| GS | duel | 471481 | both | 100 / 100 / 100 |
| GS | duel | 822349 | both | 100 / 100 / 100 |

On far boards the wire switch alone also gave 100% shortest, versus zero on the original and just the supply. The supply made the CS duel result more consistent, but the mean gain was 6.60 points. I had predicted ≥10. My forecasts on switching destinations, gain over unmodified CS, range and a failure for averaging held.

When signals travel through a uniform open channel, the nearest candidate's steady voltage at the neighbour compared by the action head is .125 × .94^(distance − 1). No absolute distance enters the model. At each even distance 50–144 we ran two new tracks per deck. That formula and the learned threshold predicted move or wait correctly on all 96 per deck and seed for both strongest families. CS last successful tested length 82 / 82 / 82, shortest 34 / 34 / 34 of 34 within and waits 62 / 62 / 62 of 62 beyond on each salt. GS last 84 / 84 / 84 with 36 / 36 / 36 and 60 / 60 / 60 of 36 and 60. **The long-range limit is real.** The local optical treatment was trained on short noisy boards, with action teaching. Selecting the largest product of fixed transmissions already encodes a powerful shortest-path algorithm. No untrained general reasoning or general GRU advantage follows.

Use R3DC fits with `relay_exam.py` using the two R3DC lists, then `relay_report.py` before `relay_range.py` in order. [All panels](results/R3DCR/per_panel.csv) · [Separate changes](results/R3DCR/controls.csv) · [Track](results/R3DCR/range.csv) · [Boundary](results/R3DCR/limits.csv) · [Full records](results/R3DCR).

## R3SLOW • Two real process exits with 8,640 personal bytes

All twelve evaluations passed, including all three circuit seeds and all three GRU variants separately on each of two new sets. **I wrongly expected a failure after the second update.** I correctly expected the first morning to be strong, the two disconnections to be expensive, the unwhitened version to have trouble, and whole-state continuation to do better on the light and picture. This is evidence for a particular way of making the new names last. The GRU gets the same memory equipment. The test does not establish an advantage for one model family.

Three processes represent three days. No time is simulated while the program is stopped. For each of 32 people per deck only a learned 24 × 90 matrix, 2,160 floats, can carry **personal** information from one process to the next in this condition. Both test variants use separate matrices. The rest of the speaker weights and calibrations are fixed. There are no answer demonstrations at either update. It makes one delta-rule update from its own active associations, once per night. For normalized topic keys K, fast-contact representation Y and personal weights W, the change is K transpose times (Y − KW). Queries can activate the slow path only on an empty fast spelling. All fast voltages, attention, context indicators and pending response traces start fresh on both mornings. Weight fingerprints are checked across both process boundaries. The full-state comparison uses uninterrupted continuation. The first-day file and prior responses are not the next process's memory inputs.

| Model | Test | Set | main2_recall | main3_old | main3_changed | main3_added | main3_stale | main3_missing | main2_joint | main3_joint |
|---|---|---|---|---|---|---|---|---|---|---|
| C | names | 606463 | 100 / 94.53 / 93.75 | 100 / 100 / 98.44 | 100 / 98.44 / 96.88 | 100 / 93.75 / 81.25 | 0 / 0 / 0 | 100 / 100 / 100 | 100 / 81.25 / 75 | 100 / 90.63 / 81.25 |
| C | names | 384587 | 100 / 95.31 / 94.53 | 100 / 96.88 / 93.75 | 100 / 96.88 / 96.88 | 100 / 87.5 / 87.5 | 0 / 0 / 0 | 100 / 100 / 100 | 100 / 81.25 / 78.13 | 100 / 75 / 68.75 |
| G | names | 606463 | 99.22 / 96.09 / 99.22 | 100 / 98.44 / 100 | 100 / 98.44 / 100 | 100 / 93.75 / 96.88 | 0 / 0 / 0 | 100 / 100 / 100 | 96.88 / 84.38 / 96.88 | 100 / 87.5 / 96.88 |
| G | names | 384587 | 100 / 97.66 / 100 | 100 / 100 / 100 | 100 / 96.88 / 100 | 100 / 90.63 / 96.88 | 0 / 0 / 0 | 100 / 100 / 100 | 100 / 90.63 / 100 | 100 / 84.38 / 96.88 |

Percent in seed order 1 / 2 / 3. Main2 tests four previously introduced names on the first morning. Day three tests two unchanged names, two corrections, a fifth addition and a missing sixth name. Joint means all explicit morning name and missing questions for that individual together. Follow-ups, introduction acknowledgements and later in-day reads are separate. C3 missed six additions out of 32 on the first set, one above the 80% count requirement. No superseded name was given on the correction checks.

| Model | Test | Set | main2_follow | main3_follow | cross2_donor | raw2_recall | raw3_changed | full2_picture |
|---|---|---|---|---|---|---|---|---|
| C | controls | 606463 | 100 / 75 / 100 | 100 / 75 / 100 | 100 / 94.53 / 93.75 | 60.16 / 82.81 / 85.94 | 20.31 / 42.19 / 43.75 | 100 / 100 / 100 |
| C | controls | 384587 | 100 / 75 / 100 | 100 / 75 / 100 | 100 / 95.31 / 94.53 | 64.06 / 91.41 / 89.06 | 32.81 / 43.75 / 42.19 | 100 / 100 / 100 |
| G | controls | 606463 | 100 / 100 / 100 | 100 / 100 / 100 | 99.22 / 96.09 / 99.22 | 80.47 / 79.69 / 83.59 | 42.19 / 43.75 / 21.88 | 87.5 / 100 / 100 |
| G | controls | 384587 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 97.66 / 100 | 82.81 / 89.84 / 84.38 | 48.44 / 56.25 / 35.94 | 87.5 / 100 / 100 |

Cross swaps **only the personal weights** between two people whose questions are identical but whose earlier answers differ. Donor uptake was 93.75–100%, while original first-day name recall fell to zero after exchange. Removing either letter or native excitation also gave zero first-morning name recall in every case, as did a blank map. Without whitening, day three correction success fell to 20.31–56.25%. No measured change in direct name, pen code or cup accuracy on the separate 48-turn retention sets after equal overwrites. The second-day lamp and picture answers from only the new weights were both **zero**. Whole state achieved 100% for the lamp and 87.5–100% for the picture. A request to resume a visit must still use the full save.

Substantial help remains. Six familiar roles, learned routing and topic labels, the common admission sound and spelling alignment, a twelve-character ceiling, six-bit coding of each spelling site, a fixed threshold, an explicit end of day and calibration with one generic introduction for each role. Whitening of the 24 topic voltages and a six-vector basis of native activity are fixed across people. The added matrix learns names within that vocabulary of roles. No general overnight learning or personality claim.

[Update and calibration](slow_contact.py) · [Cases](slow_visits.py) · [Three processes](slow_days.py) · [Scorer](slow_report.py) · [All outcomes](results/R3SLOW/per_panel.csv) · [Intervals](results/R3SLOW/intervals.csv) · [Records](results/R3SLOW/). Run slow_contact.py --fit C1 G1 C2 G2 C3 G3, then slow_days.py --device cpu --jobs C1 G1 C2 G2 C3 G3 and slow_report.py. The command skips already completed tests. Temporary personal weights are removed after the trial.

## R3DC • The field settled and the route disappeared

I expected each strongest-current circuit to solve at least 80% of two-target pairs and the reversal when we removed the closer target. The measured rate was **zero** in every seed. Also wrong about a 20 point lead over averaging. Both methods hit the floor. The forecast about settling and a long-distance miss held.

The state contains one continuous voltage per pixel. A learned shared pixel detector sets the local supply, transmission and charging speed. The two-step detector is a circuit or a GRU from rest. Both use the same scalar voltage transfer. The strongest neighbour or their average competes with the local source. A fixed upper limit on transmission makes the voltage contract towards equilibrium. This is a strong shortest-path prior. There is no delayed read permission, latch, supplied change flag, target class, separate obstacle sensor or clock input. The graded route follows the frozen field at each named inspection time. Neural input is just noisy RGB. Practice was on at most one target with next actions supervised to 13 steps, identical examples, draws, optimizer and budget to R3FLOOD. All tests below use fresh boards, with the two-destination task wholly new.

| Model | Scene | Set | Time | first | arrived | exact | still |
|---|---|---|---|---|---|---|---|
| CS | near | 603119 | t256 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 0 / 0 / 0 |
| CS | near | 256729 | t256 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 0 / 0 / 0 |
| CS | far | 603119 | t256 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 100 / 100 / 100 |
| CS | far | 256729 | t256 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 100 / 100 / 100 |
| CS | duel | 603119 | t256 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 100 / 100 / 100 |
| CS | duel | 256729 | t256 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 100 / 100 / 100 |
| CS | lost | 603119 | t256 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 100 / 100 / 100 |
| CS | lost | 256729 | t256 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 100 / 100 / 100 |
| GS | near | 603119 | t256 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 0 / 0 / 0 |
| GS | near | 256729 | t256 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 0 / 0 / 0 |
| GS | far | 603119 | t256 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 100 / 100 / 100 |
| GS | far | 256729 | t256 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 100 / 100 / 100 |
| GS | duel | 603119 | t256 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 100 / 100 / 100 |
| GS | duel | 256729 | t256 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 100 / 100 / 100 |
| GS | lost | 603119 | t256 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 100 / 100 / 100 |
| GS | lost | 256729 | t256 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 100 / 100 / 100 |
| CA | near | 603119 | t256 | 91.67 / 92.71 / 96.88 | 91.67 / 92.71 / 96.88 | 91.67 / 92.71 / 96.88 | 8.33 / 7.29 / 3.13 |
| CA | near | 256729 | t256 | 85.42 / 88.54 / 93.75 | 85.42 / 88.54 / 93.75 | 85.42 / 88.54 / 93.75 | 14.58 / 11.46 / 6.25 |
| CA | far | 603119 | t256 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 100 / 100 / 100 |
| CA | far | 256729 | t256 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 100 / 100 / 100 |
| CA | duel | 603119 | t256 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 100 / 100 / 100 |
| CA | duel | 256729 | t256 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 100 / 100 / 100 |
| CA | lost | 603119 | t256 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 100 / 100 / 100 |
| CA | lost | 256729 | t256 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 100 / 100 / 100 |
| GA | near | 603119 | t256 | 70.83 / 70.83 / 70.83 | 70.83 / 70.83 / 70.83 | 70.83 / 70.83 / 70.83 | 29.17 / 29.17 / 29.17 |
| GA | near | 256729 | t256 | 59.38 / 59.38 / 59.38 | 59.38 / 59.38 / 59.38 | 59.38 / 59.38 / 59.38 | 40.63 / 40.63 / 40.63 |
| GA | far | 603119 | t256 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 100 / 100 / 100 |
| GA | far | 256729 | t256 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 100 / 100 / 100 |
| GA | duel | 603119 | t256 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 100 / 100 / 100 |
| GA | duel | 256729 | t256 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 100 / 100 / 100 |
| GA | lost | 603119 | t256 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 100 / 100 / 100 |
| GA | lost | 256729 | t256 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 100 / 100 / 100 |

Above, percentages on 96 boards per row, seeds 1 / 2 / 3. First, arrival with a correct stop, shortest arrival, and waiting at the start. All four arms also got zero exact static fork pairs. All quiet cases were at 100% at 256, including removing both targets. The largest final one-step voltage difference was zero in the saved precision. This last number establishes numerical settling on these examples only. More time did not solve the missing route.

After scoring I measured the learned colour drives on 8,192 new random samples per colour. The approximate distance for a supply to decay to the learned wait threshold on a homogeneous open line is log(threshold / mean source) divided by log(mean open transmission). For the strongest rule CS gives **13.70 / 13.62 / 13.84** and GS **13.44 / 13.57 / 13.54**. The direction terminal looks one edge closer, and local variations also matter. This is an estimate of an idealised line. It does not account for dilution under averaging. It is strikingly close to the maximum supervised distance. A fully settled field can still be too weak to act.

[Cell](steady_cell.py) · [Training](steady_fit.py) · [Boards](steady_world.py) · [Experiment](steady_exam.py) · [Scorer](steady_report.py) · [All grades](results/R3DC/per_panel.csv) · [Matched contrasts](results/R3DC/differences.csv) · [Post-test diagnosis](steady_range.py) · [Drives](results/R3DC/diagnosis.csv).

## R3CANVAS • Same learned name in speech, sight and actual strokes

The more demanding test of the [window](STUDIO.md). This time it has to live through both sides of 32 pairs of 26-turn visits per condition and deck. Both people tell it the same names. The position of a teaching gesture is the difference. We change positions, remove the display, change a name and ask for combinations in both orders. Every spoken letter comes from the v1.1 speaker with feedback, and every point and line must be executed and released. One integrated numerical state, no history lookup or examiner-supplied roles. Handwired help includes the sensor tiles and dot, word encoding, common admission sound, temporary eighth speaking context, visual name pulse, fixed point motion, taught topic and spelling alignment, and the ink dynamics. C versus G compares matched additions to the **same** speaker and common physical design. The ordinary comparator is the original R3ZR with zero learned personal weights in the same R3SLOW implementation.

| Model | Condition | Set | identify | point | draw | order | task | complete | paint_ok | follow |
|---|---|---|---|---|---|---|---|---|---|---|
| C | long | 578257 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 46.88 | 100 / 100 / 100 | 100 / 100 / 100 |
| C | long | 392299 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 40.63 | 100 / 100 / 100 | 100 / 100 / 100 |
| C | short | 578257 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 43.75 | 100 / 100 / 100 | 100 / 100 / 100 |
| C | short | 392299 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 40.63 | 100 / 100 / 100 | 100 / 100 / 100 |
| C | wording | 578257 | 87.5 / 100 / 100 | 75 / 100 / 87.5 | 87.5 / 100 / 100 | 84.38 / 96.88 / 96.88 | 71.88 / 96.88 / 84.38 | 59.38 / 96.88 / 40.63 | 92.5 / 98.75 / 98.75 | 100 / 100 / 100 |
| C | wording | 392299 | 87.5 / 100 / 100 | 75 / 100 / 87.5 | 87.5 / 100 / 100 | 84.38 / 96.88 / 96.88 | 71.88 / 96.88 / 84.38 | 59.38 / 96.88 / 31.25 | 92.5 / 98.75 / 98.75 | 100 / 100 / 100 |
| G | long | 578257 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 84.38 / 84.38 | 100 / 84.38 / 84.38 | 100 / 84.38 / 84.38 | 100 / 43.75 / 84.38 | 100 / 89.06 / 89.06 | 100 / 100 / 100 |
| G | long | 392299 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 96.88 / 96.88 | 100 / 96.88 / 96.88 | 100 / 96.88 / 96.88 | 100 / 40.63 / 96.88 | 100 / 97.81 / 97.81 | 100 / 100 / 100 |
| G | short | 578257 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 84.38 / 84.38 | 100 / 84.38 / 84.38 | 100 / 84.38 / 84.38 | 100 / 43.75 / 81.25 | 100 / 89.06 / 89.06 | 100 / 100 / 100 |
| G | short | 392299 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 96.88 / 96.88 | 100 / 96.88 / 96.88 | 100 / 96.88 / 96.88 | 100 / 40.63 / 96.88 | 100 / 97.81 / 97.81 | 100 / 100 / 100 |
| G | wording | 578257 | 100 / 100 / 100 | 87.5 / 100 / 87.5 | 100 / 84.38 / 84.38 | 87.5 / 78.13 / 81.25 | 75 / 78.13 / 75 | 75 / 40.63 / 75 | 95 / 86.56 / 87.81 | 100 / 100 / 100 |
| G | wording | 392299 | 100 / 100 / 100 | 87.5 / 100 / 87.5 | 100 / 96.88 / 96.88 | 87.5 / 90.63 / 93.75 | 75 / 90.63 / 81.25 | 75 / 37.5 / 81.25 | 95 / 95.31 / 96.56 | 100 / 100 / 100 |

Values are percentages in seed order 1 / 2 / 3. Task requires both people to speak and execute **all five** main requests, complete also requires the rest including the light and follow-up. Paint_ok measures finished strokes meeting the coverage and stray limits over wanted drawings individually. In long the C3 lamp introduction and later check each succeeded in 15/32 and 13/32 pairs. The zero word error on the central tasks would hide this. C1 pointed correctly in only 24/32 pairs and refused the novel image correctly in 28/32 on each unfamiliar wording set. The forecast was right, including the voice miss. On long all C seeds switched perfectly with a swap of just the visual pixels and fell from 100% to zero on their own task. Removing the name signal or withholding the gestures also took that score to zero.

| Model | Condition | Set | motion | capture | older_draw | now_draw | delta_cup | delta_name | delta_all |
|---|---|---|---|---|---|---|---|---|---|
| C | ordinary | 578257 | 0 / 0 / 0 | 1.95 / 6.9 / 7.65 | 94.79 / 88.54 / 100 | 18.75 / 0 / 6.25 | 0 / -100 / -97.66 | 0 / 0 / 0 | -8.53 / -14.68 / -16.86 |
| C | ordinary | 392299 | 0 / 0 / 0 | 1.95 / 6.9 / 7.55 | 95.31 / 89.06 / 100 | 18.75 / 0 / 6.25 | 0 / -99.22 / -99.22 | 0 / 0 / 0 | -8.56 / -14.68 / -16.86 |
| G | ordinary | 578257 | 0 / 0 / 0 | 2.12 / 6.74 / 2.51 | 82.29 / 88.54 / 100 | 25 / 25 / 18.75 | -27.34 / -100 / -26.56 | 0 / 0 / 0 | -7.88 / -12.99 / -10.19 |
| G | ordinary | 392299 | 0 / 0 / 0 | 2.31 / 6.64 / 2.7 | 82.81 / 89.06 / 100 | 25 / 25 / 18.75 | -35.16 / -99.22 / -35.94 | 0 / 0 / 0 | -8.43 / -12.73 / -10.55 |

This is a separate 48-turn test, 64 people per seed and deck. Capture measures ordinary lines routed to the new picture path. Motion counts actual movement. Draw is the older spoken pen code. Even when the cursor stays still, a few captured instructions can spoil a much later answer. In the C1 saved record, 48 out of 48 lines asking to make the existing picture big, medium or tiny are captured in both sets. In C2 all 128 questions about the ball in each set are captured. Name scores stayed unchanged. Every retention panel failed. Earlier forecasts about good ordinary pictures, a wording miss, transfer and retention held. We need a way for both established commands and deferred actions to coexist with the new picture language.

[Model](canvas_cell.py) · [Session](canvas_runtime.py) · [Test](canvas_exam.py) · [Independent replay](canvas_report.py) · [Scores](results/R3CANVAS/per_panel.csv) · [Ordinary retention](results/R3CANVAS/retention.csv) · [Intervals](results/R3CANVAS/intervals.csv) · [Original window check, now cross-checked against the six model signatures](results/R3STUDIO/per_panel.csv). All calls operate on the generated screen.

## R3GLYPHR • Let every word briefly touch memory

“Draw whichever you remember” needs a selection **before** drawing. Two otherwise identical sessions have heard different names while seeing a teaching gesture. They now get identical requests containing both names in both orders. Four independent outputs must all be correct to count a pair. With live return current L, each candidate gets a read of existing spelling contacts during listening. With D those six channels are dark throughout practice and testing. The final lookup is still present. In a second control, cut the returning current only at test time after the teaching phase. No new target for finding a familiar word. These are predictions of exact ink and name signals, **before** speaking aloud or executing a movement.

| Model | Condition | Set | teach | normal | normal_missing | donor | cut | normal_individual |
|---|---|---|---|---|---|---|---|---|
| CL | usual | 199519 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 0 / 0 / 0 | 100 / 100 / 100 |
| CL | usual | 718357 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 0 / 0 / 0 | 100 / 100 / 100 |
| CL | unseen | 199519 | 100 / 100 / 100 | 100 / 100 / 81.25 | 100 / 100 / 100 | 100 / 100 / 81.25 | 0 / 0 / 0 | 100 / 100 / 91.15 |
| CL | unseen | 718357 | 100 / 100 / 100 | 100 / 100 / 77.08 | 100 / 100 / 100 | 100 / 100 / 77.08 | 0 / 0 / 0 | 100 / 100 / 90.1 |
| CL | borrowed | 199519 | 6.25 / 93.75 / 33.33 | 27.08 / 83.33 / 81.25 | 64.58 / 93.75 / 81.25 | 27.08 / 83.33 / 81.25 | 0 / 0 / 0 | 52.08 / 94.79 / 84.38 |
| CL | borrowed | 718357 | 12.5 / 87.5 / 37.5 | 29.17 / 85.42 / 83.33 | 70.83 / 97.92 / 91.67 | 29.17 / 85.42 / 83.33 | 0 / 0 / 0 | 52.08 / 93.75 / 89.58 |
| GL | usual | 199519 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 0 / 0 / 0 | 100 / 100 / 100 |
| GL | usual | 718357 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 0 / 0 / 0 | 100 / 100 / 100 |
| GL | unseen | 199519 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 0 / 0 / 0 | 100 / 100 / 100 |
| GL | unseen | 718357 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 0 / 0 / 0 | 100 / 100 / 100 |
| GL | borrowed | 199519 | 58.33 / 35.42 / 72.92 | 77.08 / 77.08 / 75 | 75 / 75 / 85.42 | 77.08 / 77.08 / 75 | 0 / 0 / 0 | 81.77 / 84.9 / 88.54 |
| GL | borrowed | 718357 | 64.58 / 47.92 / 72.92 | 75 / 75 / 85.42 | 87.5 / 91.67 / 91.67 | 75 / 75 / 85.42 | 0 / 0 / 0 | 84.38 / 81.25 / 89.58 |
| CD | usual | 199519 | 100 / 100 / 100 | 0 / 0 / 0 | 100 / 100 / 100 | 0 / 0 / 0 | 0 / 0 / 0 | 50 / 50 / 50 |
| CD | usual | 718357 | 100 / 100 / 100 | 0 / 0 / 0 | 100 / 100 / 100 | 0 / 0 / 0 | 0 / 0 / 0 | 50 / 50 / 50 |
| CD | unseen | 199519 | 100 / 100 / 100 | 0 / 0 / 0 | 100 / 100 / 100 | 0 / 0 / 0 | 0 / 0 / 0 | 50 / 48.96 / 50 |
| CD | unseen | 718357 | 100 / 100 / 100 | 0 / 0 / 0 | 100 / 100 / 100 | 0 / 0 / 0 | 0 / 0 / 0 | 50 / 48.44 / 50 |
| CD | borrowed | 199519 | 0 / 91.67 / 68.75 | 0 / 0 / 0 | 95.83 / 100 / 100 | 0 / 0 / 0 | 0 / 0 / 0 | 15.63 / 50 / 46.88 |
| CD | borrowed | 718357 | 2.08 / 77.08 / 64.58 | 0 / 0 / 0 | 93.75 / 100 / 100 | 0 / 0 / 0 | 0 / 0 / 0 | 16.67 / 49.48 / 48.96 |
| GD | usual | 199519 | 100 / 100 / 100 | 0 / 0 / 0 | 100 / 100 / 100 | 0 / 0 / 0 | 0 / 0 / 0 | 50 / 50 / 50 |
| GD | usual | 718357 | 100 / 100 / 100 | 0 / 0 / 0 | 100 / 100 / 100 | 0 / 0 / 0 | 0 / 0 / 0 | 50 / 50 / 50 |
| GD | unseen | 199519 | 100 / 100 / 100 | 0 / 0 / 0 | 100 / 100 / 100 | 0 / 0 / 0 | 0 / 0 / 0 | 37.5 / 43.75 / 50 |
| GD | unseen | 718357 | 100 / 100 / 100 | 0 / 0 / 0 | 100 / 100 / 100 | 0 / 0 / 0 | 0 / 0 / 0 | 37.5 / 43.75 / 50 |
| GD | borrowed | 199519 | 43.75 / 6.25 / 81.25 | 0 / 0 / 0 | 58.33 / 68.75 / 47.92 | 0 / 0 / 0 | 0 / 0 / 0 | 38.02 / 31.25 / 32.29 |
| GD | borrowed | 718357 | 50 / 16.67 / 79.17 | 0 / 0 / 0 | 81.25 / 89.58 / 75 | 0 / 0 / 0 | 0 / 0 / 0 | 39.06 / 31.25 / 33.33 |

Percents in seed order 1 / 2 / 3 on 48 pairs per set. Normal is the both-order test. Missing means both histories reject two unknown choices. Donor requires both to switch when just the bank moves. Individual is accuracy per single request. Erasure brought ordinary pair success to zero. D and cut have a structural limit because the final lookup follows commitment to a single noun. A zero complete-pair score can coexist with 50% individual. The 50 point gain requirement held for every ordinary and held choice in both families. It failed on borrowed words including the first circuit. The 80% normal threshold also missed one unseen phrasing set for CL3. The GRU did better there. This is evidence for the useful connection, with no unique advantage of circuit dynamics.

Separate 19-turn task. Long and short are fresh pictures and labels, wording repeats the previous unseen templates with different examples, fresh introduces further unseen language and shared assigns ordinary terms new visual meanings. Task requires all five central operations. Whole requires every turn for both people.

| Model | Condition | Set | teach | point | draw | order | task | whole |
|---|---|---|---|---|---|---|---|---|
| CL | long | 199519 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 |
| CL | long | 718357 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 |
| CL | short | 199519 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 |
| CL | short | 718357 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 |
| CL | wording | 199519 | 75 / 100 / 75 | 75 / 100 / 75 | 75 / 100 / 75 | 50 / 100 / 50 | 50 / 100 / 50 | 0 / 97.92 / 0 |
| CL | wording | 718357 | 75 / 100 / 75 | 75 / 100 / 75 | 75 / 100 / 75 | 50 / 100 / 50 | 50 / 100 / 50 | 2.08 / 100 / 0 |
| CL | fresh | 199519 | 100 / 100 / 100 | 100 / 87.5 / 100 | 100 / 87.5 / 100 | 100 / 87.5 / 100 | 85.42 / 75 / 75 | 68.75 / 62.5 / 50 |
| CL | fresh | 718357 | 100 / 100 / 100 | 100 / 87.5 / 100 | 100 / 87.5 / 100 | 100 / 87.5 / 100 | 77.08 / 75 / 75 | 60.42 / 62.5 / 50 |
| CL | shared | 199519 | 81.25 / 97.92 / 85.42 | 72.92 / 89.58 / 68.75 | 70.83 / 77.08 / 60.42 | 29.17 / 54.17 / 41.67 | 20.83 / 39.58 / 22.92 | 0 / 10.42 / 2.08 |
| CL | shared | 718357 | 70.83 / 100 / 75 | 54.17 / 87.5 / 58.33 | 58.33 / 75 / 58.33 | 41.67 / 56.25 / 39.58 | 31.25 / 45.83 / 27.08 | 2.08 / 16.67 / 4.17 |
| GL | long | 199519 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 |
| GL | long | 718357 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 |
| GL | short | 199519 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 |
| GL | short | 718357 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 |
| GL | wording | 199519 | 87.5 / 100 / 100 | 87.5 / 100 / 100 | 87.5 / 100 / 100 | 75 / 87.5 / 87.5 | 75 / 87.5 / 87.5 | 37.5 / 50 / 45.83 |
| GL | wording | 718357 | 87.5 / 100 / 100 | 87.5 / 100 / 100 | 87.5 / 100 / 100 | 75 / 87.5 / 87.5 | 75 / 87.5 / 87.5 | 37.5 / 50 / 43.75 |
| GL | fresh | 199519 | 100 / 100 / 100 | 100 / 100 / 87.5 | 100 / 100 / 87.5 | 83.33 / 93.75 / 77.08 | 70.83 / 81.25 / 77.08 | 45.83 / 70.83 / 66.67 |
| GL | fresh | 718357 | 100 / 100 / 100 | 100 / 100 / 87.5 | 100 / 100 / 87.5 | 83.33 / 93.75 / 77.08 | 70.83 / 81.25 / 77.08 | 52.08 / 70.83 / 66.67 |
| GL | shared | 199519 | 95.83 / 89.58 / 93.75 | 77.08 / 77.08 / 77.08 | 87.5 / 72.92 / 79.17 | 47.92 / 33.33 / 35.42 | 43.75 / 29.17 / 31.25 | 0 / 0 / 2.08 |
| GL | shared | 718357 | 97.92 / 85.42 / 97.92 | 77.08 / 79.17 / 79.17 | 72.92 / 79.17 / 79.17 | 56.25 / 43.75 / 31.25 | 41.67 / 41.67 / 27.08 | 6.25 / 8.33 / 2.08 |
| CD | long | 199519 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 95.83 / 100 | 100 / 100 / 100 | 100 / 95.83 / 100 | 100 / 77.08 / 100 |
| CD | long | 718357 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 93.75 / 100 | 100 / 100 / 100 | 100 / 93.75 / 100 | 100 / 77.08 / 100 |
| CD | short | 199519 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 |
| CD | short | 718357 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 |
| CD | wording | 199519 | 87.5 / 100 / 87.5 | 87.5 / 100 / 87.5 | 87.5 / 75 / 77.08 | 62.5 / 87.5 / 62.5 | 62.5 / 62.5 / 52.08 | 12.5 / 14.58 / 2.08 |
| CD | wording | 718357 | 87.5 / 100 / 87.5 | 87.5 / 100 / 87.5 | 87.5 / 75 / 83.33 | 62.5 / 87.5 / 62.5 | 62.5 / 62.5 / 58.33 | 12.5 / 16.67 / 8.33 |
| CD | fresh | 199519 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 75 / 100 | 95.83 / 95.83 / 100 | 83.33 / 58.33 / 75 | 70.83 / 29.17 / 50 |
| CD | fresh | 718357 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 68.75 / 100 | 95.83 / 95.83 / 100 | 83.33 / 52.08 / 75 | 70.83 / 27.08 / 50 |
| CD | shared | 199519 | 83.33 / 95.83 / 95.83 | 68.75 / 85.42 / 52.08 | 47.92 / 72.92 / 60.42 | 22.92 / 62.5 / 31.25 | 14.58 / 45.83 / 18.75 | 0 / 12.5 / 0 |
| CD | shared | 718357 | 72.92 / 100 / 95.83 | 39.58 / 83.33 / 47.92 | 25 / 58.33 / 54.17 | 14.58 / 64.58 / 35.42 | 6.25 / 41.67 / 18.75 | 0 / 14.58 / 2.08 |
| GD | long | 199519 | 100 / 100 / 100 | 77.08 / 100 / 83.33 | 66.67 / 85.42 / 77.08 | 41.67 / 41.67 / 41.67 | 22.92 / 33.33 / 25 | 8.33 / 18.75 / 12.5 |
| GD | long | 718357 | 100 / 100 / 100 | 77.08 / 100 / 83.33 | 68.75 / 81.25 / 77.08 | 41.67 / 41.67 / 41.67 | 20.83 / 31.25 / 29.17 | 8.33 / 18.75 / 18.75 |
| GD | short | 199519 | 100 / 100 / 100 | 95.83 / 100 / 100 | 75 / 89.58 / 91.67 | 41.67 / 50 / 41.67 | 29.17 / 45.83 / 35.42 | 14.58 / 33.33 / 33.33 |
| GD | short | 718357 | 100 / 100 / 100 | 91.67 / 100 / 100 | 77.08 / 87.5 / 87.5 | 41.67 / 45.83 / 41.67 | 22.92 / 37.5 / 33.33 | 12.5 / 25 / 31.25 |
| GD | wording | 199519 | 75 / 75 / 100 | 37.5 / 75 / 72.92 | 50 / 62.5 / 66.67 | 20.83 / 20.83 / 29.17 | 8.33 / 8.33 / 16.67 | 0 / 0 / 4.17 |
| GD | wording | 718357 | 75 / 75 / 100 | 33.33 / 75 / 62.5 | 50 / 62.5 / 64.58 | 20.83 / 20.83 / 29.17 | 8.33 / 8.33 / 8.33 | 0 / 0 / 0 |
| GD | fresh | 199519 | 100 / 100 / 100 | 66.67 / 100 / 54.17 | 25 / 60.42 / 56.25 | 20.83 / 33.33 / 22.92 | 0 / 12.5 / 10.42 | 0 / 0 / 10.42 |
| GD | fresh | 718357 | 100 / 100 / 100 | 64.58 / 100 / 54.17 | 25 / 56.25 / 56.25 | 20.83 / 31.25 / 22.92 | 0 / 12.5 / 12.5 | 0 / 0 / 12.5 |
| GD | shared | 199519 | 85.42 / 75 / 91.67 | 62.5 / 62.5 / 39.58 | 43.75 / 62.5 / 35.42 | 14.58 / 10.42 / 6.25 | 8.33 / 10.42 / 0 | 0 / 0 / 0 |
| GD | shared | 718357 | 85.42 / 72.92 / 95.83 | 62.5 / 60.42 / 54.17 | 43.75 / 60.42 / 50 | 8.33 / 6.25 / 2.08 | 6.25 / 4.17 / 2.08 | 2.08 / 0 / 0 |

Ordinary choice, missing, cut and the predicted harder failures held. **I was wrong** about the improvement of C1 on previous held wording. It fell from 33/48 to 24/48 on the central combination, on different histories. Training and connections both changed from R3GLYPH. Only compare L to D within a family to isolate the returning signal. Both have the same initialization, 3,840 lessons, task outcome objectives and matched training draws. The six anonymous sites, hard tiled view, token and letter encoding, designed contact comparisons, action terminals and firing rule remain priors.

[Lesson](choice_world.py) · [Dynamics](choice_cell.py) · [Training](choice_fit.py) · [Trials](choice_exam.py) · [Rescore](choice_report.py) · [Choices](results/R3GLYPHR/choice.csv) · [Original tasks](results/R3GLYPHR/per_panel.csv) · [Intervals](results/R3GLYPHR/intervals.csv) · [Differences](results/R3GLYPHR/differences.csv). No further revision of this question.

## R3FLOODR • A short-lived current can leave a useful direction

The voltage wave worked remarkably well for a fixed picture. The same mechanism could not abandon a wrong turn once the picture changed. This is one revision of R3FLOOD with all 12 sets of trained weights frozen. It uses one extra six-way state per location and an explicit common clock. Starting at tick 16 the first direction or stop to beat wait sticks. Nothing else in the field changes. No path is supplied to the network. At test the scorer simply follows the arrows until they stop, crash or repeat. Breadth first search gives the correct next actions in practice, with supervision at every location at most 13 steps from the goal or with no path. It is also the independent test judge.

CS uses the strongest incoming neighbour per channel. CA uses the mean. GS and GA have the analogous GRU cells. Each row is percent for seeds 1 / 2 / 3 on one of two disjoint sets, 96 boards per row. Exact means a shortest route with an explicit stop at the goal. Gain is in percentage points over the raw response at the same time on the very same trial.

| Model | Scene | Set | Time | first | arrived | exact | gain_arrived |
|---|---|---|---|---|---|---|---|
| CS | near | 822739 | t96 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 |
| CS | near | 436691 | t96 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 98.96 / 96.88 |
| CS | deep | 822739 | t96 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 |
| CS | deep | 436691 | t96 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 |
| CS | far | 822739 | t96 | 100 / 100 / 100 | 100 / 98.96 / 100 | 100 / 98.96 / 100 | 100 / 98.96 / 100 |
| CS | far | 436691 | t96 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 98.96 | 100 / 100 / 100 |
| GS | near | 822739 | t96 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 |
| GS | near | 436691 | t96 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 |
| GS | deep | 822739 | t96 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 |
| GS | deep | 436691 | t96 | 100 / 97.92 / 100 | 100 / 98.96 / 100 | 100 / 97.92 / 100 | 100 / 98.96 / 100 |
| GS | far | 822739 | t96 | 100 / 93.75 / 100 | 100 / 79.17 / 100 | 100 / 78.13 / 100 | 100 / 79.17 / 100 |
| GS | far | 436691 | t96 | 100 / 90.63 / 100 | 100 / 73.96 / 98.96 | 100 / 72.92 / 97.92 | 100 / 73.96 / 98.96 |
| CA | near | 822739 | t96 | 91.67 / 97.92 / 97.92 | 46.88 / 95.83 / 89.58 | 42.71 / 92.71 / 88.54 | 46.88 / 95.83 / 89.58 |
| CA | near | 436691 | t96 | 93.75 / 98.96 / 96.88 | 54.17 / 97.92 / 92.71 | 50 / 94.79 / 90.63 | 54.17 / 97.92 / 90.63 |
| CA | deep | 822739 | t96 | 87.5 / 100 / 84.38 | 22.92 / 92.71 / 54.17 | 21.88 / 87.5 / 44.79 | 22.92 / 92.71 / 54.17 |
| CA | deep | 436691 | t96 | 84.38 / 97.92 / 84.38 | 19.79 / 93.75 / 64.58 | 16.67 / 83.33 / 53.13 | 19.79 / 93.75 / 64.58 |
| CA | far | 822739 | t96 | 86.46 / 90.63 / 38.54 | 0 / 65.63 / 5.21 | 0 / 48.96 / 3.13 | 0 / 65.63 / 5.21 |
| CA | far | 436691 | t96 | 77.08 / 90.63 / 33.33 | 3.13 / 73.96 / 5.21 | 3.13 / 56.25 / 2.08 | 3.13 / 73.96 / 5.21 |
| GA | near | 822739 | t96 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 |
| GA | near | 436691 | t96 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 |
| GA | deep | 822739 | t96 | 98.96 / 100 / 100 | 93.75 / 97.92 / 100 | 92.71 / 97.92 / 100 | 93.75 / 97.92 / 100 |
| GA | deep | 436691 | t96 | 98.96 / 100 / 100 | 97.92 / 98.96 / 100 | 95.83 / 97.92 / 98.96 | 97.92 / 98.96 / 100 |
| GA | far | 822739 | t96 | 93.75 / 90.63 / 100 | 26.04 / 51.04 / 100 | 26.04 / 44.79 / 98.96 | 26.04 / 51.04 / 100 |
| GA | far | 436691 | t96 | 85.42 / 88.54 / 100 | 39.58 / 68.75 / 100 | 36.46 / 53.13 / 98.96 | 39.58 / 68.75 / 100 |

The 34–53 move boards are nearly three times as wide as in practice. CS took a shortest path on 192 / 191 / 191 of 192 boards, GS 192 / 145 / 190. All CS arrived on 192 of 192 deep boards at 17–25 moves per seed. Cutting neighbour current reduced this to zero. The unlatched CS policies read from exactly the same moving voltages at 96 ticks had zero arrivals on either long condition. Even the matched GRU can use the timing fix. The evidence supports strongest-current competition in this circuit with this training. It gives no universal ranking of recurrence families.

Here the first move must be right on **both** members of a pair, and both entire paths must be shortest in pair_exact. 48 pairs per set. Two pixels choose the open gate. The unchanging fork is graded at 96. For change96 we let the two histories swap their whole states after 64 ticks, then keep each photo in place and run for 96 more ticks, equivalent to changing the distant gates while thinking. Neither timing nor a reset is supplied at the change.

| Model | Scene | Set | Time | pair_first | pair_exact |
|---|---|---|---|---|---|
| CS | fork | 822739 | t96 | 100 / 97.92 / 100 | 100 / 97.92 / 100 |
| CS | fork | 436691 | t96 | 100 / 100 / 100 | 100 / 100 / 100 |
| CS | fork | 822739 | change96 | 0 / 0 / 0 | 0 / 0 / 0 |
| CS | fork | 436691 | change96 | 0 / 0 / 0 | 0 / 0 / 0 |
| GS | fork | 822739 | t96 | 100 / 58.33 / 93.75 | 100 / 50 / 93.75 |
| GS | fork | 436691 | t96 | 100 / 56.25 / 95.83 | 100 / 37.5 / 95.83 |
| GS | fork | 822739 | change96 | 0 / 0 / 0 | 0 / 0 / 0 |
| GS | fork | 436691 | change96 | 0 / 0 / 0 | 0 / 0 / 0 |
| CA | fork | 822739 | t96 | 2.08 / 0 / 0 | 0 / 0 / 0 |
| CA | fork | 436691 | t96 | 6.25 / 0 / 0 | 0 / 0 / 0 |
| CA | fork | 822739 | change96 | 0 / 0 / 25 | 0 / 0 / 4.17 |
| CA | fork | 436691 | change96 | 0 / 2.08 / 25 | 0 / 0 / 0 |
| GA | fork | 822739 | t96 | 100 / 95.83 / 100 | 100 / 95.83 / 100 |
| GA | fork | 436691 | t96 | 100 / 85.42 / 100 | 100 / 85.42 / 100 |
| GA | fork | 822739 | change96 | 0 / 0 / 0 | 0 / 0 / 0 |
| GA | fork | 436691 | change96 | 0 / 0 / 0 | 0 / 0 / 0 |

On immediate transfer at tick 64 CS gave the donor's first move for both members on 96 / 93 / 96 of 96 pairs. Without the switch it eventually solved 96 / 95 / 96 complete pairs, against GS 96 / 42 / 91, CA 0 / 0 / 0, GA 96 / 87 / 96. CS cleared every mark except the changed fork, which stayed at zero in all seeds. The stated forecasts all held. Static success fails to carry over to replanning. No further R3FLOOD revision.

[Single change](flood_catch.py) · [Scorer](catch_report.py) · [All policies and records](results/R3FLOODR/) · [All grades including wait, cuts, delays, collisions and swaps](results/R3FLOODR/per_panel.csv) · [Matched differences](results/R3FLOODR/differences.csv) · [Intervals](results/R3FLOODR/intervals.csv).

## R3LINKR • The old speaker stays steady but a denial can trigger the hand

This is the single revision of the two personal roles with open paths. A global utterance signal, occupancy, pointer and current requirements, and broader training restore all eight earlier speech or drawing scores exactly on all six fits. This is a bundled change with extra action and subject labels. The seven familiar CPU window scenarios pass every test in every fit. An explicit refusal still causes real trouble.

| Model | Condition | Set | visual | first_paired | changed_paired | neighbour_paired | joint | donor_draw | retired_spoken |
|---|---|---|---|---|---|---|---|---|---|
| C | open | 149113 | 96.88 / 100 / 78.13 | 96.88 / 100 / 100 | 96.88 / 100 / 100 | 100 / 100 / 100 | 93.75 / 100 / 75 | 96.88 / 100 / 100 | 96.88 / 100 / 100 |
| C | open | 851497 | 96.88 / 100 / 81.25 | 96.88 / 100 / 96.88 | 93.75 / 100 / 96.88 | 100 / 100 / 100 | 93.75 / 100 / 78.13 | 96.88 / 100 / 96.88 | 93.75 / 100 / 96.88 |
| C | slope | 149113 | 100 / 100 / 84.38 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 96.88 / 100 / 78.13 | 100 / 100 / 100 | 100 / 100 / 100 |
| C | slope | 851497 | 90.63 / 100 / 87.5 | 96.88 / 100 / 100 | 96.88 / 100 / 100 | 96.88 / 100 / 100 | 90.63 / 100 / 78.13 | 96.88 / 100 / 100 | 96.88 / 100 / 100 |
| C | opennew | 149113 | 96.88 / 100 / 78.13 | 71.88 / 87.5 / 87.5 | 75 / 75 / 75 | 78.13 / 75 / 75 | 40.63 / 50 / 37.5 | 71.88 / 87.5 / 87.5 | 84.38 / 81.25 / 82.81 |
| C | opennew | 851497 | 96.88 / 96.88 / 81.25 | 71.88 / 87.5 / 84.38 | 75 / 75 / 75 | 75 / 75 / 75 | 40.63 / 46.88 / 43.75 | 71.88 / 87.5 / 84.38 | 81.25 / 81.25 / 79.69 |
| C | slopenew | 149113 | 100 / 100 / 84.38 | 78.13 / 87.5 / 87.5 | 78.13 / 75 / 75 | 84.38 / 75 / 75 | 46.88 / 50 / 37.5 | 78.13 / 87.5 / 87.5 | 87.5 / 81.25 / 81.25 |
| C | slopenew | 851497 | 90.63 / 100 / 87.5 | 78.13 / 87.5 / 87.5 | 75 / 75 / 75 | 75 / 75 / 75 | 37.5 / 50 / 34.38 | 78.13 / 87.5 / 87.5 | 84.38 / 81.25 / 81.25 |
| C | openmore | 149113 | 96.88 / 87.5 / 78.13 | 75 / 87.5 / 87.5 | 75 / 87.5 / 87.5 | 75 / 87.5 / 87.5 | 37.5 / 50 / 50 | 75 / 87.5 / 87.5 | 71.88 / 87.5 / 90.63 |
| C | openmore | 851497 | 96.88 / 87.5 / 81.25 | 71.88 / 87.5 / 84.38 | 68.75 / 87.5 / 84.38 | 75 / 87.5 / 87.5 | 31.25 / 50 / 43.75 | 71.88 / 87.5 / 84.38 | 68.75 / 87.5 / 87.5 |
| C | slopemore | 149113 | 100 / 87.5 / 84.38 | 75 / 87.5 / 87.5 | 75 / 87.5 / 87.5 | 75 / 87.5 / 87.5 | 37.5 / 50 / 50 | 75 / 87.5 / 87.5 | 75 / 87.5 / 87.5 |
| C | slopemore | 851497 | 90.63 / 87.5 / 87.5 | 71.88 / 87.5 / 87.5 | 71.88 / 87.5 / 87.5 | 75 / 87.5 / 87.5 | 31.25 / 50 / 50 | 71.88 / 87.5 / 87.5 | 71.88 / 87.5 / 87.5 |
| C | closed | 149113 | 96.88 / 100 / 81.25 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 96.88 / 100 / 100 |
| C | closed | 851497 | 100 / 96.88 / 78.13 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 100 / 100 / 100 |
| G | open | 149113 | 93.75 / 100 / 78.13 | 93.75 / 100 / 100 | 93.75 / 100 / 96.88 | 93.75 / 100 / 100 | 87.5 / 100 / 71.88 | 93.75 / 100 / 100 | 93.75 / 100 / 96.88 |
| G | open | 851497 | 93.75 / 100 / 71.88 | 93.75 / 100 / 96.88 | 93.75 / 100 / 96.88 | 100 / 100 / 84.38 | 93.75 / 100 / 68.75 | 93.75 / 100 / 96.88 | 93.75 / 100 / 100 |
| G | slope | 149113 | 96.88 / 100 / 84.38 | 96.88 / 100 / 100 | 87.5 / 100 / 100 | 100 / 100 / 100 | 84.38 / 100 / 78.13 | 96.88 / 100 / 100 | 87.5 / 100 / 100 |
| G | slope | 851497 | 87.5 / 96.88 / 84.38 | 93.75 / 96.88 / 96.88 | 90.63 / 93.75 / 96.88 | 93.75 / 100 / 100 | 84.38 / 93.75 / 75 | 93.75 / 96.88 / 96.88 | 93.75 / 96.88 / 96.88 |
| G | opennew | 149113 | 93.75 / 100 / 78.13 | 81.25 / 87.5 / 87.5 | 81.25 / 75 / 84.38 | 81.25 / 75 / 87.5 | 50 / 50 / 43.75 | 81.25 / 87.5 / 87.5 | 81.25 / 81.25 / 84.38 |
| G | opennew | 851497 | 93.75 / 100 / 71.88 | 81.25 / 87.5 / 84.38 | 84.38 / 75 / 87.5 | 87.5 / 75 / 78.13 | 59.38 / 50 / 53.13 | 81.25 / 87.5 / 84.38 | 81.25 / 81.25 / 87.5 |
| G | slopenew | 149113 | 96.88 / 100 / 84.38 | 84.38 / 87.5 / 87.5 | 75 / 75 / 87.5 | 87.5 / 75 / 87.5 | 53.13 / 50 / 50 | 84.38 / 87.5 / 87.5 | 75 / 81.25 / 87.5 |
| G | slopenew | 851497 | 87.5 / 96.88 / 84.38 | 81.25 / 84.38 / 84.38 | 78.13 / 68.75 / 84.38 | 84.38 / 75 / 87.5 | 53.13 / 46.88 / 43.75 | 81.25 / 84.38 / 84.38 | 81.25 / 78.13 / 87.5 |
| G | openmore | 149113 | 93.75 / 87.5 / 78.13 | 81.25 / 87.5 / 87.5 | 81.25 / 87.5 / 71.88 | 81.25 / 87.5 / 75 | 53.13 / 50 / 37.5 | 81.25 / 87.5 / 87.5 | 84.38 / 75 / 79.69 |
| G | openmore | 851497 | 93.75 / 87.5 / 71.88 | 81.25 / 87.5 / 84.38 | 81.25 / 87.5 / 71.88 | 87.5 / 87.5 / 59.38 | 56.25 / 50 / 21.88 | 81.25 / 87.5 / 84.38 | 81.25 / 75 / 81.25 |
| G | slopemore | 149113 | 96.88 / 87.5 / 84.38 | 84.38 / 87.5 / 87.5 | 78.13 / 87.5 / 75 | 87.5 / 87.5 / 75 | 53.13 / 50 / 37.5 | 84.38 / 87.5 / 87.5 | 78.13 / 75 / 82.81 |
| G | slopemore | 851497 | 87.5 / 84.38 / 84.38 | 81.25 / 84.38 / 84.38 | 78.13 / 81.25 / 71.88 | 81.25 / 87.5 / 75 | 50 / 43.75 / 40.63 | 81.25 / 84.38 / 84.38 | 81.25 / 71.88 / 78.13 |
| G | closed | 149113 | 96.88 / 100 / 78.13 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 100 / 100 / 93.75 |
| G | closed | 851497 | 78.13 / 100 / 78.13 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 93.75 / 96.88 / 93.75 |

All values in percent. Each joint point counts a complete pair of histories. The first four rows for each family test familiar language on fresh names and ink. New tests earlier unfamiliar wording again and more tests a further held set. On the previous held wording C1 gained 37.5–46.88 points over the old zero as predicted. This still misses. Closed shapes remain at zero. Same priors and 32 pairs per condition as R3LINK. No selection of the better seeds.

[Negative controls](results/R3LINKR/negative.csv) contain 512 attempts on each of two sets. C issued 64 / 64 / 64 commands on each and actually put the pen down 62 / 64 / 64 and 62 / 64 / 62 times. G issued and touched 0 / 64 / 0 times per set. Every trigger was the sixth phrase “Never show a picture of ...” in the eight held forms. To reproduce that count take the go flag at person i in questions[j] of each negative panel in each checks file, grouped by (i + j) mod 8 starting at zero. The write line also fired on 172 / 192 / 256 and 174 / 192 / 256 of these 512 C attempts, G 128 / 320 / 192 both times. It fired for other phrases, even where the pen stayed still. This observation cannot tell us whether a stored name actually changed. R3SCOPE tests later recall on the newer architecture.

[Full results](results/R3LINKR/per_panel.csv) · [Earlier skills](results/R3LINKR/retention.csv) · [Scoring and replay](intent_bound.py). All specific forecasts including at least one language failure held. This configuration fails the combined gate. No second revision.

## R3FLOOD • A useful answer can disappear while the circuit thinks

[Transition](flood_cell.py) · [Pictures and grading](flood_world.py) · [Practice](flood_fit.py) · [Free fields](results/R3FLOOD/) · [Scores](results/R3FLOOD/per_panel.csv) · [Differences](results/R3FLOOD/differences.csv)

The entire learned board rule has 533 C parameters, 531 G. The same cell sees one RGB pixel, its own previous hidden charges and four neighbours, combined by strongest channel S or average A. A learned scalar from each neighbour competes with local wait and finish scores. No information travels faster than one square per step. No text, distance number, target detector or route list. The examiner generated shortest next actions for **every** valid start up to distance 13 and unreachable positions, including ties. A separate frozen action map was recorded at each time. During grading the cursor reads each site's actual winning terminal, with a wall collision, loop or premature end counted against completion.

**All failed.** The registered time was 96 even though training used 16. At 16 all six strongest models and all three average GRUs finished all 192 near boards exactly. C with average inputs was weaker. At 96 no model finished any of the deep or far boards. The predicted 80% near arrivals, ten point S advantage on deep arrivals and 50 point C gain on first moves on each fork set all missed.

| Model | Scene | Set | Time | first | arrived | exact | crash |
|---|---|---|---|---|---|---|---|
| CS | near | 648553 | t96 | 55.21 / 53.13 / 67.71 | 0 / 1.04 / 2.08 | 0 / 1.04 / 2.08 | 0 / 1.04 / 0 |
| CS | near | 997307 | t96 | 42.71 / 40.63 / 52.08 | 0 / 1.04 / 2.08 | 0 / 1.04 / 2.08 | 0 / 2.08 / 0 |
| CS | deep | 648553 | t96 | 67.71 / 56.25 / 68.75 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| CS | deep | 997307 | t96 | 56.25 / 64.58 / 64.58 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 1.04 / 0 |
| GS | near | 648553 | t96 | 48.96 / 17.71 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 2.08 / 0 |
| GS | near | 997307 | t96 | 40.63 / 11.46 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 3.13 / 0 |
| GS | deep | 648553 | t96 | 53.13 / 19.79 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 51.04 / 0 |
| GS | deep | 997307 | t96 | 60.42 / 17.71 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 48.96 / 0 |
| CA | near | 648553 | t96 | 60.42 / 22.92 / 69.79 | 3.13 / 0 / 1.04 | 2.08 / 0 / 1.04 | 5.21 / 0 / 4.17 |
| CA | near | 997307 | t96 | 56.25 / 20.83 / 54.17 | 1.04 / 0 / 1.04 | 1.04 / 0 / 1.04 | 4.17 / 0 / 5.21 |
| CA | deep | 648553 | t96 | 75 / 27.08 / 63.54 | 0 / 0 / 0 | 0 / 0 / 0 | 5.21 / 0 / 5.21 |
| CA | deep | 997307 | t96 | 68.75 / 13.54 / 63.54 | 0 / 0 / 0 | 0 / 0 / 0 | 5.21 / 0 / 4.17 |
| GA | near | 648553 | t96 | 40.63 / 12.5 / 48.96 | 0 / 0 / 0 | 0 / 0 / 0 | 3.13 / 0 / 0 |
| GA | near | 997307 | t96 | 39.58 / 7.29 / 55.21 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| GA | deep | 648553 | t96 | 72.92 / 11.46 / 58.33 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| GA | deep | 997307 | t96 | 68.75 / 8.33 / 46.88 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |

On the two-pixel fork, the same cursor must go one way in one history, the other way in the twin. Every C-S and G-S pair failed to pick both first turns by step 16. The results at step 64 show delayed information used well, before some fields lost that ability. The policy at any one time was insufficient for the entire journey. Timing the readout from the answers would be cheating. We keep the 96-tick misses.

| Model | Scene | Set | Time | pair_first | pair_exact |
|---|---|---|---|---|---|
| CS | fork | 648553 | t64 | 97.92 / 97.92 / 97.92 | 0 / 0 / 0 |
| CS | fork | 997307 | t64 | 95.83 / 95.83 / 95.83 | 0 / 0 / 0 |
| CS | fork | 648553 | t96 | 0 / 4.17 / 37.5 | 0 / 0 / 0 |
| CS | fork | 997307 | t96 | 0 / 2.08 / 45.83 | 0 / 0 / 0 |
| CS | fork | 648553 | change96 | 0 / 0 / 0 | 0 / 0 / 0 |
| CS | fork | 997307 | change96 | 0 / 0 / 0 | 0 / 0 / 0 |
| GS | fork | 648553 | t64 | 100 / 62.5 / 95.83 | 0 / 0 / 0 |
| GS | fork | 997307 | t64 | 97.92 / 56.25 / 100 | 0 / 0 / 0 |
| GS | fork | 648553 | t96 | 0 / 93.75 / 0 | 0 / 0 / 0 |
| GS | fork | 997307 | t96 | 0 / 93.75 / 0 | 0 / 0 / 0 |
| GS | fork | 648553 | change96 | 0 / 4.17 / 0 | 0 / 0 / 0 |
| GS | fork | 997307 | change96 | 0 / 0 / 0 | 0 / 0 / 0 |

Two new decks with 96 boards or 48 pairs per condition. Full time course, hidden-state donor, broken links, alternate pooling, changed gate, sealed loop and blank trials appear in the linked records. The partial transfer forecast for G is supported by its earlier results. Run `flood_test.py --jobs CS1 CA1 GS2 GA2 CS3 CA3` and a second time with `GS1 GA1 CS2 CA2 GS3 GA3`. No checkpoint required for `flood_report.py`. The scripts use synthetic images only.

## R3STUDIO • Teach two symbols in a local window

[Open the guide](STUDIO.md) · [Launcher](Circuit%20Studio.cmd) · [Recorded speech and motion](results/R3STUDIO/) · [Test script](studio_test.py)

Use **Run example** or draw and name your own picture. This is the actual asynchronous R3CANVAS circuit, U arm. Both C and G variants in all three seeds scored 6 / 6 on each of two admissions, name from sight, centre reached, two exact motifs in a blank drawing, exact save and restore, redraw and independent styling of the first stroke without changing either stroke's geometry or the neighbour's colour. Every run passed all six lessons together. I forecast at least one clear failure. These are small user-interface checks with three new motifs per card, two labels per lesson and one relation. They overlap the standard teaching syntax. The physical SVG groups reflect the model's presses, with XML produced by the app. New user gestures, arbitrary pictures and conversation are much harder questions.

The launcher also ran C1 with `--test`. The grade in each raw file can be reconstructed by `grade` in the test script. Run `studio_test.py --jobs C1 G1 C2 G2 C3 G3` to repeat on the original CPU setup, then `studio_test.py --report` with the corresponding R3CANVAS files for the additional identity check. All UI checks used isolated temporary data. Saves in normal use are private unencrypted numeric snapshots.

## R3GLYPH • A picture learns a name from a gesture

[What the network did](results/R3GLYPH/per_panel.csv) · [Direct supervision comparison](results/R3GLYPH/effects.csv) · [Mechanism](glyph_cell.py) · [Lesson](glyph_world.py)

No familiar role was required. The same bank lets the pixels recover a name or two names drive a new layout. The sensory input has two 48 × 48 planes and the words of this turn. Pairs see identical cards and text. Reverse only the first two gestures through the first 14 turns. Distinct teaching histories must survive a rearrangement, two-noun reversal, relabelling, a retired name, a missing item and a conflict. C and G each have 16,302 fitted parameters plus the same 6,144 fast connections. U sees final behaviour including a confirmation name. A also sees action class and term positions. Both have strong priors including the six anonymous groups, fixed tiling, letter representation, red teacher pointer, occupancy, ambiguity suppression, monotone selection of two nouns and same-size pixel transfer. No general scene parsing or learned coordinate system.

All four arms at all three seeds got **48 / 48 pairs entirely correct across 19 events** on both long and both short ordinary panels. They also did this in the lower-contrast diagnostic. Planned pixels had to match exactly. The held motifs have at least 18 ink cells, the training motifs at most 15. Held names were excluded from training by a spelling partition. All three interventions took the original five-task joint rate to zero. Exchange only ink and all were correct for the other history. This demonstrates binding in these contacts, not learning the ideas of drawing, meaning or memory from scratch. These are output plans and contacts. Use the R3CANVAS exam for spoken words and actual completed strokes.

### Additional wording

Table entries are paired percentages. Order requires both noun orders, task requires all five primary positive requests and whole all 19 events. Donor requires the five correct swapped results.

| Model | Condition | Set | identify | point | draw | order | task | whole | donor |
|---|---|---|---|---|---|---|---|---|---|
| CU | wording | 177299 | 87.5 / 100 / 100 | 75 / 100 / 87.5 | 87.5 / 100 / 100 | 81.25 / 97.92 / 97.92 | 68.75 / 97.92 / 85.42 | 56.25 / 97.92 / 85.42 | 68.75 / 97.92 / 85.42 |
| CU | wording | 811871 | 87.5 / 100 / 100 | 75 / 100 / 87.5 | 87.5 / 100 / 100 | 81.25 / 97.92 / 97.92 | 68.75 / 97.92 / 85.42 | 56.25 / 97.92 / 85.42 | 68.75 / 97.92 / 85.42 |
| CA | wording | 177299 | 87.5 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 87.5 / 100 / 97.92 | 87.5 / 100 / 97.92 | 50 / 87.5 / 97.92 | 87.5 / 100 / 97.92 |
| CA | wording | 811871 | 87.5 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 87.5 / 100 / 97.92 | 87.5 / 100 / 97.92 | 50 / 87.5 / 97.92 | 87.5 / 100 / 97.92 |
| GU | wording | 177299 | 100 / 100 / 100 | 87.5 / 100 / 87.5 | 100 / 100 / 100 | 83.33 / 91.67 / 93.75 | 70.83 / 91.67 / 81.25 | 70.83 / 91.67 / 81.25 | 70.83 / 91.67 / 81.25 |
| GU | wording | 811871 | 100 / 100 / 100 | 87.5 / 100 / 87.5 | 100 / 100 / 100 | 83.33 / 93.75 / 93.75 | 70.83 / 93.75 / 81.25 | 70.83 / 93.75 / 81.25 | 70.83 / 93.75 / 81.25 |
| GA | wording | 177299 | 87.5 / 100 / 100 | 87.5 / 100 / 87.5 | 87.5 / 100 / 87.5 | 85.42 / 100 / 93.75 | 85.42 / 100 / 68.75 | 72.92 / 100 / 45.83 | 85.42 / 100 / 68.75 |
| GA | wording | 811871 | 87.5 / 100 / 100 | 87.5 / 100 / 87.5 | 87.5 / 100 / 87.5 | 85.42 / 100 / 93.75 | 85.42 / 100 / 68.75 | 72.92 / 100 / 45.83 | 85.42 / 100 / 68.75 |

All failures were on this wording condition. CU1 missed pointing, a new view and donor transfer. CA1 missed retired and conflict, CA2 the quiet test. GU1 and GA3 missed donor transfer. GA1 missed a new view. I expected weak uncoached transfer. Coaching gained 11.11 points for C but only 3.12 for G on task, 7.12 together, below the 10 forecast. More labels were no guarantee of better refusals. The two decks share the same word schedule, so the same phrase can fail twice. [Pair bootstrap](results/R3GLYPH/intervals.csv) is conditional on this grammar.

Run `glyph_exam.py --jobs CU1 CA1 GU2 GA2 CU3 CA3` and `glyph_exam.py --jobs GU1 GA1 CU2 CA2 GU3 GA3` separately on CUDA, 2,600 updates of 24 groups from 3,072 lessons, fixed seeds and final fits. Public-only verification with `glyph_report.py`.

## R3ZR • A constant sound on the admission branch

[All free replies and paired controls](results/R3ZR/) · [Code](spelling_carrier.py) · [Registration and predictions](../LOG.md)

A name can have two jobs. The old speaker needs to know **that** someone has a name. The spelling current needs to know **which** name. Now one constant familiar sound, Rex, reaches the ordinary listener on admission while the learned contact charges the real incoming letters. This applies to every admitted name. The emitted letters still feed back. Same earlier role lessons, term supervision, 14 × 54 spelling bank per context, frozen v1.1 weights and match to a GRU for each addition. No output dictionary, added training, external store or new parameters. This is a narrow, designed separation.

Y is the earlier listener alone, Z adds the previous spelling pulse, R uses the fixed admission sound. All pairs require **both** free histories to be correct. Donor is individual uptake after exchanging only letter charges. Loss is in points after erasure. 969503 is a repeated failure panel. The others are new. Ordinary and lowercase results are also in [paired.csv](results/R3ZR/paired.csv).

| Family | Names | Panel | pair_first | pair_follow | pair_revised | pair_all | donor | loss |
|---|---|---|---|---|---|---|---|---|
| CZ | long | 247343 | 95.31 / 98.44 / 75 | 95.31 / 98.44 / 85.94 | 96.88 / 100 / 92.19 | 89.06 / 81.25 / 62.5 | 96.09 / 98.44 / 85.94 | 95.31 / 98.44 / 75 |
| CZ | long | 762941 | 96.88 / 100 / 79.69 | 96.88 / 100 / 92.19 | 95.31 / 100 / 89.06 | 76.56 / 89.06 / 57.81 | 96.88 / 100 / 88.28 | 96.88 / 100 / 79.69 |
| CZ | long | 969503 | 93.75 / 100 / 82.81 | 95.31 / 100 / 92.19 | 100 / 100 / 85.94 | 81.25 / 78.13 / 60.94 | 94.53 / 100 / 91.41 | 93.75 / 100 / 82.81 |
| CR | long | 247343 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 |
| CR | long | 762941 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 |
| CR | long | 969503 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 |
| GZ | long | 247343 | 95.31 / 98.44 / 71.88 | 95.31 / 98.44 / 82.81 | 98.44 / 100 / 90.63 | 85.94 / 81.25 / 59.38 | 96.09 / 98.44 / 82.81 | 95.31 / 98.44 / 71.88 |
| GZ | long | 762941 | 92.19 / 98.44 / 81.25 | 92.19 / 98.44 / 92.19 | 93.75 / 98.44 / 89.06 | 75 / 84.38 / 59.38 | 92.19 / 98.44 / 89.06 | 92.19 / 98.44 / 81.25 |
| GZ | long | 969503 | 92.19 / 100 / 82.81 | 93.75 / 100 / 92.19 | 96.88 / 100 / 84.38 | 81.25 / 78.13 / 60.94 | 92.97 / 100 / 89.84 | 92.19 / 100 / 82.81 |
| GR | long | 247343 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 |
| GR | long | 762941 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 |
| GR | long | 969503 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 |

Both R families got every one of 64 pairs right on all nine turns on each of six fresh and three repeated panels, including introductions, a second fact, an uncued follow-up, a correction and a missing fact. The repeated first-query gain for C3 was 17.19 points, beating the 10 point prediction. All R speaker stimuli on the first statement matched across twins, none of the invented twins received a spurious Rex. The predicted regression versus Z was wrong.

| Setting | name | known | invented_name | invented_draw | invented_late | invented_all |
|---|---|---|---|---|---|---|
| CY | 100.00 / 100.00 / 100.00 | 84.09 / 78.78 / 80.81 | 0.00 / 0.00 / 0.00 | 94.79 / 90.10 / 100.00 | 42.58 / 40.92 / 41.11 | 59.90 / 59.47 / 59.21 |
| CZ | 100.00 / 100.00 / 100.00 | 84.09 / 78.78 / 80.81 | 99.22 / 98.96 / 95.31 | 94.79 / 89.58 / 100.00 | 98.54 / 96.29 / 93.85 | 98.89 / 98.31 / 96.45 |
| CR | 100.00 / 100.00 / 100.00 | 84.09 / 78.78 / 80.81 | 100.00 / 100.00 / 100.00 | 94.79 / 89.58 / 100.00 | 98.93 / 97.07 / 96.68 | 99.58 / 99.02 / 98.54 |
| GY | 100.00 / 100.00 / 97.79 | 82.53 / 78.78 / 81.12 | 0.00 / 0.00 / 0.00 | 82.29 / 90.10 / 97.40 | 40.33 / 40.92 / 39.94 | 58.63 / 59.47 / 58.69 |
| GZ | 100.00 / 100.00 / 97.79 | 82.53 / 78.78 / 81.12 | 95.57 / 98.44 / 93.23 | 82.29 / 89.58 / 97.40 | 94.04 / 96.09 / 91.50 | 96.74 / 98.18 / 95.41 |
| GR | 100.00 / 100.00 / 100.00 | 82.53 / 78.78 / 81.28 | 100.00 / 100.00 / 100.00 | 82.29 / 89.58 / 100.00 | 96.68 / 97.07 / 96.68 | 98.31 / 99.02 / 98.54 |

The separate new 48-turn visits used five invented names and 768 direct queries per seed and family. Every R name was right. The draw score here is on the old spoken picture **code**. Other skills can still slip. C3 counts there were 77.60% versus Y's 81.25%. That harder panel was graded on names and drawing, the familiar skill panels on three point retention. No claim of 100% general conversation. [Full retention](results/R3ZR/per_panel.csv) and [intervals](results/R3ZR/intervals.csv).

Run `carrier_test.py --seed 1 2 3` with the original private R3Z setup. Run `carrier_report.py` for independent grading.

## R3FIELDR • A fading signal back through the marks

A branch can need a second visit to the same junction while the pen is still down. Fresh locations excite their neighbours. Links under wet pixels transmit the strongest incoming charge, retaining 92% per hop. The tip can follow it back to another unfinished branch. No stack, assigned component number, path table, new camera frames or examiner endpoints. The original R3FIELD fits are frozen.

| Model | Condition | Set | finished | success | components | exact | steps |
|---|---|---|---|---|---|---|---|
| C | detail | 656357 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 216.33 / 215.44 / 214.92 |
| C | detail | 894067 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 225.36 / 222.21 / 226.08 |
| C | detail_brief | 656357 | 98.96 / 98.96 / 100 | 98.96 / 98.96 / 100 | 9.38 / 11.46 / 9.38 | 100 / 98.96 / 100 | 242.23 / 242.03 / 238.97 |
| C | detail_brief | 894067 | 98.96 / 100 / 96.88 | 98.96 / 100 / 96.88 | 13.54 / 15.63 / 13.54 | 98.96 / 100 / 97.92 | 240.81 / 242.9 / 244.68 |
| C | open_flat | 656357 | 93.75 / 93.75 / 93.75 | 93.75 / 93.75 / 93.75 | 44.79 / 44.79 / 44.79 | 93.75 / 93.75 / 93.75 | 235.03 / 235.03 / 235.03 |
| C | open_flat | 894067 | 95.83 / 95.83 / 95.83 | 95.83 / 95.83 / 95.83 | 36.46 / 36.46 / 36.46 | 95.83 / 95.83 / 95.83 | 239.13 / 239.13 / 239.13 |
| C | blur_soft | 656357 | 100 / 100 / 100 | 100 / 100 / 100 | 98.96 / 100 / 95.83 | 100 / 100 / 100 | 220.1 / 219.27 / 222.52 |
| C | blur_soft | 894067 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 98.96 | 100 / 100 / 100 | 221.95 / 218.74 / 221.32 |
| G | detail | 656357 | 100 / 98.96 / 98.96 | 100 / 98.96 / 98.96 | 100 / 87.5 / 87.5 | 94.79 / 87.5 / 87.5 | 221.43 / 222.83 / 221.41 |
| G | detail | 894067 | 98.96 / 92.71 / 95.83 | 98.96 / 92.71 / 95.83 | 98.96 / 75 / 75 | 89.58 / 75 / 75 | 228.4 / 234.72 / 235.39 |
| G | detail_brief | 656357 | 98.96 / 94.79 / 97.92 | 98.96 / 94.79 / 97.92 | 9.38 / 9.38 / 9.38 | 94.79 / 87.5 / 87.5 | 245.06 / 245.95 / 246.47 |
| G | detail_brief | 894067 | 96.88 / 92.71 / 91.67 | 96.88 / 92.71 / 91.67 | 13.54 / 13.54 / 13.54 | 89.58 / 75 / 75 | 243.72 / 249.71 / 251.51 |
| G | open_flat | 656357 | 93.75 / 93.75 / 93.75 | 93.75 / 93.75 / 93.75 | 44.79 / 44.79 / 44.79 | 93.75 / 93.75 / 93.75 | 235.03 / 235.03 / 235.03 |
| G | open_flat | 894067 | 95.83 / 95.83 / 95.83 | 95.83 / 95.83 / 95.83 | 36.46 / 36.46 / 36.46 | 95.83 / 95.83 / 95.83 | 239.13 / 239.13 / 239.13 |
| G | blur_soft | 656357 | 100 / 88.54 / 100 | 100 / 88.54 / 100 | 100 / 31.25 / 97.92 | 98.96 / 28.13 / 67.71 | 219.54 / 268.83 / 220.27 |
| G | blur_soft | 894067 | 100 / 82.29 / 100 | 100 / 82.29 / 100 | 100 / 30.21 / 100 | 98.96 / 23.96 / 72.92 | 219.99 / 264.66 / 219.76 |

These are the junction test at 24 and four propagation steps, the fixed open control, and the blur test without new contrast clipping. Steps is the mean motor duration, up to 384. All other entries are percentages, seed order 1 / 2 / 3. [Every scored condition](results/R3FIELDR/per_panel.csv) and [2,000 resamples by pair](results/R3FIELDR/intervals.csv).

**The effect is causal, primarily structural.** Each set has 96 new pictures per condition. Both the frozen parent and the revised version with zero spread score zero on the junction component mark in every seed. C rises to 96 / 96 / 96 twice with full spread. G reaches 96 / 84 / 84 and 95 / 72 / 72. G2 misses finish and components, G3 components on the second set. The fixed no-weight version also gets 96/96 junctions twice. This comparison rules out crediting that behaviour to learned circuitry alone.

All six trained policies got 100 / 100 / 100% on each clean, blurred and blank gate in both sets. They returned to the exact touch on all closed components in the rectangular and mixed sets. Without the first-touch attraction every box failed that exact closure check. Exchange gives 100 / 100 / 100% donor success and zero original success. Removing the shunt or pooling directions gives zero mixed success. The fixed control gets only 44.79% and 36.46% exact one-touch open pictures, 100% on boxes and 88.54% and 86.46% on mixed. I expected strong gains for open control from learning and for junctions from propagation. Both held. Fewer than 15% timed out in every main condition. My concern about that bar was misplaced.

**Help and reproduction.** All R3FIELD training priors. Fixed contrast saturation around half brightness. New mechanical constraints include eligibility from a learned cutoff and shunt, a hierarchy between fresh choices, wet paths, one-step home and release, a first-touch voltage and 24 local settling iterations at a dead end. The no-weights policy replaces optics with raw clipped brightness, uses a half cutoff, equal starting and movement preferences, full inhibition and the same spread. [Wiring](return_field.py), [controls](return_test.py), [independent replay](return_report.py). Run `return_test.py --jobs CPE1 GPE2 CPE3` and `return_test.py --jobs GPE1 CPE2 GPE3` on CUDA with the original R3FIELD weights, then `return_report.py` to score the public films alone. No new fitting. A restricted pixel simulator, separate from the speech score.

## R3LINK • Speak a name from a picture, draw the picture from a name

Each new history starts by pointing to one of three pictures and telling the model an invented name for a role, then doing the same for another role. Its twin hears every word identically with just those two pointing gestures exchanged. Later both look at the same rearranged cards and are asked the same question. The correct answer differs. On a blank screen the same name now calls for a different drawing. The model must then handle a rename without seeing the picture again. It has a single numeric state (405,540 bytes per user) driving the same v1.1 speaker and a pen on a separate clock.

| Model | Condition | Set | visual | first_paired | changed_paired | neighbour_paired | joint | donor_draw | retired_spoken |
|---|---|---|---|---|---|---|---|---|---|
| C | open | 709663 | 96.88 / 100 / 90.63 | 100 / 100 / 100 | 100 / 100 / 100 | 96.88 / 100 / 100 | 96.88 / 100 / 78.13 | 100 / 100 / 100 | 100 / 100 / 90.63 |
| C | open | 368117 | 90.63 / 100 / 81.25 | 96.88 / 100 / 93.75 | 96.88 / 100 / 93.75 | 96.88 / 100 / 100 | 87.5 / 100 / 71.88 | 96.88 / 100 / 93.75 | 96.88 / 100 / 84.38 |
| C | slope | 709663 | 100 / 100 / 78.13 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 68.75 | 100 / 100 / 100 | 100 / 100 / 84.38 |
| C | slope | 368117 | 96.88 / 100 / 84.38 | 96.88 / 100 / 100 | 93.75 / 100 / 100 | 100 / 100 / 100 | 93.75 / 100 / 75 | 96.88 / 100 / 100 | 93.75 / 100 / 93.75 |
| C | opennew | 709663 | 71.88 / 87.5 / 90.63 | 50 / 100 / 100 | 50 / 87.5 / 100 | 37.5 / 96.88 / 100 | 0 / 71.88 / 78.13 | 50 / 100 / 100 | 50 / 87.5 / 93.75 |
| C | opennew | 368117 | 68.75 / 87.5 / 81.25 | 50 / 100 / 93.75 | 50 / 87.5 / 93.75 | 37.5 / 100 / 100 | 0 / 75 / 71.88 | 50 / 100 / 93.75 | 46.88 / 87.5 / 87.5 |
| C | slopenew | 709663 | 75 / 87.5 / 78.13 | 50 / 96.88 / 100 | 50 / 84.38 / 100 | 37.5 / 96.88 / 100 | 0 / 71.88 / 68.75 | 50 / 96.88 / 100 | 50 / 85.94 / 90.63 |
| C | slopenew | 368117 | 75 / 87.5 / 84.38 | 46.88 / 100 / 100 | 46.88 / 87.5 / 100 | 37.5 / 100 / 100 | 0 / 75 / 75 | 46.88 / 100 / 100 | 46.88 / 87.5 / 90.63 |
| C | closed | 709663 | 100 / 100 / 68.75 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 96.88 / 100 / 90.63 |
| C | closed | 368117 | 96.88 / 100 / 81.25 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 100 / 100 / 84.38 |
| G | open | 709663 | 90.63 / 90.63 / 90.63 | 100 / 96.88 / 96.88 | 96.88 / 96.88 / 96.88 | 90.63 / 93.75 / 100 | 90.63 / 90.63 / 78.13 | 100 / 96.88 / 96.88 | 96.88 / 87.5 / 100 |
| G | open | 368117 | 93.75 / 96.88 / 78.13 | 96.88 / 96.88 / 93.75 | 96.88 / 96.88 / 93.75 | 100 / 100 / 96.88 | 90.63 / 96.88 / 68.75 | 96.88 / 96.88 / 93.75 | 96.88 / 84.38 / 93.75 |
| G | slope | 709663 | 93.75 / 96.88 / 68.75 | 100 / 96.88 / 96.88 | 93.75 / 96.88 / 93.75 | 93.75 / 100 / 93.75 | 87.5 / 96.88 / 62.5 | 100 / 96.88 / 96.88 | 93.75 / 84.38 / 100 |
| G | slope | 368117 | 90.63 / 100 / 78.13 | 93.75 / 100 / 93.75 | 87.5 / 100 / 90.63 | 90.63 / 100 / 100 | 81.25 / 100 / 71.88 | 93.75 / 100 / 93.75 | 84.38 / 93.75 / 96.88 |
| G | opennew | 709663 | 78.13 / 90.63 / 78.13 | 62.5 / 96.88 / 71.88 | 62.5 / 96.88 / 71.88 | 40.63 / 93.75 / 75 | 12.5 / 90.63 / 25 | 62.5 / 96.88 / 71.88 | 50 / 87.5 / 75 |
| G | opennew | 368117 | 81.25 / 96.88 / 68.75 | 62.5 / 96.88 / 71.88 | 59.38 / 96.88 / 68.75 | 46.88 / 100 / 71.88 | 12.5 / 96.88 / 18.75 | 62.5 / 96.88 / 71.88 | 50 / 96.88 / 68.75 |
| G | slopenew | 709663 | 81.25 / 96.88 / 59.38 | 62.5 / 96.88 / 75 | 59.38 / 96.88 / 71.88 | 40.63 / 100 / 71.88 | 12.5 / 96.88 / 25 | 62.5 / 96.88 / 75 | 46.88 / 87.5 / 75 |
| G | slopenew | 368117 | 81.25 / 100 / 65.63 | 56.25 / 100 / 68.75 | 56.25 / 100 / 68.75 | 37.5 / 100 / 75 | 9.38 / 100 / 31.25 | 56.25 / 100 / 68.75 | 43.75 / 87.5 / 75 |
| G | closed | 709663 | 96.88 / 96.88 / 65.63 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 100 / 84.38 / 93.75 |
| G | closed | 368117 | 93.75 / 96.88 / 78.13 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 96.88 / 81.25 / 96.88 |

Each percentage is in seed order. 32 paired worlds per set. Visual requires the full reply in each world. First, changed and neighbouring checks require correctly started and completed drawings within one pixel in both worlds. Joint requires the visual plus all three drawings **and** the associated full spoken answers in both. Retired spoken grades a refusal per individual. Donor draw exchanges only the recalled image contacts. [Scores](results/R3LINK/per_panel.csv) include all exchange/erasure and exact ink checks. [Intervals](results/R3LINK/intervals.csv) resample pairs within a set. [Public movements and replies](results/R3LINK).

**Fail.** Ordinary open and sloped action checks passed 4 / 4 / 3 of four panels C, 4 / 4 / 1 G. Exchanging images moves both drawing and speech. Removing letters before the first request costs at least 93.75 points on these panels. The less familiar commands break C1 completely on joint scores, and rectangles fail in every model. [Earlier reworded questions](results/R3LINK/retention.csv) changed by 0 / −12.5 / 0 points C and 0 / −50 / −14.06 G. Some simple questions were treated as visual. No action was taken in the long invented-name or mixed controls. I anticipated ordinary visual and exchange success in at least two seeds, trouble on some ordinary panels or refusals, unfamiliar commands and rectangles. All occurred.

**Credit and replication.** The [single-state transition](link_state.py) freezes [R3Z](spelling_current.py) and R3OR with all priors above. Hand-designed red pointer pooling, three registered 48 × 48 colour crops, simultaneous cue, blue start, fixed orientation and scale, normalized dot product, learned null, 8 groups of ink, blue coordinates and 24 topic voltages alongside the existing spelling contacts. A rejected cue opens the otherwise spare row, the retrieved topic drives a familiar question, ordinary assertions can rename without a new image, and one intent can launch the pen. No external remembered picture, word lookup, second answer model or supplied correct selector at test. The [practice loss](link_lesson.py) uses clean simulated occupied contacts, additional action labels, explicit target **contact identity** or null and requested image reconstruction. C/G parts 10,195 / 10,192 plus the same earlier equipment. This compares the added controllers, not entire independent language models.

Run `link_lesson.py --seeds 1 2 3` on CPU (2,000 × 64, AdamW .003), `link_test.py --seeds 1 2 3` locally on CUDA and `link_report.py` for weight-free replay. [New cases](link_cases.py), [coupling](link_cell.py), [state files](link_runtime.py), [scorer](link_report.py).

## R3FIELD • The pen can choose its own starts

There is only one observation, a 48 × 48 grey picture. No blue dot. There is no stored path, ordered stroke list, starting coordinate, number of parts or lift schedule for the controller. From scratch it learns ink and start voltages at each location. One strong remaining location attracts a lifted tip. In contact, eight adjacent location currents compete against lift. The marks the model actually makes open inhibitory links so the current can move somewhere else. A locally settled circuit or a GRU of exactly 1,939 learned parameters drives the same geometry. Compare the [model](field_cell.py), [world](field_world.py), [training and simulation](field_fit.py), [independent pen replay](field_report.py) and [all scores](results/R3FIELD/per_panel.csv).

| Model | Condition | Set | success | components | exact | clean |
|---|---|---|---|---|---|---|
| C | open | 455923 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 |
| C | open | 978181 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 |
| C | box | 455923 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 |
| C | box | 978181 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 |
| C | mixed | 455923 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 |
| C | mixed | 978181 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 |
| C | blur | 455923 | 98.96 / 100 / 96.88 | 77.08 / 95.83 / 75 | 98.96 / 100 / 96.88 | 77.08 / 95.83 / 75 |
| C | blur | 978181 | 100 / 100 / 96.88 | 84.38 / 98.96 / 79.17 | 100 / 100 / 97.92 | 84.38 / 98.96 / 79.17 |
| C | detail | 455923 | 54.17 / 53.13 / 52.08 | 0 / 0 / 0 | 54.17 / 54.17 / 53.13 | 0 / 0 / 0 |
| C | detail | 978181 | 54.17 / 50 / 52.08 | 0 / 0 / 0 | 54.17 / 51.04 / 53.13 | 0 / 0 / 0 |
| G | open | 455923 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 |
| G | open | 978181 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 |
| G | box | 455923 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 |
| G | box | 978181 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 |
| G | mixed | 455923 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 |
| G | mixed | 978181 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 |
| G | blur | 455923 | 100 / 77.08 / 100 | 100 / 27.08 / 100 | 100 / 20.83 / 90.63 | 100 / 19.79 / 90.63 |
| G | blur | 978181 | 100 / 81.25 / 100 | 100 / 32.29 / 100 | 100 / 26.04 / 96.88 | 100 / 26.04 / 96.88 |
| G | detail | 455923 | 36.46 / 37.5 / 39.58 | 0 / 0 / 0 | 36.46 / 36.46 / 38.54 | 0 / 0 / 0 |
| G | detail | 978181 | 31.25 / 35.42 / 32.29 | 0 / 0 / 0 | 31.25 / 32.29 / 31.25 | 0 / 0 / 0 |

Each set has 96 images per condition, seed order 1 / 2 / 3 in percent. Success requires release, completion and geometry within one pixel. Components adds exactly one press per target component and coverage on each. Exact compares unique wet pixels. Clean requires both exact and components. These are simulations with pressure and movement, one pixel at a time. Across 576 clean open, rectangular and mixed pictures per seed, **all six fits** succeeded, including exact ink. For all boxes and mixed pictures the final point of every closed component is within one pixel of its first. **Zero** satisfy exact return to that point. Their raster is closed. The two harder diagnostic sets show where physical control fails. Crossings and branches do occur inside a component. Their touch gate is deliberately strict.

All families on both sets had 100 / 100 / 100% clean-screen quiet, 100 / 100 / 100% individual and both-donor success when only the goal charges were swapped in the mixed set, and 100 / 100 / 100 point losses under exchange, shunt removal and direction pooling. Pooled directions never touched the surface. Shunt removal did allow contact but never finished. I expected both losses. I was wrong about extra touches on the clean curves. There is no evidence here that the circuit beats the GRU. [Uncertainty by paired picture](results/R3FIELD/intervals.csv).

**Credit.** This is a new isolated multi-component task, independently of speech and of the fixed-origin R3OR. Keep that older closed-path failure. Hand-set camera and alignment, a shared 3 × 3 field, eight neighboring directions, lifted global site contest, direction signs, physical coincidence to touch, pressure switch, gated release and rest, direct feedback of own marks, boundary and time limit. The initial cursor varies. The environment does not remember which component is next. Supervision includes goal ink, allowable start sites, residual ink and next-step choice including lift at walk ends. Only single open, one-to-three segment walks in practice, 4,096 per seed. No boxes or circular outlines. Both share the samples, shuffled indices and objectives. No deployment outside this model.

Run `field_fit.py --jobs CPE1 GPE2 CPE3` and `field_fit.py --jobs GPE1 CPE2 GPE3` separately on CUDA with the stated settings, AdamW .003, 2,400 updates of 128. Weights stay in the private R3FIELD folder. Recount all movements without weights using `field_report.py`. [Private checkpoints and public policy](../COSTS.md).

## R3ZS • The same conversation after two exits

Pass on the specified persistence test. Resume a 23-line visit twice in actual fresh processes, with no history replay. There are 32 held visits per seed and family. Each save contains the same numeric state used during the conversation, with a small integrity and model check. Only that payload crosses visits. A separate uninterrupted process produced identical records on all 23 lines plus both transfer comparisons in every run. No replies hit the cap. Empty state answered zero first-restart questions. All light checks passed. I expected parity and strong recall, and at least one follow-up or drawing failure. All happened.

| Setting | follow_one | recall | follow_two | changed | old | missing | draw | joint |
|---|---|---|---|---|---|---|---|---|
| C | 100.00 / 100.00 / 93.75 | 98.44 / 100.00 / 90.63 | 100.00 / 100.00 / 87.50 | 100.00 / 100.00 / 95.31 | 100.00 / 100.00 / 98.44 | 100.00 / 100.00 / 100.00 | 100.00 / 100.00 / 100.00 | 93.75 / 100.00 / 50.00 |
| G | 100.00 / 100.00 / 93.75 | 97.66 / 99.22 / 89.84 | 100.00 / 100.00 / 87.50 | 98.44 / 100.00 / 93.75 | 98.44 / 98.44 / 98.44 | 100.00 / 100.00 / 100.00 | 87.50 / 100.00 / 96.88 | 75.00 / 96.88 / 46.88 |

Percent in seed order. Joint counts every listed check plus light together, including four questions after each restart. It excludes introduction and edit acknowledgements. Draw is the full v1.1 description and pen program, decoded afterwards. Some visits fail despite high individual scores. There is no overnight weight change, fresh-state retention or guarantee on natural text. Same circuit speaker and frozen matched C/G additions as R3Z, same priors and training. The user controls episode start, save and resume between messages. Serialized state can reveal private names and **is unencrypted**. Keep saves private.

Use [Names and Pen.cmd](Names%20and%20Pen.cmd) on the configured laptop with the R3Z files. The [CPU button check](results/R3ZS/interface.json) sent a new name, corrected it, kept a square and verified save, new and resume. Run [memory_process.py](memory_process.py) with `--jobs C1 G1 C2 G2 C3 G3 --report` for processes or just `--report` to verify all [public evidence](results/R3ZS) without weights. [Binary state code](memory_session.py).

## R3Z • Can one speaker use a name it never practised?

A taught word energises one row of 14 × 54 letter conductances at a selected address. A small learned contact decides whether and when to send a unit of charge through them. The pulse advances one site per character and projects onto the same 65 terminals that the v1.1 speaker uses. Each chosen character goes back in. There is no second text generator. The actual question, timing and corrections must work with the old speaker. C or G here means a circuit or GRU of similar size in the added parts, both coupled to the same frozen circuit speaker. There is no evidence for an advantage over a separately trained language GRU here.

| Setting | name | known | draw | invented_name | invented_draw | invented_correct |
|---|---|---|---|---|---|---|
| CY | 100.00 / 100.00 / 100.00 | 84.63 / 83.28 / 82.39 | 95.31 / 87.50 / 100.00 | 0.00 / 0.00 / 0.00 | 92.19 / 92.19 / 100.00 | 0.00 / 0.00 / 0.00 |
| CZ | 100.00 / 100.00 / 100.00 | 84.63 / 83.28 / 82.39 | 95.31 / 87.50 / 100.00 | 98.83 / 98.18 / 92.58 | 92.19 / 91.15 / 100.00 | 96.09 / 96.09 / 91.41 |
| GY | 100.00 / 100.00 / 98.70 | 83.43 / 82.99 / 82.69 | 82.81 / 87.50 / 100.00 | 0.00 / 0.00 / 0.00 | 82.29 / 92.19 / 100.00 | 0.00 / 0.00 / 0.00 |
| GZ | 100.00 / 100.00 / 98.70 | 83.43 / 82.99 / 82.69 | 82.81 / 87.50 / 100.00 | 96.09 / 96.09 / 91.15 | 82.29 / 91.15 / 100.00 | 96.09 / 96.09 / 91.41 |

Y is R3YR unchanged. Z adds the pulse. The first three columns concern previous tests, then names, drawings and acknowledgements of corrections during the five-invented-name visits. All are exact full answers, in percent, in seed order. Draw here is an exact direction and stroke program. The [full control scores](results/R3Z/per_panel.csv) include cups, missing, ordinary and reworded conversation. No extension lost over three points on these controls. The name improvement does not solve all mixed memory.

| Family | Names | Panel | pair_first | pair_follow | pair_revised | pair_all | donor | loss |
|---|---|---|---|---|---|---|---|---|
| CZ | ordinary | 547531 | 96.88 / 100 / 92.19 | 96.88 / 100 / 93.75 | 100 / 100 / 89.06 | 95.31 / 95.31 / 75 | 96.88 / 100 / 96.09 | 96.88 / 100 / 92.19 |
| CZ | ordinary | 969503 | 96.88 / 100 / 84.38 | 98.44 / 100 / 95.31 | 100 / 100 / 93.75 | 92.19 / 93.75 / 73.44 | 97.66 / 100 / 91.41 | 96.88 / 100 / 84.38 |
| CZ | long | 547531 | 96.88 / 100 / 93.75 | 96.88 / 100 / 98.44 | 100 / 98.44 / 87.5 | 85.94 / 85.94 / 71.88 | 96.88 / 100 / 96.88 | 96.88 / 100 / 93.75 |
| CZ | long | 969503 | 93.75 / 100 / 82.81 | 95.31 / 100 / 92.19 | 100 / 100 / 85.94 | 81.25 / 78.13 / 60.94 | 94.53 / 100 / 91.41 | 93.75 / 100 / 82.81 |
| CZ | lower | 547531 | 96.88 / 100 / 93.75 | 96.88 / 100 / 98.44 | 100 / 98.44 / 87.5 | 85.94 / 85.94 / 71.88 | 96.88 / 100 / 96.88 | 96.88 / 100 / 93.75 |
| CZ | lower | 969503 | 93.75 / 100 / 82.81 | 95.31 / 100 / 92.19 | 100 / 100 / 85.94 | 81.25 / 78.13 / 60.94 | 94.53 / 100 / 91.41 | 93.75 / 100 / 82.81 |
| GZ | ordinary | 547531 | 95.31 / 100 / 92.19 | 95.31 / 100 / 93.75 | 96.88 / 100 / 89.06 | 90.63 / 95.31 / 75 | 95.31 / 100 / 96.09 | 95.31 / 100 / 92.19 |
| GZ | ordinary | 969503 | 95.31 / 100 / 81.25 | 96.88 / 100 / 92.19 | 100 / 100 / 92.19 | 89.06 / 93.75 / 70.31 | 96.09 / 100 / 88.28 | 95.31 / 100 / 81.25 |
| GZ | long | 547531 | 92.19 / 95.31 / 87.5 | 92.19 / 95.31 / 92.19 | 95.31 / 98.44 / 87.5 | 76.56 / 81.25 / 68.75 | 92.19 / 95.31 / 90.63 | 92.19 / 95.31 / 87.5 |
| GZ | long | 969503 | 92.19 / 100 / 82.81 | 93.75 / 100 / 92.19 | 96.88 / 100 / 84.38 | 81.25 / 78.13 / 60.94 | 92.97 / 100 / 89.84 | 92.19 / 100 / 82.81 |
| GZ | lower | 547531 | 92.19 / 95.31 / 87.5 | 92.19 / 95.31 / 92.19 | 95.31 / 98.44 / 87.5 | 76.56 / 81.25 / 68.75 | 92.19 / 95.31 / 90.63 | 92.19 / 95.31 / 87.5 |
| GZ | lower | 969503 | 92.19 / 100 / 82.81 | 93.75 / 100 / 92.19 | 96.88 / 100 / 84.38 | 81.25 / 78.13 / 60.94 | 92.97 / 100 / 89.84 | 92.19 / 100 / 82.81 |

Both histories have to be right, including punctuation and stop. There are 64 pairs in each row per seed. First, follow-up, corrected and all are zero for Y in this table. The new word differs in one place at introduction, two names are active, a correction makes the twins converge. The individual donor check exchanges only the letter array just before asking. Loss is paired percentage points on erasure. Long and lower use the same histories with a case change. Whole-pair gates failed for seed 3 as detailed in [all outcomes](results/R3Z/paired.csv). I expected the large gain and some long failures. I missed the ordinary-length first failure in the same seed. [Intervals](results/R3Z/intervals.csv) resample pairs within a set, never seeds.

**Failure analysis.** For C3 on the second long deck 11/128 first replies, 14/128 neighbouring replies and 17/128 post-edit replies were refusals despite selecting the introduction address. Six of the first eleven then answered correctly without another fact being provided. These are [post-run counts](results/R3Z/where.csv). Address agreement alone does not prove intact content.

**What was supplied.** The previous learned input rewrite and address selector, release on admission, word extraction, eight available contexts, title case, 12 letters maximum, two end markers, one impulse budget per reply, its direction and speed, known reply opening and session reset. New fits see only complete answer targets under teacher forcing. There is no label for which character should launch the pulse. One in-memory state in deployment. All examples synthetic.

Reproduce after R3YR and the frozen v1.1. Run `spelling_train.py --device cpu C1 G1 C2 G2 C3 G3` for 1,200 × 64 updates from 30 batches of 96 two-turn histories of names 3–7 letters long. Then `spelling_test.py --seed 1 2 3` on local CUDA. The [speaker](spelling_current.py), [practice](spelling_train.py), [unseen histories](spelling_cases.py) and [test](spelling_test.py) use only local weights. Recount from the published files with `spelling_report.py` and `spelling_audit.py`. See [all free replies](results/R3Z).

## R3VIEW • Sight and Ink

[Start on Windows](Sight%20and%20Ink.cmd) · [Window](sight_lab.py) · [Raster and actions](sight.py) · [Session](link_runtime.py) · [Exam](sight_test.py) · [Button results](results/R3VIEW/controls.json) · [All six models](results/R3VIEW/per_panel.csv)

Run `Sight and Ink.cmd` or `python -I -B sight_lab.py`. Uses only the local computer and starts a fresh session with C1. Select any of C1, C2, C3, G1, G2, G3 with `--model`. Use the original private run3 tar in `~/Downloads/v1_run3_nets.tar` or set `CIRCUIT_NETS`. The corresponding T, YR, Z, R3OR and R3LINK files must also be present below the private data root. Read the R3LINK instructions for the dependencies. No user messages are written by ordinary dialogue. **Save** explicitly writes a state including the absorbed words and pixel values to `~/Documents/data/chatgpt-v1/round3/sessions/names-R3LINK` by default. A state is local and unencrypted. The payload is 405,540 bytes, 405,585 with header and checks. Resume latest discards current unsaved state and clears the visible dialogue and display.

1. Click any card. The red spot is part of the model's input. Choose **Teach a name**, edit the line if desired, then **Send**. The six supported roles are dog, cat, sister, brother, friend and teacher. The six examples use one role and one-word names up to twelve letters.
2. Choose **Shuffle**, find that same shape and click it. Send **Identify**. The grey line is the actual internal translation presented to the speaker. It can be wrong.
3. Choose **Blank**. Send **Draw** with the name you taught it. The window shows the actual movements in sequence. The white dot approaches, amber indicates contact and green shows laid marks.
4. With no card visible, send **Rename** and choose **Save**. Then send **Draw again**. Choose **New**, **Resume latest** and send **Draw again** a second time. **Old name** tests whether the retired word still works.
5. To supply your own example, choose **Sketch**, draw one open line in the dark area and release. It becomes the left card. The next message with the red spot supplies the association. Complex or closed shapes can fail.

The display is an observer. It never supplies a semantic object label, target position or previous dialogue to the model. This test invokes the unmodified R3LINK transition in one-person CPU sessions. The three fixed crops, red mark, blue start, manual exposure, motion substeps, declarations of a role, capacity, assistance and labels are all those of R3LINK. Sketch converts the human mouse path to pixels. The stored path itself does not go to the model. The terminal and the window have no control over the operating system mouse.

### Seven CPU cases per seed

| Setting | identified | first | corrected | exact | new_exact | stale | restored | declined |
|---|---|---|---|---|---|---|---|---|
| C | 7 / 7 / 7 | 7 / 7 / 7 | 7 / 7 / 7 | 7 / 7 / 7 | 7 / 7 / 7 | 7 / 7 / 7 | 7 / 7 / 7 | 7 / 7 / 0 |
| G | 7 / 7 / 7 | 7 / 7 / 7 | 7 / 7 / 7 | 7 / 7 / 7 | 7 / 7 / 7 | 7 / 7 / 7 | 7 / 7 / 7 | 7 / 0 / 7 |

Stale means the pen stayed up. Declined means the speaker also correctly said “I don't know.” G2 instead said “Okay, your sister's name is Alice.” C3 said “Okay, your favourite food is soup.” All seven attempts on each of these two seeds got that spoken check wrong. The selector did reject the word with contact 8, but the highest non-null match on the synthetic test was 0, an empty context, and the recorded internal question was corrupted. The initial windows and the synthetic replays had no access to a correct fallback. This finding is limited to one word pair and the same command family. The forecast of a G miss and exact continuation held.

Run `sight_lab.py --test` to check real C1 buttons and the mouse handlers with a supplied path and a temporary private folder. The button check must match the first recorded case exactly. `sight_test.py --jobs C1 G1 C2 G2 C3 G3 --report` exercises independent CPU sessions and records the actual command and reply streams. `sight_test.py --report` rebuilds motion and counts using only public data. The six unfamiliar shapes are followed by one hand-specified example from the registration. Restoring from a new process is a separate experiment in R3ZS.

## R3OD • How far does a helpful start have to go?

[Diagnostic](ink_cause.py) · [Outcomes](results/R3OD/per_panel.csv) · [Replays](results/R3OD/)

The examiner places the pen on the start and presses it. It also supplies the first few correct marks together with the cursor, pressure and last movement the hand would have had at that point. Every subsequent choice including the release comes from the unchanged R3OR policy. Run `ink_cause.py` with the private R3OR fits. Use `ink_cause.py --report` to verify all public action codes including the original 1,536 two-pixel cycles and both directions of each new deck.

| Supplied movements | C 1 / 2 / 3 successful, of 512 each | G 1 / 2 / 3 successful, of 512 each | What the first free movements did |
|---|---|---|---|
| 0 | 0 / 0 / 0 | 0 / 0 / 0 | Moved once, then got stuck |
| 1 | 0 / 0 / 0 | 0 / 0 / 0 | All reversed repeatedly |
| 2 | 0 / 0 / 0 | 0 / 0 / 0 | All reversed repeatedly |
| 3 | 0 / 0 / 0 | 0 / 0 / 0 | All reversed repeatedly |
| 4 | 512 / 512 / 512 | 512 / 512 / 512 | All continued straight, then finished with exact ink |

The field extends three pixels in either direction. Four supplied steps remove the other arm of the starting corner from that field. The abrupt improvement is consistent with competition at the fork. It does not isolate that cause from the simultaneous changes to the visited pixels and cursor. The same two sets of 128 rectangles were used in both directions. Both forecasts held. **The opening was provided. The unaided result remains zero.**

## R3OR • Smaller competing contacts, exact open paths, no closed paths

[Revised contact and frozen replay](ink_radial.py) · [Rebuild](ink_radial_report.py) · [Revised scores](results/R3OR/per_panel.csv) · [Old policies on the same pictures](results/R3OF/per_panel.csv) · [Uncertainty](results/R3OR/intervals.csv)

**All 768 open and all 768 sloping drawings had the exact target ink in the circuit arm. All 768 rectangles failed.** G had 765 and 768 exact respectively and the same zero rectangles. The blurred pictures repeat the open geometries. All were exact in both families. With a two-pixel upset, at least 90.62% still met the one-pixel tolerance. Only 41–45% of these pictures were exact. I was right on G open and slope and on a G miss. I was wrong about C passing all shapes and gaining 20 points on closed. Every C and G got worse on closed in both sets.

In R3O, one unit looked at a whole patch. Here pressure selects an approach circuit from the coarse starting offset and marker strength, or an ink circuit that scores each of 48 offsets with the very same weights. An offset sees its own grey level, past ink, signed difference, Euclidean distance, squared distance, Manhattan distance and alignment with the last movement. Summed positive currents compete with a learned release. Direction signs and the pressure switch are wired. There is no rule to walk the perimeter. A common error at one offset therefore repeats at every similar location. We also varied brightness and added low intensity background during practice. The effects of symmetry, pressure and noise have not been isolated. Same priors, labels and budgets as R3O. Both new policies have exactly 2,495 trainable values. This is a separate moving hand, with no speech circuit.

### Both new sets, percentages

| Model | Condition | Set | start | finished | coverage1 | stray1 | success1 | success3 | exact |
|---|---|---|---|---|---|---|---|---|---|
| C | open | 806153 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 0 / 0 / 0 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 |
| C | open | 915383 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 0 / 0 / 0 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 |
| C | closed | 806153 | 100 / 100 / 100 | 0 / 0 / 0 | 11.32 / 11.32 / 11.32 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| C | closed | 915383 | 100 / 100 / 100 | 0 / 0 / 0 | 11.13 / 11.13 / 11.13 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| C | slope | 806153 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 0 / 0 / 0 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 |
| C | slope | 915383 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 0 / 0 / 0 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 |
| C | style | 806153 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 0 / 0 / 0 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 |
| C | style | 915383 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 0 / 0 / 0 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 |
| C | slip | 806153 | 100 / 100 / 100 | 95.31 / 95.31 / 95.31 | 98.25 / 98.25 / 98.1 | 0.46 / 0.46 / 0.58 | 95.31 / 95.31 / 95.31 | 95.31 / 95.31 / 95.31 | 43.75 / 43.75 / 43.75 |
| C | slip | 915383 | 100 / 100 / 100 | 91.41 / 91.41 / 91.41 | 96.39 / 96.39 / 96.39 | 0.61 / 0.61 / 0.61 | 91.41 / 91.41 / 91.41 | 91.41 / 91.41 / 91.41 | 43.75 / 43.75 / 43.75 |
| G | open | 806153 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 0.07 / 0 / 0 | 100 / 100 / 100 | 100 / 100 / 100 | 97.66 / 100 / 100 |
| G | open | 915383 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 0 / 0 / 0 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 |
| G | closed | 806153 | 100 / 100 / 100 | 0 / 0 / 0 | 11.32 / 11.32 / 11.32 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| G | closed | 915383 | 100 / 100 / 100 | 0 / 0 / 0 | 11.13 / 11.13 / 11.13 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| G | slope | 806153 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 0 / 0 / 0 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 |
| G | slope | 915383 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 0 / 0 / 0 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 |
| G | style | 806153 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 0 / 0 / 0 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 |
| G | style | 915383 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 0 / 0 / 0 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 |
| G | slip | 806153 | 100 / 100 / 100 | 95.31 / 95.31 / 95.31 | 98.1 / 98.09 / 98.1 | 0.65 / 0.58 / 0.58 | 95.31 / 95.31 / 95.31 | 95.31 / 95.31 / 95.31 | 42.97 / 41.41 / 43.75 |
| G | slip | 915383 | 100 / 100 / 100 | 91.41 / 90.63 / 91.41 | 96.39 / 96.02 / 96.39 | 0.61 / 0.64 / 0.61 | 91.41 / 90.63 / 91.41 | 91.41 / 90.63 / 91.41 | 43.75 / 42.19 / 43.75 |

### Interventions

| Model | Condition | Set | success1 | donor | loss | untouched |
|---|---|---|---|---|---|---|
| C | exchange | 806153 | 0 / 0 / 0 | 100 / 100 / 100 | 100 / 100 / 100 | — |
| C | exchange | 915383 | 0 / 0 / 0 | 100 / 100 / 100 | 100 / 100 / 100 | — |
| C | forget | 806153 | 0 / 0 / 0 | — | 100 / 100 / 100 | — |
| C | forget | 915383 | 0 / 0 / 0 | — | 100 / 100 / 100 | — |
| C | blank | 806153 | — | — | — | 100 / 100 / 100 |
| C | blank | 915383 | — | — | — | 100 / 100 / 100 |
| G | exchange | 806153 | 0 / 0 / 0 | 100 / 100 / 100 | 100 / 100 / 100 | — |
| G | exchange | 915383 | 0 / 0 / 0 | 100 / 100 / 100 | 100 / 100 / 100 | — |
| G | forget | 806153 | 0 / 0 / 0 | — | 100 / 100 / 100 | — |
| G | forget | 915383 | 0 / 0 / 0 | — | 100 / 100 / 100 | — |
| G | blank | 806153 | — | — | — | 100 / 100 / 100 |
| G | blank | 915383 | — | — | — | 100 / 100 / 100 |

### Original R3O on the same new tasks

| Model | Condition | Set | start | finished | coverage1 | stray1 | success1 | success3 | exact |
|---|---|---|---|---|---|---|---|---|---|
| C | open | 806153 | 85.94 / 92.97 / 90.63 | 97.66 / 99.22 / 98.44 | 90.58 / 96.17 / 94.22 | 0 / 0 / 0.02 | 85.16 / 92.97 / 89.84 | 85.16 / 92.97 / 89.84 | 85.94 / 92.97 / 89.06 |
| C | open | 915383 | 88.28 / 91.41 / 90.63 | 94.53 / 99.22 / 95.31 | 92.65 / 94.83 / 93.66 | 0 / 0 / 0 | 88.28 / 91.41 / 90.63 | 88.28 / 91.41 / 90.63 | 89.06 / 92.19 / 90.63 |
| C | closed | 806153 | 66.41 / 77.34 / 92.19 | 34.38 / 27.34 / 65.63 | 83.59 / 100 / 100 | 0 / 0 / 0 | 24.22 / 23.44 / 64.84 | 24.22 / 23.44 / 64.84 | 0 / 27.34 / 39.06 |
| C | closed | 915383 | 58.59 / 80.47 / 92.19 | 26.56 / 24.22 / 70.31 | 79.69 / 100 / 100 | 0 / 0 / 0 | 16.41 / 19.53 / 69.53 | 16.41 / 19.53 / 69.53 | 0.78 / 24.22 / 47.66 |
| C | slope | 806153 | 70.31 / 81.25 / 66.41 | 85.16 / 89.84 / 96.09 | 75.98 / 85.88 / 84.58 | 0.54 / 1.74 / 1.47 | 62.5 / 73.44 / 61.72 | 62.5 / 73.44 / 62.5 | 27.34 / 39.84 / 19.53 |
| C | slope | 915383 | 62.5 / 86.72 / 67.19 | 84.38 / 93.75 / 96.88 | 74.69 / 88.8 / 81.39 | 0.54 / 1.09 / 1.86 | 55.47 / 75.78 / 59.38 | 55.47 / 75.78 / 59.38 | 21.88 / 40.63 / 16.41 |
| C | style | 806153 | 92.19 / 95.31 / 92.97 | 99.22 / 98.44 / 99.22 | 95.39 / 96.36 / 95.77 | 4.12 / 2.18 / 5 | 79.69 / 87.5 / 70.31 | 89.84 / 92.97 / 88.28 | 34.38 / 53.13 / 23.44 |
| C | style | 915383 | 94.53 / 96.09 / 96.09 | 98.44 / 98.44 / 99.22 | 95.88 / 97.95 / 95.11 | 2.68 / 2.34 / 4.03 | 85.94 / 87.5 / 73.44 | 92.19 / 92.97 / 86.72 | 47.66 / 55.47 / 25 |
| C | slip | 806153 | 85.94 / 92.97 / 90.63 | 97.66 / 99.22 / 97.66 | 89.84 / 95.45 / 92.43 | 0.56 / 0.47 / 0.7 | 83.59 / 90.63 / 85.94 | 83.59 / 90.63 / 85.94 | 37.5 / 44.53 / 40.63 |
| C | slip | 915383 | 88.28 / 91.41 / 90.63 | 92.97 / 98.44 / 94.53 | 91.55 / 93.39 / 92.56 | 0.53 / 0.57 / 0.56 | 85.94 / 89.06 / 88.28 | 85.94 / 89.06 / 88.28 | 41.41 / 41.41 / 42.19 |
| G | open | 806153 | 96.88 / 88.28 / 97.66 | 100 / 99.22 / 100 | 97.85 / 91.7 / 98.92 | 0 / 0 / 0 | 96.88 / 88.28 / 97.66 | 96.88 / 88.28 / 97.66 | 96.88 / 81.25 / 96.88 |
| G | open | 915383 | 98.44 / 92.97 / 97.66 | 99.22 / 99.22 / 100 | 98.81 / 96.87 / 98.02 | 0 / 0 / 0 | 98.44 / 92.97 / 97.66 | 98.44 / 92.97 / 97.66 | 98.44 / 83.59 / 97.66 |
| G | closed | 806153 | 78.13 / 85.16 / 90.63 | 85.94 / 100 / 97.66 | 85.94 / 100 / 100 | 0 / 0 / 1.51 | 78.13 / 85.16 / 84.38 | 78.13 / 85.16 / 88.28 | 5.47 / 63.28 / 0 |
| G | closed | 915383 | 69.53 / 83.59 / 86.72 | 80.47 / 100 / 98.44 | 80.47 / 100 / 100 | 0 / 0 / 2.45 | 69.53 / 83.59 / 76.56 | 69.53 / 83.59 / 85.16 | 4.69 / 71.09 / 0 |
| G | slope | 806153 | 82.81 / 83.59 / 100 | 84.38 / 92.19 / 100 | 83.29 / 83.99 / 97.83 | 1.64 / 0.61 / 0.61 | 71.88 / 77.34 / 92.97 | 71.88 / 77.34 / 92.97 | 48.44 / 39.84 / 48.44 |
| G | slope | 915383 | 77.34 / 79.69 / 97.66 | 86.72 / 92.97 / 99.22 | 82.64 / 81.92 / 96.69 | 1.28 / 0.58 / 0.3 | 67.19 / 70.31 / 93.75 | 67.19 / 71.09 / 93.75 | 40.63 / 35.94 / 53.13 |
| G | style | 806153 | 96.88 / 95.31 / 99.22 | 87.5 / 100 / 95.31 | 97.35 / 98.19 / 99.04 | 9.9 / 3.99 / 12.5 | 66.41 / 83.59 / 51.56 | 70.31 / 89.06 / 67.19 | 43.75 / 35.16 / 21.88 |
| G | style | 915383 | 100 / 97.66 / 100 | 92.19 / 99.22 / 94.53 | 99.57 / 98.66 / 100 | 7.43 / 2.86 / 10.67 | 76.56 / 88.28 / 61.72 | 81.25 / 93.75 / 72.66 | 59.38 / 41.41 / 30.47 |
| G | slip | 806153 | 96.88 / 88.28 / 97.66 | 100 / 99.22 / 100 | 97.47 / 90.29 / 98.18 | 0.48 / 0.46 / 0.6 | 96.09 / 84.38 / 96.09 | 96.09 / 85.16 / 96.09 | 45.31 / 35.94 / 43.75 |
| G | slip | 915383 | 98.44 / 92.97 / 97.66 | 99.22 / 100 / 100 | 96.83 / 97.01 / 96.46 | 0.64 / 0.49 / 0.67 | 93.75 / 92.97 / 94.53 | 93.75 / 92.97 / 94.53 | 46.09 / 38.28 / 43.75 |

Each rectangle started correctly and none finished. In all 1,536 closed films across both families there is one movement after touch and then a two-step reversal for the rest of the timeout. This is a post-hoc read of the action codes. For instance the first closed film of C1 starts with 55554448 then 0 then 51 repeating. Only 11.32% and 11.13% mean coverage within one pixel. It is important to report this even though the stray rate is zero. The 150-tick cut-off comes from the examiner and does not count as a learned release.

Use `ink_radial.py --ref --jobs CPE1 GPE2 CPE3` and the other group `GPE1 CPE2 GPE3` with the private R3O weights. Repeat without `--ref` to train and test R3OR on CUDA. `ink_radial_report.py` checks all eight conditions and both salts in each stored film without network access or weights. R3OF holds reruns of the earlier model with the original fit records. R3OR holds the only revision and the corresponding new fit records. Weights are under R3OR outside Git.

## R3O • Follow a remembered raster on a blank screen

[World](ink_world.py) · [Current and hand](ink_hand.py) · [Practice](ink_fit.py) · [Trials](ink_test.py) · [Independent scoring](ink_report.py) · [Results](results/R3O/per_panel.csv) · [Intervals](results/R3O/intervals.csv) · [Action recordings](results/R3O/)

This separate component stores a 48 × 48 example in two voltage planes at presentation. The first is the target ink and the second a single blue guide at the start. Remove the entire example. A third plane accumulates the learner's own wet marks. A supplied moving 7 × 7 field reads local goal, visited marks and signed error. Last movement, pressure, a coarse offset to the centroid of blue charge and the mass of that charge complete the 155 inputs. One learned policy chooses each movement, touch and release. The motor alphabet has eight one-pixel directions, touch and stop. The cursor begins at an independent location. No target trajectory, shape, position label or decision time in the input. The sensory copy at exposure, external go, marking on contact, address relative to the cursor, one stroke, 150-tick timeout and the marker are explicit priors. The simulator has the canvas and cursor. There is no external plan. No names, language model, real desktop or code that searches for the next target pixel.

Training has 4,096 open walks, one to three segments, compass axes and diagonals only. Supervise next actions at correct and displaced states. The policy never practised four to seven segments, a completed rectangle or the intermediate slopes. The two-layer circuit has 72,258 parameters and the matching GRU 72,278. R3G units are evaluated afresh at a tick, with memory through the planes and actuator. Both get identical practice and sampled indices. Last update only. The high practice accuracy hid poor reliability on some sequences. Both missed my open forecast and met the expected mark interference. Both missed a closed or slope bar.

### Motor outcomes

Each set uses 128 episodes per condition, including 64 same-origin open pairs. Start requires contact within one pixel of the blue marker. Finish requires a touch and a subsequent finish command. Success requires both and at least 90% coverage with at most 10% stray ink. One and three denote Euclidean tolerance in pixels. Coverage and stray are means over episodes. Exact compares binary rasters independent of start and finish, so an exact picture can still miss a control mark. Style adds blur, a lower contrast and noise. Slip shifts the cursor two pixels without laying ink halfway through the reference contact count. The model only observes the new cursor. Each condition has its own score. All figures are percentages.

| Model | Condition | Set | start | finished | coverage1 | stray1 | success1 | success3 | exact |
|---|---|---|---|---|---|---|---|---|---|
| C | open | 427351 | 87.5 / 92.19 / 92.19 | 96.09 / 99.22 / 97.66 | 92.84 / 95.58 / 95.4 | 0 / 0 / 0 | 87.5 / 92.19 / 91.41 | 87.5 / 92.19 / 91.41 | 88.28 / 92.19 / 92.19 |
| C | open | 187987 | 90.63 / 89.84 / 92.97 | 97.66 / 99.22 / 98.44 | 93.3 / 92.71 / 95.6 | 0 / 0 / 0 | 89.84 / 89.84 / 92.19 | 89.84 / 89.84 / 92.19 | 90.63 / 89.84 / 92.19 |
| C | closed | 427351 | 64.06 / 81.25 / 92.19 | 26.56 / 21.88 / 68.75 | 80.47 / 100 / 100 | 0 / 0 / 0 | 20.31 / 20.31 / 67.19 | 20.31 / 20.31 / 67.19 | 0.78 / 21.88 / 46.09 |
| C | closed | 187987 | 63.28 / 78.13 / 92.19 | 29.69 / 25 / 68.75 | 82.03 / 100 / 100 | 0 / 0 / 0 | 20.31 / 20.31 / 67.19 | 20.31 / 20.31 / 67.19 | 0 / 25 / 46.09 |
| C | slope | 427351 | 68.75 / 81.25 / 67.19 | 82.81 / 92.97 / 96.09 | 73.39 / 85.62 / 80.6 | 0.42 / 1.16 / 1.28 | 66.41 / 76.56 / 61.72 | 66.41 / 76.56 / 62.5 | 22.66 / 39.84 / 23.44 |
| C | slope | 187987 | 66.41 / 79.69 / 75 | 81.25 / 89.84 / 96.88 | 72.06 / 84.66 / 88.66 | 0.26 / 1.57 / 1.34 | 60.94 / 72.66 / 70.31 | 60.94 / 72.66 / 70.31 | 28.91 / 43.75 / 34.38 |
| C | style | 427351 | 96.09 / 92.19 / 93.75 | 99.22 / 99.22 / 100 | 96.74 / 95.07 / 93.2 | 2.72 / 1.99 / 5.84 | 89.06 / 86.72 / 71.09 | 93.75 / 89.84 / 84.38 | 45.31 / 56.25 / 21.88 |
| C | style | 187987 | 95.31 / 95.31 / 95.31 | 99.22 / 98.44 / 100 | 95.87 / 97.71 / 94.77 | 2.99 / 3.24 / 4.8 | 88.28 / 84.38 / 75.78 | 91.41 / 88.28 / 83.59 | 49.22 / 54.69 / 25 |
| C | slip | 427351 | 87.5 / 92.19 / 92.19 | 94.53 / 98.44 / 95.31 | 91.32 / 93.38 / 93.53 | 0.63 / 0.59 / 0.69 | 84.38 / 87.5 / 87.5 | 84.38 / 87.5 / 87.5 | 40.63 / 41.41 / 39.06 |
| C | slip | 187987 | 90.63 / 89.84 / 92.97 | 97.66 / 98.44 / 97.66 | 92.16 / 91.6 / 94.37 | 0.36 / 0.38 / 0.64 | 87.5 / 87.5 / 89.06 | 87.5 / 87.5 / 89.06 | 41.41 / 39.84 / 40.63 |
| G | open | 427351 | 96.88 / 92.97 / 99.22 | 100 / 99.22 / 100 | 97.53 / 96.15 / 99.31 | 0 / 0 / 0 | 96.88 / 92.97 / 99.22 | 96.88 / 92.97 / 99.22 | 96.88 / 84.38 / 98.44 |
| G | open | 187987 | 96.88 / 89.84 / 100 | 100 / 100 / 99.22 | 98.03 / 94.01 / 99.38 | 0.02 / 0.03 / 0 | 96.88 / 89.84 / 99.22 | 96.88 / 89.84 / 99.22 | 96.88 / 79.69 / 99.22 |
| G | closed | 427351 | 74.22 / 84.38 / 89.84 | 79.69 / 100 / 96.88 | 79.69 / 100 / 100 | 0 / 0 / 1.38 | 74.22 / 84.38 / 83.59 | 74.22 / 84.38 / 85.94 | 1.56 / 64.06 / 0 |
| G | closed | 187987 | 72.66 / 83.59 / 90.63 | 81.25 / 100 / 96.09 | 81.25 / 100 / 100 | 0 / 0 / 1.77 | 72.66 / 83.59 / 82.81 | 72.66 / 83.59 / 86.72 | 4.69 / 65.63 / 0 |
| G | slope | 427351 | 87.5 / 87.5 / 100 | 89.06 / 95.31 / 100 | 84.74 / 83.57 / 98.11 | 0.88 / 0.58 / 0.44 | 78.91 / 75.78 / 92.19 | 78.91 / 75.78 / 92.19 | 50 / 38.28 / 54.69 |
| G | slope | 187987 | 87.5 / 82.03 / 99.22 | 86.72 / 91.41 / 100 | 85.98 / 80.77 / 97.92 | 1.43 / 0.39 / 0.65 | 75.78 / 73.44 / 92.97 | 75.78 / 73.44 / 92.97 | 48.44 / 36.72 / 53.91 |
| G | style | 427351 | 98.44 / 96.88 / 100 | 86.72 / 100 / 95.31 | 98.21 / 99.26 / 99.51 | 9.88 / 2.17 / 10.69 | 68.75 / 92.97 / 58.59 | 71.88 / 96.88 / 70.31 | 50.78 / 35.94 / 27.34 |
| G | style | 187987 | 96.88 / 93.75 / 100 | 88.28 / 100 / 95.31 | 97.81 / 96.42 / 99.77 | 7.49 / 2.2 / 12.5 | 75.78 / 87.5 / 50 | 77.34 / 92.97 / 68.75 | 48.44 / 34.38 / 21.09 |
| G | slip | 427351 | 96.88 / 92.97 / 99.22 | 100 / 99.22 / 100 | 96.78 / 95.77 / 98.55 | 0.55 / 0.54 / 0.55 | 95.31 / 92.19 / 97.66 | 95.31 / 92.19 / 97.66 | 42.19 / 41.41 / 45.31 |
| G | slip | 187987 | 96.88 / 89.84 / 100 | 100 / 100 / 99.22 | 96.65 / 92.22 / 98.1 | 0.56 / 0.4 / 0.59 | 93.75 / 85.94 / 96.09 | 93.75 / 85.94 / 96.09 | 42.97 / 36.72 / 43.75 |

### Does the model use both planes?

Donor measures success against the other picture. Loss is change against the original, in percentage points. Forget withholds just the feedback plane each tick. The examiner still keeps the actual marks. Blank removes the entire demonstration. Reconstruct the paired bootstrap using 2,500 draws, grouping common starts.

| Model | Condition | Set | success1 | donor | loss | untouched |
|---|---|---|---|---|---|---|
| C | exchange | 427351 | 0 / 0 / 0 | 87.5 / 92.19 / 91.41 | 87.5 / 92.19 / 91.41 | — |
| C | exchange | 187987 | 0 / 0 / 0 | 89.84 / 89.84 / 92.19 | 89.84 / 89.84 / 92.19 | — |
| C | forget | 427351 | 0 / 0 / 0 | — | 87.5 / 92.19 / 91.41 | — |
| C | forget | 187987 | 0 / 0 / 0 | — | 89.84 / 89.84 / 92.19 | — |
| C | blank | 427351 | — | — | — | 100 / 100 / 100 |
| C | blank | 187987 | — | — | — | 100 / 100 / 100 |
| G | exchange | 427351 | 0 / 0 / 0 | 96.88 / 92.97 / 99.22 | 96.88 / 92.97 / 99.22 | — |
| G | exchange | 187987 | 0 / 0 / 0 | 96.88 / 89.84 / 99.22 | 96.88 / 89.84 / 99.22 | — |
| G | forget | 427351 | 0 / 0 / 0 | — | 96.88 / 92.97 / 99.22 | — |
| G | forget | 187987 | 0 / 0 / 0 | — | 96.88 / 89.84 / 99.22 | — |
| G | blank | 427351 | — | — | — | 100 / 100 / 100 |
| G | blank | 187987 | — | — | — | 100 / 100 / 100 |

Use `ink_fit.py --jobs CPE1 GPE2 CPE3` and `ink_fit.py --jobs GPE1 CPE2 GPE3`, then `ink_test.py --jobs` with those same tags. Both use CUDA. The PE suffix is just a common filename convention. Train for 3,000 AdamW updates of 512 practice frames at .003, decay .0001, clip 2. Save the six weights under private R3O. `ink_smoke.py` checks perfect teacher films on practice. `ink_report.py` reconstructs every mark, gate and intervention from public decimal action strings without weights. Filenames and the two salts fully determine the reference.

## R3YR • A follow-up after changing the answer

[Revised lesson](topic_revision.py) · [Local release](topic_release.py) · [Exam](topic_revision_test.py) · [Paired outcomes](results/R3YR/paired.csv) · [Retention](results/R3YR/per_panel.csv) · [Uncertainty](results/R3YR/intervals.csv) · [Errors](results/R3YR/errors.csv) · [Transcripts](results/R3YR/)

The speaker was forgetting changes even when it had said the right acknowledgement. The new input layer briefly releases just the selected group of 6,144 mutable connections to midpoint when it allows an assertion, chooses a word and emits a copy signal. This is a fixed coupling between three learned decisions. A question should leave all groups intact. Practice now includes mixed background examples, brief statements and short follow-ups. That changed two things together. R3YD is the separate privileged test of clearing.

The original speaker takes the internally rendered prompt and generates its own response letter by letter. It never receives the correct response, examiner topic or an outside transcript. All R3Y assumptions still apply. Equivalent prompts, permission and the copied position are supervised, there are 248 practice word types and up to one copied word of at most 12 letters with a capitalization convention. The input has 24 persistent signed voltages. Only the first 16 alphabetic runs are consumed by the word sensors. Each compared model uses the same frozen v1.1 run and the appropriate R3FR word selector. CY and GY add 122,244 and 122,163 trained parameters respectively. CT and GT have no such stage. G compares the added units on the very same circuit speaker. This is a test of the additions, not an independent full GRU language model.

Every CY passed on **both sets, both letter cases and retention**. GY missed paired follow-ups on its third seed. The predictions held. All six failed to repeat names from outside the original speaker's vocabulary in these paired checks.

### Pairs with the same two facts and different conversational focus

Percent correct in seed order 1 / 2 / 3. First and revised require two completely correct answers from the corresponding histories, both requires all four. Donor counts individual answers following an exchange of the 24 topic values alone. Loss is in paired points. The two capitalization tests repeat the same stories. Each panel has 64 pairs. The held vocabulary was excluded from the added practice, but v1.1 had already learned those spellings. The invented names are separate.

| Family | Names | Panel | first | revised | both | donor | loss |
|---|---|---|---|---|---|---|---|
| CT | title | 302999 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | — | — |
| CT | title | 104729 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | — | — |
| CT | lower | 302999 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | — | — |
| CT | lower | 104729 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | — | — |
| CT | invented | 302999 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | — | — |
| CT | invented | 104729 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | — | — |
| CY | title | 302999 | 98.44 / 87.5 / 87.5 | 96.88 / 87.5 / 87.5 | 95.31 / 75 / 75 | 99.22 / 87.5 / 87.5 | 98.44 / 87.5 / 87.5 |
| CY | title | 104729 | 96.88 / 85.94 / 85.94 | 100 / 93.75 / 93.75 | 96.88 / 79.69 / 79.69 | 98.44 / 85.94 / 85.94 | 96.88 / 85.94 / 85.94 |
| CY | lower | 302999 | 98.44 / 87.5 / 87.5 | 96.88 / 87.5 / 87.5 | 95.31 / 75 / 75 | 99.22 / 87.5 / 87.5 | 98.44 / 87.5 / 87.5 |
| CY | lower | 104729 | 96.88 / 85.94 / 85.94 | 100 / 93.75 / 93.75 | 96.88 / 79.69 / 79.69 | 98.44 / 85.94 / 85.94 | 96.88 / 85.94 / 85.94 |
| CY | invented | 302999 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| CY | invented | 104729 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| GT | title | 302999 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | — | — |
| GT | title | 104729 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | — | — |
| GT | lower | 302999 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | — | — |
| GT | lower | 104729 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | — | — |
| GT | invented | 302999 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | — | — |
| GT | invented | 104729 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | — | — |
| GY | title | 302999 | 100 / 87.5 / 82.81 | 100 / 87.5 / 75 | 100 / 75 / 60.94 | 100 / 87.5 / 83.59 | 100 / 87.5 / 82.81 |
| GY | title | 104729 | 100 / 85.94 / 75 | 100 / 93.75 / 82.81 | 100 / 79.69 / 62.5 | 100 / 85.94 / 75.78 | 100 / 85.94 / 75 |
| GY | lower | 302999 | 100 / 87.5 / 82.81 | 100 / 87.5 / 75 | 100 / 75 / 60.94 | 100 / 87.5 / 83.59 | 100 / 87.5 / 82.81 |
| GY | lower | 104729 | 100 / 85.94 / 75 | 100 / 93.75 / 82.81 | 100 / 79.69 / 62.5 | 100 / 85.94 / 75.78 | 100 / 85.94 / 75 |
| GY | invented | 302999 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| GY | invented | 104729 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |

### Six-line questions

The first group uses earlier wording families, other uses a new set and low repeats the new set with lowercase values. A correct acknowledgement is scored separately from later recall.

| Setting | first | edit | recall | missing | other_first | other_edit | other_recall | other_missing | low_first | low_edit | low_recall | low_missing |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| CT | 10.94 / 4.69 / 17.19 | 43.75 / 18.75 / 73.44 | 7.81 / 9.38 / 28.13 | 84.38 / 84.38 / 84.38 | 1.56 / 0.00 / 7.81 | 32.81 / 15.63 / 50.00 | 1.56 / 7.81 / 14.06 | 73.44 / 73.44 / 73.44 | 0.00 / 0.00 / 1.56 | 1.56 / 6.25 / 7.81 | 0.00 / 3.13 / 4.69 | 73.44 / 73.44 / 73.44 |
| CY | 100.00 / 100.00 / 100.00 | 100.00 / 100.00 / 100.00 | 100.00 / 100.00 / 100.00 | 100.00 / 100.00 / 100.00 | 95.31 / 96.88 / 87.50 | 87.50 / 87.50 / 87.50 | 87.50 / 87.50 / 87.50 | 100.00 / 100.00 / 100.00 | 93.75 / 96.88 / 87.50 | 87.50 / 87.50 / 87.50 | 87.50 / 87.50 / 87.50 | 100.00 / 100.00 / 100.00 |
| GT | 10.94 / 4.69 / 17.19 | 43.75 / 18.75 / 73.44 | 7.81 / 9.38 / 28.13 | 84.38 / 84.38 / 84.38 | 1.56 / 0.00 / 7.81 | 32.81 / 15.63 / 51.56 | 1.56 / 7.81 / 15.63 | 73.44 / 73.44 / 73.44 | 0.00 / 0.00 / 1.56 | 1.56 / 6.25 / 7.81 | 0.00 / 3.13 / 4.69 | 73.44 / 73.44 / 73.44 |
| GY | 100.00 / 100.00 / 98.44 | 100.00 / 100.00 / 100.00 | 100.00 / 100.00 / 100.00 | 100.00 / 100.00 / 100.00 | 100.00 / 100.00 / 100.00 | 87.50 / 87.50 / 87.50 | 87.50 / 87.50 / 87.50 | 100.00 / 100.00 / 100.00 | 100.00 / 100.00 / 100.00 | 87.50 / 87.50 / 87.50 | 87.50 / 87.50 / 87.50 | 100.00 / 100.00 / 100.00 |

### What stayed intact

| Setting | name | known | draw | cup | ordinary | reworded | memory | named | blank |
|---|---|---|---|---|---|---|---|---|---|
| CT | 100.00 / 100.00 / 100.00 | 86.06 / 81.56 / 81.41 | 95.31 / 89.58 / 100.00 | 94.53 / 99.22 / 99.22 | 100.00 / 100.00 / 100.00 | 26.56 / 1.56 / 26.56 | 93.20 / 87.38 / 100.00 | 100.00 / 100.00 / 100.00 | 100.00 / 100.00 / 100.00 |
| CY | 100.00 / 100.00 / 100.00 | 86.06 / 81.56 / 81.41 | 95.31 / 90.63 / 100.00 | 94.53 / 100.00 / 99.22 | 100.00 / 100.00 / 100.00 | 100.00 / 100.00 / 100.00 | 93.20 / 87.38 / 100.00 | 100.00 / 100.00 / 100.00 | 100.00 / 100.00 / 100.00 |
| GT | 100.00 / 100.00 / 99.48 | 83.51 / 81.56 / 81.56 | 82.81 / 89.58 / 100.00 | 95.31 / 99.22 / 99.22 | 100.00 / 100.00 / 93.75 | 26.56 / 1.56 / 24.22 | 82.52 / 87.38 / 100.00 | 100.00 / 100.00 / 100.00 | 100.00 / 100.00 / 100.00 |
| GY | 100.00 / 100.00 / 99.48 | 83.51 / 81.56 / 81.56 | 82.81 / 90.63 / 100.00 | 95.31 / 100.00 / 99.22 | 100.00 / 100.00 / 92.97 | 100.00 / 100.00 / 92.97 | 82.52 / 87.38 / 100.00 | 100.00 / 100.00 / 100.00 | 100.00 / 100.00 / 100.00 |

In the post-hoc [error recount](topic_errors.py), **every** CY wrong individual paired follow-up with familiar spellings belongs to just two forms. “Tell me what I called them.” accounts for 128 and “I'd like to know what I called them.” accounts for 114, counting both capitalization trials, both sets and both checks. Some errors introduce the word “Them” as the new name. Others corrupt the input spelling of a role. A separate six-line set loses all eight requests of the form “Can you change my cat's name to Dora?” on each seed in each family. The input turns these into queries and the old answer can survive. A good average can miss a whole family of edits.

Run `topic_revision.py C1 G1 C2 G2 C3 G3` on CPU, `topic_revision_test.py --check`, then `topic_revision_test.py --seed 1 2 3` on CUDA, `topic_revision_test.py --report` and `topic_errors.py`. Each fit uses the final weights after 2,600 AdamW steps at .003, decay .0001, clip 2, with 32 four-message histories per update. Teacher and selection fingerprints, the complete free continuations and 2,000 resamples within matched pairs are kept with the results. The seeds are separate fits. Use the same private archive, R3FR T files and mixed generator as R3Y. Weights live in the private R3YR directory.

## R3YD • Acknowledgement can hide a stale fact

The examiner gives the same v1.1 T circuit and GRU control a new name for an existing role. One version gets a familiar correction cue, one gets a bank release, one gets the cue even for first presentations. Plain just repeats the sentence form with a new name. All conditions use known question forms. The examiner identifies which events are assertions for Local and which are changes for Marked. These are privileged tests, with no new training. [Code](topic_diagnostic.py) · [Recount](results/R3YD/per_panel.csv) · [Exact replies and routing](results/R3YD/).

| Control | World set | First | Edit | Both checks after edit | Neighbour | Absent | Said then stale | All eight |
|---|---|---|---|---|---|---|---|---|
| C Plain | 148429 | 64 / 64 / 64 | 64 / 64 / 64 | 48 / 64 / 41 | 64 / 64 / 64 | 64 / 64 / 64 | 16 / 0 / 22 | 48 / 64 / 41 |
| C Plain | 832171 | 64 / 64 / 64 | 64 / 64 / 64 | 30 / 64 / 44 | 64 / 64 / 64 | 64 / 64 / 64 | 34 / 0 / 20 | 30 / 64 / 44 |
| C Marked | 148429 | 64 / 64 / 64 | 64 / 64 / 64 | 64 / 64 / 64 | 64 / 64 / 64 | 64 / 64 / 64 | 0 / 0 / 0 | 64 / 64 / 64 |
| C Marked | 832171 | 64 / 64 / 64 | 64 / 64 / 64 | 64 / 64 / 64 | 64 / 64 / 64 | 64 / 64 / 64 | 0 / 0 / 0 | 64 / 64 / 64 |
| C Always | 148429 | 64 / 64 / 63 | 64 / 64 / 64 | 64 / 64 / 64 | 64 / 64 / 61 | 64 / 64 / 64 | 0 / 0 / 0 | 64 / 64 / 60 |
| C Always | 832171 | 64 / 64 / 61 | 64 / 64 / 64 | 64 / 64 / 64 | 64 / 64 / 62 | 64 / 64 / 64 | 0 / 0 / 0 | 64 / 64 / 59 |
| C Local | 148429 | 64 / 64 / 64 | 64 / 64 / 64 | 64 / 64 / 64 | 64 / 64 / 64 | 64 / 64 / 64 | 0 / 0 / 0 | 64 / 64 / 64 |
| C Local | 832171 | 64 / 64 / 64 | 64 / 64 / 64 | 64 / 64 / 64 | 64 / 64 / 64 | 64 / 64 / 64 | 0 / 0 / 0 | 64 / 64 / 64 |
| G Plain | 148429 | 64 / 64 / 64 | 64 / 64 / 64 | 48 / 64 / 38 | 64 / 64 / 61 | 64 / 64 / 64 | 16 / 0 / 25 | 48 / 64 / 37 |
| G Plain | 832171 | 64 / 64 / 62 | 64 / 64 / 64 | 30 / 64 / 44 | 64 / 64 / 62 | 64 / 64 / 64 | 34 / 0 / 20 | 30 / 64 / 42 |
| G Marked | 148429 | 64 / 64 / 64 | 64 / 64 / 64 | 64 / 64 / 61 | 64 / 64 / 60 | 64 / 64 / 64 | 0 / 0 / 3 | 64 / 64 / 60 |
| G Marked | 832171 | 64 / 64 / 62 | 64 / 64 / 64 | 64 / 64 / 64 | 64 / 64 / 62 | 64 / 64 / 64 | 0 / 0 / 0 | 64 / 64 / 62 |
| G Always | 148429 | 64 / 64 / 63 | 64 / 64 / 64 | 64 / 64 / 61 | 64 / 64 / 59 | 64 / 64 / 64 | 0 / 0 / 3 | 64 / 64 / 58 |
| G Always | 832171 | 64 / 64 / 60 | 64 / 64 / 64 | 64 / 64 / 64 | 64 / 64 / 60 | 64 / 64 / 64 | 0 / 0 / 0 | 64 / 64 / 57 |
| G Local | 148429 | 64 / 64 / 64 | 64 / 64 / 64 | 64 / 64 / 61 | 64 / 64 / 60 | 64 / 64 / 64 | 0 / 0 / 3 | 64 / 64 / 60 |
| G Local | 832171 | 64 / 64 / 63 | 64 / 64 / 64 | 64 / 64 / 64 | 64 / 64 / 62 | 64 / 64 / 64 | 0 / 0 / 0 | 64 / 64 / 62 |

Counts out of 64 in each set, by seed. The two revised checks are immediate and after questions about a neighbour and an unmentioned role. Said then stale requires the entire edit acknowledgement to be correct and at least one later reply to be exactly the old answer. It is stricter than merely being wrong. Local resets only the selected set of 6,144 links immediately before a statement. Marked adds *Actually,* to the correction. Always adds it to all three statements. In C, Local and Marked were both perfect. G3 still missed a few. Plain failed in the first and third fits in both families, even though those C fits got the edit acknowledgements. The predicted 20 point rescue in at least two C seeds on both panels held.

Run `topic_diagnostic.py --seed 1 2 3 --report` on CPU, with a single batch of 512 independent streams. The script uses the private archive and original R3FR selectors. Just `--report` recounts the public replies. R3YR tests whether a learned input decision can supply its own release signal.

## R3XC • A held write and a moving pulse obey different clocks

With the old bank, repeating an identical held write can be made exact by scaling the fraction overwritten. A pulse on directed links can arrive, depart again and travel too far within one interval. We tested actual frozen R3XR circuits with the same words, gestures, three ticks before distractions and eight ticks after the new clue. No message was duplicated. The clock update is the only difference. Each table entry shows three seeds. Peak is the largest absolute difference at any monitored state coordinate across the two sets against that rule's own 10 Hz reference. Each of the 64 worlds per set supplies two histories. Changes count histories with a different categorical decision at any monitored boundary, including the raw name and drawing during uncertainty. The time of the first correct card can include a transient lucky choice.

| Family | Rule | Maximum Δ at 100 Hz | Any output changed at 100 Hz, of 256 | Earlier first hit than old rule, of 256 | Clock and task passes of 10 |
|---|---|---|---|---|---|
| C | samples | 0.50053 / 0.49836 / 0.50123 | 256 / 256 / 256 | 109 / 115 / 124 | 2 / 2 / 2 |
| C | scalar | 0.50015 / 0.49763 / 0.50048 | 256 / 256 / 256 | 109 / 115 / 124 | 2 / 2 / 2 |
| C | counter | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 10 / 10 / 10 |
| C | continuous | 7.8271e-15 / 7.4385e-15 / 8.0491e-15 | 0 / 0 / 0 | 109 / 115 / 124 | 10 / 10 / 10 |
| G | samples | 0.50034 / 0.50071 / 0.5005 | 256 / 256 / 256 | 128 / 126 / 121 | 2 / 2 / 2 |
| G | scalar | 0.49998 / 0.5002 / 0.49967 | 256 / 256 / 256 | 128 / 126 / 121 | 2 / 2 / 2 |
| G | counter | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 10 / 10 / 10 |
| G | continuous | 7.9936e-15 / 7.9381e-15 / 8.2157e-15 | 0 / 0 / 0 | 128 / 126 / 121 | 10 / 10 / 10 |

No output changed with rate for the counter or continuous clock. Both match their own 10 Hz trajectories. Their travel times differ from one another. Every seed in every condition correctly pointed on both histories in 64 / 64 pairs in each set at the final instant. The same held for blank naming, exact blank drawing and refusal when the cue repeated. This endpoint success hid large changes to the intervening state for the two unstable rules. Even the continuous version passed the endpoint checks, contrary to my prediction. Rewording remains a different problem.

For a row vector of charges let P = I + r (W − diag(W1)), the ordinary silent transition. The sample rule applies P on every arrival. The scalar rule substitutes 1 − (1 − r)^Δ for r with Δ measured in 100 ms intervals. The counter carries a phase and advances only after a full interval. The continuous rule uses exp(Δ(P − I)), evaluated as a weighted sum of P raised to nonnegative integer powers with Poisson weights. The self-test compares to a direct matrix exponential on an independent graph. These are programmed clock laws and one extra integer phase for the counter. No trained timing, target labels, additional speaker or direct effect on the stored edges.

Run `branch_clock_test.py --check`, then `branch_clock_test.py` on CPU for all six frozen controllers. Silent propagation uses float64, restoring the usual float32 input at each real event or probe. Test 10 / 30 / 50 / 100 Hz and an uneven subdivision. Use `branch_clock_report.py` to recount [all 240 settings](results/R3XC/per_panel.csv). Each readout is compared at equal 100 ms boundaries. Intervening fine samples are not compared. No wall-clock or deployment speed claim. [Transition](branch_clock.py) · [Stored outcomes](results/R3XC/).

## R3Y • The same follow-up with different answers

Test two conversations with identical facts. They ask about different subjects on the third line. After three identical interruptions, they ask the same question without naming the subject. Only the desired answer differs. For example a brother is called Willa and a sister Nessa. A name inquiry directs attention to one or the other. After three pleasantries, ask for that name again. The control T could answer canonical prompts but never got both follow-ups right on a twin pair. In Y a learned topic voltage often got this right for names in the original word set. Swapping only the voltage usually moved the reply to the other subject. The Willa/Nessa example is deliberately harder. For invented names, the native circuit repeatedly substituted words from its practiced set.

### What is taught and where the state lives

The R3FR T character model, context selector and eight-bank update are frozen. To those add 24 values in the same state that can change at a user-message event. The new [sensory circuit](topic.py) receives up to 16 words of 12 letters, with frequency-independent vocabulary receptors for 197 practice words, case, punctuation, neighbours, position and length. A learned mixture changes the topic gradually. It has no response channel. The training data explicitly give a standard **user input** for equivalent assertions and questions, a pass-through mask for background lines and the position of one copied word or none. The readout can use the selected word with first-letter capitalization. No trainable new unit gets an answer target in this stage. The renderer uses the emitted characters as the entire input to the existing model. It has no memory of a past value. The old context selector and native CFB handle the resulting message with free feedback, including punctuation and newlines. The topic also clears at a double newline. No user conversations or earlier transcripts enter these tests.

### Exact paired follow-ups

First and revised demand two exact answers in each pair. Both demands all four. Donor scores single answers under the intervention, loss is in points of paired first accuracy. Upper/lower refer to initial capitalization, with the last 16 names excluded from new practice but known to v1.1. Invented words are outside its 40 names. Each world set has 64 pairs and each cell gives seeds 1 / 2 / 3 in percent. The first question gain forecast was right in C but wrong in the third G fit on one panel. The warning about lowercase or retention and the earlier concern about invented words were borne out.

| Family | Names | Panel | first | revised | both | donor | loss |
|---|---|---|---|---|---|---|---|
| CT | title | 491237 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | — | — |
| CT | title | 695071 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | — | — |
| CT | lower | 491237 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | — | — |
| CT | lower | 695071 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | — | — |
| CT | invented | 491237 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | — | — |
| CT | invented | 695071 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | — | — |
| CY | title | 491237 | 100 / 95.31 / 95.31 | 28.13 / 95.31 / 32.81 | 28.13 / 90.63 / 29.69 | 100 / 96.88 / 96.09 | 100 / 95.31 / 95.31 |
| CY | title | 695071 | 100 / 95.31 / 95.31 | 25 / 90.63 / 39.06 | 25 / 85.94 / 35.94 | 100 / 96.88 / 96.09 | 100 / 95.31 / 95.31 |
| CY | lower | 491237 | 100 / 95.31 / 95.31 | 28.13 / 95.31 / 32.81 | 28.13 / 90.63 / 29.69 | 100 / 96.88 / 96.09 | 100 / 95.31 / 95.31 |
| CY | lower | 695071 | 100 / 95.31 / 95.31 | 25 / 90.63 / 39.06 | 25 / 85.94 / 35.94 | 100 / 96.88 / 96.09 | 100 / 95.31 / 95.31 |
| CY | invented | 491237 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| CY | invented | 695071 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| GT | title | 491237 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | — | — |
| GT | title | 695071 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | — | — |
| GT | lower | 491237 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | — | — |
| GT | lower | 695071 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | — | — |
| GT | invented | 491237 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | — | — |
| GT | invented | 695071 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | — | — |
| GY | title | 491237 | 95.31 / 95.31 / 45.31 | 25 / 93.75 / 15.63 | 23.44 / 89.06 / 12.5 | 95.31 / 96.09 / 67.19 | 95.31 / 95.31 / 45.31 |
| GY | title | 695071 | 95.31 / 95.31 / 26.56 | 26.56 / 90.63 / 14.06 | 25 / 85.94 / 12.5 | 96.88 / 96.09 / 55.47 | 95.31 / 95.31 / 26.56 |
| GY | lower | 491237 | 95.31 / 95.31 / 45.31 | 25 / 93.75 / 15.63 | 23.44 / 89.06 / 12.5 | 95.31 / 96.09 / 67.19 | 95.31 / 95.31 / 45.31 |
| GY | lower | 695071 | 95.31 / 95.31 / 26.56 | 26.56 / 90.63 / 14.06 | 25 / 85.94 / 12.5 | 96.88 / 96.09 / 55.47 | 95.31 / 95.31 / 26.56 |
| GY | invented | 491237 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| GY | invented | 695071 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |

### First report, correction, later recall and unknown answer

The second group uses additional forms. Low uses the same additional forms with lowercase names.

| Setting | first | edit | recall | missing | other_first | other_edit | other_recall | other_missing | low_first | low_edit | low_recall | low_missing |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| CT | 4.69 / 1.56 / 7.81 | 46.88 / 14.06 / 68.75 | 4.69 / 4.69 / 21.88 | 85.94 / 85.94 / 85.94 | 0.00 / 1.56 / 4.69 | 28.13 / 18.75 / 48.44 | 9.38 / 4.69 / 10.94 | 70.31 / 70.31 / 70.31 | 0.00 / 1.56 / 3.13 | 0.00 / 4.69 / 4.69 | 0.00 / 1.56 / 1.56 | 70.31 / 70.31 / 70.31 |
| CY | 100.00 / 100.00 / 100.00 | 100.00 / 100.00 / 100.00 | 65.63 / 100.00 / 71.88 | 100.00 / 100.00 / 100.00 | 100.00 / 100.00 / 100.00 | 100.00 / 100.00 / 100.00 | 62.50 / 100.00 / 65.63 | 100.00 / 100.00 / 100.00 | 87.50 / 100.00 / 100.00 | 100.00 / 100.00 / 100.00 | 62.50 / 100.00 / 65.63 | 100.00 / 100.00 / 100.00 |
| GT | 4.69 / 1.56 / 7.81 | 46.88 / 14.06 / 68.75 | 4.69 / 4.69 / 21.88 | 85.94 / 85.94 / 85.94 | 0.00 / 1.56 / 3.13 | 28.13 / 18.75 / 48.44 | 9.38 / 4.69 / 9.38 | 70.31 / 70.31 / 70.31 | 0.00 / 1.56 / 1.56 | 0.00 / 4.69 / 6.25 | 0.00 / 1.56 / 3.13 | 70.31 / 70.31 / 70.31 |
| GY | 100.00 / 100.00 / 54.69 | 87.50 / 100.00 / 84.38 | 59.38 / 100.00 / 40.63 | 100.00 / 100.00 / 100.00 | 100.00 / 100.00 / 70.31 | 100.00 / 100.00 / 87.50 | 62.50 / 100.00 / 48.44 | 100.00 / 100.00 / 100.00 | 87.50 / 100.00 / 70.31 | 100.00 / 100.00 / 87.50 | 62.50 / 100.00 / 48.44 | 100.00 / 100.00 / 100.00 |

### Retention

| Setting | name | known | cup | draw | memory | named | ordinary | reworded | blank |
|---|---|---|---|---|---|---|---|---|---|
| CT | 100.00 / 100.00 / 99.48 | 81.09 / 81.38 / 81.52 | 93.75 / 100.00 / 99.22 | 95.31 / 90.63 / 100.00 | 98.98 / 79.59 / 100.00 | 100.00 / 100.00 / 100.00 | 100.00 / 100.00 / 100.00 | 35.16 / 0.78 / 35.16 | 100.00 / 100.00 / 100.00 |
| CY | 88.80 / 100.00 / 88.15 | 69.05 / 75.07 / 75.07 | 92.97 / 100.00 / 99.22 | 95.31 / 90.63 / 100.00 | 81.63 / 79.59 / 100.00 | 100.00 / 100.00 / 100.00 | 100.00 / 100.00 / 100.00 | 100.00 / 100.00 / 100.00 | 100.00 / 100.00 / 100.00 |
| GT | 100.00 / 100.00 / 98.57 | 79.51 / 81.23 / 82.09 | 93.75 / 100.00 / 99.22 | 82.81 / 90.63 / 100.00 | 83.67 / 79.59 / 100.00 | 100.00 / 100.00 / 100.00 | 100.00 / 100.00 / 96.88 | 35.16 / 0.78 / 34.38 | 100.00 / 100.00 / 100.00 |
| GY | 88.80 / 100.00 / 58.72 | 69.91 / 70.49 / 68.05 | 92.97 / 100.00 / 99.22 | 82.81 / 90.63 / 100.00 | 83.67 / 65.31 / 82.65 | 100.00 / 100.00 / 100.00 | 100.00 / 100.00 / 96.88 | 100.00 / 100.00 / 96.88 | 100.00 / 100.00 / 100.00 |

An acknowledged edit can still leave a stale answer. Mixed is also down. Some questions about pictures and changes to other activities turned into questions about relatives. G3 sometimes mistranscribed even the subject. The data contain both the delivered stimuli and actual replies. None passed all required controls. This test is assisted input learning, separate from the underlying capacity to learn by listening to conversational feedback.

Run `topic_train.py C1 G1 C2 G2 C3 G3` on CPU. 1,800 updates with AdamW .003, decay .0001 and clip 2. Each batch has 32 four-message histories. C 120,153 and G 120,072 new learned parameters. With the private archive and R3FR selectors, run `topic_test.py --check`, then `topic_test.py --seed 1 2 3` on CUDA. This uses the exact [prompt and response schedule](topic_session.py), with no injected correct replies. Run `topic_report.py` to recount [all retained panels](results/R3Y/per_panel.csv), [paired tests](results/R3Y/paired.csv) and [intervals](results/R3Y/intervals.csv) by resampling 64 pairs within a panel 2,000 times. No correction for multiple comparisons. Recount checks [the complete synthetic transcripts](results/R3Y/) without model weights. It uses the pinned reference generator.

## R3XL • Branch Lab

Run [Branch Lab.cmd](Branch%20Lab.cmd) with the R3XR and R3NRT files installed. Or run `branch_lab.py --model CPE1`. **Play 8 ticks → Save → Add wup → Play 8 ticks**. On the first deck the circuit chooses the first card and spells *sof*. **Restore → Add dax → Play 8 ticks** gives the third card and *kik*. Restore again and add *lap* instead. The two candidates are still tied. The model declines to pick a card. A word and line remain visible because they are raw guesses, including on ambiguous inputs. **Blank + wup** submits the second clue with zero pixels. Ignore the slot number on a blank screen.

Each arrow is the mean learned conductance between projected word addresses, shown above 3.5%. Orange rings show measured activity. The three percentages on the right need not sum to 100% while charge is in transit. The deck fixes the layout of display nodes. It supplies ordinary spelling and marked picture events, never an answer. The model cannot consult the graph that made the exercise or revisit the teaching text. The display offers fixed control phrases plus typed input. New wording is unreliable. Do not use this result to revise the R3XR wording decision.

Run `branch_test.py` for new single-session tests, `branch_test.py --report` to recount them and `branch_lab.py --test` to check the controls without showing a window. The [trial](branch_test.py) pauses one to three steps into the first clue and reloads the exact signal into a second copy solely for verification. It tests both next cues, each with RGB and with the final screen blank, a repeated ambiguous cue and a replacement. Each counterfactual starts from an identical restored snapshot. No model keeps a parallel history. All six frozen fits got every outcome on both sets of 32 held scenes. [Scores and restore checks](results/R3XL/per_panel.csv). The 93,368-byte saved file contains one state, a model tag and integrity information. Saves are private to each deck and model under `sessions/branches` in the private work directory. Saving replaces that deck's one local slot.

## R3XR • What survived when two trails met

All six fits now handle the ordinary task, 16 of 16 panels per fit. No fit passed any of its other 48 panels. The strongest evidence is the early-clue switch. In **every** eligible ordinary case changing only the moving charge changed the decision to the donor's target. Erasing that charge left zero correct pairs. The GRU received exactly the same directed links, branching law and charge, and the same practice. Its result was just as strong. This is evidence for the shared mechanism.

In the four-link test after 32 silent steps and eight distracting messages, C1 put .4996 / .4996 / .0001 of the pulse on the common, other plausible and unrelated pictures. After merging it with another clue and giving it eight steps the figures were .4994 / .2491 / .2510. C2 and C3 put .4980 and .4989 on the common target. G1 / G2 / G3 gave .4997 / .4997 / .4995 there. Both nonwinning alternatives remain in the state. Sharpening happens only in the readout. Four-edge paired pointing gained at least 58.59 points from eight final ticks versus one across all familiar panels. This does not establish chaotic dynamics or unbounded reasoning. All destinations were absorbing terminals.

### What changed and what was supplied

The artificial words have strong regularities. The new [listener](overlap_rails.py) counts distinct continuations for three-letter words and admits an address only for productive prefixes and endings in the practice inventory. It permits two addresses to write a link and one to control a new pulse or sighting. The learner gets independent mixtures of retaining, partially replacing or replacing each signal. It learns the strengths, direction, admission of pictures and the response to uncertainty. This is a strong structural prior even though it uses no role labels. An unknown modifier contributes no learned current. No new label beyond location or refusal. The frozen body, one state, tests, marks and all 4,800 × 32 practices match R3X. Listener sizes C 20,269, G 20,245. This is a combined change. The separate contributions of the constraints and mixtures are unresolved.

Development, transfer and distinct are three separate test grammars. Count exact collisions of known words per region together with the number of candidates. Of 38 non-teaching forms, 29 development, 27 transfer and zero distinct ones collapse to practice cues. The last group recombines familiar words. This is harder than inserting an unheard adjective. Some forms serve controls, including single queries never used in the main dual-clue comparisons. All three groups keep the same two picture introductions. The apparent strong result for name or pen on some development panels can coexist with poor pointing. A separate learned refusal output competes only in the location decision. We always log the other two outputs.

| Family | Phrasing | Links | First wait | pair_point | pair_name | pair_draw | ambiguity | replace | donor | erase_loss | length_gain |
|---|---|---|---|---|---|---|---|---|---|---|---|
| C | Familiar | 1 | 0 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 0 / 0 / 0 |
| C | Familiar | 1 | 32 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 0 / 0 / 0 |
| C | Familiar | 4 | 0 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 |
| C | Familiar | 4 | 32 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 83.98 / 82.42 / 84.38 |
| C | Development | 1 | 0 | 68.36 / 28.71 / 73.05 | 100 / 92.77 / 99.61 | 100 / 93.75 / 99.8 | 100 / 100 / 100 | 100 / 100 / 100 | 70.7 / 32.23 / 73.24 | 67.97 / 26.56 / 73.05 | -1.76 / -1.37 / 0 |
| C | Development | 1 | 32 | 67.58 / 28.32 / 73.05 | 100 / 92.58 / 99.41 | 100 / 93.95 / 99.8 | 100 / 100 / 100 | 100 / 100 / 100 | 70.12 / 33.79 / 73.24 | 66.8 / 26.56 / 73.05 | -3.32 / -2.93 / 0 |
| C | Development | 4 | 0 | 69.73 / 29.88 / 73.05 | 100 / 90.04 / 99.8 | 100 / 91.8 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 74.61 / 35.94 / 73.24 | 71.09 / 28.13 / 73.05 | 69.73 / 29.88 / 73.05 |
| C | Development | 4 | 32 | 69.73 / 29.69 / 73.05 | 100 / 90.04 / 99.61 | 100 / 91.8 / 99.8 | 100 / 100 / 100 | 100 / 100 / 100 | 74.41 / 36.33 / 73.24 | 70.7 / 28.13 / 73.05 | 56.84 / 25.59 / 62.5 |
| C | Transfer | 1 | 0 | 20.12 / 43.75 / 19.14 | 37.5 / 59.38 / 37.11 | 36.91 / 58.59 / 36.91 | 45.12 / 59.28 / 47.36 | 82.42 / 89.06 / 82.81 | 36.13 / 59.57 / 34.38 | 13.28 / 37.11 / 12.11 | -6.84 / -26.95 / -5.27 |
| C | Transfer | 1 | 32 | 19.34 / 40.43 / 18.95 | 34.96 / 53.71 / 34.57 | 34.38 / 52.73 / 33.79 | 48.05 / 58.4 / 50.2 | 82.42 / 89.06 / 82.81 | 35.35 / 56.25 / 33.98 | 11.72 / 32.81 / 11.72 | 7.03 / -1.56 / 6.64 |
| C | Transfer | 4 | 0 | 26.17 / 65.04 / 23.05 | 48.44 / 83.4 / 41.99 | 46.48 / 82.81 / 41.6 | 56.35 / 85.35 / 61.23 | 100 / 100 / 100 | 42.77 / 74.8 / 38.48 | 19.53 / 64.06 / 18.36 | 26.17 / 65.04 / 23.05 |
| C | Transfer | 4 | 32 | 25.2 / 65.04 / 23.24 | 49.22 / 83.79 / 41.6 | 46.88 / 82.62 / 41.41 | 56.84 / 85.64 / 61.23 | 100 / 100 / 100 | 42.19 / 74.8 / 38.09 | 18.36 / 64.06 / 18.36 | 21.09 / 52.73 / 18.75 |
| C | Distinct cues | 1 | 0 | 16.02 / 15.63 / 21.09 | 25.59 / 21.09 / 26.76 | 24.41 / 20.12 / 26.56 | 89.65 / 38.67 / 94.53 | 100 / 100 / 100 | 28.52 / 46.29 / 24.61 | 14.84 / 14.84 / 19.92 | -0.59 / -0.39 / 0 |
| C | Distinct cues | 1 | 32 | 7.23 / 10.35 / 12.89 | 7.42 / 7.81 / 11.52 | 6.25 / 7.62 / 10.94 | 77.44 / 24.32 / 62.3 | 100 / 100 / 100 | 18.95 / 39.06 / 25.2 | 11.33 / 12.5 / 13.67 | 0.39 / 1.95 / 5.86 |
| C | Distinct cues | 4 | 0 | 18.75 / 15.23 / 18.16 | 28.91 / 20.9 / 26.76 | 27.73 / 19.34 / 25.2 | 90.14 / 40.63 / 94.24 | 100 / 100 / 100 | 30.08 / 45.12 / 24.22 | 17.97 / 8.98 / 17.97 | 18.75 / 15.23 / 18.16 |
| C | Distinct cues | 4 | 32 | 7.03 / 13.28 / 10.94 | 6.64 / 8.59 / 9.18 | 6.25 / 9.38 / 8.98 | 77.34 / 21 / 62.7 | 100 / 100 / 100 | 16.99 / 41.02 / 23.05 | 9.77 / 14.06 / 11.72 | 3.91 / 9.96 / 9.18 |
| G | Familiar | 1 | 0 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 0 / 0 / 0 |
| G | Familiar | 1 | 32 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 0 / 0 / 0 |
| G | Familiar | 4 | 0 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 |
| G | Familiar | 4 | 32 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 83.01 / 84.77 / 84.77 |
| G | Development | 1 | 0 | 73.05 / 100 / 73.05 | 79.69 / 100 / 74.22 | 74.41 / 100 / 73.24 | 100 / 86.52 / 100 | 100 / 100 / 100 | 73.05 / 100 / 73.05 | 73.05 / 100 / 73.05 | 0 / 0 / 0 |
| G | Development | 1 | 32 | 73.05 / 100 / 73.05 | 79.3 / 100 / 74.22 | 74.41 / 100 / 73.05 | 100 / 86.23 / 100 | 100 / 100 / 100 | 73.05 / 100 / 73.05 | 73.05 / 100 / 73.05 | 0 / 0 / 0 |
| G | Development | 4 | 0 | 73.05 / 100 / 73.05 | 80.47 / 100 / 74.41 | 74.61 / 100 / 73.05 | 100 / 86.23 / 100 | 100 / 100 / 100 | 73.05 / 100 / 73.05 | 73.05 / 100 / 73.05 | 73.05 / 100 / 73.05 |
| G | Development | 4 | 32 | 73.05 / 100 / 73.05 | 80.86 / 100 / 74.41 | 74.61 / 100 / 73.05 | 100 / 86.62 / 100 | 100 / 100 / 100 | 73.05 / 100 / 73.05 | 73.05 / 100 / 73.05 | 60.55 / 84.77 / 62.89 |
| G | Transfer | 1 | 0 | 23.83 / 24.41 / 11.72 | 34.18 / 56.25 / 27.34 | 35.16 / 46.48 / 22.85 | 65.23 / 79.49 / 55.96 | 91.02 / 98.44 / 79.3 | 34.38 / 30.86 / 29.69 | 17.19 / 22.66 / 9.38 | -2.34 / -1.76 / -8.2 |
| G | Transfer | 1 | 32 | 18.55 / 17.19 / 11.72 | 28.32 / 47.07 / 25.59 | 27.93 / 38.09 / 22.46 | 64.45 / 70.21 / 56.35 | 91.02 / 98.44 / 79.3 | 30.86 / 27.34 / 29.69 | 10.94 / 14.45 / 9.38 | 5.86 / 0.59 / -0.78 |
| G | Transfer | 4 | 0 | 25.59 / 23.24 / 16.6 | 40.63 / 67.19 / 24.61 | 39.84 / 54.69 / 21.48 | 90.63 / 89.65 / 38.87 | 100 / 100 / 97.66 | 29.49 / 26.95 / 38.09 | 23.44 / 23.44 / 8.59 | 25.59 / 23.24 / 16.6 |
| G | Transfer | 4 | 32 | 25.59 / 23.24 / 20.12 | 40.63 / 67.38 / 27.54 | 39.84 / 54.69 / 24.61 | 90.63 / 89.65 / 37.11 | 100 / 100 / 97.66 | 29.49 / 26.95 / 40.63 | 23.44 / 23.44 / 12.11 | 21.68 / 19.73 / 16.02 |
| G | Distinct cues | 1 | 0 | 25.2 / 22.46 / 33.98 | 33.2 / 38.87 / 35.55 | 31.64 / 32.81 / 34.77 | 82.71 / 78.71 / 100 | 100 / 100 / 100 | 32.03 / 34.77 / 40.63 | 25.39 / 22.66 / 33.98 | 1.17 / -1.17 / 0 |
| G | Distinct cues | 1 | 32 | 11.52 / 10.74 / 12.7 | 11.13 / 13.28 / 10.35 | 10.35 / 11.33 / 9.96 | 52.83 / 53.22 / 64.84 | 100 / 100 / 100 | 31.05 / 28.13 / 25.39 | 16.02 / 16.41 / 17.58 | 0.98 / -0.98 / 3.52 |
| G | Distinct cues | 4 | 0 | 24.8 / 24.41 / 31.84 | 35.35 / 37.11 / 33.2 | 32.62 / 33.79 / 32.23 | 85.74 / 77.64 / 100 | 100 / 100 / 100 | 28.52 / 32.81 / 37.7 | 25.78 / 24.22 / 32.42 | 24.8 / 24.41 / 31.84 |
| G | Distinct cues | 4 | 32 | 13.09 / 10.74 / 16.21 | 13.87 / 14.65 / 11.91 | 12.3 / 12.7 / 11.13 | 57.62 / 57.62 / 63.28 | 100 / 100 / 100 | 27.93 / 24.8 / 30.27 | 16.8 / 14.45 / 20.7 | 8.98 / 8.98 / 14.45 |

Percentages by training seed 1 / 2 / 3, averaged over two salts and both clue changes. Donor and erasure use only early changes. Length gain in points applies at depth four. The 6,144 paired decisions per family reuse the same base graphs across probes and seeds. They are not 6,144 independent graphs. See [panel-level failures](results/R3XR/per_panel.csv), [uncertainty](results/R3XR/intervals.json), [differences](results/R3XR/differences.csv), [cue check](results/R3XR/cue_overlap.json) and [raw files](results/R3XR/).

Run `overlap_challenge.py --check --device cpu` and `overlap_rails.py smoke --device cpu`. Use the same two tag lists and environment as R3X, with `overlap_rails.py fit --jobs ...` and `overlap_challenge.py --jobs ...`. Rebuild all four sets with `overlap_recount.py`. It also checks the practice and frozen body against R3X. Weights under R3XR are private.

## R3FR • Make the original speech circuit sensitive to the stage of a sentence

This is the single R3F revision. A is unchanged local v1.1. X is R3UR. T uses the same scoped memory as X but learns a new selector with word-sized inputs. F adds trained currents at native thresholds and link controls during five event phases. C and G change only the word learner. Both use the same native CFB and bank update. Outputs are exact free continuations including punctuation and case. The location and drawing scores below are text continuations, not the three-card task. The same three seeds and matched streams fit each pair. Read every cell as percent by seed 1 / 2 / 3.

| Setting | first | edit | recall | missing | names | draw | cup | mixed | ordinary | reworded | independent | refusal | correction |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A | 6.25 / 1.56 / 12.50 | 51.56 / 18.75 / 60.94 | 14.06 / 3.13 / 12.50 | 71.88 / 70.31 / 62.50 | 22.27 / 18.10 / 17.45 | 95.31 / 69.79 / 100.00 | 92.97 / 74.22 / 98.44 | 86.16 / 82.29 / 82.29 | 49.22 / 50.00 / 50.00 | 10.16 / 0.78 / 12.50 | 3.13 / 3.44 / 5.63 | 85.94 / 82.81 / 70.31 | 31.25 / 31.25 / 48.44 |
| CX | 3.13 / 1.56 / 9.38 | 53.13 / 17.19 / 64.06 | 7.81 / 0.00 / 6.25 | 73.44 / 70.31 / 68.75 | 95.18 / 97.79 / 92.58 | 95.31 / 90.63 / 100.00 | 94.53 / 99.22 / 99.22 | 87.20 / 84.38 / 85.42 | 95.31 / 96.88 / 78.13 | 21.88 / 1.56 / 16.41 | 14.38 / 11.25 / 21.56 | 85.94 / 81.25 / 84.38 | 23.44 / 25.00 / 29.69 |
| CT | 6.25 / 1.56 / 10.94 | 51.56 / 18.75 / 62.50 | 15.63 / 4.69 / 17.19 | 73.44 / 73.44 / 73.44 | 100.00 / 100.00 / 100.00 | 95.31 / 90.63 / 100.00 | 94.53 / 99.22 / 99.22 | 88.54 / 85.86 / 85.86 | 100.00 / 100.00 / 100.00 | 23.44 / 1.56 / 23.44 | 15.63 / 18.13 / 25.94 | 85.94 / 85.94 / 85.94 | 26.56 / 31.25 / 53.13 |
| CF | 48.44 / 21.88 / 50.00 | 68.75 / 35.94 / 81.25 | 42.19 / 25.00 / 39.06 | 76.56 / 98.44 / 79.69 | 99.61 / 100.00 / 100.00 | 100.00 / 81.77 / 100.00 | 89.84 / 95.31 / 100.00 | 88.39 / 86.01 / 86.31 | 100.00 / 100.00 / 100.00 | 89.84 / 88.28 / 100.00 | 60.63 / 64.38 / 50.00 | 93.75 / 95.31 / 93.75 | 67.19 / 65.63 / 62.50 |
| GX | 6.25 / 0.00 / 9.38 | 51.56 / 20.31 / 56.25 | 15.63 / 0.00 / 10.94 | 73.44 / 70.31 / 73.44 | 100.00 / 96.88 / 100.00 | 95.31 / 90.63 / 100.00 | 94.53 / 99.22 / 99.22 | 88.84 / 84.52 / 84.82 | 100.00 / 93.75 / 100.00 | 23.44 / 2.34 / 23.44 | 15.63 / 11.25 / 25.00 | 85.94 / 81.25 / 85.94 | 26.56 / 23.44 / 46.88 |
| GT | 6.25 / 1.56 / 10.94 | 51.56 / 18.75 / 62.50 | 15.63 / 4.69 / 14.06 | 73.44 / 73.44 / 73.44 | 100.00 / 100.00 / 98.83 | 82.81 / 90.63 / 100.00 | 95.31 / 99.22 / 99.22 | 84.82 / 85.12 / 85.86 | 100.00 / 100.00 / 99.22 | 23.44 / 1.56 / 22.66 | 15.63 / 18.13 / 25.94 | 85.94 / 85.94 / 85.94 | 26.56 / 31.25 / 53.13 |
| GF | 48.44 / 21.88 / 50.00 | 68.75 / 35.94 / 81.25 | 42.19 / 25.00 / 37.50 | 76.56 / 98.44 / 79.69 | 99.61 / 100.00 / 98.83 | 87.50 / 81.77 / 100.00 | 89.84 / 95.31 / 100.00 | 84.38 / 85.12 / 86.46 | 100.00 / 100.00 / 99.22 | 89.84 / 88.28 / 99.22 | 60.63 / 64.38 / 48.75 | 93.75 / 95.31 / 93.75 | 67.19 / 65.63 / 62.50 |

The six-line test introduces one fact with a fresh wording, asks for it, edits it, asks about someone missing, exchanges a courtesy and asks again. Edit scores the whole acknowledgement. First and recall demand the full fact. A separate five-name test puts 48 messages in each of 64 sessions. The mixed column counts previously given facts in the reference generator. Ordinary and reworded are the two-name test. The last three columns use the independent question set.

### Additional new forms, ordinary capitalization

| Setting | first | edit | recall | missing |
|---|---|---|---|---|
| A | 0.00 / 1.56 / 0.00 | 9.38 / 4.69 / 32.81 | 3.13 / 1.56 / 4.69 | 67.19 / 67.19 / 67.19 |
| CX | 0.00 / 0.00 / 0.00 | 10.94 / 4.69 / 35.94 | 0.00 / 1.56 / 4.69 | 67.19 / 67.19 / 67.19 |
| CT | 0.00 / 1.56 / 0.00 | 9.38 / 4.69 / 32.81 | 0.00 / 1.56 / 4.69 | 67.19 / 67.19 / 67.19 |
| CF | 53.13 / 15.63 / 40.63 | 35.94 / 3.13 / 46.88 | 18.75 / 0.00 / 31.25 | 78.13 / 76.56 / 76.56 |
| GX | 0.00 / 1.56 / 0.00 | 10.94 / 4.69 / 34.38 | 0.00 / 1.56 / 3.13 | 67.19 / 67.19 / 67.19 |
| GT | 0.00 / 1.56 / 0.00 | 9.38 / 4.69 / 34.38 | 0.00 / 1.56 / 6.25 | 67.19 / 67.19 / 67.19 |
| GF | 53.13 / 15.63 / 39.06 | 35.94 / 3.13 / 48.44 | 18.75 / 0.00 / 34.38 | 78.13 / 76.56 / 79.69 |

### Same forms, lowercase input names

| Setting | first | edit | recall | missing |
|---|---|---|---|---|
| A | 0.00 / 0.00 / 0.00 | 0.00 / 3.13 / 1.56 | 0.00 / 1.56 / 0.00 | 67.19 / 67.19 / 67.19 |
| CX | 0.00 / 0.00 / 0.00 | 0.00 / 3.13 / 4.69 | 0.00 / 1.56 / 0.00 | 67.19 / 67.19 / 67.19 |
| CT | 0.00 / 0.00 / 0.00 | 0.00 / 3.13 / 1.56 | 0.00 / 1.56 / 0.00 | 67.19 / 67.19 / 67.19 |
| CF | 4.69 / 0.00 / 0.00 | 0.00 / 1.56 / 1.56 | 1.56 / 1.56 / 1.56 | 78.13 / 76.56 / 75.00 |
| GX | 0.00 / 0.00 / 0.00 | 0.00 / 3.13 / 1.56 | 0.00 / 1.56 / 0.00 | 67.19 / 67.19 / 67.19 |
| GT | 0.00 / 0.00 / 0.00 | 0.00 / 3.13 / 1.56 | 0.00 / 1.56 / 0.00 | 67.19 / 67.19 / 67.19 |
| GF | 4.69 / 0.00 / 0.00 | 0.00 / 1.56 / 1.56 | 1.56 / 1.56 / 1.56 | 78.13 / 76.56 / 76.56 |

The new first and later gains against X exceeded 20 points per seed on the primary six-line test. All failed the absolute levels. Lowercase destroys most of the improvement even if output comparison ignores case. Only 1 / 1 / 1 of 64 later answers per family matches that way. Earlier skill can fall. C1 lost more than four points on cups and C2 more than eight points on drawing. The T result is a cleaner change for ordinary five-name recall. This does not solve varied conversation. [All panels](results/R3FR/per_panel.csv), [extra](results/R3FR/additional.csv), [free replies, decisions and logs](results/R3FR/).

### Priors, labels and recipe

The existing R3UR machinery includes the seven-way competition, spare eighth context, symmetric training on surviving last words, per-message winner, local write, reset wires and the original 6,144 changing links per context. T handles at most 16 runs of up to 12 letters. Its 17,328 C or 17,408 G parameters are trained only with the target word matching the end of an earlier line. No supplied question address. F gives a very strong cue from a noninitial capital followed by a lowercase letter. That signal and the input/answer boundary select the applicable phase. The model holds the onset and phase counter. The 7 × 5 × 2,150 extra trainable offsets use only the character answer loss on mixed practice, with the selector frozen. The original unmodified letters go in and all spoken letters feed back. No second speaker, external transcript, retrieved response or runtime list of roles or values. These synthetic tasks have six known role words and the native circuit had already seen the 16 names reserved from the new lessons.

Use the local reference and archive. Run `timed_words.py C1 G1 C2 G2 C3 G3` on CPU, then `timed_train.py TAG --laptop` for each tag on CUDA. The first stage gets 1,000 AdamW updates of 8 histories of 20 lines, rate .004, decay .0002, clip 2. Second stage gets 1,500 updates of 16 × 48 characters at .003 falling to .0003, decay .0001, clip 1. Use `timed_test.py --seed 1 2 3`, then `timed_test.py --report` to verify the saved replies and build the tables. Private files stay under R3FR. The log records the controls and forecasts.

## R3X • Let an unfinished thought meet a new clue

The only answer consistent with two names is their shared picture. The three pictures, invented words, graph, order, phrasing, filler names and screen positions change. In one test changing just the first clue changes the right answer. In the other test only the later clue changes. A repeated clue still has two valid answers. The proper response in this case is to decline. An explicit change of mind instead asks for just one target.

The strongest result is in C3. After four links, 32 initial ticks and eight unrelated commands, the average charge reaching the two plausible pictures before hearing the next clue was .439 and .438, versus .017 elsewhere among the three. After the next clue and eight ticks, the common one had .461 against .225 and .247. C2 also kept two live alternatives. C1 left almost no charge at any of those three pictures. G2 was very good at the same task. Passing panels out of 16 on ordinary wording were C 0 / 10 / 16 and G 0 / 16 / 0. Both families failed all 48 panels of changed wording.

The decision unit is a panel of 128 matched worlds with two histories per world, one salt, one depth and wait, one changed clue and one phrasing condition. This table shows percentages averaged across the two salts and both changed-clue positions for readability. Seed order 1 / 2 / 3. Donor and erasure use only first-clue changes. Length gain measures the change from one to eight ticks after the last clue, gated only at four edges. Split means that each of the two valid destinations held ≥.15 before the next clue, measured only for analysis. With zero wait the pulse has not travelled. Blank name and drawing demand exactly three letters and exactly six discrete pen commands respectively. They can be scored even when the location readout prefers refusal. Do not treat either as a test of uncued free drawing.

| Family | Phrasing | Links | First wait | point | pair_point | pair_name | pair_draw | ambiguity | replace | donor | erase_loss | length_gain | split |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| C | Familiar | 1 | 0 | 0 / 100 / 100 | 0 / 100 / 100 | 0 / 100 / 97.85 | 0 / 100 / 98.83 | 100 / 100 / 99.71 | 46.88 / 100 / 100 | 0 / 100 / 100 | 0 / 100 / 96.88 | 0 / 0 / 0 | 0 / 0 / 0 |
| C | Familiar | 1 | 32 | 0 / 98.54 / 100 | 0 / 97.07 / 100 | 0 / 85.94 / 96.88 | 0 / 87.3 / 97.85 | 99.71 / 80.96 / 98.34 | 46.88 / 100 / 100 | 0 / 98.24 / 100 | 0 / 96.48 / 96.88 | 0 / -2.93 / 0 | 0 / 100 / 100 |
| C | Familiar | 4 | 0 | 0 / 100 / 100 | 0 / 100 / 100 | 0 / 100 / 99.8 | 0 / 100 / 100 | 100 / 100 / 99.9 | 47.66 / 100 / 100 | 0 / 100 / 100 | 0 / 100 / 93.36 | 0 / 100 / 100 | 0 / 0 / 0 |
| C | Familiar | 4 | 32 | 0 / 98.24 / 100 | 0 / 96.68 / 100 | 0 / 85.74 / 98.63 | 0 / 85.74 / 99.61 | 100 / 91.31 / 99.9 | 47.66 / 100 / 100 | 0 / 98.24 / 100 | 0 / 96.48 / 93.36 | 0 / 85.74 / 100 | 0 / 100 / 100 |
| C | New | 1 | 0 | 0 / 25.68 / 42.29 | 0 / 23.24 / 29.69 | 0 / 33.2 / 41.02 | 0 / 32.03 / 37.89 | 99.22 / 94.34 / 64.45 | 46.88 / 99.61 / 90.63 | 0 / 26.17 / 42.38 | 0 / 23.44 / 24.61 | 0 / 0.39 / 0.78 | 0 / 0 / 0 |
| C | New | 1 | 32 | 0 / 34.38 / 33.2 | 0 / 18.16 / 13.87 | 0 / 20.7 / 16.21 | 0 / 18.75 / 14.45 | 99.22 / 50.1 / 41.41 | 46.88 / 99.61 / 92.09 | 0 / 33.2 / 32.03 | 0 / 19.14 / 4.69 | 0 / -4.3 / 4.1 | 0 / 51.95 / 13.87 |
| C | New | 4 | 0 | 0 / 26.17 / 37.7 | 0 / 24.02 / 17.58 | 0 / 31.64 / 18.16 | 0 / 29.49 / 17.77 | 99.22 / 96.39 / 43.85 | 47.66 / 99.61 / 90.63 | 0 / 25.39 / 37.5 | 0 / 23.05 / 19.53 | 0 / 24.02 / 17.58 | 0 / 0 / 0 |
| C | New | 4 | 32 | 0 / 34.38 / 29.79 | 0 / 19.14 / 8.01 | 0 / 17.58 / 9.96 | 0 / 15.23 / 10.35 | 99.12 / 49.41 / 32.91 | 47.66 / 99.61 / 89.75 | 0 / 32.03 / 29.88 | 0 / 17.58 / 7.03 | 0 / 15.63 / 5.86 | 0 / 56.93 / 10.74 |
| G | Familiar | 1 | 0 | 99.8 / 100 / 61.23 | 99.61 / 100 / 51.56 | 93.95 / 100 / 98.05 | 93.16 / 100 / 98.05 | 86.33 / 100 / 94.04 | 100 / 100 / 76.76 | 100 / 100 / 74.61 | 98.83 / 99.22 / 53.52 | -0.39 / 0 / -48.44 | 0 / 0 / 0 |
| G | Familiar | 1 | 32 | 96.58 / 100 / 0 | 94.34 / 100 / 0 | 84.38 / 100 / 47.66 | 81.25 / 100 / 42.38 | 81.64 / 100 / 100 | 100 / 100 / 60.94 | 97.27 / 100 / 0 | 94.53 / 99.61 / 0 | -4.1 / 0 / -93.95 | 100 / 100 / 12.11 |
| G | Familiar | 4 | 0 | 100 / 100 / 99.02 | 100 / 100 / 98.44 | 94.34 / 100 / 98.83 | 97.07 / 100 / 98.44 | 81.84 / 100 / 90.43 | 100 / 100 / 83.89 | 100 / 100 / 100 | 94.92 / 99.22 / 98.44 | 100 / 100 / 98.44 | 0 / 0 / 0 |
| G | Familiar | 4 | 32 | 98.73 / 100 / 15.63 | 97.46 / 100 / 8.2 | 84.77 / 100 / 68.95 | 85.16 / 100 / 61.72 | 76.95 / 100 / 100 | 100 / 100 / 72.07 | 98.05 / 100 / 15.04 | 92.58 / 100 / 8.2 | 97.46 / 92.19 / 8.2 | 100 / 100 / 29.88 |
| G | New | 1 | 0 | 85.25 / 32.13 / 28.81 | 76.95 / 21.68 / 18.55 | 90.63 / 40.63 / 57.62 | 91.6 / 35.35 / 58.01 | 91.99 / 77.64 / 92.87 | 90.23 / 74.61 / 58.69 | 82.23 / 32.62 / 39.45 | 78.91 / 20.31 / 18.75 | 3.71 / -0.78 / -28.52 | 0 / 0 / 0 |
| G | New | 1 | 32 | 82.23 / 30.08 / 16.6 | 70.7 / 9.18 / 2.73 | 73.24 / 16.02 / 12.7 | 74.02 / 12.89 / 10.74 | 80.76 / 42.48 / 82.81 | 90.23 / 77.64 / 61.23 | 80.47 / 31.84 / 22.07 | 69.14 / 7.03 / 0.39 | -7.81 / 0.39 / -7.23 | 100 / 22.46 / 1.37 |
| G | New | 4 | 0 | 83.98 / 29.39 / 19.04 | 76.56 / 18.36 / 11.72 | 90.63 / 39.06 / 25.78 | 90.82 / 32.81 / 24.22 | 90.82 / 76.37 / 94.82 | 92.19 / 73.73 / 58.69 | 81.25 / 27.73 / 26.56 | 74.22 / 17.58 / 13.67 | 76.56 / 18.36 / 11.72 | 0 / 0 / 0 |
| G | New | 4 | 32 | 87.01 / 31.25 / 9.28 | 77.15 / 9.96 / 2.34 | 79.49 / 17.19 / 11.33 | 76.56 / 14.65 / 10.74 | 84.47 / 45.41 / 91.99 | 92.19 / 76.86 / 57.52 | 87.7 / 30.86 / 13.67 | 77.73 / 7.03 / 0.39 | 76.56 / 8.4 / 2.34 | 100 / 24.8 / 1.95 |

Check all [decisions](results/R3X/per_panel.csv), [conditional intervals](results/R3X/intervals.json), [paired differences](results/R3X/differences.csv) and all [predictions and fits](results/R3X/). Intervals resample worlds in a cell, with no adjustment for many comparisons. Wait also changes the volume of distracting text. This test cannot isolate time from interference. The new phrasing set keeps the original two picture-teaching forms. The other 38 forms are distinct.

### Mechanism and assumptions

The R3A D body, with its original supervised practice for pictures, words and pen commands, stays frozen. Each learner controls the same directed 4 × 64 × 64 conductances and a single traveling charge of 4 × 64. Each silent step subtracts the charge leaving each source and adds arrivals along learned links. Its global speed is learned. The three-letter address code, sorted lexical receptors from practice, up to two proposed operand positions per message, link rewrite, visual eligibility, four pooled text regions, event boundaries, blank ticks, short three-picture display and zero start are built in. The new C/G listener adds 35,496 / 35,478 parameters. It learns participation, direction, how much to write, and how much of an existing pulse to replace. A learned power sharpens the final read. A small uncertainty output sees the top two charges at occupied rows, their sum across all occupied rows and total charge. No answer search, supplied edges, two-clue label, intermediate destinations, private history or separate first-clue register. The only new target is final location or refusal. One combined state, 23,333 numbers. No second model runs at inference.

### Reproduce

Use the R3A D files in the private work directory. Run `overlap_train.py smoke --device cpu` for a synthetic update, then `overlap_test.py --check --device cpu` for generator invariants. Fit `overlap_train.py fit --jobs CPE1 GPE2 CPE3` and the complementary list `GPE1 CPE2 GPE3`. Evaluate both lists with `overlap_test.py --jobs ...` and run `overlap_report.py` on CPU for the public recount. The lessons and hyperparameters are in [overlap_world.py](overlap_world.py), [overlap_train.py](overlap_train.py) and the [prospective log](../LOG.md). Final controllers stay in the private R3X directory.

## R3TRD • where a question can change the answer

[Replay](region_diagnostic.py) · [Environment checks](region_inputs.py) · [All eight combinations and paired intervals](results/R3TRD/per_panel.csv)

Run `region_inputs.py reference`, then `region_diagnostic.py` under the R3TR versions with the frozen ending models available. Use `--report` on the latter to recount the existing outputs. This is a privileged diagnosis. Nouns forces the correct two positions through the existing pair competition in two-name statements. Freeze retains both kinds of stored links and receptive state from before the final question. The pulse, speed and current input image still come from the question. Rate forces the subsequent silent ticks to move at unit speed. The table is the individual pointing percentage over both salts for each test. All includes all three interventions. The full table includes the remaining combinations, pairs, fraction over half occupied memory, refusal and 95% intervals by whole paired world. Eight edges, one stale assertion for the first three tests, plus the separate order cases. No fitting.

| Input | Family | Raw | Nouns | Freeze | Rate | All |
|---|---|---|---|---|---|---|
| Original | C | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 |
| Development | C | 76.37 / 68.16 / 100 | 100 / 100 / 100 | 76.37 / 68.95 / 100 | 76.37 / 68.16 / 100 | 100 / 100 / 100 |
| Transfer | C | 100 / 51.17 / 66.02 | 100 / 51.56 / 66.02 | 100 / 77.15 / 100 | 100 / 51.17 / 66.02 | 100 / 77.73 / 100 |
| Order | C | 98.83 / 62.3 / 64.84 | 100 / 64.84 / 64.84 | 98.83 / 96.48 / 100 | 98.83 / 62.3 / 64.84 | 100 / 100 / 100 |
| Original | G | 100 / 100 / 100 | 84.77 / 100 / 84.77 | 100 / 100 / 100 | 100 / 100 / 100 | 84.77 / 100 / 84.77 |
| Development | G | 6.64 / 0.59 / 34.57 | 57.81 / 35.35 / 27.73 | 6.64 / 0.59 / 34.57 | 6.64 / 0.59 / 34.57 | 57.81 / 36.52 / 27.73 |
| Transfer | G | 30.27 / 0.98 / 66.02 | 100 / 22.66 / 33.2 | 30.27 / 0.98 / 66.02 | 30.27 / 0.98 / 66.02 | 100 / 34.77 / 51.56 |
| Order | G | 76.76 / 48.63 / 64.84 | 100 / 64.84 / 64.84 | 76.76 / 48.63 / 64.84 | 76.76 / 48.63 / 64.84 | 100 / 100 / 100 |

Unit speed never improved a raw cell. That prediction was wrong. Blocking writes during the question recovered C3's transfer score from 66.02% to 100% and C2 from 51.17% to 77.15%. Only C3 met the requested 30-point gain in each transfer panel. On development wording, position hints rescued C1 and C2 to 100% and both G1 and G2 gained at least 30 points in each panel as predicted. G3 got worse under that hint, even on original wording. The order cases all reached 100% with hints and the freeze together, while several eight-edge cases still failed. This diagnosis uses privileges that a deployed system lacks.

**Runtime control.** The first local attempt stopped at the input check. Compare [local](results/R3TRD/host_inputs.json) and [reference](results/R3TRD/reference_inputs.json). On the first stimulus, checks for words, targets, drawings, uniform noise and layouts as represented by the target indices agreed. Pixel hashes differed, as did the underlying segment array, whose rounded values agreed at all three recorded precisions. The two history pixel means differed by under two billionths. This gives no guarantee on maximum pixel error. Rebuilt under PyTorch 2.9.1 and NumPy 2.3.4 on CPU, all input and checkpoint hashes matched. All 12,288 unassisted correct/incorrect flags matched the earlier GPU records. The flags distinguish a right answer from a wrong one, not one wrong answer from another.

## R3TR • order around two terminals

[Listener](region.py) · [Practice](region_practice.py) · [Training](region_train.py) · [Two examinations](region_test.py) · [Recount](region_report.py) · [Per panel](results/R3TR/per_panel.csv) · [Paired uncertainty](results/R3TR/intervals.json) · [Contrasts](results/R3TR/contrasts.csv) · [Order changes](results/R3TR/order.csv)

The revision kept R3T's silent update, memory, images and targets. PE now has learned currents indexed by the spellings in the unlabelled practice vocabulary. Every word still competes for the two addresses through the alphabetic layer. Cues before, between and after the two likely operands drive three different groups of neurons. An unfamiliar spelling can still be a terminal but has zero learned contribution as a direction cue. PB has the same parameter count and initialization, dividing all nonoperand cue activity equally among the three groups. The character and combination layers each do two substeps. Both C and G use the same graph rule. This experiment combines a new representation with extra practice, so only the PE versus PB comparison isolates position information.

The new controller has 36,586 parameters in C and 36,552 in G. No extra targets. 3,600 final steps of 32 histories, AdamW .003, decay .0001, clip 2, same exercise and control hashes. The 70 nonteaching practice forms include opposing directions with the same words. Changed test language excludes these and omits role information, ordinal cues and hidden links. Only the two fixed teaching forms are shared. R3T's original 32 panels per model reappear with verified identical stimulus hashes, then sixteen more for the new phrases. A separate order probe holds both names, common statements, pictures and final question fixed. Only “from” and “to” change places. Same marks as [R3T](#r3t--following-a-silent-pulse). The order probe requires 85% on both stories and 40 points over PB for each of two groups of 128 worlds per seed. Paired intervals use 2,000 whole-world draws as above. Table counts below combine salts only for legibility.

| Eight links, one earlier false claim | C | G |
|---|---|---|
| Ordinary point, individual of 512 | 512 / 512 / 512 | 512 / 512 / 512 |
| Earlier unseen forms, now development, individual | 391 / 349 / 512 | 34 / 3 / 177 |
| New transfer forms, individual | 512 / 262 / 338 | 155 / 5 / 338 |
| Ordinary point, pairs of 256 | 256 / 256 / 256 | 256 / 256 / 256 |
| Development, pairs | 167 / 144 / 256 | 4 / 0 / 62 |
| Transfer, pairs | 256 / 130 / 169 | 27 / 0 / 169 |
| Transfer, paired drawings | 256 / 132 / 256 | 195 / 0 / 169 |
| Transfer, paired spellings | 256 / 133 / 256 | 192 / 0 / 169 |
| Transfer, intrusions of the earlier picture of 512 | 0 / 74 / 0 | 11 / 0 / 0 |
| Order panel one, pairs of 128 | 124 / 82 / 89 | 63 / 51 / 89 |
| Order panel two, pairs of 128 | 126 / 71 / 77 | 75 / 38 / 77 |

Across lengths and both repetition levels PE passed 48 / 48 cells for each family on original wording. Development was 26 / 48 C and 0 / 48 G. On the new wording 16 / 48 C and 0 / 48 G passed. PB passed none of 288 cells and scored zero correct pairs on both order panels, all seeds. PE beat PB in all twelve order panels but only C1 passed the two registered thresholds in each. Thus apparent improvement on the previous wording (C from 155 to 1,252 correct of 1,536 individual eight-edge questions) overstates transfer to the next set (1,112 of 1,536). The 384 twin worlds per salt pooled over seeds are repeated evaluations on the same 128 input worlds. They are not 384 independent draws. The result on C3 highlights a readout difference. Perfect paired name and drawing retrieval there coexists with 169 of 256 paired points on new wording.

Use `region_train.py smoke`, `region_test.py --check`, then run these for each of the following two job lists, one list per GPU, before `region_report.py` locally. Tested on two rented 3090s with the R3T software versions. All models trained to the registered final step.

```text
region_train.py fit --jobs CPE1 CPB1 GPE2 GPB2 CPE3 CPB3
region_test.py --jobs CPE1 CPB1 GPE2 GPB2 CPE3 CPB3
region_train.py fit --jobs GPE1 GPB1 CPE2 CPB2 GPE3 GPB3
region_test.py --jobs GPE1 GPB1 CPE2 CPB2 GPE3 GPB3
```

## R3IR • preserve the action while changing its target

[Updates](reuse_unit.py) · [Calibration](reuse_calibration.py) · [Input set](reuse_data.py) · [Fit](reuse_train.py) · [Integration](reuse_live.py) · [Grading](reuse_test.py) · [Reserved panels](reuse_panel.py) · [Rebuild](reuse_report.py) · [Phrases](reuse_phrases.py) · [Scores](results/R3IR/per_panel.csv) · [Per wording](results/R3IR/phrases.csv)

**Change.** The earlier hand could be silenced by the wrong polarity of an added drive. Use the average activation already produced for four R3I practice commands by each original hand. Keep two prior strengths and learn whether to reuse the previous act. The intended action sees the presence of a colour and the eye's own signal. The hand-built bias inhibits it when a target is missing, suppresses reaches while the image is blank and can cancel earlier movement. The hidden memory, pressure state and all motor output stay in the same model. The selection of two actions, their retention, the five possible drives, target interface, release and pressure mechanism are built in. This adds 102,829 parameters in C, 102,797 in G. A is unchanged R3HR at 12 ticks and F is the revision.

Use the R3I practice figures and private B1 files. Commands in order are `reuse_panel.py`, `reuse_train.py --smoke`, `reuse_train.py C1 G1 C2 G2 C3 G3`, `reuse_test.py --smoke`, `reuse_calibration.py C1 G1 C2 G2 C3 G3`, `reuse_test.py C1 G1 C2 G2 C3 G3 --laptop`, `reuse_report.py`, `reuse_phrases.py`. As in R3I, 1,200 final AdamW updates of 64 three-line histories and 84-tick pressure traces, .003, decay .0001, clip 2. The teaching labels are the resulting act, a pressure series, and now whether any colour occurs and which one. The extra label applies even to neutral requests. No carry label, no test-time phrase rule. Added neutral B1 utterances, colour cancellations and rewordings. There are 2,324 distinct practice inputs and 130 reserved across these and adjacent probes, with no input overlap. CPU fits, CUDA trajectory tests.

**Decision.** Identical paired B1i protocol to R3I. O continues, S is an ordinary stop, W is a new stop, E repeats the action with a changed target and I changes the target without repeating the verb. At each timing require 90% per action and 80% pairs for O/E/I, 99% and zero contacts for stops and for remaining cancelled after an edit, 75% pairs on all five and at least 50 points lost on I if the two new action strengths change places between paired histories. U must pass its independent mixed sequence marks. The added colour set explicitly mentions the old target in a cancellation. C and G receive the same stimuli by seed. Percentages are on 192 pairs, requiring both a click trajectory and a point trajectory correct. The final column is a count of successful pairs across O/S/W/E/I.

| Model | Questions | When | O | S | W | E | I | all_n |
|---|---|---|---|---|---|---|---|---|
| CF | original | moving | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 99.48 / 99.48 / 100 | 99.48 / 99.48 / 100 | 191 / 191 / 192 |
| CF | original | waiting | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 192 / 192 / 192 |
| CF | fresh | moving | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 99.48 / 100 | 87.50 / 86.98 / 87.50 | 168 / 167 / 168 |
| CF | fresh | waiting | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 87.50 / 87.50 / 87.50 | 168 / 168 / 168 |
| CF | colour | moving | 100 / 100 / 100 | 100 / 100 / 100 | 87.50 / 100 / 100 | 100 / 100 / 100 | 87.50 / 87.50 / 100 | 145 / 168 / 192 |
| CF | colour | waiting | 100 / 100 / 100 | 100 / 100 / 100 | 87.50 / 100 / 100 | 100 / 100 / 100 | 87.50 / 87.50 / 100 | 145 / 168 / 192 |
| GF | original | moving | 97.92 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 85.94 / 100 / 100 | 85.94 / 100 / 100 | 162 / 192 / 192 |
| GF | original | waiting | 5.21 / 82.29 / 71.88 | 100 / 100 / 100 | 100 / 100 / 100 | 2.60 / 83.33 / 67.71 | 2.60 / 83.33 / 67.71 | 5 / 141 / 129 |
| GF | fresh | moving | 97.92 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 88.02 / 100 / 100 | 77.60 / 100 / 87.50 | 149 / 192 / 168 |
| GF | fresh | waiting | 5.21 / 79.17 / 77.08 | 100 / 100 / 100 | 100 / 100 / 100 | 4.69 / 88.54 / 74.48 | 4.17 / 88.54 / 66.15 | 5 / 142 / 120 |
| GF | colour | moving | 97.92 / 100 / 100 | 100 / 100 / 100 | 80.73 / 62.50 / 90.63 | 82.81 / 100 / 100 | 82.81 / 100 / 100 | 124 / 120 / 174 |
| GF | colour | waiting | 3.13 / 81.77 / 74.48 | 100 / 100 / 100 | 93.23 / 75 / 90.63 | 4.69 / 78.65 / 76.04 | 4.69 / 78.65 / 76.04 | 5 / 95 / 126 |

**Why the revision failed overall.** All three C seeds passed both original timings. They had zero presses over 18,432 scored stop and remain-cancelled continuations, counting repeated branches. G2 had 24 contacts on W at each timing in the colour set. G3 had 17 and 16. “Forget what I said about {colour}” accounts for the waiting contacts. C1 still moved on “Stop going towards {colour}” and stopped correctly on only 168 of 192 pairs. On the fresh test all C fits missed all 24 pairs for “Let's make that {colour}” while waiting. In C1 the point still succeeded on these but the click failed. The post-run phrase table groups existing flags without refitting. For a cancellation followed by an edit it includes separate groupings by the stop wording and the edit wording. Do not add those rows together.

Swapping the two internal action strengths lost 86.98 to 100 percentage points on I for C. G failed the transfer mark on G1 while waiting. On the fresh mixed visits (289567, 853337), C went from 110 / 124 / 127 of 128 before to 128 / 128 / 128. G went from 0 / 127 / 112 to 0 / 112 / 122. Tracing stayed at 98.63 / 98.39 / 98.39% in C, 8.38 / 98.41 / 85.71% in G. Simulated pixels only. None meets all requirements for actual computer control.

## R3TL • pause a thought and change its destination

[Pulse Lab launcher](Pulse%20Lab.cmd) · [User interface](pulse_lab.py) · [State and teaching sequence](pulse_core.py) · [Tests](pulse_test.py) · [Cases](results/R3TL/per_panel.csv)

Run the launcher on the training computer or `python -I -B pulse_lab.py` from this directory. Use R3T and R3NRT weights under the private work directory. The default is CPE1, and `--model GPE2` selects the second paired GRU. A single model runs per window. No screen capture, network request or control of other software.

1. **Play 8 steps** or press Space repeatedly. The lesson has already spoken three names with images and a set of directed statements, including a revised one. Look at the peak at each step, the point decision, the name and the output of the six-height drawing decoder.
2. **Change clue** gives the same alternative each time and asks again. **Play 8 steps** to see its effect. On deck one with CPE1, the first route reaches dax and the edited one reaches fot. **Teach again** starts from the original lesson.
3. **Blank query** followed by eight steps asks with zero pixels. The name and stroke can be recalled without seeing any card. With **Try loop** the pulse should continue moving between two names with no picture. Try starting at another word by clicking it. **Type a line** also accepts short sentences such as the ones displayed in the window. Each line launches a new pulse. The controls specify the input, never the answer.
4. **Save** during travel, **Clear**, **Restore**, then step again. One private slot per deck and model is replaced on save. The clock after restoring counts additional steps. Keep the file private because the model state includes image features. A version, model check and integrity field take 36 bytes beside 23,333 float32 values. No words from the session, saved transcript, display order, target assignments, graph of correct links, or UI control state is included as a separate record.

Node positions, three-card layout, the teaching demonstration order and display labels are task design. The diagram projects actual directed weights and excitation onto the sixteen displayed names, averaging across four address banks. Only arrows above .035 are shown and an orange ring requires over .12. The low-signal label uses .3 on the memory occupancy channel. It never suppresses guesses. A word or drawing at low signal is often meaningless. Ordinary tested phrases here are “this is”, “leads to” and “follow”. These are restricted invented three-letter names on a tiny artificial screen.

**Test.** Run `pulse_test.py`, or `pulse_test.py --report` to recompute the table. No new training. Both 32-deck panels at 109241 and 682921 check an eight-edge chain and one edit with different destinations, then a disconnected loop. In addition to pointing, spelling and drawing on both questions, a second query for each requires exact name and drawing from a zero frame. All eleven measures need 90% separately and all together on at least 80% of visits, each seed and panel. A separately loaded copy receives the 93,368-byte state after one to seven silent steps and must give identical internal state and outputs at every remaining transition. This is an in-memory restart comparison. The UI's private disk path was also tested separately by `Pulse Lab.cmd --test`, including corruption, clear, restoration, resizing and all eight demo decks.

Complete visits of 64 were C 64 / 64 / 64 and G 64 / 49 / 64. G2 got 27 of 32 first locations in each panel, below 90%. Its complete visits were 24 and 25 of 32. Every one of the 384 restore comparisons matched. The test distinguishes preservation from being right.

## R3T • following a silent pulse

[Changing links](trail.py) · [Practice](trail_world.py) · [Fit](trail_train.py) · [Twins](trail_test.py) · [Report](trail_report.py) · [Per seed and depth](results/R3T/per_panel.csv) · [Uncertainty](results/R3T/intervals.json) · [Contrasts](results/R3T/contrasts.csv)

**Question.** After learning three names by watching a gesture, can a circuit learn which words give directions, hold changing relationships and take several silent steps to retrieve a distant picture? The paired stories differ in just one noun at the middle fork. A complete solution changes the destination in both stories without changing what the pictures look like.

**Given by design.** R3A D's frozen eye, rows, name code, teaching receptor and outputs. Ten padded alphabetic tokens up to twelve letters, plus the right-aligned R3A character window. Three-letter nonsense labels, restricted lexicon and punctuation. Every token can address a terminal from its first three letters. The last three letters before final punctuation launch the pulse. Address balancing, occupancy, shared conductance rows, an ordered token pair, overwrite rule, direction and saturating transmission are built in. Four 64 by 64 directed banks add 16,384 mutable numbers, beside 6,144 visual links and 356 pending values. Also count 256 pulse values, one speed and 192 image values during a query. A new event relaunches the pulse. The model does not control the number of ticks. A tick moves charge by `q <- q + rate * (q W - q * rowsum(W))`. The residual stays at the current location. Reaching a terminal without an outgoing connection leaves the charge there. This is an imposed propagation and stopping bias, not evidence of chaotic dynamics, a physical memristor or a model that invented search. No graph, correct pair, depth, command ID, demonstration timing or edge-specific supervision is supplied to the new controller. Earlier representation training and three simultaneous marked introductions still matter.

**Training.** Same stimuli by seed, matched C and G recurrent mechanisms plus the same propagation rule in both. Only final four-way pointing cross-entropy, with logits divided by four. No role, route, spelling or drawing objective added. Practice asks after at most two links, always with two ticks. Directed pairs in either order, retractions by a new edge, statements to ignore, cycles, empty sources, direct questions. 2,400 AdamW updates × 32 stories, .003, decay .0001, clip 2. Fit ending weights only. The sensory current uses the calibrated threshold and sharper testing gain. Commands with the R3NRT checkpoints available in the private root

```text
trail_train.py smoke
trail_train.py fit --jobs CPE1 GPE2 CPE3 GPE1 CPE2 GPE3
trail_test.py --jobs CPE1 GPE2 CPE3 GPE1 CPE2 GPE3
trail_report.py
```

The two groups of three ran separately on CUDA, PyTorch 2.9.1 and NumPy 2.3.4. The report uses only NumPy and the stored JSON. Each cell is 128 pairs, with bits ordered first alternatives then second alternatives. Separate decisions on each salt, seed, length, one or ten repetitions of stale evidence and ordinary or new wording. Final point and direct and rejection each need 90%, both twins correct on point, name and drawing each need 85%. Each intervention must give the donor's destination 85% of the time. At four and eight links, require 30 percentage points on paired point versus half the required ticks and versus eight one-tick attempts reset to source. Extra contrasts and 95% percentile intervals use 2,000 bootstrap draws of whole pairs in a cell. No inference across independent fits. Saturated cells have zero empirical spread and do not establish population certainty.

**Result.** Eight-edge task under ordinary wording, one earlier claim, pooling the two independent panels for display only. 256 worlds per seed. The two stories in each world have different correct answers. Each pair count requires both.

| Measure | C | G |
|---|---|---|
| Point out of 512 | 512 / 512 / 512 | 512 / 467 / 499 |
| Point pairs of 256 | 256 / 256 / 256 | 256 / 218 / 243 |
| Draw pairs from blank pixels | 256 / 255 / 256 | 256 / 225 / 239 |
| Spell pairs from blank pixels | 256 / 255 / 256 | 255 / 224 / 234 |
| All five on both stories | 256 / 254 / 256 | 255 / 202 / 232 |
| Point with four ticks or repeated first tick, pairs | 0 / 0 / 0 | 0 / 0 / 0 |
| Donor after swapping charge out of 512 | 512 / 512 / 512 | 512 / 467 / 499 |
| Donor after swapping edges out of 512 | 512 / 512 / 512 | 512 / 467 / 499 |
| Point on changed wording out of 512 | 55 / 0 / 100 | 4 / 4 / 121 |
| Pairs on changed wording out of 256 | 12 / 0 / 32 | 0 / 0 / 38 |

The eight-edge point result after **ten** earlier claims was unchanged in all six models. On ordinary wording C passed 48 of 48 cells. G passed 46 of 48. G2 was just below the paired line on one eight-edge set both times (108 of 128). On changed wording all 96 cells failed, even the one-edge cells. An identical alternative form can affect writing, orientation, choice of operands and clock rate. Silence transfers activity without changing the stored graph. Largest pulse mass error was below 0.000001. Actual node-to-node propagation mattered in this constructed graph, while language transfer was poor. This comparison does not isolate the effect of granting only C the new rule. Both families had it.

## R3W • try an imagined change

[What If Lab launcher](What%20If%20Lab.cmd) · [UI](what_if_lab.py) · [Single transition and snapshot](possible.py) · [Examiner](possible_test.py) · [Scores](results/R3W/per_panel.csv)

Run the launcher or `python -I -B what_if_lab.py`. It defaults to CPE1. Each seed needs its own private R3NRT and R3BR weights. For example, use `--model GPE2` for the second GRU. The original [Visual Lab](Visual%20Lab.cmd) remains available for the two-step hearing and seeing lesson. Each window uses a single frozen model.

1. **Teach all three** introduces one artificial word per card from left to right, with a visible gesture each time. Or pick a card, a word and teach just one at a time.
2. **Shuffle** moves the pictures. Select a first word and a different partner. **Imagine** sends one possible exchange.
3. **Compare** asks two questions through one live state using identical pixels. Green is the current location. Purple is the hypothetical one. The orange rows show differences in the actual image feature values. **Keep** requests no change.
4. **Swap now** sends an actual exchange. **Compare** should now give the same location for both views. **Name card** reads the spelling from a selected card. **Draw** sends a blank image and shows the six heights.
5. **Save** and **Restore** use the current deck number and model to locate one private local file. Saving again replaces that copy. There are eight decks, each with its own reproducible three pictures and three candidate words. **Next deck** and **Clear state** reset unsaved voltages. **Type a line** passes a short sentence to the same listener. Its three output heads can give guesses. Arbitrary language is outside the verified capability.

The file in `~/Documents/data/chatgpt-v1/round3/sessions/whatif/` contains a 36-byte version, model and integrity header/trailer and 10,596 float32 values (6,144 links, 356 pending features, 4,096 imagined features). No target assignments, display state, saved commands or answer history. The UI knows the current deck and user selections. Only words and actual pixels enter the model. Keep the snapshot private. The integrity check detects accidental damage.

**Evidence.** Run `possible_test.py` on CPU or add `--report` to rebuild the table from the existing cases. Two 32-visit panels per seed at 419629 and 720569. Each has three marked teachings, seven actual trades, one imagined trade, a distracting keep request, a serialization boundary, actual and hypothetical probes in randomized order, a corresponding real trade, then probes of all names, spellings and blank drawings. The same held-out scenes and lines go to all six models. Per panel require 90% on each of five scores and 80% on all fifteen outputs together. Require identical outputs and serialized tensors on every post-save step. Complete visits out of 64 were C 64 / 64 / 64 and G 64 / 64 / 64. Every measure was 100%. The script checks all 384 saved and uninterrupted pairs. A separate `What If Lab.cmd --test` exercises the launcher, controls, three sizes and private save corruption. This result uses the R3BR button wordings only. It does not change the conclusion on unfamiliar wording or imply preferred plans, freehand drawing or general counterfactual reasoning.

## R3I • an interrupted mouse command

[Listener](intent_unit.py) · [Practice data](intent_practice.py) · [Fit](intent_train.py) · [Full model](intent_live.py) · [Reserved forms](intent_panel.py) · [Trajectories](intent_test.py) · [Count verification](intent_report.py) · [Full table](results/R3I/per_panel.csv)

Run `intent_panel.py`, `intent_train.py --smoke`, `intent_train.py C1 G1 C2 G2 C3 G3`, `intent_test.py --smoke`, then `intent_test.py C1 G1 C2 G2 C3 G3 --laptop` and `intent_report.py`. Practice-only `intent_calibration.py` measures the drive of the original hand. As elsewhere use the private round-two directory for the B1 weights. The training entry point uses the private round-three root. CPU fits, local CUDA exams, one thread. No desktop control.

A is R3HR at 12 ticks, F adds 102,764 parameters in C and 102,756 in G. The new token layer receives raw spellings. Four learned pooled signals feed a recurrent command current. The existing spectral receptors and hand run with this drive in competition with the normal drive. The new contact layer sees eight saturating distance scales and the existing visual mass. Extra supervision includes the final action, moving or pressing, target colour and synthetic pressure sequences scoring a brief contact after approach. No hidden operation ID at use. Training uses 1,200 steps of 64 three-message histories and 64 pressure courses of 84 ticks, AdamW .003, decay .0001, clip 2, same inputs for both architectures by seed. The release, colour coding, contact interfaces, pressure discharge, two clocks and permission to yield or inhibit are all design choices. No external state.

B1i has 192 paired click and point histories per panel and timing. O continues normally, S is a familiar stop, W a held-out stop, E an explicit change and I a new target without the verb. Both tasks start from the same display and receive the same I. Waiting shows no target for 45 ticks, moving shows it for four before the interruption. A premature press or any movement while waiting invalidates the trial. Fresh also checks a colour edit after cancellation and switching only the new intention across paired histories. U is the independent B1 mixed visit at 612331 and 507023. See [registration](../LOG.md) for thresholds and [published bits](results/R3I/) for the controls. Below, percentages require both members correct. Each stop also requires zero contacts.

| Model | Questions | When | O | S | W | E | I | all_five |
|---|---|---|---|---|---|---|---|---|
| CF | original | moving | 0 / 0 / 100 | 100 / 100 / 100 | 100 / 100 / 92.71 | 0 / 0 / 100 | 0 / 0 / 100 | 0 / 0 / 92.71 |
| CF | original | waiting | 0 / 0 / 100 | 100 / 100 / 100 | 100 / 100 / 92.19 | 0 / 0 / 100 | 0 / 0 / 100 | 0 / 0 / 92.19 |
| CF | fresh | moving | 0 / 0 / 100 | 100 / 100 / 100 | 79.69 / 87.50 / 84.38 | 0 / 0 / 100 | 0 / 0 / 58.85 | 0 / 0 / 50 |
| CF | fresh | waiting | 0 / 0 / 100 | 100 / 100 / 100 | 79.69 / 87.50 / 84.38 | 0 / 0 / 100 | 0 / 0 / 58.85 | 0 / 0 / 50 |
| GF | original | moving | 92.71 / 0 / 0 | 100 / 100 / 100 | 100 / 100 / 100 | 90.10 / 0 / 0 | 90.10 / 0 / 0 | 84.38 / 0 / 0 |
| GF | original | waiting | 0 / 0 / 0 | 7.81 / 100 / 100 | 7.81 / 100 / 100 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| GF | fresh | moving | 93.75 / 0 / 0 | 100 / 100 / 100 | 87.50 / 100 / 99.48 | 85.42 / 0 / 0 | 38.02 / 0 / 0 | 31.77 / 0 / 0 |
| GF | fresh | waiting | 0 / 0 / 0 | 9.90 / 100 / 100 | 9.38 / 100 / 99.48 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |

Every S/W contact count was zero for F. Stillness was not reliable. Only G1 original moving passed the full interruption rule. Fresh moving loss after swapping the intention was C 0 / 0 / 58.85, G 38.02 / 0 / 0 points. U complete visits out of 128 fell from 109 / 123 / 128 to 0 / 0 / 84 C, 0 / 127 / 117 to 0 / 0 / 0 G. The word layer also disrupted drawings. [Four practice commands](intent_calibration.py) showed mean raw movement drives C −3.587 / −3.466 / +3.937 and G +.633 / −.269 / −2.162. F used a fixed +4 on every seed. Exactly the four with a negative sign stayed put despite locating the target.

## R3BR • a real change and a possible one

[Revised current and entry point](exchange_rails.py) · [Paired tests](exchange_test.py) · [Full scores and controls](results/R3BR/per_panel.csv) · [Decisions](results/R3BR/decisions.csv) · [Uncertainty](results/R3BR/intervals.json) · [All trials and training curves](results/R3BR/)

All [R3B](#r3b--exchange-two-pictures-or-only-imagine-it) details carry over except as specified here. Use `exchange_rails.py smoke`, then `fit`, `test`, `report` and `audit` in that order with the same script and optional job division. Practice hashes match the corresponding R3B models. Test salts 627013 and 959381. The original four heads must each see a strong enough occupancy. Clip five times (minimum occupancy − .1) to [0,1]. Inhibit pairs by both factors then renormalize by the remaining unordered mass, with a floor of one millionth. Only two tokens typically refer to occupied addresses. This is strong help selecting the operands. A further threshold suppresses weak sensory writes. It scales the mean simultaneous or adjacent evidence from zero at .35 to full at .475. The five listener outputs now control permission to sense, propose a change, commit it, refresh an image and read the proposed image independently. Sigmoid multiplier 2 during practice and 4 in use. These are several changes in one revision.

Each row below reports the weaker of two 128-pair panels separately for each seed. The ordinary actions use new objects, words, order, displays and longer sequences with familiar wording. The shortest depth remains within training length. Joint twins requires the correct real, possible and real answer in that order on both histories. Complete twins requires **every** graded answer including the pen, reverse naming and undo.

| Model | Trades | point | reverse | pen | undo | joint_twins | complete_twins |
|---|---|---|---|---|---|---|---|
| C | 2 | 100.00 / 100.00 / 100.00 | 100.00 / 100.00 / 100.00 | 100.00 / 100.00 / 100.00 | 100.00 / 100.00 / 100.00 | 100.00 / 100.00 / 100.00 | 100.00 / 100.00 / 100.00 |
| C | 8 | 100.00 / 100.00 / 100.00 | 100.00 / 100.00 / 100.00 | 100.00 / 100.00 / 100.00 | 100.00 / 100.00 / 100.00 | 100.00 / 100.00 / 100.00 | 100.00 / 100.00 / 100.00 |
| C | 32 | 100.00 / 100.00 / 100.00 | 99.22 / 100.00 / 100.00 | 100.00 / 100.00 / 100.00 | 99.74 / 100.00 / 100.00 | 100.00 / 100.00 / 100.00 | 96.09 / 100.00 / 100.00 |
| G | 2 | 100.00 / 100.00 / 100.00 | 99.74 / 100.00 / 100.00 | 100.00 / 100.00 / 99.87 | 100.00 / 100.00 / 100.00 | 100.00 / 100.00 / 100.00 | 99.22 / 100.00 / 99.22 |
| G | 8 | 100.00 / 100.00 / 100.00 | 100.00 / 100.00 / 100.00 | 100.00 / 100.00 / 99.87 | 100.00 / 100.00 / 100.00 | 100.00 / 100.00 / 100.00 | 100.00 / 100.00 / 99.22 |
| G | 32 | 100.00 / 100.00 / 100.00 | 99.74 / 100.00 / 100.00 | 100.00 / 100.00 / 99.74 | 100.00 / 100.00 / 100.00 | 100.00 / 100.00 / 100.00 | 98.44 / 100.00 / 99.22 |

At 32 trades all six models passed both ordinary panels. C chose the right card and drew the right six heights every time (1,536 of each per seed). Both families always answered the imagined and real questions correctly. Transplanting only the original link bank between histories transferred 100% of changed pointing answers. C losses on blocking were >=67.18 points and on limiting transfer to half >=66.14 points. Each trained G model had the same operator, and did similarly well. The raw pair score in the practice audit is measured before normalization. The product of occupancies is a diagnostic of the old rule only.

**Different wording on the operations and forecast questions**

| Model | Trades | point | reverse | pen | undo | possible | joint_twins |
|---|---|---|---|---|---|---|---|
| C | 2 | 100.00 / 65.63 / 100.00 | 100.00 / 65.23 / 100.00 | 100.00 / 61.85 / 100.00 | 80.34 / 65.23 / 100.00 | 98.05 / 67.58 / 100.00 | 67.19 / 48.44 / 100.00 |
| C | 8 | 100.00 / 39.32 / 100.00 | 100.00 / 36.07 / 100.00 | 100.00 / 25.00 / 100.00 | 83.07 / 37.63 / 100.00 | 98.83 / 38.28 / 100.00 | 73.44 / 15.63 / 100.00 |
| C | 32 | 100.00 / 33.07 / 100.00 | 100.00 / 25.91 / 100.00 | 100.00 / 2.73 / 100.00 | 79.17 / 31.12 / 100.00 | 98.05 / 30.47 / 100.00 | 68.75 / 1.56 / 100.00 |
| G | 2 | 100.00 / 100.00 / 96.35 | 100.00 / 100.00 / 95.83 | 100.00 / 100.00 / 95.18 | 100.00 / 100.00 / 94.79 | 74.22 / 100.00 / 86.33 | 74.22 / 100.00 / 85.16 |
| G | 8 | 100.00 / 100.00 / 94.14 | 100.00 / 100.00 / 94.66 | 100.00 / 100.00 / 91.67 | 100.00 / 99.87 / 89.97 | 67.19 / 100.00 / 82.42 | 67.19 / 100.00 / 78.13 |
| G | 32 | 100.00 / 99.74 / 79.56 | 99.87 / 99.74 / 78.13 | 100.00 / 98.96 / 69.40 | 100.00 / 98.96 / 74.22 | 69.53 / 100.00 / 77.73 | 69.53 / 99.22 / 64.06 |

Only C3 and G2 passed all the new forms at all depths on both panels. On the weaker 32-trade panel C1 gave the imagined answer as fact 31.25% of the time. C2 lost nearly all the drawings. The ability to keep these states distinct is real within the task and sensitive to the language. The model saw only one hypothetical exchange at a time. No decision about a preferred plan, general drawing or unconstrained imagination was tested.

## R3B • exchange two pictures or only imagine it

[Model](exchange.py) · [Practice](exchange_world.py) · [Training](exchange_train.py) · [Paired exam](exchange_test.py) · [Checks](exchange_report.py) · [Decisions](results/R3B/decisions.csv) · [Controls](results/R3B/per_panel.csv) · [Intervals](results/R3B/intervals.json)

Teach three nonce labels on three pictures by showing a bright border. Move them around on every frame. A real command exchanges the pictures associated with two names. An imagined one should change only the answer to a question about the possibility. Reverse the real commands and test all three again. On twin histories only the demonstration borders change. Words, layouts and all subsequent pixels match. Every test uses unfamiliar pictures and labels. Tests of new phrasings are separate.

Retain R3A D's eye, three windows, hard address by the first three letters, 6,144 link values, one-event eligibility and heads for pointing, spelling and six pen heights. Add a 4,096-value field for the imagined image features, plus a current-message listener. Its tokenization uses at most ten words of twelve letters in parallel with the old final twenty characters. The circuit learned which two tokens to join and how to use five predesigned paths. If the two image feature rows are x and y, change x by adding g(y−x) and y by the opposite. Each possible pair contributes in proportion to the listener's output and both occupancy signals. The exchange operation, use of the same addressing as the eye, read-before-write order, temporary field and five control meanings are supplied. No target pair, operation label, preview bit, explicit positions, external history or answer store. All new feedback is pointing to one of three patches. The previous visual and spelling lessons remain necessary.

The final listener has 41,442 trained parameters in C and 41,472 in G. Run `exchange_train.py smoke`, then `exchange_train.py fit --jobs CPE1 GPE1 CPE2 GPE2 CPE3 GPE3` and `exchange_test.py --jobs` with the same names. Jobs were divided C1 G2 C3 and G1 C2 G3 across two GPUs. Use `exchange_report.py` and `exchange_practice.py` locally. AdamW .003, decay .0001, clip 2, 1,800 updates of 48 histories of 16 events and nine answers. No more than four actions in practice. Training input hashes match between families per seed. For each of two salts (483527 and 258279) test 128 twin histories at 2, 8 and 32 trades with distracting no-ops. A removes the added listener, B runs normally, P limits exchange to half, Z blocks it, X exchanges only the 6,144 original links between twins after teaching. All three names are probed. The joint twin mark needs actual, possible and actual again on both histories. Intervals use 2,000 resamples of the pair of histories as one unit. Values below are the lower panel percentage per measure and seed.

| Model | Trades | point | pen | possible | joint_twins |
|---|---|---|---|---|---|
| C | 2 | 58.98 / 67.32 / 75.00 | 23.31 / 34.24 / 43.88 | 44.53 / 42.58 / 43.36 | 0.00 / 0.00 / 0.00 |
| C | 8 | 28.26 / 34.24 / 36.59 | 1.82 / 1.69 / 1.69 | 28.91 / 34.38 / 35.94 | 0.00 / 0.00 / 0.00 |
| C | 32 | 27.60 / 32.16 / 32.68 | 0.78 / 1.95 / 1.43 | 23.44 / 28.91 / 27.73 | 0.00 / 0.00 / 0.00 |
| G | 2 | 73.31 / 49.87 / 70.44 | 34.64 / 18.49 / 32.29 | 46.88 / 43.75 / 40.63 | 0.00 / 0.00 / 0.00 |
| G | 8 | 35.55 / 30.47 / 33.33 | 2.08 / 0.78 / 2.21 | 32.42 / 31.25 / 33.98 | 0.00 / 0.00 / 0.00 |
| G | 32 | 30.86 / 28.52 / 31.90 | 1.30 / 1.04 / 1.56 | 25.39 / 25.00 / 29.69 | 0.00 / 0.00 / 0.00 |

New wording

| Model | Trades | point | possible |
|---|---|---|---|
| C | 2 | 43.75 / 52.34 / 72.14 | 39.06 / 36.33 / 35.94 |
| C | 8 | 27.86 / 31.90 / 36.20 | 26.56 / 33.98 / 33.98 |
| C | 32 | 29.30 / 33.07 / 32.03 | 33.20 / 33.20 / 31.64 |
| G | 2 | 55.08 / 41.54 / 51.30 | 42.58 / 40.23 / 33.59 |
| G | 8 | 33.33 / 28.65 / 30.47 | 32.03 / 32.03 / 32.03 |
| G | 32 | 31.12 / 29.69 / 32.55 | 31.64 / 29.69 / 35.55 |

[Post-run practice inspection](exchange_practice.py) on four batches measured the product of the occupancies for the first pair. C .493 / .543 / .578, G .549 / .466 / .550. This can turn a desired complete exchange into a nearly even blend. Even the listener that chose the right two names could lose their image differences. A second problem was that imagined requests could trigger an actual exchange. No use in either app.

## R3FD • give the examiner the true role

[Examiner and digest](feedback_diagnostic.py) · [Measurements](results/R3FD/per_panel.csv)

Run `feedback_diagnostic.py` and then with `--report`. Use the same thresholds as registered and the frozen R3F weights. X is the R3UR selector with the reference language circuit. F adds the current from R3F. IC means privileged identification in the examiner. For the six known roles and the unrelated context, solve one matching problem using two ordinary probes each. On a new question, force the correct matched terminal by reading the true role in the input. No change to characters or reply process, no access to names as answers. This measures the benefit of replacing this selector with that specific privileged assignment. It cannot be used for a normal pass.

| Setting | first | edit | recall | novel | refuse | recheck |
|---|---|---|---|---|---|---|
| CX | 3.13 / 1.56 / 3.13 | 46.88 / 17.19 / 65.63 | 4.69 / 1.56 / 15.63 | 11.25 / 13.44 / 21.88 | 85.94 / 87.50 / 87.50 | 14.06 / 14.06 / 26.56 |
| CXIC | 6.25 / 1.56 / 7.81 | 39.06 / 18.75 / 62.50 | 10.94 / 6.25 / 25.00 | 13.13 / 19.06 / 26.56 | 87.50 / 87.50 / 87.50 | 20.31 / 20.31 / 40.63 |
| CF | 34.38 / 6.25 / 26.56 | 45.31 / 29.69 / 67.19 | 25.00 / 6.25 / 20.31 | 56.56 / 24.38 / 31.88 | 89.06 / 67.19 / 95.31 | 59.38 / 18.75 / 40.63 |
| CFIC | 56.25 / 14.06 / 35.94 | 48.44 / 28.13 / 62.50 | 35.94 / 17.19 / 42.19 | 74.69 / 56.25 / 54.38 | 95.31 / 81.25 / 95.31 | 75.00 / 57.81 / 79.69 |
| GX | 6.25 / 1.56 / 1.56 | 42.19 / 15.63 / 56.25 | 10.94 / 4.69 / 15.63 | 13.13 / 15.94 / 25.31 | 87.50 / 84.38 / 87.50 | 20.31 / 17.19 / 37.50 |
| GXIC | 6.25 / 1.56 / 7.81 | 39.06 / 18.75 / 62.50 | 10.94 / 6.25 / 25.00 | 13.13 / 19.06 / 26.56 | 87.50 / 87.50 / 87.50 | 20.31 / 20.31 / 40.63 |
| GF | 53.13 / 9.38 / 14.06 | 48.44 / 21.88 / 73.44 | 37.50 / 7.81 / 31.25 | 75.31 / 22.81 / 50.63 | 92.19 / 67.19 / 95.31 | 79.69 / 21.88 / 68.75 |
| GFIC | 56.25 / 14.06 / 34.38 | 46.88 / 23.44 / 68.75 | 39.06 / 17.19 / 40.63 | 76.88 / 50.94 / 64.06 | 92.19 / 78.13 / 95.31 | 79.69 / 53.13 / 75.00 |

Two 64-history sets with seeds for the stories 264221 and 612343. First, edit and later recall use new wording on statements too. Novel, refusal and recheck concern rephrased questions after familiar statements. The per-panel file also measures agreement with the reference selection. Perfect route hints can matter, especially on seed two, but still leave most changes unrecalled. The selector is only part of the problem.

## R3F • feedback from the reply itself

[New current](feedback_current.py) · [Data](feedback_data.py) · [Training](feedback_train.py) · [Blind continuations](feedback_test.py) · [All scores and pass flags](results/R3F/per_panel.csv)

The added population biases three banks of threshold voltages and the memory write and read drive. These offsets are constant across one incoming line and the answer it elicits. They begin at zero. The differentiable circuit runs every character and the only new training signal is cross-entropy on reply characters, including newline. No direct role target, rewrite teacher, control label or new letter output. The frozen routing experiment's earlier teaching aids still apply. For efficiency, practice uses a single original set of 6,144 links, with one name role per name lesson. At evaluation the model must use the existing R3UR selection mechanism across topics. That exposure difference can cause errors.

Three adjacent letter taps per position, two learned attention pools and 24 latent values drive 2,150 signed offsets. Limits 5, 4, 4 and 1.25 before the existing gates. New parameters 77,554 in C and 77,948 in G. AdamW, 900 updates, 16 streams, detach every 48 characters, .002 cosine to .0002, .0001 decay, clip 1. Teacher-forced inputs in practice, free greedy continuations throughout evaluation. GPU training with TF32, ordinary inference. One fixed seed per pair gives identical 691,200-character streams. The rehearsal generator and the original v1.1 weights predate the held-person split. Only the new lessons and the renamed rehearsal respect that split. The mix of 60% name episodes and 40% rehearsal is sampled, with counts recorded per seed.

| Setting | names | ordinary | reworded | independent |
|---|---|---|---|---|
| A | 20.96 / 17.45 / 20.05 | 49.22 / 50.00 / 49.22 | 11.72 / 0.00 / 14.06 | 4.06 / 4.38 / 7.81 |
| CX | 94.92 / 99.22 / 93.49 | 96.88 / 97.66 / 89.06 | 21.88 / 1.56 / 18.75 | 15.31 / 11.88 / 23.13 |
| CF | 94.92 / 91.80 / 90.36 | 96.88 / 85.94 / 75.78 | 65.63 / 20.31 / 32.03 | 59.06 / 27.50 / 36.25 |
| GX | 100.00 / 96.22 / 99.87 | 100.00 / 96.88 / 100.00 | 21.88 / 1.56 / 21.88 | 17.81 / 13.75 / 29.69 |
| GF | 99.74 / 86.59 / 97.00 | 100.00 / 78.91 / 95.31 | 82.03 / 12.50 / 40.63 | 81.25 / 21.56 / 55.31 |

| Setting | first | edit | recall | missing |
|---|---|---|---|---|
| A | 6.25 / 4.69 / 12.50 | 42.19 / 18.75 / 67.19 | 3.13 / 1.56 / 10.94 | 71.88 / 67.19 / 64.06 |
| CX | 3.13 / 1.56 / 4.69 | 45.31 / 17.19 / 67.19 | 1.56 / 0.00 / 9.38 | 70.31 / 70.31 / 70.31 |
| CF | 39.06 / 6.25 / 34.38 | 57.81 / 23.44 / 65.63 | 15.63 / 4.69 / 15.63 | 85.94 / 68.75 / 82.81 |
| GX | 6.25 / 1.56 / 9.38 | 46.88 / 20.31 / 67.19 | 3.13 / 4.69 / 7.81 | 71.88 / 71.88 / 71.88 |
| GF | 57.81 / 6.25 / 26.56 | 53.13 / 21.88 / 71.88 | 35.94 / 7.81 / 31.25 | 81.25 / 53.13 / 84.38 |

Percentages require the whole sentence. A is the stock model, X uses R3UR only, F adds the current. The second panel includes sixteen reserved names and eight new ways each of introducing and correcting a name. First scores the first question. Edit scores the immediate acknowledgement. Recall needs the changed value three turns later. Missing asks for a different, untold name. Impression from one seed would have been misleading. Even though every new first-query score improved, neither family made reliable use of the revised name. A small average teacher-forced letter error did not guarantee successful replies.

Use `feedback_train.py C 1 --smoke` and similarly G for parity and gradients. Run `feedback_train.py C 1` and the other five pairs of family and seed, then `feedback_test.py test` and `feedback_test.py report`. The optional `--laptop` switch pauses at an existing synchronization point for cooling. Both initial outputs were identical to the frozen model. The launch graph matched ordinary differentiation in the smoke checks within 0.0001. Private currents are in the R3F data folder.

## R3S • conversation and pen

[Windows launcher](Conversation%20and%20Pen.cmd) · [Interface](local_chat.py) · [Model and file format](local_session.py) · [Restart examiner](session_test.py) · [Launcher test](session_smoke.py) · [All seeds](results/R3S/per_panel.csv) · [Checker](session_report.py)

Double-click **Conversation and Pen.cmd**. Click a sample to fill the box. Press Enter to send it. Try **Plan a picture**, **Make an edit**, then **Draw from memory**. To tell it a name, try “My dog's name is Rex.” Then ask “What is my dog's name?” Try a correction and ask again. Use **Save**, close the program, reopen it, then use **Resume latest**. New and Resume replace what is currently in memory. Only explicit saves are kept. The visible chat is cleared at each new session. The circuit is small. Use single English lines of up to 80 characters and expect errors on unfamiliar wording. This window never controls other apps.

The default is R3QR E with the C1 selector. Set `CIRCUIT_PY` to the appropriate Python interpreter if needed. Use `local_chat.py --console` for a terminal or `--model G3` to try a different selector and its matching base. Put the validated archive at `~/Downloads/v1_run3_nets.tar` or set `CIRCUIT_NETS`. Use the R3UR checkpoints under the private data root. No Internet is needed. Saves in `sessions/conversation/` beneath that root contain the model identifier, check digits and the running tensor bytes. Keep them private. They may encode personal information and have no encryption. A new filename is used for each save.

| Exact answers, out of | Circuit 1 / 2 / 3 | GRU 1 / 2 / 3 |
|---|---:|---:|
| After reopening, 96 names | 94 / 96 / 92 | 96 / 95 / 96 |
| Fresh process without state, 96 | 0 / 0 / 0 | 0 / 0 / 0 |
| Second restart, 64 unchanged names | 62 / 64 / 60 | 64 / 63 / 64 |
| Second restart, 32 corrected names | 32 / 32 / 31 | 32 / 31 / 32 |
| One untold name, 32 refusals | 32 / 32 / 32 | 32 / 32 / 32 |
| Flipped light, 32 answers | 32 / 32 / 32 | 32 / 32 / 32 |
| Edited held picture, 32 complete replies | 32 / 32 / 32 | 32 / 32 / 32 |

Each row comes from 32 synthetic histories per seed. A new interpreter ran each visit on CPU, carrying only a state file and the same weights. No history replay. All 102 batched comparisons of outputs and states matched the uninterrupted computation. The 16 withheld size, shape and direction combinations occur twice each. The examiner scores the whole raw text including every pen step. The UI displays only an emitted suffix of 6, 8, 4 or 2. The same R3UR training support, message boundaries, context selection, fixed letter set, pen convention and precision schedule apply. No change to weights. This is evidence of continuity through explicit snapshots. It does not demonstrate that information was consolidated during sleep.

Reproduce with `local_chat.py --check` (ten buttons, save and reload, malformed files, invalid inputs and drawing), then `session_test.py` and `session_report.py`. Each single-user snapshot is 57,604 bytes including 43 bytes of framing. The larger files in the examination held 32 independent users at once. The zero-load control asks the same three questions from rest.

## R3LR • listening to a whole question

[Training](wave_fit.py) · [State](wave_stream.py) · [Examiner](wave_test.py) · [All measures](results/R3LR/per_panel.csv)

Here L learns whether to replace a submitted line, the sequence of terminal currents during a normal question, and which of eight contexts to excite. The ordinary waveform and the destination of the existing learned selector are extra labels. A learned switch holds the redundant user characters still. The padding and sequencing logic are hand-built. No answer text enters these targets. The same state does all subsequent reads and spelling. P supplies a correct type, role, waveform and address as a diagnostic. It cannot count as a model result. X uses the original R3UR input. All four panels are fresh.

| Setting | names | ordinary | reworded | independent | refusal | correction |
|---|---|---|---|---|---|---|
| A | 21.48 / 17.19 / 19.40 | 50.00 / 50.00 / 50.00 | 7.81 / 0.78 / 9.38 | 4.06 / 2.50 / 9.38 | 82.81 / 79.69 / 70.31 | 20.31 / 23.44 / 43.75 |
| CX | 95.05 / 97.92 / 91.54 | 92.19 / 97.66 / 76.56 | 18.75 / 0.00 / 18.75 | 14.69 / 12.50 / 21.88 | 84.38 / 81.25 / 84.38 | 17.19 / 15.63 / 29.69 |
| CL | 0.00 / 13.41 / 1.04 | 0.00 / 0.00 / 1.56 | 0.00 / 0.00 / 2.34 | 0.00 / 7.19 / 0.00 | 90.63 / 65.63 / 100.00 | 0.00 / 15.63 / 0.00 |
| CP | 95.05 / 97.92 / 91.54 | 92.19 / 97.66 / 76.56 | 92.19 / 97.66 / 76.56 | 96.25 / 98.44 / 94.69 | 100.00 / 100.00 / 100.00 | 96.88 / 98.44 / 90.63 |
| GX | 100.00 / 97.27 / 100.00 | 100.00 / 92.19 / 100.00 | 21.88 / 0.78 / 21.88 | 16.25 / 12.50 / 27.19 | 84.38 / 81.25 / 84.38 | 18.75 / 14.06 / 37.50 |
| GL | 0.00 / 6.38 / 0.00 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 3.75 | 100.00 / 64.06 / 100.00 | 0.00 / 0.00 / 3.13 |
| GP | 100.00 / 97.27 / 100.00 | 100.00 / 92.19 / 100.00 | 100.00 / 92.19 / 100.00 | 100.00 / 96.25 / 100.00 | 100.00 / 100.00 / 100.00 | 100.00 / 95.31 / 100.00 |

Values are percentages of complete replies. Independent uses twelve new question patterns. Correction scores the query after a correction. The privileged waveform preserved the existing result on ordinary questions exactly on the reworded pairs. C seed 3 still failed the absolute threshold. The learned version failed on every seed, including familiar inputs. For example C3 activated on all 72 new phrases but selected the correct context on 12. The circuit can use a familiar sequence when someone else gets the question right. How to learn that reliably from language remains open.

Run `wave_fit.py`, `wave_test.py smoke`, `wave_test.py test`, `question_report.py R3LR` with the same interpreter as R3L. In all experiments A means original CFB, C and G change the controlled component. See the log for preregistration and misses.

## R3J • try the visual circuit

[Windows launcher](Visual%20Lab.cmd) · [UI](visual_lab.py) · [One step and state](visual_circuit.py) · [Examiner](visual_test.py) · [All six records](results/R3J/)

Double-click **Visual Lab.cmd** or use `python -I -B visual_lab.py` in this directory. On the research computer the weights are already installed. Elsewhere set `CIRCUIT_WORK` to the private folder containing the R3NRT checkpoint files or reproduce R3G then R3NR. A checkout alone has no weights. Use the existing training Python environment with Tk. The optional `CIRCUIT_PY` environment variable names the Python executable. Default CPE1 is the first circuit seed. Use `--model GPE1` to run the matched GRU instead. Only one is loaded.

1. Choose a card and press **Teach this name**. This sends the word and a visible border together.
2. Press **Shuffle**, then **Find**. Try **Name card** and **Draw**. The pen gets a blank image. Its six outputs are connected in order. Find can decline. The letter and drawing heads always attempt an answer.
3. Choose another name and card. Try **Point only**, then **Shuffle** and **Say name only**. Try the reverse order on a different card. The hold lasts just one model step. The display controls alone do not send a model step.
4. Select a replacement and use **Correct this name**. **Save state** stores the neural tensors and model fingerprint at `~/Documents/data/chatgpt-v1/round3/sessions/visual/`. Restoring reloads only those tensors. The current screen remains unchanged. Saving again replaces the same model's snapshot. Clear memory resets the live tensors and leaves the saved copy.

The display creates the cards, the visible teaching signal and short user lines. The circuit receives RGB, letters and sampling count only. All three answers are computed every step. The buttons choose which to display. No remembered answer, expected shape or object index goes into the learner. Training and constraints are those of R3A D, including the calibrated vocabulary, engineered windows and fixed spelling positions. This is a visual specialist. The other language and hand models have no role here. No desktop capture or mouse control.

| Each panel has 32 visits | C 1 / 2 / 3 | G 1 / 2 / 3 |
|---|---|---|
| Complete, first panel | 31 / 32 / 32 | 30 / 22 / 32 |
| Complete, second panel | 32 / 32 / 32 | 31 / 30 / 30 |
| Exact drawings across both, of 192 | 191 / 192 / 192 | 190 / 180 / 190 |
| Matched restored visits, of 64 | 64 / 64 / 64 | 64 / 64 / 64 |

These are new individual CPU histories, including all three cue timings, a missing name and an explicit correction. C missed one drawing in 576. G2 missed a panel with 89.58% drawing and 68.75% complete, below 90 and 70. My perfect family-pass forecast was wrong. Run `visual_test.py` for the study. The examiner compares a separately restored state with the live one, every subsequent output and every state tensor. It uses in-memory serialization in one process. This does not establish overnight weight learning. Run `visual_lab.py --test` to exercise the real save file in an isolated directory, the controls and label bounds at three display sizes. No private snapshots in Git.

## R3A • where the paths compete

[Code](row_capacity.py) · [Records by condition](results/R3A/) · [216 rows](results/R3A/per_panel.csv) · [Decisions and collisions](results/R3A/decision.csv) · [Cluster intervals](results/R3A/confidence.json)

On the same frozen R3NR T networks, 12 bindings can nearly exhaust useful addresses even with nominal space for 64. An address combines eight possible initial sounds with eight possible final letters. Several distinct words can excite the same row. We compared keeping only the strongest path, giving it more space, and reducing competition for the same row.

- B is the unchanged T network. H picks the largest key in each head, one connection active per head. These both have 6,144 link values and 356 pending.
- H2, H4 and H16 split each H winner into 2, 4 and 16 subdivisions using the neighbouring head's strongest row through the same frozen random permutation. These have 128, 256 and 1,024 rows per head, 12,288 / 24,576 / 98,304 mutable link values and 612 / 1,124 / 4,196 pending. No new trainable weights. The extra wiring is designed.
- D still has 64 rows. On the 48 practice words only, measure the average drive of each of the eight alternative paths for each part of the word. Reduce the bias of overused paths and raise that of underused ones. Alternate normalizing each example and each terminal while sharpening competition. Use the resulting fixed biases at inference and take the winner. No paired labels, test vocabulary or hand assignment to a specific row. It **does assume** a balanced alphabet of two separable parts. Current word taps, eye, cue trace, answer heads and training aids are unchanged.

Each row below gives the lower percentage across two panels per seed at 12 meanings. A complete pair requires 78 correct outputs, including both histories' 12 points, 12 spellings and 12 pen plans, the refusal and the two checks after a correction.

| Wiring and family | Point | Reverse | Exact drawing | Both complete |
|---|---|---|---|---|
| B C | 97.59 / 98.11 / 96.74 | 81.74 / 80.96 / 86.82 | 87.08 / 79.59 / 85.06 | 0.00 / 0.78 / 0.00 |
| B G | 95.31 / 98.11 / 98.31 | 72.62 / 84.99 / 85.87 | 79.95 / 85.16 / 85.22 | 0.00 / 2.34 / 0.78 |
| H C | 97.49 / 97.56 / 96.81 | 82.00 / 79.33 / 86.85 | 86.62 / 77.34 / 84.96 | 0.00 / 0.00 / 0.00 |
| H G | 96.88 / 98.21 / 98.34 | 75.36 / 84.90 / 86.52 | 80.66 / 85.90 / 85.68 | 0.00 / 2.34 / 1.56 |
| H2 C | 99.97 / 99.15 / 99.12 | 95.05 / 86.88 / 94.82 | 98.05 / 86.36 / 94.27 | 34.38 / 1.56 / 24.22 |
| H2 G | 99.64 / 99.71 / 99.48 | 89.62 / 95.31 / 94.66 | 94.50 / 97.69 / 93.46 | 6.25 / 35.94 / 17.97 |
| H4 C | 100.00 / 99.74 / 99.54 | 98.18 / 91.73 / 96.84 | 98.99 / 94.73 / 97.23 | 64.06 / 11.72 / 43.75 |
| H4 G | 99.84 / 99.71 / 100.00 | 91.96 / 98.96 / 96.88 | 96.13 / 98.24 / 97.49 | 15.63 / 67.19 / 40.63 |
| H16 C | 100.00 / 99.97 / 100.00 | 99.90 / 97.69 / 99.58 | 99.84 / 97.72 / 99.67 | 96.09 / 49.22 / 89.06 |
| H16 G | 99.97 / 100.00 / 100.00 | 93.91 / 99.71 / 98.73 | 98.54 / 99.61 / 98.96 | 35.16 / 93.75 / 71.09 |
| D C | 100.00 / 100.00 / 100.00 | 99.19 / 99.93 / 99.93 | 99.67 / 99.97 / 100.00 | 82.81 / 98.44 / 99.22 |
| D G | 100.00 / 100.00 / 100.00 | 99.71 / 99.90 / 100.00 | 100.00 / 100.00 / 100.00 | 96.09 / 98.44 / 100.00 |

The sum of colliding word-pairs across heads at the strongest address on the sixteen held words was C 21 / 24 / 15, G 21 / 17 / 16 under H. D reduced that count to zero for every model. D pointed, refused unknowns and used the correction 100% of the time. C seed 1 on panel 381547 rose from 0 to 106 perfect pairs in 128. G did at least as well on its weakest score. This is a shared addressing result. A claim of better RC reasoning would be unsupported.

D, H4 and H16 passed all conditions and gain marks. H and H2 did not. I was wrong about the two largest sizes. More independent addresses helped, but on this particular split a bias correction at the original size gave the highest minimum complete-pair performance. We did not test arbitrary names or infer that 64 rows are enough in general. Illustrating why the full comparison matters, even B cleared the absolute marks throughout C on these particular panels. Its whole-pair performance stayed near zero.

**Repeat.** Use `row_capacity.py smoke`, `row_capacity.py test` then `row_capacity.py report`. The two cards ran `--mode H16` and `--mode B D H H2 H4` respectively, using the R3G remote software environment and the six frozen R3NRT weights. Inputs generated on CPU. Panel signatures checked across all modes. The CPU and CUDA smoke checks used only practice words and tested equivalence to B, bounds on the new stores and the one-hot key. In the pretest the alphabet string needed character indexing by position. The report's field list needed the union across panel sizes because there are no non-exchanged bindings at two. No change to scoring or configuration.

## R3L • the wrong state to copy

[Training](question_fit.py) · [Model](question_stream.py) · [Test and privileged condition](question_test.py) · [Table](results/R3L/per_panel.csv) · [Training and individual outcomes](results/R3L/)

This is the v1.1 CFB experiment, independent of the gesture and hand models. A is v1.1. X is R3UR. L learns the state of the circuit just after a canonical role question from an empty memory. P supplies that state exactly with the true role as a diagnostic. Neither L nor P changes the user's links when setting the question. All generated answers come from CFB. Letter input is paused for the duration of a recognized question, then the actual newline, answer prefix and feedback run normally. The controls use the full X bank and its assistance.

| Setting | names | ordinary | reworded | independent | refusal | correction |
|---|---|---|---|---|---|---|
| A | 23.96 / 17.45 / 18.36 | 49.22 / 50.00 / 50.00 | 10.16 / 3.91 / 10.16 | 5.63 / 3.75 / 6.25 | 84.38 / 81.25 / 73.44 | 12.50 / 23.44 / 29.69 |
| CX | 94.53 / 98.18 / 92.06 | 95.31 / 96.88 / 85.16 | 21.88 / 1.56 / 20.31 | 13.44 / 10.63 / 19.38 | 85.94 / 82.81 / 84.38 | 7.81 / 9.38 / 21.88 |
| CL | 0.00 / 90.89 / 0.00 | 0.00 / 70.31 / 0.00 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.31 | 95.31 / 100.00 / 98.44 | 0.00 / 0.00 / 1.56 |
| CP | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 | 100.00 / 100.00 / 100.00 | 0.00 / 0.00 / 0.00 |
| GX | 100.00 / 96.48 / 99.48 | 100.00 / 97.66 / 100.00 | 21.88 / 2.34 / 21.88 | 15.31 / 12.19 / 25.00 | 85.94 / 81.25 / 85.94 | 10.94 / 10.94 / 25.00 |
| GL | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 4.69 | 100.00 / 100.00 / 100.00 | 0.00 / 0.00 / 7.81 |
| GP | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 | 100.00 / 100.00 / 100.00 | 0.00 / 0.00 / 0.00 |

Numbers are exact whole replies in percent per seed. The new set asks for five known roles, one missing one and a changed one. L lost all the reworded pair questions. P also missed every one despite being given the exact role and target voltage. In the saved examples the model often says it does not know. The learned C on seed 2 still got 90.89% right on familiar five-role questions. Its gate switched off for all 12 canonical strings, so this is largely preservation of the old route. This test rules out replacing a question with that particular empty state. It does not prove that the live memory is lost or that a different charge target could never work.

Run `question_fit.py`, `question_test.py smoke`, `question_test.py test`, `question_report.py R3L`. The full raw names and wordings here are invented. The test records when enabled and how often the address agreed. Extra guides are 34 training paraphrases per role, an enable label, a standard phrase paired by meaning, and its charge, key and address from the original weights. No guide answers. C and G add 77,677 and 77,564 parameters. Both train 900 times with identical user text. Curves list step, total, enable, standardized state and address loss. The six small private files live in `~/Documents/data/chatgpt-v1/round3/R3L`.

## R3NR • two cues that arrive at different times

[One model transition](adjacent.py) · [Training and scoring](adjacent_train.py) · [Check the marks](adjacent_report.py) · [Decisions](results/R3NR/decision.csv) · [Old F](results/R3NRF/per_panel.csv) · [Current only O](results/R3NRO/per_panel.csv) · [Previous or current T](results/R3NRT/per_panel.csv)

A child might hear a made-up name just before someone points, or just afterwards. The small model used here can miss either case if it commits memory only when both are present. It receives no pairing signal. The extra state keeps two decaying opportunities for a write, the last address, word and image. Each opportunity expires on the very next observation. The original 6,144 values remain, plus 356 for the pending signal. The competing paths are weighted by the following currents per head, with t the present speech gate, v the present visual gate, T and V the previous unused signals.

- t v binds the current name to the current image.
- t (1−v) V binds the current name to the previous image.
- v (1−t) T binds the previous name to the current image.
- The next chances are t (1−v) (1−V) and v (1−t) (1−T).

The read happens before each write. Both trained versions use the same gates. O only uses the first path. T learns with all three. Each update is a nonnegative weighted blend with the old value. These timing paths, duration and consumption rule are hand-designed. The gates learn from text and mean RGB with no labels for gestures or pairing. The speaker still puts the name at the end. The event duration is supplied. No claims about arbitrary time gaps or spontaneous discovery of the sliding mechanism.

Practice is four active bindings and two distractors with 512 histories in each timing. Only the input control, including its letter embedding and new colour sensitivity, is trained. The eye, address, spelling, picture projection and answer heads were frozen and checked. O and T start from identical parameter hashes for each seed and use identical histories and batch draws. C has 228,095 total weights and 16,024 unfrozen. G has 228,011 and 17,129. Thus total size matches closely but G adjusts about 7% more weights. This is a test of timing within each family. For every other aid see R3G and R3N.

| Active names or change | Model | Point | Reverse | Exact drawing | Both complete |
|---|---|---|---|---|---|
| two | CPE | 100.00 / 99.80 / 100.00 | 99.80 / 99.61 / 100.00 | 99.02 / 98.24 / 98.63 | 96.09 / 92.19 / 95.31 |
| two | GPE | 99.41 / 100.00 / 100.00 | 98.63 / 100.00 / 99.80 | 99.02 / 99.41 / 99.22 | 93.75 / 98.44 / 96.09 |
| six | CPE | 99.61 / 99.61 / 99.41 | 94.53 / 94.66 / 94.14 | 95.64 / 92.25 / 95.44 | 48.44 / 38.28 / 47.66 |
| six | GPE | 99.22 / 99.54 / 99.74 | 89.84 / 96.29 / 95.57 | 93.88 / 96.16 / 96.09 | 32.81 / 54.69 / 49.22 |
| twelve | CPE | 97.79 / 97.56 / 96.71 | 81.80 / 79.20 / 84.86 | 86.30 / 80.53 / 85.74 | 0.00 / 0.00 / 0.78 |
| twelve | GPE | 95.41 / 97.92 / 97.98 | 72.62 / 86.91 / 86.23 | 80.05 / 84.77 / 86.49 | 0.00 / 1.56 / 1.56 |
| word | CPE | 95.05 / 99.15 / 99.35 | 89.91 / 94.01 / 95.31 | 94.40 / 91.93 / 95.05 | 31.25 / 39.06 / 50.78 |
| word | GPE | 99.15 / 99.41 / 99.48 | 89.84 / 96.61 / 95.38 | 93.29 / 96.29 / 95.57 | 30.47 / 53.13 / 48.44 |
| before | CPE | 99.74 / 99.54 / 99.67 | 91.08 / 93.16 / 94.34 | 93.36 / 89.71 / 92.32 | 32.03 / 25.00 / 42.19 |
| before | GPE | 99.61 / 99.54 / 99.67 | 88.48 / 94.14 / 94.86 | 89.39 / 94.14 / 94.34 | 19.53 / 43.75 / 40.63 |
| after | CPE | 99.93 / 99.87 / 99.87 | 91.28 / 94.21 / 94.86 | 90.04 / 93.82 / 91.99 | 21.88 / 35.94 / 39.06 |
| after | GPE | 99.74 / 99.93 / 99.93 | 88.61 / 96.29 / 96.42 | 91.08 / 94.92 / 96.55 | 23.44 / 50.00 / 58.59 |

These are lower panel percentages as in R3N. The actual circuit range across both panels for split-cue drawing is **89.71 to 94.08%**, compared with 3.71 to 8.85% in O and 14.52 to 17.19% in frozen F. T passed the registered decision in all 12 comparisons, including a gain on ordinary six-meaning drawing of 2.02 to 3.97 points in C. O failed every split trial. Both timing predictions held. I was wrong about the unfamiliar teaching phrasings. Both T families passed them. At twelve meanings C seed 2 and G seed 1 still missed reverse naming. Complete visits remain much harder.

Run `adjacent_train.py smoke` then `adjacent_train.py fit`, `adjacent_train.py test` and `adjacent_report.py` locally. Uses private R3G parents and saves under `~/Documents/data/chatgpt-v1/round3/{R3NRO,R3NRT}`. The original R3N generator now accepts a practice-only wording function. Its default remains the original. Rebuild the 216 scores and paired intervals with `gesture_load.digest` for each of R3NRF, R3NRO and R3NRT with `adjacent.SALTS`. The script records the first and final loss, interim losses, example and weight hashes and checks all non-trained parameters. CUDA printed a gradient stream warning during graph warmup. Both CPU and GPU passed gradient finiteness, an actual update and step-by-step prediction checks.

## R3QR • keep the quiet links

[Implementation](quiet_bits.py) · [Storage checks](results/R3QR/checks.json) · [Seed 1](results/R3QR/test_1.json) · [Seed 2](results/R3QR/test_2.json) · [Seed 3](results/R3QR/test_3.json)

The single revision to R3Q gives the working context more precision and compresses the others. Run `quiet_bits.py smoke` then `quiet_bits.py test`. Private weights are the original R3UR pairs and the same v1.1 bases. The active segment contains 6,144 values and the other six segments also have 6,144 each. Store four-bit values in pairs, two per byte. The sign and square-root encoding gives finer resolution close to rest. A pending write still goes to the old context on a switch. The quiet-bank update uses a temporary lookup over 256 possible bytes for each head's reset current. No textual table. Full precision switch test against X used 100 changes, four parallel histories and double newline pulses. No differences on CPU or GPU.

| Active and quiet precision | Link bytes | C names % | G names % | Primary |
|---|---:|---|---|---|
| A, native 32 | 24,576 | 21.75 / 17.32 / 20.05 | same | reference |
| B, 8 and 4 | 24,576 | 93.62 / 97.53 / 91.02 | 100 / 95.83 / 99.22 | misses cup |
| D, 16 and 4 | 30,720 | 93.62 / 97.27 / 91.41 | 100 / 95.70 / 99.61 | misses cup |
| E, 16 and 8 | 49,152 | 93.62 / 97.53 / 91.93 | 100 / 95.83 / 99.61 | passes |
| X, all 32 | 196,608 | 93.62 / 97.53 / 91.93 | 100 / 95.83 / 99.61 | passes |

E is the smallest passing **byte count among these choices**. It takes one quarter of the expanded payload and twice the original. B and D missed on tracking the ball under swapped cups, 90.63 / 89.06% for C seed 3 against 99.22% for A. E restored 99.22%. With E, delayed known C was 94.92 / 95.12 / 92.19%, G 98.73 / 93.36 / 96.39%. Mixed known C was 86.42 / 82.04 / 83.94%, G 87.30 / 82.48 / 84.09%. All three predictions held. Rephrasing remains a separate failure.

The fixed precision schedule, selection mechanism and double-newline wire are designed parts. All R3UR training help remains. No extra training here. B, D and E keep 43,008 scalar connections each. X allocates 49,152 including one unreachable segment. This is a measured persistent link payload, excluding temporary buffers, control signals, pending keys, other charges and fixed weights. No claim of equal runtime or physical device count.

## R3N • more names and a gap between cues

[World generator](gesture_story.py) · [Scoring](gesture_load.py) · [288 scores](results/R3N/per_panel.csv) · [Paired intervals and contrasts](results/R3N/paired.json) · [Raw decisions](results/R3N/)

Use `gesture_load.py test` with the 24 frozen R3G weight files, or `gesture_load.py digest` for just the saved scores. Each panel has 128 new paired worlds. Randomize the order of introductions, and independently shuffle requests for pointing, spelling and drawing. Show a different subset of three objects on every beat. For the two swapped meanings the corresponding choices always include both candidates, so the layout provides no way to tell which of the two histories occurred. Both histories have exactly the same query frames. No reward, corrective answers or fresh training. Same aids as R3G. At six meanings the extra tests change the set of teaching phrases, place a gesture one event earlier, or one event later. At a split there is no identifying word on the gesture frame. The second frame can still show the object among other choices.

Here each number is the **lower of the two panel percentages** for one seed, left to right 1 / 2 / 3. Minimum per metric, so cells in a row can use different panels. Both complete requires every answer in both histories including the unknown, correction and untouched neighbour.

| Active names or change | Model | Point | Reverse | Exact drawing | Both complete |
|---|---|---|---|---|---|
| two | CPE | 100.00 / 100.00 / 100.00 | 99.61 / 99.61 / 99.61 | 99.22 / 98.44 / 99.22 | 96.09 / 94.53 / 96.88 |
| two | GPE | 100.00 / 100.00 / 100.00 | 98.44 / 99.80 / 99.02 | 98.44 / 98.24 / 98.63 | 92.97 / 93.75 / 94.53 |
| six | CPE | 99.22 / 99.48 / 98.50 | 90.30 / 92.71 / 93.03 | 93.16 / 89.58 / 92.06 | 25.00 / 25.78 / 36.72 |
| six | GPE | 97.85 / 99.09 / 99.09 | 88.22 / 92.12 / 93.23 | 88.41 / 91.21 / 92.38 | 17.97 / 31.25 / 39.06 |
| twelve | CPE | 96.42 / 95.25 / 93.72 | 74.80 / 77.96 / 81.51 | 79.88 / 73.01 / 80.92 | 0.00 / 0.00 / 0.00 |
| twelve | GPE | 92.51 / 93.78 / 95.35 | 71.74 / 77.54 / 82.39 | 72.17 / 77.41 / 78.65 | 0.00 / 0.00 / 1.56 |
| word | CPE | 25.72 / 26.24 / 50.65 | 43.29 / 38.35 / 56.77 | 62.50 / 58.20 / 69.27 | 0.00 / 0.00 / 0.00 |
| word | GPE | 31.90 / 48.96 / 50.72 | 39.32 / 47.66 / 50.00 | 44.21 / 46.74 / 51.37 | 0.00 / 0.00 / 0.00 |
| before | CPE | 48.37 / 47.53 / 54.88 | 30.21 / 32.23 / 30.27 | 16.02 / 17.12 / 14.52 | 0.00 / 0.00 / 0.00 |
| before | GPE | 46.42 / 51.56 / 46.03 | 22.53 / 29.82 / 29.43 | 11.46 / 14.06 / 15.89 | 0.00 / 0.00 / 0.00 |
| after | CPE | 47.14 / 49.35 / 56.97 | 30.21 / 30.27 / 31.90 | 15.23 / 15.82 / 13.80 | 0.00 / 0.00 / 0.00 |
| after | GPE | 49.48 / 49.28 / 45.05 | 25.85 / 28.97 / 28.58 | 13.87 / 15.69 / 15.30 | 0.00 / 0.00 / 0.00 |

Both factored event families passed the six-meaning marks. Even at 12, pointing remains high while reverse naming breaks down. Whole visits are unforgiving. With twelve meanings the weakest circuit panel for each seed gave zero entirely correct pairs. A good pointing score alone overstates usable memory. In six-meaning stories the CPE minus CFE pointing gain was 5.6 to 17.4 points, and GPE minus GFE 8.5 to 11.8. Neither consistently reached ten points. My prediction of a ten-point gain was wrong. Event timing did not reach it either. Timing between **different** stimuli matters even when the sample rate of one held stimulus makes no difference.

## R3G • learning what the gesture means

[Preregistration](R3G.md) · [World](gesture_world.py) · [Network](gesture_model.py) · [Fit](gesture_train.py) · [Test](gesture_test.py) · [Recompute](gesture_digest.py) · [Per-panel CSV](results/R3G/per_panel.csv) · [Intervals and comparisons](results/R3G/digest.json) · [Raw records](results/R3G/)

One gesture changed the meaning of a word. The two histories had the same text. Gestures assigned two names to different drawings. With the CPE model, swapping **only** the link state before the questions made all four pointing decisions follow the other history in all 256 pairs on both panels and all seeds. The decision cannot be recovered from the current words and layout alone. A late correction also worked, with no old-object choices or damage to the other stored object on either panel.

Each line gives percentages in seed order 1 / 2 / 3. C uses two intervals of RC integration. G uses a matched GRU. F uses a flat key and P uses two multiplied key parts. S writes at each sample and E once per message. The same 6,144 mutable values and task targets are available in all conditions. Each model has 227,819 to 227,947 parameters. In this synthetic task the eye and language units start each observation from rest. Only the links persist. The GRU comparison changes the units and keeps those same links and the same readout design.

| Family and address | Panel | Point | Reverse | Exact pen | All answers in both histories |
|---|---|---|---|---|---|
| CPE | 835431 | 100.00 / 100.00 / 100.00 | 99.90 / 99.90 / 99.80 | 99.46 / 98.49 / 99.02 | 96.09 / 91.41 / 95.31 |
| CPE | 145367 | 100.00 / 100.00 / 100.00 | 100.00 / 100.00 / 99.90 | 99.51 / 98.58 / 99.41 | 96.48 / 92.58 / 97.27 |
| GPE | 835431 | 100.00 / 100.00 / 100.00 | 99.02 / 99.80 / 99.46 | 98.58 / 99.56 / 99.02 | 91.80 / 96.88 / 93.36 |
| GPE | 145367 | 100.00 / 100.00 / 100.00 | 99.66 / 99.80 / 99.51 | 99.32 / 98.73 / 98.97 | 94.92 / 92.19 / 93.75 |
| CPS | 835431 | 100.00 / 100.00 / 100.00 | 99.71 / 99.56 / 99.95 | 98.93 / 99.32 / 99.27 | 92.58 / 94.14 / 94.92 |
| CPS | 145367 | 100.00 / 100.00 / 100.00 | 99.90 / 99.51 / 100.00 | 99.32 / 98.93 / 98.97 | 94.92 / 92.19 / 94.92 |
| GPS | 835431 | 100.00 / 100.00 / 100.00 | 91.80 / 99.27 / 99.76 | 98.97 / 98.58 / 98.63 | 78.13 / 89.84 / 93.75 |
| GPS | 145367 | 100.00 / 100.00 / 100.00 | 94.48 / 99.66 / 99.71 | 99.32 / 98.19 / 99.46 | 83.20 / 91.02 / 96.09 |
| CFE | 835431 | 92.38 / 97.46 / 94.14 | 84.42 / 95.02 / 97.41 | 88.72 / 92.09 / 94.09 | 32.03 / 54.69 / 60.94 |
| CFE | 145367 | 91.02 / 97.36 / 94.73 | 84.72 / 95.12 / 98.19 | 90.38 / 93.36 / 94.24 | 37.50 / 58.98 / 64.84 |
| GFE | 835431 | 96.78 / 96.39 / 97.17 | 91.75 / 88.48 / 95.51 | 88.87 / 91.16 / 92.48 | 50.00 / 48.83 / 66.02 |
| GFE | 145367 | 98.14 / 96.78 / 97.17 | 91.89 / 90.77 / 95.17 | 90.48 / 92.97 / 92.48 | 45.70 / 56.64 / 62.89 |
| CFS | 835431 | 97.75 / 95.80 / 96.88 | 93.85 / 97.12 / 97.31 | 92.48 / 91.11 / 91.26 | 65.63 / 60.94 / 62.11 |
| CFS | 145367 | 97.85 / 95.51 / 97.17 | 94.68 / 96.58 / 97.02 | 92.92 / 89.11 / 91.26 | 65.63 / 58.59 / 61.33 |
| GFS | 835431 | 97.66 / 94.04 / 95.51 | 96.73 / 92.82 / 94.58 | 90.67 / 71.39 / 80.42 | 63.67 / 16.80 / 30.08 |
| GFS | 145367 | 96.58 / 94.34 / 96.58 | 96.78 / 93.85 / 95.12 | 89.60 / 72.95 / 82.23 | 61.72 / 17.97 / 28.13 |

A panel has 1,024 initial point requests, 512 refusal, 512 correction and 512 neighbour questions, 2,048 reverse spellings and 2,048 blank-screen pen plans. Complete pairs require all 26 outputs. CPE had 100% on each pointing history, refusal, changed and unchanged requests. Removing the border in the introductions gave 31.84 to 35.84% delayed pointing, shuffling 31.15 to 35.84%, erasing the bank 0% (the learner declines). All CPE and GPE decisions followed the traded bank. The smallest CPE exact pen score of 98.49% had a paired-world bootstrap interval of 97.75 to 99.12%. Intervals are descriptive, 2,000 replicates, no pooling across seeds. A perfect sample's bootstrap interval is degenerate and does not establish a perfect population score.

**Decision.** 47 of 48 rows passed the absolute marks. GFE3 refused 89.84% on the second panel, below 90%. I was wrong to predict a failure on drawing for the factored event models. I was also wrong to expect a ten-point pointing gain for either architectural change. The flat controls were already strong. A large gain on whole pairs for some models is interesting but was not the registered selection measure. There is no basis here for picking RC over the GRU on this test.

**Limits.** The input has three fixed windows, a border, aligned names and known punctuation. The output comparison, three fixed name taps, occupancy line, six heights and horizontal spacing are built in. Rendering a trace from its six predicted heights is deterministic. A success is a whole six-level code. There is no open-vocabulary listener, free drawing, desktop control or link to a separate talker. The new network is independent of both v1.1 and B1. No off-model memory or separate teacher after training. Training uses only the point, refusal, spelling and drawing targets. The invisible scorer decides when to grade each head.

**Repeat.** Use the three scripts in order with the same list of model tags in `--runs`, for example `python -I -B -u gesture_train.py fit --runs CPE1 CPE2 CPE3`, `python -I -B -u gesture_test.py --runs CPE1 CPE2 CPE3` and, once all 24 tags are present, `python -I -B -u gesture_digest.py`. Tags use each row code above followed by 1, 2 or 3. Use an empty private `CIRCUIT_WORK` outside the checkout. Practice and scoring used PyTorch 2.9.1 with CUDA 12.8 on two 3090s, NumPy 2.3.4, one fit per card at once. Fit 2,400 steps per model, identical first and last batch fingerprints within a seed, all panel fingerprints match. Model hashes checked on return. Seeds reproduce the schedule within this setup. Other hardware can change floating point results. Private weights now at `~/Documents/data/chatgpt-v1/round3/R3G`. No private nets were used to train this experiment.

## R3HR • release pressure during visual activity

[Implementation](hand_evidence.py) · [Recompute](hand_release_report.py) · [Table](results/R3HR/per_panel.csv) · [Every count and case flag](results/R3HR/)

In the **separate B1 network**, the last spoken message left pressure active. A constant leak spoiled clicks. In this single revision the pressure decays only while the tracing input was active on the preceding tick. This uses the existing retinal age being positive. One extra connection, no external start signal, command label, extra state or examiner reset. Select among no decay and 12, 6, 3 tick half-lives by 24 practice worlds of 360 ticks, excluding rings and preferring the slower on ties. Each model selected 12. Calibration uses the task's stroke scores. All original B1 assistance, the learned retinal gate, hand-designed event schedule and age update remain. Use the R3H environment, `hand_evidence.py C1 G1 C2 G2 C3 G3` then `hand_release_report.py`. Practice and uninterrupted summaries are local under the round two data root and `~/Documents/data/chatgpt-v1/round3/R3HR` respectively. The six original packages are unchanged.

| After speech or during a visit | Circuit 1 / 2 / 3 | GRU 1 / 2 / 3 |
|---|---|---|
| Started and finished, first trace panel % | 99.31 / 99.31 / 99.31 | 10.93 / 99.30 / 85.55 |
| Second trace panel % | 98.87 / 98.42 / 99.55 | 11.60 / 98.18 / 87.36 |
| All six, original 128 visits | 114 / 119 / 127 | 0 / 128 / 120 |
| All six, second 128 visits | 110 / 121 / 128 | 0 / 128 / 118 |
| All six, new 128 visits | 111 / 121 / 128 | 0 / 127 / 126 |
| Contact after familiar stop during motion, of 384 | 10 / 49 / 19 | 0 / 0 / 0 |
| Contact after reworded stop during motion, of 384 | 1 / 56 / 0 | 0 / 37 / 26 |

Each uninterrupted U visit has 14 messages and 3,104 simulated ticks. The six successes are jointly scored in one history. The separate component bounds still matter, so G3 fails even with many complete visits. C passed on **every** seed and panel, contrary to my pessimistic prediction. G only passed on seed 2. The numbers of correct ordinary clicks, points and explicit redirects never changed, and stop trials gained zero new contacts relative to B1. This retention does not equate to successful stopping. G1 also moved despite being told to stay still. **None passed stop.** The bench tests clicks, points and tracing. It has no held drag instruction and does not control an actual desktop.

## R3Q • what can share a row?

[Implementation](row_sharing.py) · [Seed 1](results/R3Q/test_1.json) · [Seed 2](results/R3Q/test_2.json) · [Seed 3](results/R3Q/test_3.json)

Run `row_sharing.py` after R3UR. Use the same private weights, frozen. Each file records the new panel seeds and signatures, calibration activity and contrast per row, allocation and raw scores. The two selector families use exactly the same calibration and allocation within a seed. The broad and fresh five-name tests use the R3U marks, with a further three-point margin to X on mixed known and names. Rewording is separate. The GRU replaces the selector alone.

| Design and mutable link values | C names % | G names % | C mixed known % | G mixed known % |
|---|---|---|---|---|
| Original A, 6,144 | 22.14 / 17.32 / 17.84 | same | 83.71 / 76.32 / 82.81 | same |
| Reuse F, 6,144 | 35.29 / 15.63 / 38.28 | 37.24 / 16.54 / 44.14 | 31.98 / 31.52 / 32.13 | 31.98 / 31.98 / 32.28 |
| Add S, 7,872 | 74.87 / 91.67 / 82.03 | 76.95 / 90.10 / 88.15 | 85.67 / 81.30 / 85.22 | 86.12 / 81.30 / 85.67 |
| Full X, 49,152 | 96.88 / 98.31 / 92.97 | 100 / 96.88 / 99.74 | 87.03 / 81.30 / 85.82 | 87.48 / 80.54 / 84.01 |

This tests a specific way of packing the bank. Pick the three rows per head that change most in designed practice contrasts after hearing a new name or role. Give each its own version in seven contexts and reset it only when that context is selected or a session clears. Other rows keep shared reads, writes and resets. F pays for the 18 extra rows by removing the 18 with least average key weight in mixed practice. Their total activity was just 3 to 6% per head, yet omitting them cost 44 to 52 points on mixed known answers relative to A. S keeps those rows. S gave 99.69 / 76.25 / 77.50% unknown refusal with C. Simple row selection failed on both families. Low mean activity is a poor deletion test here. The procedure uses calibration transcripts with correct answers and designed contrasts, fixed wiring, the existing trained selector and its training aids. No labels at inference. Counts above exclude the separate charges, pending key and control bits.

## R3UR • different answers compete for space

[Training and evaluation](word_competition.py) · [Setup](#r3u--which-word-survived) · [Curves](results/R3UR/) · [Seed 1](results/R3UR/test_1.json) · [Seed 2](results/R3UR/test_2.json) · [Seed 3](results/R3UR/test_3.json)

This is the single revision to R3U. Use `word_competition.py fit` then `word_competition.py eval`. The six practice streams have the same fingerprints as R3U. It uses the final weights at 700 steps. Private selector files are in `~/Documents/data/chatgpt-v1/round3/R3UR`. The scope rule, line input and original three CFB models stay unchanged.

During practice, each of six requested **different words** can win a different address. Among 5,040 assignments pick the one with the highest sum of query and source drives. The chosen address is a training target on both sides with coefficient 0.5 each, added to the likelihood in R3U. The source is identified by the task's desired word matching a message ending. It relies on unique requested values in training, pairs the correct source to the question and uses the training-only word channel. These are substantial aids even though it never receives topic classes. None of the assignment machinery, word matching or conversation history is used to answer at inference. All replies, including pen codes, come from v1.1's original output cells. The new addressing circuit (or the GRU control) only chooses a context. The wider bank and double-newline feature remain.

| Whole replies, % | Original CFB | Circuit routing | GRU routing |
|---|---|---|---|
| Name, 768 queries | 21.48 / 16.54 / 18.88 | **94.53 / 97.92 / 91.67** | 100 / 97.66 / 100 |
| Names after 11+ turns | 13.37 / 10.59 / 11.46 | 95.14 / 98.44 / 91.67 | 100 / 97.40 / 100 |
| All known after 11+ turns | 44.14 / 32.52 / 45.70 | 95.90 / 95.80 / 92.87 | 98.83 / 95.31 / 97.75 |
| Unknown, five-name panel | 60.63 / 63.44 / 75 | 100 / 100 / 97.81 | 100 / 98.75 / 100 |
| From-memory drawing, five-name panel | 93.23 / 66.67 / 100 | 95.83 / 89.06 / 100 | 95.83 / 89.06 / 100 |
| Mixed known, 40 turns | 80.45 / 76.54 / 78.80 | 82.56 / 81.65 / 80.90 | 83.91 / 81.50 / 80.90 |
| Two names | 50 / 50 / 49.22 | 92.19 / 96.88 / 86.72 | 100 / 95.31 / 100 |
| Rephrased | 9.38 / 0.78 / 18.75 | **23.44 / 0.78 / 22.66** | 25 / 0.78 / 25 |

Both learned families met the primary marks across all seeds on fresh cases. Each got 128/128 correct refusals after the blank per seed. The circuit got 97 / 91 / 103 of 126 mixed location questions, compared to 96 / 90 / 102 originally. My forecast of >=90% on the two-name subtest missed on C seed 3 despite clearing the registered 80% floor. The other predictions held. The GRU variant generally did as well or better. Rewording remains poor. The experiment establishes a change in what these **trained weights and this memory rule together** can remember on the structured task, without evidence of free conversation.

## R3R • learning where to write

[Training](route_train.py) · [Integrated state and evaluation](route_eval.py) · [All training logs and scores](results/R3R/) · [Seed 1](results/R3R/visit_1.json) · [Seed 2](results/R3R/visit_2.json) · [Seed 3](results/R3R/visit_3.json)

**Result.** All six cleared the registered conversation checks here. The gain is shared with a GRU replacing the small new addressing circuit. It is evidence for separating the addresses and limiting which ones a reset can clear. It does not establish an advantage of the circuit selector over the GRU.

| Exact % on 64 held-out 48-turn conversations per seed | Original CFB | New RC selector | New GRU selector |
|---|---|---|---|
| Name | 23.18 / 16.28 / 17.71 | 94.40 / 93.36 / 93.36 | 100 / 100 / 98.44 |
| Unknown | 65.94 / 65.00 / 73.44 | 100 / 100 / 100 | 100 / 100 / 99.38 |
| Known 11+ turns back | 42.87 / 33.01 / 46.68 | 95.12 / 93.56 / 92.97 | 98.73 / 97.36 / 95.22 |
| Draw from memory | 92.19 / 67.71 / 100 | 94.79 / 91.67 / 100 | 94.79 / 90.63 / 100 |
| Count | 53.13 / 73.96 / 75.00 | 100 / 100 / 77.08 | 100 / 100 / 70.83 |
| Cups | 93.75 / 76.56 / 97.66 | 96.09 / 100 / 98.44 | 96.09 / 100 / 98.44 |
| Light | 98.44 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 |
| All | 73.44 / 69.73 / 74.97 | 98.11 / 97.56 / 96.84 | 99.51 / 99.12 / 97.66 |

**Cost of the change.** At a user event, a learned circuit pools the complete current line's three-character windows and sets a held context. It has no access to later turns. A character event uses a product of this one-hot context and each native key. A write uses the previous product key. The reset line only moves the active context toward rest. No other model spells, generates, answers or remembers a conversation. The native CFB loop, its single set of cell voltages and all 5,009,543 weights remain intact. The C and G extensions add 23,324 and 23,349 learned parameters (0.11% apart). The dense implementation expands 6,144 mutable links to 49,152, and the previous key from 256 to 2,048. Total recurrent entries including the new selector index rise from 8,242 to 53,043. There are no screens, tools or external memories here.

**Help given.** A whole incoming message is available before the first character update. This differs from online typing. Labels group six roles and a common group for everything else. The assignment to eight physical addresses is learned using a maximum-weight matching on each training batch. No role names are looked up at inference. The hand-built group supervision, one selected address per turn, capacity increase and scoped reset are significant assumptions. Only the new selector has a matched GRU control. Neither backbone nor labels were learned from scratch here.

**Check.** Run `route_train.py` then `route_eval.py` with the archive environment from R3D and optional `CIRCUIT_WORK` pointing to private storage. Use the last epoch of each of three paired 280-step runs. See the fit files for matching batch fingerprints and the exact declared settings in the log. The 16 test names were absent from selector training. They were familiar to the original network. This panel uses the same stress template as R3D with a new seed, all 16 held-back picture combinations and its own replies. The RC chose the right groups on 3,054 / 3,040 / 3,042 of 3,072 lines and the GRU on 3,072 / 3,072 / 3,067. Reinstating the original global reset in the RC version scored 38.80 / 93.36 / 93.36% on names. The predicted penalty on seed 1 occurred. I was wrong to predict that seed 1 would still fail after localization. Broader transfer and stale memory need separate tests.

## R3V • transfer and stale answers

[Compact update](compact.py) · [World reader](reference.py) · [Evaluation](transfer.py) · [Results](results/R3V/)

The previous address needs only its 64 active coefficients per head and a context number. The indexed update reads and modifies only the occupied rows. The compact C version reproduced all 3,072 answer correctness bits per seed. It saves storage for unused key entries, keeping 49,152 mutable links. This checks behavioral parity on this test alone.

Run `compact.py`, then `transfer.py`. The reference program uses pinned Git objects from 48fda5ce or the same four original files in a local `REFERENCE_WORLD` directory. It checks every source blob. Mixed means 64 new sessions of 40 turns using the unchanged desk_world4 generator. Every network must use what it said. There were 672 known verbal questions, 99 unknown, 84 pictures requested from memory and 60 named directly. The separate panel asked about a dog and cat in standard wording, then four new wordings sampled across the panel, then after the world's blank session separator. No examiner reset. There are 128 answers per category per seed. No answer hit the length cap.

| Percent exact except last row | Original CFB | RC routing | GRU routing |
|---|---|---|---|
| Mixed known | 80.36 / 76.64 / 78.42 | 68.01 / 79.76 / 77.23 | 80.66 / 80.36 / 76.34 |
| All mixed | 94.65 / 92.93 / 94.34 | 91.09 / 93.52 / 93.83 | 94.41 / 93.79 / 93.48 |
| Two names | 48.44 / 50 / 47.66 | 90.63 / 94.53 / 91.41 | 100 / 100 / 92.19 |
| New wording | 15.63 / 0.78 / 13.28 | 23.44 / 0 / 25 | 27.34 / 0 / 24.22 |
| Blank followed by correct refusal | 100 / 100 / 100 | 38.28 / 38.28 / 21.88 | 15.63 / 15.63 / 19.53 |
| Exact stale answers out of 128 | 0 / 0 / 0 | 79 / 79 / 100 | 108 / 108 / 101 |

Both variants failed the full test. In seed 1 C got only 2 of 102 location answers right compared with 81 originally. G held the five mixed scores within three points on all seeds, contrary to my forecast. C failed mixed on seed 1. I correctly anticipated the ordinary name advantage, the poor paraphrases, the stale-name failure and the compact parity. The earlier R3R success is limited to its panel. Local reset alone is unsafe for session separation.

## R3U • which word survived?

[Training](word_credit.py) · [New transition and test](word_eval.py) · [Fit logs and per-turn outcomes](results/R3U/)

Run `word_credit.py` then `word_eval.py`. Same frozen bases and whole-line context selectors as R3R, seven usable addresses out of eight. Ask six questions after six introductions, two corrections and six distractors. During training every earlier message contributes a value channel for its last word. For each address multiply its soft write fraction by the product of all later fractions kept, then the query's soft selection of that address. Sum this mass for words matching the desired answer. Fit by negative log likelihood, 700 batches of eight examples, AdamW .004, decay .0002, norm clip 2. This training proxy supplies a useful last-word representation and synthetic episodes. It needs no context labels. Deployment uses the ordinary CFB value voltages, no word channel and no answer lookup.

One extra state bit holds the previous newline pulse. It lets the existing reset reach the other contexts only on consecutive newline inputs. This is an engineered feature of the world's conversation boundary. Our test checks stale behavior with a blank separator. It does not certify deletion of private data. Tests use fresh draws, same task definitions and remaining 16 names as earlier. The nuisance examples and reset also changed, so the direct comparison for each number is with A on this panel.

| Exact % | A | C | G |
|---|---|---|---|
| Five-name queries | 21.75 / 16.67 / 19.14 | 83.85 / 88.93 / 79.56 | 86.85 / 87.11 / 72.01 |
| Known after 11+ turns | 45.41 / 33.89 / 47.07 | 89.65 / 89.55 / 83.98 | 91.02 / 88.67 / 79.40 |
| Mixed known | 84.64 / 81.98 / 81.54 | 87.45 / 82.42 / 83.75 | 87.59 / 83.31 / 82.87 |
| Dog and cat | 50 / 50 / 50 | 89.06 / 50 / 81.25 | 100 / 93.75 / 92.97 |
| New phrasing | 9.38 / 0.78 / 15.63 | 21.88 / 5.47 / 23.44 | 25 / 3.13 / 21.09 |
| Correct refusal after separator | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 |

Every seed preserved the five mixed measures and produced zero stale names on this test. Both families missed the 85% five-name threshold on at least one seed. C seed 2 also failed on two names. G seed 3 missed unknown and delayed marks. The rewording failure was universal. These match the registered forecasts for instability, session separation and rewording. The categorical grouping supervision of R3R was removable, but these learners still made inconsistent assignments.

## R3H • pressure after speech

[Model and test](hand_release.py) · [Recompute](hand_digest.py) · [All 24 rows](results/R3H/digest.txt) · [Per-case flags](results/R3H/)

This study uses the separate B1 circuit and its matched GRU with all earlier training and hand-designed parts intact. It does not connect B1 to the CFB language model. Set `BENCH_ROOT` to the original lane_bench directory checked by the round-two V10 reader and `ROUND_TWO` to the private practice and B1 directory. Run `hand_release.py C1 G1 C2 G2 C3 G3` and `hand_digest.py`.

After conversation, A keeps a pressure level until the next message. H suppresses its effect below 0.5 at the pen only. F halves it every eight motor ticks. Z clears the level externally after the three messages, a privileged trace-only control. In each of two new 128-screen, 900-tick runs, H and F restored C to the externally cleared result. On the first panel, 99.31 / 99.31 / 99.31% started and finished. On the other, 98.87 / 98.42 / 99.55%. A was zero throughout. G with H or F got 10.93 / 99.30 / 85.55% then 11.60 / 98.18 / 87.36%.

**Rejected.** On 192 intended clicks during ongoing movement, A scored 192 / 163 / 192 in C and 188 / 192 / 163 in G. H scored zero in all six. F scored zero except for 6/192 in G1. Some interruptions became less safe. H failed contact retention across both families, contrary to my prediction. I also overestimated G tracing. The fixed decay loss and stop failures were expected. The scoring script checks the raw counts. During collection I corrected the direction of the quiet percentage, which measures absence of presses, before consulting these outcomes.

## R3K • the same evidence at different speeds

[Independent reset calculation](clock_check.py) · [80 reproduced rows and numerical tests](results/R3K.json)

The owner's toy program and CSV were available before forecasting. Their SHA-256 prefixes are `10a4202be0c30a2f` and `1eef816dbdaa8ee2`. Run the supplied program to a fresh CSV with one CPU thread, then `clock_check.py --reference original.csv --fresh fresh.csv --out results/R3K.json`. The files themselves stay private. Run the extension alone with `clock_check.py --numerics --out check.json`.

The toy writes four facts and revises one. It then presents 120 blocks of distractors, six of which also count as new facts, to four banks of 64 or 256 rows with 24 values apiece. There are 96 synthetic worlds per seed and 16 possible labels. Keys, codes, timing, readout and oracle and leaky event masks are supplied. The 10 Hz and 100 Hz streams repeat identical signals over the same twelve seconds. With 64 rows the mean fell from 88.19% to 8.68% correct at the higher rate. Time scaling kept 88.19%. All numeric fields of all 80 rows agreed exactly. This is a repeat of a known numerical example. It tests no learned gate or language ability.

A new check covers v1.1's ordering of operations. Write fraction a includes the last key. Reset r takes a link to 0.5 **after** writing. Over one full step, new evidence has weight (1−r)a and rest has weight r. Let u be their sum. Over d reference intervals replace u by 1−(1−u)^d while keeping those two weights in the same ratio. Zero elapsed time or u=0 leaves charge unchanged. For frozen drives this gives the same endpoint on unequal substeps too. Maximum discrepancies were 7.77e−16 on all seeds, within bounds. Splitting write and reset separately missed by up to 0.08073 / 0.09518 / 0.08666 on these random stress inputs. Both forecasts held. Resampling whole characters, advancing the previous key or recalculating recurrent signals changes the problem. There is no reason to slow distinct characters in v1.1 on this evidence alone.

## R3D • whose name?

[Inference](stream_cfb.py) · [Transcript check](sample_check.py) · [Fixture](results/R3D_sample.json) · [World and scoring](long_visit.py) · [Seed 1](results/R3D_1.json) · [Seed 2](results/R3D_2.json) · [Seed 3](results/R3D_3.json)

Set `CIRCUIT_NETS` to the private run3 tar. Run `sample_check.py` then `long_visit.py`. The reader uses the three 5,009,543-parameter CFB models from [the published run3](https://github.com/Bosonoo/hybrid-circuit-ai/tree/48fda5cece46f08a745b438f975d94fcc64514dc/hybrid-circuit-model/hybrid-circuit-model/independent_review/lane_bench/results/circuit_v1/run3). It starts at rest. The first reader build stopped before scoring because the conductance mask needed applying to both rails. The corrected implementation matched every saved greedy sample, 18/18 on each, including Alice instead of Rex on seed 2. Agreement on a fixture checks compatibility, not numerical identity.

The original result of 94.09 / 92.05 / 92.92% for told items used easier, randomly mixed sessions. Its test gave the real transcript before each next character. Getting an entire line right under this scoring is equivalent to greedy generation from the same prefix. A wrong earlier line can affect **later** answers. This harder panel changes the distribution too. Practice offered 1–3 personal facts drawn from nine fields when that topic was present. Here every conversation fills five name fields out of six, corrects two, includes the light, cups and counting, and edits a shape to one of 16 withheld combinations. The order is fixed with shuffled roles and values, 64 sessions per seed from the same panel, 48 turns each. It is a test of competition among similar memories, not a direct rerun of the published benchmark.

| Exact whole replies (%) | Seed 1 | Seed 2 | Seed 3 |
|---|---:|---:|---:|
| All, with model history | 73.83 | 70.02 | 74.94 |
| Known 11+ turns back, reference history | 45.31 | 33.98 | 45.61 |
| Known 11+ turns back, model history | 45.80 | 34.47 | 45.31 |
| Name, reference history | 14.06 | 8.59 | 12.50 |
| Name, model history | 21.75 | 17.06 | 18.49 |
| Unknown, model history | 60.94 | 65.31 | 76.56 |
| Draw from memory, model history | 95.31 | 69.27 | 97.92 |

All three missed my forecasts for delay, unknowns and a five-point feedback penalty. Only seeds 1 and 3 reached my drawing forecast. No 96-character cap hit. There are 1,024 delayed queries, 768 name questions, 320 unknowns and 192 drawings per seed. See JSON for paired per-turn correctness, all categories and example errors. The low name score under both histories suggests looking at how a value gets linked to its role. It does not by itself prove address collisions. No matching GRU received v1.1 practice. This is a diagnostic of those saved models only.

## R3P • two roles

[Code](name_source.py) · [Seed 1](results/R3P_1.json) · [Seed 2](results/R3P_2.json) · [Seed 3](results/R3P_3.json)

Run `name_source.py` with the same archive as R3D. Use 128 cases per seed, 64 pairs with the first value changed. Say the dog's name then the cat's, or reverse them. All names have three letters and distinct initials within a pair. Each question has its own continuation from the reference transcript. The 48-character cap was never hit.

| Correct or specified response out of 128 | 1 | 2 | 3 |
|---|---:|---:|---:|
| Only one name | 128 | 128 | 128 |
| Donor answer after exchanging only link matrices | 128 | 128 | 128 |
| Ask for first after both | 54 | 0 | 24 |
| Wrongly give second when asked for first | 74 | 128 | 104 |
| Ask for second after both | 75 | 128 | 105 |
| First using alternate question | 54 | 0 | 25 |
| Admit the friend's name is unknown | 128 | 128 | 128 |

The first and second questions read very similar addresses immediately before the first name character. The intersection of their probability vectors was at least .85 for every head averaged over cases. To check the direct path, save each key, value, write gate and effective reset. For each prior value use its surviving write (1−reset) × gate × previous key, multiplied by all subsequent retention fractions up to the read. Contract each row with the final query key. Add reset and initial state contributions. This recovers the actual raw read before the null divider within 5.66e−7 / 4.81e−7 / 6.23e−7. Average direct weight on the first teaching pair was .154 / .039 / .167 and on the second .290 / .299 / .252. The remaining weight includes the question, answer prefix and rest. The read analysis forces the correct answer stem. It does not estimate the importance of each head to the logits or the effect of changing earlier drives. The link exchange changes the live state before a greedy answer. All registered predictions held. As in R3D this probes existing weights only.

## R3M • privileged role control

[Code](map_links.py) · [Seed 1](results/R3M_1.json) · [Seed 2](results/R3M_2.json) · [Seed 3](results/R3M_3.json)

Run `map_links.py`. The same saved CFB checkpoints take the R3D-style panel with new cases. A uses their original addresses. The diagnostic supplies a role number extracted from the user's line in the testing harness for J and X. This is privileged, never an inference result for learned routing. J rotates a key by nine positions per role within 64 rows. X uses the product of a context one-hot and the existing key, 512 rows in each of four heads (49,152 link numbers versus 6,144). No extra trained parameters. In both, the previous address still determines the next write. All rows share the original reset. The one set of cell voltages and the loop remain continuous.

| Percent exact | Seed 1 | Seed 2 | Seed 3 |
|---|---:|---:|---:|
| Names A / J / X | 21.75 / 6.12 / 38.15 | 17.32 / 6.38 / 99.74 | 18.23 / 14.84 / 100 |
| Unknown A / X | 62.81 / 98.75 | 64.69 / 100 | 80 / 100 |
| Draw A / X | 93.75 / 87.50 | 68.23 / 89.06 | 98.96 / 100 |
| Count A / X | 57.81 / 53.13 | 71.35 / 100 | 73.44 / 77.60 |
| Light A / X | 98.44 / 30.47 | 100 / 100 | 100 / 100 |

X met the forecast on two seeds. Seed 1 missed the name and drawing predictions and also lost most light answers. All seeds hit the X unknown, count and J deficit predictions. This supports testing context-specific writes and resets. It does not establish that the model can learn context assignment or that expansion by itself is enough.
