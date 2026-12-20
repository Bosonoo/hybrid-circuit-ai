# Learning what to keep

[SATCHEL](SATCHEL.md) supplied the earlier state. KEEPER asks whether a circuit can decide what to keep from the outcome of its own alternatives. A new state is allowed to influence later questions only if a single learned contact conducts. The direct test has three consecutive user turns. A starting story plan, a possible change, then a question. It includes names and jobs to catch a policy that needlessly overwrites a whole plan just to change the object.

## Model

Run one ongoing sequence on the verified parent. Start with the ordinary beginning-of-sequence contact. Add a second, slow copy of the recurrent voltage and link vector. The fast state advances on each contact through the same frozen cascade. At each of the first two user-turn ends, let `v` be the final layer's current voltage. The conductance is `g = 1[w·v + b > 0]`. Take `slow ← g fast + (1 − g) slow`. At entry of the following user turn that slow state feeds back. Current response generation always uses fast activity. The explicit boundary, speaker, slow feedback, hard gate, alphabet mask and lesson format are supplied structure. The gate has 257 parameters in each small model and 641 in each large one. Count twice the original dynamic state plus one switch. Only one chosen gate would run in a given model. No transcript, stored words, multiple frozen responders, plot control or future choices are deployed.

* The labelled control sees explicit yes and no targets for the first fact and for changes. This gives it the intended operation.
* The benefit version uses training questions. Compare the summed natural log probability of the correct response ending in a stop, with the new state and with the old. Use the hyperbolic tangent of half this difference as target. It can be less useful than an operation label if the original model cannot say a new word. First-turn credit uses the immediate answer. Training the second decision assumes the first message was kept. Both decisions run freely at evaluation.
* Both fit one regularised linear projection on the same observations. Centre on training data and scale each feature by its population standard deviation floored at 0.0001. Penalise squared weights at 0.08 times the number of rows. Fold scaling and centring into the tested projection. No prompts or targets are looked up by the new contact.
* Controls pass every turn, keep only the first, apply the correct operator decisions, or shuffle learned decisions across the test batch. Only the two free learned versions can count. The oracle has the correct write permission, yet still has to express the answer. Shuffling can change the state that leads to a second proposal.

## Cases

384 practice pairs and 96 development pairs per fit. The two second messages contain the same candidate object. Wording and object pairs are held out, the initial and candidate objects are reversed in neighbouring pairs. Half have long interruptions. The same history is restored and continued into opposite branches. The diagnostic scores the chosen continuation, and independently executes the learned transition without cached interventions. Require identical decisions and generated replies. Evaluation uses a 12-piece limit, greedy responses and the earlier printable alphabet. Both answers must be correct. Normalise spacing, case and final sentence punctuation. No physical keyboard or mouse credit.

On 64 object pairs require 48 discussion and 48 revision answers, 40 complete pairs and 10 extra pairs over continuing. Also require 48 protected name or job answers in 64 opportunities and a loss of at most two. A narrower gain needs 10 extra pairs over continuing and eight over shuffled with the same protected loss bound. Require all three seeds. Only the small BRIEF and residual GRU have a matched training schedule. Both large variants have a longer language and story history.

[Cases and thresholds](keeper_cases.py), [transition](keeper_cell.py), [executable loop](keeper_run.py), [scoring](keeper_scores.py) and [tests](test_keeper.py). The fitted projections, credit vectors and free text stay in private folders named by stage, condition and seed. The receipt includes hashes of all three.

```powershell
foreach ($phase in 'prior','after') {
  foreach ($i in 1,2,3) {
    foreach ($a in 'barebriefbase','bareequalres','bareballadlarge','onceballadlarge') {
      & $py -I -B keeper_run.py $h $phase $a $i
    }
  }
}
& $py -I -B keeper_scores.py
& $py -B -m unittest test_keeper
```

The first stage uses the REFRAIN fits. The second requires [SPINDLE](SPINDLE.md). A missing result is unmeasured. The studies use several copies for counterfactual evaluation only. There is no evidence yet for a real desktop visit or fluent conversation from this diagnostic.
