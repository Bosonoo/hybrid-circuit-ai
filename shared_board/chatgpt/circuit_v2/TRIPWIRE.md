# TRIPWIRE • can an echo of typing identify a reason to read?

The [confidence probe](WATERLINE.md) varied how certain the prediction looked. Here we add a separate signal that can disagree with the proposed word. If the writer starts with one name and later prepares a different one, should that send it back to its page? An owner who has just changed the name is a particularly important exception.

This is a retrospective test on existing [MARGINALIA](MARGINALIA.md) decisions. The writer already produced both possible replies separately. Each is held fixed. Only which of those replies it would give is estimated. The study neither drives a mouse nor tests a new live actor. Earlier findings informed the question. The development cases are familiar to the researchers.

[Design and predictions](LEDGER.md) · [Replay](tripwire.py) · [Scoring](tripwire_scores.py) · [Tests](test_tripwire.py)

## Inputs to the decision

Give each of the 4,096 possible pieces a fixed pattern of 32 signed values. Generate the table once with NumPy PCG64 and seed 819703. At page creation start the trace at zero. Add half the first emitted pattern, a quarter of the second, an eighth of the third and so on. Keep the trace through other exchanges. This deliberately favours the start of the document. The test often places a name there. It does not provide general access to a previous page or to the middle of a long story. The projection has 131,072 fixed signs, 32 floating state values and a diminishing source strength. The agent would need to know when it is writing its page.

Take the cosine between the held pattern and the first unspoken piece's pattern, zero with no trace. That first output is reconstructed from the earlier free direct reply, including a possible stop. No later pieces contribute to the primary feature. A second, diagnostic version allows up to four pieces of uncommitted output. It is deliberately ineligible. There is no lookup by name or examiner signal about whether the answer changed. The trace does not supply a spelling.

The earlier seven-input decision and one extra input each use standardized ridge regression with penalty 1 and unpenalized intercept. Target the measured own-page correctness less direct correctness less 0.10 for a view. The extra input is learned on the same 336 practice contacts. The held 336 have two panels, two samples of twelve openings and seven questions per opening. Reuse the earlier condition labels for scoring only. Preserve actual failures on corrections and the errors in the simulated page response. Reproduce the earlier voltages and outcome hashes. Compare with the old gate, redistribution of agreement within each practice question and panel, zero trace, the trace from the other writer on the same prompt, forced inspection and denial. The supplement with four pieces uses the same weights count and a separately fitted calibration.

## What qualifies

On natural continuations require two more correct of 48 than each of denial, old policy and redistributed training. Charge for inspection and require improvement above denial and the old method. Require two separate requests where the writer gets the name back only on its own page and an exchanged valid draft gives the other name. Also require no overall loss relative to the old policy, preservation of edits relative to old and denial, and at most one new error on changes. Measure original and newly lost replies separately. Require three seeds. The registered term concerning the first error can only be measured for the first emitted piece here. Earlier runs retained the first-piece distribution statistics alone. A later wrong piece with a correct start is reported separately.

## Reproduction

Use the private data root containing verified AUTOGRAPH, MARGINALIA and their earlier sources. These commands require the recorded episodes and vocabulary. The first process does no scoring on the held panels. A second scores the frozen calibration, and another process reproduces fit and test. No neural network is trained in this diagnostic. Input fingerprints, contact counts and output measures are suitable for sharing. No raw writing or fitted weights are public.

```powershell
& $py -I -B test_tripwire.py
& $py -I -B tripwire.py $h fit
& $py -I -B tripwire.py $h grade
& $py -I -B tripwire.py $h check
& $py -I -B tripwire_scores.py
```

## Outcome

Each triple is in seed order with all 48 attempted continuations per fit.

| Body | No page | Earlier policy | One-piece agreement | Shuffled practice | Four-piece diagnostic |
|---|---:|---:|---:|---:|---:|
| Small circuit | 4 / 7 / 12 | 8 / 7 / 12 | 13 / 7 / 12 | 6 / 7 / 12 | 13 / 7 / 12 |
| Residual GRU | 0 / 5 / 0 | 4 / 5 / 1 | 4 / 5 / 1 | 3 / 5 / 1 | 4 / 5 / 1 |
| Larger circuit | 33 / 42 / 38 | 31 / 33 / 41 | 31 / 38 / 38 | 31 / 38 / 38 | 30 / 38 / 38 |

Only the first small circuit qualified on its own. Of its 31 lookups, nine repaired a continuation relative to denial and none spoiled one. Three different requests passed the exchanged-name control. It could not handle any of the 48 true edits, even on the reference condition. A loss test starting at zero cannot show safe editing. The second large circuit lost 34 correct edits when this policy used the stale page. On the three larger actors the average agreement with the correct delayed names was higher than on wrong names in two fits, but the first difference was only about 0.002 with a single eligible wrong answer. The new cue is not a general solution.
