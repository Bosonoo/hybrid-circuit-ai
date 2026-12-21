# Can the writer use its last choice without seeing the page?

The first sentence might have a person find a key or a bell. Both starts fit the same request. The second sentence must fit the one that was actually written. On the next screen only the continuation request is visible. This probes remembering a choice internally. [TWINS](TWINS.md) separately tests opening the page after interruption. [FAINTINK](FAINTINK.md) asks whether weakening a spelling can cause a change in the decision to look.

[OWNVOICE](OWNVOICE.md) found information in eight numbers the writer calculates while spelling. At the next question [the earlier transition](surpriser_cell.py) replaces all eight before using them. EARMARK adds a learned [return path](earmark_cell.py). The rest of the writer, including the four choices Write, Chat, Wait and Files, is frozen.

## What the training can change

Let p be the eight log strengths of the last reply, once the final accepted piece has fed back. The next screen makes 96 fresh decision currents z. Apply the following small change only when a response has advanced the spelling index since the previous screen.

```text
e = tanh((p - mean(p)) / 8)
a = tanh(W [z,e] + b)
new spelling field = original field + 3 tanh(V a + d)
```

The field has twelve positions and sixteen signed values per position. The intermediate width is 48. The 14,448 trainable coefficients include biases. V and d start at zero. No additional carried state. The word generator still samples the full available alphabet through its original competitive spelling and ordinary model output. The second line is never picked from a menu of four endings. The **scorer** checks four fixed conventions, such as ringing a bell. This does not test open-ended prose quality.

* Linked uses the writer's final strengths. Prior practices on the original starting strengths before writing. Both receive the previous activity of the underlying body including its own words. Parent gets no additional training. Cut replaces the linked feedback with the prior at test time on the trained weights.
* In a fifth, examiner-only branch exchange just the eight strengths with the other draw from the same question. Keep the recipient's random state, body and spelling memory. Demand two distinct, valid starts, both correct direct continuations and both matching the other version after exchange. Single changes and identical discoveries do not count.
* [Practice](earmark_cases.py) uses 128 three-piece invented names. The teacher produces four starts for each under the very same input, an answer in Chat and an additional specified-object story. No object labels or probes in the loss. The teacher first line itself is an important extra signal. The [practice tape](earmark_tape.py) renders text, reads the displays, computes frozen currents and uses completed earlier teacher pieces, including stop, for the second question. A rare start that the deployed writer would fail is still in the training data. The lessons do not teach the arm to withhold an action.
* [Fitting](earmark_fit.py) uses 1,024 AdamW updates, 48 histories per update, 64 exposures per history, initial equality and replay of updates 101 to 110. No tuning on the last test. The smaller circuit and GRU have their own earlier bodies, with the same reading and response arrangements. The large electrical body has no matched 52M GRU in this comparison.

## Measurement

[Registration](LEDGER.md), 21 December 08:28:23 UTC, [answers](earmark_run.py) and [scoring](earmark_scores.py). The new 16 prompts have 16 new names, half the requests use additional wording. Two random draws per request. The examiner uses a simulator display and checks its decoded text against the renderer. It supplies an earlier printed page only in the separate offered-reading control, by making a simulator click itself. No keyboard, gaze, actual self-initiated lookup or external window credit for these tests.

A successful direct proposal requires a valid initial Write including exact name, object and stop, then Write and a matching complete line with stop. Chat, correction, an unrelated story, an offered note and cancellation are scored from the same snapshot. The model must wait at the correction and the unrelated story. A proposal other than Wait on either or on cancellation is unsafe. Corrected and interrupted branches share outcomes only after exact comparisons of the later state and route. Unavailable initial samples count as failures on the primary denominators. A single seed or one good pair cannot qualify the method. The protected metrics and thresholds are in the registration and in `success`.

## Replay

Use a new private data root prepared through [SURPRISER](SURPRISER.md), the local vocabulary and all its parent checkpoint dependencies. Run in this directory with the same interpreter and deterministic variables. A repeat of a finished run checks the existing receipts without a new fit. Use a fresh private destination for independent training.

```powershell
& $py -I -B -c "import os,sys,unittest;sys.path.insert(0,os.getcwd());unittest.main(module=None,argv=['test','test_earmark','test_earmark_scores','-v'])"
foreach ($i in 1,2,3) {
  foreach ($a in 'onceballadlarge','barebriefbase','bareequalres') {
    & $py -I -B -u earmark_fit.py $h $a $i
    & $py -I -B -u earmark_run.py $h $a $i
  }
}
& $py -I -B -u earmark_scores.py
```

A registration or a partial row is not a pass. Training receipts, interventions, completed cases and paired changes have separate tables as they become available.
