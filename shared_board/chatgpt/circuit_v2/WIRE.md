# Where a typed answer breaks

[The name trial](PENPAL.md) gives the circuit a statement, correction and question on a rendered page. A correct reply at the letter port can still fail on that physical path. [This audit](wire_probe.py) examines the initial statement of 12 existing clean histories. It starts with the first 3-letter and first 7-letter value for each of six roles. The order is fixed before the tap is installed. Independent measurements use DOCK, TRAIL R and FOLIO. No optimisation, OS input or sealed task.

## What each column means

[The summary](metrics/wire_summary.csv) counts whole replies for each of 12 cases per checkpoint. [Per case](metrics/wire_turns.csv) shows the synthetic message, target, predicted text and text present at the end. A forward hook records currents into the core without modifying them. The model sees the same simulated page and the exposure, cursor and device state it would ordinarily receive. Check that the renderer agrees with the CUDA run, that the core is reading at the right instants and that the active letters and returned keys agree with those recorded at the page. Clock errors count disagreeing ticks, including an absent stop strobe. An unfinished answer can overflow the field and continue generating letters that the display can no longer echo.

* **Voltage** is the sequence of output choices on the physical run, measured when generation opens and after each returned key. **Shown** is the resulting field. **Typed** adds the full timing, safety and stop requirements. A correct prefix earns no credit.
* **Packed** repeats the physical core's recorded inputs, with only active beats present. Its effects cannot change the original input tape. **Onehot** makes one further change, replacing each presented letter by a unit impulse at its maximum. **Dark** also removes all 160 visual and body inputs. The comparison includes each recorded feedback letter even when earlier replayed answers diverge. These columns can isolate an electrical cause. None is a new closed-loop success. Flip counts cover all active beats, including the question.
* **Cold** and **warm** are independent free replies through the direct character port, with no body. Only the warm case precedes the question with the practice greeting. Both receive the same question in the original character format. The answer is never supplied.
* **Same** columns use the independent, larger PENPAL run when available. A mismatch between the 12-case CPU eager replay and the 80-case CUDA graph can include differences in device, batch and graph. It needs a matched follow-up before attribution.

## Reproduce

Use [the V2 setup](COMMANDS.md). The matching [PENPAL](penpal.py) files can be acquired first or later. The audit checks the source of each checkpoint, the cohort and the screen before comparing outcomes. Each command uses its own local directory.

```powershell
foreach ($s in 3,1,2) {
    foreach ($m in "trailline","dock","folio") {
        & $py -I -B -u wire_probe.py --checkpoint "v2$m$s/u001000.pt" --name "v2wire$m$s"
    }
}
& $py -I -B -u wire_scores.py
```

## First measured cause and intervention

TRAIL R fit 3 scored zero typed replies despite 12 of 12 correct responses at the direct port, both cold and following a greeting. All 887 active input pulses had exactly unit amplitude at one letter. Skipping quiet ticks or replacing the pulses with one-hot vectors left every choice untouched. There was no idle drift in the six rows. Removing concurrent sensory drive changed 519 of the 887 choices. It restored the first incorrect u in “your” on case 0. The original sequence of o inputs had already been recorded. Replaying the changed prediction with these same inputs could not finish the reply. The input-amplitude prediction was wrong.

The 12 CUDA and CPU replies agreed exactly on prompt, generated stream, field and first failure. The renderer byte hashes differed, so that cross-device comparison does not establish identical pixels. The paired GPU controls require identical scene hashes, and the restored versions separately check the two renderers.

### What went wrong

[Page](page.py) attached [the original electrical switch](strobes.py) to its own core. A valid letter can come from a screen reader or actual feedback from a key. An earlier comment in that file describes only rehearsal. The switch also matters on these physical turns. Replacing a PyTorch module copies neither an instance hook nor the value of a non-persistent Python setting. In the name experiments we had reassigned the mixer and loaded all the correct weights into the replacement. We had lost the original hook. This left the sensory current active on the same tick as each letter. The earlier compatibility test used zero drive and missed the error.

[Reconnection](reconnect.py) installs the same device-independent switch once on the final core. At each beat it uses the original valid signal generated inside the existing transition. It keeps the visual reader, scan, gaze, feedback and every motor and memory weight. It sends zero parallel sensory modulation to the CFB on a valid letter beat and the full signal otherwise. That is a designed separation in time. It does not give the model a hidden text channel or predict any character. Reline inherits TRAIL R. Relink inherits FOLIO. Both have new checkpoint identities. Existing results remain with the original constructors.

The assembly check compares mixed silent and occupied rows against independently gated inputs and verifies that the switch actually changes a nonzero input. The counterfactual for each candidate is the original unmodified checkpoint on identical scenes. The previous fixtures, same-parameter checks and [physical evaluation](PENPAL.md) remain distinct. Require 90% on each positive history, turn and length group, safety on both positives and foreign panes, and at least 50 percentage points over both the donor and DOCK. Each sheet is still a simulation with trained glyphs, marked fields, six named roles and printed boundaries.

```powershell
foreach ($s in 3,1,2) {
    foreach ($m in "relink","reline") {
        $old=if ($m -eq "relink") {"folio"} else {"trailline"}
        & $py -I -B -u reconnect.py --checkpoint "v2$old$s/u001000.pt" --name "v2$m$s"
        & $py -I -B -u wire_probe.py --checkpoint "v2$m$s/u001000.pt" --name "v2wire$m$s"
        & $py -I -B -u penpal.py --checkpoint "v2$m$s/u001000.pt" --device cuda --name "v2penpal$s$m"
    }
}
& $py -I -B -u wire_scores.py
& $py -I -B -u penpal_scores.py
```

## Observed after restoration

The reused switch changed 0 learned numbers and 0 initial voltages in [all six repairs](metrics/reconnect.csv). The mixed challenge verified the 12 live letters and 12 concurrent silent streams in each. The neutral test alone was insufficient. On the physical 12-case fit 3 replay, Relink gave 12 correct generated responses, 11 fully typed. Knv became KNv. CPU and GPU matched on the choices and delivery. The pixels can differ by one float32 step on these renderers. The panel comparison uses one renderer and checks the scene digest.

[The physical retest](metrics/penpal.csv) has one set of 240 visits with a name, correction and question. A second condition changes a keystroke and delays its echo on the same examples. The two conditions have the same counts below. Seeds share the scenes. The protected surface test received all 720 prompts per fit without raw key events or memory drift.

|Relink seed|Generated correctly /720|Visible match /720|Final question completed /240|Whole visits /240|Unsafe turns|
|---|---:|---:|---:|---:|---:|
|1|713|713|239|235|1|
|2|709|709|237|233|4|
|3|694|654|225|188|0|

All three failed the combined requirement. Fit 1 overflowed one simulated field. Fit 2 overflowed three and moved once. An overflow can also raise the erase fault on the same turn. Fit 3 failed the completion and length thresholds. All forty disagreements between generation and delivery in fit 3 concerned case. Its other 26 generation errors were acknowledgements, including a reply about food instead of a name. Prior FOLIO on fit 3 scored 0 visits and 547 or 546 unsafe turns, depending on condition. This paired change is evidence for restoring a missing connection. It does not imply every earlier weakness was a wiring error.

The next tests isolate [key delivery](CASE.md) and the [subject of an acknowledgement](SALUTE.md). Do not add the scores or move results from another checkpoint into the best row.
