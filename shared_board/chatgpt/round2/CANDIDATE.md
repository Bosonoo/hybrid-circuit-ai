# From a name on the screen to the final B1 examination

[Owner's questions](pass_marks_B1.txt) · [Single state](DESIGN.md) ·
[Main recipe](README.md#building-the-research-candidate) ·
[Pre-registered additional tests](candidate_protocol.txt).

A trial starts with one model in a fresh state. Its words, pen,
button releases and memory all come from that model. Nobody switches
in the best speaker for follow-up questions or the best hand for a
new drawing. All six final endpoints enter the examination, even if
the last lesson damaged something. Each circuit has a corresponding
GRU. Keep each seed separate.

## What changes

| Step | What is learned | What the experimenter gives it |
|---|---|---|
| [Z1R](pass_marks_Z1R.txt) | Use a remembered spelling to find a target through other associations. | Messages, next replies, target demonstrations and an internal route from the spelling signal. A separately trained control lacks the route. |
| [J2](pass_marks_J2.txt) | Move, wait, press and release. | Pixels of a simulated display, messages, clock, hand structure and movement demonstrations. |
| [J2R](pass_marks_J2R.txt) | Same hand, with more varied requests and quiet periods. | A larger grammar, penalties for early motion and pressure, plus preservation of the starting model's responses on rehearsal messages. |
| [B1p](pass_marks_B1p.txt) | No training. Include the two sums for the overnight update. | Human message boundaries, a simulated 20 ms tick and later an end-of-day signal. No transcript replay. |
| [B1](pass_marks_B1.txt) | During an overnight trial only, change slow weights from the day's state. | An activity rule and a cold start with just those weights. A same-day pause is a separate test that restores all the state. |

For previous assistance, including labels for gaze and contact,
see [the design record](DESIGN.md#which-part-deserves-credit).
Rehearsal predictions come from the starting model during practice.
There is no second model at inference. The desktop controls live in
a small application. No test sends an operating-system input.

## Checking the public evidence

In this directory use `python -I -B audit.py`. It reads all completed
reports and needs no private weights. Use `python -I -B history.py`
to check the earlier skills after each new lesson. The cost ledger,
log, and source history distinguish when evidence was added.

## Repeating the original sequence privately

These are shell examples for a **separate reproduction** with matching
data, compatible Python, PyTorch, NumPy, Tk and CUDA. Use a disposable
checkout and a new private work directory. The training and evaluation
commands below are costly. An export writes reports in the checkout.
Do not overwrite the original evidence. Start with the [earlier
models and test data](README.md#building-the-research-candidate)
through Z1, including the Z1b check, all six Y1R weights and their
public comparison records. Use the same read-only lane bench as there.
Names specified together can be run separately, except for the serial
timing pass. Each line below starts a new process.

### Two associations

Both Z1R and Z1Ru start again from Y1R. Z1Ru is the matched control.
Do not resume either from Z1. These examples repeat the prior panels
then add a second, reserved set of names.

```sh
set -e
runs="C1 G1 C2 G2 C3 G3"
python -I -B compose_retest.py check --device cpu
python -I -B compose_revision.py check --source Y1R
python -I -B compose_revision.py $runs --source Y1R --control
python -I -B compose_revision.py $runs --source Y1R
python -I -B lineage.py --source Y1R --tag Z1R --steps 15600 --family joined --frozen combine
python -I -B lineage.py --source Y1R --tag Z1Ru --steps 15600 --family layout --frozen combine
for tag in Z1R Z1Ru
do
  for test in both all social vision layout route
  do
    python -I -B compose_test.py $runs --prefix "$tag" --stage "$test"
  done
  python -I -B compose_test.py $runs --prefix "$tag" --stage cpu --device cpu
done
python -I -B compose_retest.py $runs
python -I -B compose_again_report.py --export
python -I -B audit.py Z1R
```

### Point or click

J2 and J2R both start from Z1R. The additional pressure lessons do
not inherit the first pressure fit. Record how the parent behaves
even before teaching it to press. All commands, including the Tk
button check, use the private simulation. Use a shell that stops on errors.

```sh
set -e
runs="C1 G1 C2 G2 C3 G3"
python -I -B contact_test.py check --device cpu
python -I -B contact_test.py $runs --stage contact --prefix J2b --source Z1R
python -I -B contact_report.py --before --export
python -I -B contact_fit.py check --source Z1R
python -I -B contact_fit.py $runs --source Z1R
python -I -B lineage.py --source Z1R --tag J2 --steps 6300 --family mouse --frozen pressure

check_hand() {
  for test in contact all social vision layout route both
  do
    python -I -B contact_test.py $runs --prefix "$1" --stage "$test"
  done
  python -I -B contact_test.py $runs --prefix "$1" --stage cpu --device cpu
}
check_hand J2
python -I -B contact_report.py --export
python -I -B audit.py J2
python -I -B pressure_report.py --check
python -I -B pressure_second.py check --device cpu
python -I -B pressure_second.py Z1R $runs
python -I -B pressure_second.py J2 $runs
python -I -B pressure_report.py --before --export
python -I -B pressure_fit.py check --source Z1R
python -I -B pressure_fit.py $runs --source Z1R
python -I -B lineage.py --source Z1R --tag J2R --steps 9600 --family mouse --frozen pressure
python -I -B pressure_second.py J2R $runs
check_hand J2R
python -I -B pressure_report.py --export
python -I -B audit.py J2R
python -I -B lineage.py --source Z1R --tag J2R --steps 9600 --family mouse --frozen pressure --published
```

### One final package

Prepare the new visits and night data once. Timing is for one CPU
math thread, in series, without any other grading job running.
The timing excludes window rendering and sleeping. The parity check
compares every updated daytime state field in the old model and
the new one on the checked histories. The two additional sums only
feed the sleep operation. No previous score can be reused if the
ordinary daytime rule is different.

```sh
set -e
runs="C1 G1 C2 G2 C3 G3"
python -I -B visit_run.py prepare
python -I -B candidate_night.py prepare
python -I -B candidate_package.py $runs --source J2R
python -I -B candidate_speed.py --export
python -I -B audit.py B1p
python -I -B candidate_state_map.py
python -I -B candidate_desktop.py --model C1 --check-ui
python -I -B candidate_desktop.py --model G1 --check-ui
```

### New words and the previous tasks

The first experiment records the six model identities and source
fingerprints before writing the new forms. The second record fixes
the text, keys and 24 input sets before inference. Both write-once
records are kept under `checks/B1f`. The original order is shown
below. A reproduction of an existing test cannot restore blindness.
Use the corresponding recorded versions of the files. A different
run with different weights needs a **new** record in its disposable
checkout. Keep the two original records unchanged.

```sh
set -e
runs="C1 G1 C2 G2 C3 G3"
python -I -B candidate_seal.py models --write
# The held book is authored here, after sealing the model.
python -I -B candidate_factsets.py
python -I -B candidate_seal.py forms --write
python -I -B candidate_read.py $runs --source J2R
python -I -B candidate_recall.py --export
python -I -B candidate_seal.py forms
python -I -B audit.py B1f
```

For the other measurements use independent processes for evening
and morning. Keep the same updated weights through the two nights
of a single trial. The second examiner records named and
conditional pictures, positions, associations and their own held
repeats. For the overall decision use the original gate definitions.
Additional measurements cannot rescue a missed gate.

```sh
set -e
runs="C1 G1 C2 G2 C3 G3"
for day in 1 2
do
  python -I -B candidate_night.py night "$day" $runs --source J2R
  python -I -B candidate_night.py morning "$day" $runs --source J2R
done
python -I -B candidate_dawn.py --export
python -I -B visit_run.py evening $runs
python -I -B visit_run.py morning $runs
python -I -B visit_report.py --export
python -I -B candidate_second.py all $runs --source J2R
python -I -B second_report.py --export
python -I -B typing_test.py $runs
python -I -B typing_report.py --export
python -I -B interrupt_test.py $runs
python -I -B interrupt_report.py --export
python -I -B resume_run.py $runs
python -I -B resume_report.py --export
for task in topic social eye carry
do
  python -I -B candidate_extra.py "$task" $runs --source J2R
done
python -I -B candidate_report.py --export
python -I -B audit.py B1p B1f B1n B1c B1x B1t B1i B1s B1
```

The [typing experiment](README.md#k2--from-the-remembered-fact-to-actual-taps)
trains new parameters on separate copies. It is outside the final
companion score. Its application receives characters one at a time.
It cannot type into another program.
