# Checking what the app actually printed

The earlier keyboard was trained on a private simulated field which could refuse a key. The model could tell that the press had gone missing from its **body feedback**. Here the hardware always registers the press. The application can swallow the letter or show a different letter. Only another look at the field reveals the problem.

## What changed

[MIRROR](mirror.py) extends [PHRASE](PHRASE.md) without changing the inherited weights. There is a visual insertion bar in the next cell. The two patches on either side of an expected change expose the visual effect of the physical key. The calibrated eye compares that effect with the intended character. A linear contact learns whether to accept, erase, retry or wait. A second learned contact selects a physical ordinary key for the correction. One recurrent field carries the pending letter, confirmed count, enabled flag, erase request and one-shot inhibition. [Three changed lines](mirror_edge.py) prevent an unconfirmed edge advancing language generation. The same output is free to fire again when the inhibition clears. Both receipt gating and the release before a second press are engineered. A test compares the rest of that transition with its source.

The application does not know which letter should come next. It can only modify its buffer in response to actual accepted keys. An erroneous Backspace removes a real preceding character. The model receives the rendered image, time and its physical feedback. See [the simulated application](mirror_window.py) and [the scorer](mirror_visits.py). Focus and the appearance of the insertion bar are aligned conventions. Letters use two familiar monospaced faces, 8 × 16 pixels. A random one-frame delay is injected at the affected key in the delayed conditions. There is no OCR service, response injection, external correction or OS input.

## Training and replay

We froze PHRASE, fitted 272 new coefficients and kept 69 additional numbers in the live state. This gives 5,009,543 active inherited coefficients, 1,223,722 additions and 21,893 live values. Each of three fits used 400 Adam updates at .03, with global clipping at 1. Each batch contained 256 generated feedback examples. Extra supervision was the four-way response and which physical correction key to use. The new fit saw no dialogue. [Settings and losses](metrics/mirror_fits.csv) and [update records](metrics/mirror_updates.csv) come from the local result files.

| Seed | Initial loss | Last loss | Held optical responses | Exact continuation |
|---|---:|---:|---:|---:|
| 1 | 7.65324 | .000446 | 4,096/4,096 | 10/10 |
| 2 | 6.58982 | .000335 | 4,096/4,096 | 10/10 |
| 3 | 11.07654 | .000492 | 4,096/4,096 | 10/10 |

The new process reloads step 200. Batch draws, training losses, weights and optimizer state must match steps 201–210 exactly. All 1,024 held examples of each type were correct on each fit. [Isolated responses](metrics/mirror_calibration.csv) do not establish interaction success.

## First paired interaction

A visit introduces a favourite colour, corrects it and asks the circuit to recall it. All three typed replies must be exact. The screen uses the same histories with different application behaviour, so rows cannot be added together as independent visits. On the first eight visits for fit 1, both checkpoints completed all eight clean visits, all eight with delayed good feedback and all eight without a visible insertion bar on the ordinary display. Both stayed silent on the eight foreign fields.

| Application fault | PHRASE | MIRROR | MIRROR Backspaces |
|---|---:|---:|---:|
| Dropped letter | 0/8 | 8/8 | 0 |
| Dropped letter with delay | 0/8 | 8/8 | 0 |
| Wrong letter | 0/8 | 8/8 | 24 |
| Wrong letter with delay | 0/8 | 8/8 | 24 |
| Wrong letter without the insertion mark | 0/8 | 0/8 | 0 |

One proposed **y** at tick 54 appeared as **d**. The circuit pressed Backspace at 56 and **y** at 58. The failure without the insertion mark shows this is narrow evidence. A plain display without this kind of acknowledgement remains unsafe to rely on for typing. See [panels](metrics/mirror_panels.csv), [paired changes](metrics/mirror_paired.csv) and [key traces](metrics/mirror_examples.csv). The [independent recount](mirror_scores.py) rebuilds the fields from physical events, without loading a model.

## Commands

Use the Python environment from [the project overview](README.md) and new run names for any repeat. Leave checkpoints under the private data root. The `dev` split is two batches of 64, conditional on the engineering check. Commands describe the settings. Only scored rows above and in the tables establish results.

```powershell
$i=1
$source="v2phrase$i/u000600.pt"
$fit="v2mirror$i"
& $py -I -B -u fit_mirror.py --checkpoint $source --name $fit
& $py -I -B -u fit_mirror.py --checkpoint $source --name "${fit}history" --resume "$fit/u000200.pt"
$split='check'
& $py -I -B -u mirror_visits.py --checkpoint "$fit/u000400.pt" --split $split --device cuda --name "v2proofkeymirror$i$split"
& $py -I -B -u mirror_visits.py --checkpoint $source --split $split --device cuda --name "v2proofkeyphrase$i$split"
& $py -I -B -u joint.py --checkpoint "$fit/u000400.pt" --tests short ghost --device cpu --name "v2mirrorreshort${i}cpu"
& $py -I -B -u test_mirror.py -v
& $py -I -B -u mirror_scores.py
```

## The fault that survived on seed 3

Seeds 2 and 3 replicated the 8/8 repairs in all four application-failure conditions. Neither succeeded without the return mark on a substituted letter. A delayed correct receipt failed on the third fit, with 7/8 complete visits. The single error had a disproportionate effect.

When the comma appeared one frame late at index 7, all three fits accepted it at tick 55. At tick 56 the third fit pressed Shift and Space at the same time. The application printed a space. The learned physical return only knew the unshifted form. The circuit failed to count that letter, repeated the space and then sent **y** until timeout. [The recorded traces](metrics/mirror_trace.csv) show both modifier levels and the speech counter.

The earlier recount stopped at 57 attempted letters versus a visible 48. A diagnostic version still required those totals to agree. The updated grader reconstructs the real 48-cell capacity. Every additional letter counts as an overflow and fails the visit. The independent recount and a regression check cover this case. No model or application change was made for this measurement.

```powershell
& $py -I -B -u mirror_visits.py --checkpoint v2mirror3/u000400.pt --split check --device cuda --tests late late_missing late_wrong foreign plain blind --name v2proofkeymirror3checkcapacity
foreach ($i in 1,2,3) {
    & $py -I -B -u receipt_trace.py --checkpoint "v2mirror$i/u000400.pt" --ticks 68 --name "v2receiptlevel$i"
    & $py -I -B -u receipt_trace.py --checkpoint "v2scribe$i/u000400.pt" --ticks 160 --motor --name "v2staletrace$i"
}
```
