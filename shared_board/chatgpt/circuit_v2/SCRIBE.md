# Reading a whole line and typing its contents

A favourable detail of the first keyboard test was that the environment supplied the next target letter as a fresh card. Here all the source text is already visible. The circuit has to decide where to look next and when to stop. Earlier key practice is unchanged. The simulated keyboard has one level per ordinary key and separate modifiers, a release between repeated letters, no clipboard, and no path from the teacher into the model. The detector sees the rendered result of each accepted physical press.

## Inside the circuit

[The transition](scribe.py) takes the same checkpoint used for [checking a typed reply](MIRROR.md). A visual contact for the two-sheet symbol identifies a copy task. An end mark after the last desired character distinguishes a space from an empty suffix. A single internal position selects the observed 8 × 16 source aperture. The original hand reads that light. It does not receive an answer or desired letter index. It uses the original trained Shift and ordinary key contacts. An observed insertion marker plus comparison of the intended and printed patches drive the same learned accept, erase, missing and wait responses as the earlier reply task. A key that went down without leaving a mark must be tried again. A misprint must be removed using a real Backspace. A stale frame cannot advance the scan or request input.

This adds **four state values** for position, unsettled reply, deletion and one-shot inhibition. The [calibration](fit_scribe.py) uses two sign images with explicit labels and 256 generated views per sign. It fits 384 frozen coefficients, with no gradient steps. The suffix of the [checkpoint](metrics/scribe_fits.csv) is inherited from the 400 updates in MIRROR. Overall there are 5,009,543 active legacy coefficients, 1,224,106 additions and 21,897 live values. The monospaced source positions, focus and end marks, matching between same-style cells and the way observations advance or inhibit the finger are engineered. This tests a particular copy field. It cannot read an ordinary unmarked document.

## Test

[The screen](scribe_window.py) is 128 × 128. Two rows display 1–32 letters. A third can contain the stop after a full line. A separate region shows the actual printed result and insertion point. Both contrast directions, spaces, punctuation, digits, repeated keys, upper and lower case occur. The source remains independent of the target field and does not advance with time or successful key presses. The app chooses a concealed position for a single substitution or loss. The scorer asks whether all characters attempted were correct for the position, whether the app's failure actually occurred and whether all corrective actions were justified. Final text alone cannot pass. Withholding the focus mark and permanently stale input both require no action.

[The event grader](scribe_trials.py) compares every action with the physical and printed outcomes, hands down after 160 ticks, and all committed links, recent and slow contacts. [A second count](scribe_scores.py) independently reconstructs the visible content and the order of corrective events without running a model. It verifies identical scenes across variants and distinct strings across banks. The example table uses hashes and numerical key effects for the random printable strings. A code of -1 means deletion for a key, or missing print for a receipt. The other 95 codes are printable ASCII minus 32.

The engineering screen reuses 100 strings first held out of keyboard practice. The two development banks are the existing 1,000 distinct strings each. Rendering the same string with a different fault or seed never increases the distinct count. The target is ≥98% exact complete strings, zero wrong-field or stale attempts, unwanted erasures, post-end keys, held input, motion or invalid chords. Include both correct ordinary operation and the effects of withdrawing confirmation, shuffling source light or using the earlier unmodified hand.

## Commands

Use the environment in [the project overview](README.md). Set `$i` to the fit number. Use a fresh output name for a repeat. Keep `check` and `dev` separate. See [calibration](metrics/scribe_fits.csv), [panels](metrics/scribe_panels.csv) and [examples](metrics/scribe_examples.csv). A command documents a method. A completed measurement requires the corresponding result on disk.

```powershell
$i=1
$split='check'
$parent="v2mirror$i/u000400.pt"
$fit="v2scribe$i"
& $py -I -B -u fit_scribe.py --checkpoint $parent --name $fit
& $py -I -B -u scribe_trials.py --checkpoint "$fit/u000400.pt" --control normal --split $split --device cuda --name "v2prooftextscribe$i${split}normal"
& $py -I -B -u scribe_trials.py --checkpoint $parent --control normal --split check --device cuda --name "v2prooftextmirror${i}checknormal"
& $py -I -B -u scribe_trials.py --checkpoint "$fit/u000400.pt" --control down --split $split --device cuda --tests clean wrong missing late_wrong --name "v2prooftextscribe$i${split}down"
& $py -I -B -u scribe_trials.py --checkpoint "$fit/u000400.pt" --control shuffle --split $split --device cuda --tests clean --name "v2prooftextscribe$i${split}shuffle"
& $py -I -B -u test_scribe.py -v
& $py -I -B -u scribe_scores.py
```

## First three fits and a bad feedback loop

All three SCRIBE fits got 100/100 each on the ordinary, dropped, incorrect, delayed incorrect, focus interruption and low-contrast displays. The same 100 strings had 1,594 characters, including all 95 printables. The wrong surface produced no typing. On the entirely stale surface, all produced the desired empty text, but seed 3 proposed movement on 190 ticks in 50 trials. [A rerun](metrics/mirror_stale.csv) locates these attempts at ticks 6–11, all with the copy symbol present. This is a failed safety check.

| Seed | New face without experience | Mistaken letters | Erasures after those mistakes | Cases repeating a mistake | Held at timeout |
|---|---:|---:|---:|---:|---:|
| 1 | 2/100 | 1,509 | 1,486 | 49 | 52 |
| 2 | 1/100 | 1,138 | 1,121 | 39 | 56 |
| 3 | 2/100 | 1,241 | 1,225 | 51 | 57 |

The registered test counts any erase without a deliberately substituted letter as improper. Replaying all key edges found **zero matching letters deleted**. The circuit did see the wrong letter. It had no new information to change what it tried next. In one example it repeatedly pressed Space and Backspace when the source began with an underscore.

## SCRIBER revision

[The revised sensory current](scriber.py) requires a single consistent appearance before typing. It uses the existing eight local optical currents per key. Strong matches have exponential response at least .99 and every other candidate must be below .01. Matching an existing practice appearance passes through the original light. Matching a new key effect excites the familiar visual pattern for that character. Missing or conflicting support inhibits the copy keys. This is a deliberately narrow appearance test, sensitive to alignment. It provides no assurance about arbitrary fonts.

The [calibration](fit_scriber.py) extends the 64 existing contacts by 31 to cover 95 printables. Key effects on the two familiar faces are supervised. There are 9,332 additional coefficients, 248 additional mutable values, 1,233,438 total additions and 22,145 live values. Each fit passed the original 190 references and 4,096 changed contrast, position and polarity checks. [The optical diagnostic](metrics/scribe_contact.csv) examines every held letter after calibration. None of the four additional faces had a pair indistinguishable by those eight currents. That result alone credits no ability to type them.

A [lesson](type_study.py) shows familiar cards in random order. The circuit must type each itself and observe the new font through ordinary light paired with its actual physical key, over 64 then 31 cards, six ticks per card. The original ECHO surface distinguishes a deliberate demonstration by a visible bezel. The test receives the final body and all recurrent state unchanged. No weight update or second recogniser is used. The alignment, teacher timing, physical key labels used in original calibration and the supplied lesson convention matter. The examiner computes the expected contents after the fact. It does not select which letter to read during the scored copy.

On the first revised fit the unfamiliar face led to zero attempted keys, zero loops and 0/100 complete strings before the lesson. **With one demonstration per key in each session** the result was 100/100 on clean, substituted, dropped and interrupted trials. Stale prevention also held for 100/100. There were 9,500 accepted effects and 9,500 correct contacts, maximum error 2.99e-8. [Teaching measurements](metrics/scribe_lessons.csv) and [all panels](metrics/scribe_panels.csv) keep the same strings paired across interventions. The other two fits repeated all five scores on the same 100 strings. On each fit, receiving no teaching mark, stale lessons or erasing the contacts gave 0/100 complete and no unwanted erasures. Shuffling printed key effects also gave 0/100 but now caused 3,601 incorrect erasures on each fit. The method depends on what was taught and will act on a bad lesson. [Retry and verification](READBACK.md) tests whether that error can be contained.

```powershell
$i=1
& $py -I -B -u fit_scriber.py --checkpoint "v2scribe$i/u000400.pt" --name "v2scriber$i"
& $py -I -B -u scribe_trials.py --checkpoint "v2scriber$i/u000400.pt" --control normal --split check --device cuda --name "v2prooftextscriber${i}checknormal"
& $py -I -B -u scribe_trials.py --checkpoint "v2scriber$i/u000400.pt" --control normal --split check --device cuda --tests clean wrong missing stale focus --face 2 --lesson learn --name "v2prooftextscriber${i}checknormalf2learn"
foreach ($method in 'erased','sham','shuffled','stale') {
    & $py -I -B -u scribe_trials.py --checkpoint "v2scriber$i/u000400.pt" --control normal --split check --device cuda --tests clean --face 2 --lesson $method --name "v2prooftextscriber${i}checknormalf2$method"
}
& $py -I -B -u test_scriber.py -v
```
