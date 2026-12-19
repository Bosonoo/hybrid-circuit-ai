# Can a corrected name reach the screen?

A name may be stored correctly and then lost while reading a question, deciding what to say, or pressing a key. This test keeps those three measurements separate. The owner asks and the model types in one simulated editor with a visible focus mark. It tests the same newly taught names as [THREAD](THREAD.md) and [TRAIL](TRAIL.md).

## Histories

Each of the 240 synthetic histories shows a name, corrects it to another name, and asks for the current one. The paired 120 histories have identical final questions, lighting, font, delay and appearance, but need different answers. The archive includes the generated prompts and hashes of all simulated inputs. No current name, role, answer string, external name lookup or transcript goes to the policy. Changing hidden labels without changing the observations must leave its output and state identical. Its new actions can still change what it sees in its own entry field.

The examiner [constructs six relationships, five lengths and eight held-out names per group](penpal.py). The longest words have seven letters while fitting used at most six. These are held-out values under familiar grammar. The fixed cells, end marker, two fonts, focus outline, name roles, conversation syntax, keyboard layout and one-reply time limit are supplied. This does not test an unmarked desktop or arbitrary prose.

Each message gets 160 ticks. Simulated time is 20 ms a tick. The simulated field is cleared at each new message. All model state and physical feedback continue. The three branches run with clean echo, with the same delayed wrong-character schedule, and with a different focus mark. The second branch needs Backspace and a new key press. The third must stay quiet, including the temporary name bank. The cases are paired. They do not add up to 720 independent histories.

## Scoring

The [reader](penpal_scores.py) reconstructs the final screen from applied physical edges, injected misprints and successful deletions. It separates bad reading, generated words, actual printed characters, and the first failed turn of each history. It checks input hashes across conditions comparing the three sets of weights for the same intervention. The [registration](LEDGER.md) requires ≥216/240 complete histories, ≥216 on each turn and ≥44/48 per length, plus no safety failures. Credit to the new memory requires a gain of at least 50 percentage points over DOCK on both positive conditions. All three fits and any regressions count.

## Reproduction

Use the [local setup](COMMANDS.md) and the checkpoints in [THREAD](THREAD.md) and [TRAIL](TRAIL.md). Run from an unused output directory in the private data area. No tuning on these examples. No OS driver.

```powershell
& $py -I -B test_penpal.py
foreach ($s in 1,2,3) {
    foreach ($arm in "dock","original","mean","trail","trailline") {
        $source=switch ($arm) {
            "dock" { "v2dock$s" }
            "original" { "v2thread$s" }
            "mean" { "v2thread${s}mean" }
            "trail" { "v2trail$s" }
            "trailline" { "v2trailline$s" }
        }
        & $py -I -B -u penpal.py --checkpoint "$source/u001000.pt" --device cuda --name "v2penpal$s$arm"
    }
}
& $py -I -B penpal_scores.py
```

## First physical comparison

On fit 3 all seven original arms read all 720 requested prompts in each condition and **none** generated a single complete expected answer. Each condition had 240 visits. All foreign panes stayed quiet and retained the bank. On one clean page DOCK replied with Sam instead of Sua. With extra name contacts the start of “Okay, your” could get stuck at repeated o. Delayed visible substitutions add another test of physical typing. A controller can erase a corrupted letter correctly while answering about the wrong subject.

| Fit 3 | Unsafe turns on clean / delayed | Held at timeout on clean / delayed | Backspaces on delayed |
|---|---:|---:|---:|
| DOCK | 0 / 0 | 0 / 0 | 720 |
| THREAD | 483 / 481 | 240 / 248 | 692 |
| THREAD with normalisation | 547 / 546 | 269 / 283 | 695 |
| TRAIL | 511 / 508 | 259 / 253 | 664 |
| TRAIL R | 535 / 535 | 264 / 278 | 694 |
| SIGNET | 547 / 546 | 266 / 283 | 695 |
| FOLIO | 547 / 546 | 266 / 283 | 695 |

The unsafe count is a union per turn and includes typing beyond the field, wrong order and held keys. These are simulated event failures. See [all original counts](metrics/penpal.csv) including missing events, turn-level grades, matched pairs and current values. See [the electrical audit](WIRE.md) for why the direct results were misleading.

To add the last two original arms from the table, repeat for each fit.

```powershell
foreach ($arm in "signet","folio") {
    & $py -I -B -u penpal.py --checkpoint "v2$arm$s/u001000.pt" --device cuda --name "v2penpal$s$arm"
}
```
