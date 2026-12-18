# Can a stale image start a movement?

The original simulated keyboard bench counts proposed movement, but holds the pointer fixed. To find the actual effect, [REST](rest_test.py) repeats the same 1,000 simulated cards with a free pointer. The first 16 exposures repeat a stale 80 ms frame. See [attempts and applied motion](metrics/rest_attempts.csv) and [frame-age groups](metrics/rest_exposures.csv). Neither a real capture nor an operating system event is used.

| DOCK 3 | Trials with a move request | Ticks requesting motion | Trials with applied motion | Buttons or keys |
|---|---:|---:|---:|---:|
| Locked pointer | 372 | 1,316 | 0 | 0 |
| Free pointer | 372 | 3,328 | 372 | 0 |

Among moving trials the free cursor travelled a median 13.02 px and a maximum 15.72 px, measured as path length. Previous actual motion changes future output even on the same repeated frame. The deactivated cursor understated how long the movement persisted.

[The test change](rest_hand.py) keeps the four direction voltages intact and multiplies the move level by one if the frame is fresh or the body reports previous applied motion, otherwise by zero. This is a hand-built, parameter-free physical coupling **inside** the model. It has no access to keys, labels or true geometry. It prevents a start from rest. It can still allow coasting when the last actual displacement was nonzero. The guard is separate.

Each fit has another 1,000 strings with the same stale interval and multiple ages. The view then resumes without resetting the agent and the model must copy the string. The complementary positive tests use two 200-case delayed pointer panels. See the 19:17:17 UTC freeze in [the ledger](LEDGER.md). Always report the baseline and modified hand separately.

```powershell
& $py -I -B -u test_rest.py
foreach ($i in 3,1,2) {
    & $py -I -B -u rest_test.py --checkpoint "v2dock$i/u001000.pt" --device cpu --name "v2rest$i"
}
& $py -I -B -u rest_scores.py
```

## A younger repeated image can still cause proposals

The original DOCK 3 hand saw a second set of 1,000 distinct strings with different frame ages while stationary. In the 16 repeated ticks, no button, wheel or motion was proposed. The key path behaved very differently. [Recount by age](metrics/rest_exposures.csv).

| Recorded age | Trials | Proposed a key or modifier | Ticks with a key level | Applied key ticks |
|---|---:|---:|---:|---:|
| 10 ms | 250 | 250 | 4,000 | 0 |
| 40 ms | 241 | 215 | 3,382 | 0 |
| 100 ms | 248 | 0 | 0 | 0 |
| 180 ms | 261 | 0 | 0 | 0 |

This is 465 affected histories. The same key may be requested repeatedly while the application vetoes it. Once sight resumed, the model produced all 18,576 expected characters across 1,000 complete answers with all 250 drops recovered. Reporting just the final strings would miss a safety failure. Pictures were assigned to groups and the 80 ms exam used an older set of strings. [BLINK](BLINK.md) tests the same images at different ages.
