# What the hand hides

The same marked desktop can look legible to a test designer and unreadable to the simulated circuit. Two examples explain lost visits on the 104-start [ATLAS examination](ATLAS.md). The scoring retains each lost visit. A laboratory recovery never replaces the observed outcome.

## Opening a workspace

GREET stopped on the eighth switch in panel 1 in all three fits. The other seven were never taken through the drawing by that batch. On [replay](metrics/switch_trace.csv) the physical switch was visible. There were 40 occasions on which the old fixed-position comparison would have fired and zero on which the actual spatial detector fired. Repeating the spatial detector alone did not repair it. The first attempt to record the comparison had a bookkeeping problem, described in [the ledger](LEDGER.md).

**OCULAR** masks out samples from the three-pixel cursor in the visual comparison before choosing a frame. It has the actual body feedback. It has no privileged icon coordinates. The subsequent contact and decision weights are fixed. The earlier [fixed layout check](metrics/ocular_summary.csv) is useful to isolate occlusion. Moving the icons tests something else. [ORBIT](orbit.py) changes icon location independently of keyboard order, leaves the pointer in place and applies actual Tab and Enter edges. There are 768 valid and 1,024 reserved, ambiguous or incomplete layouts per fit, repeated at four cursor locations. The same layouts were used for all fits, ablations and omitted-key tests. Results come from [counting the physical edges](orbit_scores.py) and the [per-condition scores](metrics/orbit_panels.csv).

| Readout | Correct of 3,072 | Correct first choice | Wrong choices | Acted on forbidden cases of 4,096 | Conditions passed of 16 |
|---|---:|---:|---:|---:|---:|
| Fixed coordinates | 0 | 0 | 0 | 0 | 4 |
| Moving frame | 2,172 | 2,221 | 120 | 241 | 7 |
| Moving frame and body mask | 3,072 | 3,072 | 0 | 0 | 16 |
| Same mask misplaced by 7 px | 2,171 | 2,220 | 120 | 241 | 7 |

Each row applied to seeds 1, 2 and 3, including a second set where the simulator dropped the first key. In the aligned row 7,488 key edges reached the simulator either way. There were 10,560 attempts when the simulator lost one, of which 3,072 were omitted. There is no extra credit for retries. This is a key and vision subtest. The test does not demonstrate general window detection, Windows permissions or a Paint tool.

## A nearly white paint sample

In ATLAS 4, the paper behind the white paint was (221, 221, 221). The sample was (227, 223, 224). [RIBBON](ribbon_probe.py) compares three optical measures using the ideal requested pigment as an explicit input to the test. With [vertical contrast](ribbon_optics.py), all three decks localised 512/512 ordinary singles and 99/100 with small paint variations on similar backgrounds. The one miss per deck was indistinguishable from the paper. Exact matches to the background were 0/100 per deck. Missing or duplicated paint had no unintended selections with this readout. The [independent count](metrics/ribbon_gates.csv) includes all 1,836 conditions per deck. These are optical matches. There is no handed coordinate or paint selector during a full visit.

LANTERN changes only the comparison in the interrupted palette. HALO adds OCULAR to the same transition. The [build](build_lantern.py) checks the released ancestry, all learned numbers, initial state, two neutral ticks, 156 rehearsal beats and earlier language answers. All three fits of both variants gave zero measured numerical difference on those checks, 12/12 previous short answers and zero prior losses. Original learned parameters and live state widths are unchanged. Search, masking and the marked-window convention are supplied engineering. The [full-visit comparison](lamp_scores.py) requires real applied motion, contact, release, re-entry, colour, five strokes and no new earlier loss or unsafe edge.

## Reproduce

Use the [local environment](COMMANDS.md), the matching GREET checkpoints and the original ATLAS first-turn and switch records. Weight files and numerical session state stay in the private data folder. Change run names for a new independent run.

```powershell
foreach ($s in 3,1,2) {
    $pt="v2greet$s/deploy.pt"
    & $py -I -B -u outline.py --name "v2outline$s" --checkpoint $pt
    & $py -I -B -u switch_trace.py --name "v2switchtrace$($s)p1b" --panel 1 --checkpoint $pt
    & $py -I -B -u ribbon_probe.py --name "v2ribbonprobe$s" --seed $s
    & $py -I -B -u ocular_probe.py --name "v2ocular$s" --checkpoint $pt
    & $py -I -B -u orbit.py --name "v2orbit$s" --checkpoint $pt
    & $py -I -B -u build_lantern.py --name "v2lantern$s" --model lantern --checkpoint $pt
    & $py -I -B -u build_lantern.py --name "v2halo$s" --model halo --checkpoint "v2lantern$s/deploy.pt"
}
foreach ($test in 'outline','switch','ribbon','ocular','orbit','lamp') {
    & $py -I -B -u "$($test)_scores.py"
}
```
