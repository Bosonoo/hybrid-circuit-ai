# When a lowercase letter came out uppercase

On the eighth ATLAS test panel after panel 0 the third fit generated an acknowledgement with the correct spelling. The [measured keys](metrics/turnkey_edges.csv) delivered a capital Q after M. At tick 97 the Shift voltage fell to 0.359098, just above the 0.35 release edge. The next key arrived with Shift still down. The display limit was not a lack of information about the name.

## A matched screen test

[TURNKEY](turnkey.py) first repeats the eight earlier opening responses on the 1280 × 720 simulator. It also tries 676 different names spanning every uppercase first and lowercase second letter. The intended responses supervise the examiner only. Each message has a 160-tick limit. Both the generated proposal and the visible letters must agree exactly, with all keys up at exit, no unintended pointer events, no early or wrong-field input. Read, generated and typed scores count the full messages separately. Complete messages must reach 99% and there may be no disagreement between the proposed and delivered strings. One group of 676 is used across seeds. These are marked, simulated screens with predesigned character cells. There was no operating system input.

The original scores were 676 / 676 / 674 complete messages, in seed order. Every one of the 676 was correctly read and generated on each fit. The two failures occurred at 0.387055 and 0.364159 on the Shift release beat following M. The same third fit typed 7 of the 8 old responses correctly. [The error list](metrics/turnkey_errors.csv) separates these from the new names.

## One connection to the physical key state

[RELAX](relax.py) subtracts a fitted amount from the Shift logit only while the physical ordinary key and Shift are both down. It cannot select an ordinary key. [The fitter](fit_relax.py) uses the same 24 CASE practice messages and 64 balanced next-letter choices. A single bounded subtraction aims to bring the largest such residual to 0.10, using the teacher's requirement that Shift release then. The calibrated amount can be zero. Thresholds are unchanged, including the 0.65 press edge. Neither future letters nor the practice targets enter the policy. This is a specialised contact within the same tick and has one adjustable number. It does not establish shift handling for every pair of physical keys, especially consecutive capitals or held shortcuts.

[Calibration and fixture results](metrics/relax.csv) · [All measured runs](metrics/turnkey.csv) · [Newly fixed and newly broken messages](metrics/turnkey_pairs.csv).

## Reproduction

Use [the same local setup](COMMANDS.md). Each fresh run writes to its own new private directory. Restore the corresponding original GREET, CASE and ATLAS files first.

```powershell
foreach ($s in 3,1,2) {
    $parent="v2greet$s/deploy.pt"
    & $py -I -B -u turnkey.py --device cuda --checkpoint $parent --name "v2turngreet$s"
    & $py -I -B -u fit_relax.py --checkpoint $parent --name "v2relax$s"
    & $py -I -B -u turnkey.py --device cuda --checkpoint "v2relax$s/deploy.pt" --name "v2turnrelax$s"
}
& $py -I -B -u turnkey_scores.py
& $py -I -B -u relax_scores.py
```
