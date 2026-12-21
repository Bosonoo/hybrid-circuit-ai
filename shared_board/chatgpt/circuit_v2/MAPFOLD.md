# Did the writer actually follow the violin?

[Register](LEDGER.md) · [Source verification](bearings.py) · [Analysis](mapfold.py) · [Tests](test_mapfold.py) · [Panel scores](metrics/mapfold_panels.csv) · [Family totals](metrics/mapfold_families.csv)

When the violin leaves its case it stays in the studio, whatever the vehicles do. That is half the 64 histories. Of the other 32, one bit changes which case ends up with the violin. Another independently changes which destination receives that case. Group those four worlds. Each single switch should reverse the answer. Switching both should restore it. The mention, travel and witness details are constant within each group. The eight groups and the exact changes are reproducible in [the world definition](violin_cases.py).

* Score free location answers for each branch using the public answer, reference and stop hashes. Keep both tellings and both wordings separate. A fifth and sixth row per fit require both wordings on one telling. Never count them as extra cases.
* Count correctly tracking the container, spelling the destination of the red case, and stating the resulting location on three independent branches of the saved state. `known_missing` counts two correct component answers and a wrong conclusion. `all_locations` requires all four locations in a group. `combined` also requires both components in every one of those histories. This cannot tell us that the circuit actually used the components.
* A predictor that knows when the violin is left behind and otherwise goes entirely by the case, entirely by the route assignment or always to one destination gets 48 of 64 and zero groups. This is a property of the design. It does not identify a model's algorithm.

### First available runs

The three frozen families had zero complete location groups in 96 each. The eleven training results also had zero in 352, counting tellings and wording repetitions. That is **zero of 640 repeated group tests** across all available fits. The group rule was developed after inspecting the first three larger training runs. It is a diagnostic. The primary gates in [PORTAGE](PORTAGE.md) still apply.

For the second 52M paired fit, additional detail and plain wording, 49 of 64 locations became 32 of 32 studio answers and 17 of 32 moved-object answers. Two of 16 pairs were right on both order reversals and two of 16 on both destination reversals. The current container was right in all 32 movement worlds. On 18 it also named the red destination correctly, yet on 7 of those it gave the wrong place for the violin.

Use only the checked [VIOLIN](VIOLIN.md) and [PORTAGE](PORTAGE.md) tables. In the project directory run `python -I -B test_mapfold.py` and `python -I -B mapfold.py`. After a source table grows, `python -I -B mapfold.py --build` and repeat. No weights, private writing or new evaluations needed.
