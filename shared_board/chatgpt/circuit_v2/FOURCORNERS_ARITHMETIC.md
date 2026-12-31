# FOURCORNERS | Exact arithmetic for the margin supplement

[Secondary analysis](FOURCORNERS_MARGINS.md) · [Computation](fourcorners_margin.py) · [Tests](test_fourcorners_margin.py)

With the main outputs already checked, run the following in new processes. Append --elapsed with the whole seconds already spent on the additional checks, rounded upward. Use --write only on the forward command for the initial archive. Verification of the public arithmetic omits WORK, in which case PyTorch and checkpoints are unnecessary.

```text
python -I -B test_fourcorners_margin.py -v
python -I -B fourcorners_margin.py WORK
python -I -B fourcorners_margin.py WORK --reverse
```

**Encoding.** The inputs are the float32 logits after the last operation. The stored integer for each logit is its exact value multiplied by 2^149. The score columns retain the assigned logit, the other training version's answer logit evaluated in this network and the best competing logit among the 22 alternatives. The decision table uses zero-based answer labels and 23 for ties. Pair index -1 denotes the intact example. Otherwise divide the index by 115. The quotient is the row-source index and the remainder the column-source index. Only source pairs with a perfect completion are eligible. Only the main direction and regularized fits enter.

**Derived quantities.** Unscaled differences of these integers remain in units of 2^−149. Radius numerators use units of 2^−150. The threshold is the exact stored value of the classifier's binary floating-point tolerance. All order comparisons operate on integers or their indices in a sorted list of distinct values. The extrema derived by binary search and constrained matching must equal those obtained by visiting every complete assignment and selecting the corresponding ordered source pairs. Check the signs against the primary decision records, and check both trained networks on all 300 uninterrupted examples with a direct floating-point cross entropy calculation.

**Tests.** The small example has two legal assignments. Its rectangle leads, after subtracting the threshold in integer units, are (14, 2) and (6, 10). The three costs are 3, 5 and 7 units respectively. Other fixtures include a third label beating both assigned labels, the least positive float32, a tie at the tolerance, twelve irregular graphs compared to direct permutations, and a loss and contrast identity. Four tests passed. No scientific result is inferred from these fixtures.
