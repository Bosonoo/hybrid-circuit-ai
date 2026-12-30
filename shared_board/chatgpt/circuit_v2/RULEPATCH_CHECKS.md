# RULEPATCH | Scoring and checks

The [protocol](RULEPATCH.md) was fixed at revision 00c22fe9609932b30ddba1ed834f3f7a9f09b1ff. Read it for the full design, time budget, thresholds and geometry. The steps here preserve the protocol.

## Before fitting

```text
python -I -B test_rulepatch_cover.py
python -I -B rulepatch_fixture.py
```

The first command checks the disputed distinction between two separate partial successes and one simultaneous success. It tests the eligibility and median logic, compares both counting traversals with ordinary permutation enumeration for sizes 3 to 7, and constructs a symbolic perfect solution on the second graph. The second command sends a parameter-free selector through both exam paths. Neither is a result about a learned network.

## After the 36 complete training chains

Use one CPU worker. Replace WORK with the same absolute scratch parent as for training. Each numbered E below is the cumulative number of elapsed seconds through that line's predecessor. Round upward. The two-hour total covers measurement and enumeration. Use separate invocations so ordering and process state both change. No existing data files are replaced.

```text
python -I -B rulepatch_exam.py WORK exam
python -I -B rulepatch_exam.py WORK reverse --elapsed E1
python -I -B rulepatch_exam.py WORK export --elapsed E2
python -I -B rulepatch_grade.py --elapsed E3
python -I -B rulepatch_grade.py --reverse --elapsed E4
```

Default export compares with the archived records, except for wall times. Only an initial archive uses the --write switch on export and on the first grade invocation. Grade needs no weights. The original FACTORTABLE table I/O utility supplies the prefix factortable_rulepatch_ in metrics.

## Arithmetic

At any one scored target and matching there is a unique pair of selected edges, one supplying the row, one supplying the column. A 115 by 115 table suffices per fit, step and split. Coordinates and labels are fixed before looking up any winners. A source answers its own question on the diagonal. Each off-panel target uses two different edges.

For each matching, add row-wise or column-wise binary contributions on the 23 changed and 114 reserved cells. Use the two labels separately for Left and Right, their logical AND for paired, and additionally exclude donor copies for strict. In strict the denominator stays fixed and a violation scores zero. The separate eligible rates have a smaller denominator. X0 and Y0 in all four modes refer to ordinary answers. Strict has the same ordinary values as paired because there is no source intervention on ordinary answers. All-three counts refer to meeting both exchange thresholds using one matching for the three starts, independently of ordinary scores. Only the prespecified summary applies the natural gate to p.

The sum of pair counts across all 115 by 115 ordered cells is the number of matchings times 23 squared. For any target the corresponding multiplicities sum to the matching count. Use the first identity and the 529 cell identities, and verify the two marginal sums of each issued histogram separately. Reverse the matching enumeration by swapping row and column roles, using the opposite tie order and reversing the order of the targets. Only number-of-matchings and incidence totals represent counts of assignments. Histories, repeated assignments and cells are dependent.
