[Research reports](../README.md)  /  Study W2  /  Research draft

# When a different answer gives the same score

*A second numerical implementation of the state exchange experiment*

[Read the PDF](W-Numerical-check.pdf) · [Open main.tex](main.tex) · [Edit the text](article.tex)

Recalculating the decisions changed 13 individual labels among 10,474,200 exchanges. The paired scores survived. Exact single-label agreement failed.

**Related reading**  [W](../W-Recombining-states/) · [W1](../W-Source-choice/) · [U](../U-Exception-recovery/) · [V](../V-Matched-counts/)

## Read and reproduce

The LaTeX edition has 3 pages. The [original reader PDF](../Original/Lead-paper/W-Numerical-check.pdf) and [HTML article](../Original/Lead-paper/W-Numerical-check.html) preserve the earlier edition. The [reference audit](../Original/Index/All-references.csv) uses its pagination.

Compile from this directory with `tectonic --untrusted main.tex` or run XeLaTeX twice. The project keeps its own copy of [the shared style](circuitreports.sty).

From the parent directory, the following command reconstructs the supporting study kit in an unused directory outside the checkout. Replace the output path as needed.

~~~sh
python -I -B -S restore.py --kit W2 --out ../../study-W2
~~~

[Evidence at 24622b77900b](https://github.com/Bosonoo/hybrid-circuit-ai/tree/24622b77900b89d0c3d515653df1d41ba368d587/shared_board/chatgpt/circuit_v2) · [Reproduction guide](../REPRODUCTION.md) · [All projects](../CATALOG.csv)

This collection contains AI-assisted research drafts for human review. The work has not been submitted or peer reviewed as part of this release.
