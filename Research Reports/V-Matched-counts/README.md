[Research reports](../README.md)  /  Study V  /  Research draft

# Opposite decisions with identical pairwise training counts

*An exhaustive test of interaction after exchanging parts of recurrent states*

[Read the PDF](V-Matched-counts.pdf) · [Open main.tex](main.tex) · [Edit the text](article.tex) · [BibTeX](references.bib) · [CSL JSON](references.csl.json)

Changes taught answers four at a time while preserving pairwise training counts. The stronger prediction about success under every assignment failed. The later frequency test has a different denominator.

**Related reading**  [U](../U-Exception-recovery/) · [W](../W-Recombining-states/)

## Read and reproduce

The LaTeX edition has 43 pages. The [original reader PDF](../Original/Lead-paper/V-Matched-counts.pdf) and [HTML article](../Original/Lead-paper/V-Matched-counts.html) preserve the earlier edition. The [reference audit](../Original/Index/All-references.csv) uses its pagination.

Compile from this directory with `tectonic --untrusted main.tex` or run XeLaTeX twice. The project keeps its own copy of [the shared style](circuitreports.sty). [The numbered references](sources.tex) follow the original citation order.

From the parent directory, the following command reconstructs the supporting study kit in an unused directory outside the checkout. Replace the output path as needed.

~~~sh
python -I -B -S restore.py --kit V --out ../../study-V
~~~

[Evidence at a41675cdb0bb](https://github.com/Bosonoo/hybrid-circuit-ai/tree/a41675cdb0bb3b4b2cf633807e39e25c37425195/shared_board/chatgpt/circuit_v2) · [Reproduction guide](../REPRODUCTION.md) · [All projects](../CATALOG.csv)

This collection contains AI-assisted research drafts for human review. The work has not been submitted or peer reviewed as part of this release.
