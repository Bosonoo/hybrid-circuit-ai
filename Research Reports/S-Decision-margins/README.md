[Research reports](../README.md)  /  Study S  /  Research draft

# How far outside the span must a winner go to keep its lead?

*A fixed-norm test of two feedback paths in a recurrent predictor*

[Read the PDF](S-Decision-margins.pdf) · [Open main.tex](main.tex) · [Edit the text](article.tex) · [BibTeX](references.bib) · [CSL JSON](references.csl.json)

Given the winner and the required lead over its rivals, how far must the response leave the span of separate feedback signals? The analysis measures output geometry.

**Related reading**  [Q](../Q-Joint-feedback/) · [T](../T-Additive-scores/)

## Read and reproduce

The LaTeX edition has 22 pages. The [original reader PDF](../Original/Follow-up/S-Decision-margins.pdf) and [HTML article](../Original/Follow-up/S-Decision-margins.html) preserve the earlier edition. The [reference audit](../Original/Index/All-references.csv) uses its pagination.

Compile from this directory with `tectonic --untrusted main.tex` or run XeLaTeX twice. The project keeps its own copy of [the shared style](circuitreports.sty). [The numbered references](sources.tex) follow the original citation order.

From the parent directory, the following command reconstructs the supporting study kit in an unused directory outside the checkout. Replace the output path as needed.

~~~sh
python -I -B -S restore.py --kit S --out ../../study-S
~~~

[Evidence at 2516b93f60ba](https://github.com/Bosonoo/hybrid-circuit-ai/tree/2516b93f60ba55a3b7e9e5e4033fd595cbf4b088/shared_board/chatgpt/circuit_v2) · [Reproduction guide](../REPRODUCTION.md) · [All projects](../CATALOG.csv)

This collection contains AI-assisted research drafts for human review. The work has not been submitted or peer reviewed as part of this release.
