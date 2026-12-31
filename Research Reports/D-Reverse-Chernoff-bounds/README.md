[Research reports](../README.md)  /  Study D  /  Research draft

# Sharp reverse Chernoff bounds on products and slices

*From one-site projections to depth and entropy*

[Read the PDF](D-Reverse-Chernoff-bounds.pdf) · [Open main.tex](main.tex) · [Edit the text](article.tex) · [BibTeX](references.bib) · [CSL JSON](references.csl.json)

Compares an optimised exponential Markov bound with the probability it bounds. The report treats product measures and fixed-composition slices separately.

**Related reading**  [E](../E-Mean-information-threshold/) · [N](../N-Between-powers/)

## Read and reproduce

The LaTeX edition has 74 pages. The [original reader PDF](../Original/Manuscripts/D-Reverse-Chernoff-bounds.pdf) and [HTML article](../Original/Web/D-Reverse-Chernoff-bounds.html) preserve the earlier edition. The [reference audit](../Original/Index/All-references.csv) uses its pagination.

Compile from this directory with `tectonic --untrusted main.tex` or run XeLaTeX twice. The project keeps its own copy of [the shared style](circuitreports.sty). [The numbered references](sources.tex) follow the original citation order.

From the parent directory, the following command reconstructs the supporting study kit in an unused directory outside the checkout. Replace the output path as needed.

~~~sh
python -I -B -S restore.py --kit D --out ../../study-D
~~~

[Evidence at dc6f4e31276a](https://github.com/Bosonoo/hybrid-circuit-ai/tree/dc6f4e31276a9b7417cf08ee71bcedbcf9dee547/shared_board/chatgpt/circuit_v2) · [Reproduction guide](../REPRODUCTION.md) · [All projects](../CATALOG.csv)

This collection contains AI-assisted research drafts for human review. The work has not been submitted or peer reviewed as part of this release.
