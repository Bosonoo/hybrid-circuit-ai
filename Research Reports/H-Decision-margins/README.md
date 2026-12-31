[Research reports](../README.md)  /  Study H  /  Research draft

# How fast must a decision margin vanish?

*Sharp exponents for exchange through a shared mean*

[Read the PDF](H-Decision-margins.pdf) · [Open main.tex](main.tex) · [Edit the text](article.tex) · [BibTeX](references.bib) · [CSL JSON](references.csl.json)

Follows the gap between a correct decision and a competitor during exchange. Detectable high-order interactions can persist after the decisions fail.

**Related reading**  [G](../G-Hidden-token-ranking/) · [F](../F-Exchange-with-feedback/) · [M](../M-Anonymous-exchange-revised/)

## Read and reproduce

The LaTeX edition has 75 pages. The [original reader PDF](../Original/Manuscripts/H-Decision-margins.pdf) and [HTML article](../Original/Web/H-Decision-margins.html) preserve the earlier edition. The [reference audit](../Original/Index/All-references.csv) uses its pagination.

Compile from this directory with `tectonic --untrusted main.tex` or run XeLaTeX twice. The project keeps its own copy of [the shared style](circuitreports.sty). [The numbered references](sources.tex) follow the original citation order.

From the parent directory, the following command reconstructs the supporting study kit in an unused directory outside the checkout. Replace the output path as needed.

~~~sh
python -I -B -S restore.py --kit H --out ../../study-H
~~~

G and H share an evidence package.

[Evidence at e7041329dcfe](https://github.com/Bosonoo/hybrid-circuit-ai/tree/e7041329dcfe31821fed4504decfef5d9c4ad007/shared_board/chatgpt/circuit_v2) · [Reproduction guide](../REPRODUCTION.md) · [All projects](../CATALOG.csv)

This collection contains AI-assisted research drafts for human review. The work has not been submitted or peer reviewed as part of this release.
