[Research reports](../README.md)  /  Study N  /  Research draft

# Sharp entropy ceilings between powers of the alphabet

*Product measures, probability ranks and shallow halfspaces*

[Read the PDF](N-Between-powers.pdf) · [Open main.tex](main.tex) · [Edit the text](article.tex) · [BibTeX](references.bib) · [CSL JSON](references.csl.json)

Extends E to intermediate budgets for the number of high-probability words, including the regime between powers of the alphabet size.

**Related reading**  [E](../E-Mean-information-threshold/) · [D](../D-Reverse-Chernoff-bounds/)

## Read and reproduce

The LaTeX edition has 33 pages. The [original reader PDF](../Original/Follow-up/E-Between-powers.pdf) and [HTML article](../Original/Follow-up/E-Between-powers.html) preserve the earlier edition. The [reference audit](../Original/Index/All-references.csv) uses its pagination.

Compile from this directory with `tectonic --untrusted main.tex` or run XeLaTeX twice. The project keeps its own copy of [the shared style](circuitreports.sty). [The numbered references](sources.tex) follow the original citation order.

From the parent directory, the following command reconstructs the supporting study kit in an unused directory outside the checkout. Replace the output path as needed.

~~~sh
python -I -B -S restore.py --kit N --out ../../study-N
~~~

[Evidence at 43687b351a68](https://github.com/Bosonoo/hybrid-circuit-ai/tree/43687b351a688697b05ef247e360a4ba9969b616/shared_board/chatgpt/circuit_v2) · [Reproduction guide](../REPRODUCTION.md) · [All projects](../CATALOG.csv)

This collection contains AI-assisted research drafts for human review. The work has not been submitted or peer reviewed as part of this release.
