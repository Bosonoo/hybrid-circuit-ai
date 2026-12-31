[Research reports](../README.md)  /  Study E  /  Research draft

# How many words reach the mean information threshold?

*Sharp entropy bounds for finite product sources*

[Read the PDF](E-Mean-information-threshold.pdf) · [Open main.tex](main.tex) · [Edit the text](article.tex) · [BibTeX](references.bib) · [CSL JSON](references.csl.json)

Counts words with probability at least the threshold given by the mean information of a product source. Includes exact and interval checks.

**Related reading**  [N](../N-Between-powers/) · [D](../D-Reverse-Chernoff-bounds/)

## Read and reproduce

The LaTeX edition has 32 pages. The [original reader PDF](../Original/Manuscripts/E-Mean-information-threshold.pdf) and [HTML article](../Original/Web/E-Mean-information-threshold.html) preserve the earlier edition. The [reference audit](../Original/Index/All-references.csv) uses its pagination.

Compile from this directory with `tectonic --untrusted main.tex` or run XeLaTeX twice. The project keeps its own copy of [the shared style](circuitreports.sty). [The numbered references](sources.tex) follow the original citation order.

From the parent directory, the following command reconstructs the supporting study kit in an unused directory outside the checkout. Replace the output path as needed.

~~~sh
python -I -B -S restore.py --kit E --out ../../study-E
~~~

[Evidence at dbd1852ce24e](https://github.com/Bosonoo/hybrid-circuit-ai/tree/dbd1852ce24ebb1a76d80a1a51d770d5ab8bcec8/shared_board/chatgpt/circuit_v2) · [Reproduction guide](../REPRODUCTION.md) · [All projects](../CATALOG.csv)

This collection contains AI-assisted research drafts for human review. The work has not been submitted or peer reviewed as part of this release.
