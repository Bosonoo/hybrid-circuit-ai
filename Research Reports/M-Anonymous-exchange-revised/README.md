[Research reports](../README.md)  /  Study M  /  Research draft

# How much noise can a shared average tolerate?

*Sharp error limits for tracking exchanges among anonymous sites*

[Read the PDF](M-Anonymous-exchange-revised.pdf) · [Open main.tex](main.tex) · [Edit the text](article.tex) · [BibTeX](references.bib) · [CSL JSON](references.csl.json)

**Revision of [I](../I-Anonymous-exchange-original/).** The revised treatment of error bounds for tracking transfers among anonymous sites. Use this version when assessing the argument.

**Related reading**  [I](../I-Anonymous-exchange-original/) · [F](../F-Exchange-with-feedback/) · [H](../H-Decision-margins/)

## Read and reproduce

The LaTeX edition has 80 pages. The [original reader PDF](../Original/Follow-up/I-Noisy-anonymous-exchange-revised.pdf) and [HTML article](../Original/Follow-up/I-Noisy-anonymous-exchange-revised.html) preserve the earlier edition. The [reference audit](../Original/Index/All-references.csv) uses its pagination.

Compile from this directory with `tectonic --untrusted main.tex` or run XeLaTeX twice. The project keeps its own copy of [the shared style](circuitreports.sty). [The numbered references](sources.tex) follow the original citation order.

From the parent directory, the following command reconstructs the supporting study kit in an unused directory outside the checkout. Replace the output path as needed.

~~~sh
python -I -B -S restore.py --kit M --out ../../study-M
~~~

[Evidence at 03fb1434c23b](https://github.com/Bosonoo/hybrid-circuit-ai/tree/03fb1434c23b16e9bfc4bbcc2b8cef6b6132c4f6/shared_board/chatgpt/circuit_v2) · [Reproduction guide](../REPRODUCTION.md) · [All projects](../CATALOG.csv)

This collection contains AI-assisted research drafts for human review. The work has not been submitted or peer reviewed as part of this release.
