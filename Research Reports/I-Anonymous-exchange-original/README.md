[Research reports](../README.md)  /  Study I  /  Superseded by M

# How much noise can a shared average tolerate?

*Sharp error limits for tracking exchanges among anonymous sites*

[Read the PDF](I-Anonymous-exchange-original.pdf) · [Open main.tex](main.tex) · [Edit the text](article.tex) · [BibTeX](references.bib) · [CSL JSON](references.csl.json)

**Superseded by [M](../M-Anonymous-exchange-revised/).** This version preserves the original proof and record of the work. Consult the revision before citing a result.

**Related reading**  [M](../M-Anonymous-exchange-revised/)

## Read and reproduce

The LaTeX edition has 62 pages. The [original reader PDF](../Original/Manuscripts/I-Noisy-anonymous-exchange.pdf) and [HTML article](../Original/Web/I-Noisy-anonymous-exchange.html) preserve the earlier edition. The [reference audit](../Original/Index/All-references.csv) uses its pagination.

Compile from this directory with `tectonic --untrusted main.tex` or run XeLaTeX twice. The project keeps its own copy of [the shared style](circuitreports.sty). [The numbered references](sources.tex) follow the original citation order.

From the parent directory, the following command reconstructs the supporting study kit in an unused directory outside the checkout. Replace the output path as needed.

~~~sh
python -I -B -S restore.py --kit I --out ../../study-I
~~~

[Evidence at 969e371b48c8](https://github.com/Bosonoo/hybrid-circuit-ai/tree/969e371b48c8d6c5e58c43bbae23cf88a92a18a5/shared_board/chatgpt/circuit_v2) · [Reproduction guide](../REPRODUCTION.md) · [All projects](../CATALOG.csv)

This collection contains AI-assisted research drafts for human review. The work has not been submitted or peer reviewed as part of this release.
