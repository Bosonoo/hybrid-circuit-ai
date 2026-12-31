[Research reports](../README.md)  /  Study C  /  Research draft

# An entropy law for the size of a categorical memory

*Sharp recovery under constant-composition interference*

[Read the PDF](C-Categorical-memory-size.pdf) · [Open main.tex](main.tex) · [Edit the text](article.tex) · [BibTeX](references.bib) · [CSL JSON](references.csl.json)

Studies how many rows can be needed to recover a categorical sequence after a write. The exact computations count labelled dictionaries, including equivalent copies.

**Related reading**  [A](../A-Memory-after-interference/) · [E](../E-Mean-information-threshold/) · [N](../N-Between-powers/)

## Read and reproduce

The LaTeX edition has 33 pages. The [original reader PDF](../Original/Manuscripts/C-Categorical-memory-size.pdf) and [HTML article](../Original/Web/C-Categorical-memory-size.html) preserve the earlier edition. The [reference audit](../Original/Index/All-references.csv) uses its pagination.

Compile from this directory with `tectonic --untrusted main.tex` or run XeLaTeX twice. The project keeps its own copy of [the shared style](circuitreports.sty). [The numbered references](sources.tex) follow the original citation order.

From the parent directory, the following command reconstructs the supporting study kit in an unused directory outside the checkout. Replace the output path as needed.

~~~sh
python -I -B -S restore.py --kit C --out ../../study-C
~~~

[Evidence at c5e2cf43307a](https://github.com/Bosonoo/hybrid-circuit-ai/tree/c5e2cf43307a12c39803d9ff3d91f4c8137af0af/shared_board/chatgpt/circuit_v2) · [Reproduction guide](../REPRODUCTION.md) · [All projects](../CATALOG.csv)

This collection contains AI-assisted research drafts for human review. The work has not been submitted or peer reviewed as part of this release.
