[Research reports](../README.md)  /  Study A  /  Research draft

# The value of delaying a memory read

*Sharp bounds for dictionary-constrained writes to a finite bank*

[Read the PDF](A-Memory-after-interference.pdf) · [Open main.tex](main.tex) · [Edit the text](article.tex) · [BibTeX](references.bib) · [CSL JSON](references.csl.json)

Derives sharp bounds on the effect of postponing a read under dictionary-constrained interference. It tests the gap between worst-case bounds and observed gains.

**Related reading**  [L](../L-Memory-read-short/) · [C](../C-Categorical-memory-size/)

## Read and reproduce

The LaTeX edition has 66 pages. The [original reader PDF](../Original/Manuscripts/A-Memory-after-interference.pdf) and [HTML article](../Original/Web/A-Memory-after-interference.html) preserve the earlier edition. The [reference audit](../Original/Index/All-references.csv) uses its pagination.

Compile from this directory with `tectonic --untrusted main.tex` or run XeLaTeX twice. The project keeps its own copy of [the shared style](circuitreports.sty). [The numbered references](sources.tex) follow the original citation order.

From the parent directory, the following command reconstructs the supporting study kit in an unused directory outside the checkout. Replace the output path as needed.

~~~sh
python -I -B -S restore.py --kit A --out ../../study-A
~~~

[Evidence at b890419cf339](https://github.com/Bosonoo/hybrid-circuit-ai/tree/b890419cf339771677f0e8a76f9efda459922555/shared_board/chatgpt/circuit_v2) · [Reproduction guide](../REPRODUCTION.md) · [All projects](../CATALOG.csv)

This collection contains AI-assisted research drafts for human review. The work has not been submitted or peer reviewed as part of this release.
