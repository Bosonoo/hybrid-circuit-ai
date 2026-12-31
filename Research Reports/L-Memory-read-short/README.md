[Research reports](../README.md)  /  Study L  /  Research draft

# How much can it help to choose a memory read after interference?

*Sharp limits for one read shared by an entire spelling*

[Read the PDF](L-Memory-read-short.pdf) · [Open main.tex](main.tex) · [Edit the text](article.tex) · [BibTeX](references.bib) · [CSL JSON](references.csl.json)

An introduction to choosing a memory read after an interfering write. Comparing two orders of play separates mathematical opportunity from the gains seen in trained readers.

**Related reading**  [A](../A-Memory-after-interference/) · [C](../C-Categorical-memory-size/)

## Read and reproduce

The LaTeX edition has 16 pages. The [original reader PDF](../Original/Main-text/A-Main-text.pdf) and [HTML article](../Original/Main-text/A-Main-text.html) preserve the earlier edition. The [reference audit](../Original/Index/All-references.csv) uses its pagination.

Compile from this directory with `tectonic --untrusted main.tex` or run XeLaTeX twice. The project keeps its own copy of [the shared style](circuitreports.sty). [The numbered references](sources.tex) follow the original citation order.

From the parent directory, the following command reconstructs the supporting study kit in an unused directory outside the checkout. Replace the output path as needed.

~~~sh
python -I -B -S restore.py --kit L --out ../../study-L
~~~

K and L share the short-text package. Their full records are [B](../B-State-recombination/) and [A](../A-Memory-after-interference/) respectively.

[Evidence at b890419cf339](https://github.com/Bosonoo/hybrid-circuit-ai/tree/b890419cf339771677f0e8a76f9efda459922555/shared_board/chatgpt/circuit_v2) · [Reproduction guide](../REPRODUCTION.md) · [All projects](../CATALOG.csv)

This collection contains AI-assisted research drafts for human review. The work has not been submitted or peer reviewed as part of this release.
