[Research reports](../README.md)  /  Study K  /  Research draft

# State recombination can recover permuted labels without rule transfer

*A paired intervention experiment with common sets of source states*

[Read the PDF](K-State-recombination-short.pdf) · [Open main.tex](main.tex) · [Edit the text](article.tex) · [BibTeX](references.bib) · [CSL JSON](references.csl.json)

An introduction to the paired transplant test. Compare recall of a permuted answer with performance on a question whose answer was never specified in practice.

**Related reading**  [B](../B-State-recombination/) · [O](../O-Opposed-exceptions/)

## Read and reproduce

The LaTeX edition has 17 pages. The [original reader PDF](../Original/Main-text/B-Main-text.pdf) and [HTML article](../Original/Main-text/B-Main-text.html) preserve the earlier edition. The [reference audit](../Original/Index/All-references.csv) uses its pagination.

Compile from this directory with `tectonic --untrusted main.tex` or run XeLaTeX twice. The project keeps its own copy of [the shared style](circuitreports.sty). [The numbered references](sources.tex) follow the original citation order.

From the parent directory, the following command reconstructs the supporting study kit in an unused directory outside the checkout. Replace the output path as needed.

~~~sh
python -I -B -S restore.py --kit K --out ../../study-K
~~~

K and L share the short-text package. Their full records are [B](../B-State-recombination/) and [A](../A-Memory-after-interference/) respectively.

[Evidence at 81813b65bca1](https://github.com/Bosonoo/hybrid-circuit-ai/tree/81813b65bca16b6866edeaa35fd45d8be09e0617/shared_board/chatgpt/circuit_v2) · [Reproduction guide](../REPRODUCTION.md) · [All projects](../CATALOG.csv)

This collection contains AI-assisted research drafts for human review. The work has not been submitted or peer reviewed as part of this release.
