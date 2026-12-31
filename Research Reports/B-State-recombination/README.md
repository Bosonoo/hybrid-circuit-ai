[Research reports](../README.md)  /  Study B  /  Research draft

# State recombination and rule generalization in recurrent circuits

*Paired transplants, memorized answers and common source sets*

[Read the PDF](B-State-recombination.pdf) · [Open main.tex](main.tex) · [Edit the text](article.tex) · [BibTeX](references.bib) · [CSL JSON](references.csl.json)

The experimental design, controls and failure cases behind K. A successful intervention can expose a rehearsed answer even when the model generalises poorly.

**Related reading**  [K](../K-State-recombination-short/) · [O](../O-Opposed-exceptions/)

## Read and reproduce

The LaTeX edition has 62 pages. The [original reader PDF](../Original/Manuscripts/B-State-recombination.pdf) and [HTML article](../Original/Web/B-State-recombination.html) preserve the earlier edition. The [reference audit](../Original/Index/All-references.csv) uses its pagination.

Compile from this directory with `tectonic --untrusted main.tex` or run XeLaTeX twice. The project keeps its own copy of [the shared style](circuitreports.sty). [The numbered references](sources.tex) follow the original citation order.

From the parent directory, the following command reconstructs the supporting study kit in an unused directory outside the checkout. Replace the output path as needed.

~~~sh
python -I -B -S restore.py --kit B --out ../../study-B
~~~

[Evidence at 81813b65bca1](https://github.com/Bosonoo/hybrid-circuit-ai/tree/81813b65bca16b6866edeaa35fd45d8be09e0617/shared_board/chatgpt/circuit_v2) · [Reproduction guide](../REPRODUCTION.md) · [All projects](../CATALOG.csv)

This collection contains AI-assisted research drafts for human review. The work has not been submitted or peer reviewed as part of this release.
