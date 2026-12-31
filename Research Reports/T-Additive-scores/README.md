[Research reports](../README.md)  /  Study T  /  Research draft

# Can additive scores explain the winners of three interventions?

*Five obstructions, a common intercept and a sharp change at four switches*

[Read the PDF](T-Additive-scores.pdf) · [Open main.tex](main.tex) · [Edit the text](article.tex) · [BibTeX](references.bib) · [CSL JSON](references.csl.json)

Explores which patterns of winning labels at eight settings admit one affine score per label, and what breaks when a fourth switch is introduced.

**Related reading**  [Q](../Q-Joint-feedback/) · [S](../S-Decision-margins/)

## Read and reproduce

The LaTeX edition has 34 pages. The [original reader PDF](../Original/Follow-up/T-Additive-scores.pdf) and [HTML article](../Original/Follow-up/T-Additive-scores.html) preserve the earlier edition. The [reference audit](../Original/Index/All-references.csv) uses its pagination.

Compile from this directory with `tectonic --untrusted main.tex` or run XeLaTeX twice. The project keeps its own copy of [the shared style](circuitreports.sty). [The numbered references](sources.tex) follow the original citation order.

From the parent directory, the following command reconstructs the supporting study kit in an unused directory outside the checkout. Replace the output path as needed.

~~~sh
python -I -B -S restore.py --kit T --out ../../study-T
~~~

[Evidence at 6cdb1735518a](https://github.com/Bosonoo/hybrid-circuit-ai/tree/6cdb1735518ae23e21c7f922c18aa87f1e4665c1/shared_board/chatgpt/circuit_v2) · [Reproduction guide](../REPRODUCTION.md) · [All projects](../CATALOG.csv)

This collection contains AI-assisted research drafts for human review. The work has not been submitted or peer reviewed as part of this release.
