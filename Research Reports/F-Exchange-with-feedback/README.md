[Research reports](../README.md)  /  Study F  /  Research draft

# Who holds the token? Zero-error exchange through a noisy weighted mean

*Sharp error thresholds and the cost of feedback*

[Read the PDF](F-Exchange-with-feedback.pdf) · [Open main.tex](main.tex) · [Edit the text](article.tex) · [BibTeX](references.bib) · [CSL JSON](references.csl.json)

How reliably can two privately marked sites trade their bits through a common noisy weighted mean while every other site preserves its bit?

**Related reading**  [G](../G-Hidden-token-ranking/) · [H](../H-Decision-margins/) · [M](../M-Anonymous-exchange-revised/)

## Read and reproduce

The LaTeX edition has 57 pages. The [original reader PDF](../Original/Manuscripts/F-Exchange-with-feedback.pdf) and [HTML article](../Original/Web/F-Exchange-with-feedback.html) preserve the earlier edition. The [reference audit](../Original/Index/All-references.csv) uses its pagination.

Compile from this directory with `tectonic --untrusted main.tex` or run XeLaTeX twice. The project keeps its own copy of [the shared style](circuitreports.sty). [The numbered references](sources.tex) follow the original citation order.

From the parent directory, the following command reconstructs the supporting study kit in an unused directory outside the checkout. Replace the output path as needed.

~~~sh
python -I -B -S restore.py --kit F --out ../../study-F
~~~

[Evidence at 5f9a351f397b](https://github.com/Bosonoo/hybrid-circuit-ai/tree/5f9a351f397b8694f5a8541ad49893a4595fe794/shared_board/chatgpt/circuit_v2) · [Reproduction guide](../REPRODUCTION.md) · [All projects](../CATALOG.csv)

This collection contains AI-assisted research drafts for human review. The work has not been submitted or peer reviewed as part of this release.
