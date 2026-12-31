[Research reports](../README.md)  /  Study G  /  Research draft

# Who can follow a hidden token?

*Optimal local rankings under random exchanges*

[Read the PDF](G-Hidden-token-ranking.pdf) · [Open main.tex](main.tex) · [Edit the text](article.tex) · [BibTeX](references.bib) · [CSL JSON](references.csl.json)

Looks at a token moved by random transpositions. The study compares optimal local rankings with what a trained system achieves.

**Related reading**  [F](../F-Exchange-with-feedback/) · [H](../H-Decision-margins/) · [M](../M-Anonymous-exchange-revised/)

## Read and reproduce

The LaTeX edition has 87 pages. The [original reader PDF](../Original/Manuscripts/G-Hidden-token-ranking.pdf) and [HTML article](../Original/Web/G-Hidden-token-ranking.html) preserve the earlier edition. The [reference audit](../Original/Index/All-references.csv) uses its pagination.

Compile from this directory with `tectonic --untrusted main.tex` or run XeLaTeX twice. The project keeps its own copy of [the shared style](circuitreports.sty). [The numbered references](sources.tex) follow the original citation order.

From the parent directory, the following command reconstructs the supporting study kit in an unused directory outside the checkout. Replace the output path as needed.

~~~sh
python -I -B -S restore.py --kit G --out ../../study-G
~~~

G and H share an evidence package.

[Evidence at e7041329dcfe](https://github.com/Bosonoo/hybrid-circuit-ai/tree/e7041329dcfe31821fed4504decfef5d9c4ad007/shared_board/chatgpt/circuit_v2) · [Reproduction guide](../REPRODUCTION.md) · [All projects](../CATALOG.csv)

This collection contains AI-assisted research drafts for human review. The work has not been submitted or peer reviewed as part of this release.
