[Research reports](../README.md)  /  Study W  /  Research draft

# Recovering exceptions by recombining recurrent states

*What survives every choice of sources, and what requires using both?*

[Read the PDF](W-Recombining-states.pdf) · [Open main.tex](main.tex) · [Edit the text](article.tex) · [BibTeX](references.bib) · [CSL JSON](references.csl.json)

When two networks learn conflicting exceptions to the same rule, can each recover its own exceptional answer from parts of two other states? The experiments separate retrieval, transfer to new questions and the contribution of each source.

**Related reading**  [W1](../W-Source-choice/) · [W2](../W-Numerical-check/) · [U](../U-Exception-recovery/) · [V](../V-Matched-counts/)

## Read and reproduce

The LaTeX edition has 35 pages. The [original reader PDF](../Original/Lead-paper/W-Recombining-states.pdf) and [HTML article](../Original/Lead-paper/W-Recombining-states.html) preserve the earlier edition. The [reference audit](../Original/Index/All-references.csv) uses its pagination.

Compile from this directory with `tectonic --untrusted main.tex` or run XeLaTeX twice. The project keeps its own copy of [the shared style](circuitreports.sty). [The numbered references](sources.tex) follow the original citation order.

[Download the offline explorer](../Original/Lead-paper/W-Explore.html) and open it locally to compare intact and recombined decisions.

From the parent directory, the following command reconstructs the supporting study kit in an unused directory outside the checkout. Replace the output path as needed.

~~~sh
python -I -B -S restore.py --kit W --out ../../study-W
~~~

[Evidence at 84daea79c3ff](https://github.com/Bosonoo/hybrid-circuit-ai/tree/84daea79c3ffa3372b082bb5b7f60093b16f3461/shared_board/chatgpt/circuit_v2) · [Reproduction guide](../REPRODUCTION.md) · [All projects](../CATALOG.csv)

This collection contains AI-assisted research drafts for human review. The work has not been submitted or peer reviewed as part of this release.
