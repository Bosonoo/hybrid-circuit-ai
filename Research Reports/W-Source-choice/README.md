[Research reports](../README.md)  /  Study W1  /  Research draft

# Same reminders, different tests

*Which sets of questions can a competing method answer with the same reminders?*

[Read the PDF](W-Source-choice.pdf) · [Open main.tex](main.tex) · [Edit the text](article.tex) · [BibTeX](references.bib) · [CSL JSON](references.csl.json)

A retrospective test of which answers a competitor can recover from exactly the same reminders. A conclusion that holds for all four corners of a rectangle can fail for a specified subset.

**Related reading**  [W](../W-Recombining-states/) · [W2](../W-Numerical-check/) · [V](../V-Matched-counts/)

## Read and reproduce

The LaTeX edition has 6 pages. The [original reader PDF](../Original/Lead-paper/W-Source-choice.pdf) and [HTML article](../Original/Lead-paper/W-Source-choice.html) preserve the earlier edition. The [reference audit](../Original/Index/All-references.csv) uses its pagination.

Compile from this directory with `tectonic --untrusted main.tex` or run XeLaTeX twice. The project keeps its own copy of [the shared style](circuitreports.sty).

From the parent directory, the following command reconstructs the supporting study kit in an unused directory outside the checkout. Replace the output path as needed.

~~~sh
python -I -B -S restore.py --kit W1 --out ../../study-W1
~~~

[Evidence at a1b4ec5ee634](https://github.com/Bosonoo/hybrid-circuit-ai/tree/a1b4ec5ee6346a6786f2d4770d33e46d5ca70d5b/shared_board/chatgpt/circuit_v2) · [Reproduction guide](../REPRODUCTION.md) · [All projects](../CATALOG.csv)

This collection contains AI-assisted research drafts for human review. The work has not been submitted or peer reviewed as part of this release.
