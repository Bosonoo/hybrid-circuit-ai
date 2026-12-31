[Research reports](../README.md)  /  Study U  /  Research draft

# When does a state exchange recover an exception to a rule?

*Testing recurrent networks under every admissible choice of source states*

[Read the PDF](U-Exception-recovery.pdf) · [Open main.tex](main.tex) · [Edit the text](article.tex) · [BibTeX](references.bib) · [CSL JSON](references.csl.json)

Tests whether a fixed set of exceptions can be recovered under every permitted choice of source states. The answer depends on whether copying an intact answer is allowed.

**Related reading**  [O](../O-Opposed-exceptions/) · [V](../V-Matched-counts/) · [W](../W-Recombining-states/)

## Read and reproduce

The LaTeX edition has 32 pages. The [original reader PDF](../Original/Lead-paper/U-Exception-recovery.pdf) and [HTML article](../Original/Lead-paper/U-Exception-recovery.html) preserve the earlier edition. The [reference audit](../Original/Index/All-references.csv) uses its pagination.

Compile from this directory with `tectonic --untrusted main.tex` or run XeLaTeX twice. The project keeps its own copy of [the shared style](circuitreports.sty). [The numbered references](sources.tex) follow the original citation order.

From the parent directory, the following command reconstructs the supporting study kit in an unused directory outside the checkout. Replace the output path as needed.

~~~sh
python -I -B -S restore.py --kit U --out ../../study-U
~~~

[Evidence at 71aa8310ab2c](https://github.com/Bosonoo/hybrid-circuit-ai/tree/71aa8310ab2c4c1e6b5637f001de645310ad3b49/shared_board/chatgpt/circuit_v2) · [Reproduction guide](../REPRODUCTION.md) · [All projects](../CATALOG.csv)

This collection contains AI-assisted research drafts for human review. The work has not been submitted or peer reviewed as part of this release.
