[Research reports](../README.md)  /  Study Q  /  Research draft

# Joint feedback can reach answers outside the span of separate responses

*An intervention study with exact geometric bounds in a recurrent circuit*

[Read the PDF](Q-Joint-feedback.pdf) · [Open main.tex](main.tex) · [Edit the text](article.tex) · [BibTeX](references.bib) · [CSL JSON](references.csl.json)

A predictor can encounter its own answer on emission and again through memory. The winning class after both changes can be inaccessible to every linear combination of the separate responses.

**Related reading**  [P](../P-Reply-traces/) · [S](../S-Decision-margins/)

## Read and reproduce

The LaTeX edition has 41 pages. The [original reader PDF](../Original/Follow-up/Q-Joint-feedback.pdf) and [HTML article](../Original/Follow-up/Q-Joint-feedback.html) preserve the earlier edition. The [reference audit](../Original/Index/All-references.csv) uses its pagination.

Compile from this directory with `tectonic --untrusted main.tex` or run XeLaTeX twice. The project keeps its own copy of [the shared style](circuitreports.sty). [The numbered references](sources.tex) follow the original citation order.

From the parent directory, the following command reconstructs the supporting study kit in an unused directory outside the checkout. Replace the output path as needed.

~~~sh
python -I -B -S restore.py --kit Q --out ../../study-Q
~~~

[Evidence at f613b5bb9875](https://github.com/Bosonoo/hybrid-circuit-ai/tree/f613b5bb98754614f545a1719a4a1f8d2b150b64/shared_board/chatgpt/circuit_v2) · [Reproduction guide](../REPRODUCTION.md) · [All projects](../CATALOG.csv)

This collection contains AI-assisted research drafts for human review. The work has not been submitted or peer reviewed as part of this release.
