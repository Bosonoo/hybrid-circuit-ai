[Research reports](../README.md)  /  Study O  /  Research draft

# Recombining arbitrary exceptions to a learned rule

*A paired experiment on recurrent state, memory and generalization*

[Read the PDF](O-Opposed-exceptions.pdf) · [Open main.tex](main.tex) · [Edit the text](article.tex) · [BibTeX](references.bib) · [CSL JSON](references.csl.json)

Pairs networks trained on opposing exceptions. The same state exchange can access the answer taught in each version, leaving rule use on new questions an independent test.

**Related reading**  [B](../B-State-recombination/) · [K](../K-State-recombination-short/) · [U](../U-Exception-recovery/)

## Read and reproduce

The LaTeX edition has 34 pages. The [original reader PDF](../Original/Follow-up/O-Opposed-exceptions.pdf) and [HTML article](../Original/Follow-up/O-Opposed-exceptions.html) preserve the earlier edition. The [reference audit](../Original/Index/All-references.csv) uses its pagination.

Compile from this directory with `tectonic --untrusted main.tex` or run XeLaTeX twice. The project keeps its own copy of [the shared style](circuitreports.sty). [The numbered references](sources.tex) follow the original citation order.

From the parent directory, the following command reconstructs the supporting study kit in an unused directory outside the checkout. Replace the output path as needed.

~~~sh
python -I -B -S restore.py --kit O --out ../../study-O
~~~

[Evidence at 81d0fcfa71ea](https://github.com/Bosonoo/hybrid-circuit-ai/tree/81d0fcfa71ea43d54251b07d9476859d8d824055/shared_board/chatgpt/circuit_v2) · [Reproduction guide](../REPRODUCTION.md) · [All projects](../CATALOG.csv)

This collection contains AI-assisted research drafts for human review. The work has not been submitted or peer reviewed as part of this release.
