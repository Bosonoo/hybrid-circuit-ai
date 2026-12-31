# Research reports

**Hybrid Circuit AI** · December 2026 · Research drafts for human review

[Read the six-page guide](Publication-review/Publication-review.pdf) · [Browse the catalogue](CATALOG.csv) · [Rebuild the evidence](REPRODUCTION.md) · [Search the experiment index](../shared_board/chatgpt/circuit_v2/EXPERIMENTS.md)

## Can a network remember an exception without learning the rule?

**[Recovering exceptions by recombining recurrent states](W-Recombining-states/W-Recombining-states.pdf)**

[LaTeX project](W-Recombining-states/) · [BibTeX](W-Recombining-states/references.bib) · [Original 52-page edition](Original/Lead-paper/W-Recombining-states.pdf) · [Offline explorer](Original/Lead-paper/W-Explore.html)

We taught two small recurrent networks conflicting answers to the same questions. Each network then received parts of two other states. Could it recover its own answer, even when that answer broke the rule?

[![Three two-by-two tables compare the cyclic rule with the opposite exceptions taught to the left and right networks. Each training table contains one 14 and one 8 in every row and column.](W-Recombining-states/example.png)](W-Recombining-states/figures/vswitch.pdf)

*Figure 1 from W.* The same row and column counts support different answers. This example lets us ask which of two conflicting experiences the network used.

On nine comparisons with isolated exceptions, each pair recovered **8–13 of 23** taught exceptions under every permitted source assignment. They jointly got **at most 2 of 114** new rule questions right. The fixed-set advantage disappeared when copying an intact answer was excluded. A separate experiment used the four-corner design above. Its strongest initial prediction failed. [Study V](V-Matched-counts/) and [the combined analysis](../shared_board/chatgpt/circuit_v2/PAPER_RECOMBINATION.md) give the exact conditions and follow-ups.

These were controlled interventions on 22,144-parameter networks. [Study P](P-Reply-traces/) examines a separate question about the larger writer.

## Reading order

The 24 projects cover 21 manuscript versions, two supplements and an editorial review. Several share experiments. K and L are short versions of B and A. M supersedes I. The page counts below refer to the new LaTeX editions.

Select a title to read its PDF. Each project directory includes the source files and links to its original reader edition, evidence revision and reproduction instructions.

### Editorial review and the lead experiment

| ID | Report | Pages | Files |
| :-- | :-- | --: | :-- |
| R | [Which findings warrant a paper?](Publication-review/Publication-review.pdf) | 6 | [Project](Publication-review/) · [TeX](Publication-review/main.tex) |
| W | [Recovering exceptions by recombining recurrent states](W-Recombining-states/W-Recombining-states.pdf) | 35 | [Project](W-Recombining-states/) · [TeX](W-Recombining-states/main.tex) · [Bib](W-Recombining-states/references.bib) |
| W1 | [Same reminders, different tests](W-Source-choice/W-Source-choice.pdf) | 6 | [Project](W-Source-choice/) · [TeX](W-Source-choice/main.tex) · [Bib](W-Source-choice/references.bib) |
| W2 | [When a different answer gives the same score](W-Numerical-check/W-Numerical-check.pdf) | 3 | [Project](W-Numerical-check/) · [TeX](W-Numerical-check/main.tex) |
| U | [When does a state exchange recover an exception to a rule?](U-Exception-recovery/U-Exception-recovery.pdf) | 32 | [Project](U-Exception-recovery/) · [TeX](U-Exception-recovery/main.tex) · [Bib](U-Exception-recovery/references.bib) |
| V | [Opposite decisions with identical pairwise training counts](V-Matched-counts/V-Matched-counts.pdf) | 43 | [Project](V-Matched-counts/) · [TeX](V-Matched-counts/main.tex) · [Bib](V-Matched-counts/references.bib) |

### Remembering an answer and transferring a rule

| ID | Report | Pages | Files |
| :-- | :-- | --: | :-- |
| K | [State recombination can recover permuted labels without rule transfer](K-State-recombination-short/K-State-recombination-short.pdf) | 17 | [Project](K-State-recombination-short/) · [TeX](K-State-recombination-short/main.tex) · [Bib](K-State-recombination-short/references.bib) |
| B | [State recombination and rule generalization in recurrent circuits](B-State-recombination/B-State-recombination.pdf) | 62 | [Project](B-State-recombination/) · [TeX](B-State-recombination/main.tex) · [Bib](B-State-recombination/references.bib) |
| O | [Recombining arbitrary exceptions to a learned rule](O-Opposed-exceptions/O-Opposed-exceptions.pdf) | 34 | [Project](O-Opposed-exceptions/) · [TeX](O-Opposed-exceptions/main.tex) · [Bib](O-Opposed-exceptions/references.bib) |

### Language, feedback and the geometry of a decision

| ID | Report | Pages | Files |
| :-- | :-- | --: | :-- |
| P | [Twenty-three reply traces reach at most four answers to the next question](P-Reply-traces/P-Reply-traces.pdf) | 46 | [Project](P-Reply-traces/) · [TeX](P-Reply-traces/main.tex) · [Bib](P-Reply-traces/references.bib) |
| Q | [Joint feedback can reach answers outside the span of separate responses](Q-Joint-feedback/Q-Joint-feedback.pdf) | 41 | [Project](Q-Joint-feedback/) · [TeX](Q-Joint-feedback/main.tex) · [Bib](Q-Joint-feedback/references.bib) |
| S | [How far outside the span must a winner go to keep its lead?](S-Decision-margins/S-Decision-margins.pdf) | 22 | [Project](S-Decision-margins/) · [TeX](S-Decision-margins/main.tex) · [Bib](S-Decision-margins/references.bib) |
| T | [Can additive scores explain the winners of three interventions?](T-Additive-scores/T-Additive-scores.pdf) | 34 | [Project](T-Additive-scores/) · [TeX](T-Additive-scores/main.tex) · [Bib](T-Additive-scores/references.bib) |

### Memory and interference

| ID | Report | Pages | Files |
| :-- | :-- | --: | :-- |
| L | [How much can it help to choose a memory read after interference?](L-Memory-read-short/L-Memory-read-short.pdf) | 16 | [Project](L-Memory-read-short/) · [TeX](L-Memory-read-short/main.tex) · [Bib](L-Memory-read-short/references.bib) |
| A | [The value of delaying a memory read](A-Memory-after-interference/A-Memory-after-interference.pdf) | 66 | [Project](A-Memory-after-interference/) · [TeX](A-Memory-after-interference/main.tex) · [Bib](A-Memory-after-interference/references.bib) |
| C | [An entropy law for the size of a categorical memory](C-Categorical-memory-size/C-Categorical-memory-size.pdf) | 33 | [Project](C-Categorical-memory-size/) · [TeX](C-Categorical-memory-size/main.tex) · [Bib](C-Categorical-memory-size/references.bib) |

### Probability, counting and entropy

| ID | Report | Pages | Files |
| :-- | :-- | --: | :-- |
| D | [Sharp reverse Chernoff bounds on products and slices](D-Reverse-Chernoff-bounds/D-Reverse-Chernoff-bounds.pdf) | 74 | [Project](D-Reverse-Chernoff-bounds/) · [TeX](D-Reverse-Chernoff-bounds/main.tex) · [Bib](D-Reverse-Chernoff-bounds/references.bib) |
| E | [How many words reach the mean information threshold?](E-Mean-information-threshold/E-Mean-information-threshold.pdf) | 32 | [Project](E-Mean-information-threshold/) · [TeX](E-Mean-information-threshold/main.tex) · [Bib](E-Mean-information-threshold/references.bib) |
| N | [Sharp entropy ceilings between powers of the alphabet](N-Between-powers/N-Between-powers.pdf) | 33 | [Project](N-Between-powers/) · [TeX](N-Between-powers/main.tex) · [Bib](N-Between-powers/references.bib) |

### Communication and tracking

| ID | Report | Pages | Files |
| :-- | :-- | --: | :-- |
| F | [Who holds the token? Zero-error exchange through a noisy weighted mean](F-Exchange-with-feedback/F-Exchange-with-feedback.pdf) | 57 | [Project](F-Exchange-with-feedback/) · [TeX](F-Exchange-with-feedback/main.tex) · [Bib](F-Exchange-with-feedback/references.bib) |
| G | [Who can follow a hidden token?](G-Hidden-token-ranking/G-Hidden-token-ranking.pdf) | 87 | [Project](G-Hidden-token-ranking/) · [TeX](G-Hidden-token-ranking/main.tex) · [Bib](G-Hidden-token-ranking/references.bib) |
| H | [How fast must a decision margin vanish?](H-Decision-margins/H-Decision-margins.pdf) | 75 | [Project](H-Decision-margins/) · [TeX](H-Decision-margins/main.tex) · [Bib](H-Decision-margins/references.bib) |
| M | [How much noise can a shared average tolerate? (revised)](M-Anonymous-exchange-revised/M-Anonymous-exchange-revised.pdf) | 80 | [Project](M-Anonymous-exchange-revised/) · [TeX](M-Anonymous-exchange-revised/main.tex) · [Bib](M-Anonymous-exchange-revised/references.bib) |
| I | [How much noise can a shared average tolerate? (superseded)](I-Anonymous-exchange-original/I-Anonymous-exchange-original.pdf) | 62 | [Project](I-Anonymous-exchange-original/) · [TeX](I-Anonymous-exchange-original/main.tex) · [Bib](I-Anonymous-exchange-original/references.bib) |

## Work with the collection

- **Edit a paper.** Open its `main.tex` with Tectonic or XeLaTeX. Each folder stands alone. Run `python -I -B -S build.py --sources --out ../../editable-projects` from this directory to make one source ZIP per project.
- **Check the evidence.** The [reproduction guide](REPRODUCTION.md) explains how to verify the collection, extract one study or rebuild the exact original distribution. The [reader index](Original/Start.html) works locally after checkout.
- **Inspect individual cases.** Download the self-contained [W explorer](Original/Lead-paper/W-Explore.html), [U decision viewer](Original/Lead-paper/U-Explore-decisions.html) or [G–I recovery viewer](Original/Lead-paper/Recovery-G-to-I.html). GitHub displays HTML as source. Open a local copy in a browser.
- **Check prior work.** The [reference audit](Original/Index/All-references.csv) records 1,090 entries across the 21 manuscripts, including repeated references. Its page numbers refer to the original PDFs. See the [search record](Original/Index/All-searches.csv), [later searches](Original/Index/Review-searches.csv) and [scope of the claims](../shared_board/chatgpt/circuit_v2/PAPER_CLAIMS.md).

## Publication status

The manuscripts disclose AI assistance. Human authorship, affiliations, disclosures, novelty and venue suitability require review. A search cannot certify that no previous work exists. No journal submission or peer review is claimed. The collection retains negative findings, later qualifications and the superseded version.

[Integrity manifest](MANIFEST.csv) · [Original reader editions](Original/README.md) · [Public research history](../shared_board/chatgpt/circuit_v2/PAPER_TRAIL.md)
