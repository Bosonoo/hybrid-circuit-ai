# Recovering exceptions by recombining recurrent states

Use this page to reconstruct the combined results or inspect an individual intervention. Everything in this demonstration comes from small, synthetic training runs. The examiner controls the source assignments. These results concern network states in a controlled task. They establish no autonomous reasoning behavior by a desktop companion.

## Findings and limits

* [U](RULEPATCHR_RESULTS.md) asks which trained exceptions can be recovered by recombining states under every admissible choice of reminders. On the new tables the main partition recovered 8–13 of 23 simultaneously in two contrary training histories. The fixed counts beat the most favorable assignment of every one of 35 controls. Excluding both intact winners erased that uniform advantage. [Reproduction guide](PAPER_REBUILDS.md)
* [V](FOURCORNERS_RESULTS.md) changes assignments of answers at the same addresses while preserving every pairwise training count. The strict joint prediction failed. [Order costs](SAMEORDER_RESULTS.md) distinguish separate explanations for every assignment from one ordering that must explain them all.
* [X](FOURCORNERSR_RESULTS.md) tests new tables. After excluding intact winners, both the number of matchings with a complete rectangle and the best number of rectangles recovered simultaneously exceeded the corresponding maximum over all 43 alternatives in all nine comparisons. Recovery on **every** assignment failed. [Y](SCOREPOOL_RESULTS.md) goes further. In each of the eight decisions a rival label has intact scores at least as good as the target on both sources. Even under this condition the fraction with a complete rectangle led every control on all nine comparisons. Values range from 2.84% to 51.88%. No label-independent monotone function can make that target the unique winner on those two scores.
* [Z](TWOMATCH_RESULTS.md) asks whether two incomplete assignments can already contradict a common order. The prediction failed on K1. In the [later audit](TWOMATCH_CYCLES.md) all 124 cyclic records among 9,504 had a pair witness. The interactive examples cover 117 main-condition records. The other seven came from controls. The [sharp size bound](TWOMATCH_LIMIT.md) shows why checking pairs alone is unsafe even for two simple complete source components.

These are overlapping tests. Count tables and fit pairs, not fresh replications per matching, scoring rule or subset. See the [claims and prior work](PAPER_CLAIMS.md) and [pins for the source sets](PAPER_STUDIES.md).

## Do near ties change the conclusions?

[The independent numerical implementation](PAPER_NUMERICS_RESULTS.md) preserved the ordinary answers but changed 13 of 10,474,200 stored exchange decisions across the 72 linked endpoints. A changed decision on the edited locations remained a miss. Two individual answers improved elsewhere. The paired test and exclusion indicators were unchanged. The study distinguishes literal agreement from preservation of the scored result.

## Follow-up on identical reminders

[Recount using identical reminders](MATCHWEIGHT_RESULTS.md) • [Design, observations and scope](MATCHWEIGHT.md)

How far can changing the weights on the source assignments change the comparison? For complete rectangles, every success by a control was a primary success on the same assignment and rectangle. With paired correctness alone this involved just ten distinct local control successes repeated 8,811 times. At three corners the implication fails in six of the 18 table and start combinations. This analysis reuses the same data and was motivated by the recorded outcomes. It adds no new training draws.

## First run

Start in shared_board/chatgpt/circuit_v2 in a full clone. Keep Python assertions enabled. The first command prints all 16 combined numerical blocks using the measurements in this checkout. The next two are standalone finite tests of the new theoretical bound. None uses a trained checkpoint or network access.

~~~text
python -I -B -S paper_joint.py
python -I -B -S twomatch_limit.py
python -I -B -S twomatch_limit.py --reverse
~~~

For a clean export specify an unused absolute path in place of NEW, outside Git and with a writable parent. The exporter uses pinned Git blobs, including a historical version of every repeated source. The second command reduces U, V, X, Y and Z into the same combined data as the first command above. The third writes a self-contained viewer. Use a fresh path, or the generation script will only verify identical bytes.

~~~text
python -I -B -S paper_rebuild.py all --export NEW
python -I -B -S paper_joint.py --u NEW/U --v NEW/V --x NEW/X --y NEW/Y --z NEW/Z --json
python -I -B -S paper_view/explore.py --u NEW/U --v NEW/V --x NEW/X --y NEW/Y --z NEW/Z --out NEW/Explore.html
~~~

Open Explore.html locally in an up-to-date browser. All computations use embedded records. Try D2 in the isolated exceptions, then G1 in the linked exceptions. Inspect the original decision, the two intact choices and the combined decision. Changing the rank of the matching can affect all four corners together. For an explicit example of a contradiction, select the comparison of two incomplete patterns. Opposed rankings are required across the two examples. Rows in the display share source states even when the assignment number changes.

## Numerical checks

The exported versions of the 20 studies total 3,084 files including repeated inputs and drivers. In the reference export all 320,390,978 bytes matched their working distributions. Every study's source verification passed. The combined program gave identical JSON values in the checkout and the clean export. Use the following commands to test the viewer separately. The final command runs from paper_view and NEW still denotes an absolute path. Only the last step needs Node.js.

~~~text
python -I -B -S paper_view/explore.py --u NEW/U --v NEW/V --x NEW/X --y NEW/Y --z NEW/Z --out NEW/Explore.json
cd paper_view
node explore_test.js NEW/Explore.json
~~~

On CPython 3.13.14 and Node.js 24.22.3 the reference run exercised 2,232 settings over 27 fit pairs, five assignment indices per setting. It checked 4,393 supported local combinations in the selected reference settings and all 117 short conflicts in the main condition. The browser script was also tested locally at widths 390, 512, 860, 1,024 and 1,496 pixels. The checks sample interactions in the viewer. Separate study drivers perform the exact enumerations.

| Output | Bytes | SHA-256 |
| --- | ---: | --- |
| Offline page | 19,017,871 | `de90508fa9e3a509ee2aae0664e86fdb078ccb747187a414e230aaeffd0dcf46` |
| Viewer data | 18,980,461 | `3d90a9a246e48d163a1296c66ce1ebe8bd5a0a6f758734fd78c456f61f6b7324` |

To **train from scratch** see [the exact build record](PAPER_REBUILDS.md). Run the three training sets independently and preserve negative outcomes. The viewer is evidence from saved decisions. It cannot run, alter or evaluate a new model by itself.
