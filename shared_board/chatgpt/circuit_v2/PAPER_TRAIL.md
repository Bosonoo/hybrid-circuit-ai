# Audit of the V2 research history

## Root report collection

The [research reports](https://github.com/Bosonoo/hybrid-circuit-ai/tree/codex/circuit-v2/Research%20Reports) now have their own inventory. This publication adds a second permitted directory to the history check. The original V2 counts below apply to the experiment directory. For commits touching the collection, the history script reports its file count separately, verifies each path, Git blob and size against the report manifest and checks the final Git tree. Other top-level changes still fail. To check SHA-256 values and agreement between the article sources and catalogue, run `python -I -B -S verify.py` in the report collection.

The last snapshot before the addition was [Archive 423](https://github.com/Bosonoo/hybrid-circuit-ai/commit/781a86da4719fe17ea7290fc2903519a46100592). Replaying `paper_trail.py --ref 781a86da4719fe17ea7290fc2903519a46100592` under isolated Python reproduced its 497 historical records, with series SHA-256 `2e84f5370c534bd6d6ec24ee1e4915edbf7a9a9d4ead25d7d4cf4f725585faa3`. This includes 70 pre-inventory revisions, 425 complete inventories and the two earlier differences.

[Original seven snapshots](PAPER_SCOPE.md) · [Publication notes](PUBLICATION.md) · [Rebuild the papers' evidence](PAPER_REBUILDS.md) · [Verification script](paper_trail.py)

## Where to find an earlier result

For a result cited in a study use the stated commit. The [ledger directory](EXPERIMENTS.md) also covers experiments with no accepted result. The current file alone may incorporate later tests or changes in the examiner. In particular, the original versions in the table below remain in Git even when later corrected.

The historical check here is pinned to [Archive 397](https://github.com/Bosonoo/hybrid-circuit-ai/tree/a4426d8faa453c381faa2e63b6e96d93ec17ad43/shared_board/chatgpt/circuit_v2/) on the V2 branch, starting immediately after the [hand branch](https://github.com/Bosonoo/hybrid-circuit-ai/tree/874ce12ea421e9ce18e30a4e34d29fb76ba64bd0). The command accepts HEAD or a full commit and can be rerun at later V2 milestones. At that point the paper drafts were outside the public archive. Private files remain excluded.

## Extension through the review collection

Run the following in the V2 project directory of a full clone. The pin is [Archive 422](https://github.com/Bosonoo/hybrid-circuit-ai/commit/24622b77900b89d0c3d515653df1d41ba368d587), the evidence revision for the combined review index. It includes later analyses of the linked tables, the independent arithmetic check and the record of unsuccessful predictions. The original Archive 397 audit below remains separately reproducible.

~~~text
python -I -B paper_trail.py --ref 24622b77900b89d0c3d515653df1d41ba368d587
~~~

Through this point the history comprises 496 V2 commits. The original 70 predate inventories, 424 inventories match exactly and two intermediate inventories omit files already present in Git, as detailed below. Every inventory in the 25-commit extension matched. The tree contains 42,531 paths including eight inventory files. Over all revisions there were 42,531 additions, 20,175 modifications and zero deletions. The 61,520 distinct contents include 20,095 earlier versions no longer represented at the tip. There are 3,545 distinct document objects across revisions, including 2,307 earlier ones. The series SHA-256 is `9989c7d5240202ea84c185a941ce95188dcbebd084542610ef73b826346dc375`.

The evidence revision identifies 3,119 ledger entries and 866 distinct identifiers. These numbers include mentions, controls, revisions and plans. The [publication guide](PUBLICATION.md) links to the individual tests and their outcomes. Identity checks do not establish scientific independence.

## Reconciliation of all 471 successive V2 commits through the pinned cutoff

We started with an empty research directory at the base, inspected the complete changes between every pair of consecutive commits and checked parent identities. We allowed no history to be silently skipped or merged and no changes outside this directory. For every addition or replacement we read the object type and length from Git. We tracked each path, prior object and successor, and for every snapshot with a published inventory read that revision's actual root CSV and any lists named by it. We compared the sets of paths, byte lengths and Git blob identifiers. We then checked the final map against a separate walk of the Git tree. This is an identity and coverage check. It does not grade the scientific merit of each file, validate claims from filenames, ensure a particular license or inventory private storage.

| Quantity | Count |
|---|---:|
| Commits before the file lists were introduced | 70 |
| Commits whose inventories matched their trees | 399 |
| Intermediate commits with omissions, below | 2 |
| Distinct paths over this history and at the tip, including inventories | 42,325 |
| File additions / changes / deletions | 42,325 / 19,983 / 0 |
| Distinct file objects over the history | 61,122 |
| Distinct objects still at the tip | 41,219 |
| Earlier objects no longer in the tip tree, retained in history | 19,903 |
| Distinct Markdown, digest.txt or README.txt objects across revisions | 3,446 |
| Among those, earlier objects absent at the tip | 2,239 |

Counts of distinct objects deduplicate identical contents. They include evolving ledgers and inventories. They are not counts of studies or independent evidence. The tip includes eight lists and 42,317 other paths. The full single-branch history here answers a different question from the [original snapshot survey](PAPER_SCOPE.md).

## Two intermediate commits omitted new files from their saved lists

At [revision 125](https://github.com/Bosonoo/hybrid-circuit-ai/commit/d9fedcc49f275ddbfa8887a7293b2a20d734c67a) four WORDEND files were committed before correcting a precision check. At [revision 126](https://github.com/Bosonoo/hybrid-circuit-ai/commit/bfb94c4d86ee84a36672fed25cceedaa5058de27) five more files preserved the COUNTERMANDR examiner stopped on its screen comparison. The inventories at these two points had four and nine omissions respectively, comprising the same first four files plus the second five. The records themselves were present and the full GitHub identifiers were checked for all thirteen path and revision appearances. The [next inventory](https://github.com/Bosonoo/hybrid-circuit-ai/commit/fe35e694b0e46c95290c66832aee465065094ed9) covers all nine paths. Five contents had by then changed. Each link below goes to the **first version** in the omitted list, with the final column comparing that object to revision 127. We preserve the original commits.

| Original file | Bytes | Git blob | At 127 |
|---|---:|---|---|
| [test_wordend.py](https://github.com/Bosonoo/hybrid-circuit-ai/blob/d9fedcc49f275ddbfa8887a7293b2a20d734c67a/shared_board/chatgpt/circuit_v2/test_wordend.py) | 2012 | `5b7d76723a002cb4e2bcaaa6116c7d1543c8f06e` | Same |
| [wordend_cell.py](https://github.com/Bosonoo/hybrid-circuit-ai/blob/d9fedcc49f275ddbfa8887a7293b2a20d734c67a/shared_board/chatgpt/circuit_v2/wordend_cell.py) | 5519 | `583744b6041a9f957ffbd0e776fcad22bdc5bf8c` | Revised |
| [wordend_run.py](https://github.com/Bosonoo/hybrid-circuit-ai/blob/d9fedcc49f275ddbfa8887a7293b2a20d734c67a/shared_board/chatgpt/circuit_v2/wordend_run.py) | 9684 | `2c484a345b863c10e83101d412314a0dd34a7cbb` | Revised |
| [wordend_scores.py](https://github.com/Bosonoo/hybrid-circuit-ai/blob/d9fedcc49f275ddbfa8887a7293b2a20d734c67a/shared_board/chatgpt/circuit_v2/wordend_scores.py) | 2414 | `04242da27c6e653cba66d0846eeb27419825d101` | Revised |
| [countermandr_cases.py](https://github.com/Bosonoo/hybrid-circuit-ai/blob/bfb94c4d86ee84a36672fed25cceedaa5058de27/shared_board/chatgpt/circuit_v2/countermandr_cases.py) | 4792 | `3ec273ba513bfc890d98bc7a548a9d9d4ccd06d6` | Same |
| [countermandr_fit.py](https://github.com/Bosonoo/hybrid-circuit-ai/blob/bfb94c4d86ee84a36672fed25cceedaa5058de27/shared_board/chatgpt/circuit_v2/countermandr_fit.py) | 6345 | `d86551fbea152bc232027e67f3705c9305827aae` | Same |
| [countermandr_run.py](https://github.com/Bosonoo/hybrid-circuit-ai/blob/bfb94c4d86ee84a36672fed25cceedaa5058de27/shared_board/chatgpt/circuit_v2/countermandr_run.py) | 7153 | `7505e83ea6af2dca2ba202a5d9e041b375870a72` | Revised |
| [countermandr_scores.py](https://github.com/Bosonoo/hybrid-circuit-ai/blob/bfb94c4d86ee84a36672fed25cceedaa5058de27/shared_board/chatgpt/circuit_v2/countermandr_scores.py) | 3685 | `719760454d5c7d7cedfc85743f073240bb29f2bc` | Same |
| [test_countermandr.py](https://github.com/Bosonoo/hybrid-circuit-ai/blob/bfb94c4d86ee84a36672fed25cceedaa5058de27/shared_board/chatgpt/circuit_v2/test_countermandr.py) | 2366 | `ba834edf77153b7ea377485b1fe8551b9921dfd0` | Revised |

## Reproduce from a full clone

From this research directory at a revision containing the script, run the following commands with CPython 3.13. They use only the standard library and Git.

~~~text
python -I -B -S paper_scope.py
python -I -B -S paper_trail.py --ref a4426d8faa453c381faa2e63b6e96d93ec17ad43
python -I -B -S paper_trail.py
python -I -B -S publication.py verify --ref HEAD
~~~

For the pinned run the SHA-256 of the series of path counts and inventory results, encoded as in the program, is `04aa8a864f9e399585b8bf0287fb860d8c8d83efcb9640e2b234109caa1b33f7`. The last two commands refer to the checkout's current commit. A later commit changes the series hash and counts. Append --json to the history program for a machine-readable list of all positions and the first observed revision and path for each document object. No network, model fitting or access to uncommitted files is needed for the calculation. An independent check of a hosted file uses its commit URL above.
