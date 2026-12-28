# DRESSCIRCLE • does extra practice improve the actual stories?

After the second literal [REPERTORY](REPERTORY.md) assessment on the first start, the 12-layer model reached 9/24 on Direct. It still had a very weak cancellation score. A repeated exercise could improve phrase reuse without improving the delivered response. This additional analysis does not revise the preregistration or select a checkpoint.

* For cycles two and three on starts 1, 2 and 3, include both the one- and twelve-layer training conditions. Keep the original course, same posts, held purposes, actors, earlier history and eligibility on every response. No fitting, reranking, interpretation instructions, new sampling or candidate filtering.
* Direct, Reword, Other. One masked AI reader as in PLAYROOM judges the combination of purpose, cast and actual free text once per unique card in the comparison, unaware of model or endpoint. Five independent bits for binding, relevance, action, effect and coherence. Require all five plus the prior eligibility gate. Keep quiet, failed and shortened visits. Earlier readings are controls for the first cycle. Later full reviews remain separate. A reader may remember familiar language. List all disagreements for repeated cards. Counterbalance outcomes by counting both changes, every pair and both cases of other purposes, per start and arm.
* Count word-for-word reuse of problem, action and outcome separately from the rating of a story. Count withdrawal attempts, complete cases with a silent twin, and spoiled old cases. For a useful early change require six or more extra complete Direct cases with at most two spoils, ≥4/12 dual successes and no loss of cancellation. Report comparative lexical and semantic outcomes before claiming broader improvement. The stronger full gates remain unchanged. Do not discard a story because the circuit did not speak.
* Local CPU. ≤15 minutes and 200 MiB per pack, ≥17 GiB free, no purchase. Recheck receipts and print all totals. Only marks, counts and hashes in version control.

    python -I -B dresscircle_pack.py HOME 1 2
    python -I -B dresscircle_grade.py HOME
    python -I -B dresscircle_counts.py

## Local comparison reader

Generate the private offline reader for start one through course two. It places the unedited direct replies together, including withdrawals, and shows the later internal reply separately. Suppress the grades for a first read. These visits did not use desktop input. The local file is outside Git.

    python -I -B practice_reader.py HOME 1 2
    python -I -B test_practice_reader.py HOME stories-1-2-18d2664fb700.html

The first two courses produced 384 records. Checked all of them and exercised the reader offline at narrow and wide widths. Use the filename from the first command if the data or range changes.
