# BOOKLET • read the same author's short stories before and after more practice

This retrospective audit and private viewer follow [PROSCENIUM](PROSCENIUM.md) and [GANGWAY](GANGWAY.md). No fitting, promotion or new gate. Use the original independent readings unaltered. Rebuild the masked comparisons from the checked private receipts. Do not commit the generated page or its contents.

### How much of a good story was familiar?

Use [LEITMOTIF](LEITMOTIF.md) on the original outputs. The aligned practice has 480 target stories per cycle with 36 available tool and goal combinations. Count the normalised problem and its result in order, and the requested action fragment between them, without changing the original grade. The prose need not be wholly identical to share these parts. The separate whole-text checks compare to the 480 original aligned practice stories from this seed and its neighbour. Neither is a comparison against all prior training.

For both the ordinary and the combined route tasks, report all stories and the subset passing all five judgements and delivery checks. Include the counts of unique normalised outputs, distinct account and text combinations, and repeats. Treat the 48 mixed histories as two questions on each of 24 accounts. The purpose, vocabulary and scoring exercise all favour familiar solutions. A match does not by itself establish how the circuit learned the solution. A missed phrase can reflect paraphrasing. No inference of originality or general creative capability follows either way.

| Joint, start 1 | Successful stories | Distinct accepted account and text | Ordered problem and result | Including action | Full matching practice story |
| --- | ---: | ---: | ---: | ---: | ---: |
| 640 updates, ordinary | 3/24 | 3 | 0/3 | 0/3 | 0/3 |
| 2,560 updates, ordinary | 18/24 | 18 | 18/18 | 18/18 | 0/18 |
| 640 updates, mixed | 4/48 | 3 | 0/4 | 0/4 | 0/4 |
| 2,560 updates, mixed | 32/48 | 17 | 32/32 | 30/32 | 0/32 |

All 17 distinct later successful mixed cards also match the problem and result. Sixteen match the original action fragment as well. Three later ordinary successes and four later mixed successes match a full practice story after substituting the evaluated person and place in the practice text. The ordinary median length across all 24 responses changes from 45 to 46.5 normalised words. The additional practice mainly improved use of familiar events. The reader should also look at incomplete answers and the component failures. See [full scores](metrics/booklet_scores_001.csv).

### Read and reproduce

Run locally using the original private study directory in place of HOME. Keep the first command for the no-checkpoint public recount. Subsequent commands require the complete private synthetic records and both replays. Use the same Python environment and Node for the navigation tests. No running model or browser account is required.

    python -I -B booklet_counts.py
    python -I -B booklet_report.py HOME
    python -I -B booklet.py HOME 1
    python -I -B test_booklet.py HOME 1

The page is saved under `HOME/v2booklet29/1/` with a content-derived name and a script digest. It makes no network requests, reads no user input files and has no device bridge. It includes 24 ordinary stories, 48 route and story visits, 24 withdrawals and 12 simulator comparisons. The simulator repeats part of the earlier exercise. Its text is taken from the actual submitted field. Direct text and screen results remain separate. The two versions in the first, second and withdrawal panels are different training endpoints. The screen panel compares the two spelling interventions at the same late endpoint. A filter affects navigation only.

The local check traverses all 108 comparisons for the unfiltered and filtered views in a simulated document, checks the packaged text and navigation and verifies the published receipt hashes on generation. It does not assess the visual display of a specific browser. No original story text is in the exported metrics.
