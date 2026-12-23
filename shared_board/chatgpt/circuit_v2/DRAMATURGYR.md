# Does a better verb make a better story?

A follow-up to [DRAMATURGY](DRAMATURGY.md) using [CUEBOOKR](CUEBOOKR.md). We kept its scales and changed the six held reading sites before opening results. The common pairs were (3,2), (11,3) and (19,0), the reworded ones (5,1), (13,0) and (21,3). Each pair is the original zero-based world and the two-bit possession and usability code. These were separate from the earlier six, drawn from the same synthetic test families.

A single assistant reader saw the request and four continuations, with private independently shuffled labels. The order was fixed before reading. Marks were fixed before numerical scores or identities were opened. Language style can partly reveal a condition. This is neither a human study nor an independent sample of subject matter. Grades of 0, 1 or 2 cover readability, physical consistency, the request, action and consequence, whether the ending is earned, and distinctive development. Equal texts must tie. Require four of six total-score wins per seed against both the earlier switch and shuffled new training. Also require a ten-point improvement over both on each wording on the narrower material, no rival and known action test.

## First seed

The first group repeats a warning and uses the wrong occupation even in the strongest version. The bell in group 1 and the trumpet in 2 have convincing action and consequence in one version each. In 3 a flame makes sense but the wrong person uses it. In 4 one text negotiates instead of telling the story, another starts sensibly then loses physical coherence. In 5 the two most readable attempts both use the broken instrument. No distinctive solution among the 24.

The linked condition was stronger on five and tied on one against each of the other three. Against the original switch its six ratings gained 22 total points. The narrower mechanical test rose from 0 to 63/96 on common wording. On rewording it went from 0 to 9/96, short of ten points even against the original. The shuffled condition got one on rewording. **The quality rule fails.** The practice match and the loss of previous abilities in the [full report](CUEBOOKR.md) also count against adoption. Masked wins on a small panel could reflect more familiar sentences.

## How to check

[Raw scores by masked site](metrics/dramaturgyr_reader_01.csv) · [Paired outcomes](metrics/dramaturgyr_comparisons_01.csv) · [Mechanical measures](metrics/dramaturgyr_summary_01.csv) · [Program](dramaturgyr.py) · [Summary](dramaturgyr_scores.py)

For a new experiment initialise a fresh private order **before** looking at any result, once with `python -I -B dramaturgyr.py $h seal`. After restoring a writer's private receipts, display that seed's six sites with `python -I -B dramaturgyr.py $h show $i 0 1 2 3 4 5`. Record an array of 6 × 4 × 6 integers in display order using `python -I -B dramaturgyr.py $h record $i $marks`. No existing marks may be overwritten. Run `python -I -B dramaturgyr_scores.py`, then check the published arithmetic with `python -I -B test_dramaturgyr_public.py --public`. No generated stories, model weights, reader secrets or author text appear in the public files.
