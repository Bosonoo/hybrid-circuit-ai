# Does a better verb make a better story?

A follow-up to [DRAMATURGY](DRAMATURGY.md) using [CUEBOOKR](CUEBOOKR.md). We kept its scales and changed the six held reading sites before opening results. The common pairs were (3,2), (11,3) and (19,0), the reworded ones (5,1), (13,0) and (21,3). Each pair is the original zero-based world and the two-bit possession and usability code. These were separate from the earlier six, drawn from the same synthetic test families.

A single assistant reader saw the request and four continuations, with private independently shuffled labels. The order was fixed before reading. Marks were fixed before numerical scores or identities were opened. Language style can partly reveal a condition. This is neither a human study nor an independent sample of subject matter. Grades of 0, 1 or 2 cover readability, physical consistency, the request, action and consequence, whether the ending is earned, and distinctive development. Equal texts must tie. Require four of six total-score wins per seed against both the earlier switch and shuffled new training. Also require a ten-point improvement over both on each wording on the narrower material, no rival and known action test.

## First seed

The first group repeats a warning and uses the wrong occupation even in the strongest version. The bell in group 1 and the trumpet in 2 have convincing action and consequence in one version each. In 3 a flame makes sense but the wrong person uses it. In 4 one text negotiates instead of telling the story, another starts sensibly then loses physical coherence. In 5 the two most readable attempts both use the broken instrument. No distinctive solution among the 24.

The linked condition was stronger on five and tied on one against each of the other three. Against the original switch its six ratings gained 22 total points. The narrower mechanical test rose from 0 to 63/96 on common wording. On rewording it went from 0 to 9/96, short of ten points even against the original. The shuffled condition got one on rewording. **The quality rule fails.** The practice match and the loss of previous abilities in the [full report](CUEBOOKR.md) also count against adoption. Masked wins on a small panel could reflect more familiar sentences.

## How to check

[Raw scores by masked site](metrics/dramaturgyr_reader_01.csv) · [Paired outcomes](metrics/dramaturgyr_comparisons_01.csv) · [Mechanical measures](metrics/dramaturgyr_summary_01.csv) · [Program](dramaturgyr.py) · [Summary](dramaturgyr_scores.py)

For a new experiment initialise a fresh private order **before** looking at any result, once with `python -I -B dramaturgyr.py $h seal`. After restoring a writer's private receipts, display that seed's six sites with `python -I -B dramaturgyr.py $h show $i 0 1 2 3 4 5`. Record an array of 6 × 4 × 6 integers in display order using `python -I -B dramaturgyr.py $h record $i $marks`. No existing marks may be overwritten. Run `python -I -B dramaturgyr_scores.py`, then check the published arithmetic with `python -I -B test_dramaturgyr_public.py --public`. No generated stories, model weights, reader secrets or author text appear in the public files.

## Seed 2, observations before opening labels

In group 0 two clear responses tied. Both raised a working light and ended with the same escape. Group 1 had one working bell and three broken chains of sound words. A sensible trumpet event in group 2 changed the actor’s identity halfway through. No reworded group got a complete rescue. In 3 one draft aimed the sticks at the children. In 4 one unusual use of a map did not explain how anyone was warned. Group 5 included striking a kite with a stone. No ending earned the highest rating.

## Unlocking the second reading

Marks were locked before unmasking. The revised stories won 3, lost 3 against that run's original reading, won 2, lost 3 and tied 1 against shuffled training, won 4 and lost 2 against swapped evidence. This falls short of four wins against each of the required controls. The rebuilt earlier reader also failed its reproducibility check. [Judgments](metrics/dramaturgyr_comparisons_01.csv).

## Seed 3, observations before opening labels

Group 0 had two plausible warnings by light and another person blowing into a lantern. Group 1 had a convincing shaken bell among three muddled attempts. Group 2 repeated the same bag before a successful trumpet blast. Group 3 had a working light in the wrong hands. Group 4 included a radio alert reaching kitchens after a garbled opening. In group 5 a second name kept entering and none of the kite warnings was fully explained. No ending or creative development earned two points.

## All three masked comparisons

In seed order the revision won 5, 3, 5 of six compared with the same run's base. It lost 0, 3, 1 and tied 1, 0, 0. Against permuted training it won 5, 2, 3 with 0, 3, 2 losses and one tie on each seed. Against exchanged evidence it won 5, 4, 5 with 0, 2, 0 losses and 1, 0, 1 ties. Each seed needed four wins against both required controls. Two missed that mark. These are 18 masked comparisons from only six situations, one assistant reader, all from the same flood scenario. There is no human panel. [Ratings](metrics/dramaturgyr_reader_01.csv) · [Pair differences](metrics/dramaturgyr_comparisons_01.csv) · [Automated criteria](metrics/dramaturgyr_summary_01.csv).

The narrow wording test can reject a valid paraphrase. It catches the first word of a practised action next to the item with a definite article. The broader heuristic in CUEBOOKR also admits accidental stem matches. Actual readers matter for clarity, causal payoffs and distinctive writing. Most convincing progress is the connection between the action and its object, with heavy dependence on known language.
