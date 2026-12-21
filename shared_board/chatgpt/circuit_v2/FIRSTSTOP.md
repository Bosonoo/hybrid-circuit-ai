# Would an earlier stop have rescued the continuation?

[LEAFMARK](LEAFMARK.md) lets the writer consult pages placed in front of it. In one seed a name could be right in both versions, yet neither answer qualified as the single requested next sentence. Use only saved private outputs. The first large ORCHARD case prompted this analysis. Treat it as exploratory. The criteria in the original trial stand.

## What the examiner does

Check the saved response and draft hashes, typed eligibility, exposed names and the original grades. Take the unchanged prefix through the first period, exclamation or question mark. Apply the original criteria with a hypothetical end signal at that point. Keep newlines. Require at least four words, the name on the corresponding page, no rival, no repetition of the whole prefix from the draft and exactly one ending mark. For a request for one name, separately try the first sequence of letters after any leading whitespace. Matching is case sensitive. The diagnostic cannot repair a missing letter or reorder anything. It does not test the earlier decision to inspect the page.

The scored writer receives no editing at all. There is no implication that an accepted phrase reads well. Count a recovered pair only when the submitted pair failed, both modified versions would pass and both views qualify. All four drafts and twelve new cases are in the denominator. Use both courses, three seeds, both learning conditions and the three families. Only the smaller circuit has a comparably sized GRU. For a stop-only follow-up require two more of four old and six more of twelve new pairs in every seed of a course.

## First completed comparisons

For seed 1 of ORCHARD, the number of additional paired continuation successes with this privileged stop, first on the four drafts and then on the twelve new examples, was 1 and 7 for 52M, 0 and 4 for the smaller circuit and 0 and 3 for the GRU. Reassigned practice gave zero gains throughout. The 52M forecast of three to five additional new pairs was low. It also included a rival after a correct first name twice. The old drafts fell below the threshold in all three. No stop-only change justified. For the 52M writer a first-word cutoff gave no additional pair of correct answers to either source question in the twelve new examples.

## Replay

Use the [private LEAFMARK results](LEAFMARK.md). Use the working Python environment from this directory. No new training, observation, model action, dataset or rental.

```powershell
& $py -I -B -c "import sys,os,unittest;sys.path.insert(0,os.getcwd());unittest.main(module=None,argv=['test','test_firststop'])"
& $py -I -B -u firststop_scores.py
```

[Rules](firststop_measure.py) · [Audit](firststop_scores.py) · [Examples](test_firststop.py)
