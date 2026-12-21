# Did it choose the right draft to check?

[Register](LEDGER.md) · [Frozen study](MARGINALIA.md) · [Recount](twinlight.py) · [Checks](test_twinlight.py) · [Pairs](metrics/twinlight_pairs.csv) · [Totals](metrics/twinlight_totals.csv)

When we let the same circuit write two openings for the same request, it sometimes had different levels of confidence. Here we ask what changed the decision to check a page. Every example keeps that writer's own opening as the history. The two trials can end with two different names. Inspection has a cost and makes the existing page field available. No action or intervention in this audit is used for training.

We knew two useful checks in the first small set before specifying this comparison. Treat it as exploratory. It is a replay of simulated document access under a learned gate. A single glance gets the excerpt on an already available page. There is no search through a real document. The name, identity of the previous drafter and answer quality are never inputs to the selector.

## Paired control

1. Regenerate the original score for each frozen MARGINALIA writer from saved answers. Check result, page, parent, fit and restart digests and compare with the seven original totals. Require the blank and no-view outputs to agree and the actual answer to match its elected route. Preserve invalid openings. Also report pairs requiring two valid, different names.
2. Check that the question contributes identical currents in the paired requests. Interchange only the five provisional probability features. Recompute the read current and require it to equal the twin's current. The two admission decisions must exchange. We have both outcomes for each request because the original examiner ran the two branches independently. There is no rerun of learning.
3. Let `a` and `b` be the read decisions in the two histories. Let `u` and `v` be the exact answer gains from reading in the respective histories, each −1, 0 or +1. Then the actual advantage over exchanged decisions equals `(a − b)(u − v)`. The advantage over a coin flip within a pair that got one check is half this. Two checks or none leave no choice to exchange. Costs are identical. This differs from MARGINALIA's broader random baseline, which can move a check between different jobs and names within a panel.
4. A **controlled repair** also needs a different valid draft, the rival answer on the exchanged page and failure on a blank page. Both trials may have inspected. A controlled repair establishes reliance on the page for one answer. An asymmetric decision establishes that these circumstances affected inspection. Either is possible alone. The confidence number is the highest probability of the first piece before speaking, separate from the probability of a whole word or its correctness.

## First small writer, seed 1

Of 168 pairs including all starts, there were 28 decisions to inspect just one of the two pages. It selected the less confident copy in 23, the smaller top-two gap in 22 and the higher entropy in 22. Four choices were better than assigning that check to the other copy. The other 24 tied, zero worse. The gain over a coin toss was **2.5 correct answers across 336 replies**. It gained 0.5 on delayed names, 0.5 on ordinary continuation and 1.5 on explicit name-first continuations. Among the 13 paired requests per cue with two distinct valid choices, the gain on ordinary continuation was zero.

After one interruption it inspected the page when the top piece had 51.2% support and avoided a wrong name. Its other start got 86.8%, went without the view and answered correctly. The page-dependent ordinary story success involved a check on both drafts. Their top probabilities were 11.0% and 12.7%. A large part of language remains supplied by the exercise pattern. This is one seed and one small task. It misses the proposed gain of three answers on each cue. No promotion.

## Recount and read privately

Use `python -I -B test_twinlight.py`, then `python -I -B twinlight.py ROOT --build` and `python -I -B twinlight.py ROOT` with the same private runs. Use `python -I -B twinlight_reader.py ROOT two_drafts_one_question barebriefbase1` to read every choice and the controls. Repeat with `--verify`. The first copy checked 168 pairs and 336 replies plus all four alternatives. The local document is inert, its data stay in the private root and each new copy needs its own name. Do not put generated answers into the public directory.
