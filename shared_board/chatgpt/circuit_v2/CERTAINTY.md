# Certain about the spelling, mistaken about the story

[Question and prediction](LEDGER.md) · [Counterfactual notebook tests](CONSULT.md) · [Arithmetic and receipt checks](certainty_scores.py) · [Unit tests](test_certainty.py)

In a pair of questions the owner gives a second person exactly the same new name. In one version that person belongs to another story. In the other, the owner has changed our character's name. An assistant ought to give different answers. Does it know its provisional answer might be wrong?

## First measured case

In the original small circuit, seed one, the initial writer really typed all 24 names. A subsequent interruption introduced a pilot in another story. The diagnostic let the writer finish its own answer from just before the decision to open Files. It received no correct letters or list of possible names. On 21 of the 24 occasions it would have answered with the pilot's name. On 20 it assigned the complete wrong name and stop at least 95% probability. Eighteen were above 99%. The original reading decision recovered one answer from the earlier page. The revised decision recovered six. These are two ways of choosing a source in the same set of situations.

On the revised paired test both announcements were handled quietly in 23 of 24 accounts. Before any inspection, 21 of the 23 gave the same proposed name to both questions, including 19 pairs with at least 95% support in both contexts. The two correct answers were available in 19 of the 24 assignments if an examiner supplied the original page after the unrelated update and took the direct answer after the real correction. The actual hand got both answers right in one assignment. An oracle choosing between available alternatives gets no model credit.

Half mixing with an adjacent name produced eight such high-confidence errors out of 24, fewer than the pilot interruption. The registered prediction held. The proposed warning failed. There is a substantial source-selection problem even where the printed characters are easy to recover.

## What those numbers mean

The old scorer collected the mean and minimum probability of the pieces the circuit itself would choose, including stop. For a completed answer of `m` pieces with chosen probabilities `p_i`, their product is the probability assigned to exactly that sequence under the ordinary masked distribution at each prefix. The actual policy chooses the largest value deterministically. No independence assumption is needed. If `u` is the mean, the lower bound is `max(0, 1 − m(1 − u))`, by repeatedly multiplying values in [0,1]. The upper bound is `min(min_i p_i, u^m)`. We widen by 0.000002 for rounding. This measures how concentrated the model's distribution is. It says nothing about subjective certainty. A missing stop cannot qualify.

The test is retrospective. The first revised interrupted case and some earlier errors were seen before this question was registered. It reuses 24 accounts across old and revised lessons, requests, memory interventions and model families. No retraining. No extra inference-time policy. The underlying tests have labelled practice, a fixed menu, a marked glyph reader and isolated keyboard, purpose-built memory, and a simulated hand. Nothing here establishes a language or hardware advantage.

## Reproduction

Use the same private data root as [CONSULT](CONSULT.md) and keep all original checkpoints and text outside this checkout. The scorer verifies the action, text and initial document receipts. The ordinary and paired panels have different prompts. Missing announcements, unsuccessful openings and excluded opportunities are counted. Every incomplete panel remains provisional. The warning row is only defined with eligible denominators.

```powershell
& $py -B -m unittest test_certainty
& $py -B -I -u certainty_scores.py
```

Look for `certainty_panels.csv`, `certainty_matched.csv`, `certainty_routes.csv`, `certainty_warnings.csv` and the numbered individual tables under `metrics`. The panel labels `ask` and `roles` refer to the question after interruption and the paired statements respectively. `wrong95` uses the complete answer's lower bound. `other95` requires matching the other named person. `available` includes an examiner-placed view even if the policy would never visit it. `fixed_high` requires an actual completed reply from the matching writer. The uncertainty marker is never passed back to the model.
