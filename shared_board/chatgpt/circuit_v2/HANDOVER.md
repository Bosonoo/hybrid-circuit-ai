# HANDOVER • which of two jobs does the owner want?

## Decision before training

The first [CROSSCHECK](CROSSCHECK.md) forward pass suggests that a whole phrase can steer a request for a story towards following a chain. The earlier model proposed a route on 20 of 120 story turns in [INTERMISSION](INTERMISSION.md), yet still delivered 14 acceptable stories on those turns. We have also seen 20 valid but incorrect internal route answers and 22 failures to express a correct one. Keep those measurements separate. Here we change what the command reader practises and which of its existing coefficients can change. Keep the single 52,775,357-coefficient system and old paths. No contact with a device or application.

## An opposing pair in one account

An owner describes a route question and asks for a story, then explicitly chooses one of the two tasks. The description includes both the first and final locations, with only one requested. In another branch the same words change which job is wanted. In two more branches the choice is withdrawn. Reverse the order of the two jobs. Repeat with the other direction. A policy that recognises a direction and always gives it, always prefers the story, or stays quiet throughout must fail. Use 24 held relationships, grouped throughout by account. For each of two panels require all 16 variants per group. Hold out job descriptions, selection and withdrawal phrases by family on the fresh panel. Reuse the original relation facts as controlled development cases. Vary the competing nouns and locations. The story instruction is about the same subject used for the route. No supplied route, task tag, word boundary of the relevant span, future reply, or answer enters the decision pathway.

Start with the frozen Direct decision in the Returning Joint system. Preserve the older recognition, 48 local currents and interaction, relation selector, address, write mechanism, equivalent of six reads, prior spelling contacts and ability to refrain. Compare one additional matched course of 1,024 updates, using each original group of eight accounts eight times. Use 32 old FAIRLEAD questions (same Across alternation) plus 32 in the second part at each step.

* Repeat reuses the original COXSWAIN second part, including both active relationships, quiet and ordinary messages. Verify against the earlier full update in TACK. This is extra time on the old course.
* Paired replaces the second part with requests about competing jobs. In each account keep two active route choices, one ordinary choice and one withdrawal. Alternate which route the ordinary and withdrawn messages mention. Vary clause order, selection, displacement of the goal, quotation of a past decision and withdrawal. Use the matching name previously present in that relationship. Keep quiet and ordinary examples in the first half intact.
* For each course tune either all 7,047 command coefficients or just the 291 coefficients of the three-way intent projection. The latter can adjust response type and authority but cannot directly change where to look or which directional word wins. Compare interaction and paired regressions. Measure exposure differences between courses. The restriction comparison within a course uses identical examples, active positions, targets, token counts, learning rate and Adam steps. A fresh Direct measurement is the baseline.

All fits begin at the same verified parent. Adam 0.001, clip 1, one CPU thread. Keep steps 100, 512 and 1,024 and require exact replay from 100 through 110 with optimiser and batch position in a separate process. Evaluate the endpoint only. The 291-coefficient version must retain every original site, rank and conditional direction preference on identical frozen observations. Check the pre-normalisation weights and the logits before adding the family score. Tiny differences in recomputed subtractions are acceptable up to 0.00001. Record changes to other components explicitly. No new learned branch.

## Criteria

Primary is Paired with full adjustment. Require ≥18/24 completely correct groups on **each** panel, an increase of ≥6 on fresh over Direct and full Repeat, and no fewer correct groups on either panel than restricted Paired. Answering an active request requires the correct role and, for routes, also the requested address, intended depth and retrieved spelling through stop. For story and withdrawn requests require the appropriate ordinary or quiet decision. Check the observed role only for those two here. The weaker choice-only result, changed first site and lost versus repaired groups are secondary.

Preserve every earlier correct withdrawal on the matching old mixed conversations, both TACK panels, and every new withdrawn case. Allow at most two lost valid choices, two lost correct internal reads and no net decline on any earlier route set compared to Direct. Report each direction and every gained or lost earlier story decision. Require at least 22 of 24 ordinary story decisions on the original direct accounts. With fixed global weights carry these checks out in both orders. For any use require separate replay of the actual freely spoken, uninterrupted mixed visits, safety checks and a three-start pass. Command scores in isolation cannot count as fluent writing or voluntary silence. Keep the old release gates.

First start now, starts two and three after their parents and the paired test records are available. Retain every failure. Fit and diagnostics are local with no new charge. Stop under 17 GiB free, over 256 MiB new data per start or one hour per preparation, fit or examination pass. No authority for transfers, scaling or live devices.

## Replay protocol

The required parents are the two [CROSSCHECK](CROSSCHECK.md) traversals and the [TACK](TACK.md) Repeat training receipts. Use the same verified seed throughout. An independent optimiser reruns full Repeat and must match the earlier Repeat learning sequence exactly.

    python -I -B handover_cases.py
    python -I -B test_handover.py
    python -I -B test_handover_counts.py
    python -I -B handover_fit.py HOME pre 1
    python -I -B handover_fit.py HOME fit 1
    python -I -B handover_exam.py
    python -I -B handover_run.py HOME check 1
    python -I -B handover_run.py HOME exam 1
    python -I -B handover_run.py HOME repeat 1
    python -I -B handover_report.py HOME
    python -I -B handover_counts.py

In tables, restricted and paired adjust the intention projection alone in the earlier and competing courses respectively. Repeat and complete adjust the whole 7,047-coefficient decision path on these respective courses. Use the original Direct after reconstructing the full preceding bank and the carried subject on every earlier account. Require exact prior observations for 864 original turns and 1,056 purpose probes. Add 384 opposite and withdrawn TACK requests and 768 new contrasts. Each of the five conditions receives 3,072 decisions per traversal, with the same context in all five. In particular, a candidate does not get to rewrite its previous mistakes in these measurements. Future tests need free generation on the changed trajectory. The assignment and order of the requested action, the retrieved spelling and the consequences of a mistake differ.

### Secondary description of opposing choices

After starting the evaluations and before examining their scores, separate the 96 paired choices in each panel by the result in each role. The columns in `handover_pairs` count the four pairs within each account. Role needs an ordinary story decision plus either route decision. Match also requires correct direction. Correct adds the internal spelling. The primary complete measure above additionally requires subject and depth. Stops require both withdrawals in a pair. Inspect whether the total route probability increases when the job changes from story to location. Compare at millionth precision, retain rounded ties, and check whether any single cutoff could separate both jobs within a group on this statistic. Check the direction preference separately even if the wrong job was selected. This diagnostic can identify a failure of ordering. It never changes the actual decision, awards a visit, or alters a gate. Run `python -I -B test_handover_pairs.py`, `python -I -B handover_pairs.py publish` for the table and omit `publish` to recount.
