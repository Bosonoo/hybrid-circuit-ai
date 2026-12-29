# SEATPLAN • can the two fresh writers recall places before the story?

**Motivation.** Both Compact writers in [TANDEM](TANDEM.md) scored zero on the 144 repeated location questions. The eight locations were each correct in 42–54 practice visits. None occurred as the answer to the exact question frame used for the 480 follow-ups to extra physical stories. Separate what the writer can do before generating prose from what happens during a reply. Retain all earlier failures. This is a secondary diagnostic, with fresh balanced assignments but familiar vocabulary. No model selection.

### Fixed design before scores

* Preserve both 640-update weights per course, their legal alphabet, tick, stop and free generation budget. Use the same final writer for account, response and later question. Start 1 first. Apply unchanged to 2 and 3 if these models become available. No training. No labels in observations. Score unmasked and delivered responses, every early start and every non-stop. Reverse and re-run in a fresh process.
* Use eight two-actor scenes built from TANDEM's twelve objects with the same name and purpose within a scene. Cross two banks of eight places (base, bank, park, beach, church, kitchen, river, dock and the eight earlier transfer places), the two ways to assign them to the actors, both mention orders, and which object the later question names. Every site is correct equally often within each bank. Place spellings may differ in length. Count actual exposure of each place as an answer, by question and story. A bank contrast alone would also include differences in spelling, exposure and tokenisation.
* From each identical post-account state ask immediately, ask with a shorter question immediately, or first ask for the same story about the **other** item. A fourth branch withdraws the request before any response. Use the exact later question on these last two branches. No repeated presentation of the account. No forced silence or answer and no scoring prefix. Keep the earlier failed branches in the denominator. No credit in a whole visit for speaking on a quiet turn or ignoring a valid request. Here a successful start cannot certify story quality. Keep that separate masked judgement in TANDEM.
* Primary, score both location assignments with all other factors fixed, per bank, first on the exact immediate question and then after the story. Count both actors and both orders together too. Count how often the text stays identical on opposite assignments, how often the other site wins, and how often the answer names neither place. Compare familiar and transfer sites separately. Require at least 24 of 32 assignment pairs on the immediate question for evidence of strong initial recall. Only call writing a substantial source of loss with this baseline and a net loss of at least eight such pairs after writing, at least four more than after withdrawal. Report gains and losses separately. A story versus withdrawal contrast can reflect different requests, state change and elapsed tokens.
* Local only, sealed synthetic histories, no deployment, new data, runs on rented hardware or adaptation. Each saved model/direction limited to 45 minutes, 6.5 GiB GPU, 128 MiB new disk per start and 17 GiB local free. Each branch starts with an identical saved state. Neither a correct examiner guess nor a familiar response is itself evidence of creative reasoning.

### Reproduce locally

Use the same private working root and environment as [TANDEM](TANDEM.md). Substitute each completed parent ID. No extra fitting. The report includes each completed pair of replays.

    python -I -B seatplan_cases.py
    python -I -B test_seatplan.py
    python -I -B seatplan_run.py HOME exam 1/compact/rail
    python -I -B seatplan_run.py HOME repeat 1/compact/rail
    python -I -B seatplan_report.py HOME
    python -I -B seatplan_counts.py
