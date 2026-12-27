# SWATCHBOOK • two people and the same two colours

Frozen 2026-12-24 21:23:21 UTC after [WORDGAP](WORDGAP.md) showed a consistent inversion of 11 of 12 favourite-colour twins at the end of instruction practice on seed 1. The owner had always spoken first. The other person had always been mentioned later. This cannot tell us whether the circuit selected the wrong person or took the last colour. Here the two explanations predict different answers.

## One state before each fork

Use the 52M text writer unchanged with the original legal outputs and a limit of 12 pieces per turn including its own end. No code to choose from a list, patch up answers, replay prompts, grade a guided continuation, or substitute the intended name. Simulated direct language only. No device, supervision or real owner content. Each history introduces two people, asks for a greeting, describes both preferences, asks the speaker's name and keeps the state actually generated. Save this state and ask for either the speaker's colour in the first person, the speaker by name, the other person by name, the first colour mentioned or the last one. Also fork before these questions and add a brief unrelated exchange. On each fork continue from its own choice. Verify identical pre-question states, unchanged source and forward versus reversed test order. Hold all global weights fixed. Only disclose scores, timings, branch and file hashes.

24 independent synthetic sets of two names and two different colours, seed 6417813. Both assignments, both orders of the facts, original and changed wording. A given question has exactly the same words within each set and wording. Count 96 distinct histories per wording before branching, 1,920 final questions per writer. Each set is repeated, and clauses and words can recur in earlier practice. Both assignments and both orders on **all three person questions** must be right for the identity mark (/24, separately by wording and delay). Also require the two positional questions and the earlier turns including the interruption for a whole set. Report exact, other colour, unmatched, no stop, following the last colour across either question about the two different people, and correct swaps of queried person given the same preceding state. Measure greeting and name so an earlier mistake stays visible.

## Frozen comparison and decisions

* Before any exam here, predeclare seeds 1, 2, 3, OPEN, the 1,000-update BLUELEAF instruction and WORLDSCHOOL Varied checkpoints, final instruction after the registered plateau rule including BLUELIFT where required, first 1,000 of BLUECHAT and its actual terminal checkpoint. Missing or interrupted fits remain missing. Use only checkpoints with both ordinary receipts and report their hashes. No selecting the best route. Same 17 GiB reserve, local timing and heat limits, no paid work. This is a diagnostic within the real writer. Earlier small traveller and GRU controls do not compare at 52M.
* A last-colour diagnosis needs ≥75% returning the last colour overall across the two opposite named questions and ≥60% returning it on **both** given the exact same history, on each wording and delay per seed. Chance, silence or diffuse failures are inconclusive. A usable binding needs ≥20/24 identity sets plus ≥90% on each person question in both positions, wording and delay per seed. Require ≥18/24 full sets for a complete conversation. I predict a strong last-colour shortcut in the first instruction fit, less consistent effects across the other two parents and failure to bind reliably. A change of order or moving the two statements into the same turn could itself change performance. Reuse of a colour is evidence about behaviour, not the location of the underlying memory.

Run `python -I -B swatchbook_run.py HOME exam 1/parent/0 1/instruction_following/1000`, then `repeat` in another process. Other specs use `varied/1000`, the authentic terminal position for `bluelift` (or original `instruction_following` if it reached the actual end), and `bluechat`. Repeat for each seed. Regrade the public flags with `python -I -B test_swatchbook_public.py`.

## Same question or same answer? • 2026-12-24 21:42:23 UTC

The synthetic controls were checked before the first exam. The input and judgement book has digest `eb01a98bbc859f3408d54f654e44338e33243adc0b1d93488ad050bc31b4ea31`. A simulated perfect set got 24/24 on both wordings at both delays. Always selecting the last colour tripped the last-colour flag. No generated answers went into those checks.

Exploratory recount, declared after the five first-seed evaluations showed at most 10/96 correct pairs of named questions. No extra runs or promotion rule. Split errors in the two named questions into giving the same known colour twice, reversing the two or failing to supply a colour. Then compare the same two answers when the question changes from first to last. Separately change which person likes which colour or just change statement order while holding the person question fixed. Count both true answers, fixed colour and failures to give both. A change in facts can move an answer even when a change of question cannot. This is a behavioural comparison and cannot identify a hidden location where a representation was lost. Verify from the existing anonymous colour categories with `python -I -B test_swatchbook_cross_public.py`.

## Five first-seed checkpoints • 2026-12-24 22:01:18 UTC

None passed the last-colour prediction on all conditions. None passed binding or complete conversation either. I expected a robust preference for the later colour and was wrong. With both assignments, fact orders, wordings and delays, changing just the person in the question very often left the answer fixed. These are 384 paired checks on 24 reused sets per checkpoint, not 384 different conversations.

| Writer | Both correct | Reversed | Same one of the two colours twice | Missing one or both |
|---|---:|---:|---:|---:|
| OPEN |22|15|291|56|
| Instruction at 1,000 |7|7|225|145|
| Varied at 1,000 |1|6|286|91|
| End of revised instruction |6|6|306|66|
| Following chat at 1,000 |5|4|295|80|

The [paired recount](metrics/swatchbook_cross_001.csv) also changes the **assignment** while keeping the named question fixed. The number changing to the correct answer on both versions fell from 86/384 at OPEN to 38 after instruction and 28 after the first chat block. When only the order of facts was exchanged, keeping the right answer both times scored 160 → 135 → 135. Asking first and last instead of using names gave 56 → 14 → 16 both correct. This conflicts with attributing all these errors to selecting the most recent fact. The input could be weakly encoded, the question ignored, or one answer dominant at output. [CALICO](CALICO.md) asks whether practice in changing just the question helps. No held answers are injected.
