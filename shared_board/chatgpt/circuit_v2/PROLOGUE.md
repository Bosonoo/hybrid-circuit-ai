# PROLOGUE • can the writer use its own first answer?

Frozen 26 December 2026 in [the ledger](LEDGER.md). The goal is to find out if the short-answer successes in [TINKER](TINKER.md) help the subsequent event if the writer gets to say them first. One frozen Varied writer per seed. All 52,464,160 weights are unaltered. The emitted pieces feed the same recurrent transition as usual. This is a test of a conversation someone else initiates, with no claim about spontaneous planning or inspection of a visible page.

## What the writer sees

Single asks for a long story in the turn that provides the facts. Person first supplies the facts and asks who can help. Tool instead asks for the working object. In the two prompted conditions the second request has no facts. It asks for the long story or for silence. The two branches have the same state immediately before that instruction. A wrong first answer stays in the record. Retain the original interruptions, arithmetic, request for a name invented by the writer, return to the worker, silence request and short device reply. Reproduce the long generation with the exact original 2,048-step noise tape. Every short answer still has up to twelve pieces, greedy. Keep the earlier legal-output mask. All results are direct-text synthetic cases.

For the original 48 unfamiliar combinations first reproduce all free long and short answers before varying their use. On the same question and pre-answer state, feed the writer's own actual reply again and require the same full state. Then compare feeding a stop only and exchanging just that emitted piece sequence across opposite worker or item assignments. The latter are examiner substitutions and may involve different numbers of ticks. Finally repeat the full request including the factual description after the first turn. Double exposure to facts is its own control. No branch can affect any later branch.

The fresh panel has the fourth problem in each of four families, with three pairs of names per problem, opposite assignments of the two workers and two alternative tools. These four problems appeared in teaching with different working tools. Test new worker names outside the TINKER lesson roster, new wording and never-taught task plus working-tool pairings. Vocabulary may occur in pretraining. Run only Single, Person and Tool. Names, tasks and noise draws recur across methods and seeds. No estimate assumes 48 distinct underlying problems.

## Measurement

Use [the original grader](tinker_read.py). A clean event requires completed long form and actual use by the correct named worker of the functioning item before a later outcome word, with the original exclusions for rival and broken usages. Check a compatible physical action separately. This mechanical screen can accept an inappropriate use of an outcome word and miss a sensible paraphrase. It does not establish literary quality. Label the first failed requirement by a fixed checklist. Multiple failures can co-occur. Complete prompted visits also require the correct short answer. For Single there is no such question. A correct helper in a separate history never supplies a fact at test.

Apply the predeclared comparison separately to each seed and each panel. At least 12/48 clean, at least six above Single and two all-four groups. At least half of the clean stories also need a compatible action. Require no more unsolicited replies, no losses in the other follow-ups, and at least four complete visits. On the original panel only, attributing a benefit to the actual first words requires ≥4 more clean events than exchanging the replies and ≥4 more than dropping their content. Report gains and losses on identical assignments. All three seeds required for a decision. No claim of an unprompted plan from this test.

## Reproduce

Use the standard local environment and CIRCUIT_V2_HOME set to the trial root. The optional MIDLINE_COPY points only to verified duplicate inputs. The original TINKER exams, both replays and public recount have to be available first. Substitute seeds 2 and 3 under the same rules. All synthetic answers stay in the private trial root.

```
python -I -B prologue.py check
python -I -B prologue_scores.py INPUTS TRIALS check
python -I -B test_prologue_public.py check
python -I -B prologue.py INPUTS TRIALS 1
python -I -B prologue_scores.py INPUTS TRIALS
python -I -B test_prologue_public.py
```

## First start, 26 December • replayed

The same Varied writer produced the same 38,299 ticks and proof in each exam. All four comparisons missed the gate. Each row has 48 repeated cases.

|Cases and prompt|Correct actor in a tool action|Rival in a tool action|Clean event|Clean with specific action|All four assignments|Whole visit|
|---|---:|---:|---:|---:|---:|---:|
|Earlier, Single|28|5|9|9|0|0|
|Earlier, Person|36|3|15|15|1|0|
|Earlier, suppress person reply|35|2|13|13|0|0|
|Earlier, exchange person replies|22|13|11|11|1|0|
|Earlier, Person with facts repeated|35|5|13|13|0|0|
|Earlier, Tool|27|1|8|8|0|0|
|Fresh, Single|28|9|7|7|1|0|
|Fresh, Person|35|2|7|6|0|0|
|Fresh, Tool|32|2|6|6|0|0|

Actor counts include actions with a broken instrument. The two actor columns can overlap. The stricter clean event needs the working item, requested consequence and story form. The writer answered 40 earlier person and 41 tool questions, and 46 and 45 fresh ones. Median lengths on the earlier trials were 316, 317.5 and 309 words for Single, Person and Tool.

Asking for the person first repaired seven events and spoiled one. Exchanging only the reply changed which person acted, yet omitting the reply still left 13 clean events. On fresh requests Person repaired two and spoiled two. Matching the right actor was more common without any net increase in clean events. The proposed four-event advantage over a blank reply failed. No independent ability to decide to make a plan was tested. [Scores](metrics/prologue_summary_001.csv) · [repairs and losses](metrics/prologue_changes_001.csv) · [rules](metrics/prologue_decisions_001.csv).
