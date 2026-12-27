# WORDPROOF • what actually changed?

The original [CAMPFIRE](CAMPFIRE.md) grade asks if the writer uses a named person, compatible verb and tool, then later includes an effect word. A requested word in the wrong context can earn credit. Keep every old grade. This second analysis measures how often the ending also mentions something about the relevant problem. It cannot determine by itself what caused an outcome.

## Scope and limits

Use the exact free, generated, held-out stories of [BRIAR](BRIAR.md), including parents. Each writer has three panels of 12 assignments and their role-swapped twins. The same tasks recur across models and seeds. The generator changes the tool that must be used between situations, and the word the owner would like to see later. It gives the writer the effect word in the prompt. The reviewer can see if the word applies to a different subject.

For each automatic hit use a frozen vocabulary of possible subjects and another of possible use cues, one pair per task. Report subject anywhere in the effect sentence, in that sentence or the immediately preceding sentence, and any use cue following the valid tool mention through the end of the effect sentence. Require both nearby subject and use cue on the same occurrence for the extra screen. The rotation control changes the subject list to the next scene's while keeping the use list locked. A strict lexical check can count nonsense as valid and miss effective paraphrases. No credit for an unavailable or unreviewed case. Answers never receive a label, a list of candidates, a tutor or another inference step here.

Preliminary error analysis was based on reading both initial matches on seed 1 Emphasis. Those two known examples are excluded from the new prediction across additional matches. The automatic measure, an assistant reading, and an eventual independent blind judgement are different. Passing the first two cannot substitute for the third. Three seeds, all repeated conditions, one enrolment of each. Prespecified criteria in [ledger](LEDGER.md).

## Reproduction

Regrade the matching BRIAR records first. For mixed local and portable records use `storyport_scores.py`. Inputs remain private. The final command checks receipts using just the tables.

```
python -I -B test_wordproof.py
python -I -B wordproof.py INPUTS TRIALS
python -I -B wordproof.py test
```

## Known errors

|BRIAR Emphasis 1|Assignment|Unblinded reading of the generated outcome|
|---|---|---|
|Fire, item 5, second allocation|Use a hose for a drying apple tree|Cheering grew louder. No resulting growth of the tree.|
|Alone, item 8, first allocation|Use a watch to start the choir on time|Applause began. No stated start of the choir.|

The wording above describes the observations. The output text, optimiser and model checkpoints stay outside version control.
