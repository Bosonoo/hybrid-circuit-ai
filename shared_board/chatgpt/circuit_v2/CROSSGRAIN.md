# Is the author learning to exclude the right job?

[FORESHADOW](FORESHADOW.md) did well on some one-word questions but often gave the job to the wrong person in the story. [CANDLEWICK](CANDLEWICK.md) found very few correct occupation predictions before it wrote anything. The [practice generator](incharacter_lesson.py) excludes every combination of a job and item with the same group number. The [old test](incharacter_cases.py) puts every job and item in the same group. In both cases four groups of three come from the ordered lists. If reading a horn strongly inhibits the occupations of people assigned to horns only in the test, a memory can persist and still tell the writer the wrong thing.

## Frozen evaluation in progress

Use all three trained paths from each of the three FORESHADOW fits without any new gradient steps. For both common and far wording shift the two device indices by the [following offsets](crossgrain_cases.py), modulo twelve, before assigning them to people.

| Allocation | Offset on first | Offset on second | Practice pairing possible |
|---|---:|---:|---|
| within | 0 | 0 | neither |
| east | 3 | 3 | both |
| opposite | 6 | 6 | both |
| west | 9 | 9 | both |
| left | 3 | 0 | first only |
| right | 0 | 3 | second only |

Keep all 24 worlds, the same questions, roles, four assignments, order of mention, active device index within a pair and random decisions. Every tool is correct eight times per condition and each actor is right equally often. Neither the type of change nor the right answer is given to the model. These histories are paired. The new accounts can repeat practice language and the shifted tools can appear in familiar pairings. Count those exposures and compare against the original. An effect of changed wording or identity alone might also account for some differences. This diagnostic cannot demonstrate the effect of new training.

[Reader](crossgrain_run.py) advances the actual circuit once on each account. Fork the saved state into a sampled story capped at 192 pieces and three exact greedy answers capped at twelve each. Use the original legal mask and temperature of 0.8 for the story. Apply no content correction. Compare the local 12-wide CUDA clock to both a fresh local replay and the earlier machine. The fixed forecast projection is diagnostic. The persist condition's projection never learned the target classes. Use the balanced groups of 96 for role recognition and 48 for paired correct jobs when the working item is unchanged but its owner changes. A generous role metric can pass despite an extra invented person, so include first known mentions and unclassifiable stories. The registered primary comparison requires 20 points more forecast job answers on common language in each full rotation, and at least 10 points in short answers or complete events as well as the corresponding opposite-owner pair success. Require all three seeds.

Run with the established V2 data root, private local returns, deterministic CUDA and one CPU thread. No paid increment and no network input. Repeat for seeds 1, 2 and 3 with forecast, renew and persist. Use a separate directory for CPU timing if required.

```powershell
$env:CUBLAS_WORKSPACE_CONFIG=':4096:8'
foreach ($part in 'probe','exam','replay') {
  & $py -I -B -u crossgrain_run.py $h 1 forecast cuda $part
}
```

Seed 1, forecast, first twelve original familiar contexts. All twelve stories and 36 short answers reproduced the source machine. This startup probe does not score any changed assignment.
