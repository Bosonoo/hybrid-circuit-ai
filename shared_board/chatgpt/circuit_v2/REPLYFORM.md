# REPLYFORM • When the right name turns into another story

Registered 2026-12-24 00:31:36 UTC after inspecting the first linked and twice WRITELINK names and before fitting. On the interrupted panel 36 and 37 out of 48 respectively started with the right name. None delivered a correct short answer. This observation is retrospective. On the other hand, under correct prefix guidance in the 128 practice batches used for SOURCEVIEW, all three linked models favoured every piece of the correct authored name including the last stop, 256/256 per seed. Keep the disappointing free output as the primary starting point.

## Frozen question

Can a learned signal from the owner's request and the writer's own provisional next piece decide whether a reply is complete? No supplied name, answer choices or forced length at test time. Use three seeds and a GRU control on the same exposure. Standalone study at the text boundary, distinct from either the held-key interruption or permission to speak. It cannot open a new reply or fix the spelling it has already sent. A teacher can train the duration of an answer but cannot stop it during testing.

### Rule and controls

One held 512-current owner-post reading from the existing word and pair contacts. Sixteen features from the writer's own preceding and tentative pieces, including whitespace and case, with a small fading count of boundaries. A tanh projection (24 units) estimates closure. Its GRU control has eight units with zero initial state on each decision and the same temporal features. No extra recurrent author. The response end line can win only **after** a piece has been emitted. Test a learned preference at .5 against unchanged proposals and the same architecture trained with unrelated requests. Include one fixed diagnostic ending at the first proposed word boundary. The fixed rule has no credit as a learned result. Evaluate both early stops and excess words. No outside selection in a live policy.

Give the model 1,024 groups per seed. A name drawn from the practice roster begins all three versions. End after the name, after the named occupation, or finish the sentence. Teach on prefixes from those same longer draft pieces, so the tentative following piece offers no hint about whether to stop. Train on the immediate choice to end or continue, including internal pieces. Add one matched control prefix from an ordinary training reply in each group as a preserve example. Use no held requests or WRITELINK scores in training. Inverse class counts in the loss, 16 shuffled epochs, Adam .003, norm clip 1, 32 groups at a time. Fresh process replay. No new rental. Maintain 17 GiB free.

### Held tests

* Causal replay on the verified linked and twice WRITELINK histories. With a stop-only decision, each instruction, proposal and prefix before the first changed piece equals the original. Once a stop wins, no further piece of that reply is available. Mark any changed earlier turn as a failed full comparison rather than pretending that later states are still valid. Score a final question forked independently at the recorded end of each original story separately from preservation of the earlier history. Compare each delivered name to the name the writer actually chose, including final stop. Reuse 48 return, 48 ordinary and 48 reserved stories per arm, including nonsensical ones. Count the 96 older short trials and 96 turn responses before the return story. A replay can establish a terminal proposal, not typing or the state of the next interaction. Check fresh execution from a checkpoint separately.
* On 256 different invented names per seed, test three requests for each identical supplied opening. Hold all wording families and names apart from practice. Compare three different required stopping points. The writer sees its own potential output in this diagnostic. It earns no credit for composing the supplied opening. The three-way score denies credit to a first-word cutoff. Evaluate all output pieces including multi-piece names. No sealed histories.
* Per seed and on each WRITELINK arm require at least 24/48 exact names on return, a gain of 16, and at least 16/48 on reserved. Lose at most one correct name on any panel. No cut to an earlier occupation or greeting on return, no more than one early story cut per 48, no new loss on any of the four older skills. At least 80% complete triples in the supplied control with an advantage of 20 points over both unrelated requests and the fixed cutoff. Report all arms on each seed. Log prior contact and prior failures separately. All gates must hold for inclusion. Predict at least 16 additional correct return answers for two seeds. Expect the three-way test and preservation to be harder. Counterfactual stop labels, manually chosen contact features, marker and boundary information, synthetic vocabulary and an explicit response-ending output are advantages. This says nothing by itself about plot quality, free reasoning or stopping a mouse.

### Evidence boundary

The request in the original name task is a question about a name. An ordinary human might naturally use a sentence to answer. The earlier exact short-answer mark stays unchanged. Record how often the first complete word is correct and distinguish repeating the story from actually finishing an answer. All free stories and private responses remain local.

## Reproduction and first reading

Read [training cases](replyform_cases.py), [cell](replyform_cell.py), [fit](replyform_fit.py), [branch replay](replyform_run.py), [score extraction](replyform_scores.py), [contrast](replyform_totals.py) and [public test](test_replyform_public.py). Use CPU Torch, NumPy and tokenizers and the private verified WRITELINK receipts. Set `H` and `CIRCUIT_V2_HOME` to the same absolute private root. The initial preparation tried to unpack a one-turn list as two values. It stopped before fitting. Corrected by unpacking the single practice pair.

```sh
for i in 1 2 3
do
  for part in fit repeat
  do
    "$CPU" -I -B replyform_fit.py "$H" "$i" "$part" || exit 1
  done
  for parent in linked twice
  do
    for part in exam replay
    do
      "$CPU" -I -B replyform_run.py "$H" "$i" "$parent" "$part" || exit 1
    done
  done
done
"$CPU" -I -B replyform_scores.py
"$CPU" -I -B test_replyform_public.py --public
```

No weight download or application window for this study. The last command rechecks the public record alone. The names task uses the prior short-answer score at an exact stop, accepting the earlier normalisation of case and terminal punctuation. The diagnostic first word means the first nonempty space-separated word under the same normalisation. An early stop cannot fix the first spelling. In vectorised replay future provisional pieces are evaluated in parallel but never supplied to a decision. Ignore all later output after the first learned stop. First 8 triples per seed include prefix-only invariance checks.

On the first linked and twice writers the learned gate improved immediate 0/0 to 9/7, reserved 2/1 to 12/11 and return 0/0 to 11/10 exact replies per 48. Shuffled requests got 20/22 on return. GRU gate 24/28 and always stop after one word 36/37. No old skill losses for the learned gate but it stopped 48/47 of the original 48 return stories early. Those branches get **zero** credit as preserved visits. A matched first-word control also cut every return occupation or greeting history at least once. On the first two 256-triple tests the learned gate completed 49 and 35 triples. GRU completed 62 and 30. Reaching the intended name at all on assisted questions was easier than requesting the right amount of speech. The first linked story cut was after 8 to 21 pieces on the return panel, median 13. The original course specifically rewards finishing one sentence and has only a single random control point in each full writing example. This will be isolated in a separate registered lesson comparison.

The third recorded gate produced 30/256 complete opening triples, GRU 43/256. Neither the learnt nor equal-size comparison passed on any seed. For all three sets the unmodified opening gives zero triples and a fixed first-word policy gets all 256 name stops but no triples. See also [the single revision](REPLYFORMR.md).
