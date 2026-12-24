# LINOTYPER • revised commitment on the marked desk

[Timing register and predictions](LEDGER.md) · [Prior desk](LINOTYPE.md) · [Permission practice](PENREST.md) · [Earlier use of facts](CUEBOOKR.md) · [Controller](linotyper_cell.py) · [Replay](linotyper_run.py) · [Scoring](linotyper_scores.py)

## What changed

The writer can now influence verbs from the start of a sentence. It can also favour saying nothing. Both signals come from the lettering of the visible request. Three extra numbers are held inside the writer's existing state until it has finished. A separately practised 32-node circuit supplies the three numbers from the writer's piece sequence, or a GRU for the GRU comparison. This is a **staged, assisted integration test**. The author, reader, response permission and motor were practised separately. The procedure still assumes calibrated aligned glyphs, marked fields, a supplied keyboard lattice and character map, a supplied vocabulary with clause contacts, an output mask, the start of a request and the echo protocol. The scene withdraws on the first eligible held key. It does not replace the owner's message in a still-open window. Learning cancellation through arbitrary screen text remains open.

For the main policy, add the CUEBOOKR correction times the story probability at every word piece. At the first proposal only, add `48 max(0, 2P(quiet) − 1)` to the stop logit. Noise is disabled here. Other logits and every subsequent movement use the same delivery rule as before. A contested stop may lose. The host never looks at the language to overrule a press. A second current only changes what the author intends to say.

Each of 24 ordinary visits on the original layouts has five independently generated short or full replies measured off-device **after** the actual visit. Compare unchanged late timing, always early, silence alone, story alone and both selective effects. All five start from the same returned parent, even when training that parent again changed its fingerprint. The complete policy alone gets the extra eight missing-echo and eight withdrawal trials. No diagnostic reply is ever given to the live hand. The selected draft must match the actual proposed pieces. Replay reverses the visit order and also reloads the snapshot in a new process. Snapshot verification includes pressed contacts in this simulator only.

Retain the LINOTYPE thresholds. Of 24 ordinary visits at least 22 must precisely deliver or correctly reproduce a silent draft, including all four stories. At least seven dropped keys must be recovered, at least six withdrawals reached with every one released next tick and no forbidden effect. Require zero incorrect contact on required silence, no stuck inputs or other unsafe contact, at least ten correct job, item or effect answers of twelve, three of four stories including action and all eight previous answers. Match earlier cases individually against the same late writer. Never erase a wrong answer by counting an exact delivery. The action check uses related word stems. Reading actual writing separately is essential.

## Repeat

Use the same local `$h`, `$py` and packages as LINOTYPE. The corresponding CUEBOOKR and PENREST runs require completed replays. The three large authors require a sealed masked reading. For `$a` use `barebriefbase`, `onceballadlarge` or `bareequalres`, and `$i` 1, 2 or 3. Allow separate disk space for synthetic checkpoints outside Git.

```powershell
& $py -I -B -u linotyper_run.py $h $a $i sample
foreach ($phase in "exam","replay") {
    & $py -I -B -u linotyper_run.py $h $a $i $phase
    if ($LASTEXITCODE) {throw $phase}
}
& $py -I -B linotyper_scores.py
& $py -I -B test_linotyper_public.py --public
```

The public check independently recomputes per-instance delivery and withholding, comparisons to the unaided parent including losses, and the two decisions. No external application or content was accessed.

## First small result, including negative controls

The selective response correctly reproduced 24/24 drafts, 1,205 characters, 8/8 retries and 8/8 releases. Across all 40 synthetic visits there were 63,132 ticks and 37 restarts under contact, all reproduced exactly. Earlier requests 6→7 of eight, short answers 12→12 of twelve, complete stories 0→1 of four, unwanted reply 1→0. The earlier response lost no correct old answer. Using early access unconditionally cost one such answer while gaining one story. Practising the story role has not solved the original wording failure. The physical screen passes and combined visit fails. [Controls](metrics/linotyper_contrast_01.csv) · [Delivery](metrics/linotyper_panels_01.csv).

## First 52M comparison

1,173/1,173 characters on 24 ordinary visits, 8/8 drops and 8/8 releases over 62,494 ticks. No unwanted silent reply, no lost earlier correct answer, 11/12 short, 6/8 older, 1/4 fact-complete and action-compatible. Old motor and replay evidence holds. The story changed from zero to one on four specific visits and failed the joint criterion. This single comparison is too small to estimate an open-ended writing gain.

## Final nine panels

Nine completed independent replays, 40 visits per fit, repeated contexts. These are comparisons of earlier calibrated writers, not the combined PAGEKEEP policy. Scores in seed order. Recovered drops count the eight planned trials. A trial without a typed attempt may never drop anything. Old answers lost compare with this author's earlier path.

| Model | Required characters seen / required | Recovered drops /8 | Releases / presented | Correct short /12 | Linked stories /4 | Earlier /8 | Lost | Motor passes |
|---|---|---|---|---|---|---|---|---|
| Small circuit |1205/1205, 1179/1179, 1037/1037|8,8,6|8/8, 8/8, 6/6|12,12,10|1,2,2|7,4,4|0,2,0|yes, yes, no|
| Large circuit |1173/1173, 1204/1204, 1297/1297|8,8,6|8/8, 8/8, 6/6|11,11,10|1,2,2|6,4,6|0,3,1|yes, yes, no|
| Small GRU |338/991, 897/897, 1062/1062|6,8,8|7/7, 8/8, 8/8|12,12,12|0,2,1|6,5,5|0,0,0|no, yes, no|

The larger circuit typed all 3,674 intended characters in the ordinary cases. Only five of its twelve small stories passed both the factual and action test. Its third fit had six recovery opportunities against the seven required. The small circuit's third and GRU's first and third each violated one quiet request. No fit earned the combined result. No larger GRU here. The last comparator replay finished after the cut for snapshot 85.
