# Same story lessons for the smaller circuit and the GRU

[STAGECRAFT](LEDGER.md) asks what the two smaller writers can already do after the new lessons. The 52M reference is the aligned condition of [SEAFOLD](RIVERMARK.md). Each starts at its own open author. These are separate copies, never three actors answering together.

The [local fit](stagecraft_fit.py) uses the [same 360 batches](incharacter_lesson.py) as the large reference. Only the request, trace and last block are trainable. Batch 16 × 224, AdamW with β=(.9,.95), weight decay .01, deterministic CPU float32, no fused optimiser, one thread. Preserve recurrent tensors across chunks as in the [original loop](seafold_trial.py). The first process saves step 60 and reaches 70. Resume in a new process, require matching updates 61–70 and all restart witnesses, then train through 360. The reported update count excludes the ten repeated steps.

The [reader](stagecraft_read.py) uses the same 4,096-way mask, held requests, same-seed random draws, temperature .8, maximum 192 pieces and 12 greedy pieces for short questions. The 24 groups have four variants each in two wording families. Each variant changes which owner brought a device or which device still works. Free writing and three short questions fork from the account. The follow-ups about the character's name occur after the generated story. The exam includes the immediate question, an interruption, delayed and reset probes, plus the earlier 96 prompts. Reversing panel order and repeating every output must reproduce the first proof.

These are synthetic character and subword inputs. The tests have no real keyboard, clicks, screen input or autonomous inspection. Correct short facts or an ending alone cannot establish a coherent story. The matching small GRU comparison controls approximate author size and practice. It cannot isolate the independent effects of changing scale, initial weights and the memory architecture of the large author.

## Reproduction

In this directory `$h` denotes the private data root. The open authors, edition 1 alphabet and prior practice assets must already be present. Use fresh output folders for a new run. For an interrupted exam, `local_headroom.py` rechecks previously written panels byte for byte. An existing fit resumes from the saved step 60 in a new process. The wrapper waits when free space is low.

```powershell
foreach ($a in 'barebriefbase','bareequalres') {
    foreach ($i in 1,2,3) {
        & $py -I -B -u stagecraft_fit.py $h $a $i check
        & $py -I -B -u local_headroom.py $h stagefit $a $i pre
        & $py -I -B -u local_headroom.py $h stagefit $a $i fit
        & $py -I -B -u local_headroom.py $h stagecraft $a $i exam
        & $py -I -B -u local_headroom.py $h stagecraft $a $i replay
    }
}
& $py -I -B stagecraft_scores.py
& $py -I -B test_stagecraft_public.py --public
```

The last command uses only the public evidence. Replays verify numerical reproducibility, they do not increase the number of histories. The projects run concurrently on a shared computer. Wall times include resource waits. See also [when to bring a word into the story](CUEBOOK.md).
