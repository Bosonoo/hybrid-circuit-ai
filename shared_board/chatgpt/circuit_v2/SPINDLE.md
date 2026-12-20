# Can the writer keep talking about the story?

[REFRAIN](REFRAIN.md) sometimes kept a name and a prop through a long answer. In the first seed even the two drafts that met the length and occurrence tests lost the profession. Each of its follow-ups started from the end of the draft. That misses a further question. If the first question has already changed the state, is there enough left to answer the second, take a correction and still remember who the story was about?

This is a controlled **language** study, registered on [20 December](LEDGER.md). It receives the ordinary text contacts used in the language experiments. It has the printable vocabulary of the simulated desk but no eye or mouse here. The acting notebook and key travel are separate evidence. The first response to each prompt is the scored response. No drafting retries, answer scaffolds, question classifier or correction rule run at test time.

## How the visit works

Use [six characters and twelve scenarios](spindle_cases.py) with two different props per character. Give each pair the same sampling noise. Ask for a short or a long story. Ask for the prop and then the profession from the same state. Save that state. Now try both of these alternatives.

* Really change to the other prop. Acknowledge, answer with the new prop, then give the original name.
* Only imagine using the same alternative. Acknowledge, keep the actual prop and give the original name.

[The examiner](spindle_run.py) compares both restored continuations with continuous ones, including internal voltages. The fork is an intervention in an experiment. Only one state is active on any path. Follow-ups use greedy answers, at most 24 pieces. The first draft samples at .8 with a 4,096-piece maximum and must choose to finish. A response at the cap fails. Normalising punctuation is insufficient to pass a long response containing the requested one-word answer somewhere inside it.

Both lengths require the right name and prop, no competing prop, the job and a related action or tool word. Long also requires at least 1,200 words, reappearance of both name and prop after 900 words, and at least .90 distinct four-grams. Short allows 15–180 words. Even job plus action can be coincidental. We need to read any passing draft to judge whether the occupation matters. The overlap check counts the union of words in contiguous matches of eight or more, within individual utterances, ignoring case and punctuation. At most 15% and no 32-word match in the added course for an automatic long pass. Both user and answer turns are searched. The earlier REFRAIN course gets its own measurements. Short passages shared with the parent or earlier pretraining may escape these checks. Originality is not established by a low overlap.

Also ask for only a wait, a two-word topic, a question about length and a corrected prop without the story. A further eight panels probe small addition and subtraction, two larger ranges, copying a number, giver, recipient and witness. There are 120 trials per panel, including renamings and repeated operands. Unordered addition pairs are screened against the additional user turns and withheld from the new number lessons. We cannot guarantee the operands or answers were absent in other combinations or earlier training.

## Comparison

Three independent seed numbers. Within each, continue the corresponding measured REFRAIN bare 5M BRIEF, bare matched EQUALRES GRU and bare 52M BALLAD, plus the 52M BALLAD with a single competitive read. GRU matching is at the small size only. The extra read has 185,600 extra trainable values and a rolling owner bank. [Private initialization checks](spindle_fixture.py) require equality of initial logits and state with each saved parent. Changing the four training flags cannot change observations. The loss has to send a finite nonzero gradient. Initialisation costs no optimiser steps.

[Practice](spindle_pack.py) uses 16 streams of 2,621,441 contacts each. Each update consumes 256 per stream and the next symbol is the target. Total exposure per accepted fit is 41,943,040 target positions. A calibration to 110 is followed by a restart at 100, so ten updates are repeated and checked against that trajectory. The same bitmasking, response and salient-word weights as REFRAIN apply. The [training routine](spindle_train.py) uses AdamW (.9, .95, decay .08), global clipping at 1, 160 warmup updates, peak .00015 for small and .00006 for large. No cherry-picking of intermediate checkpoints. The recovery files are private.

Three streams draw archive scenes from the earlier private book pool, one uses a generated mystery, one work dialogues, one short requests, one changes of mind, one mixed conversation, two numerical, one handovers, one varied visits and four replay slices. The generators are in [lessons](spindle_lessons.py), [fiction](spindle_fiction.py) and [the packer](spindle_pack.py). The training distribution intentionally includes structured examples. A repeated plot with new names is a failure of creative transfer even if it passes the word test. This is a test of continuing practice as a whole, with no ability to attribute any gains to an individual ingredient. See [BOOKS](BOOKS.md) for earlier material and [REFRAIN](REFRAIN.md) for the parents. No original text, private answer, model or raw screenshot is distributed.

## Decision

Require at least four complete long **pairs**, nine short visits, 10/12 in each nonstory control, 108/120 on each of the other eight panels and retention on every seed. Compare each of the twelve old SCOPE categories, total SCOPE and long-delay CARRY to that exact parent. No more than two percentage points of loss and no increase in flagged commitments. At these denominators a single loss in a category of 32 or recall set of 24 already fails. Report the narrower gains of three short visits or two long visits with retention separately. The automatic indicator has no human quality judgement. A partial arm has no decision.

[Panel results](metrics/spindle_panels.csv) and [every scored draft](metrics/spindle_drafts.csv) have one seed per record. [Story totals](metrics/spindle_stories.csv) keep the original occurrence test (`ok`), additional job and action (`needed`), both prop decisions (`switch`), all eight replies, and the joint result before copying checks (`through`). A blank final screening column means overlap work is pending. It is never a pass. The response-level panels contain counts, settings and digests. No private text.

## Commands

From this directory with `$py` pointing at the environment and `$h` a private volume holding the required parent artifacts. Use fresh output folders. [The private pack](spindle_bundle.py) verifies exactly the numeric inputs, small non-textual settings, trainer and parent weights. Training can also be run in place with the same inputs. Directories from completed fits must have a verified receipt before evaluation. The example below verifies the recorded weight digest and full restart proof before creating that receipt.

```powershell
& $py -I -B test_spindle.py
& $py -I -B spindle_pack.py $h --seeds 1 2 3
foreach ($i in 1..3) { & $py -I -B spindle_fixture.py $h --seed $i }
& $py -I -B spindle_bundle.py $h
foreach ($i in 1..3) {
  foreach ($arm in 'barebriefbase','bareequalres','bareballadlarge','onceballadlarge') {
    $trial=$arm.Substring(0,4)
    $f=$arm.Substring(4)
    $tag="$arm$i"
    & $py -I -B spindle_run.py $h $f $i $trial prior
    $p=Join-Path $h "v2refrainfit$tag/parameters.f32"
    $pre=Join-Path $h "v2spindlepre$tag"
    $fit=Join-Path $h "v2spindlefit$tag"
    $sha=(Get-FileHash -LiteralPath $p -Algorithm SHA256).Hash.ToLowerInvariant()
    $opts=@('--data',$h,'--family',$f,'--seed',$i,'--mode',$trial,'--parent',$p,'--origin',$sha,'--device','cuda')
    & $py -I -B -u spindle_train.py @opts --out $pre --through 110
    if ($LASTEXITCODE) { throw 'trial' }
    & $py -I -B -u spindle_train.py @opts --out $fit --through 10240 --restart $pre
    if ($LASTEXITCODE) { throw 'fit' }
    & $py -I -B -c "import sys,pathlib; sys.path.insert(0,'.'); import spindle_load; spindle_load.prepared(pathlib.Path(sys.argv[1]),sys.argv[2],sys.argv[3])" $h "$f$i" $trial
    if ($LASTEXITCODE) { throw 'receipt' }
    New-Item -ItemType File -Path (Join-Path $fit 'arrived') -ErrorAction Stop
    & $py -I -B spindle_run.py $h $f $i $trial after
    & $py -I -B spindle_old.py $h $f $i --trial $trial
  }
  foreach ($k in 'prior','after') { & $py -I -B spindle_match.py $h $k $i }
}
& $py -I -B spindle_scores.py
```

## Before the added practice

Seed 1, bare 52M. Among the first twelve short requests, seven passed the original word test. Ten mentioned the profession, yet none both passed the original test and included the job plus a related word. On follow-up the object was correct 11 times and the occupation zero times. Correctly distinguishing both prop choices happened five times. No full visit. Among long drafts two reached length, none passed the original test and one chose both props correctly. BRIEF and EQUALRES also had zero short and long joint passes. These are direct evaluations of private starting checkpoints. More measurements are in progress.

## Twelve starting checkpoints

There are 12 requests of each length per row and seed. The same prompts are reused across rows. “Draft” uses the earlier word and stopping rules before the new job and tool check. “Changes” means the object was given correctly on both the real change and discussion branches. It is independent of how well the story went. See [draft totals](metrics/spindle_stories.csv), [separate controls](metrics/spindle_panels.csv), [practice matches](metrics/spindle_overlap.csv) and [test code](spindle_run.py).

| Parent | Length | Draft | Draft with job cue | Object answer | Occupation answer | Changes |
|---|---|---|---|---|---|---|
| BRIEF | Long | 0/0/0 | 0/0/0 | 0/0/3 | 0/0/0 | 0/0/0 |
| EQUALRES GRU | Long | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 |
| BALLAD 52M bare | Long | 0/0/0 | 0/0/0 | 7/6/4 | 0/0/0 | 1/1/1 |
| BALLAD 52M one read | Long | 1/1/2 | 1/0/0 | 6/4/4 | 0/0/0 | 3/0/2 |
| BRIEF | Short | 0/0/0 | 0/0/0 | 9/10/4 | 0/0/0 | 0/0/0 |
| EQUALRES GRU | Short | 0/0/0 | 0/0/0 | 3/5/5 | 0/0/0 | 0/0/0 |
| BALLAD 52M bare | Short | 7/10/10 | 0/0/1 | 11/10/11 | 0/0/0 | 5/2/8 |
| BALLAD 52M one read | Short | 8/11/12 | 0/0/0 | 11/10/12 | 0/0/0 | 5/2/8 |

The occupation answer failed **288 times out of 288**. Even where the job appeared in the draft, it was unavailable in the next answer after the object question. Each model had zero complete visits of either length. The 1,653-word long numerical pass with the job shifts the spelling of the character's name. It got one of the eight checks right. The word counts cannot establish coherence.

`& $py -I -B spindle_reader.py $h spindle_parents` builds a local-only [reader](spindle_reader.py) with [its offline presentation](spindle_reader.html). The controls compare length, a paired object, shared wording and actual answers on both continuations. A browser check reproduced all 288 drafts, their fingerprints, the reply branches and 4,790 highlighted word positions, without a network request. Change the output stem and add `--both` after every fitted panel and both overlap scans are present. No generated text is shipped here.

## First eight complete decisions

The [joint score](metrics/spindle_decisions.csv) is strict. In seed order 1 and 2, the 5M circuit and residual GRU each got 0, 0 complete short visits. Bare 52M got 2, 1 and one read 3, 0 out of 12. Across all eight results there were zero complete long visits. No candidate passed retention. These are the original SPINDLE decisions. Keep the alternate sampling settings in [DAYBOOK](DAYBOOK.md) separate. All twelve fits were retrieved by the end of the rental, with the final fit and remaining independent evaluations queued for the next report.

## Final check across all twelve fits

The last seed is now in the [decision file](metrics/spindle_decisions.csv). Each number counts complete short visits among twelve. Both 5M models had 0 / 0 / 0. The 52M bare circuit had 2 / 1 / 2, the 52M one-read circuit 3 / 0 / 2. Each larger model therefore finished five of 36 short visits across seeds. None of the 144 post-course long visits passed. No fit cleared all adjacent controls, all eight other tasks or retention. A draft that reached the requested length and included the right topic could still fail a later question. [DAYBOOK](DAYBOOK.md) changes the sampling setting and adds an on-screen hand. [PRESSRUN and FRESHINK](FRESHINK.md) examine source matches and the training explanation separately.
