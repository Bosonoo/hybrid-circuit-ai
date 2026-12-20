# What can a new draft borrow?

## Why change the loss

An earlier DAYBOOK example recovered from dropped presses and produced a long draft in the simulator. When checked against the two adjacent practice courses, 1,278 of its 1,309 words were inside shared runs of at least eight normalized words. A second example had 1,267 of 1,292. See [the writing notes](STORY_REPLY.md). None of the text samples or model files is in Git.

The larger concern is the pattern across all drafts. [PRESSRUN](pressrun.py) scanned 16 rows per course, two courses per seed and three seeds. It checks every previously recorded span against a fresh per-row search. The two 52M fits per seed produced 72 long drafts. Of 53,270 total words, 39,977 lost coverage when matches exclusive to the fourth SPINDLE row were removed. This is the lesson that practises narrative craft. See the [six source checks](metrics/pressrun_checks.csv), [draft results](metrics/pressrun_drafts.csv) and [summary](metrics/pressrun_summary.csv). The search does not cross turn boundaries. An eight-word match can be common wording. Its absence would not prove originality. An association with one stream alone does not identify the effect of changing training.

## Controlled comparison in progress

[FRESHINK](freshink_train.py) goes back to each of the twelve pre-SPINDLE parents. The same course has 16 rows, each supplying 256 contacts per update for 10,240 updates. The three seeds cover BRIEF, the small residual GRU, the large bare circuit and the large one-read circuit. There is no 52M GRU parent in this collection. Each of the two new variants is paired with the earlier trained baseline. No change to the inference network, number of learning steps, lesson order, state or prompts.

* **Original** uses the checked SPINDLE losses.
* **Select** multiplies the loss weight for ordinary reply words on row four by .02. The earlier practice-only labels preserve high weight on the name, content anchors, leading contacts and short responses. Keep the prompt and terminator. Keep the original denominator.
* **Even** changes every weight on row four by a common ratio, matching the total target weight in each chunk under Select. This matches mass, with no guarantee of equal gradient norms. The other 15 rows retain their weights.

Use [the same paired prompts](spindle_cases.py), random draws and scoring functions. Save before the change, then try the real revision and the imagined one from that state. Require the same passage to survive the original constraints and all follow-up answers. For the long result count positions in matching spans of at least eight words. Require at most 15% of the draft and no run of 32 words or more against SPINDLE. Repeat using the union with REFRAIN. Only the first answer and the first draft count. An improvement needs at least two additional long visits per seed over original with earlier skills retained. A specific selective gain needs two over Even per seed too. Report 9/12 short visits, four complete long pairs, 10/12 on each adjacent control, 108/120 on each of eight additional tasks, protected earlier questions and delayed recall separately. See [the ledger](LEDGER.md) for the prediction. The original test is development data now. No independent creative judgement, screen or launch credit here.

## How to repeat the fit

Use the SPINDLE source packs and verified REFRAIN parents described in [the previous protocol](SPINDLE.md). Each fit requires a clean private folder for results. Select the appropriate family, reading mode, seed and view. The original byte hashes of the stream, previous model, program files, alphabet, step-110 restart proof and final weights are checked. Only transfer a trusted file after verifying its hash. Example for seed one, one extra read, Select, with `$h` outside Git and a compatible CUDA environment.

```powershell
$parent = Join-Path $h 'v2refrainfitonceballadlarge1/parameters.f32'
$sha = (Get-FileHash -Algorithm SHA256 -LiteralPath $parent).Hash.ToLowerInvariant()
$early = Join-Path $h 'v2freshinkpreselectonceballadlarge1'
$fit = Join-Path $h 'v2freshinkfitselectonceballadlarge1'
$common = @('--data',$h,'--family','balladlarge','--seed','1','--mode','once','--view','select','--parent',$parent,'--origin',$sha,'--device','cuda')
python -I -B -u freshink_train.py @common --through 110 --out $early
python -I -B -u freshink_train.py @common --through 10240 --out $fit --restart $early
```

For local evaluation the original and new fit folders need checked receipts. After the export is present and the original progress files are verified, the transfer process leaves an empty `arrived` file. The loader rechecks the full hash and the replay proof. Keep any other copies and logs outside Git. Run these checks once per seed, with all arms available before matching drafts.

```powershell
python -I -B test_freshink.py
python -I -B test_freshink_scores.py
foreach ($i in 1,2,3) {
  foreach ($arm in 'barebriefbase','bareequalres','bareballadlarge','onceballadlarge') {
    foreach ($view in 'select','even') { python -I -B freshink_run.py $h $arm $i $view }
  }
  python -I -B freshink_match.py $h $i
}
```

The [measurement reader](freshink_scores.py) separates completed training stages, drafts awaiting searches and final comparisons. A completed step-110 control or a downloaded fit alone earns no score. The ledger and [costs](COSTS.md) separately count charged staging and unsuccessful checks.
