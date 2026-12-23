# The verb before the instrument

A writer can insert the right **name** of a tool after it has chosen an incompatible **action**. The owner's question about an unfinished thought has two parts. Can switching the evidence already alter the action with everything else held fixed? Can a remembered decision influence a later action after an interruption? Only the first is tested here.

## Pause and fork

Use [the original writer](CUEBOOK.md)'s actual stories in each seed. No teacher provides an opening. Scan all 192, preserving those with no recognisable verb or tool in the denominator. Identify the first action with a complete known practice stem before any device name, including errors. Before the first piece of that action, including its initial space, replay the writer's own exact prefix. Require an unambiguous byte boundary. Compute the two candidate sets of initial pieces from the two practised action descriptions per instrument. Keep unique starts only, removing pieces shared by the two candidates. More than one action may start with the same few letters. Omit a case from the preference comparison if either set is empty. This privileged fork cannot generate a story or count toward the companion tests.

[The examiner](beforeword_run.py) takes six readings at the identical pre-verb state. They are the earlier switch, the linked read, an identical recomputation, matched shuffled training, and two substitutions into just the new contacts. One switches which instrument works. The other exchanges ownership while preserving usability. No other part of the writer changes. Check replay of the first native tick in each nontrivial group, recomputation, the sampled output with the original random draws through the examined site, and reverse-order reconstruction from disk.

Measure log probability of all working starts minus log probability of all broken starts, at temperature one among all legally emitted tokens. Report their combined probability too. A piece can win this comparison without being the next word the model would say. In [the panel table](metrics/beforeword_panels_01.csv) preference scores are in half-points, so 2 means correct and 1 means an absolute log-odds gap at most 0.000001. Require 16 eligible stories per form and fit, 65% correct, a ten-point gain on original and shuffled, 15 points over the opposed read, median paired log odds increase of 0.5 over that read, and at most ten points of net movement after only swapping possession. All seeds and both wordings must clear it for that family. Only the [ordinary generation test](CUEBOOKR.md) measures deployment behaviour.

## Recovery and first result

The first small fit examined 96 stories per wording. The action could be located in just 9 common and 4 reworded cases. Preference among these changed from 5 to 8 on the familiar prompts, and 2 to 4 on rewording. Switching only the supplied evidence on the new contacts cut them to 1 and 0. Neither sample qualified. All 723 sampled pieces up to those sites reproduced. This small selected group cannot support the general claim.

The lightweight local Python environment failed the original parent settings check before evaluation. The regular research environment passed it. A separate loader comparison found a cross-platform difference. Windows and the remote worker used different Torch builds, 2.14.1 and 2.9.1 respectively. The randomly initialised arrays for the same seed and dimensions have different hashes. The original code therefore stopped before a large probe. [The large reader](beforeword_large.py) records both initial hashes, confirms each platform's matched starting pairs, checks the returned replay and reconstructs **every trained parameter** using original full-file digests. It does not fill anything with the fresh random values. A regenerated initialisation is not claimed. The frozen exam, source weights and thresholds remain unchanged.

## Reproduction

Use the ordinary research Python and private parent fits in `$h`, with the same absolute `CIRCUIT_V2_HOME`. Use `$a` from `barebriefbase`, `bareequalres` and `onceballadlarge` and `$i` from 1 to 3. For large fits seal the masked reading first. The only outputs copied to the public project are summary measurements and fingerprints, including [individual contexts](metrics/beforeword_cases_01.csv), [probabilities](metrics/beforeword_read_01.csv) and [controls](metrics/beforeword_effect_01.csv).

```powershell
$file = if ($a -eq "onceballadlarge") {"beforeword_large.py"} else {"beforeword_run.py"}
foreach ($phase in "exam","replay") {
    & $py -I -B -u $file $h $a $i $phase
    if ($LASTEXITCODE) {throw $phase}
}
& $py -I -B beforeword_scores.py
& $py -I -B test_beforeword_public.py --public
```

## First small circuit

The [two readings](metrics/beforeword_panels_01.csv) had 9 and 4 eligible sites out of 96 each. No mismatch on the 723 replayed pieces. Conditional on this small selected sample, evidence for the working action led on 5 and 2 sites before the change, 8 and 4 with it, 1 and 0 when exchanging tools. Both panels missed the minimum 16. This is a selected comparison of two sets of beginnings given the old draft, with no claim about complete stories.

The first large check stopped before measurement. The installation used for local inference and that used to initialise the remote auxiliary parameters differ. Initial random tensors differed despite matching seeds. The separate loader verifies the original initialisation and final tensor receipts from the returned fit. The extra local initialisation fingerprint is retained for comparison. The calculation uses the actual returned floats.

## First large reading

Of 192 old stories, 34 familiar and 28 reworded have an identifiable first action site. Before the word, the evidence for the correct action led the competing one in 18/34 and 13/28. Early access improved this to 33/34 and 24/28. Exchanging just this read gave 1 and 0. Exchanging possession alone gave 34 and 25. Among **all** output pieces the top prediction was a permitted working start in only 1 and 0 baseline cases, increasing to 29 and 16 with the added current. Median combined probability mass of the two sets rose from 7.6% and 8.1% to 96.5% and 74.6%. One of 1,748 reworded prefix samples crossed a CPU versus GPU sampling boundary. All 2,038 familiar comparisons agreed. Both panels pass the distribution test for this seed, including the reworded panel I thought would struggle. Only one fit. [First-piece effects](metrics/beforeword_effect_01.csv).

The second 52M run rebuilt a different earlier reader, despite reproducing all edited writer weights. A cross-reader result keeps the original frozen writer, extracted prefixes and original late spelling reader while evaluating the new output path from that run. Such a result is explicitly ineligible for a matched-parent conclusion.

## First transfer to a different reader

In large seed 2, with the historical reader, the extra 192 interactions learnt with the new reader shifted preferred action from 24 to 42 of 42 familiar paired sites and 18 to 28 of 29 unfamiliar sites. Exchanging the device reduces these to 1 and 3. This comparison is **ineligible** for the original matched claim. The source reader failed exact replication. The test examines probabilities at the preselected verb site with a prefix supplied. It cannot establish autonomous timing, drafting quality or safety.

## Other paired sites

Small seed 2 preferred compatible actions at 7→20 of 22 familiar sites and 9→14 of 14 changed sites. Only the familiar panel passes. In the third 52M cross-reader diagnostic the paired preference was 26→43 of 43 familiar sites and 19→32 of 35 changed sites. Instrument exchange left 0 and 4. One of 2,221 changed-prefix checks differed. Both third large panels are ineligible because the historical reader did not match. Preserve these failures and [case counts](metrics/beforeword_panels_01.csv) alongside the direction of change.

## Last small circuit

Third small seed 12→21 of 23 familiar sites, 3→4 of four changed sites. The familiar distribution passed. Four sites are insufficient under the registered criterion. No three-seed success on unfamiliar wording.
