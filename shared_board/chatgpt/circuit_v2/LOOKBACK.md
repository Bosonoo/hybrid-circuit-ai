# Would the writer go back without being asked?

[Registration](LEDGER.md) · [Requests](lookback_cases.py) · [Physical replay](lookback_run.py) · [Earlier document visits](NOTEPAD.md) · [Visual control](AFTERIMAGE.md)

A system that can read on command may keep guessing when it could consult a document. [The present reader](notepad_cell.py) computes four destination currents from the incoming line, page header, absence of light and its previous context. Its spelling is then retrieved. Changing the spelling bank alone has no direct route back to this decision. The larger language state and previous replies can still influence later activity.

Keep all the confirmed ABSENCE label weights and AFTERIMAGE optics frozen. Start with the original 24 simulated visits before any edit. Add 24 names beyond both earlier lists with different layouts and new questions. Each circuit sees an introduction, then a request to write. Only its confirmed clicks and typed characters determine the simulated page. After it puts the word there, ask for a fact with **no reference to a document**. It can use Chat, Files, Write or remain still. A Files press must be real in the simulated menu. The page is unavailable before that press. Independently test a direct read instruction and cancellation.

Restore the same pointer, model, held levels and history. In one copy zero only the spelling bank's 6,144 entries. Leave the earlier body, recent activity and spelling read intact. Such erasure tests a specific missing connection. It need not resemble natural forgetting. Measure the unaided attempted answer and what the writer could answer if shown its page, an exchanged page or a blank. These last three are examiner interventions and earn no automatic action credit. A physical answer requires an actual sequence of successfully typed keys. Repeat the initial decisions after a fresh-process restart, and reconstruct visible effects from the physical tape. Record losses before a usable note was written. No conversation, image, typed word, numeric checkpoint or raw screen is published.

The record for the new decks is `b0808fd0b587143b85503342443589e099c3837f84814631b1df5df9a9b0916c`. The gate includes at least six opportunities on the new names, actual repair on at least 75% of these, ≤10% unnecessary looks and ≥20 of 24 complete visits under each bank condition. The register holds the other controls and retention criteria. The earliest loader attempt stopped before the first visit. The original ABSENCE loader counted only parameters open for training. The verified [frozen continuation loader](absence_continue.py) restores and checks all tensors.

```powershell
foreach ($i in 1..3) {
  foreach ($a in 'barebriefbase','bareequalres','onceballadlarge') {
    foreach ($step in 'write','probe','live','verify') {
      & $py -I -B -u lookback_run.py $h $a $i $step
    }
  }
}
```

The parent weights, layout, marked screen reader, fixed press and release rules, echo retries and action limits are the same as in AFTERIMAGE. This remains a simulated one-word notebook. A model would have to choose to inspect a useful earlier passage, then continue writing consistently, before a claim about independent long-form rereading.

## Small circuit, first physical result

The circuit wrote all 24 newly introduced names on its simulated keyboard. For spontaneous questions with this wording it waited on all 24. Its diagnostic direct spelling got 1/24, erasure 0/24 and examiner-shown notes 24/24. When asked to read it physically selected Files and answered 24/24. On the familiar set it saved 18/24 correctly and voluntarily used Files four times. Each of those four answers tracked the swapped word as well as the original and answered “unknown” on blank. All four could already be spelled. Erasing the bank produced the same four looks. Restart reproduced the recorded decisions across all 48 histories.

The [next experiment](CONSULT.md) returns strength from a provisional spelling before committing the first action. A different set of questions changes the base rate of direct spelling. The controlled comparison is between those two trained readers on the same new questions.

## Inspect a recorded movement locally

[Build](lookback_reader.py) and [verify](lookback_reader_check.py) using the private state and action archive. No capture, network, private data upload or operating system input. The viewer's examples are selected by recorded outcomes. The full denominators are visible independently of film selection. The replay includes alternate histories and synthetic names, so keep the resulting HTML outside Git.

```powershell
& $py -I -B -u lookback_reader.py $h when_to_look_back --through return
& $py -I -B -u lookback_reader_check.py $h when_to_look_back
```

The initial local replay included 144 clips with 51,837 frames across the three readers. The independent renderer matched every shown tick, including 1,882 frame receipts. The browser reproduced 452 selected pixel hashes. The first view, controls, paired selector, movement, page jump and five display widths were checked offline.

## All three seeds before confidence training

[Physical results](metrics/lookback_panels.csv) · [Individual branches](metrics/lookback_benefit.csv) · [Restart and comparison](metrics/lookback_decisions.csv). Add the familiar and new questions within each fit. Each has 48 histories. A chance is a miss from the direct spelling that would be correct if the actual page were supplied. The actor receives no such assistance during selected movement. An actual repair requires inspection and a correct typed answer in that situation.

| Writer | Chances by seed | Files proposed by seed | Repairs by seed | File openings where it knew the word |
|---|---|---|---|---|
| Smaller circuit | 30 / 9 / 17 | 4 / 0 / 0 | 0 / 0 / 0 | 4 / 0 / 0 |
| 52M circuit | 23 / 6 / 23 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| Smaller GRU | 19 / 29 / 2 | 10 / 0 / 0 | 0 / 0 / 0 | 10 / 0 / 0 |

No benefit on those 56 / 52 / 50 occasions. After removal of the spelling bank the same four small-circuit and ten GRU file visits now repaired errors and passed the page changes. The first choice did not change. The removal made the fixed checks useful by damaging direct access. It provides no evidence of a decision caused by the damage. The 52M model never tried Files in either condition. This experiment is evidence for adding a return signal from provisional spelling to action. See [the trained choice](HESITATE.md) and [the limits on new wordings](EVERYQUESTION.md).

Across the same repeated 144 scheduled episodes per family, the actual initial word was correct 92 / 105 / 109 times respectively. The explicit requests to read succeeded 101 / 41 / 79 times. They can refer to a file whose content differed from the intended word. All nine runs replayed 48 initial decisions. The third GRU fit missed the opportunity-count target even after erasure. The registered prediction was wrong on the first GRU fit.
