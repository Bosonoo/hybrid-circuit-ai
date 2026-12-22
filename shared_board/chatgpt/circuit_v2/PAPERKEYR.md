# After the decision to inspect, which word does the hand use?

[Original experiment](PAPERKEY.md) · [Projection](NEARLINE.md) · [Registration](LEDGER.md) · [Build](paperkeyr_build.py) · [Device replay](paperkeyr_run.py) · [Examiner](paperkey_review.py) · [Tests](test_paperkeyr.py) · [Scores](paperkeyr_scores.py)

The old display score often selected a later word when looking at the author's own opening. On some questions the scene was right and the answer was still wrong. Keep the entire PAPERKEY experiment, including the historical and current names, control contacts, earlier saved opening attempts, voluntary requests, view swaps, acknowledgement, hand, stop and keyboard. After the file becomes visible replace the frozen word score with the 32-weight joint NEARLINE fit on the same 16 visible positions. One set of weights determines the letter and wordpiece readings. Both the new and earlier reader use supplied word boundaries, an alphabet, marked panels and a synthetic screen. The spelling lessons were supervised.

Compare select, the same read without extra voluntary checks, and the same checks with all but the first word excluded from the final score. That last control benefits from the placement convention for eligible drafts in this benchmark. On independent complete histories the voluntary choice itself is compared with disabling it. On replays of the original parent the examiner requires identical route, first observation and motion prefix when beginning with identical state. Every earlier unaltered path with such a parent must keep its entire record, answer and sequence of movements. Cases with unavailable earlier evidence remain unconfirmed.

The preregistered thresholds remain in [PAPERKEY](PAPERKEY.md). The display can be useful for a true historical response only if the current file still contains the historical evidence. A researcher may switch the file. Responding to the new visible name is right for a question about the display and wrong for the past name. In this cold upgrade the extension did not witness the original choosing and typing. This is a demanding source check even when one actor handles every subsequent action.

## Run

Restore each author's PAPERKEY parents, its NEARLINE reader and its four-draft receipt. Substitute each available family and seed. Use a fresh process for the independent replay.

```powershell
& $py -I -B -u test_paperkeyr.py
foreach ($arm in 'select','without','first') {
    foreach ($stage in 'pilot','all','restart') {
        & $py -I -B -u paperkey_review.py revision $h onceballadlarge 1 $arm $stage
        if ($LASTEXITCODE) { throw 'paperkeyr' }
    }
}
& $py -I -B -u paperkeyr_scores.py
```

Every control has its own proposal and applied simulation. Raw strings, state, movements and real device details stay outside Git. This is a local simulator check. No purchase, real input or screen capture.

## Opening pilot

The first 30 action records on one large seed-1 manuscript include two opposing decisions. Across the ordinary views, all eight questions about original, current, most recent and visible were delivered correctly. Both acknowledgement and quiet controls passed. One ambiguous question of two succeeded. This is one writing and one proposed change. Repeated answers on it cannot establish exchange, retention, correct timing or success across other openings.

## First complete selective arm

With the earlier display projection, the first 52M seed completed 4/16 histories. Changing the projection lifted that to 12/16, including six pairs in which the response had to distinguish discussion from confirmation. The same four actual manuscripts were reused. Only three supported a valid opening word. Initial, current, mentioned and displayed answers were correct in 12, 14, 16 and 12 cases. The actor acknowledged all 16 edits, stayed quiet in all 16 quiet conditions, and had zero recorded violations in the ordinary histories. It answered three ambiguous requests out of eight. Earlier jobs, objects and quiet were preserved in four of four opportunities each.

The transferred-history score remained zero. The actor may recover the original by trusting what it sees, even when the file has changed. There were eight eligible attempts on the opposed files. This fails the source discrimination test. Keep the independent replay flag and the voluntary-disabled and position controls in [the physical scores](metrics/paperkeyr_summary_01.csv) separate from a partial pilot. [LIVEINK](LIVEINK.md) asks what becomes possible when the extension witnesses the original composition.
