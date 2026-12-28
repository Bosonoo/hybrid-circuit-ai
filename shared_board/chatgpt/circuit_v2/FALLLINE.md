# FALLLINE • does silence fail at the same instant as spelling?

## Diagnostic question after JACKET and the first RECOAT

Changing 77,521 relay coefficients brought back 110 unfamiliar names and places and spoiled one in JACKET. The first RECOAT start failed 12 older histories on two silence branches each with that same change. Test a possible separation before varying the relay further. If the spelling fix usually begins **after** the first output piece, retaining the ability to start or refuse a reply could be largely compatible with the spelling correction.

* Freeze the original direct JACKET and RECOAT runs, compare only Linked vs restored (111 vs 101). Recheck recorded original and reversed replays and per-turn logs. Count all repairs, including visits in which another answer already changed. For causal interpretation separately count repairs on **identical prior deliveries in this visit**. A previous proposal alone does not change delivered text. Compare the selected piece, unmasked winner and highest of 17 relay currents at the first position where the deliveries differ. Also compare the winning raw writer piece, internal word and agreement of the common prefix. Scores with an earlier altered reply remain descriptive only.
* For each short-answer repair ask whether the missing word was previously left unfinished, whether stop won the original relay, whether the new source is a spelling contact, whether the preferred raw writer piece changed and whether the same highest spelling contact was already present. A spelling contact can itself represent a stop. A stop in the submitted text is not sufficient to name its cause. Do not count unchanged emitted words as repaired by delayed spelling. Recount new excess speech at the opening on the two earlier RECOAT silence branches separately.
* Development lead if on each start, among all paired short-answer gains with matched history, ≥75% switched from an early terminal after one or more common pieces, with ≥8 such gains on JACKET and ≥4 on RECOAT. Count harmed silence, later unsafe choices and prior-history changes regardless. An observational pattern is grounds for a separate intervention only. Keep every earlier failure. No new writer, unmasking in deployment, training, device, private upload or charge.

## First comparison

The direct comparison of the same two policies and every logged turn confirms that the writers frequently stop too early. In [JACKET](JACKET.md) 110 new short answers were repaired and one spoiled. Of these gains, 81 had identical prior deliveries. In **80/81** the first divergence was an early stop after at least one common piece. In all 80 the later piece was already the winner at its spelling contact, the preferred raw writer piece was unchanged, the unmasked output previously stopped, and all 15 contact winners agreed. The stop relay itself won 73 times. Other contacts can express stopping too.

| Set and start | Matched gains | Early terminal | Stop relay won there | All spelling winners unchanged there | Unmatched gains | New restricted turns | More unwanted replies |
|---|---|---|---|---|---|---|---|
| JACKET 1 | 30 | 30 | 26 | 30 | 11 | 0 | 0 |
| JACKET 2 | 27 | 26 | 25 | 26 | 11 | 1 | 0 |
| JACKET 3 | 24 | 24 | 22 | 24 | 7 | 0 | 1 |
| RECOAT 1 | 11 | 11 | 11 | 11 | 3 | 2 | 0 |

All 12 losses at the earlier RECOAT cancellation and all 12 at the later refusal involved a change on the very first delivered piece, from a winning stop. They occurred on the same 12 histories. The opening messages agreed. That comparison does not condition on the intervening generated story for the final refusal. A temporal distinction is worth intervening on. This does not guarantee correct selection, safe generation or that the appropriate pronunciation was strongest as a whole word.

Use `python -I -B fallline.py` on the public summary tables. To rebuild from the verified recordings run `python -I -B fallline.py HOME 1` initially, adding 2 and 3 in order once their RECOAT controls exist. The extractor checks replay and answer digests, hashes of each reply, unmasked winner sequence, relay sequence and spelling contacts. The first independent recount compared a list to an iterator and raised an assertion. Materialising both produced identical tables. No totals changed. [Decisions](metrics/fallline_decision_001.csv) · [earlier silences](metrics/fallline_quiet_001.csv)

## Later starts • same timing, different damage

On RECOAT the relay substitution restored **49** of 288 unfamiliar answers and spoiled none. The identities repeat by seed and wording. Of the 49 improvements, 44 came after identical earlier deliveries. Of those, **42** first differed on an early terminal after a nonempty common prefix. The dedicated stop relay won 41 times there. All 42 had the same 15 spelling-contact winners and the recovered next piece available. Five changes had earlier mismatches. Preserve the ordinary free-running scores for all of them.

| RECOAT | Gains | Matched | Early terminal | Stop relay there | Newly restricted | Newly unwanted |
|---|---|---|---|---|---|---|
|1|14|11|11|11|2|0|
|2|16|15|13|13|1|5|
|3|19|18|18|17|0|0|

On the earlier histories there were 24 lost first silences and 24 lost later refusals. All 48 changed from stop on their first delivered piece. The two turns repeat the same underlying cases, and all gains and harms are observations of existing fits. Onset protection is a testable intervention. It does not authorize an assumption that later states stay identical after replacement of any emitted piece.

    python -I -B fallline.py HOME 1 2 3
    python -I -B fallline.py
