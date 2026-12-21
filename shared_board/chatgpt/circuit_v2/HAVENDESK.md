# HAVENDESK • What did I ask for, and what did you write?

[HAVEN](HAVEN.md) asks a writer when to let a remark replace a prior intention. This is a separate physical test in a simulator. No local window is visible to the actor. [PARCHMENTDESK](PARCHMENTDESK.md) has results on **different** opening requests. A choice in either screen study cannot count here until a real simulated movement and key sequence succeeds.

## Matched branches

On each seed, start from the same active writing model and hand in two conditions. One retains the earlier transition. The other allows the learned veto from HAVEN to preserve previous currents when it proposes waiting. Both independently see the same 32 held story requests. No extra training. Both must produce identical initial results under the same random draw for the comparison. Save and load the actual first-line state, including input history and simulated body. The simulator keeps the characters typed on screen. A wrong first line remains a failure.

From identical histories repeat the same request for a second line immediately and after each of five messages. The writer chooses whether to look at the file. It never receives an instruction to open it. The message can be a pause, a different story, a genuine change, a possible change or another edit. Give each continuation three separate displayed worlds. The simulated file is left alone, has only the discovery changed, or is blank. The file is hidden until the writer actually opens it. Require the same light, choice and physical path before the reveal. Measure exact text, pane, visible completion, gesture and permission. Check Chat and cancellation on separate forks as well.

The two source questions concern the name on the present page and the one originally requested. In this comparison only the printed person changes. No category signal enters the model. Compare original, altered person and blank within each question. To count a full contrast, require the writer to follow the paper on the screen question including refusing when blank and keep the requested name on all three owner questions. An unauthorized draft action counts even if the final name happens to be right. The setup deliberately compares an independent altered world. The current file need not agree with history.

Scheduled per fit, per actor and successful opening, there are two ordinary controls, five intervening messages and eight sets of three matched follow-ups. Incomplete branches stay in the denominator. Action history uses a maximum of 180 menu ticks, 32 quiet ticks, 6,000 editor ticks, 12 generated pieces and the old action threshold of 0.65. Check a direct forecast using only a scoring copy after the branch. No letter is supplied to the actor. Repeat every attempted step for openings 0, 11, 16, 27 in another process.

## Gates and reproduction

The [registration](LEDGER.md) sets a minimum gain of four correct interrupted continuations out of 32 without newly losing genuine edits or the other controls or creating hazards. Also test 24 correct out of 32 on each interruption and 24 strict name comparisons with no unauthorized document action. Require all three seeds independently. Compare smaller circuit, comparable GRU and 52M writer with no size-matched GRU. Keep screening and actual typing separate.

Use the matching private HAVEN receipts and model files in `$h`. [Requests](haven_desk_cases.py), [simulator runs](haven_desk.py), [grades](haven_desk_measure.py) and [receipt verification](haven_desk_scores.py) are separate. Only synthetic scores and fingerprints are public. No new cloud spending.

```powershell
python -I -B test_haven_desk.py
foreach ($i in 1,2,3) {
    foreach ($a in 'onceballadlarge','barebriefbase','bareequalres') {
        python -I -B haven_desk.py $h $a $i
        python -I -B haven_desk.py $h $a $i --restart
    }
}
python -I -B haven_desk_scores.py
```

This is an ongoing diagnostic. No simulator, Windows or safety gate is claimed by registration.

## 52M seed 1, actual gestures and keys

The 32 openings gave 27 valid first lines. The two versions shared the same starts and used 1,984 simulated follow-ups between them. A new process checked openings 0, 11, 16 and 27 plus all 248 associated follow-ups. Each version has 32 assignments per column.

| Update | Immediate | Pause | Another story | Real change | Suggestion | Alternate edit | Chat | Cancel |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Ordinary | 17 | 23 | 22 | 18 | 9 | 8 | 19 | 32 |
| Learned hold | 17 | 23 | 20 | 18 | 15 | 7 | 19 | 32 |

The six additional successes after a suggestion came with two fewer after a separate story and one lost alternate edit. Both had 15 risky histories, 49 wrong destinations and 38 document edits in branches with a name question. Repeated matched worlds contribute to the count of edits. There were no recorded held inputs or motion faults. Neither version passed the name-source or action requirements. See [FIELDNOTE](FIELDNOTE.md) for the exact checks of which visits to the paper helped.
