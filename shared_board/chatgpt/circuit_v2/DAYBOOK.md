# A conversation in clicks

Would a circuit that can write a story still respond to a request to wait, ask for clarification or give only two words? And what would happen when the user considers a change but leaves the decision open?

[The previous direct test](SPINDLE.md) used two sampling rules. DAYBOOK takes the choice away from the examiner. Give the simulated writer one image at a time. Its only outputs are relative horizontal and vertical motion and pressure. The circuit has to use the shuffled keyboard to communicate. Every contact is drawn from the same distribution with temperature 0.60. The mask excludes the codes this keyboard cannot produce. No draft flag, target, answer or expected length enters the actor. The age of the history, layout, name and request format still provide clues. The task family is small.

## What is in one state

The [writer](daybook_cell.py) combines the chosen language cascade with its own [RIBBON](ribbon_cell.py) hand and [trained sensory currents](keywayr_cell.py). The live state holds the cascade, any mutable connections, hand, current row, pending word piece, random state and page flags. The state continues after a reply. During a mouse reach the word-level cascade holds. It advances one piece when a visible echo confirms its final glyph. On a new message it consumes the visible characters through the fixed print interface. An end signal triggers the submit action. One part of the state can consequently move for hundreds of ticks while another is unchanged.

Deliberate priors include the two font sheets, fixed text bands, prepared glyph map, tokenizer, detected key lattice, visible row counter and echo, shift and return conventions, boundary logic and retry timing. The frozen eye and motor had prior supervised practice. The language port and the hand were trained separately and then coupled. A successful visit cannot establish that specialisation emerged in joint training. No external state selects or supplies the answer. The already open editor and submission transition are parts of the simulator. This test has no OS launch, desktop-reading or real input claim. Every command acts in memory. Playback uses the archived controls and does not perform inference or actuate anything.

## Cases and checks

* [Six casts](daybook_cases.py) combine the earlier reserved names with different occupations and different pairs of objects. The 12 short requests have 12 corresponding topic, wait and clarification trials. Those three controls each begin a fresh history. A single long request per fit uses the first subject. The layout and random starting point match across object alternatives, controls and lengths. There are six keyboard starts per turn position, up to 36 different layouts in the short condition. Seeds repeat the questions and layouts.
* In each story history ask for writing, object and job. Save the full state. One continuation makes a real change and the other only imagines it. Both get the same request for acknowledgement, then the same object and name questions. Neither branch can read the other. One score requires the draft rules and all eight answers. A change of object alone cannot earn the score.
* The [audit](daybook_check.py) found zero exact matches for the 77 distinct case-folded, whitespace-normalised prompts in 766,658 / 765,868 / 765,702 decoded user turns of the SPINDLE course. The same human-written teaching rules and phrases can recur. A [phrase search](daybook_match.py) checks both recent practice sets separately. The longest common word runs can include wording shared by many authors. Even a low count would not prove creativity.
* [The simulator](ribbon_world.py) drops the first printable attempt and every 101st. Half of initial layouts delay the echo by 16 ticks. One turn is limited to 512 pieces and 80,000 ticks. Only the long opening gets 4,096 and 900,000. These are examiner timeouts. The policy cannot inspect them. A clean attempt requires a real submission, a release, 32 subsequent quiet ticks, recovery of lost contacts, no wrong field, double or premature presses, the restart check and a correct optical reading.
* [The runner](daybook_run.py) uses the original hidden-goal, focus withdrawal and ten-step save test on attempted physical turns. The separate direct control has the same alphabet, randomness, contact order and weights. It cannot supply edits or responses. The [verifier](daybook_evidence.py) replays controls in a fresh world. The [scorer](daybook_scores.py) compares the delivered string, end signal and number of generated pieces with the free control. It includes outstanding turns after a failure in the denominator. Refer to [the register](LEDGER.md) for fixed decision criteria. An unfinished group cannot be a pass.
* The printed grade requires a normal stop and the [SPINDLE content rules](spindle_cases.py). Reading the actual responses and scoring resemblance to training remain essential. Asking for a missing length, giving a two-word summary and acknowledging a change are narrow intent tests. They cannot establish conversational fluency.

## Recreate on private data

Use the [verified starting points](SPINDLE.md) and [keyboard assets](READING_ROOM.md). The agreement check can be run with the two stages in either order. The scorer identifies a missing comparison separately.

```powershell
& $py -B -m unittest test_daybook
& $py -I -B daybook_check.py $h
foreach ($i in 1,2,3) {
  foreach ($a in 'bareballadlarge','onceballadlarge','barebriefbase','bareequalres') {
    & $py -I -B daybook_run.py $h prior $a $i short
    foreach ($k in 'after','desk') {
      foreach ($l in 'short','long') { & $py -I -B daybook_run.py $h $k $a $i $l }
    }
  }
  & $py -I -B daybook_match.py $h $i
}
& $py -I -B daybook_scores.py
& $py -I -B daybook_reader.py $h beside_the_sea bareballadlarge 1 --visits 0
```

The [private replay](daybook_reader.py) includes the original questions, outputs, two fonts and motion. These do not go into version control. Its [local browser interface](daybook_reader.html) lets the reader step through loss, pressure, release and recovery and choose the other branch. Omit `--visits 0` for the complete short set and add `--long` for the long demonstration. Choose another output stem when building a different set.

### First physical history

For the first bare 52M fit, all twelve displayed replies matched their direct control and 11 passed the content checks. That counts three independent controls plus nine turns from a branched history. Across 16,108 ticks the model received 395 visible character echoes and recovered 15 lost presses. It kept the original prop on the discussion branch and chose the new one on the edit. It then misspelled the original name after discussion. The visit fails. The draft uses familiar lesson wording. The offline replay recreated all 72 sampled images exactly on a second renderer, with no outbound browser requests. There is no promotion from this example.

### Full first-seed check at 52M

Both writers completed 153 simulated responses each. These consist of 12 short sets of 12 turns and one nine-turn long history. The two possibilities after the same draft share a prefix. The controls are separate. Neither writer had to find an application or launch an editor. Each had a shuffled, marked visual keyboard.

| Measurement | Baseline | One competitive read |
|---|---|---|
| Ticks for all responses | 406,297 | 408,484 |
| Lost presses recovered | 245 | 246 |
| Responses meeting content check | 125 | 133 |
| Short draft, item and job separately /12 | 8, 12, 12 | 10, 12, 12 |
| Original name after edit and discussion /12 | 6, 5 | 8, 6 |
| All nine linked turns /12 | 2 | 4 |
| Long draft words | 1,309 | 1,292 |
| Long draft characters | 6,691 | 6,580 |

An independent local replay of the saved mouse commands matched the displayed responses. All 918 sampled images for each writer agreed with the reference renderer. The 52M models were asked for the same protagonist and occupation. Both lost the original name in the long interaction. Both drafts finished with a common 78-character suffix. Their final sentences differ. The shared wording calls for comparison with the practice material before claiming originality. The longer pieces fail the draft test despite the character count. [Detailed outcomes](metrics/daybook_visits.csv) and [gates](metrics/daybook_summary.csv) include the controls and any other seeds available by the audit cutoff.

### Checking for practised writing

For the first seed the [overlap check](daybook_match.py) verified the private draft hashes and searched 23,098,393 SPINDLE and 11,872,298 REFRAIN words, including both sides of the training conversations. We mark a word once if it lies inside any exact normalised eight-word run in either course. This score does not estimate the number of unique source stories. The separate decision concerns the SPINDLE course only.

| Writer | Short covered / words | Long covered / words | Longest long match | Drafts within the SPINDLE limit /13 |
|---|---|---|---|---|
| 52M | 622/678 | 1,278/1,309 | 136 | 0 |
| 52M with one read | 625/682 | 1,267/1,292 | 176 | 0 |
| Small circuit | 578/629 | 1,100/1,164 | 156 | 0 |
| Small GRU | 613/727 | 502/662 | 62 | 0 |

These results reject original writing on this definition. There is substantial reuse even in the two pieces over 1,200 words. Producing a requested number of keystrokes and recombining familiar lines are weaker tests. Other language courses might add matches. Private draft text stays off the public branch.

## Six large fits on the visible keyboard

The two 52M variants across three seeds together produced 864 clean short-panel turns out of 864. This is 72 visits with 12 scored turns per visit. All six met the delivery line. No fit reached the threshold of nine story visits out of twelve. Story and follow-up visits for bare were 2/7/5 and for one read 4/5/6 per seed. Whole visits including the three controls were 2/6/2 and 4/4/3. The pooled counts are 29 story visits, 21 whole visits and 72/72 each on job and object. These six fits reused the same set of prompts. The direct examination after training gave the same counts. The direct examination before the course gave zero complete visits.

The six long physical tests use just the first prompt. Bare drafts contained 1,309 / 1,304 / 2,409 words and the one-read drafts 1,292 / 1,292 / 1,262. Three failed first on draft content, three on the name after the real correction. No through visit. The drafts require a separate reuse test. See [source overlap](FRESHINK.md). The visible task starts in the simulator with the writing surface ready. Fixed character positions, a familiar glyph code, a pretrained motor component and supplied timing all help delivery. These results cannot qualify independent tool launch or composition in an unfamiliar OS.

### Matched passages in all six simulated long drafts

[Per-draft source counts](metrics/daybook_shared.csv) on the direct outputs apply here because each of the nine simulator answers was identical to its direct counterpart, checked in [the visit logs](metrics/daybook_visits.csv). The counts below include both adjacent courses. No draft cleared even the SPINDLE-only limit. A long sample from a marked simulator still needs independent evidence of composition and a test on new requests.

| 52M variant | Covered words out of total, seeds 1 / 2 / 3 | Longest run in words | Recovered drops, nine turns |
|---|---|---|---|
| Bare | 1,278 of 1,309 / 1,202 of 1,304 / 754 of 2,409 | 136 / 181 / 158 | 75 / 75 / 131 |
| One extra read | 1,267 of 1,292 / 1,261 of 1,292 / 607 of 1,262 | 176 / 162 / 105 | 74 / 75 / 71 |

## Replaying the six larger writers locally

The [comparison](writing_trials.py) checks the measurements and hashes the six private replays before filling [the offline index](writing_trials.html). Run after the action and overlap checks, on a private copy with the required trained models and visit logs.

```powershell
foreach ($i in 1,2,3) {
    & $py -I -B daybook_reader.py $h "daybook_$i" bareballadlarge $i --long
    & $py -I -B daybook_reader.py $h "daybook_memory_$i" onceballadlarge $i --long
}
& $py -I -B writing_trials.py $h
```

Use an empty destination or a byte-identical replay. Keep the generated files together in `private_readings`. The six buttons link to local files only. The index was checked offline at 370, 680, 950 and 1,250 pixels wide with all six targets present. An early index caption called this a fixed keyboard layout. The key grid is fixed, the labels are shuffled. The editor starts open. No desktop launch, unrestricted print reading or creative-writing pass follows from this exercise.

Across 918 delivered turns, 2,654,924 simulator ticks and 1,539 recovered dropped contacts, 29 of 72 short visits passed the story and follow-ups. Only 21 passed all turns. The six long drafts share 6,369 of 8,868 words with indexed training sequences under the overlap rule. Each long visit asks the same opening request, so these are six runs on one prompt. Three first failed on the draft and three on the corrected name. No long visit met the full requirements.
