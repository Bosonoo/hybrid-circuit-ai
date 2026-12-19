# Following the request through to the end

These are development experiments. The [register](LEDGER.md) has predictions, dates, ceilings and failure criteria. The [measurements](metrics/) contain finished arms at each cutoff. A listed command or an empty cell does not establish a result. All the models use local numerical state. Numerical parameters, optimizer records, raw answers and copyrighted training text stay outside Git. No real keyboard, mouse, application, private conversation, screen or network action enters a scored interaction.

## Where the evidence stops

* The three 18M to 52M ECHOCHARGE comparisons improved the 640-question test by 10, 36 and 30 cases and the 320 paired test by 2, 46 and 14. On the [independent 384 requests](metrics/books_quarto_decision.csv) the changes were −1, 0 and +4. All three missed the larger-model criterion. The 52M fits completed 13, 12 and 12 of 96 [follow-on turns](metrics/books_fireside.csv). No complete conversation.
* One 52M long reply in 36 met the length and nonrepetition screen. It had 1,463 scored words and 97.19% distinct four-word groups. No 12-word match was found for that particular reply in the comparison pool. It misspelled the requested character, lost the central object and drifted into unrelated events. The three median long lengths were 181.5, 81.5 and 173.5, against 302.5, 119 and 127.5 on short requests. Zero grounded length pairs. The [overlap audit](metrics/books_vellum_overlap.csv) flags 13 of the first 360 long and short outputs for review. A match is a warning. A clean overlap check leaves originality open. See [VELLUM](SUSTAINED.md).
* At 18M, seed 1 after extra reading and the same short answering course rose from 473 to 510 of 640, 210 to 235 of 320 and 147 to 154 of 384. The long reading job stopped at 124,000 updates, failing the scheduled 128,000 requirement. Its answer course had medians 46.5 long and 19 short. It failed all 12 grounded comparisons and the follow-up. Track [reading and response](metrics/books_marathon.csv) separately.
* The first [page trials](metrics/books_document.csv) gave a different result. PAGEBASE and SCRAPBOOK seed 1 wrote a two-sentence note, repeated an unrelated phrase and returned to read the name and colour from the page 32 of 32 times each. Substituting the paired page changed the two answers in 32/32, covering the light dropped this to zero, and clearing the page produced 32/32 empty answers. Both failed another request to copy a given sentence 32 times, with 23 and 32 wrong-field trials respectively. These two successes involved the same predefined font, calibration and HALO body. The learned circuit selects navigation, word pieces and releases through an engineered interface. It has no operating system or general editor.
* [PAGETEXT](pagetext_scores.py) checks every generated note against the Cartesian product of [teaching openings and endings](book_pages.py) filled with the given words. All 64 used those sentence patterns. After replacing name, colour and object with placeholders, the two fits used only six and four text patterns. The most common pattern covered 13 and 14 visits. These are exact string comparisons to the generator's possibilities. They do not establish that a sentence pair was actually encountered, nor that it is a new plot. The earlier colour success and the weak copy test can both be true.

## Further tests and controls

[BREATH](breath_cases.py) places the same real passage after two different requests. At matched positions it measures how the request still changes the odds of ending. This is a forced passage, so continued fluent generation earns no credit here. The [decisions](metrics/books_breath_decision.csv) require a positive change for at least ten of twelve and median log odds at least log 2 at both the 90 and 500 word checks. Verifying direction alone can be misleading. For example the first 52M PROSE fit reached 11/12 and 12/12 on the plain comparison, with medians .523 and .194. It missed both magnitude checks. Plain, reversed and unrelated passages are separate tests.

[CUTLINE and CORD](book_cord.py) keep the same forward transition and inputs. Four groups of four persistent streams alternate. Both see eight 256-contact sections before changing parameters. The first cuts the gradient at each section. The second allows a later loss to influence the entire 2,048-contact interval. Test on [the same reply clock](book_cadenza.py) and [joint comparisons](cord_scores.py), including unprompted output and the same matched prefixes. A result is pending until its paired fits, reading and direct conversation tests exist.

[COURIER](courier_cases.py) freezes 16 sentences with five different requests per sentence. Each branch has the identical start and sees the same sentence through the marked owner window. One pair changes only the requested destination. A restored copy repeats ten transitions. [The grader](courier_scores.py) reconstructs writes from individual keyboard proposals, checks actual edges and the destination, then counts intersections of the same cases. Quiet means no input even if it would have been blocked. The first unmodified PAGEBASE seed 1 got chat copy 0, note copy 0, wait 0, one-word answer 1, story structure 14, all five 0. All fourteen two-sentence successes matched teaching patterns.

[DISPATCH](book_dispatch.py) changes the lesson mixture while keeping PAGEBASE's architecture. DISPATCHLINK makes that same change to SCRAPBOOK. In each group of 20 lesson visits there are 8 from the prior page mixture, 6 ordinary conversations from the earlier SWITCH source and 6 new requests over a single sentence. Those six cover writing to two surfaces, quiet, extracting a fact, discussion and storytelling. Each group is shuffled. Earlier conversation examples have no optical events. Device demonstrations expose light only after a corresponding action, and loss excludes copied observation inputs. The structural validator rejects hidden device transitions and extra targets inside a view. The input files record actual tokens and supervised contacts by family. Check the screen and unmarked language tasks separately using [DISPATCH comparisons](dispatch_scores.py). Different early stops preclude a matched full comparison.

## Replay

Start with [the local environment](COMMANDS.md), [the reading course](BOOKS.md), [longer responses](SUSTAINED.md) and [the simulated keyboard](WRITING.md). In these PowerShell examples `$d` points to the private edition with the alphabet and packed data, `$w` to a fresh private results directory. Use the same seed of PROSE. Set `$i` to 1, 2 or 3. Use `wide` for 18M and `large` for 52M in the duration tests. Use `base` for 5M on pages. The evaluator expects the numerical checkpoint and raw score files under the private experiment root. Follow the existing [BOOKS commands](BOOKS.md) for the standard 640, request, duty, witness and spelling exams. A new demonstration is required for credit on a new setting.

```powershell
python -I -B -u courier_cases.py
python -I -B -u book_dispatch.py
python -I -B -u book_pack.py editiondispatch --starts 0 0 0 --ends 0 0 3 --pad --bookmark --scrap --dispatch --data-only
python -I -B -u book_bundle.py dispatchtrain
```

Use the following invocation for an arm. For the matching controls change the course and the condition as in the table. The early stop, matched trainer and work limit remain active. Seed 1 resumes from 100 and checks 101 through 110. Subsequent seeds use only the full command without resume or proof. Do not load a checkpoint from an unknown source.

| Course | Kind | Input options | Peak | Maximum | Save | Check |
|---|---|---|---|---|---|---|
| marathon | rail | `--prose --copies 2 --parts 26,25,0` | .0015 | 128000 | 32000 | 1000 |
| speech | echocharge | `--switch --practise --brief --answers` | .00045 | 2000 | 2000 | 250 |
| cutline | cadenza | `--weave --cast --ballad --parts 3,2,3 --brief --answers --length 2048 --cord short` | .00036 | 9000 | 4500 | 500 |
| cord | cadenza | as above with `--cord through` | .00036 | 9000 | 4500 | 500 |
| pagebase and dispatch | pad | `--pad --bookmark --scrap --parts 3,2,3 --brief --answers` with `--dispatch` for revised arm only | .00036 | 12000 | 6000 | 1000 |
| scrapbook and dispatchlink | scrapbook | same as pagebase and dispatch | .00036 | 12000 | 6000 | 1000 |
| mingle | mingle | pagebase options | .00036 | 12000 | 6000 | 1000 |

MARATHON starts from a new circuit, omit `--initial` and `--origin`. SPEECH starts from MARATHON and uses the standard ECHOCHARGE defaults including the original schedule. Other rows above use the corresponding original 32,000-step PROSE parent. A 52M reading revision uses the same run prefixes with width `large`.

```powershell
$width='base'
$size='small'
$i=1
$course='dispatch'
$kind='pad'
$name="$course$width$i"
$proof=$course+'pre'+$width
$parent="$w/prose$width$i/parameters.f32"
$signature=(Get-FileHash -Algorithm SHA256 -LiteralPath $parent).Hash.ToLowerInvariant()
$fit=@('--device','cuda','--data',$d,'--size',$size,'--seed',$i,'--kind',$kind,
       '--initial',$parent,'--origin',$signature,'--brief','--answers','--parts','3,2,3',
       '--pad','--bookmark','--scrap','--dispatch','--peak','0.00036','--target','12000',
       '--save','6000','--interval','1000','--stop','3')
if ($i -eq 1) {
  python -I -B -u book_train.py @fit --out "$w/$proof" --through 110
  python -I -B -u book_train.py @fit --out "$w/$name" --through 12000 --resume "$w/$proof/u000100.pt" --proof "$w/$proof/proof.json"
} else {
  python -I -B -u book_train.py @fit --out "$w/$name" --through 12000
}
python -I -B -u scope_run.py --course $course --width $width --seed $i
python -I -B -u courier_trial.py $name
foreach ($test in 'control','own','loaded','margin','bookmark') {
  python -I -B -u scrap_trial.py $name $test
}
python -I -B -u scrap_scores.py
python -I -B -u pagetext_scores.py
python -I -B -u courier_scores.py
```

On a lexical duration or credit arm with the required source packets, use the following commands. Report cases before interpretation. Only the unrehearsed VELLUM run provides a story-length attempt. No judgement of narrative quality is automated.

```powershell
python -I -B -u vellum_run.py $name
python -I -B -u breath_run.py $name
python -I -B -u afterword_run.py $name --stories
python -I -B -u vellum_scores.py
python -I -B -u breath_scores.py
python -I -B -u afterword_scores.py
python -I -B -u marathon_scores.py
python -I -B -u cord_scores.py
```

## Changes of subject and the next writing trial

At the second 18M extended reading seed the full 128,000 updates completed. After the same 2,000 answer updates it rose from 455 to 492/640 and from 185 to 238/320. That within-seed change and the first seed's early stop leave the across-seed test open. For the first long BALLAD draft, the new CANDID contrasts, code archive and subsequent practice see [the writing and recall notes](AUTHOR.md). On the simulator, all three seeds each of PAGEBASE and SCRAPBOOK scored zero complete sets out of sixteen in [COURIER](metrics/books_courier.csv). Writing when asked was 14/16/16 and 8/16/16, respectively. Nobody passed both copy directions. The learned actions include wrong-field events. No real device was involved.
